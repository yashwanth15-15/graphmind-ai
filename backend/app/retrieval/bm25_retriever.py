"""
True Okapi BM25 retriever for GraphMind hybrid retrieval.

Dependency
----------
``rank-bm25==0.2.2`` (added to requirements.txt).
Install: pip install rank-bm25==0.2.2

Algorithm
---------
This module uses ``BM25Plus`` from the ``rank_bm25`` library.  BM25Plus is a
standard BM25 variant (Lv & Zhai, 2011) that replaces the ``BM25Okapi`` IDF
with a strictly positive formula:

    IDF(t) = log(N / df(t) + 1)

where ``N`` = total documents and ``df(t)`` = documents containing term ``t``.

The standard Okapi BM25 IDF is:

    IDF(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)

At small corpus sizes (e.g. N=2, df=1) the Okapi formula yields IDF=0 for any
term that appears in exactly half the corpus, producing zero scores for all
chunks.  BM25Plus avoids this degenerate case while retaining the same k1/b
term-saturation and length-normalization parameters:

    BM25Plus(q, d) = Σ_{t in q} IDF(t) * [tf(t,d) * (k1 + 1)] / [tf(t,d) + k1 * (1 - b + b * |d| / avgdl)] + delta

where ``delta`` (default 1.0) provides a lower-bound on the term score.

Corpus
------
The corpus is loaded lazily from ``RetrievalService`` on first query and cached
in-memory per ``(collection_name, doc_id_scope)``.  A ``doc_id``-scoped query
only indexes chunks from that document; a global query indexes all documents.

Cache invalidation
------------------
Call ``invalidate_cache(doc_id)`` when a document is added/removed to keep
the BM25 index consistent with the Qdrant store.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Plus

logger = logging.getLogger(__name__)

# Type alias – avoids circular import with RetrievalService
_RetrievalService = Any

# Simple whitespace/punctuation tokenizer (matches rank_bm25 conventions)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> List[str]:
    """Lowercase word tokenizer compatible with BM25Okapi."""
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """
    True BM25Plus retriever that operates over the existing Qdrant chunk
    corpus via ``RetrievalService``.

    Uses ``BM25Plus`` (Lv & Zhai, 2011) which avoids the IDF=0 degenerate
    case of BM25Okapi at small corpus sizes, while using the same k1/b
    parameters for term saturation and length normalization.

    Parameters
    ----------
    retrieval_service
        Instance of ``RetrievalService``.  Only ``list_indexed_documents``
        and ``get_document_chunks`` are called — no parsing or chunking is
        duplicated.
    k1
        BM25 term-saturation parameter (default 1.5).
        Higher k1 → more influence from high-frequency terms.
    b
        BM25 length-normalization parameter (default 0.75).
        0 = no length normalization; 1 = full normalization.
    collection_name
        Logical name of the Qdrant collection — used as part of the cache key.
    """

    def __init__(
        self,
        retrieval_service: _RetrievalService,
        k1: float = 1.5,
        b: float = 0.75,
        collection_name: str = "default",
    ) -> None:
        self.retrieval_service = retrieval_service
        self.k1 = k1
        self.b = b
        self.collection_name = collection_name

        # Cache: cache_key → (chunks, BM25Plus index)
        self._cache: Dict[str, Tuple[List[Dict[str, Any]], BM25Plus]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_conditions: Optional[Dict[str, Any]] = None,
        retrieval_service: Optional[_RetrievalService] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return up to ``top_k`` chunks ranked by true BM25Plus score.

        Parameters
        ----------
        query
            Natural-language or keyword query string.
        top_k
            Maximum number of results to return.
        filter_conditions
            Optional dict of field→value filters.  ``doc_id`` filtering is
            applied to scope the corpus (consistent with the dense path).
        retrieval_service
            Optional override for the retrieval service.

        Returns
        -------
        List of chunk dicts ordered by descending BM25 score.
        """
        if not query or not query.strip():
            return []

        doc_id_scope: Optional[str] = (filter_conditions or {}).get("doc_id")
        cache_key = f"{self.collection_name}::{doc_id_scope or 'GLOBAL'}"

        svc = retrieval_service or self.retrieval_service
        chunks, bm25_index = self._load_index(cache_key, doc_id_scope, retrieval_service=svc)
        if not chunks:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        try:
            scores = bm25_index.get_scores(query_tokens)
        except Exception as exc:
            logger.warning("BM25 scoring failed: %s", exc)
            return []

        # Pair scores with chunks and sort descending
        ranked = sorted(
            enumerate(scores), key=lambda t: t[1], reverse=True
        )

        results: List[Dict[str, Any]] = []
        for idx, score in ranked[:top_k]:
            if score <= 0.0:
                break
            chunk = dict(chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)

        return results

    def invalidate_cache(self, doc_id: Optional[str] = None) -> None:
        """
        Invalidate cached BM25 index entries.

        If *doc_id* is given, removes the scoped entry for that document and
        the global entry (because a new document changes corpus statistics).
        If *doc_id* is ``None``, the entire cache is cleared.
        """
        if doc_id is None:
            self._cache.clear()
            return
        keys = [
            k for k in list(self._cache.keys())
            if k.endswith(f"::{doc_id}") or k.endswith("::GLOBAL")
        ]
        for k in keys:
            self._cache.pop(k, None)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_index(
        self,
        cache_key: str,
        doc_id_scope: Optional[str],
        retrieval_service: Optional[_RetrievalService] = None,
    ) -> Tuple[List[Dict[str, Any]], Any]:
        """Return cached (chunks, BM25Plus) or build from Qdrant corpus."""
        if cache_key in self._cache:
            return self._cache[cache_key]

        svc = retrieval_service or self.retrieval_service
        chunks = self._fetch_chunks(doc_id_scope, retrieval_service=svc)

        if not chunks:
            # Store sentinel so we don't hammer Qdrant on every miss
            sentinel_index = BM25Plus([[""]], k1=self.k1, b=self.b)
            self._cache[cache_key] = ([], sentinel_index)
            return [], sentinel_index

        tokenized_corpus = [
            _tokenize(c.get("text", "") or "") if isinstance(c, dict) else []
            for c in chunks
        ]
        if not any(tokenized_corpus):
            sentinel_index = BM25Plus([[""]], k1=self.k1, b=self.b)
            self._cache[cache_key] = ([], sentinel_index)
            return [], sentinel_index

        try:
            bm25_index = BM25Plus(tokenized_corpus, k1=self.k1, b=self.b)
        except Exception as exc:
            logger.warning("BM25 index creation failed: %s", exc)
            sentinel_index = BM25Plus([[""]], k1=self.k1, b=self.b)
            self._cache[cache_key] = ([], sentinel_index)
            return [], sentinel_index

        self._cache[cache_key] = (chunks, bm25_index)
        return chunks, bm25_index

    def _fetch_chunks(
        self,
        doc_id_scope: Optional[str],
        retrieval_service: Optional[_RetrievalService] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch chunk payloads from Qdrant via ``retrieval_service``."""
        svc = retrieval_service or self.retrieval_service
        try:
            if doc_id_scope:
                res = svc.get_document_chunks(
                    doc_id=doc_id_scope, limit=10_000
                )
                if isinstance(res, list):
                    return [c for c in res if isinstance(c, dict)]
                return []

            docs = svc.list_indexed_documents()
            if not isinstance(docs, list) or not docs:
                return []

            all_chunks: List[Dict[str, Any]] = []
            for doc in docs:
                if not isinstance(doc, dict):
                    continue
                doc_id = doc.get("doc_id")
                if not doc_id:
                    continue
                chunks = svc.get_document_chunks(
                    doc_id=doc_id, limit=10_000
                )
                if isinstance(chunks, list):
                    all_chunks.extend([c for c in chunks if isinstance(c, dict)])
            return all_chunks

        except Exception as exc:
            logger.warning("BM25: corpus fetch failed: %s", exc)
            return []

