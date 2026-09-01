"""
Retrieval Strategy Executor for GraphMind.

Executes the appropriate retrieval strategy based on parsed query intent and
document scope, optionally combining dense vector search with BM25 keyword
retrieval via Reciprocal Rank Fusion (RRF), scoring candidates with a Cross-Encoder
Reranker, and applying a document-level diversity filter.

Hybrid retrieval with reranking is enabled when the optional components are injected:
    bm25_retriever   — BM25Plus keyword retriever
    rrf              — Reciprocal Rank Fusion
    reranker         — Cross-Encoder Reranker
    diversity_filter — Document diversity post-filter

When any of these are None, the executor falls back to backward compatible behaviour.
"""

import logging
from typing import Any, Dict, List, Optional

from backend.app.routing.models import QueryIntent, RetrievalStrategy
from backend.app.retrieval.service import RetrievalService
from backend.app.services.embeddings import LocalEmbeddingService

logger = logging.getLogger(__name__)

# Intent categories that benefit most from document-level diversity.
_MULTI_DOC_INTENTS = frozenset({
    QueryIntent.DOCUMENT_COMPARISON,
    QueryIntent.MULTI_DOCUMENT_SYNTHESIS,
    QueryIntent.DOCUMENT_SUMMARY,
    QueryIntent.DOCUMENT_EXTRACTION,
    QueryIntent.DOCUMENT_ANALYSIS,
})


class RetrievalStrategyExecutor:
    """
    Executes the appropriate retrieval strategy based on parsed query intent
    and document scope.
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        embedding_service: LocalEmbeddingService,
        score_threshold: float = 0.2,
        max_context_chars: int = 6000,
        # ── Hybrid & Reranking components ──
        bm25_retriever: Optional[Any] = None,
        rrf: Optional[Any] = None,
        reranker: Optional[Any] = None,
        diversity_filter: Optional[Any] = None,
        # ── Tuning knobs ──────────────────
        bm25_candidate_k: int = 20,
        rrf_k: int = 60,
        reranker_top_n: int = 20,
        diversity_max_per_doc: int = 3,
        diversity_candidate_multiplier: int = 3,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.embedding_service = embedding_service
        self.score_threshold = score_threshold
        self.max_context_chars = max_context_chars

        self.bm25_retriever = bm25_retriever
        self.rrf = rrf
        self.reranker = reranker
        self.diversity_filter = diversity_filter

        self.bm25_candidate_k = bm25_candidate_k
        self.rrf_k = rrf_k
        self.reranker_top_n = reranker_top_n
        self.diversity_max_per_doc = diversity_max_per_doc
        self.diversity_candidate_multiplier = diversity_candidate_multiplier

    def execute(
        self,
        strategy: RetrievalStrategy,
        query: str,
        top_k: int = 5,
        doc_id: Optional[str] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
        retrieval_service: Optional[RetrievalService] = None,
        embedding_service: Optional[LocalEmbeddingService] = None,
        intent: Optional[QueryIntent] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute a retrieval strategy and return ranked chunks.
        """
        if strategy == RetrievalStrategy.NONE:
            return []

        retrieval_svc = retrieval_service or self.retrieval_service
        embedding_svc = embedding_service or self.embedding_service

        # ── 1. SINGLE_DOC_CHUNKS ─────────────────────────────────────────
        if strategy == RetrievalStrategy.SINGLE_DOC_CHUNKS and doc_id:
            try:
                chunks = retrieval_svc.get_document_chunks(doc_id=doc_id, limit=top_k * 4)
                if isinstance(chunks, list) and chunks:
                    return chunks
            except Exception:
                pass

        # ── 2. MULTI_DOC_AGGREGATE ───────────────────────────────────────
        if strategy == RetrievalStrategy.MULTI_DOC_AGGREGATE:
            try:
                docs = retrieval_svc.list_indexed_documents()
                if isinstance(docs, list) and docs:
                    target_docs = []
                    query_lower = query.lower()
                    for d in docs:
                        d_source = (d.get("filename") or d.get("source") or d.get("doc_id") or "").lower()
                        d_stem = re.sub(r"\.[a-zA-Z0-9]+$", "", d_source).replace("_", " ").replace("-", " ").strip()
                        if (d_source and d_source in query_lower) or (d_stem and (d_stem in query_lower or query_lower in d_stem)):
                            target_docs.append(d)
                    selected_docs = target_docs if target_docs else docs

                    # Deduplicate selected_docs by filename to resolve duplicate record coexistence
                    unique_docs = {}
                    for d in selected_docs:
                        fname = d.get("filename")
                        if fname:
                            fname_lower = fname.lower()
                            if fname_lower not in unique_docs:
                                unique_docs[fname_lower] = d
                            else:
                                existing_doc_id = unique_docs[fname_lower].get("doc_id", "")
                                new_doc_id = d.get("doc_id", "")
                                if new_doc_id.startswith("doc_") and not existing_doc_id.startswith("doc_"):
                                    unique_docs[fname_lower] = d
                        else:
                            did = d.get("doc_id", "")
                            if did:
                                unique_docs[did.lower()] = d
                    selected_docs = list(unique_docs.values())

                    candidate_k = top_k * self.diversity_candidate_multiplier
                    chunks_per_doc = max(1, candidate_k // len(selected_docs))
                    all_chunks: List[Dict[str, Any]] = []
                    for d in selected_docs:
                        d_chunks = retrieval_svc.get_document_chunks(
                            doc_id=d["doc_id"], limit=chunks_per_doc
                        )
                        if isinstance(d_chunks, list):
                            all_chunks.extend(d_chunks)
                    if all_chunks:
                        if self.reranker is not None:
                            all_chunks = self.reranker.rerank(query=query, candidates=all_chunks)
                        if self.diversity_filter is not None:
                            return self.diversity_filter.filter(
                                all_chunks,
                                top_k=top_k,
                                max_per_doc=self.diversity_max_per_doc,
                            )
                        return all_chunks[:top_k]
            except Exception:
                pass

        # ── 3. VECTOR_SEARCH (default / fallback) ────────────────────────
        filters = dict(filter_conditions or {})
        if doc_id:
            filters["doc_id"] = doc_id

        is_multi_doc_intent = intent in _MULTI_DOC_INTENTS if intent else False
        apply_diversity = (
            self.diversity_filter is not None
            and not doc_id
            and is_multi_doc_intent
        )

        fetch_k = max(
            top_k * self.diversity_candidate_multiplier,
            self.bm25_candidate_k,
            self.reranker_top_n,
        )

        # ── Dense retrieval ──────────────────────────────────────────────
        embedded = embedding_svc.embed_chunks([{"text": query}])
        if not embedded:
            return []
        query_vector = embedded[0]["embedding"]

        dense_raw = retrieval_svc.search(
            query_vector=query_vector,
            top_k=fetch_k,
            filter_conditions=filters if filters else None,
        )
        # Phase 2: Adaptive retrieval threshold policy
        effective_threshold = self.score_threshold
        if intent == QueryIntent.DOCUMENT_EXTRACTION:
            effective_threshold = 0.20

        requested_filenames = set()
        if intent in (QueryIntent.DOCUMENT_COMPARISON, QueryIntent.MULTI_DOCUMENT_SYNTHESIS):
            try:
                docs = retrieval_svc.list_indexed_documents()
                if docs:
                    query_lower = query.lower()
                    for d in docs:
                        fname = d.get("filename") or d.get("source") or ""
                        if fname and fname.lower() in query_lower:
                            requested_filenames.add(fname.lower())
            except Exception:
                pass

        dense_valid = []
        for r in dense_raw:
            score = r.get("score", 0)
            source = (r.get("source") or r.get("filename") or "").lower()
            limit = effective_threshold
            if intent in (QueryIntent.DOCUMENT_COMPARISON, QueryIntent.MULTI_DOCUMENT_SYNTHESIS):
                if requested_filenames and source in requested_filenames:
                    limit = 0.20
                elif not requested_filenames:
                    limit = 0.20
            if score >= limit:
                dense_valid.append(r)

        dense_valid.sort(key=lambda x: x.get("score", 0), reverse=True)

        # ── BM25 retrieval ───────────────────────────────────────────────
        bm25_valid: List[Dict[str, Any]] = []
        if self.bm25_retriever is not None:
            try:
                bm25_valid = self.bm25_retriever.search(
                    query=query,
                    top_k=fetch_k,
                    filter_conditions=filters if filters else None,
                    retrieval_service=retrieval_svc,
                )
            except Exception as exc:
                logger.warning(
                    "BM25 retrieval failed, falling back to dense only: %s", exc
                )

        # ── RRF fusion ───────────────────────────────────────────────────
        if self.rrf is not None and bm25_valid and dense_valid:
            candidates = self.rrf.fuse([dense_valid, bm25_valid], k=self.rrf_k)
        else:
            candidates = dense_valid if dense_valid else bm25_valid

        # Deduplicate candidates by filename and chunk_index to prevent duplicate records from crowding slots
        unique_candidates = []
        seen_chunks = set()
        for c in candidates:
            fname = c.get("source") or c.get("filename") or ""
            c_idx = c.get("chunk_index", 0)
            key = (fname.lower(), c_idx)
            if key not in seen_chunks:
                seen_chunks.add(key)
                unique_candidates.append(c)
        candidates = unique_candidates

        # ── Cross-Encoder Reranking ──────────────────────────────────────
        if self.reranker is not None and candidates:
            pool = candidates[:self.reranker_top_n]
            candidates = self.reranker.rerank(query=query, candidates=pool)

        # ── Document diversity post-filter ────────────────────────────────
        if apply_diversity and candidates:
            return self.diversity_filter.filter(
                candidates,
                top_k=top_k,
                max_per_doc=self.diversity_max_per_doc,
            )

        return candidates[:top_k]
