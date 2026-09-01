"""
Document-level diversity filter for GraphMind hybrid retrieval.

Problem statement
-----------------
A plain Top-K dense or BM25 retrieval may return multiple chunks from the
same document, crowding out relevant chunks from other documents.  For
multi-document queries this reduces coverage.

Strategy
--------
1. Group candidate chunks by ``doc_id``.
2. Within each group, sort by descending score (best evidence first).
3. Round-robin across groups: take the best remaining chunk from each group
   in turn, cycling until ``top_k`` chunks are selected or all groups are
   exhausted.
4. A ``max_per_doc`` soft-cap limits how many chunks any single document can
   contribute per round.

Guarantees
----------
* A document with only one relevant chunk will **always** have that chunk
  included as long as it falls within ``top_k``.
* Single-document-scoped queries (where all candidates share the same
  ``doc_id``) are returned unchanged — no diversity re-ordering.
* Relevance is preserved: the intra-group ordering respects the original
  score from the retriever or fusion stage.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List


class DocumentDiversityFilter:
    """
    Re-orders a candidate chunk list to improve per-document coverage.

    Parameters
    ----------
    max_per_doc
        Maximum chunks any single document may contribute per round-robin
        pass.  Default: 3.  Setting this to 1 forces strict one-chunk-per-doc
        interleaving (not recommended for single-doc scoped queries).
    """

    def __init__(self, max_per_doc: int = 3) -> None:
        self.max_per_doc = max_per_doc

    def filter(
        self,
        chunks: List[Dict[str, Any]],
        top_k: int,
        max_per_doc: int | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Apply document-diversity re-ordering to ``chunks``.

        Parameters
        ----------
        chunks
            Candidate chunks, already ranked by relevance (descending score).
        top_k
            Maximum number of chunks to return.
        max_per_doc
            Per-call override for ``max_per_doc``.

        Returns
        -------
        Re-ordered list of at most ``top_k`` chunks with improved
        document-level diversity.
        """
        if not chunks:
            return []

        cap = max_per_doc if max_per_doc is not None else self.max_per_doc

        # Detect single-document scope: if all chunks share one doc_id,
        # return as-is (no diversity re-ordering needed or beneficial).
        doc_ids = {c.get("doc_id", "") for c in chunks}
        if len(doc_ids) <= 1:
            return chunks[:top_k]

        # Group by doc_id, preserving intra-group score ordering
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        group_order: List[str] = []  # first-seen order of doc_ids

        for chunk in chunks:
            did = chunk.get("doc_id", "__unknown__")
            if did not in groups:
                group_order.append(did)
            groups[did].append(chunk)

        # Sort each group by descending score (prefer rrf_score if available)
        for did in group_order:
            groups[did].sort(
                key=lambda c: c.get("rrf_score") if c.get("rrf_score") is not None else c.get("score", 0.0),
                reverse=True,
            )

        # Sort groups by their best score (highest first) so the globally most
        # relevant document leads the round-robin
        group_order.sort(
            key=lambda did: (
                groups[did][0].get("rrf_score")
                if groups[did] and groups[did][0].get("rrf_score") is not None
                else (groups[did][0].get("score", 0.0) if groups[did] else 0.0)
            ),
            reverse=True,
        )

        # Round-robin selection: 1 chunk per unique document in pass 1,
        # then fill remaining slots with highest scoring remaining chunks up to max_per_doc.
        selected: List[Dict[str, Any]] = []
        taken: Dict[str, int] = defaultdict(int)

        # Pass 1: Take at most 1 chunk per unique document
        for did in group_order:
            if len(selected) >= top_k:
                break
            group = groups[did]
            if len(group) > 0 and taken[did] < cap:
                selected.append(group[0])
                taken[did] += 1

        # Pass 2+: Fill remaining slots with next highest-scoring chunks
        if len(selected) < top_k:
            remaining = []
            for did in group_order:
                group = groups[did]
                for idx in range(taken[did], min(len(group), cap)):
                    remaining.append(group[idx])

            remaining.sort(key=lambda c: c.get("score", 0.0), reverse=True)
            for c in remaining:
                if len(selected) >= top_k:
                    break
                selected.append(c)

        return selected
