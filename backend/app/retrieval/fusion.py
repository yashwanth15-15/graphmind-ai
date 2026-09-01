"""
Reciprocal Rank Fusion (RRF) for GraphMind hybrid retrieval.

Formula
-------
Given a set of ranked lists L_1, L_2, … L_n and a constant ``k``:

    RRF(d) = Σ_{i=1}^{n}  1 / (k + rank_i(d))

where ``rank_i(d)`` is the **1-indexed** position of document ``d`` in list
``L_i`` (documents absent from a list contribute 0 to the sum).

The constant ``k`` (default 60) controls the influence of high-ranked
documents.  Lower k → higher weight for top ranks.  The value 60 is the
widely used default from [Cormack et al., 2009].

Tie-handling
------------
When two chunks have the same RRF score they are sorted by their best
individual rank across all lists (ascending – lower rank = better).

Duplicate handling
------------------
Chunks from different ranked lists may refer to the same chunk.  Deduplication
is performed by ``chunk_id``.  If ``chunk_id`` is absent a stable fallback key
is derived from ``(doc_id, chunk_index, text[:60])``.

When the same chunk appears in multiple lists, the metadata dictionary from the
list where it ranked **highest** (lowest rank number) is kept, and the RRF
score is the aggregate sum across all appearances.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


class ReciprocalRankFusion:
    """
    Fuses multiple ranked chunk lists using Reciprocal Rank Fusion.

    Parameters
    ----------
    k
        RRF smoothing constant (default 60).
    """

    def __init__(self, k: int = 60) -> None:
        self.k = k

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fuse(
        self,
        ranked_lists: List[List[Dict[str, Any]]],
        k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Merge ranked lists into a single ranked list using RRF.

        Parameters
        ----------
        ranked_lists
            Each element is a list of chunk dicts ordered by relevance
            (best first).  Lists may overlap; duplicates are resolved.
        k
            Override the instance-level ``k`` constant for this call.

        Returns
        -------
        Merged list of chunk dicts, sorted by descending RRF score.
        The returned dicts include a ``"rrf_score"`` field and preserve the
        original ``"score"`` from the list where the chunk ranked best.
        """
        k_val = k if k is not None else self.k

        # Accumulator: chunk_key → (rrf_score, best_rank, best_chunk_dict)
        acc: Dict[str, Tuple[float, int, Dict[str, Any]]] = {}

        for ranked_list in ranked_lists:
            if not ranked_list:
                continue
            for rank_0based, chunk in enumerate(ranked_list):
                rank_1based = rank_0based + 1
                rrf_contribution = 1.0 / (k_val + rank_1based)

                key = self._chunk_key(chunk)

                if key in acc:
                    prev_rrf, prev_best_rank, prev_chunk = acc[key]
                    new_rrf = prev_rrf + rrf_contribution
                    if rank_1based < prev_best_rank:
                        # Use metadata from the better-ranked occurrence
                        acc[key] = (new_rrf, rank_1based, chunk)
                    else:
                        acc[key] = (new_rrf, prev_best_rank, prev_chunk)
                else:
                    acc[key] = (rrf_contribution, rank_1based, chunk)

        # Sort: primary = RRF score descending, secondary = best_rank ascending
        sorted_items = sorted(
            acc.values(),
            key=lambda t: (-t[0], t[1]),
        )

        results: List[Dict[str, Any]] = []
        for rrf_score, _best_rank, chunk in sorted_items:
            merged = dict(chunk)
            merged["rrf_score"] = rrf_score
            # Keep dense/BM25 score intact under "score" – use the best rank score
            results.append(merged)

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _chunk_key(chunk: Dict[str, Any]) -> str:
        """Return a stable deduplication key for a chunk."""
        # Use filename and chunk_index to group duplicate uploads of the same document together.
        filename = chunk.get("source") or chunk.get("filename") or ""
        chunk_index = chunk.get("chunk_index", 0)
        return f"{filename.lower()}::{chunk_index}"
