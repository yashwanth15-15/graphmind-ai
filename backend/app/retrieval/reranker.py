import logging
from typing import List, Dict, Any, Optional
import time

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Lightweight local Cross-Encoder Reranker for GraphMind.
    
    Scores (query, passage) pairs using a transformer cross-encoder
    to re-rank the fused candidate pool from Dense + BM25 retrieval.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_length: int = 512,
        device: Optional[str] = None
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(
                    self.model_name,
                    max_length=self.max_length,
                    device=self.device
                )
            except Exception as e:
                logger.error(f"Failed to load CrossEncoder model '{self.model_name}': {e}")
                raise
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Scores and sorts candidates by cross-encoder relevance against the query.
        """
        if not candidates or not query:
            return candidates[:top_k] if top_k else candidates

        # Format pairs for cross-encoder scoring
        pairs = []
        for c in candidates:
            text = c.get("text", "")
            pairs.append((query, text))

        try:
            t0 = time.perf_counter()
            scores = self.model.predict(pairs)
            latency_ms = (time.perf_counter() - t0) * 1000

            reranked = []
            for candidate, score in zip(candidates, scores):
                c_copy = dict(candidate)
                c_copy["rerank_score"] = float(score)
                # Keep original score preserved in metadata if needed
                if "original_score" not in c_copy:
                    c_copy["original_score"] = candidate.get("score", 0.0)
                # Set effective score to cross-encoder score for ranking
                c_copy["score"] = float(score)
                reranked.append(c_copy)

            # Sort descending by rerank_score
            reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
            return reranked[:top_k] if top_k is not None else reranked

        except Exception as e:
            logger.warning(f"CrossEncoder reranking failed, falling back to original candidates: {e}")
            return candidates[:top_k] if top_k is not None else candidates
