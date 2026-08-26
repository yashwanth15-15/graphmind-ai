from typing import List, Dict, Any, Optional
from backend.app.routing.models import RetrievalStrategy
from backend.app.retrieval.service import RetrievalService
from backend.app.services.embeddings import LocalEmbeddingService

class RetrievalStrategyExecutor:
    """
    Executes the appropriate retrieval strategy based on parsed query intent and document scope.
    """
    def __init__(
        self,
        retrieval_service: RetrievalService,
        embedding_service: LocalEmbeddingService,
        score_threshold: float = 0.2,
        max_context_chars: int = 6000
    ):
        self.retrieval_service = retrieval_service
        self.embedding_service = embedding_service
        self.score_threshold = score_threshold
        self.max_context_chars = max_context_chars

    def execute(
        self,
        strategy: RetrievalStrategy,
        query: str,
        top_k: int = 5,
        doc_id: Optional[str] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
        retrieval_service: Optional[RetrievalService] = None,
        embedding_service: Optional[LocalEmbeddingService] = None,
    ) -> List[Dict[str, Any]]:
        if strategy == RetrievalStrategy.NONE:
            return []

        retrieval_svc = retrieval_service or self.retrieval_service
        embedding_svc = embedding_service or self.embedding_service

        # 1. Single Document Sequential Chunks
        if strategy == RetrievalStrategy.SINGLE_DOC_CHUNKS and doc_id:
            try:
                chunks = retrieval_svc.get_document_chunks(doc_id=doc_id, limit=top_k * 4)
                if isinstance(chunks, list) and len(chunks) > 0:
                    return chunks
            except Exception:
                pass

        # 2. Multi-Document Aggregation
        if strategy == RetrievalStrategy.MULTI_DOC_AGGREGATE:
            try:
                docs = retrieval_svc.list_indexed_documents()
                if isinstance(docs, list) and len(docs) > 0:
                    chunks_per_doc = max(1, (top_k * 2) // len(docs))
                    all_chunks = []
                    for d in docs:
                        d_chunks = retrieval_svc.get_document_chunks(doc_id=d["doc_id"], limit=chunks_per_doc)
                        if isinstance(d_chunks, list):
                            all_chunks.extend(d_chunks)
                    if all_chunks:
                        return all_chunks
            except Exception:
                pass

        # 3. Vector Search (default / fallback)
        filters = dict(filter_conditions or {})
        if doc_id:
            filters["doc_id"] = doc_id

        embedded = embedding_svc.embed_chunks([{"text": query}])
        if not embedded:
            return []
        query_vector = embedded[0]["embedding"]

        results = retrieval_svc.search(
            query_vector=query_vector,
            top_k=top_k,
            filter_conditions=filters if filters else None
        )

        valid_results = [r for r in results if r.get("score", 0) >= self.score_threshold]
        valid_results.sort(key=lambda x: x.get("score", 0), reverse=True)

        return valid_results

