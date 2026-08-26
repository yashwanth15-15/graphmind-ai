from typing import List, Dict, Any, Optional
from backend.app.services.vector_store import QdrantService

class RetrievalService:
    def __init__(self, qdrant_service: QdrantService):
        self.qdrant_service = qdrant_service
        
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Delegates vector search to the underlying Qdrant service with optional filter conditions.
        """
        return self.qdrant_service.search(
            query_vector=query_vector,
            top_k=top_k,
            filter_conditions=filter_conditions
        )

    def get_document_chunks(
        self,
        doc_id: str,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Retrieves all indexed chunks for a specific document ordered by chunk_index.
        """
        if hasattr(self.qdrant_service, "get_document_chunks"):
            return self.qdrant_service.get_document_chunks(doc_id=doc_id, limit=limit)
        return []

    def list_indexed_documents(self) -> List[Dict[str, Any]]:
        """
        Lists all uniquely indexed documents.
        """
        if hasattr(self.qdrant_service, "list_indexed_documents"):
            return self.qdrant_service.list_indexed_documents()
        return []

