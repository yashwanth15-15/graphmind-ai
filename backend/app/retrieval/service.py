from typing import List, Dict, Any
from backend.app.services.vector_store import QdrantService

class RetrievalService:
    def __init__(self, qdrant_service: QdrantService):
        self.qdrant_service = qdrant_service
        
    def search(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Delegates vector search to the underlying Qdrant service.
        """
        return self.qdrant_service.search(query_vector=query_vector, top_k=top_k)
