from unittest.mock import MagicMock
from backend.app.retrieval.service import RetrievalService
from backend.app.services.vector_store import QdrantService

def test_retrieval_service_search():
    mock_qdrant = MagicMock(spec=QdrantService)
    mock_qdrant.search.return_value = [{"score": 0.9, "text": "result1"}]
    
    service = RetrievalService(qdrant_service=mock_qdrant)
    results = service.search([0.1, 0.2, 0.3], top_k=2, filter_conditions={"doc_id": "doc_1"})
    
    assert len(results) == 1
    assert results[0]["text"] == "result1"
    mock_qdrant.search.assert_called_once_with(
        query_vector=[0.1, 0.2, 0.3],
        top_k=2,
        filter_conditions={"doc_id": "doc_1"}
    )

