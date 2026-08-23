import pytest
from unittest.mock import MagicMock
from backend.app.rag.service import RAGService
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.base import LLMService

def test_rag_service_di():
    # Setup Mocks
    mock_embedding = MagicMock(spec=LocalEmbeddingService)
    mock_embedding.embed_chunks.return_value = [{"embedding": [0.1, 0.2, 0.3]}]
    
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = [
        {"score": 0.8, "text": "mock text context", "source": "test.txt", "page_number": 1, "chunk_index": 0}
    ]
    
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate.return_value = "Mocked LLM answer based on context."
    
    # Initialize Service
    rag_service = RAGService(
        embedding_service=mock_embedding,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.3
    )
    
    # Run query
    answer, sources = rag_service.query("What is the context?", top_k=2)
    
    # Verifications
    assert answer == "Mocked LLM answer based on context."
    assert len(sources) == 1
    assert sources[0]["source"] == "test.txt"
    
    mock_embedding.embed_chunks.assert_called_once()
    mock_retrieval.search.assert_called_once()
    mock_llm.generate.assert_called_once()
