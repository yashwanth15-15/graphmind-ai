import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from backend.app.main import app
from backend.app.core.services import cache_service

client = TestClient(app)

@pytest.fixture(autouse=True)
def clear_cache_before_test():
    cache_service.clear()
    yield
    cache_service.clear()

@pytest.fixture
def mock_embedding_service():
    with patch("backend.app.routers.rag.rag_service.embedding_service") as mock:
        mock.embed_chunks.return_value = [{"embedding": [0.1, 0.2, 0.3]}]
        yield mock


@pytest.fixture
def mock_retrieval_service():
    with patch("backend.app.routers.rag.rag_service.retrieval_service") as mock:
        yield mock

@pytest.fixture
def mock_llm_service():
    with patch("backend.app.routers.rag.rag_service.llm_service") as mock:
        mock.generate.return_value = "This is a mock answer."
        yield mock

def test_rag_query_success(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    # Setup mock retrieval search response
    mock_retrieval_service.search.return_value = [
        {
            "text": "This document is about AI.",
            "source": "ai_doc.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "score": 0.85,
            "document_type": "application/pdf"
        }
    ]
    
    response = client.post("/api/v1/rag/query", json={"query": "What is AI?", "top_k": 3})
    
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "What is AI?"
    assert data["answer"] == "This is a mock answer."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source"] == "ai_doc.pdf"
    assert data["sources"][0]["score"] == 0.85

def test_rag_query_no_results(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    # Setup mock retrieval to return empty (or scores below threshold)
    mock_retrieval_service.search.return_value = []
    
    response = client.post("/api/v1/rag/query", json={"query": "What is AI no results?", "top_k": 3})
    
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "I cannot find the answer to this question in the uploaded documents."
    assert len(data["sources"]) == 0
    # LLM should not be called
    mock_llm_service.generate.assert_not_called()

def test_rag_query_empty_query():
    response = client.post("/api/v1/rag/query", json={"query": "", "top_k": 3})
    assert response.status_code in [400, 422]

def test_rag_query_ollama_failure(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    mock_retrieval_service.search.return_value = [
        {
            "text": "This document is about AI.",
            "source": "ai_doc.pdf",
            "score": 0.85,
        }
    ]
    
    # Simulate LLM connection error
    mock_llm_service.generate.side_effect = Exception("Connection refused")
    
    response = client.post("/api/v1/rag/query", json={"query": "What is AI ollama fail?", "top_k": 3})
    assert response.status_code == 503
    assert "Failed to communicate with local LLM" in response.json()["detail"]
