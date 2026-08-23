import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from backend.app.main import app
from backend.app.routing.models import RouteDecision, RouteType

client = TestClient(app)

@pytest.fixture
def mock_query_router():
    with patch("backend.app.routers.query.query_router") as mock:
        yield mock

@pytest.fixture
def mock_llm_service():
    with patch("backend.app.routers.query.llm_service") as mock:
        mock.generate.return_value = "This is a direct answer."
        yield mock

@pytest.fixture
def mock_rag_service():
    with patch("backend.app.routers.query.rag_service") as mock:
        mock.query.return_value = ("This is a RAG answer.", [{"source": "doc1"}])
        yield mock

def test_unified_query_direct(mock_query_router, mock_llm_service, mock_rag_service):
    decision = RouteDecision(route=RouteType.DIRECT, confidence=0.8, reason="direct")
    mock_query_router.route_query.return_value = decision
    
    response = client.post("/api/v1/query", json={"query": "hello", "top_k": 3})
    
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "This is a direct answer."
    assert data["route_decision"]["route"] == "DIRECT"
    
    mock_llm_service.generate.assert_called_once()
    mock_rag_service.query.assert_not_called()

def test_unified_query_document(mock_query_router, mock_llm_service, mock_rag_service):
    decision = RouteDecision(route=RouteType.DOCUMENT, confidence=0.9, reason="document")
    mock_query_router.route_query.return_value = decision
    
    response = client.post("/api/v1/query", json={"query": "summarize the document", "top_k": 3})
    
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "This is a RAG answer."
    assert data["route_decision"]["route"] == "DOCUMENT"
    assert len(data["sources"]) == 1
    
    mock_rag_service.query.assert_called_once()
    mock_llm_service.generate.assert_not_called()
