import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from backend.app.main import app

client = TestClient(app)

# ---------------------------------------------------------
# 1. Health & Liveness Tests
# ---------------------------------------------------------
def test_health_endpoint_liveness():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "GraphMind AI backend is running" in data["message"]
    assert "X-Request-ID" in response.headers
    assert len(response.headers["X-Request-ID"]) > 0


def test_health_readiness_endpoint():
    response = client.get("/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "services" in data
    assert data["services"]["api"] == "online"
    assert "X-Request-ID" in response.headers


# ---------------------------------------------------------
# 2. Unified Query (/api/v1/query) Error & Boundary Tests
# ---------------------------------------------------------
def test_unified_query_missing_query():
    response = client.post("/api/v1/query", json={"top_k": 5})
    assert response.status_code == 422
    assert "X-Request-ID" in response.headers


def test_unified_query_empty_string():
    response = client.post("/api/v1/query", json={"query": "", "top_k": 5})
    assert response.status_code == 422
    assert "X-Request-ID" in response.headers


def test_unified_query_whitespace_only():
    response = client.post("/api/v1/query", json={"query": "    \t\n  ", "top_k": 5})
    assert response.status_code == 400
    assert response.json()["detail"] == "Query cannot be empty"
    assert "X-Request-ID" in response.headers


def test_unified_query_top_k_below_minimum():
    response = client.post("/api/v1/query", json={"query": "valid query", "top_k": 0})
    assert response.status_code == 422


def test_unified_query_top_k_above_maximum():
    response = client.post("/api/v1/query", json={"query": "valid query", "top_k": 25})
    assert response.status_code == 422


def test_unified_query_ollama_failure():
    with patch("backend.app.routers.query.llm_service") as mock_llm:
        mock_llm.generate.side_effect = Exception("Failed to communicate with local LLM (Ollama): Connection refused")
        response = client.post("/api/v1/query", json={"query": "hello world direct", "top_k": 5})
        assert response.status_code == 503
        assert "Failed to communicate with local LLM" in response.json()["detail"]
        assert "X-Request-ID" in response.headers


def test_unified_query_unexpected_internal_error():
    with patch("backend.app.routers.query.query_router") as mock_router:
        mock_router.route_query.side_effect = RuntimeError("Unexpected internal crash")
        response = client.post("/api/v1/query", json={"query": "test query", "top_k": 5})
        assert response.status_code == 500
        assert "An error occurred during query processing" in response.json()["detail"]
        assert "Traceback" not in response.json()["detail"]
        assert "X-Request-ID" in response.headers


# ---------------------------------------------------------
# 3. RAG Query (/api/v1/rag/query) Error & Boundary Tests
# ---------------------------------------------------------
def test_rag_query_missing_query():
    response = client.post("/api/v1/rag/query", json={"top_k": 5})
    assert response.status_code == 422
    assert "X-Request-ID" in response.headers


def test_rag_query_whitespace_only():
    response = client.post("/api/v1/rag/query", json={"query": "   \n\t   ", "top_k": 5})
    assert response.status_code == 400
    assert response.json()["detail"] == "Query cannot be empty"
    assert "X-Request-ID" in response.headers


def test_rag_query_top_k_below_minimum():
    response = client.post("/api/v1/rag/query", json={"query": "valid query", "top_k": -1})
    assert response.status_code == 422


def test_rag_query_top_k_above_maximum():
    response = client.post("/api/v1/rag/query", json={"query": "valid query", "top_k": 50})
    assert response.status_code == 422


def test_rag_query_unexpected_internal_error():
    with patch("backend.app.routers.rag.rag_service") as mock_rag:
        mock_rag.query.side_effect = RuntimeError("Fatal computation failure")
        response = client.post("/api/v1/rag/query", json={"query": "What is AI?", "top_k": 5})
        assert response.status_code == 500
        assert "An error occurred during RAG processing" in response.json()["detail"]
        assert "Traceback" not in response.json()["detail"]
        assert "X-Request-ID" in response.headers


# ---------------------------------------------------------
# 4. Search (/api/v1/search) Error & Boundary Tests
# ---------------------------------------------------------
def test_search_whitespace_query():
    response = client.post("/api/v1/search", json={"query": "   ", "top_k": 5})
    assert response.status_code == 400
    assert response.json()["detail"] == "Query cannot be empty"


def test_search_top_k_out_of_bounds():
    response = client.post("/api/v1/search", json={"query": "valid query", "top_k": 0})
    assert response.status_code == 422

    response_high = client.post("/api/v1/search", json={"query": "valid query", "top_k": 30})
    assert response_high.status_code == 422


# ---------------------------------------------------------
# 5. Documents (/api/v1/documents) Error Tests
# ---------------------------------------------------------
def test_documents_unsupported_file_type():
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("unsupported.xyz", b"some binary data", "application/octet-stream")}
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]
