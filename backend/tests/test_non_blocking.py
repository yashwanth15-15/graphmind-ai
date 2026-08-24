import pytest
import threading
import asyncio
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core import services
from backend.app.services.vector_store import QdrantService
from backend.app.routers import rag, query, search, documents

@pytest.fixture
def client():
    return TestClient(app)

@pytest.fixture
def mem_qdrant():
    return QdrantService(location=":memory:", collection_name="test_non_blocking_col", vector_size=384)

def test_rag_query_dispatched_to_worker_thread(client, monkeypatch):
    """Verify that rag_service.query executes on a worker thread distinct from the event loop thread."""
    caller_threads = []

    orig_query = services.rag_service.query
    def mock_query(*args, **kwargs):
        caller_threads.append(threading.current_thread().name)
        return "Test non-blocking answer", [
            {"source": "test.txt", "page_number": 1, "chunk_index": 0, "score": 0.95, "document_type": "txt"}
        ]

    monkeypatch.setattr(services.rag_service, "query", mock_query)
    services.cache_service.clear()

    response = client.post("/api/v1/rag/query", json={"query": "test non-blocking execution", "top_k": 3})
    assert response.status_code == 200
    assert response.json()["answer"] == "Test non-blocking answer"
    assert len(caller_threads) == 1
    assert "ThreadPoolExecutor" in caller_threads[0] or "asyncio" in caller_threads[0]

def test_direct_query_dispatched_to_worker_thread(client, monkeypatch):
    """Verify that llm_service.generate for direct queries executes on a worker thread."""
    caller_threads = []

    def mock_generate(system_prompt: str, user_prompt: str) -> str:
        caller_threads.append(threading.current_thread().name)
        return "Hello! I am ready to help."

    monkeypatch.setattr(services.llm_service, "generate", mock_generate)
    services.cache_service.clear()

    response = client.post("/api/v1/query", json={"query": "hello there"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Hello! I am ready to help."
    assert len(caller_threads) == 1
    assert "ThreadPoolExecutor" in caller_threads[0] or "asyncio" in caller_threads[0]

def test_search_dispatched_to_worker_thread(client, monkeypatch, mem_qdrant):
    """Verify that search embedding and Qdrant retrieval execute on worker threads."""
    monkeypatch.setattr(services, "qdrant_service", mem_qdrant)
    monkeypatch.setattr(search, "qdrant_service", mem_qdrant)

    embed_threads = []
    search_threads = []

    orig_embed = services.embedding_service.embed_chunks
    def mock_embed(chunks):
        embed_threads.append(threading.current_thread().name)
        return [{"embedding": [0.1] * 384}]

    orig_search = mem_qdrant.search
    def mock_search(*args, **kwargs):
        search_threads.append(threading.current_thread().name)
        return []

    monkeypatch.setattr(services.embedding_service, "embed_chunks", mock_embed)
    monkeypatch.setattr(mem_qdrant, "search", mock_search)

    response = client.post("/api/v1/search", json={"query": "search non blocking"})
    assert response.status_code == 200
    assert len(embed_threads) == 1
    assert len(search_threads) == 1
    assert "ThreadPoolExecutor" in embed_threads[0] or "asyncio" in embed_threads[0]
    assert "ThreadPoolExecutor" in search_threads[0] or "asyncio" in search_threads[0]

def test_exception_propagation_llm_unavailable_503(client, monkeypatch):
    """Verify that 503 is cleanly raised when Ollama communication fails in a worker thread."""
    def mock_query(*args, **kwargs):
        raise Exception("Failed to communicate with local LLM: connection refused")

    monkeypatch.setattr(services.rag_service, "query", mock_query)
    services.cache_service.clear()

    response = client.post("/api/v1/rag/query", json={"query": "failing query"})
    assert response.status_code == 503
    assert "Failed to communicate with local LLM" in response.json()["detail"]

def test_exception_propagation_general_error_500(client, monkeypatch):
    """Verify that 500 is cleanly raised when an unexpected error occurs in a worker thread."""
    def mock_query(*args, **kwargs):
        raise RuntimeError("Unexpected internal crash")

    monkeypatch.setattr(services.rag_service, "query", mock_query)
    services.cache_service.clear()

    response = client.post("/api/v1/rag/query", json={"query": "crashing query"})
    assert response.status_code == 500
    assert "An error occurred during RAG processing" in response.json()["detail"]

def test_shared_singletons_preserved():
    """Verify that all routers preserve identity with core.services singletons."""
    assert documents.embedding_service is services.embedding_service
    assert search.embedding_service is services.embedding_service
    assert rag.embedding_service is services.embedding_service
    assert query.embedding_service is services.embedding_service
    assert rag.cache_service is query.cache_service
    assert rag.rag_service is query.rag_service
