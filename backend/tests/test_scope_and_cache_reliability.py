import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from backend.app.main import app
from backend.app.core.services import cache_service

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_cache():
    cache_service.clear()
    yield
    cache_service.clear()


# ---------------------------------------------------------------------------
# Scope Isolation Tests
# ---------------------------------------------------------------------------

def test_scope_isolation_global_doc_a_global():
    """
    Verifies that querying Global -> Document A -> Global produces isolated cache keys
    and does not leak document-scoped responses into global queries.
    """
    with patch("backend.app.routers.query.rag_service") as mock_rag:
        mock_rag.query.side_effect = [
            ("Global Answer 1", [{"source": "docA.txt", "doc_id": "docA", "score": 0.9}]),
            ("Doc A Scoped Answer", [{"source": "docA.txt", "doc_id": "docA", "score": 0.95}]),
            ("Global Answer 2", [{"source": "docB.txt", "doc_id": "docB", "score": 0.88}]),
        ]
        
        # 1. Global query
        res1 = client.post("/api/v1/query", json={"query": "What is in the reports?", "doc_id": None})
        assert res1.status_code == 200
        assert res1.json()["answer"] == "Global Answer 1"
        
        # 2. Scoped to docA
        res2 = client.post("/api/v1/query", json={"query": "What is in the reports?", "doc_id": "docA"})
        assert res2.status_code == 200
        assert res2.json()["answer"] == "Doc A Scoped Answer"
        
        # 3. Global query again (different cache key from docA)
        # Verify that docA scoped result is NOT returned for global query
        res3 = client.post("/api/v1/query", json={"query": "What is in the reports?", "doc_id": None})
        assert res3.status_code == 200
        assert res3.json()["answer"] == "Global Answer 1"  # cached global answer


def test_scope_isolation_doc_a_to_doc_b():
    """
    Verifies that querying Document A and then Document B for the exact same prompt
    executes separate RAG calls with separate cache entries.
    """
    with patch("backend.app.routers.query.rag_service") as mock_rag:
        mock_rag.query.side_effect = [
            ("Doc A Spec", [{"source": "docA.txt", "doc_id": "docA", "score": 0.9}]),
            ("Doc B Spec", [{"source": "docB.txt", "doc_id": "docB", "score": 0.9}]),
        ]
        
        resA = client.post("/api/v1/query", json={"query": "What are the specs?", "doc_id": "docA"})
        assert resA.status_code == 200
        assert resA.json()["answer"] == "Doc A Spec"
        assert resA.json()["sources"][0]["doc_id"] == "docA"
        
        resB = client.post("/api/v1/query", json={"query": "What are the specs?", "doc_id": "docB"})
        assert resB.status_code == 200
        assert resB.json()["answer"] == "Doc B Spec"
        assert resB.json()["sources"][0]["doc_id"] == "docB"
        
        assert mock_rag.query.call_count == 2


# ---------------------------------------------------------------------------
# Cache Lifecycle & Invalidation Tests
# ---------------------------------------------------------------------------

def test_cache_invalidation_on_clear():
    """
    Verifies that clearing cache immediately forces fresh execution.
    """
    with patch("backend.app.routers.query.rag_service") as mock_rag:
        mock_rag.query.side_effect = [
            ("First Response", [{"source": "docA.txt", "score": 0.9}]),
            ("Second Response after clear", [{"source": "docA.txt", "score": 0.9}]),
        ]
        
        # 1. First call (miss)
        res1 = client.post("/api/v1/query", json={"query": "What does the document say about Acme?"})
        assert res1.status_code == 200
        assert res1.json()["answer"] == "First Response"
        
        # 2. Second call (hit)
        res2 = client.post("/api/v1/query", json={"query": "What does the document say about Acme?"})
        assert res2.status_code == 200
        assert res2.json()["answer"] == "First Response"
        assert mock_rag.query.call_count == 1
        
        # 3. Clear cache
        cache_service.clear()
        
        # 4. Third call (fresh execution)
        res3 = client.post("/api/v1/query", json={"query": "What does the document say about Acme?"})
        assert res3.status_code == 200
        assert res3.json()["answer"] == "Second Response after clear"
        assert mock_rag.query.call_count == 2


def test_cache_document_invalidation():
    """
    Verifies that cache_service.invalidate_document(doc_id) selectively removes cached answers
    for that document while preserving global or other document caches.
    """
    with patch("backend.app.routers.query.rag_service") as mock_rag:
        mock_rag.query.side_effect = [
            ("Doc A Info", [{"source": "docA.txt", "doc_id": "docA", "score": 0.9}]),
            ("Doc B Info", [{"source": "docB.txt", "doc_id": "docB", "score": 0.9}]),
            ("Fresh Doc A Info", [{"source": "docA.txt", "doc_id": "docA", "score": 0.95}]),
        ]
        
        # Cache docA and docB queries
        client.post("/api/v1/query", json={"query": "Summarize the text", "doc_id": "docA"})
        client.post("/api/v1/query", json={"query": "Summarize the text", "doc_id": "docB"})
        assert mock_rag.query.call_count == 2
        
        # Invalidate only docA
        cache_service.invalidate_document("docA")
        
        # docB should still be cached (hit)
        resB = client.post("/api/v1/query", json={"query": "Summarize the text", "doc_id": "docB"})
        assert resB.json()["answer"] == "Doc B Info"
        assert mock_rag.query.call_count == 2
        
        # docA should be re-executed (miss)
        resA_fresh = client.post("/api/v1/query", json={"query": "Summarize the text", "doc_id": "docA"})
        assert resA_fresh.json()["answer"] == "Fresh Doc A Info"
        assert mock_rag.query.call_count == 3
