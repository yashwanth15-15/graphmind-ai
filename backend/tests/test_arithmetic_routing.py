import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from backend.app.main import app
from backend.app.routing.arithmetic import (
    evaluate_arithmetic,
    is_arithmetic,
    format_arithmetic_result,
    clean_arithmetic_query,
)
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import RouteType

client = TestClient(app)


# ---------------------------------------------------------
# Phase 2 & 4: Deterministic Arithmetic Evaluator Tests
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "query,expected_result",
    [
        ("2 + 2", 4),
        ("90 * 2", 180),
        ("90 *2", 180),
        ("90*2", 180),
        ("what is 90 * 2?", 180),
        ("what is 90*2 ?", 180),
        ("what is 20-2", 18),
        ("what is 20-2?", 18),
        ("100 / 4", 25),
        ("(10 + 5) * 2", 30),
        ("(20 + 5) * 2", 50),
        ("2 ** 10", 1024),
        ("2^10", 1024),
        ("calculate 100 / 4", 25),
        ("calculate 20 - 2", 18),
        ("calculate 90 * 2", 180),
        ("compute (10 + 5) * 2", 30),
        ("what is 100 / 4?", 25),
        ("90 % 7", 6),
        ("15.5 + 4.5", 20),
        ("3 * (4 + 2) / 2", 9),
        ("  90 * 2  ", 180),
        ("what is 2 * 2 ?", 4),
    ],
)
def test_arithmetic_evaluation_positive(query, expected_result):
    assert is_arithmetic(query) is True
    val = evaluate_arithmetic(query)
    assert val == expected_result
    formatted = format_arithmetic_result(val)
    assert formatted == str(expected_result)


@pytest.mark.parametrize(
    "query",
    [
        "what is the employee count in 2024?",
        "What is 20% employee attrition?",
        "What database does GraphMind AI use?",
        "sample document 20",
        "Summarize this document",
        "explain recursion",
        "hello",
        "2024",  # single number without operator
        "how to code in python",
        "according to the pdf, what is 2024 target?",
    ],
)
def test_arithmetic_evaluation_negative(query):
    assert is_arithmetic(query) is False
    assert evaluate_arithmetic(query) is None


# ---------------------------------------------------------
# Phase 8: Security Tests (Arbitrary code execution prevention)
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('whoami')",
        "open('file.txt')",
        "os.system('dir')",
        "lambda: 1",
        "[x for x in range(10)]",
        "eval('2+2')",
        "exec('pass')",
        "globals()",
        "__builtins__",
        "import sys; sys.exit()",
        "().__class__.__bases__[0].__subclasses__()",
        "10 / 0",  # ZeroDivisionError safe handling
        "2 ** 1000000000",  # Exponent limit DoS prevention
    ],
)
def test_arithmetic_security_rejection(malicious_expr):
    assert is_arithmetic(malicious_expr) is False
    assert evaluate_arithmetic(malicious_expr) is None


# ---------------------------------------------------------
# Phase 3: Router Priority Tests
# ---------------------------------------------------------

def test_query_router_arithmetic_priority():
    router = QueryRouter()
    
    # Arithmetic queries should route to DIRECT
    for q in ["90 * 2", "90*2", "what is 90 * 2?", "20 - 2", "100 / 4", "(10 + 5) * 2", "2^10"]:
        decision = router.route_query(q)
        assert decision.route == RouteType.DIRECT
        assert decision.confidence >= 0.8
        assert "explicit direct" in decision.reason

    # Normal document queries should still route to DOCUMENT
    doc_decision = router.route_query("What database does GraphMind AI use?")
    assert doc_decision.route == RouteType.DOCUMENT

    doc_decision_explicit = router.route_query("According to the uploaded document, what is the target?")
    assert doc_decision_explicit.route == RouteType.DOCUMENT


# ---------------------------------------------------------
# Phase 5 & 6: Endpoint API Contract & Document Scope Tests
# ---------------------------------------------------------

def test_endpoint_unified_query_arithmetic_no_doc_scope():
    """Verify arithmetic query returns direct deterministic answer without invoking LLM or RAG."""
    with patch("backend.app.routers.query.llm_service") as mock_llm, \
         patch("backend.app.routers.query.rag_service") as mock_rag:
        
        response = client.post("/api/v1/query", json={"query": "90 * 2", "top_k": 5})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "180"
        assert data["route_decision"]["route"] == "DIRECT"
        assert data["sources"] == []
        
        mock_llm.generate.assert_not_called()
        mock_rag.query.assert_not_called()


def test_endpoint_unified_query_arithmetic_with_doc_scope():
    """Verify arithmetic query returns direct answer even when document scope is provided."""
    with patch("backend.app.routers.query.llm_service") as mock_llm, \
         patch("backend.app.routers.query.rag_service") as mock_rag:
        
        response = client.post("/api/v1/query", json={"query": "what is 20 - 2?", "top_k": 5, "doc_id": "doc-123"})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "18"
        assert data["route_decision"]["route"] == "DIRECT"
        assert data["sources"] == []
        
        mock_llm.generate.assert_not_called()
        mock_rag.query.assert_not_called()


def test_endpoint_unified_query_document_query_preserved():
    """Verify normal document question still routes to RAG."""
    with patch("backend.app.routers.query.llm_service") as mock_llm, \
         patch("backend.app.routers.query.rag_service") as mock_rag:
        
        mock_rag.query.return_value = ("GraphMind uses Qdrant.", [{"source": "architecture.pdf", "text": "Qdrant"}])
        
        response = client.post("/api/v1/query", json={"query": "What database does GraphMind AI use?", "top_k": 5})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "GraphMind uses Qdrant."
        assert data["route_decision"]["route"] == "DOCUMENT"
        assert len(data["sources"]) == 1
        
        mock_rag.query.assert_called_once()
        mock_llm.generate.assert_not_called()
