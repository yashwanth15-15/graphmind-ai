import pytest
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import RouteType

@pytest.fixture
def router():
    return QueryRouter()

def test_route_direct_queries(router):
    queries = [
        "hello",
        "what is 2 + 2?",
        "explain recursion",
        "write a python function",
        "how to code"
    ]
    for q in queries:
        decision = router.route_query(q)
        assert decision.route == RouteType.DIRECT
        assert decision.confidence == 0.8
        assert "explicit direct" in decision.reason

def test_route_document_queries(router):
    queries = [
        "what does the uploaded document say about GraphMind?",
        "according to the pdf, what is X?",
        "summarize the text",
        "what is mentioned in chapter 3?"
    ]
    for q in queries:
        decision = router.route_query(q)
        assert decision.route == RouteType.DOCUMENT
        assert decision.confidence == 0.9
        assert "document-related keywords" in decision.reason

def test_route_ambiguous_queries(router):
    queries = [
        "what is this?",
        "can you explain X?",
        "who is the author?"
    ]
    for q in queries:
        decision = router.route_query(q)
        assert decision.route == RouteType.DOCUMENT
        assert decision.confidence == 0.5
        assert "ambiguous" in decision.reason

def test_route_precedence(router):
    # 'write a python function' (DIRECT) vs 'document' (DOCUMENT) -> should be DIRECT
    decision = router.route_query("write a python function to parse a document")
    assert decision.route == RouteType.DIRECT
    assert decision.confidence == 0.8

def test_route_empty_query(router):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        router.route_query("   ")
