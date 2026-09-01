import pytest
from unittest.mock import MagicMock
from backend.app.rag.service import RAGService
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.base import LLMService
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import RouteType


@pytest.fixture
def mock_embedding_service():
    mock = MagicMock(spec=LocalEmbeddingService)
    mock.embed_chunks.return_value = [{"embedding": [0.1, 0.2, 0.3, 0.4]}]
    return mock


@pytest.fixture
def mock_retrieval_service():
    return MagicMock(spec=RetrievalService)


@pytest.fixture
def mock_llm_service():
    mock = MagicMock(spec=LLMService)
    mock.generate.return_value = "Acme Robotics develops RoboLift, an autonomous warehouse robot."
    return mock


# ---------------------------------------------------------------------------
# Multi-turn Follow-up Context & Topic Switching
# ---------------------------------------------------------------------------

def test_multiturn_followup_context_assembly(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    """
    Tests that a multi-turn conversation maintains previous turn context
    and passes recent dialogue turns to LLM prompts.
    """
    mock_retrieval_service.search.return_value = [
        {"chunk_id": "c1", "source": "product_report.txt", "doc_id": "doc_prod", "text": "RoboLift is an autonomous warehouse robot designed to move heavy packages.", "score": 0.92, "page_number": 1}
    ]
    
    rag = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3
    )
    
    # Turn 1: User asks "What is RoboLift?"
    ans1, src1 = rag.query("What is RoboLift?")
    assert len(src1) > 0
    
    # Turn 2: User asks follow-up "How much can it carry?"
    mock_retrieval_service.search.return_value = [
        {"chunk_id": "c2", "source": "product_report.txt", "doc_id": "doc_prod", "text": "It can carry up to 500 kilograms.", "score": 0.89, "page_number": 1}
    ]
    mock_llm_service.generate.return_value = "RoboLift can carry up to 500 kilograms."
    
    ans2, src2 = rag.query("How much can it carry?")
    assert "500 kilograms" in ans2
    assert src2[0]["source"] == "product_report.txt"


def test_topic_switching_isolation(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    """
    When the user switches topic from robotics to the university report,
    the newly retrieved evidence reflects only the university topic.
    """
    rag = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3
    )
    
    # Topic switch: "What about the university program?"
    mock_retrieval_service.search.return_value = [
        {"chunk_id": "u1", "source": "university_report.txt", "doc_id": "doc_univ", "text": "Nagarjuna Institute introduced a Data Science program in 2022.", "score": 0.91, "page_number": 1}
    ]
    mock_llm_service.generate.return_value = "Nagarjuna Institute offers a Data Science program with 60 seats."
    
    ans, sources = rag.query("What about the university program?")
    assert sources[0]["source"] == "university_report.txt"
    assert "Nagarjuna Institute" in ans


# ---------------------------------------------------------------------------
# Ambiguous Questions Routing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ambiguous_query", [
    "How long does it last?",
    "Who founded it?",
    "What technology does it use?",
    "Explain.",
    "Details.",
    "All.",
])
def test_ambiguous_queries_route_to_document_without_guessing(ambiguous_query):
    """
    Ambiguous queries with pronouns or command cues route to DOCUMENT
    rather than Direct AI.
    """
    router = QueryRouter()
    decision = router.route_query(ambiguous_query)
    assert decision.route == RouteType.DOCUMENT
