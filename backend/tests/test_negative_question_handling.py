"""
Phase 3 Regression Tests — Negative / Existence / Contradiction Question Handling

Tests cover:
1.  test_supported_positive_claim          — LLM confirms claim; citation present
2.  test_contradicted_claim_answer         — LLM says "No. X is Y"; citation retained
3.  test_unsupported_claim_no_evidence     — entity present but specific value absent
4.  test_multi_document_contradiction      — two sources disagree; both cited
5.  test_explicit_evidence_request         — "What evidence says X?"; sources cited
6.  test_no_evidence_case                  — entity entirely absent; honest refusal, no citations
7.  test_negative_intent_classification    — intent == NEGATIVE_QUESTION for yes/no forms
8.  test_negative_query_normalization      — normalized_query strips interrogative framing
9.  test_is_refusal_answer_guard           — "No. Battery is 10 hours." is NOT a refusal
"""

import pytest
from unittest.mock import MagicMock

from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.base import LLMService
from backend.app.rag.service import RAGService, is_refusal_answer
from backend.app.routing.intent import IntentClassifier, _normalize_negative_query
from backend.app.routing.models import QueryIntent, RetrievalStrategy
from backend.app.core.services import cache_service
from backend.app.observability.metrics import trace_context


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rag(llm_answer: str, retrieval_chunks: list) -> RAGService:
    """Build a minimal RAGService with mocked dependencies."""
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_embed.embed_chunks.return_value = [{"embedding": [0.1] * 384}]

    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = retrieval_chunks

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate.return_value = llm_answer

    svc = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.3,
    )
    return svc


def _chunk(text: str, source: str, score: float = 0.85, doc_id: str = "doc_01") -> dict:
    return {
        "score": score,
        "text": text,
        "source": source,
        "page_number": 1,
        "chunk_index": 0,
        "doc_id": doc_id,
        "chunk_id": f"{doc_id}_c0",
    }


@pytest.fixture(autouse=True)
def clear_cache():
    cache_service.clear()
    yield
    cache_service.clear()


# ---------------------------------------------------------------------------
# Test 1: Supported Positive Claim
# ---------------------------------------------------------------------------
def test_supported_positive_claim():
    """
    If the document confirms the claim in the question the answer should
    affirm it and keep the citation.
    """
    rag = _make_rag(
        llm_answer="Yes. According to the product report, the robot uses lidar sensors and cameras.",
        retrieval_chunks=[
            _chunk(
                "The robot uses lidar sensors and cameras for navigation.",
                "product_report.txt",
                score=0.88,
                doc_id="doc_product",
            )
        ],
    )
    trace_context.set({})
    answer, sources = rag.query("Does the robot use lidar sensors?")

    assert "lidar" in answer.lower() or "yes" in answer.lower(), (
        f"Expected affirmative answer mentioning lidar, got: '{answer}'"
    )
    assert not is_refusal_answer(answer), "Affirmative answer must not be flagged as refusal"
    assert len(sources) >= 1
    assert sources[0]["source"] == "product_report.txt"


# ---------------------------------------------------------------------------
# Test 2: Contradicted Claim — Citation Must Be Retained
# ---------------------------------------------------------------------------
def test_contradicted_claim_answer():
    """
    When the LLM correctly contradicts a false premise (starts with 'No.'),
    is_refusal_answer() must return False and citations must be kept.
    """
    rag = _make_rag(
        llm_answer="No. The available documentation states a 10-hour battery life, not 20 hours.",
        retrieval_chunks=[
            _chunk(
                "The robot has a battery life of 10 hours.",
                "product_report.txt",
                score=0.90,
                doc_id="doc_product",
            )
        ],
    )
    trace_context.set({})
    answer, sources = rag.query("Does the robot have a 20-hour battery?")

    assert "no" in answer.lower(), f"Expected 'No' in answer, got: '{answer}'"
    assert "10" in answer, f"Expected actual value '10' in answer, got: '{answer}'"
    assert not is_refusal_answer(answer), "'No. X is Y' must NOT be classified as a refusal"
    assert len(sources) >= 1, "Citation must be retained for contradicted-claim answers"
    assert sources[0]["source"] == "product_report.txt"


# ---------------------------------------------------------------------------
# Test 3: Unsupported Claim — Insufficient Evidence
# ---------------------------------------------------------------------------
def test_unsupported_claim_no_evidence():
    """
    When a specific claim is never discussed in the documents, RAGService
    returns the standard fallback with no citations.
    """
    rag = _make_rag(
        llm_answer="I cannot find the answer to this question in the uploaded documents.",
        retrieval_chunks=[],  # No chunks retrieved for an entirely absent claim
    )
    trace_context.set({})
    answer, sources = rag.query("Is there evidence that the robot has a 5-year warranty?")

    # RAGService returns the fallback when no chunks are retrieved
    assert "cannot find" in answer.lower() or "not" in answer.lower(), (
        f"Expected fallback/refusal, got: '{answer}'"
    )
    assert len(sources) == 0, "No citations when there is no supporting evidence"


# ---------------------------------------------------------------------------
# Test 4: Multi-Document Contradiction — Both Sources Cited
# ---------------------------------------------------------------------------
def test_multi_document_contradiction():
    """
    When two documents disagree on a fact, both sources must be cited.
    """
    rag = _make_rag(
        llm_answer=(
            "The specification document lists a battery life of 12 hours "
            "while the lab report states only 10 hours."
        ),
        retrieval_chunks=[
            _chunk(
                "Battery life specification is 12 hours.",
                "product_report.txt",
                score=0.88,
                doc_id="doc_product",
            ),
            _chunk(
                "Lab test shows battery life is only 10 hours.",
                "lab_report.txt",
                score=0.85,
                doc_id="doc_lab",
            ),
        ],
    )
    trace_context.set({})
    answer, sources = rag.query("Is there a conflict on battery life between the documents?")

    assert ("12" in answer or "10" in answer), f"Expected numeric values in answer, got: '{answer}'"
    assert not is_refusal_answer(answer)
    assert len(sources) == 2, f"Expected 2 citations, got {len(sources)}"
    assert {s["source"] for s in sources} == {"product_report.txt", "lab_report.txt"}


# ---------------------------------------------------------------------------
# Test 5: Explicit Evidence Request
# ---------------------------------------------------------------------------
def test_explicit_evidence_request():
    """
    "What evidence says X?" phrasing should retrieve relevant chunks
    and cite the source.
    """
    rag = _make_rag(
        llm_answer=(
            "The product report states: 'The robot has a battery life of 10 hours.' "
            "This is the only relevant passage."
        ),
        retrieval_chunks=[
            _chunk(
                "The robot has a battery life of 10 hours.",
                "product_report.txt",
                score=0.91,
                doc_id="doc_product",
            )
        ],
    )
    trace_context.set({})
    answer, sources = rag.query("What evidence says the robot has a 10-hour battery?")

    assert "10" in answer, f"Expected '10' in answer, got: '{answer}'"
    assert not is_refusal_answer(answer)
    assert len(sources) >= 1
    assert sources[0]["source"] == "product_report.txt"


# ---------------------------------------------------------------------------
# Test 6: No-Evidence Case — Entity Entirely Absent
# ---------------------------------------------------------------------------
def test_no_evidence_case():
    """
    When an entity is entirely absent from the corpus the system returns a
    fallback with no citations.
    """
    rag = _make_rag(
        llm_answer="I cannot find the answer to this question in the uploaded documents.",
        retrieval_chunks=[],  # Nothing retrieved for an absent entity
    )
    trace_context.set({})
    answer, sources = rag.query("Is there evidence that Google is mentioned in the documents?")

    assert "cannot" in answer.lower() or "not" in answer.lower() or is_refusal_answer(answer), (
        f"Expected refusal/fallback, got: '{answer}'"
    )
    assert len(sources) == 0, f"Expected 0 citations, got {len(sources)}"


# ---------------------------------------------------------------------------
# Test 7: Intent Classification — NEGATIVE_QUESTION
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "Does the robot use radar?",
    "Did the company start in 2019?",
    "Is the battery life 20 hours?",
    "Is lidar mentioned in the product report?",
    "Is there evidence that the payload is 1000 kg?",
    "Does the document say the company has 500 employees?",
    "What evidence says the payload is 1000 kilograms?",
    "Is it true that the company was founded in 2020?",
    "Was the company founded in 2019?",
    "Were any sensors mentioned?",
])
def test_negative_intent_classification(query):
    """All canonical negative/existence/contradiction forms must map to NEGATIVE_QUESTION."""
    classifier = IntentClassifier()
    parsed = classifier.classify(query)
    assert parsed.intent == QueryIntent.NEGATIVE_QUESTION, (
        f"Expected NEGATIVE_QUESTION for query '{query}', got {parsed.intent}"
    )
    assert parsed.requires_retrieval is True
    assert parsed.retrieval_strategy == RetrievalStrategy.VECTOR_SEARCH


# ---------------------------------------------------------------------------
# Test 8: Negative Query Normalization
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("original,expected_fragment", [
    ("Does the robot have a 20-hour battery?", "robot"),
    ("Is there evidence that the company was founded in 2020?", "company"),
    ("Was the company founded in 2019?", "company"),
    ("What evidence says the robot has a 10-hour battery?", "robot"),
])
def test_negative_query_normalization(original, expected_fragment):
    """
    The normalized query should strip leading interrogative framing so the
    retrieval embedding focuses on the subject/property.
    """
    normalized = _normalize_negative_query(original)
    # The normalized form must still contain the core entity/subject
    assert expected_fragment.lower() in normalized.lower(), (
        f"Expected '{expected_fragment}' in normalized query '{normalized}' "
        f"(original: '{original}')"
    )


# ---------------------------------------------------------------------------
# Test 9: is_refusal_answer Guard for Valid Negative Answers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("answer", [
    "No. The available documentation states a 10-hour battery life.",
    "No, the product report says the battery lasts 10 hours, not 20.",
    "Yes. According to the product report, the robot uses lidar sensors.",
    "Yes, the company was founded in 2018, not 2020.",
    "No. The document states the employee count is 120, not 500.",
    "Yes. The climate report mentions Visakhapatnam coastal weather.",
])
def test_is_refusal_answer_guard(answer):
    """
    Evidence-based negative/positive answers starting with 'No.' or 'Yes.'
    must NOT be classified as refusals — they contain factual content and
    their citations must be preserved.
    """
    assert not is_refusal_answer(answer), (
        f"is_refusal_answer() incorrectly flagged a valid evidence-based answer: '{answer}'"
    )
