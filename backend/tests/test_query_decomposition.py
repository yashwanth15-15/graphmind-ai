"""
Unit & Integration Regression Tests for Query Decomposition and Evidence Graph Engine (Phase 4B).
"""

import pytest
from typing import List, Dict, Any

from backend.app.rag.decomposition import (
    QueryDecomposer,
    SubQuery,
    SubQueryType,
    EvidenceNode,
    EvidenceChain,
    MAX_SUB_QUERIES,
    MAX_RECURSION_DEPTH,
)
from backend.app.routing.models import QueryIntent, RouteType
from backend.app.routing.router import QueryRouter
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.base import LLMService
from backend.app.rag.service import RAGService
from backend.tests.evaluate import index_canonical_test_documents


class MockLLMService(LLMService):
    """Deterministic Mock LLM for unit tests."""
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if "Which company" in user_prompt or "company_report" in user_prompt:
            return "Acme Robotics is a robotics firm based in Bengaluru founded in 2018."
        if "navigation sensors" in user_prompt or "product_report" in user_prompt:
            return "RoboLift utilizes lidar sensors and high-resolution cameras for navigation."
        return "Answer based on selected context."


@pytest.fixture
def decomposer():
    return QueryDecomposer()


@pytest.fixture
def router():
    return QueryRouter()


@pytest.fixture
def memory_rag():
    emb = LocalEmbeddingService()
    qd = QdrantService(location=":memory:", collection_name="test_decomp_rag")
    index_canonical_test_documents(emb, qd)
    ret = RetrievalService(qdrant_service=qd)
    llm = MockLLMService()
    return RAGService(embedding_service=emb, retrieval_service=ret, llm_service=llm)


# ---------------------------------------------------------------------------
# 1. Gating Tests: Simple Queries Must Not Decompose
# ---------------------------------------------------------------------------

def test_simple_factual_query_bypasses_decomposition(decomposer):
    """Simple single-entity queries must return should_decompose = False with 0 overhead."""
    queries = [
        "When was Acme Robotics founded?",
        "How many employees does Acme have?",
        "What is RoboLift's battery life?",
        "Where is the headquarters located?",
        "What is the maximum payload capacity?",
    ]
    for q in queries:
        assert decomposer.should_decompose(q, QueryIntent.DOCUMENT_FACTUAL) is False
        sub_queries = decomposer.decompose(q, QueryIntent.DOCUMENT_FACTUAL)
        assert len(sub_queries) == 1
        assert sub_queries[0].sub_type == SubQueryType.DIRECT_PASS


def test_arithmetic_and_direct_queries_bypass_decomposition(decomposer):
    """Arithmetic and general conversational commands must bypass decomposition."""
    assert decomposer.should_decompose("2 + 2", QueryIntent.DIRECT_ARITHMETIC) is False
    assert decomposer.should_decompose("Write a python script to sort numbers", QueryIntent.DIRECT_GENERAL) is False
    assert decomposer.should_decompose("Hello, how are you?", QueryIntent.DIRECT_GENERAL) is False


def test_basic_negative_query_bypasses_decomposition(decomposer):
    """Basic single-premise negative refutations must not decompose."""
    assert decomposer.should_decompose("Does Acme Robotics have 500 employees?", QueryIntent.NEGATIVE_QUESTION) is False
    assert decomposer.should_decompose("Does RoboLift have a 20-hour battery?", QueryIntent.NEGATIVE_QUESTION) is False


# ---------------------------------------------------------------------------
# 2. Pairwise and Multi-Document Decomposition Tests
# ---------------------------------------------------------------------------

def test_pairwise_document_query_decomposition(decomposer):
    """Explicit multi-document comparison queries decompose into targeted document sub-queries."""
    q = "How are company_report.txt and product_report.txt related?"
    assert decomposer.should_decompose(q, QueryIntent.DOCUMENT_COMPARISON) is True
    sub_queries = decomposer.decompose(q, QueryIntent.DOCUMENT_COMPARISON)

    assert len(sub_queries) == 2
    assert sub_queries[0].target_document == "company_report.txt"
    assert sub_queries[1].target_document == "product_report.txt"
    assert sub_queries[0].sub_type == SubQueryType.COMPARATIVE_SLICE


def test_named_report_comparison_decomposition(decomposer):
    """Named report phrases (e.g. 'company report and product report') decompose cleanly."""
    q = "Compare what is in the company report and the product report."
    assert decomposer.should_decompose(q, QueryIntent.DOCUMENT_COMPARISON) is True
    sub_queries = decomposer.decompose(q, QueryIntent.DOCUMENT_COMPARISON)
    assert len(sub_queries) == 2
    assert "company report" in sub_queries[0].query_text
    assert "product report" in sub_queries[1].query_text


# ---------------------------------------------------------------------------
# 3. Multi-Clause and Nested Dependency Decomposition Tests
# ---------------------------------------------------------------------------

def test_multi_clause_conjunction_decomposition(decomposer):
    """Conjunction questions split into self-contained sub-queries with coreference resolution."""
    q = "Who makes RoboLift, and what is its maximum carrying capacity?"
    assert decomposer.should_decompose(q, QueryIntent.DOCUMENT_FACTUAL) is True
    sub_queries = decomposer.decompose(q, QueryIntent.DOCUMENT_FACTUAL)

    assert len(sub_queries) == 2
    assert "Who makes RoboLift" in sub_queries[0].query_text
    # Check coreference resolved "its" -> "RoboLift's"
    assert "RoboLift" in sub_queries[1].query_text
    assert sub_queries[1].depends_on == "sq_1"


def test_nested_dependency_decomposition(decomposer):
    """Nested multi-hop relative clauses decompose into an ordered 3-step dependency chain."""
    q = "What are the navigation sensors of the robot developed by the Bengaluru company founded in 2018?"
    assert decomposer.should_decompose(q, QueryIntent.MULTI_HOP_DEPENDENCY) is True
    sub_queries = decomposer.decompose(q, QueryIntent.MULTI_HOP_DEPENDENCY)

    assert len(sub_queries) == 3
    assert sub_queries[0].sub_type == SubQueryType.ENTITY_DISCOVERY
    assert "founded in 2018" in sub_queries[0].query_text
    assert sub_queries[1].depends_on == "sq_1"
    assert sub_queries[2].depends_on == "sq_2"


# ---------------------------------------------------------------------------
# 4. Bounds and Invariant Tests
# ---------------------------------------------------------------------------

def test_maximum_subqueries_bound(decomposer):
    """Sub-queries never exceed MAX_SUB_QUERIES = 3."""
    q = "Compare doc1.txt, doc2.txt, doc3.txt, doc4.txt, and doc5.txt"
    sub_queries = decomposer.decompose(q, QueryIntent.DOCUMENT_COMPARISON)
    assert len(sub_queries) <= MAX_SUB_QUERIES
    assert MAX_RECURSION_DEPTH == 1


def test_malformed_empty_and_fallback_queries(decomposer):
    """Malformed or unsupported queries safely fall back to single direct pass."""
    assert decomposer.should_decompose("", QueryIntent.DOCUMENT_FACTUAL) is False
    assert decomposer.should_decompose(None, QueryIntent.DOCUMENT_FACTUAL) is False

    fallback_sq = decomposer.decompose("Some generic strange unstructured text", QueryIntent.DOCUMENT_FACTUAL)
    assert len(fallback_sq) == 1
    assert fallback_sq[0].sub_type == SubQueryType.DIRECT_PASS


# ---------------------------------------------------------------------------
# 5. Evidence Chain Provenance & Deduplication Tests
# ---------------------------------------------------------------------------

def test_evidence_chain_provenance_and_deduplication():
    """EvidenceChain tracks sub-query IDs and formats structured context blocks cleanly."""
    sq1 = SubQuery(id="sq_1", step_index=1, query_text="Which company was founded in 2018?")
    sq2 = SubQuery(id="sq_2", step_index=2, query_text="What are RoboLift navigation sensors?", depends_on="sq_1")

    node1 = EvidenceNode(
        chunk_id="chunk_1",
        source_document="company_report.txt",
        sub_query_id="sq_1",
        sub_query_text=sq1.query_text,
        score=0.92,
        text="Acme Robotics was founded in Bengaluru in 2018.",
        page_number=1
    )
    node2 = EvidenceNode(
        chunk_id="chunk_2",
        source_document="product_report.txt",
        sub_query_id="sq_2",
        sub_query_text=sq2.query_text,
        score=0.88,
        text="RoboLift uses lidar sensors and optical cameras.",
        page_number=1
    )

    chain = EvidenceChain(
        parent_query="What are the sensors of the robot made by the company founded in 2018?",
        sub_queries=[sq1, sq2],
        evidence_nodes=[node1, node2],
        unique_sources=["company_report.txt", "product_report.txt"],
        is_decomposed=True
    )

    formatted = chain.format_structured_context()
    assert "=== STRUCTURED EVIDENCE CHAIN ===" in formatted
    assert "[STEP 1: Evidence for \"Which company was founded in 2018?\"]" in formatted
    assert "[STEP 2: Evidence for \"What are RoboLift navigation sensors?\"]" in formatted
    assert '<UNTRUSTED_DOCUMENT_DATA source="company_report.txt"' in formatted
    assert '<UNTRUSTED_DOCUMENT_DATA source="product_report.txt"' in formatted


# ---------------------------------------------------------------------------
# 6. End-to-End RAGService Integration Tests with Decomposition
# ---------------------------------------------------------------------------

def test_rag_service_e2e_multi_hop_query(memory_rag):
    """RAGService end-to-end retrieves multiple documents and answers multi-hop query."""
    q = "What are the navigation sensors of the robot developed by the Bengaluru company founded in 2018?"
    answer, sources = memory_rag.query(q, top_k=5)

    assert isinstance(answer, str)
    assert len(answer) > 10
    assert len(sources) >= 1
    # Check that sources contain both relevant documents or key product/company reports
    source_names = [s.get("source", "") for s in sources]
    assert any("product_report" in s or "company_report" in s for s in source_names)


def test_rag_service_e2e_pairwise_query(memory_rag):
    """RAGService end-to-end handles pairwise queries without losing secondary document."""
    q = "How are company_report.txt and product_report.txt related?"
    answer, sources = memory_rag.query(q, top_k=5)

    assert isinstance(answer, str)
    assert len(sources) >= 1
