import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.base import LLMService
from backend.app.rag.service import RAGService, is_refusal_answer
from backend.app.core.services import cache_service
from backend.app.observability.metrics import trace_context

client = TestClient(app)

@pytest.fixture(autouse=True)
def clear_cache():
    cache_service.clear()
    yield
    cache_service.clear()


# ---------------------------------------------------------------------------
# Test 1: Grounded answer generation for entity query (Bug 2 regression)
# ---------------------------------------------------------------------------
def test_grounded_answer_for_entity_query():
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_embed.embed_chunks.return_value = [{"embedding": [0.1] * 384}]
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)

    # Retrieval returns GraphMind evidence
    mock_retrieval.search.return_value = [
        {
            "score": 0.85,
            "text": "GraphMind AI uses Qdrant for vector similarity search.",
            "source": "sample_index.txt",
            "page_number": 1,
            "chunk_index": 0,
            "doc_id": "doc_graphmind",
        }
    ]

    mock_llm.generate.return_value = "GraphMind AI is a system that uses Qdrant for vector similarity search."

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.3,
    )

    trace_context.set({})
    answer, sources = rag_service.query("what is graph mind")

    assert len(sources) == 1
    assert sources[0]["source"] == "sample_index.txt"
    assert "GraphMind" in answer
    assert not is_refusal_answer(answer)
    mock_llm.generate.assert_called_once()


# ---------------------------------------------------------------------------
# Test 2: Refusal answer clears citations (Citation Consistency Rule)
# ---------------------------------------------------------------------------
def test_refusal_clears_citations():
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_embed.embed_chunks.return_value = [{"embedding": [0.1] * 384}]
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)

    # Retrieval returns resume chunk
    mock_retrieval.search.return_value = [
        {
            "score": 0.75,
            "text": "Bankapalli Yashwanth, B.Tech CSE, CGPA 8.6/10.",
            "source": "resume.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "doc_id": "doc_resume",
        }
    ]

    # LLM refuses because salary is missing
    mock_llm.generate.return_value = "I cannot find the answer to this question in the uploaded documents."

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.3,
    )

    trace_context.set({})
    answer, sources = rag_service.query("What is Yashwanth's salary?")

    # Citations MUST be empty when LLM refuses
    assert len(sources) == 0
    assert answer == "I cannot find the answer to this question in the uploaded documents."


# ---------------------------------------------------------------------------
# Test 3: Multi-document comparison synthesis (Bug 1 regression & comparison variants)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("query_text", [
    "Compare information across documents",
    "Compare the documents",
    "What are the differences?",
    "What do these documents have in common?",
    "Compare company_report.txt and product_report.txt",
    "Summarize all uploaded documents",
])
def test_multi_document_comparison_synthesis_variants(query_text):
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)

    mock_retrieval.list_indexed_documents.return_value = [
        {"doc_id": "doc_climate", "filename": "climate_report.txt"},
        {"doc_id": "doc_company", "filename": "company_report.txt"},
        {"doc_id": "doc_product", "filename": "product_report.txt"},
    ]

    mock_retrieval.get_document_chunks.side_effect = lambda doc_id, limit: [
        {
            "score": 1.0,
            "text": f"Detailed content from {doc_id}.",
            "source": f"{doc_id}.txt",
            "page_number": 1,
            "chunk_index": 0,
            "doc_id": doc_id,
            "chunk_id": f"{doc_id}_c0",
        }
    ]

    mock_retrieval.search.return_value = [
        {"score": 0.9, "text": "Detailed content from doc_company.", "source": "company_report.txt", "doc_id": "doc_company", "page_number": 1, "chunk_index": 0},
        {"score": 0.88, "text": "Detailed content from doc_product.", "source": "product_report.txt", "doc_id": "doc_product", "page_number": 1, "chunk_index": 0},
    ]

    mock_llm.generate.return_value = (
        "| Document | Domain | Main Subject | Key Information |\n"
        "| company_report.txt | Business | Acme Robotics | Warehouse robots |\n"
        "| product_report.txt | Technical | RoboLift | 500kg payload |\n\n"
        "### Key Differences\n"
        "- company_report covers organization history while product_report details hardware specs.\n\n"
        "### Notable Relationships\n"
        "- Both documents share the Acme Robotics and RoboLift entities."
    )

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.2,
    )

    trace_context.set({})
    answer, sources = rag_service.query(query_text)

    assert len(sources) >= 2
    assert "company_report" in answer
    assert not is_refusal_answer(answer)
    assert "there is nothing to compare" not in answer.lower()
    assert "no overlapping or directly comparable" not in answer.lower()

    # Check prompt passed to LLM has non-contradictory comparison / synthesis instructions
    called_prompt = mock_llm.generate.call_args[1]["system_prompt"].lower()
    assert "comparative analysis" in called_prompt or "document comparison" in called_prompt or "structured comparison" in called_prompt or "comprehensive summary" in called_prompt
    assert "shared entity" in called_prompt or "shared entities" in called_prompt or "comprehensive summary" in called_prompt


# ---------------------------------------------------------------------------
# Test 4: Cache state isolation (Query A -> Query B -> Query A)
# ---------------------------------------------------------------------------
def test_cache_state_isolation():
    with patch("backend.app.routers.query.rag_service") as mock_rag:
        mock_rag.query.side_effect = [
            ("Answer for Query A", [{"source": "docA.txt", "doc_id": "docA", "score": 0.9, "page_number": 1, "chunk_index": 0, "document_type": "txt"}]),
            ("Answer for Query B", [{"source": "docB.txt", "doc_id": "docB", "score": 0.8, "page_number": 1, "chunk_index": 0, "document_type": "txt"}]),
        ]

        # First call: Query A
        res_a1 = client.post("/api/v1/query", json={"query": "What does the document say about topic A?"})
        assert res_a1.status_code == 200
        data_a1 = res_a1.json()
        assert data_a1["answer"] == "Answer for Query A"
        assert data_a1["sources"][0]["doc_id"] == "docA"

        # Second call: Query B
        res_b = client.post("/api/v1/query", json={"query": "What does the document say about topic B?"})
        assert res_b.status_code == 200
        data_b = res_b.json()
        assert data_b["answer"] == "Answer for Query B"
        assert data_b["sources"][0]["doc_id"] == "docB"

        # Third call: Query A again (cached)
        res_a2 = client.post("/api/v1/query", json={"query": "What does the document say about topic A?"})
        assert res_a2.status_code == 200
        data_a2 = res_a2.json()
        assert data_a2["answer"] == "Answer for Query A"
        assert data_a2["sources"][0]["doc_id"] == "docA"

        # RAG service should only be called twice (once for A, once for B)
        assert mock_rag.query.call_count == 2


# ---------------------------------------------------------------------------
# Test 5: Scope isolation (Global vs Document A vs Document B)
# ---------------------------------------------------------------------------
def test_document_scope_isolation():
    with patch("backend.app.routers.query.rag_service") as mock_rag:
        mock_rag.query.side_effect = [
            # Global query
            ("Global synthesis", [
                {"source": "docA.txt", "doc_id": "docA", "score": 0.9, "page_number": 1, "chunk_index": 0, "document_type": "txt"},
                {"source": "docB.txt", "doc_id": "docB", "score": 0.85, "page_number": 1, "chunk_index": 0, "document_type": "txt"}
            ]),
            # Document A scoped
            ("Doc A specific answer", [
                {"source": "docA.txt", "doc_id": "docA", "score": 0.9, "page_number": 1, "chunk_index": 0, "document_type": "txt"}
            ]),
            # Document B scoped
            ("Doc B specific answer", [
                {"source": "docB.txt", "doc_id": "docB", "score": 0.85, "page_number": 1, "chunk_index": 0, "document_type": "txt"}
            ]),
        ]

        # 1. Global
        res_global = client.post("/api/v1/query", json={"query": "Summarize all information"})
        assert res_global.status_code == 200
        assert len(res_global.json()["sources"]) == 2

        # 2. Document A
        res_doc_a = client.post("/api/v1/query", json={"query": "Summarize all information", "doc_id": "docA"})
        assert res_doc_a.status_code == 200
        assert len(res_doc_a.json()["sources"]) == 1
        assert res_doc_a.json()["sources"][0]["doc_id"] == "docA"

        # 3. Document B
        res_doc_b = client.post("/api/v1/query", json={"query": "Summarize all information", "doc_id": "docB"})
        assert res_doc_b.status_code == 200
        assert len(res_doc_b.json()["sources"]) == 1
        assert res_doc_b.json()["sources"][0]["doc_id"] == "docB"
