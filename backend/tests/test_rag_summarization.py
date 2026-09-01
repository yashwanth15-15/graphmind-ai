import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.base import LLMService
from backend.app.rag.service import RAGService, is_summarization_query
from backend.app.observability.metrics import trace_context

client = TestClient(app)


# ---------------------------------------------------------
# Unit Tests for Summarization Intent Detection
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "query",
    [
        "Summarize the uploaded document",
        "Summarize this document",
        "summarise the document",
        "summarise this document",
        "Give me a summary",
        "Give me a summary of this document",
        "Can you summarize the text?",
        "Can you summarise this PDF?",
        "What are the key points?",
        "What are the main takeaways?",
        "What are the main points of this document?",
        "Explain this document",
        "Explain the document",
        "What is this document about?",
        "What is the document about?",
        "Give me an overview of this document",
        "Give me an overview of the uploaded document",
        "What information is contained in this document?",
        "Tell me about this document",
        "What does this document say?",
        "Summarize the uploaded documents",
    ],
)
def test_summarization_intent_positive(query):
    assert is_summarization_query(query) is True


@pytest.mark.parametrize(
    "query",
    [
        "What database does GraphMind AI use?",
        "What vector database is used?",
        "What is the employee salary?",
        "What is the CGPA?",
        "What programming languages does Yashwanth know?",
        "How does the system handle authentication?",
        "Who is the author of this repository?",
        "2 + 2",
        "90 * 2",
        "hello",
    ],
)
def test_summarization_intent_negative(query):
    assert is_summarization_query(query) is False



# ---------------------------------------------------------
# Unit Tests for Document-Scoped Summarization Retrieval
# ---------------------------------------------------------

def test_document_scoped_summarization_retrieval():
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate.return_value = "This document covers GraphMind AI architecture."

    # Setup document chunks returned by get_document_chunks
    doc_chunks = [
        {
            "score": 1.0,
            "text": "GraphMind AI is an Agentic GraphRAG Knowledge Platform.",
            "source": "architecture.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "doc_id": "doc_arch_1",
            "chunk_id": "c1",
        },
        {
            "score": 1.0,
            "text": "It uses Qdrant for vector similarity search and Ollama for generation.",
            "source": "architecture.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "doc_id": "doc_arch_1",
            "chunk_id": "c2",
        },
    ]
    mock_retrieval.get_document_chunks.return_value = doc_chunks

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.3,
        max_context_chars=2000,
    )

    trace_context.set({})
    answer, sources = rag_service.query(
        question="Summarize this document",
        top_k=5,
        filter_conditions={"doc_id": "doc_arch_1"}
    )

    # get_document_chunks should be called with doc_id
    mock_retrieval.get_document_chunks.assert_called_once_with(doc_id="doc_arch_1", limit=20)
    mock_retrieval.search.assert_not_called()
    assert len(sources) == 2
    assert sources[0]["source"] == "architecture.pdf"
    assert sources[0]["chunk_index"] == 0
    assert sources[1]["chunk_index"] == 1
    assert answer == "This document covers GraphMind AI architecture."


def test_specific_question_uses_semantic_search():
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_embed.embed_chunks.return_value = [{"embedding": [0.1, 0.2, 0.3]}]
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate.return_value = "GraphMind AI uses Qdrant."

    mock_retrieval.search.return_value = [
        {
            "score": 0.85,
            "text": "GraphMind AI uses Qdrant for vector search.",
            "source": "architecture.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "doc_id": "doc_arch_1",
        }
    ]
    mock_retrieval.list_indexed_documents.return_value = []
    mock_retrieval.get_document_chunks.return_value = []

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.3,
        max_context_chars=2000,
    )

    trace_context.set({})
    answer, sources = rag_service.query(
        question="What database does GraphMind AI use?",
        top_k=5,
        filter_conditions={"doc_id": "doc_arch_1"}
    )

    # Dense vector search was called once for this factual question (VECTOR_SEARCH strategy)
    mock_retrieval.search.assert_called_once()
    assert len(sources) == 1
    assert isinstance(sources[0]["score"], (int, float))
    assert answer == "GraphMind AI uses Qdrant."


def test_missing_information_fallback():
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_embed.embed_chunks.return_value = [{"embedding": [0.1, 0.2, 0.3]}]
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)

    # Retrieval returns chunks with score below threshold
    mock_retrieval.search.return_value = [
        {
            "score": 0.12,
            "text": "Irrelevant text about trees.",
            "source": "nature.pdf",
            "page_number": 1,
            "chunk_index": 0,
        }
    ]

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.3,
        max_context_chars=2000,
    )

    trace_context.set({})
    answer, sources = rag_service.query(
        question="What is the employee salary?",
        top_k=5,
        filter_conditions={"doc_id": "doc_arch_1"}
    )

    assert answer == "I cannot find the answer to this question in the uploaded documents."
    assert len(sources) == 0
    mock_llm.generate.assert_not_called()


# ---------------------------------------------------------
# Integration Endpoint Tests for Unified Query Router
# ---------------------------------------------------------

def test_unified_query_document_summarization_endpoint():
    with patch("backend.app.routers.query.rag_service") as mock_rag:
        mock_rag.query.return_value = (
            "The document describes GraphMind AI architecture.",
            [
                {
                    "source": "architecture.pdf",
                    "doc_id": "doc-123",
                    "chunk_id": "c1",
                    "page_number": 1,
                    "chunk_index": 0,
                    "score": 1.0,
                    "document_type": "pdf",
                }
            ],
        )

        response = client.post(
            "/api/v1/query",
            json={"query": "Summarize the uploaded document", "top_k": 5, "doc_id": "doc-123"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["route_decision"]["route"] == "DOCUMENT"
        assert data["answer"] == "The document describes GraphMind AI architecture."
        assert len(data["sources"]) == 1
        assert data["sources"][0]["doc_id"] == "doc-123"


def test_summarize_and_summarise_equivalence():
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate.return_value = "Summary of the document."

    doc_chunks = [
        {
            "score": 1.0,
            "text": "Chunk 0 content.",
            "source": "doc.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "doc_id": "doc_1",
            "chunk_id": "c1",
        }
    ]
    mock_retrieval.get_document_chunks.return_value = doc_chunks

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.2,
        max_context_chars=2000,
    )

    # Test 1: "Summarize this document"
    trace_context.set({})
    ans1, sources1 = rag_service.query("Summarize this document", top_k=5, filter_conditions={"doc_id": "doc_1"})
    
    # Test 2: "summarise the document"
    trace_context.set({})
    ans2, sources2 = rag_service.query("summarise the document", top_k=5, filter_conditions={"doc_id": "doc_1"})

    assert len(sources1) == 1
    assert len(sources2) == 1
    assert sources1[0]["doc_id"] == sources2[0]["doc_id"] == "doc_1"
    assert ans1 == ans2 == "Summary of the document."
    assert mock_retrieval.get_document_chunks.call_count == 2
    mock_retrieval.search.assert_not_called()


def test_global_multi_document_summarization():
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate.return_value = "Global overview across all documents."

    mock_retrieval.list_indexed_documents.return_value = [
        {"doc_id": "doc_a", "filename": "docA.pdf"},
        {"doc_id": "doc_b", "filename": "docB.pdf"},
    ]
    mock_retrieval.get_document_chunks.side_effect = lambda doc_id, limit: [
        {
            "score": 1.0,
            "text": f"Content from {doc_id}.",
            "source": f"{doc_id}.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "doc_id": doc_id,
            "chunk_id": f"{doc_id}_c0",
        }
    ]

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.2,
        max_context_chars=2000,
    )

    trace_context.set({})
    ans, sources = rag_service.query("Summarize the uploaded documents", top_k=5, filter_conditions=None)

    assert len(sources) == 2
    assert {s["doc_id"] for s in sources} == {"doc_a", "doc_b"}
    assert ans == "Global overview across all documents."
    mock_retrieval.list_indexed_documents.assert_called_once()


def test_multi_document_comparison_retrieval():
    mock_embed = MagicMock(spec=LocalEmbeddingService)
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate.return_value = "Comparison of all documents."

    mock_retrieval.list_indexed_documents.return_value = [
        {"doc_id": "doc_1", "filename": "company.txt"},
        {"doc_id": "doc_2", "filename": "product.txt"},
    ]
    mock_retrieval.get_document_chunks.side_effect = lambda doc_id, limit: [
        {
            "score": 1.0,
            "text": f"Content from {doc_id}.",
            "source": f"{doc_id}.txt",
            "page_number": 1,
            "chunk_index": 0,
            "doc_id": doc_id,
            "chunk_id": f"{doc_id}_c0",
        }
    ]

    rag_service = RAGService(
        embedding_service=mock_embed,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.2,
        max_context_chars=6000,
    )

    trace_context.set({})
    ans, sources = rag_service.query("Compare the four documents", top_k=5, filter_conditions=None)

    assert len(sources) == 2
    assert {s["doc_id"] for s in sources} == {"doc_1", "doc_2"}
    assert ans == "Comparison of all documents."
    mock_retrieval.list_indexed_documents.assert_called_once()


def test_natural_language_intent_variations():
    from backend.app.routing.router import QueryRouter
    from backend.app.routing.models import RouteType

    router = QueryRouter()

    # Direct query general knowledge
    decision = router.route_query("What is the capital of France?")
    assert decision.route == RouteType.DIRECT

    # Direct query arithmetic
    decision_math = router.route_query("90 * 2")
    assert decision_math.route == RouteType.DIRECT

    # Summarization intent variations
    assert is_summarization_query("give me the gist") is True
    assert is_summarization_query("What are the key takeaways from these documents?") is True
    assert is_summarization_query("What are the differences between the documents?") is True
    assert is_summarization_query("What relationships exist between these documents?") is True
    assert is_summarization_query("What information connects the company report and product report?") is True
    assert is_summarization_query("What common themes appear across these documents?") is True


