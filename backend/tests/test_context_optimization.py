import pytest
from unittest.mock import MagicMock
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.base import LLMService
from backend.app.rag.service import RAGService
from backend.app.observability.metrics import trace_context

@pytest.fixture
def mock_embedding_service():
    mock = MagicMock(spec=LocalEmbeddingService)
    mock.embed_chunks.return_value = [{"embedding": [0.1] * 384}]
    return mock

@pytest.fixture
def mock_retrieval_service():
    return MagicMock(spec=RetrievalService)

@pytest.fixture
def mock_llm_service():
    mock = MagicMock(spec=LLMService)
    mock.generate.return_value = "Answer based on selected context."
    return mock

def test_duplicate_chunk_removal(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    # Two identical chunks and one distinct chunk
    mock_retrieval_service.search.return_value = [
        {"score": 0.9, "text": "Duplicate chunk content.", "source": "doc1.txt", "page_number": 1, "chunk_index": 0},
        {"score": 0.85, "text": "  Duplicate chunk content.  ", "source": "doc1.txt", "page_number": 1, "chunk_index": 1},
        {"score": 0.8, "text": "Distinct chunk content.", "source": "doc2.txt", "page_number": 1, "chunk_index": 0},
    ]
    mock_retrieval_service.list_indexed_documents.return_value = []
    
    rag_service = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3,
        max_context_chars=2000
    )
    rag_service.strategy_executor.reranker = None
    rag_service.strategy_executor.bm25_retriever = None
    rag_service.strategy_executor.diversity_filter = None
    
    trace_context.set({})
    answer, sources = rag_service.query("Test query")
    metrics = trace_context.get()
    
    # 3 candidates retrieved, but 2 selected after deduplication
    assert len(sources) == 2
    assert sources[0]["source"] == "doc1.txt"
    assert sources[1]["source"] == "doc2.txt"
    assert metrics["retrieved_chunks"] == 3
    assert metrics["selected_chunks"] == 2
    
    # Verify user_prompt passed to LLM only has unique chunks
    called_user_prompt = mock_llm_service.generate.call_args[1]["user_prompt"]
    assert "Duplicate chunk content." in called_user_prompt
    assert "Distinct chunk content." in called_user_prompt
    assert called_user_prompt.count("Duplicate chunk content.") == 1

def test_relevance_filtering_and_ordering(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    # Unordered scores, some below threshold
    mock_retrieval_service.search.return_value = [
        {"score": 0.2, "text": "Low score noise.", "source": "noise.txt"},
        {"score": 0.7, "text": "Medium relevance.", "source": "med.txt"},
        {"score": 0.95, "text": "High relevance.", "source": "high.txt"},
        {"score": 0.1, "text": "Very low noise.", "source": "noise2.txt"}
    ]
    mock_retrieval_service.list_indexed_documents.return_value = []
    
    rag_service = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3,
        max_context_chars=2000
    )
    rag_service.strategy_executor.reranker = None
    rag_service.strategy_executor.bm25_retriever = None
    rag_service.strategy_executor.diversity_filter = None
    
    trace_context.set({})
    answer, sources = rag_service.query("Test relevance")
    metrics = trace_context.get()
    
    assert len(sources) == 2
    assert sources[0]["source"] == "high.txt"
    assert sources[1]["source"] == "med.txt"
    assert metrics["retrieved_chunks"] == 2
    assert metrics["selected_chunks"] == 2

def test_context_budget_enforcement(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    # 3 valid chunks, but budget only allows 2
    chunk1 = "Chunk One: " + "A" * 60  # ~100 chars formatted
    chunk2 = "Chunk Two: " + "B" * 60  # ~100 chars formatted
    chunk3 = "Chunk Three: " + "C" * 60 # ~100 chars formatted
    
    mock_retrieval_service.search.return_value = [
        {"score": 0.9, "text": chunk1, "source": "1.txt", "page_number": 1},
        {"score": 0.8, "text": chunk2, "source": "2.txt", "page_number": 1},
        {"score": 0.7, "text": chunk3, "source": "3.txt", "page_number": 1},
    ]
    mock_retrieval_service.list_indexed_documents.return_value = []
    
    # Budget of 300 chars fits chunk1 and chunk2 + delimiter, but not chunk3
    rag_service = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3,
        max_context_chars=300
    )
    rag_service.strategy_executor.reranker = None
    rag_service.strategy_executor.bm25_retriever = None
    rag_service.strategy_executor.diversity_filter = None
    
    trace_context.set({})
    answer, sources = rag_service.query("Test budget")
    metrics = trace_context.get()
    
    assert len(sources) == 2
    assert sources[0]["source"] == "1.txt"
    assert sources[1]["source"] == "2.txt"
    assert metrics["retrieved_chunks"] == 3
    assert metrics["selected_chunks"] == 2
    assert metrics["context_size_chars"] <= 300

def test_oversized_individual_chunk(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    # A single chunk that is larger than max_context_chars
    huge_chunk = "Important Information " * 30  # ~660 chars
    mock_retrieval_service.search.return_value = [
        {"score": 0.9, "text": huge_chunk, "source": "huge.txt", "page_number": 1}
    ]
    
    # Set max_context_chars smaller than the chunk
    rag_service = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3,
        max_context_chars=200
    )
    
    trace_context.set({})
    answer, sources = rag_service.query("Test oversized")
    metrics = trace_context.get()
    
    # Should still retain the top chunk rather than dropping it to empty
    assert len(sources) == 1
    assert sources[0]["source"] == "huge.txt"
    assert metrics["selected_chunks"] == 1
    assert answer == "Answer based on selected context."

def test_empty_retrieval(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    mock_retrieval_service.search.return_value = []
    
    rag_service = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3
    )
    
    trace_context.set({})
    answer, sources = rag_service.query("Empty question")
    metrics = trace_context.get()
    
    assert answer == "I cannot find the answer to this question in the uploaded documents."
    assert len(sources) == 0
    assert metrics["retrieved_chunks"] == 0
    assert metrics["selected_chunks"] == 0
    mock_llm_service.generate.assert_not_called()
