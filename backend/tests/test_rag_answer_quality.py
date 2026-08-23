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
    mock.generate.return_value = "GraphMind AI is a unified knowledge platform."
    return mock

def test_rag_prompt_instructions_grounding(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    mock_retrieval_service.search.return_value = [
        {"score": 0.9, "text": "GraphMind AI is a unified knowledge platform for enterprise environments.", "source": "doc.txt", "page_number": 1}
    ]
    
    rag_service = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3
    )
    
    trace_context.set({})
    answer, sources = rag_service.query("What is GraphMind AI?")
    
    assert answer == "GraphMind AI is a unified knowledge platform."
    assert len(sources) == 1
    
    # Check that system prompt has explicit directness and anti-hallucination instructions
    called_system_prompt = mock_llm_service.generate.call_args[1]["system_prompt"]
    assert "Answer the question directly and factually in 1-2 clear, complete sentences" in called_system_prompt
    assert "Do NOT include conversational filler, meta-commentary" in called_system_prompt
    assert "I cannot find the answer to this question in the uploaded documents." in called_system_prompt
    
    called_user_prompt = mock_llm_service.generate.call_args[1]["user_prompt"]
    assert "Answer:" in called_user_prompt

def test_rag_unsupported_context_fallback(mock_embedding_service, mock_retrieval_service, mock_llm_service):
    # No results above threshold
    mock_retrieval_service.search.return_value = [
        {"score": 0.1, "text": "Irrelevant noise", "source": "noise.txt"}
    ]
    
    rag_service = RAGService(
        embedding_service=mock_embedding_service,
        retrieval_service=mock_retrieval_service,
        llm_service=mock_llm_service,
        score_threshold=0.3
    )
    
    trace_context.set({})
    answer, sources = rag_service.query("What is the capital of Mars?")
    
    assert answer == "I cannot find the answer to this question in the uploaded documents."
    assert len(sources) == 0
    mock_llm_service.generate.assert_not_called()
