import pytest
from unittest.mock import MagicMock
from backend.app.routing.models import QueryIntent, RetrievalStrategy
from backend.app.retrieval.strategy import RetrievalStrategyExecutor

@pytest.fixture
def mock_dependencies():
    retrieval_service = MagicMock()
    embedding_service = MagicMock()
    
    # Mock list_indexed_documents
    retrieval_service.list_indexed_documents.return_value = [
        {"doc_id": "doc_company_01", "filename": "company_report.txt"},
        {"doc_id": "doc_product_01", "filename": "product_report.txt"},
        {"doc_id": "doc_climate_01", "filename": "climate_report.txt"}
    ]
    
    # Mock embedding return
    embedding_service.embed_chunks.return_value = [{"embedding": [0.1] * 128}]
    
    return retrieval_service, embedding_service

def test_factual_precision_threshold(mock_dependencies):
    """
    Factual query intent must enforce the strict precision threshold (0.40).
    """
    retrieval_service, embedding_service = mock_dependencies
    
    # Mock search response with both high and low scores
    retrieval_service.search.return_value = [
        {"chunk_id": "1", "score": 0.45, "source": "company_report.txt", "text": "High score"},
        {"chunk_id": "2", "score": 0.25, "source": "company_report.txt", "text": "Low score"}
    ]
    
    executor = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=0.40
    )
    
    results = executor.execute(
        strategy=RetrievalStrategy.VECTOR_SEARCH,
        query="What is RoboLift?",
        intent=QueryIntent.DOCUMENT_FACTUAL
    )
    
    # Only the chunk above 0.40 should be retained
    assert len(results) == 1
    assert results[0]["chunk_id"] == "1"

def test_multi_document_recall_and_filename_scope(mock_dependencies):
    """
    Comparison query intent must lower threshold to 0.20 for explicitly mentioned documents.
    """
    retrieval_service, embedding_service = mock_dependencies
    
    retrieval_service.search.return_value = [
        {"chunk_id": "1", "score": 0.25, "source": "company_report.txt", "text": "Low score target"},
        {"chunk_id": "2", "score": 0.25, "source": "climate_report.txt", "text": "Low score distractor"}
    ]
    
    executor = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=0.40
    )
    
    results = executor.execute(
        strategy=RetrievalStrategy.VECTOR_SEARCH,
        query="Compare company_report.txt and other details.",
        intent=QueryIntent.DOCUMENT_COMPARISON
    )
    
    # "company_report.txt" is requested and has score 0.25 >= 0.20, so it must be allowed.
    # "climate_report.txt" is not requested, so it remains bound by 0.40 and must be filtered out.
    assert len(results) == 1
    assert results[0]["source"] == "company_report.txt"

def test_document_extraction_broad_recall(mock_dependencies):
    """
    Extraction query intent must allow any documents above lower bound 0.20 to maximize coverage.
    """
    retrieval_service, embedding_service = mock_dependencies
    
    retrieval_service.search.return_value = [
        {"chunk_id": "1", "score": 0.25, "source": "company_report.txt", "text": "Company"},
        {"chunk_id": "2", "score": 0.22, "source": "climate_report.txt", "text": "Climate"}
    ]
    
    executor = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=0.40
    )
    
    results = executor.execute(
        strategy=RetrievalStrategy.VECTOR_SEARCH,
        query="List all information details.",
        intent=QueryIntent.DOCUMENT_EXTRACTION
    )
    
    # Both are above 0.20 and should be returned
    assert len(results) == 2

def test_distractor_rejection_below_safety_bound(mock_dependencies):
    """
    Chunks below the absolute safety bound (0.20) must always be rejected.
    """
    retrieval_service, embedding_service = mock_dependencies
    
    retrieval_service.search.return_value = [
        {"chunk_id": "1", "score": 0.15, "source": "company_report.txt", "text": "Extremely low"}
    ]
    
    executor = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=0.40
    )
    
    results = executor.execute(
        strategy=RetrievalStrategy.VECTOR_SEARCH,
        query="List all information details.",
        intent=QueryIntent.DOCUMENT_EXTRACTION
    )
    
    # 0.15 is below safety bound (0.20), so it must be empty
    assert len(results) == 0

def test_duplicate_documents_deduplication(mock_dependencies):
    """
    Identical chunks from the same source with same index must be deduplicated.
    """
    retrieval_service, embedding_service = mock_dependencies
    
    # Return duplicate chunks from search
    retrieval_service.search.return_value = [
        {"chunk_id": "1", "score": 0.45, "source": "company_report.txt", "chunk_index": 0, "text": "Same"},
        {"chunk_id": "2", "score": 0.42, "source": "company_report.txt", "chunk_index": 0, "text": "Same"}
    ]
    
    executor = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=0.40
    )
    
    results = executor.execute(
        strategy=RetrievalStrategy.VECTOR_SEARCH,
        query="What is RoboLift?",
        intent=QueryIntent.DOCUMENT_FACTUAL
    )
    
    # Deduplication must reduce duplicates to 1 candidate
    assert len(results) == 1
