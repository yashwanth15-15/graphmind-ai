import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.diversity import DocumentDiversityFilter
from backend.app.retrieval.strategy import RetrievalStrategyExecutor
from backend.app.routing.models import QueryIntent, RetrievalStrategy


def test_reranker_sorts_candidates_by_score():
    reranker = CrossEncoderReranker(model_name="test-model")
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.1, 0.95, 0.5])
    reranker._model = mock_model

    candidates = [
        {"chunk_id": "c1", "text": "Low relevance passage.", "score": 0.8},
        {"chunk_id": "c2", "text": "Highly relevant passage with exact facts.", "score": 0.6},
        {"chunk_id": "c3", "text": "Medium relevance passage.", "score": 0.7},
    ]

    reranked = reranker.rerank("What are the exact facts?", candidates, top_k=2)

    assert len(reranked) == 2
    assert reranked[0]["chunk_id"] == "c2"
    assert reranked[0]["rerank_score"] == 0.95
    assert reranked[0]["original_score"] == 0.6
    assert reranked[1]["chunk_id"] == "c3"
    assert reranked[1]["rerank_score"] == 0.5


def test_reranker_handles_empty_candidates():
    reranker = CrossEncoderReranker()
    res = reranker.rerank("Some query", [])
    assert res == []


def test_reranker_fallback_on_model_exception():
    reranker = CrossEncoderReranker()
    mock_model = MagicMock()
    mock_model.predict.side_effect = RuntimeError("GPU out of memory")
    reranker._model = mock_model

    candidates = [
        {"chunk_id": "c1", "text": "Passage 1", "score": 0.9},
        {"chunk_id": "c2", "text": "Passage 2", "score": 0.8},
    ]

    res = reranker.rerank("Query", candidates, top_k=2)
    assert len(res) == 2
    assert res[0]["chunk_id"] == "c1"


def test_citation_metadata_preservation_after_reranking():
    reranker = CrossEncoderReranker()
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.8, 0.9])
    reranker._model = mock_model

    candidates = [
        {
            "chunk_id": "c1",
            "doc_id": "doc_1",
            "source": "report_1.txt",
            "page_number": 3,
            "text": "First passage content",
            "score": 0.5,
        },
        {
            "chunk_id": "c2",
            "doc_id": "doc_2",
            "source": "report_2.txt",
            "page_number": 7,
            "text": "Second passage content",
            "score": 0.6,
        }
    ]

    res = reranker.rerank("query", candidates)
    assert len(res) == 2
    assert res[0]["chunk_id"] == "c2"
    assert res[0]["source"] == "report_2.txt"
    assert res[0]["doc_id"] == "doc_2"
    assert res[0]["page_number"] == 7
    assert res[1]["source"] == "report_1.txt"
    assert res[1]["page_number"] == 3


def test_document_diversity_with_reranked_candidates():
    diversity = DocumentDiversityFilter(max_per_doc=2)
    reranked_candidates = [
        {"chunk_id": "c1_d1", "doc_id": "doc1", "source": "doc1.txt", "score": 5.0},
        {"chunk_id": "c2_d1", "doc_id": "doc1", "source": "doc1.txt", "score": 4.5},
        {"chunk_id": "c3_d1", "doc_id": "doc1", "source": "doc1.txt", "score": 4.0},
        {"chunk_id": "c1_d2", "doc_id": "doc2", "source": "doc2.txt", "score": 3.8},
        {"chunk_id": "c1_d3", "doc_id": "doc3", "source": "doc3.txt", "score": 3.5},
        {"chunk_id": "c1_d4", "doc_id": "doc4", "source": "doc4.txt", "score": 3.0},
    ]

    selected = diversity.filter(reranked_candidates, top_k=5)
    selected_docs = [c["doc_id"] for c in selected]
    # Pass 1 gives 1 chunk to doc1, doc2, doc3, doc4, then pass 2 gives 2nd chunk to doc1
    assert selected_docs == ["doc1", "doc2", "doc3", "doc4", "doc1"]
    assert len(selected) == 5
