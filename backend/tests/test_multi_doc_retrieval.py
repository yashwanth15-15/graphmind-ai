import pytest
from unittest.mock import MagicMock
from backend.app.services.chunking import DocumentChunker
from backend.app.services.vector_store import QdrantService
from backend.app.retrieval.service import RetrievalService
from backend.app.rag.service import RAGService
from backend.app.llm.base import LLMService

def test_multi_document_chunking_and_provenance():
    chunker = DocumentChunker(chunk_size=150, chunk_overlap=30)
    
    doc1_pages = [{"page_number": 1, "text": "Document 1 talks about Python and FastAPI development.", "metadata": {"section": "intro"}}]
    doc2_pages = [{"page_number": 1, "text": "Document 2 talks about Rust and high-throughput systems.", "metadata": {"section": "overview"}}]
    
    chunks1 = chunker.chunk_document("doc1.txt", "txt", doc1_pages, doc_id="doc_py_01")
    chunks2 = chunker.chunk_document("doc2.txt", "txt", doc2_pages, doc_id="doc_rs_02")
    
    assert len(chunks1) >= 1
    assert len(chunks2) >= 1
    assert chunks1[0]["doc_id"] == "doc_py_01"
    assert chunks2[0]["doc_id"] == "doc_rs_02"
    assert chunks1[0]["chunk_id"] != chunks2[0]["chunk_id"]
    assert chunks1[0]["metadata"]["section"] == "intro"
    assert chunks2[0]["metadata"]["section"] == "overview"

def test_multi_document_in_memory_retrieval_and_filtering():
    qdrant = QdrantService(location=":memory:", collection_name="test_multi_doc_store", vector_size=4)
    
    vec1 = [1.0, 0.0, 0.0, 0.0]
    vec2 = [0.0, 1.0, 0.0, 0.0]
    
    chunks = [
        {
            "chunk_id": "c1",
            "doc_id": "doc_alpha",
            "text": "Alpha project specifications.",
            "source": "alpha.pdf",
            "document_type": "pdf",
            "page_number": 1,
            "chunk_index": 0,
            "embedding": vec1
        },
        {
            "chunk_id": "c2",
            "doc_id": "doc_beta",
            "text": "Beta project architecture.",
            "source": "beta.pdf",
            "document_type": "pdf",
            "page_number": 1,
            "chunk_index": 0,
            "embedding": vec2
        }
    ]
    
    qdrant.upsert_chunks(chunks)
    retrieval = RetrievalService(qdrant_service=qdrant)
    
    # Unfiltered search with vec1 -> should return Alpha top
    all_res = retrieval.search(query_vector=vec1, top_k=2)
    assert len(all_res) == 2
    assert all_res[0]["doc_id"] == "doc_alpha"
    assert all_res[0]["chunk_id"] == "c1"
    
    # Filtered search -> restrict to doc_beta even when query is close to vec1
    scoped_res = retrieval.search(query_vector=vec1, top_k=2, filter_conditions={"doc_id": "doc_beta"})
    assert len(scoped_res) == 1
    assert scoped_res[0]["doc_id"] == "doc_beta"
    assert scoped_res[0]["text"] == "Beta project architecture."

def test_rag_service_with_document_filter():
    mock_embeddings = MagicMock()
    mock_embeddings.embed_chunks.return_value = [{"embedding": [0.1, 0.2, 0.3, 0.4]}]
    
    mock_retrieval = MagicMock()
    mock_retrieval.search.return_value = [
        {
            "score": 0.88,
            "text": "Scoped document content.",
            "source": "filtered_doc.txt",
            "doc_id": "target_doc_id",
            "chunk_id": "chunk_target_01",
            "page_number": 2,
            "chunk_index": 1,
            "document_type": "txt"
        }
    ]
    
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate.return_value = "Answer from target doc."
    
    rag = RAGService(
        embedding_service=mock_embeddings,
        retrieval_service=mock_retrieval,
        llm_service=mock_llm,
        score_threshold=0.3
    )
    
    answer, sources = rag.query(
        question="What is in the scoped document?",
        top_k=3,
        filter_conditions={"doc_id": "target_doc_id"}
    )
    
    assert answer == "Answer from target doc."
    assert len(sources) == 1
    assert sources[0]["doc_id"] == "target_doc_id"
    assert sources[0]["chunk_id"] == "chunk_target_01"
    assert sources[0]["source"] == "filtered_doc.txt"
    assert sources[0]["page_number"] == 2
    mock_retrieval.search.assert_called_once_with(
        query_vector=[0.1, 0.2, 0.3, 0.4],
        top_k=3,
        filter_conditions={"doc_id": "target_doc_id"}
    )
