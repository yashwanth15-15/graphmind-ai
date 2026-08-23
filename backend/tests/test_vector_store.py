import pytest
from backend.app.services.vector_store import QdrantService
from qdrant_client.http.models import Distance

@pytest.fixture(scope="module")
def qdrant_service():
    # Use :memory: so we don't need a real Docker container for unit tests
    return QdrantService(location=":memory:", collection_name="test_graphmind_documents", vector_size=384)

def test_qdrant_collection_creation(qdrant_service):
    collections = qdrant_service.client.get_collections().collections
    names = [c.name for c in collections]
    assert "test_graphmind_documents" in names
    
    # Check dimensions
    collection_info = qdrant_service.client.get_collection("test_graphmind_documents")
    assert collection_info.config.params.vectors.size == 384
    assert collection_info.config.params.vectors.distance == Distance.COSINE

def test_upsert_and_search_vectors(qdrant_service):
    dummy_embedding = [1.0] + [0.0] * 383
    
    chunks = [
        {
            "text": "This is a test chunk about apples.",
            "source": "test_apples.pdf",
            "document_type": "pdf",
            "page_number": 1,
            "chunk_index": 0,
            "embedding": dummy_embedding
        },
        {
            "text": "This is a test chunk about bananas.",
            "source": "test_bananas.txt",
            "document_type": "txt",
            "page_number": 2,
            "chunk_index": 1,
            "embedding": [0.0, 1.0] + [0.0] * 382
        }
    ]
    
    upsert_count = qdrant_service.upsert_chunks(chunks)
    assert upsert_count == 2
    
    # Search using a vector exactly like "apples"
    results = qdrant_service.search(query_vector=dummy_embedding, top_k=1)
    
    assert len(results) == 1
    assert "score" in results[0]
    assert results[0]["source"] == "test_apples.pdf"
    assert results[0]["document_type"] == "pdf"
    assert results[0]["text"] == "This is a test chunk about apples."
    assert "embedding" not in results[0] # Embedding should not be returned in payload

def test_generate_id(qdrant_service):
    id1 = qdrant_service._generate_id("file1.txt", 0)
    id2 = qdrant_service._generate_id("file1.txt", 0)
    id3 = qdrant_service._generate_id("file1.txt", 1)
    id4 = qdrant_service._generate_id("file1.txt", 0, doc_id="doc_A")
    id5 = qdrant_service._generate_id("file1.txt", 0, doc_id="doc_B")
    
    assert id1 == id2
    assert id1 != id3
    assert id4 != id5
    assert len(id1) == 32 # md5 hexdigest length

def test_custom_chunk_id_normalization(qdrant_service):
    # Non-UUID string should be hashed to 32 hex chars
    id_short = qdrant_service._generate_id("file.txt", 0, chunk_id="c1")
    assert len(id_short) == 32
    
    # Valid UUID string should be preserved
    valid_uuid = "12345678-1234-5678-1234-567812345678"
    id_uuid = qdrant_service._generate_id("file.txt", 0, chunk_id=valid_uuid)
    assert id_uuid == valid_uuid

def test_multi_document_no_collision(qdrant_service):
    dummy_vec = [0.5] * 384
    
    doc_a_chunks = [
        {"doc_id": "doc_A", "text": "Doc A content", "source": "report.pdf", "chunk_index": 0, "embedding": dummy_vec}
    ]
    doc_b_chunks = [
        {"doc_id": "doc_B", "text": "Doc B content", "source": "report.pdf", "chunk_index": 0, "embedding": dummy_vec}
    ]
    
    qdrant_service.upsert_chunks(doc_a_chunks)
    qdrant_service.upsert_chunks(doc_b_chunks)
    
    # Both documents should coexist despite having identical filename and chunk_index
    results_a = qdrant_service.search(dummy_vec, top_k=5, filter_conditions={"doc_id": "doc_A"})
    results_b = qdrant_service.search(dummy_vec, top_k=5, filter_conditions={"doc_id": "doc_B"})
    
    assert len(results_a) == 1
    assert results_a[0]["text"] == "Doc A content"
    assert len(results_b) == 1
    assert results_b[0]["text"] == "Doc B content"

def test_qdrant_filtered_search(qdrant_service):
    dummy_vec = [0.1] * 384
    chunks = [
        {"doc_id": "d1", "text": "Python guide", "source": "guide.pdf", "document_type": "pdf", "chunk_index": 0, "embedding": dummy_vec},
        {"doc_id": "d2", "text": "Java guide", "source": "guide.txt", "document_type": "txt", "chunk_index": 0, "embedding": dummy_vec}
    ]
    qdrant_service.upsert_chunks(chunks)
    
    # Filter by document_type
    res_pdf = qdrant_service.search(dummy_vec, top_k=5, filter_conditions={"document_type": "pdf"})
    assert any(r["text"] == "Python guide" for r in res_pdf)
    assert not any(r["text"] == "Java guide" for r in res_pdf)

