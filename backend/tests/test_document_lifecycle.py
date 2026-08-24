import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.services.vector_store import QdrantService
from backend.app.core.config import settings
import io

client = TestClient(app)

@pytest.fixture(autouse=True)
def clean_in_memory_qdrant(monkeypatch):
    """Ensure tests run against a fresh in-memory Qdrant instance."""
    mem_qdrant = QdrantService(location=":memory:", collection_name="test_lifecycle_docs")
    monkeypatch.setattr("backend.app.routers.documents.qdrant_service", mem_qdrant)
    monkeypatch.setattr("backend.app.routers.search.qdrant_service", mem_qdrant)
    yield mem_qdrant

def test_empty_file_upload_rejected():
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")}
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()

def test_oversized_file_upload_rejected(monkeypatch):
    # Set limit to 1MB for test
    monkeypatch.setattr(settings, "MAX_UPLOAD_FILE_SIZE_MB", 1)
    large_content = b"x" * (1024 * 1024 + 10)
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("large.txt", large_content, "text/plain")}
    )
    assert response.status_code == 413
    assert "exceeds maximum allowed limit" in response.json()["detail"].lower()

def test_unsupported_file_type_rejected():
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("document.exe", b"binarycontent", "application/octet-stream")}
    )
    assert response.status_code == 400
    assert "unsupported file type" in response.json()["detail"].lower()

def test_document_listing_empty():
    response = client.get("/api/v1/documents")
    assert response.status_code == 200
    data = response.json()
    assert data["total_documents"] == 0
    assert data["documents"] == []

def test_document_indexing_and_listing():
    sample_text = b"GraphMind AI is a powerful retrieval augmented generation platform. " * 15
    response = client.post(
        "/api/v1/documents/index",
        files={"file": ("guide.txt", sample_text, "text/plain")},
        data={"doc_id": "doc_guide_01", "chunk_size": 200, "chunk_overlap": 50}
    )
    assert response.status_code == 200
    index_data = response.json()
    assert index_data["doc_id"] == "doc_guide_01"
    assert index_data["number_of_chunks"] >= 1

    # List documents
    list_response = client.get("/api/v1/documents")
    assert list_response.status_code == 200
    list_data = list_response.json()
    assert list_data["total_documents"] == 1
    doc_summary = list_data["documents"][0]
    assert doc_summary["doc_id"] == "doc_guide_01"
    assert doc_summary["filename"] == "guide.txt"
    assert doc_summary["total_chunks"] == index_data["number_of_chunks"]

def test_document_get_by_id():
    sample_text = b"Section 1 of system architecture. Section 2 of vector operations."
    client.post(
        "/api/v1/documents/index",
        files={"file": ("arch.txt", sample_text, "text/plain")},
        data={"doc_id": "doc_arch_01"}
    )

    # Get existing document
    response = client.get("/api/v1/documents/doc_arch_01")
    assert response.status_code == 200
    doc_details = response.json()
    assert doc_details["doc_id"] == "doc_arch_01"
    assert doc_details["filename"] == "arch.txt"
    assert doc_details["total_chunks"] >= 1
    assert len(doc_details["chunks"]) == doc_details["total_chunks"]
    assert "text_preview" in doc_details["chunks"][0]

    # Get non-existent document
    not_found = client.get("/api/v1/documents/non_existent_id")
    assert not_found.status_code == 404

def test_document_atomic_reindex_orphaned_chunks_cleanup():
    # 1. Index document with large text (produces multiple chunks)
    long_text = b"Sentence number one. Sentence number two. Sentence number three. " * 50
    res1 = client.post(
        "/api/v1/documents/index",
        files={"file": ("doc.txt", long_text, "text/plain")},
        data={"doc_id": "reindex_doc", "chunk_size": 100, "chunk_overlap": 20}
    )
    assert res1.status_code == 200
    initial_chunks = res1.json()["number_of_chunks"]
    assert initial_chunks >= 2

    # 2. Re-index same doc_id with very short text (produces only 1 chunk)
    short_text = b"Just one short sentence."
    res2 = client.post(
        "/api/v1/documents/index",
        files={"file": ("doc.txt", short_text, "text/plain")},
        data={"doc_id": "reindex_doc", "chunk_size": 500, "chunk_overlap": 50}
    )
    assert res2.status_code == 200
    new_chunks = res2.json()["number_of_chunks"]
    assert new_chunks == 1

    # 3. Verify document details shows exactly 1 chunk (no orphaned chunks from previous version)
    get_res = client.get("/api/v1/documents/reindex_doc")
    assert get_res.status_code == 200
    assert get_res.json()["total_chunks"] == 1

def test_document_deletion():
    sample_text = b"Temporary document to be deleted."
    client.post(
        "/api/v1/documents/index",
        files={"file": ("temp.txt", sample_text, "text/plain")},
        data={"doc_id": "doc_temp_01"}
    )

    # Verify exists
    assert client.get("/api/v1/documents/doc_temp_01").status_code == 200

    # Delete
    del_res = client.delete("/api/v1/documents/doc_temp_01")
    assert del_res.status_code == 200
    del_data = del_res.json()
    assert del_data["status"] == "success"
    assert del_data["deleted_chunks"] >= 1

    # Verify no longer exists
    assert client.get("/api/v1/documents/doc_temp_01").status_code == 404
    assert client.get("/api/v1/documents").json()["total_documents"] == 0

def test_document_deletion_not_found():
    response = client.delete("/api/v1/documents/unreal_doc_99")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()

def test_cache_invalidation_on_document_delete():
    from backend.app.routers.rag import cache_service
    cache_service.clear()

    # Index document
    client.post(
        "/api/v1/documents/index",
        files={"file": ("cached.txt", b"Cached knowledge content.", "text/plain")},
        data={"doc_id": "doc_cache_test"}
    )

    # Set cache item with doc_id
    cache_key = "rag_test_key_123"
    cache_service.set(cache_key, {"answer": "sample"}, doc_id="doc_cache_test")
    assert cache_service.get(cache_key) is not None

    # Delete document
    client.delete("/api/v1/documents/doc_cache_test")

    # Verify cache key was invalidated
    assert cache_service.get(cache_key) is None

def test_cache_invalidation_on_reindex():
    from backend.app.routers.rag import cache_service
    cache_service.clear()

    # 1. Index document
    client.post(
        "/api/v1/documents/index",
        files={"file": ("reindex_c.txt", b"Version 1 content.", "text/plain")},
        data={"doc_id": "doc_reindex_cache"}
    )

    # 2. Add entry to cache
    cache_key = "rag_reindex_key_456"
    cache_service.set(cache_key, {"answer": "v1 answer"}, doc_id="doc_reindex_cache")
    assert cache_service.get(cache_key) is not None

    # 3. Re-index document
    client.post(
        "/api/v1/documents/index",
        files={"file": ("reindex_c.txt", b"Version 2 updated content.", "text/plain")},
        data={"doc_id": "doc_reindex_cache"}
    )

    # 4. Verify cache key was invalidated on re-index
    assert cache_service.get(cache_key) is None

def test_reindex_embedding_failure_preserves_old_vectors(monkeypatch):
    from unittest.mock import patch

    # 1. Index original document
    init_text = b"Original persistent content. " * 10
    res = client.post(
        "/api/v1/documents/index",
        files={"file": ("persist.txt", init_text, "text/plain")},
        data={"doc_id": "doc_fail_safe"}
    )
    assert res.status_code == 200
    orig_chunks = res.json()["number_of_chunks"]
    assert orig_chunks >= 1

    # 2. Simulate embedding service failure during re-index
    with patch("backend.app.routers.documents.embedding_service.embed_chunks", side_effect=RuntimeError("Simulated OOM or model crash")):
        fail_res = client.post(
            "/api/v1/documents/index",
            files={"file": ("persist.txt", b"New text that will fail", "text/plain")},
            data={"doc_id": "doc_fail_safe"}
        )
        assert fail_res.status_code == 500

    # 3. Verify original document vectors are preserved in vector store
    get_res = client.get("/api/v1/documents/doc_fail_safe")
    assert get_res.status_code == 200
    assert get_res.json()["total_chunks"] == orig_chunks

def test_empty_or_corrupt_reindex_preserves_old_vectors():
    # 1. Index original document
    res = client.post(
        "/api/v1/documents/index",
        files={"file": ("stable.txt", b"Stable document content.", "text/plain")},
        data={"doc_id": "doc_corrupt_safe"}
    )
    assert res.status_code == 200

    # 2. Attempt re-index with empty 0-byte file
    empty_res = client.post(
        "/api/v1/documents/index",
        files={"file": ("stable.txt", b"", "text/plain")},
        data={"doc_id": "doc_corrupt_safe"}
    )
    assert empty_res.status_code == 400

    # 3. Attempt re-index with unsupported file extension
    bad_type_res = client.post(
        "/api/v1/documents/index",
        files={"file": ("stable.exe", b"invalid_binary", "application/octet-stream")},
        data={"doc_id": "doc_corrupt_safe"}
    )
    assert bad_type_res.status_code == 400

    # 4. Verify original document is completely intact
    doc_res = client.get("/api/v1/documents/doc_corrupt_safe")
    assert doc_res.status_code == 200
    assert doc_res.json()["filename"] == "stable.txt"
