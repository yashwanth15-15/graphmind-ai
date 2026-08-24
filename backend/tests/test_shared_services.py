import pytest
from backend.app.core import services
from backend.app.routers import documents, search, rag, query

def test_shared_embedding_service_singleton():
    """Verify that all router modules and core services share the exact same LocalEmbeddingService instance."""
    assert documents.embedding_service is services.embedding_service
    assert search.embedding_service is services.embedding_service
    assert rag.embedding_service is services.embedding_service
    assert query.embedding_service is services.embedding_service

def test_shared_qdrant_service_singleton():
    """Verify that all router modules share the exact same QdrantService instance."""
    assert documents.qdrant_service is services.qdrant_service
    assert search.qdrant_service is services.qdrant_service
    assert rag.qdrant_service is services.qdrant_service
    assert query.qdrant_service is services.qdrant_service

def test_shared_cache_service_singleton():
    """Verify that all routers share the exact same InMemoryCache instance."""
    assert documents.cache_service is services.cache_service
    assert rag.cache_service is services.cache_service
    assert query.cache_service is services.cache_service

def test_shared_rag_service_singleton():
    """Verify that rag and query routers share the exact same RAGService instance."""
    assert rag.rag_service is services.rag_service
    assert query.rag_service is services.rag_service

def test_cross_router_cache_coherence():
    """Verify that a cache insertion from rag router is immediately visible in query router."""
    services.cache_service.clear()

    # Insert via rag.cache_service
    rag.cache_service.set("cross_test_key", {"test": "data"}, doc_id="doc_cross_1")

    # Lookup via query.cache_service and services.cache_service
    assert query.cache_service.get("cross_test_key") == {"test": "data"}
    assert services.cache_service.get("cross_test_key") == {"test": "data"}

    # Invalidate via documents.cache_service
    documents.cache_service.invalidate_doc("doc_cross_1")
    assert query.cache_service.get("cross_test_key") is None
    assert rag.cache_service.get("cross_test_key") is None

def test_reimport_identity():
    """Verify that re-importing the core services module preserves singleton object identity."""
    import backend.app.core.services as s1

    assert s1.embedding_service is services.embedding_service
    assert s1.qdrant_service is services.qdrant_service
    assert s1.cache_service is services.cache_service
    assert s1.rag_service is services.rag_service
