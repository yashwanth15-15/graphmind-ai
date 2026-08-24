import pytest
from backend.app.cache.service import InMemoryCache

def test_cache_set_get():
    cache = InMemoryCache(max_size=3)
    cache.set("key1", "value1")
    assert cache.get("key1") == "value1"
    assert cache.get("key2") is None

def test_cache_eviction():
    cache = InMemoryCache(max_size=3)
    cache.set("key1", "value1")
    cache.set("key2", "value2")
    cache.set("key3", "value3")
    
    # Cache is full now. Next insert should evict key1
    cache.set("key4", "value4")
    
    assert cache.get("key1") is None
    assert cache.get("key2") == "value2"
    assert cache.get("key3") == "value3"
    assert cache.get("key4") == "value4"

def test_cache_update_existing_key():
    cache = InMemoryCache(max_size=3)
    cache.set("key1", "value1")
    cache.set("key1", "new_value1")
    
    assert cache.get("key1") == "new_value1"
    
def test_cache_clear():
    cache = InMemoryCache(max_size=3)
    cache.set("key1", "value1")
    cache.clear()
    assert cache.get("key1") is None

def test_invalidate_doc():
    cache = InMemoryCache(max_size=10)
    cache.set("k1", "v1", doc_id="doc_A")
    cache.set("k2", "v2", doc_id="doc_A")
    cache.set("k3", "v3", doc_id="doc_B")

    assert cache.get("k1") == "v1"
    assert cache.get("k2") == "v2"
    assert cache.get("k3") == "v3"

    removed = cache.invalidate_doc("doc_A")
    assert removed == 2
    assert cache.get("k1") is None
    assert cache.get("k2") is None
    # doc_B cache entry remains completely intact
    assert cache.get("k3") == "v3"

def test_cache_isolation_between_doc_ids():
    cache = InMemoryCache(max_size=10)
    cache.set("query_doc1", {"ans": "1"}, doc_id="doc1")
    cache.set("query_doc2", {"ans": "2"}, doc_id="doc2")
    cache.set("query_global", {"ans": "global"}, doc_id=None)

    cache.invalidate_doc("doc1")
    assert cache.get("query_doc1") is None
    assert cache.get("query_doc2") == {"ans": "2"}
    assert cache.get("query_global") == {"ans": "global"}

def test_cache_eviction_cleans_doc_keys():
    cache = InMemoryCache(max_size=2)
    cache.set("k1", "v1", doc_id="doc1")
    cache.set("k2", "v2", doc_id="doc2")
    # Cache full. Inserting k3 evicts oldest (k1)
    cache.set("k3", "v3", doc_id="doc3")

    assert "doc1" not in cache._doc_keys
    assert cache.get("k1") is None
    assert cache.get("k2") == "v2"
    assert cache.get("k3") == "v3"
