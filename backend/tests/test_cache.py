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
