from typing import Any, Optional, Dict, Set
import threading

class InMemoryCache:
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._cache: Dict[str, Any] = {}
        self._doc_keys: Dict[str, Set[str]] = {}
        self._lock = threading.Lock()
        
    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            # Simple get; we implement LRU by popping and re-inserting
            if key in self._cache:
                value = self._cache.pop(key)
                self._cache[key] = value
                return value
            return None
            
    def set(self, key: str, value: Any, doc_id: Optional[str] = None):
        with self._lock:
            if key in self._cache:
                del self._cache[key]
            elif len(self._cache) >= self.max_size:
                # FIFO/LRU eviction: remove first item (oldest inserted)
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                # Cleanup reverse mapping
                for doc, keys in list(self._doc_keys.items()):
                    keys.discard(oldest_key)
                    if not keys:
                        del self._doc_keys[doc]
            self._cache[key] = value
            if doc_id:
                self._doc_keys.setdefault(doc_id, set()).add(key)

    def invalidate_doc(self, doc_id: str) -> int:
        """Invalidate all cached responses associated with a specific document ID."""
        with self._lock:
            keys_to_remove = self._doc_keys.pop(doc_id, set())
            removed = 0
            for k in keys_to_remove:
                if k in self._cache:
                    del self._cache[k]
                    removed += 1
            return removed

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._doc_keys.clear()
