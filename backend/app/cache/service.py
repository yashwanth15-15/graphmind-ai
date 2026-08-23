from typing import Any, Optional
import threading

class InMemoryCache:
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._cache = {}
        self._lock = threading.Lock()
        
    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            # Simple get; we could implement LRU by popping and re-inserting here
            if key in self._cache:
                value = self._cache.pop(key)
                self._cache[key] = value
                return value
            return None
            
    def set(self, key: str, value: Any):
        with self._lock:
            if key in self._cache:
                del self._cache[key]
            elif len(self._cache) >= self.max_size:
                # FIFO/LRU eviction: remove first item (oldest inserted)
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            self._cache[key] = value

    def clear(self):
        with self._lock:
            self._cache.clear()
