import threading
from typing import List, Dict, Tuple, Optional

class SessionMemoryManager:
    """
    Manages session-isolated conversation history memory for GraphMind.
    """
    def __init__(self, max_history_len: int = 5):
        self.max_history_len = max_history_len
        # Maps session_id -> list of tuples (user_query, assistant_response)
        self._history: Dict[str, List[Tuple[str, str]]] = {}
        self._lock = threading.Lock()

    def get_history(self, session_id: str) -> List[Tuple[str, str]]:
        if not session_id:
            return []
        with self._lock:
            return list(self._history.get(session_id, []))

    def add_turn(self, session_id: str, query: str, response: str):
        if not session_id or not query:
            return
        with self._lock:
            history = self._history.setdefault(session_id, [])
            history.append((query, response))
            if len(history) > self.max_history_len:
                history.pop(0)

    def clear(self, session_id: str):
        if not session_id:
            return
        with self._lock:
            self._history.pop(session_id, None)

    def clear_all(self):
        with self._lock:
            self._history.clear()
