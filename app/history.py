from collections import defaultdict, deque
from threading import Lock
from typing import Deque, Dict, List, Tuple

Message = Tuple[str, str]


class ChatHistoryStore:
    """Small in-memory history store keyed by session_id."""

    def __init__(self, limit: int = 8) -> None:
        self.limit = limit
        self._items: Dict[str, Deque[Message]] = defaultdict(lambda: deque(maxlen=self.limit))
        self._lock = Lock()

    def get(self, session_id: str) -> List[Message]:
        with self._lock:
            return list(self._items[session_id])

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            self._items[session_id].append((question, answer))

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._items.pop(session_id, None)

    @staticmethod
    def format(history: List[Message]) -> str:
        if not history:
            return "Истории пока нет."
        lines = []
        for idx, (question, answer) in enumerate(history, start=1):
            lines.append(f"{idx}. Пользователь: {question}\n   Ассистент: {answer}")
        return "\n".join(lines)
