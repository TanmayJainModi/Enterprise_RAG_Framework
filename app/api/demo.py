"""
Limits for running the app as a public demo without logins (PUBLIC_DEMO=1).

Off by default. When on, each browser gets its own workspace, requests are limited per
visitor, documents expire after a day, and only a few questions run at once.
"""

import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Deque, Dict

from fastapi import HTTPException, Request

ENABLED = os.getenv("PUBLIC_DEMO", "0") == "1"
MAX_DOCUMENTS_PER_WORKSPACE = 5
MAX_DOCUMENTS_TOTAL = 300
MAX_CHUNKS_PER_DOCUMENT = 300
EXPIRE_HOURS = 24
QUESTION_WAIT_SECONDS = 45

_question_slots = threading.BoundedSemaphore(2)


class RateLimiter:
    """Allows `limit` calls per visitor in any `window` seconds."""

    def __init__(self, limit: int, window: float):
        self.limit, self.window = limit, window
        self._calls: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, visitor: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._calls) > 5000:  # forget visitors who have gone
                self._calls = {v: c for v, c in self._calls.items() if now - c[-1] < self.window}
            calls = self._calls.setdefault(visitor, deque())
            while calls and now - calls[0] >= self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return False
            calls.append(now)
            return True


def limit(calls: int, window: float):
    """Route dependency that rejects a visitor's requests above the limit."""
    limiter = RateLimiter(calls, window)

    def check(request: Request) -> None:
        if not ENABLED:
            return
        # The proxy adds the visitor's address last; earlier entries can be made up by the visitor
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        visitor = forwarded or (request.client.host if request.client else "unknown")
        if not limiter.allow(visitor):
            raise HTTPException(429, "You have reached the limit for this public demo. Wait a few minutes, then try again.")

    return check


@contextmanager
def question_slot():
    """Queues questions so a burst of visitors cannot exhaust the server."""
    if not ENABLED:
        yield
        return
    if not _question_slots.acquire(timeout=QUESTION_WAIT_SECONDS):
        raise HTTPException(503, "The demo is busy right now. Try again in a minute.")
    try:
        yield
    finally:
        _question_slots.release()
