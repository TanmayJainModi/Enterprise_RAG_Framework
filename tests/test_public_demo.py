"""Public demo limits. No models or databases needed."""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

os.environ["TESTING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import demo, routes
from app.main import app

client = TestClient(app)


def request(address, forwarded=None):
    r = MagicMock()
    r.headers = {"x-forwarded-for": forwarded} if forwarded else {}
    r.client.host = address
    return r


def test_limits_each_visitor_separately_and_ignores_faked_addresses():
    check = demo.limit(2, 60)
    with patch.object(demo, "ENABLED", True):
        check(request("proxy", "1.1.1.1"))
        check(request("proxy", "9.9.9.9, 1.1.1.1"))
        with pytest.raises(HTTPException) as e:
            check(request("proxy", "8.8.8.8, 1.1.1.1"))
        assert e.value.status_code == 429
        check(request("proxy", "2.2.2.2"))


def test_limit_resets_after_the_window():
    limiter = demo.RateLimiter(1, 60)
    with patch.object(demo.time, "monotonic", side_effect=[0, 59, 60]):
        assert [limiter.allow("a") for _ in range(3)] == [True, False, True]


def test_nothing_is_limited_outside_the_demo():
    check = demo.limit(1, 60)
    for _ in range(5):
        check(request("1.1.1.1"))
    assert client.get("/v1/config").json()["public_demo"] is False


def space(names, total, filename="new.txt"):
    session = AsyncMock()
    session.scalars.return_value = names
    session.scalar.return_value = total
    factory = MagicMock()
    factory.return_value.__aenter__ = AsyncMock(return_value=session)
    factory.return_value.__aexit__ = AsyncMock(return_value=False)
    with patch.object(demo, "ENABLED", True), patch.object(routes, "async_session_factory", factory):
        asyncio.run(routes._check_demo_space(filename, "t"))


def test_document_caps():
    full = [f"{i}.txt" for i in range(demo.MAX_DOCUMENTS_PER_WORKSPACE)]
    space(full[1:], 10)
    space(full, 10, filename="0.txt")  # a new version of an existing document
    with pytest.raises(HTTPException) as e:
        space(full, 10)
    assert e.value.status_code == 409
    with pytest.raises(HTTPException) as e:
        space([], demo.MAX_DOCUMENTS_TOTAL)
    assert e.value.status_code == 503


def test_busy_demo_tells_the_visitor():
    with patch.object(demo, "ENABLED", True), patch.object(demo, "QUESTION_WAIT_SECONDS", 0.01), \
         demo.question_slot(), demo.question_slot():
        lines = client.post("/v1/ask/stream", json={"query": "hello?"}).text.splitlines()
    assert "busy" in json.loads(lines[-1])["detail"]
