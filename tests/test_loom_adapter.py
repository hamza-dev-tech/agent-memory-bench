"""Offline unit tests for the ClickHouse Loom adapter."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from membench.adapters.loom_adapter import LoomSystem


def _mock_loom_transport(store: dict[str, list[dict]], calls: list[tuple[str, dict | None]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        payload = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((path, payload))

        if path == "/v1/health":
            return httpx.Response(200, json={"status": "ok", "version": "1.5.0"})

        if path == "/v1/memory.clear":
            ns = payload["namespace"]
            store.pop(ns, None)
            return httpx.Response(200, json={"cleared": True})

        if path == "/v1/memory.set":
            ns = payload["namespace"]
            store.setdefault(ns, []).append(payload)
            return httpx.Response(200, json={"memory_key": payload["memory_key"], "written": True})

        if path == "/v1/memory.search":
            ns = payload["namespace"]
            q_terms = {w.lower() for w in payload["query"].split() if len(w) > 2}
            matches = []
            for item in store.get(ns, []):
                if item.get("user_id") != payload.get("user_id"):
                    continue
                val = item["value"]
                overlap = sum(1 for term in q_terms if term in val.lower())
                if overlap > 0:
                    matches.append(
                        {
                            "memory_key": item["memory_key"],
                            "content_excerpt": val,
                            "distance": max(0.0, 1.0 - 0.2 * overlap),
                        }
                    )
            matches.sort(key=lambda x: x["distance"])
            return httpx.Response(200, json={"results": matches[: payload["top_k"]]})

        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def test_loom_adapter_lifecycle_and_retrieval():
    store: dict[str, list[dict]] = {}
    calls: list[tuple[str, dict | None]] = []
    client = httpx.Client(
        base_url="http://127.0.0.1:8080",
        transport=_mock_loom_transport(store, calls),
    )

    sys_under_test = LoomSystem(SimpleNamespace(), client=client)
    sys_under_test.setup()
    assert sys_under_test.version == "clickhouse-loom 1.5.0"

    sys_under_test.reset("conv-01")
    elapsed = sys_under_test.add(
        "user-1",
        "My favorite database is ClickHouse.",
        {"speaker": "Alice", "timestamp": "2026-05-01", "dia_id": "D1:1", "session": "1"},
    )
    assert elapsed >= 0.0
    sys_under_test.add(
        "user-1",
        "I live in Bengaluru.",
        {"speaker": "Alice", "timestamp": "2026-05-02", "dia_id": "D1:2", "session": "1"},
    )
    sys_under_test.flush("user-1")

    res = sys_under_test.search("user-1", "favorite database", k=3)
    assert len(res.chunks) == 1
    assert "ClickHouse" in res.chunks[0].text
    assert res.chunks[0].source == "turn/D1:1"
    assert res.chunks[0].score is not None and res.chunks[0].score > 0.0

    # Reset isolates conversations cleanly
    sys_under_test.reset("conv-02")
    empty = sys_under_test.search("user-1", "favorite database", k=3)
    assert empty.chunks == []

    sys_under_test.teardown()
    paths = [p for p, _ in calls]
    assert paths == [
        "/v1/health",
        "/v1/memory.clear",
        "/v1/memory.set",
        "/v1/memory.set",
        "/v1/memory.search",
        "/v1/memory.clear",
        "/v1/memory.search",
    ]


def test_build_system_registers_loom():
    import run as run_script

    adapter = run_script.build_system("loom", SimpleNamespace())
    assert isinstance(adapter, LoomSystem)
    assert adapter.key == "loom"
