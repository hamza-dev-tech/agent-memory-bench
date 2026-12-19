"""ClickHouse Loom adapter (self-hosted HTTP memory server).

Stores each conversation turn via POST /v1/memory.set inside a per-run namespace
and retrieves ranked context via POST /v1/memory.search (hybrid retrieval,
retrieved chunks only, never memory.ask). Expects a running ClickHouse Loom
server at LOOM_BASE_URL (default http://127.0.0.1:8080).
"""
from __future__ import annotations

import os
from typing import Any

import httpx

from .base import Chunk, MemorySystem, SearchResult, timed


class LoomSystem(MemorySystem):
    key = "loom"
    label = "ClickHouse Loom (self-hosted)"
    track = "baseline"

    def __init__(
        self,
        cfg: Any,
        *,
        base_url: str | None = None,
        api_token: str | None = None,
        org: str = "agent-memory-bench",
        agent: str = "membench",
        search_mode: str = "hybrid",
        timeout_s: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.cfg = cfg
        self.base_url = (base_url or os.environ.get("LOOM_BASE_URL") or "http://127.0.0.1:8080").rstrip("/")
        self.api_token = api_token if api_token is not None else os.environ.get("LOOM_API_TOKEN", "")
        self.org = org
        self.agent = agent
        self.search_mode = search_mode
        self.timeout_s = timeout_s
        self._client: httpx.Client | None = client
        self._owns_client = client is None
        self._namespace = "default"
        self._turn_counter = 0
        self.version = "clickhouse-loom server"
        self.config_notes = (
            f"self-hosted ClickHouse Loom at {self.base_url}, "
            f"POST /v1/memory.set + /v1/memory.search (search_mode={self.search_mode}, "
            f"retrieved text only, speaker and timestamp stored as tags/prefix)"
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    def _require_client(self) -> httpx.Client:
        if self._client is None:
            raise RuntimeError("LoomSystem.setup() must be called before using the adapter")
        return self._client

    def setup(self) -> None:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.base_url,
                headers=self._headers(),
                timeout=self.timeout_s,
            )
            self._owns_client = True
        resp = self._client.get("/v1/health")
        resp.raise_for_status()
        payload = resp.json() if resp.content else {}
        if isinstance(payload, dict) and payload.get("version"):
            self.version = f"clickhouse-loom {payload['version']}"

    def reset(self, run_key: str) -> None:
        client = self._require_client()
        self._namespace = f"amb/{run_key}"
        self._turn_counter = 0
        resp = client.post(
            "/v1/memory.clear",
            json={
                "org": self.org,
                "namespace": self._namespace,
                "agent": self.agent,
                "confirm_subject": self.agent,
            },
        )
        if resp.status_code != 404:
            resp.raise_for_status()

    def add(self, user_key: str, text: str, meta: dict[str, Any]) -> float:
        client = self._require_client()
        self._turn_counter += 1
        speaker = str(meta.get("speaker") or "").strip()
        timestamp = str(meta.get("timestamp") or "").strip()
        dia_id = str(meta.get("dia_id") or f"turn-{self._turn_counter}").strip()
        session = str(meta.get("session") or "").strip()

        prefix_parts = [p for p in (timestamp, speaker) if p]
        value = f"[{' | '.join(prefix_parts)}] {text}" if prefix_parts else text

        tags = [f"dia_id:{dia_id}"]
        if speaker:
            tags.append(f"speaker:{speaker}")
        if session:
            tags.append(f"session:{session}")

        body: dict[str, Any] = {
            "org": self.org,
            "namespace": self._namespace,
            "agent": self.agent,
            "user_id": user_key,
            "memory_key": f"turn/{dia_id}",
            "memory_type": "episodic",
            "value": value,
            "tags": tags,
        }
        with timed() as t:
            resp = client.post("/v1/memory.set", json=body)
            resp.raise_for_status()
        return t[0]

    def flush(self, user_key: str) -> None:
        # ClickHouse Loom indexes /v1/memory.set writes synchronously.
        return None

    def search(self, user_key: str, query: str, k: int) -> SearchResult:
        client = self._require_client()
        body = {
            "org": self.org,
            "namespace": self._namespace,
            "agent": self.agent,
            "user_id": user_key,
            "query": query,
            "top_k": k,
            "namespace_scope": "this",
            "search_mode": self.search_mode,
        }
        with timed() as t:
            resp = client.post("/v1/memory.search", json=body)
            resp.raise_for_status()
            data = resp.json()

        hits = data.get("results") or [] if isinstance(data, dict) else []
        chunks: list[Chunk] = []
        for hit in hits[:k]:
            content = str(
                hit.get("content_excerpt")
                or hit.get("value")
                or hit.get("text")
                or ""
            ).strip()
            if not content:
                continue
            score: float | None = None
            if isinstance(hit.get("score"), (int, float)):
                score = float(hit["score"])
            elif isinstance(hit.get("distance"), (int, float)):
                score = 1.0 - float(hit["distance"])
            source = str(hit.get("memory_key") or "") or None
            chunks.append(Chunk(text=content, score=score, source=source))

        return SearchResult(chunks=chunks, latency_s=t[0], raw=data if isinstance(data, dict) else None)

    def teardown(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None
