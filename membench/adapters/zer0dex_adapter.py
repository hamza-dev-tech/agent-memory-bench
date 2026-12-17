"""zer0dex retrieval server, with the benchmark's models in place of Ollama.

Run the released /add and /query handler over a private socket pair. This keeps
its score cutoff, ordering and response shape without opening an unauthenticated
listener that could trigger model calls. Timings include the HTTP exchange.
The optional human-written Markdown index has no counterpart in LoCoMo.
"""
from __future__ import annotations

import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from ..embeddings import langchain_embeddings
from .base import Chunk, MemorySystem, SearchResult, timed
from .mem0_adapter import _memory_class


def _request(sock, path, payload):
    with sock:
        client = HTTPConnection("localhost")
        client.sock = sock
        client.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        with client.getresponse() as response:
            data = json.load(response)
            if response.status != 200:
                raise RuntimeError(f"zer0dex {path} ({response.status}): {data['error']}")
            return data


def _close(memory):
    # Memory.close() closes SQLite only. Chroma may also have an entity collection.
    with ExitStack() as stack:
        stack.callback(memory.close)
        stack.callback(memory.llm.client.close)
        stack.callback(memory.vector_store.client.close)
        if getattr(memory, "_entity_store", None) is not None:
            stack.callback(memory._entity_store.client.close)


class Zer0dexSystem(MemorySystem):
    key = "zer0dex"
    label = "zer0dex (retrieval server)"
    track = "baseline"

    def __init__(self, cfg):
        self.cfg = cfg
        self._stack = ExitStack()
        self._handler = None
        try:
            self.version = ", ".join(f"{p} {version(p)}" for p in ("zer0dex", "mem0ai", "chromadb"))
        except PackageNotFoundError:
            self.version = "zer0dex unknown"
        self.config_notes = (
            "zer0dex /add and /query over private HTTP, Chroma, default score cutoff, "
            f"{cfg.llm_model} extraction, {cfg.embed_model} without prefixes as in Mem0, "
            "speaker and timestamp in turn text, no separate metadata or Markdown index"
        )

    def setup(self):
        if os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("Unset OPENROUTER_API_KEY so Mem0 uses the benchmark's extraction endpoint.")
        try:
            from zer0dex.server import Mem0Handler

            self._embeddings = langchain_embeddings(self.cfg, prefixes=False)
        except ImportError as e:
            raise RuntimeError("Run: pip install zer0dex==0.1.4 mem0ai==2.2.1 langchain") from e
        self._base = Mem0Handler
        self._memory = _memory_class()

    def reset(self, run_key):
        self.teardown()
        self._writes = self._stored = 0
        cfg = self.cfg
        with ExitStack() as stack:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="zer0dex-")))
            memory = self._memory.from_config({
                "vector_store": {
                    "provider": "chroma",
                    "config": {"collection_name": "zer0dex", "path": str(root / "chroma")},
                },
                "history_db_path": str(root / "history.db"),
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": cfg.llm_model, "temperature": cfg.llm_temperature,
                        "openai_base_url": cfg.llm_base_url, "api_key": cfg.require_llm_key(),
                    },
                },
                "embedder": {
                    # Mem0 passes writes and queries alike to embed_query.
                    "provider": "langchain",
                    "config": {"model": self._embeddings, "embedding_dims": cfg.embed_dim},
                },
            })
            stack.callback(_close, memory)
            self._pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            self._handler = type("Handler", (self._base,), {"memory": memory, "user_id": run_key})
            self._stack = stack.pop_all()

    def teardown(self):
        self._handler = None
        self._stack.close()

    def _post(self, user_key, path, payload):
        if self._handler is None or user_key != self._handler.user_id:
            raise RuntimeError("Call reset with this conversation key first.")
        # The client reads concurrently so large responses cannot fill the socket
        # buffer. The handler runs here, so its exceptions reach the runner.
        client, server = socket.socketpair()
        with server:
            response = self._pool.submit(_request, client, path, payload)
            self._handler(server, ("127.0.0.1", 0), None)
        return response.result()

    def add(self, user_key, text, meta):
        with timed() as t:
            result = self._post(user_key, "/add", {"text": text})
        self._writes += 1
        self._stored += result["count"]
        return t[0]

    def flush(self, user_key):
        # /add is synchronous. A duplicate or greeting may yield nothing, but
        # zero facts for a whole conversation can mean extraction silently failed.
        if self._writes and not self._stored:
            raise RuntimeError(
                f"zer0dex stored no memories across {self._writes} writes. "
                "Check the extraction response format before grading."
            )

    def search(self, user_key, query, k):
        with timed() as t:
            result = self._post(user_key, "/query", {"text": query, "limit": k})
        chunks = [Chunk(text=m["text"], score=m["score"]) for m in result["memories"]]
        return SearchResult(chunks, t[0])
