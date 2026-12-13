"""Expose the harness embedder through the Ollama API Fidelis 0.2.0 uses.

The runner makes one synchronous write or search at a time. The adapter marks
that operation so this bridge can apply the same asymmetric prefixes as the
other baseline systems without changing the stored or returned conversation.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .embeddings import LocalEmbedder


class SharedOllamaEmbedServer:
    def __init__(self, cfg):
        self.embedder = LocalEmbedder(cfg)
        self.model = "membench-shared"
        self.operation = None
        self.lock = threading.Lock()
        self.server = None
        self.thread = None

    def start(self):
        self.embedder.warmup()
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, status, result):
                body = json.dumps(result).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    self.respond(200, {"models": [{"name": bridge.model, "model": bridge.model}]})
                else:
                    self.respond(404, {"error": "unsupported route"})

            def do_POST(self):
                if self.path not in ("/api/embeddings", "/api/embed"):
                    self.respond(404, {"error": "unsupported route"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 8 * 1024 * 1024:
                        raise ValueError("invalid request length")
                    payload = json.loads(self.rfile.read(length))
                    if payload.get("model") != bridge.model:
                        raise ValueError("unexpected model")
                    value = payload.get("prompt") if self.path == "/api/embeddings" else payload.get("input")
                    texts = [value] if isinstance(value, str) else value
                    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                        raise ValueError("invalid embedding input")
                    if bridge.operation == "write":
                        vectors = bridge.embedder.embed_documents(texts)
                    elif bridge.operation == "search":
                        vectors = [bridge.embedder.embed_query(t) for t in texts]
                    else:
                        raise ValueError("no active benchmark operation")
                    self.respond(
                        200,
                        {"embedding": vectors[0]}
                        if self.path == "/api/embeddings"
                        else {"embeddings": vectors},
                    )
                except Exception as exc:
                    self.respond(500, {"error": str(exc)})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    @contextmanager
    def during(self, operation):
        with self.lock:
            self.operation = operation
            try:
                yield
            finally:
                self.operation = None

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join()
            self.server = self.thread = None
