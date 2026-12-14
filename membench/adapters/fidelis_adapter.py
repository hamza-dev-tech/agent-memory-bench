"""Fidelis 0.2.0 and opt-in 0.3.0rc2: verbatim turns, isolated per-conversation stores.

The baseline routes embeddings through the benchmark's shared LocalEmbedder;
the optional recommended track uses local Ollama nomic-embed-text. The
adapter checks the server listener with lsof before every HTTP request. The
runner includes these checks in ingest time. Search timing excludes them.
Baseline latency includes the local bridge overhead.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from ..fidelis_embed_server import SharedOllamaEmbedServer
from .base import Chunk, MemorySystem, SearchResult, timed


class FidelisSystem(MemorySystem):
    key = "fidelis"
    label = "Fidelis"
    track = "baseline"
    version = "0.2.0"

    def __init__(self, cfg, track="baseline", *, preview=False):
        self.track = track
        if track not in ("baseline", "recommended"):
            raise ValueError("Unknown Fidelis track")
        self.preview = preview
        if preview:
            # Resume uses (system, track, probe), not the version string.
            self.key = "fidelisrc2"
            self.version = "0.3.0rc2"
            self.label = "Fidelis 0.3.0rc2"
        self.bridge = SharedOllamaEmbedServer(cfg, strict=preview) if track == "baseline" else None
        if self.bridge is None:
            self.label += " (recommended config)"
        embeddings = (
            f"shared {cfg.embed_model} via local bridge, including bridge latency"
            if self.bridge
            else "Ollama nomic-embed-text, different host and configuration from baseline"
        )
        self.config_notes = (
            f"Fidelis {self.version} verbatim turns, {embeddings}. Speaker and timestamp in turn "
            "text, other metadata ignored. Ingest includes lsof ownership checks per turn "
            "and at flush, limiting latency comparisons. Search excludes these checks."
        )
        if preview:
            self.config_notes += " Server-side passage indexing, full original turns returned."
            if self.bridge:
                self.config_notes += " Bridge checks the shared token limit before embedding."
        self.process = None
        self.directory = None
        self.user_key = None

    def setup(self):
        variable = "FIDELIS_RC2_BENCH_SERVER" if self.preview else "FIDELIS_BENCH_SERVER"
        self.server = Path(os.environ[variable]).resolve(strict=True)
        self.root = Path(os.environ["FIDELIS_BENCH_DIR"]).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("FIDELIS_BENCH_DIR must be a directory")
        if self.bridge:
            self.embedding_url = self.bridge.start()
        else:
            port = int(os.environ.get("FIDELIS_BENCH_OLLAMA_PORT", "11434"))
            if not 1 <= port <= 65535:
                raise ValueError("FIDELIS_BENCH_OLLAMA_PORT must be between 1 and 65535")
            self.embedding_url = f"http://127.0.0.1:{port}"

    def _verify_owner(self):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Fidelis server is not running")
        listener = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{self.port}", "-sTCP:LISTEN", "-t"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if listener.returncode != 0 or listener.stdout.split() != [str(self.process.pid)]:
            raise ConnectionError("Fidelis server does not own the loopback listener")

    def _request(self, path, payload=None, *, verify=True):
        if verify:
            self._verify_owner()
        data = None if payload is None else json.dumps(payload).encode()
        req = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(req, timeout=60) as response:
            return json.load(response)

    def _operation(self, operation):
        return self.bridge.during(operation) if self.bridge else nullcontext()

    def _check(self, user_key):
        if self.user_key != user_key or self.process is None or self.process.poll() is not None:
            raise RuntimeError("Fidelis conversation is not active")

    def _settled_health(self):
        # Keep the bridge in query mode until the background search canary
        # finishes. Never retry a measured search or write.
        deadline = time.monotonic() + 30
        while True:
            health = self._request("/health")
            if health.get("version") != self.version or health.get("queued") != 0:
                raise RuntimeError("Unexpected Fidelis version or queued writes")
            if not self.preview or not health.get("probe_refreshing"):
                return health
            if time.monotonic() >= deadline:
                raise RuntimeError("Fidelis readiness probe timed out")
            time.sleep(0.1)

    def reset(self, run_key):
        self._stop_child()
        self.directory = Path(tempfile.mkdtemp(prefix="fidelis-run-", dir=self.root))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("COGITO_", "FIDELIS_"))
            and k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
        }
        env.update(
            {
                "COGITO_STORE_PATH": str(self.directory / "store"),
                "FIDELIS_QUEUE_DIR": str(self.directory / "queue"),
                "COGITO_OLLAMA_URL": self.embedding_url,
                "COGITO_EMBED_MODEL": "membench-shared" if self.bridge else "nomic-embed-text",
                "ANONYMIZED_TELEMETRY": "False",
                "MEM0_TELEMETRY": "False",
            }
        )
        try:
            self.process = subprocess.Popen(
                [
                    str(self.server),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--config",
                    str(self.directory / "absent.json"),
                ],
                cwd=self.directory,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for _ in range(100):
                if self.process.poll() is not None:
                    raise RuntimeError("Fidelis server exited during startup")
                try:
                    self._verify_owner()
                    break
                except ConnectionError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Fidelis server did not start")
            with self._operation("search"):
                self._settled_health()
                self._request("/query", {"text": "readiness", "limit": 1})
                health = self._settled_health()
            if health.get("status") != "ok" or health.get("count") != 0:
                raise RuntimeError("Fidelis store is not ready and empty")
            self.user_key = run_key
        except BaseException:
            self._stop_child()
            raise

    def add(self, user_key, text, meta):
        self._check(user_key)
        self._verify_owner()
        with timed() as elapsed, self._operation("write"):
            result = self._request("/store", {"text": text}, verify=False)
            if result.get("status") != "stored" or result.get("degraded") or result.get("queued_total") != 0:
                raise RuntimeError("Fidelis did not store the turn synchronously")
        return elapsed[0]

    def flush(self, user_key):
        self._check(user_key)
        if self.preview:
            with self._operation("search"):
                if self._settled_health().get("status") != "ok":
                    raise RuntimeError("Fidelis is not ready after ingest")
        elif self._request("/health").get("queued") != 0:
            raise RuntimeError("Fidelis has queued writes")

    def search(self, user_key, query, k):
        self._check(user_key)
        self._verify_owner()
        with timed() as elapsed, self._operation("search"):
            result = self._request("/query", {"text": query, "limit": k}, verify=False)
        return SearchResult(
            [Chunk(text=item["text"], score=item.get("score")) for item in result["memories"]],
            elapsed[0],
            raw=result,
        )

    def teardown(self):
        self._stop_child()
        if self.bridge:
            self.bridge.stop()

    def _stop_child(self):
        self.user_key = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        if self.directory is not None:
            shutil.rmtree(self.directory)
            self.directory = None
