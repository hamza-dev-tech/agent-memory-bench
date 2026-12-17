"""Adapter tests and optional checks against disposable Fidelis servers."""

import os

import pytest

from membench.adapters.fidelis_adapter import FidelisSystem
from membench.config import CONFIG

real_server = pytest.mark.skipif(
    not os.environ.get("FIDELIS_BENCH_SERVER") or not os.environ.get("FIDELIS_BENCH_DIR"),
    reason="requires a local Fidelis 0.3.0 server and task-owned scratch",
)


@real_server
@pytest.mark.parametrize("track", ["baseline", "recommended"])
def test_conversation_isolation(track):
    system = FidelisSystem(CONFIG, track=track)
    system.setup()
    try:
        system.reset("first")
        system.add("first", "The secret project fruit is a tangerine.", {})
        system.flush("first")
        assert "tangerine" in system.search("first", "secret project fruit", 5).context
        system.reset("second")
        assert "tangerine" not in system.search("second", "secret project fruit", 5).context
        system.add("second", "The backup vehicle is a bicycle.", {})
        system.flush("second")
        assert "bicycle" in system.search("second", "backup vehicle", 5).context
        with pytest.raises(RuntimeError):
            system.search("first", "fruit", 5)
    finally:
        system.teardown()


def test_bridge_routes_write_and_search_to_the_shared_embedder(monkeypatch):
    import json
    from types import SimpleNamespace
    from urllib.request import Request, urlopen

    from membench.fidelis_embed_server import SharedOllamaEmbedServer

    class FakeEmbedder:
        def __init__(self, cfg):
            self.calls = []

        def warmup(self):
            pass

        def embed_documents(self, texts):
            self.calls.append(("document", texts))
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            self.calls.append(("query", text))
            return [0.0, 1.0]

    monkeypatch.setattr("membench.fidelis_embed_server.LocalEmbedder", FakeEmbedder)
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="test-revision"))
    monkeypatch.setattr("membench.fidelis_embed_server._load", lambda cfg: (None, model, None))
    server = SharedOllamaEmbedServer(CONFIG)
    url = server.start()
    try:

        def embed(text):
            request = Request(
                url + "/api/embed",
                data=json.dumps({"model": "membench-shared", "input": text}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request) as response:
                return json.load(response)["embeddings"]

        with server.during("write"):
            assert embed("same verbatim text") == [[1.0, 0.0]]
        with server.during("search"):
            assert embed("query text") == [[0.0, 1.0]]
        assert server.embedder.calls == [("document", ["same verbatim text"]), ("query", "query text")]
    finally:
        server.stop()


def test_queued_write_is_rejected(monkeypatch):
    system = FidelisSystem(CONFIG, track="recommended")
    monkeypatch.setattr(system, "_check", lambda key: None)
    monkeypatch.setattr(system, "_verify_owner", lambda: None)
    monkeypatch.setattr(system, "_request", lambda *args, **kwargs: {"status": "queued", "queued_total": 1})
    with pytest.raises(RuntimeError, match="synchronously"):
        system.add("x", "test", {})


def test_start_failure_cleans_disposable_directory(monkeypatch, tmp_path):
    from pathlib import Path

    system = FidelisSystem(CONFIG, track="recommended")
    system.root = tmp_path
    system.server = tmp_path / "missing-server"
    system.embedding_url = "http://127.0.0.1:11434"

    def fail(*args, **kwargs):
        assert Path(kwargs["env"]["MEM0_DIR"]) == kwargs["cwd"] / "mem0"
        raise FileNotFoundError("server missing")

    monkeypatch.setattr("membench.adapters.fidelis_adapter.subprocess.Popen", fail)
    with pytest.raises(FileNotFoundError):
        system.reset("first")
    assert list(tmp_path.iterdir()) == []
    assert system.process is None


def test_request_refuses_another_process_listener(monkeypatch):
    from types import SimpleNamespace

    system = FidelisSystem(CONFIG, track="recommended")
    system.process = SimpleNamespace(pid=123, poll=lambda: None)
    system.port = 12345
    monkeypatch.setattr(
        "membench.adapters.fidelis_adapter.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="456\n"),
    )
    with pytest.raises(ConnectionError, match="does not own"):
        system._request("/health")


@real_server
def test_baseline_runner_with_fake_answerer(tmp_path):
    from test_harness import FakeChat, FakeJudge

    from membench.dataset import Conversation, Probe, Turn
    from membench.runner import Runner

    conversation = Conversation(
        conversation_id="synthetic",
        speakers=("A", "B"),
        turns=[Turn("A", "The project fruit is a tangerine.", "D1:1", "D1", "2026-01-01")],
        probes=[Probe("p1", "synthetic", "What is the project fruit?", "tangerine", 4, ["D1:1"])],
    )
    summary = Runner(CONFIG, FakeChat(), FakeJudge(), tmp_path / "probes.jsonl").run_system(
        FidelisSystem(CONFIG), [conversation]
    )
    assert summary.ingest_failures == 0
    assert summary.probes == 1
    assert summary.track == "baseline"


@real_server
def test_baseline_real_server_embeds_verbatim_inputs(monkeypatch):
    system = FidelisSystem(CONFIG)
    system.setup()
    try:
        calls = []
        real_documents = system.bridge.embedder.embed_documents
        real_query = system.bridge.embedder.embed_query

        def documents(texts):
            calls.append(("document", list(texts)))
            return real_documents(texts)

        def query(text):
            calls.append(("query", text))
            return real_query(text)

        monkeypatch.setattr(system.bridge.embedder, "embed_documents", documents)
        monkeypatch.setattr(system.bridge.embedder, "embed_query", query)
        system.reset("first")
        calls.clear()
        text = "[2026-01-01] Alice: The project fruit is a tangerine."
        system.add("first", text, {})
        system.search("first", "What is the project fruit?", 3)
        assert calls == [("document", [text]), ("query", "What is the project fruit?")]
    finally:
        system.teardown()


@real_server
def test_published_retrieval():
    """Exercise the published queries without an answerer, judge or results log."""
    from membench import dataset
    from scripts.reproduce import check_workload
    from scripts.run import build_system

    assert check_workload()
    (conversation,) = dataset.build(CONFIG.dataset_path, 1, 120, 28, CONFIG.seed)
    assert len(conversation.turns) == 419 and len(conversation.probes) == 120
    corpus = {turn.as_memory_text() for turn in conversation.turns}
    system = build_system("fidelis030", CONFIG)
    key = conversation.conversation_id
    system.setup()
    try:
        system.reset(key)
        for turn in conversation.turns:
            system.add(key, turn.as_memory_text(), {})
        system.flush(key)
        for probe in conversation.probes:
            found = system.search(key, probe.question, 10)
            texts = {chunk.text for chunk in found.chunks}
            assert len(texts) == len(found.chunks) == 10, probe.probe_id
            assert texts <= corpus, probe.probe_id
        print(f"{system.version}: 419 turns, 120 searches, 1,200 verbatim results. No grading.")
    finally:
        system.teardown()


def test_release_has_distinct_resume_keys_and_tracks():
    from membench.config import Config
    from scripts.run import build_system

    assert not any(key.startswith("fidelis") for key in Config().systems)
    rows = [build_system(name, CONFIG) for name in ("fidelis030", "fidelis030-recommended")]
    assert [(s.key, s.track, s.version) for s in rows] == [
        ("fidelis030", "baseline", "0.3.0"),
        ("fidelis030", "recommended", "0.3.0"),
    ]
    assert len({s.label for s in rows}) == 2
    assert "truncate=false" in rows[0].config_notes
    assert "Ollama nomic-embed-text" in rows[1].label


def test_waits_only_for_pending_health(monkeypatch):
    system = FidelisSystem(CONFIG, track="recommended")
    ready = dict(version=system.version, queued=0, status="ok", count=0)
    replies = iter([
        dict(ready, status="degraded", probe_refreshing=True, count=-1), ready,
        dict(ready, queued=1, probe_refreshing=True), dict(ready, version="0.2.0"),
    ])
    monkeypatch.setattr(system, "_request", lambda path: next(replies))
    assert system._settled_health() == ready
    for _ in range(2):
        with pytest.raises(RuntimeError, match="version or queued"):
            system._settled_health()


def test_bridge_rejects_overflow_before_embedding(monkeypatch):
    import json
    from types import SimpleNamespace
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from membench import fidelis_embed_server as bridge

    def tokenize(texts, truncation):
        assert truncation is False
        assert texts == [CONFIG.embed_doc_prefix + "long text"]
        return {"input_ids": [[0] * (bridge.MAX_TOKENS + 1)]}

    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="test-revision"))
    monkeypatch.setattr(bridge, "_load", lambda cfg: (tokenize, model, None))
    server = bridge.SharedOllamaEmbedServer(CONFIG)
    monkeypatch.setattr(server.embedder, "warmup", lambda: None)
    calls = []

    def embed_documents(texts):
        calls.append(texts)
        return [[1.0, 0.0]]

    monkeypatch.setattr(server.embedder, "embed_documents", embed_documents)
    url = server.start()
    try:
        with urlopen(url + "/api/tags", timeout=5) as response:
            assert len(json.load(response)["models"][0]["digest"]) == 64
        body = {"input": ["long text"], "model": server.model, "truncate": False}
        request = Request(url + "/api/embed", data=json.dumps(body).encode())
        with server.during("write"), pytest.raises(HTTPError) as error:
            urlopen(request, timeout=5)
        assert error.value.code == 400
        assert b"exceeds the context length" in error.value.read()
        assert not calls

        # Only a strict request should signal overflow back to Fidelis.
        body["truncate"] = True
        request = Request(url + "/api/embed", data=json.dumps(body).encode())
        with server.during("write"), urlopen(request, timeout=5) as response:
            assert json.load(response)["embeddings"] == [[1.0, 0.0]]
        assert calls == [["long text"]]
    finally:
        server.stop()


def test_recommended_port_is_loopback_only(monkeypatch, tmp_path):
    monkeypatch.setenv("FIDELIS_BENCH_DIR", str(tmp_path))
    monkeypatch.setenv("FIDELIS_BENCH_SERVER", str(tmp_path))
    system = FidelisSystem(CONFIG, track="recommended")
    for port in ("0", "65536", "11434/extra", "remote.example:11434"):
        monkeypatch.setenv("FIDELIS_BENCH_OLLAMA_PORT", port)
        with pytest.raises(ValueError):
            system.setup()
    monkeypatch.setenv("FIDELIS_BENCH_OLLAMA_PORT", "12345")
    system.setup()
    assert system.embedding_url == "http://127.0.0.1:12345"
