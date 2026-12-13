"""Optional local integration check against a disposable Fidelis 0.2.0 server."""

import os

import pytest

from membench.adapters.fidelis_adapter import FidelisSystem
from membench.config import CONFIG


@pytest.mark.skipif(
    not os.environ.get("FIDELIS_BENCH_SERVER") or not os.environ.get("FIDELIS_BENCH_DIR"),
    reason="requires a local Fidelis 0.2.0 server and task-owned scratch",
)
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
    system = FidelisSystem(CONFIG, track="recommended")
    system.root = tmp_path
    system.server = tmp_path / "missing-server"
    system.embedding_url = "http://127.0.0.1:11434"

    def fail(*args, **kwargs):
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


@pytest.mark.skipif(
    not os.environ.get("FIDELIS_BENCH_SERVER") or not os.environ.get("FIDELIS_BENCH_DIR"),
    reason="requires a local Fidelis 0.2.0 server and task-owned scratch",
)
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


@pytest.mark.skipif(
    not os.environ.get("FIDELIS_BENCH_SERVER") or not os.environ.get("FIDELIS_BENCH_DIR"),
    reason="requires a local Fidelis 0.2.0 server and task-owned scratch",
)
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
