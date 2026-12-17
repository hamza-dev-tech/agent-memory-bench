"""Offline adapter checks. The last two tests also exercise the optional package."""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from membench import dataset, embeddings
from membench.adapters import zer0dex_adapter
from membench.adapters.base import Chunk
from membench.config import Config
from membench.metrics import load_log
from membench.runner import Runner
from scripts.reproduce import OPEN_SOURCE
from scripts.run import build_system


def test_zer0dex_is_optional(monkeypatch):
    cfg = Config()
    assert "zer0dex" not in cfg.systems
    assert "zer0dex" not in OPEN_SOURCE
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "zer0dex.server", None)
    system = build_system("zer0dex", cfg)
    assert (system.key, system.track) == ("zer0dex", "baseline")
    with pytest.raises(RuntimeError, match="pip install zer0dex"):
        system.setup()


def test_handler_contract(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.user_id, payload))
            if payload["text"] == "fail":
                raise ValueError("extraction failed")
            count = 0 if payload["text"] == "duplicate" else 1
            body = {"count": count} if self.path == "/add" else {
                "memories": [{"text": "first", "score": 0.8}, {"text": "second", "score": 0.6}],
                "answer": "ignore this",
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    memory = Mock()
    monkeypatch.setitem(sys.modules, "zer0dex.server", SimpleNamespace(Mem0Handler=Handler))
    monkeypatch.setattr(zer0dex_adapter, "_memory_class", lambda: memory)
    embedder = Mock()
    monkeypatch.setattr(zer0dex_adapter, "langchain_embeddings", embedder)
    cfg = Config()
    monkeypatch.setattr(cfg, "require_llm_key", lambda: "fixture")
    system = build_system("zer0dex", cfg)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        system.setup()
    monkeypatch.delenv("OPENROUTER_API_KEY")
    system.setup()
    try:
        system.reset("conv")
        config = memory.from_config.call_args.args[0]
        embedder.assert_called_once_with(cfg, prefixes=False)
        assert config["embedder"]["config"]["model"] is embedder.return_value
        assert config["llm"]["config"]["model"] == cfg.llm_model
        assert config["llm"]["config"]["openai_base_url"] == cfg.llm_base_url
        assert config["llm"]["config"]["temperature"] == cfg.llm_temperature
        text = "[May 8] Anne: café"
        assert system.add("conv", text, {"speaker": "Anne"}) >= 0
        system.flush("conv")
        found = system.search("conv", "where?", 2)
        assert requests == [
            ("/add", "conv", {"text": text}),
            ("/query", "conv", {"text": "where?", "limit": 2}),
        ]
        assert found.chunks == [Chunk("first", 0.8), Chunk("second", 0.6)]
        system.add("conv", "duplicate", {})
        system.flush("conv")  # one unproductive turn is fine
        system.reset("conv")
        system.flush("conv")  # no writes yet
        system.add("conv", "duplicate", {})
        with pytest.raises(RuntimeError, match="no memories"):
            system.flush("conv")
        with pytest.raises(ValueError, match="extraction failed"):
            system.add("conv", "fail", {})
        with pytest.raises(RuntimeError, match="reset"):
            system.search("other", "where?", 1)
    finally:
        system.teardown()
    assert not Path(config["history_db_path"]).parent.exists()
    assert memory.from_config.return_value.close.call_count == 2


@pytest.fixture
def local_config(monkeypatch, tmp_path):
    """Use the released handler and local store. Only the model calls are fixtures."""
    pytest.importorskip("zer0dex.server")
    pytest.importorskip("langchain")

    monkeypatch.setenv("MEM0_DIR", str(tmp_path))
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = Config(llm_base_url="http://127.0.0.1:1/v1", embed_dim=2)
    monkeypatch.setattr(cfg, "require_llm_key", lambda: "fixture")

    def encode(cfg, texts):
        return [[1.0, 0.0] if "Atlas" in text else [-1.0, 0.0] for text in texts]

    monkeypatch.setattr(embeddings, "_encode", encode)
    return cfg


def test_zer0dex_chroma_round_trip(monkeypatch, local_config):
    from openai.resources.chat.completions import Completions

    def extract(self, **kwargs):
        assert kwargs["model"] == local_config.llm_model
        content = json.dumps({"memory": [{"text": "Atlas ships in May"}]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(Completions, "create", extract)
    system = build_system("zer0dex", local_config)
    system.setup()
    try:
        system.reset("same")
        with pytest.raises(RuntimeError, match="400"):
            system.add("same", "", {})
        for _ in range(2):
            system.add("same", "[May 1] Anne: Atlas ships later this month", {})
        system.flush("same")
        assert system.search("same", "When does Atlas ship?", 2).context == "Atlas ships in May"
        assert not system.search("same", "What color is the car?", 1).chunks
        assert not system.search("same", "?", 1).chunks
        system.reset("same")
        assert not system.search("same", "When does Atlas ship?", 1).chunks
    finally:
        system.teardown()


@pytest.mark.parametrize("field", ["memory", "facts"])
def test_zer0dex_published_workload(monkeypatch, local_config, tmp_path, field):
    """Check traffic through the runner, without grading recall or calling a model."""
    from openai.resources.chat.completions import Completions
    from test_harness import FakeChat, FakeJudge

    cfg = local_config
    if not cfg.dataset_path.exists():
        pytest.skip("run scripts/fetch_locomo.py first")
    convs = dataset.build(cfg.dataset_path, 1, 120, 28, cfg.seed)
    turns = [turn.as_memory_text() for conv in convs for turn in conv.turns]
    calls = []

    def extract(self, **kwargs):
        turn = turns[len(calls)]
        assert turn in kwargs["messages"][-1]["content"]
        calls.append(turn)
        content = json.dumps({field: [{"text": turn}]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(Completions, "create", extract)
    log = tmp_path / "probes.jsonl"
    chat = FakeChat()
    runner = Runner(cfg, chat, FakeJudge(), log)
    system = build_system("zer0dex", cfg)
    if field == "facts":
        # Mem0 can accept the wrong extraction schema and return zero facts on every turn.
        with pytest.raises(RuntimeError, match="no memories"):
            runner.run_system(system, convs)
        assert calls == turns and chat.calls == 0 and not load_log(log)[0]
        return
    result = runner.run_system(system, convs)
    assert calls == turns and result.ingest_turns == 419
    assert not result.errors and (result.probes, result.adversarial) == (120, 28)
    probes, _, _ = load_log(log)
    assert len(probes) == 120 and all(p.context_chars > 0 for p in probes)
    resumed = Runner(cfg, FakeChat(), FakeJudge(), log).run_system(build_system("zer0dex", cfg), convs)
    assert resumed.probes == 0
