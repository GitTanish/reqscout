"""Observability gates: no key -> off (zero network in tests); key -> env set + run config."""
import src.config as config
import src.observability as obs


def test_disabled_without_key_or_when_tracing_off(monkeypatch):
    monkeypatch.setattr(config, "LANGSMITH_API_KEY", "")
    monkeypatch.setattr(config, "LANGSMITH_TRACING", True)
    assert obs.tracing_enabled() is False
    assert obs.setup_observability() is None

    monkeypatch.setattr(config, "LANGSMITH_API_KEY", "ls-test")
    monkeypatch.setattr(config, "LANGSMITH_TRACING", False)
    assert obs.tracing_enabled() is False
    assert obs.setup_observability() is None


def test_enabled_sets_env_and_returns_project(monkeypatch):
    monkeypatch.setattr(config, "LANGSMITH_API_KEY", "ls-test")
    monkeypatch.setattr(config, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(config, "LANGSMITH_PROJECT", "reqscout-test")
    monkeypatch.setattr(config, "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    for k in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)

    assert obs.setup_observability() == "reqscout-test"
    import os
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "reqscout-test"


def test_run_config_shape(monkeypatch):
    monkeypatch.setattr(config, "LANGSMITH_PROJECT", "reqscout-test")
    cfg = obs.run_config("thread-1")
    assert cfg["configurable"]["thread_id"] == "thread-1"
    assert cfg["tags"] == ["reqscout"]
    assert cfg["metadata"] == {"thread_id": "thread-1", "project": "reqscout-test"}
