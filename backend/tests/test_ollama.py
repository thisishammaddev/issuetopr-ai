from app import llm


def _clear(monkeypatch):
    for name in ("OLLAMA_MODEL", "OPENROUTER_API_KEY", "GROQ_API_KEY",
                 "GEMINI_API_KEY", "LLM_PREFER"):
        monkeypatch.delenv(name, raising=False)


def test_local_ollama_first_by_default(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5-coder:1.5b")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert llm.llm_mode() == "ollama:qwen2.5-coder:1.5b"
    assert [p[0] for p in llm._providers()] == ["ollama:qwen2.5-coder:1.5b", "openrouter"]


def test_online_first_when_preferred(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5-coder:1.5b")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_PREFER", "online")
    assert llm.llm_mode() == "openrouter"


def test_mock_when_nothing_configured(monkeypatch):
    _clear(monkeypatch)
    assert llm.llm_mode() == "mock"
    assert llm._generate("s", "u") is None


def test_fallback_to_next_provider(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5-coder:1.5b")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "online answer"}}]}

    def fake_post(url, **kwargs):
        calls.append(url)
        if "11434" in url:
            raise RuntimeError("ollama down")
        return FakeResponse()

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    assert llm._generate("s", "u") == "online answer"
    assert len(calls) == 2  # local tried first, online fallback second
