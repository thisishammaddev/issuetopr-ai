"""LLM access: local Ollama first, online APIs as fallback, mock last.

Teacher requirement: do not depend entirely on free online models/APIs,
whose token limits and quotas can stop the project. A local model served
by Ollama (https://ollama.com) runs on the developer's own computer with
no API tokens. Set OLLAMA_MODEL (e.g. qwen2.5-coder:1.5b) and the backend
uses the local model first; if it is unreachable, it falls back to the
online providers, then to deterministic mock output. Set
LLM_PREFER=online to flip the order (online first, local fallback).

Note: a deployed backend (e.g. Render) cannot reach Ollama on a personal
PC. Local mode applies when the backend runs on the same computer as
Ollama (the normal development/demo setup).

Keys are read only from environment variables. They are never logged,
returned by the API, or written to disk by this application.
"""
import os

import httpx


def _ollama_provider() -> tuple[str, str, str, str] | None:
    model = os.getenv("OLLAMA_MODEL", "").strip()
    if not model:
        return None
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip().rstrip("/")
    # Ollama's OpenAI-compatible endpoint ignores the key; a placeholder is
    # required by the API shape.
    return (f"ollama:{model}", base_url, "ollama", model)


def _online_providers() -> list[tuple[str, str, str, str]]:
    providers = []
    if os.getenv("OPENROUTER_API_KEY"):
        providers.append((
            "openrouter",
            "https://openrouter.ai/api/v1",
            os.environ["OPENROUTER_API_KEY"],
            os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        ))
    if os.getenv("GROQ_API_KEY"):
        providers.append((
            "groq",
            "https://api.groq.com/openai/v1",
            os.environ["GROQ_API_KEY"],
            os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        ))
    if os.getenv("GEMINI_API_KEY"):
        providers.append((
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            os.environ["GEMINI_API_KEY"],
            os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        ))
    return providers


def _providers() -> list[tuple[str, str, str, str]]:
    """Ordered provider chain: local first by default, online fallback."""
    local = _ollama_provider()
    online = _online_providers()
    if os.getenv("LLM_PREFER", "").strip().lower() == "online":
        return online + ([local] if local else [])
    return ([local] if local else []) + online


def llm_mode() -> str:
    providers = _providers()
    return providers[0][0] if providers else "mock"


def _timeout_for(provider_name: str) -> float:
    if provider_name.startswith("ollama:"):
        # Local CPU inference is slower; give it room.
        return float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180") or "180")
    return float(os.getenv("LLM_TIMEOUT_SECONDS", "30") or "30")


def generate(system: str, user: str) -> str | None:
    """Return model text, or None so callers can use deterministic mock output.

    When LangSmith tracing is enabled, the call is traced as an
    "llm_generate" run nested under the graph run that triggered it.
    """
    from .tracing import langsmith_enabled

    if langsmith_enabled():
        global _traced_generate
        if _traced_generate is None:
            from langsmith import traceable

            _traced_generate = traceable(name="llm_generate", run_type="llm")(_generate)
        return _traced_generate(system, user)
    return _generate(system, user)


_traced_generate = None


def _generate(system: str, user: str) -> str | None:
    for name, base_url, api_key, model in _providers():
        try:
            response = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": 0.2,
                },
                timeout=_timeout_for(name),
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            continue  # quota exhausted / offline / local down: try next provider
    return None


def chat_with_tools(messages: list[dict], tools: list[dict]) -> dict | None:
    """One chat-completions call with function/tool calling.

    Tries each provider in order. Returns the assistant message dict
    (content and/or tool_calls), or None in mock mode / on error so the
    agent can use its fallback router. Small local models may not support
    tool calling well; the agent's deterministic router covers that case.
    """
    for name, base_url, api_key, model in _providers():
        try:
            response = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.2,
                },
                timeout=_timeout_for(name),
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]
        except Exception:
            continue
    return None
