"""LLM router: Gemini (free tier) first, then Gemini Flash-Lite, then Groq.

Features that keep ShodhMitra inside free limits:
* a simple rate limiter (LLM_RPM requests per minute),
* a persistent cache (same prompt -> no new API call),
* automatic fallback when a provider returns a rate-limit or error,
* daily usage counters shown in the sidebar.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from datetime import date
from typing import Any

from core import config, db


class LLMUnavailable(RuntimeError):
    """Raised when no provider could answer."""


_rate_lock = threading.Lock()
_call_times: list[float] = []


def _wait_for_slot() -> None:
    """Block until we are below LLM_RPM calls in the last 60 seconds."""
    with _rate_lock:
        while True:
            t = time.time()
            while _call_times and t - _call_times[0] > 60:
                _call_times.pop(0)
            if len(_call_times) < config.LLM_RPM:
                _call_times.append(t)
                return
            time.sleep(max(0.5, 60 - (t - _call_times[0]) + 0.1))


def _record_usage(provider: str, tokens: int) -> None:
    day = date.today().isoformat()
    row = db.query_one("SELECT id FROM llm_usage WHERE day=? AND provider=?", (day, provider))
    if row:
        db.execute(
            "UPDATE llm_usage SET calls=calls+1, tokens=tokens+? WHERE id=?", (tokens, row["id"])
        )
    else:
        db.execute(
            "INSERT INTO llm_usage (day, provider, calls, tokens) VALUES (?,?,1,?)",
            (day, provider, tokens),
        )


def usage_today() -> dict:
    day = date.today().isoformat()
    rows = db.query("SELECT provider, calls, tokens FROM llm_usage WHERE day=?", (day,))
    return {
        "calls": sum(r["calls"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "by_provider": {r["provider"]: r for r in rows},
    }


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# --- providers -----------------------------------------------------------

_models: dict[str, Any] = {}


def _model(name: str):
    """Create LangChain chat models lazily (imports are slow)."""
    if name in _models:
        return _models[name]
    if name in ("gemini", "gemini-lite", "gemini-alias"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_id = {"gemini": config.GEMINI_MODEL, "gemini-lite": config.GEMINI_LITE_MODEL,
                    "gemini-alias": config.GEMINI_ALIAS_MODEL}[name]
        m = ChatGoogleGenerativeAI(
            model=model_id, google_api_key=config.GOOGLE_API_KEY, temperature=0.1,
            max_retries=1,
        )
    elif name == "groq":
        from langchain_groq import ChatGroq

        m = ChatGroq(
            model=config.GROQ_MODEL, api_key=config.GROQ_API_KEY, temperature=0.1, max_retries=1
        )
    else:
        raise ValueError(name)
    _models[name] = m
    return m


def friendly_error(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if "api key not valid" in low or "api_key_invalid" in low or "invalid api key" in low or "401" in low:
        return "the API key is not valid (check .env)"
    if "not found" in low or "404" in low:
        return "model name not found (it may have been renamed)"
    if "429" in low or "quota" in low or "rate" in low or "exhausted" in low:
        return "free-tier limit reached, wait a minute"
    if "connect" in low or "timeout" in low or "network" in low:
        return "network problem"
    return msg[:160]


def available_providers(prefer_lite: bool = False) -> list[str]:
    order: list[str] = []
    if config.GOOGLE_API_KEY:
        order += ["gemini-lite", "gemini"] if prefer_lite else ["gemini", "gemini-lite"]
        order.append("gemini-alias")
    if config.GROQ_API_KEY:
        order.append("groq")
    return order


def is_configured() -> bool:
    return config.MOCK_LLM or bool(available_providers())


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # newer Gemini returns content blocks
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text", ""))
            elif isinstance(p, str):
                parts.append(p)
        return "".join(parts)
    return str(content)


def complete(system: str, prompt: str, *, prefer_lite: bool = False, use_cache: bool = True) -> str:
    """Return the model's text answer. Raises LLMUnavailable if every provider fails."""
    key = hashlib.sha256((system + "\n---\n" + prompt).encode()).hexdigest()
    if use_cache:
        hit = db.query_one("SELECT response FROM llm_cache WHERE key=?", (key,))
        if hit:
            return hit["response"]

    if config.MOCK_LLM:
        from core.mock_llm import mock_answer

        text = mock_answer(system, prompt)
        _record_usage("mock", _approx_tokens(prompt + text))
    else:
        providers = available_providers(prefer_lite)
        if not providers:
            raise LLMUnavailable(
                "No API key set. Add GOOGLE_API_KEY (and optionally GROQ_API_KEY) to the .env file."
            )
        from langchain_core.messages import HumanMessage, SystemMessage

        errors = []
        text = None
        for name in providers:
            prompt_for_provider = prompt
            if name == "groq" and len(prompt) > 24000:  # Groq free tier: small TPM
                prompt_for_provider = prompt[:24000] + "\n[...truncated]"
            for attempt in range(2):
                _wait_for_slot()
                try:
                    resp = _model(name).invoke(
                        [SystemMessage(content=system), HumanMessage(content=prompt_for_provider)]
                    )
                    text = _content_to_text(resp.content)
                    _record_usage(name, _approx_tokens(prompt_for_provider + text))
                    break
                except Exception as exc:  # rate limit, quota, network ...
                    errors.append(f"{name}: {friendly_error(exc)}")
                    msg = str(exc).lower()
                    if "429" in msg or "rate" in msg or "quota" in msg or "exhausted" in msg:
                        time.sleep(4 * (attempt + 1))
                        continue
                    break
            if text is not None:
                break
        if text is None:
            raise LLMUnavailable("All AI providers failed: " + " | ".join(errors[-3:]))

    if use_cache:
        db.execute(
            "INSERT OR REPLACE INTO llm_cache (key, response, created_at) VALUES (?,?,?)",
            (key, text, db.now()),
        )
    return text


_JSON_RULES = (
    "\nReturn ONLY valid JSON, no markdown fences, no commentary. "
    "Never invent facts, numbers, papers, authors or URLs. "
    "If something is not stated in the provided text, write \"not stated\"."
)


def extract_json(text: str) -> Any:
    """Parse JSON from a model answer, tolerating code fences and stray text."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except ValueError:
                continue
    raise ValueError("Model did not return valid JSON")


def complete_json(system: str, prompt: str, *, prefer_lite: bool = False, default: Any = None) -> Any:
    """Ask for JSON; retry once with a stricter reminder; return default if still invalid."""
    for i in range(2):
        text = complete(system + _JSON_RULES, prompt if i == 0 else prompt + "\n\nRemember: JSON only.",
                        prefer_lite=prefer_lite, use_cache=(i == 0))
        try:
            return extract_json(text)
        except ValueError:
            continue
    if default is not None:
        return default
    raise LLMUnavailable("The AI returned an answer that could not be read. Try again.")
