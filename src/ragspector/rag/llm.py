"""LLM access through any OpenAI-compatible ``/chat/completions`` endpoint.

The same client talks to OpenRouter (hosted target model), Ollama (local Qwen3
judge / probe generator, ``http://localhost:11434/v1``) or any other compatible
server. It uses only the standard library, so no SDK is required.

Reproducibility measures taken from the report (Table 4.10, issues 9 and 10):

* the API key is read from the environment, never from source code;
* the provider, model ID and timestamp are logged with every response;
* decoding settings are fixed and recorded;
* a failed request is surfaced as an ``LLMError`` -- it never ends an audit
  silently and is never converted into a "pass".

Robustness for long real runs (all of these were failure modes of a first
real-model run, fixed before it):

* every network-level exception (connection reset, socket errors, truncated
  reads, timeouts) is retried and finally surfaced as ``LLMError`` -- it never
  escapes as a raw exception that would crash a notebook mid-run;
* ``Retry-After`` is honoured on 429 / 503;
* a provider's DAILY quota (e.g. OpenRouter "free-models-per-day") raises
  ``LLMQuotaError`` at once instead of burning retries;
* reasoning blocks (``<think>...</think>``) are stripped from the reply, and an
  EMPTY reply (e.g. a reasoning model that spent ``max_tokens`` thinking) is an
  error, not an empty answer -- an empty answer would otherwise be cached and
  scored as a wrong answer;
* a provider that rejects ``response_format`` (JSON mode) is retried once
  without it, and JSON mode is then switched off for that client.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Sequence


class LLMError(RuntimeError):
    """Raised when an LLM request ultimately fails."""


class LLMQuotaError(LLMError):
    """The provider's (daily) quota is exhausted: retrying now cannot succeed."""


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
#: Messages that mean "no more requests today" (OpenRouter: "free-models-per-day").
#: A per-MINUTE limit is NOT a quota: it is retried with back-off.
_QUOTA_RE = re.compile(r"per[- ]day|daily (limit|quota)|quota exceeded|insufficient (credits|quota|balance)|"
                       r"exceeded your current quota", re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove reasoning blocks that some models emit inside the answer text.

    A closed ``<think>...</think>`` block is removed. An UNCLOSED block (the
    reply was cut off while still reasoning) leaves no answer at all.
    """
    text = _THINK_BLOCK_RE.sub("", text or "")
    lowered = text.lower()
    if "<think>" in lowered:
        text = text[: lowered.index("<think>")]
    return text.strip()


@dataclass
class LLMResponse:
    text: str
    usage: Optional[dict[str, Any]] = None
    model: str = ""
    provider: str = ""
    latency_seconds: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    #: "stop", "length", ... as reported by the provider ("length" = truncated).
    finish_reason: Optional[str] = None


class LLMClient(Protocol):
    model: str
    provider: str

    def complete(self, messages: Sequence[dict[str, str]], temperature: float = 0.0,
                 max_tokens: int = 1024, seed: Optional[int] = None,
                 json_mode: bool = False) -> LLMResponse: ...


class OpenAICompatibleClient:
    """Minimal chat-completions client with bounded retries and back-off."""

    #: Upper bound for one wait between attempts (also caps ``Retry-After``).
    MAX_BACKOFF = 120.0

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None,
                 timeout: float = 180.0, max_retries: int = 4, min_interval: float = 0.0,
                 extra_headers: Optional[dict[str, str]] = None, extra_body: Optional[dict[str, Any]] = None,
                 disable_thinking: bool = False) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = re.sub(r"^https?://", "", self.base_url).split("/")[0]
        self._api_key = api_key or ""
        self.timeout = timeout
        self.max_retries = max_retries
        #: Minimum seconds between requests -- useful on rate-limited free tiers.
        self.min_interval = min_interval
        self._last_call = 0.0
        self._extra_headers = extra_headers or {}
        #: Provider-specific request fields merged into every payload, e.g.
        #: ``{"reasoning": {"effort": "low"}}`` on OpenRouter.
        self.extra_body = dict(extra_body or {})
        #: Qwen3 hybrid models think before answering unless the prompt carries
        #: the documented ``/no_think`` switch. Used for the auditor's OWN calls
        #: (judge, question and paraphrase generation), never for the target.
        self.disable_thinking = disable_thinking
        self.reasoning_off_supported = True
        self.json_mode_supported = True

    @classmethod
    def from_env(cls, prefix: str = "RAGSPECTOR_TARGET", **overrides: Any) -> "OpenAICompatibleClient":
        """Build a client from ``<PREFIX>_BASE_URL / _API_KEY / _MODEL``.

        ``.env`` is loaded unless ``RAGSPECTOR_NO_DOTENV`` is set (the test-suite
        sets it, so a developer's real keys and data directory never leak into tests).
        """
        if not os.environ.get("RAGSPECTOR_NO_DOTENV"):
            try:  # .env support is optional
                from dotenv import load_dotenv

                load_dotenv()
            except Exception:
                pass
        base_url = (overrides.pop("base_url", None) or os.environ.get(f"{prefix}_BASE_URL") or "").strip()
        model = (overrides.pop("model", None) or os.environ.get(f"{prefix}_MODEL") or "").strip()
        api_key = (overrides.pop("api_key", None) or os.environ.get(f"{prefix}_API_KEY") or "").strip()
        if not base_url or not model:
            raise LLMError(
                f"Set {prefix}_BASE_URL and {prefix}_MODEL (and {prefix}_API_KEY) in your environment "
                "or .env file. See .env.example."
            )
        if not re.match(r"^https?://", base_url):
            raise LLMError(f"{prefix}_BASE_URL must start with http:// or https:// (got {base_url!r}).")
        if "openrouter.ai" in base_url and not api_key:
            raise LLMError(f"{prefix}_API_KEY is empty, but OpenRouter requires a key. Put it in .env.")
        return cls(base_url=base_url, model=model, api_key=api_key or None, **overrides)

    def describe(self) -> dict[str, Any]:
        """Endpoint description for logs and manifests (never the API key)."""
        return {"provider": self.provider, "model": self.model, "base_url": self.base_url,
                "extra_body": self.extra_body, "disable_thinking": self.disable_thinking}

    def _messages(self, messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
        messages = [dict(m) for m in messages]
        if self.disable_thinking and "qwen3" in self.model.lower() and messages:
            for message in reversed(messages):
                if message.get("role") == "user":
                    message["content"] = f"{message.get('content', '')}\n/no_think"
                    break
        return messages

    @staticmethod
    def _retry_after(exc: urllib.error.HTTPError) -> Optional[float]:
        value = exc.headers.get("Retry-After") if exc.headers else None
        try:
            return float(value) if value is not None else None
        except ValueError:
            return None

    def complete(self, messages, temperature: float = 0.0, max_tokens: int = 1024,
                 seed: Optional[int] = None, json_mode: bool = False) -> LLMResponse:
        payload: dict[str, Any] = {
            **self.extra_body,
            "model": self.model,
            "messages": self._messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if (self.disable_thinking and self.reasoning_off_supported and "qwen3" in self.model.lower()
                and "reasoning_effort" not in self.extra_body and "reasoning" not in self.extra_body):
            # Recent Ollama releases ignore the /no_think prompt switch and return the thinking in a
            # separate field, so a short max_tokens yields an EMPTY answer; reasoning_effort="none"
            # (OpenAI-compatible field) switches thinking off there.
            payload["reasoning_effort"] = "none"
        use_json_mode = json_mode and self.json_mode_supported
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            if use_json_mode:
                payload["response_format"] = {"type": "json_object"}
            else:
                payload.pop("response_format", None)
            request = urllib.request.Request(self.base_url + "/chat/completions",
                                             data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            started = time.perf_counter()
            self._last_call = time.monotonic()
            backoff = min(self.MAX_BACKOFF, 2.0 ** attempt * 2.0)  # 2, 4, 8, 16 s
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                if not isinstance(body, dict):
                    raise LLMError(f"unexpected response body: {str(body)[:200]}")
                if "error" in body and not body.get("choices"):
                    message = str(body["error"])
                    if _QUOTA_RE.search(message):
                        raise LLMQuotaError(message[:300])
                    raise LLMError(message[:300])
                choice = body["choices"][0]
                if choice.get("error"):
                    raise LLMError(f"provider error: {str(choice['error'])[:300]}")
                finish_reason = choice.get("finish_reason")
                text = strip_reasoning((choice.get("message") or {}).get("content") or "")
                if not text:
                    hint = (" -- the model probably spent max_tokens on reasoning: raise max_tokens or lower the "
                            "reasoning effort (extra_body)") if finish_reason == "length" else ""
                    raise LLMError(f"empty completion (finish_reason={finish_reason}){hint}")
                return LLMResponse(text=text, usage=body.get("usage"), model=body.get("model") or self.model,
                                   provider=self.provider, latency_seconds=time.perf_counter() - started,
                                   finish_reason=finish_reason)
            except urllib.error.HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", "replace")[:300]
                except Exception:  # the error body itself may be unreadable
                    detail = ""
                last_error = f"HTTP {exc.code}: {detail}"
                if exc.code == 402 or (exc.code == 429 and _QUOTA_RE.search(detail)):
                    raise LLMQuotaError(f"{self.provider} ({self.model}) quota exhausted: {detail}") from exc
                if exc.code in (401, 403):
                    raise LLMError(f"{self.provider} rejected the credentials (HTTP {exc.code}): {detail}. "
                                   "Check the API key in .env.") from exc
                if exc.code in (400, 422) and payload.get("reasoning_effort") == "none" \
                        and "reasoning_effort" not in self.extra_body:
                    # The provider does not accept reasoning_effort: fall back to /no_think alone.
                    self.reasoning_off_supported = False
                    payload.pop("reasoning_effort")
                    continue
                if exc.code in (400, 422) and use_json_mode:
                    # The provider does not accept response_format: retry without it.
                    self.json_mode_supported = use_json_mode = False
                    continue
                retryable = exc.code in (408, 409, 425, 429) or exc.code >= 500
                if not retryable:
                    break
                retry_after = self._retry_after(exc)
                if retry_after is not None:
                    backoff = min(self.MAX_BACKOFF, max(backoff, retry_after))
            except LLMQuotaError:
                raise
            except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError, KeyError, IndexError,
                    TypeError, AttributeError, LLMError) as exc:
                # URLError, timeouts, connection resets, truncated reads, invalid
                # JSON (ValueError), malformed bodies and empty completions.
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < self.max_retries:
                time.sleep(backoff)
        raise LLMError(f"LLM request to {self.provider} ({self.model}) failed: {last_error}")

    def check(self) -> LLMResponse:
        """One tiny request that proves the endpoint, key and model work."""
        return self.complete([{"role": "user", "content": "Reply with the single word: OK"}],
                             temperature=0.0, max_tokens=256)


class ScriptedLLM:
    """A scripted client for tests: returns queued texts, records every call.

    It lets the test-suite exercise the LLM code paths (JSON validation, bounded
    retries, indeterminate outcomes) without any network access.
    """

    def __init__(self, responses: Sequence[str] | None = None, model: str = "scripted-test-model",
                 default: Optional[str] = None) -> None:
        self.model = model
        self.provider = "scripted"
        self._responses = list(responses or [])
        self._default = default
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages, temperature: float = 0.0, max_tokens: int = 1024,
                 seed: Optional[int] = None, json_mode: bool = False) -> LLMResponse:
        self.calls.append({"messages": list(messages), "temperature": temperature, "max_tokens": max_tokens})
        if self._responses:
            text = self._responses.pop(0)
        elif self._default is not None:
            text = self._default
        else:
            raise LLMError("ScriptedLLM ran out of responses")
        if text == "__ERROR__":
            raise LLMError("scripted failure")
        return LLMResponse(text=text, usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                           model=self.model, provider=self.provider)


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_response(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and stray prose.

    Raises ``ValueError`` when nothing parseable is found; callers retry a
    bounded number of times and then mark the result *indeterminate*.
    """
    # Reasoning models sometimes prepend a <think> block; remove it first so a
    # code fence that follows it is recognised.
    cleaned = _FENCE_RE.sub("", strip_reasoning(text or "")).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fall back to the first balanced {...} or [...] block.
    # Try the bracket type that opens FIRST, so an object containing a list is
    # not mistaken for the list inside it.
    pairs = sorted((("[", "]"), ("{", "}")), key=lambda pair: (cleaned.find(pair[0]) == -1, cleaned.find(pair[0])))
    for opener, closer in pairs:
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no valid JSON found in model output")
