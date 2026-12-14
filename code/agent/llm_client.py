"""OpenAI-compatible NVIDIA NIM chat client with RPM pacing, retries, and telemetry."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx

import config
import telemetry

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_BACKOFF_SCHEDULE_SECONDS = (4.0, 8.0, 16.0, 25.0, 40.0, 60.0, 60.0)
_GLOBAL_429_LOCK = threading.Lock()
_GLOBAL_429_COOLDOWN_UNTIL = 0.0


def reset_global_429_cooldown() -> None:
    """Reset the shared cross-worker 429 cooldown timestamp (for tests/new runs)."""
    global _GLOBAL_429_COOLDOWN_UNTIL
    with _GLOBAL_429_LOCK:
        _GLOBAL_429_COOLDOWN_UNTIL = 0.0


def get_global_429_cooldown_until() -> float:
    """Return the monotonic timestamp until which new NIM requests must pause."""
    with _GLOBAL_429_LOCK:
        return _GLOBAL_429_COOLDOWN_UNTIL


def trigger_global_429_cooldown(cooldown_seconds: float) -> float:
    """Extend the shared cross-worker 429 cooldown window and return its deadline."""
    global _GLOBAL_429_COOLDOWN_UNTIL
    with _GLOBAL_429_LOCK:
        target = time.monotonic() + max(0.0, float(cooldown_seconds))
        if target > _GLOBAL_429_COOLDOWN_UNTIL:
            _GLOBAL_429_COOLDOWN_UNTIL = target
        return _GLOBAL_429_COOLDOWN_UNTIL


class NimApiError(RuntimeError):
    """Raised when NVIDIA NIM API returns an unrecoverable error or exhausts retries."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ToolCallRequest:
    """Normalized OpenAI-format tool call returned by the model."""

    id: str
    name: str
    arguments_raw: str

    def parsed_arguments(self) -> dict[str, Any]:
        """Parse tool call JSON arguments safely."""
        if not self.arguments_raw or not self.arguments_raw.strip():
            return {}
        parsed = json.loads(self.arguments_raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Tool arguments for {self.name!r} must decode to a JSON object.")
        return parsed


@dataclass(frozen=True)
class ChatCompletionResult:
    """Normalized NIM chat completion response."""

    content: str
    raw_content: str
    reasoning_content: str
    tool_calls: list[ToolCallRequest]
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    total_tokens: int
    latency_ms: float
    model: str


def strip_thinking_and_fences(raw_text: str | None) -> str:
    """Strip <think>...</think> blocks and surrounding markdown code fences."""
    if not raw_text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    # If an unclosed <think> block consumed all output before closing, treat as empty content.
    if cleaned.lower().startswith("<think>"):
        return ""
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _extract_usage_counts(payload: dict[str, Any]) -> tuple[int, int, int, int]:
    """Extract (prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens)."""
    usage = payload.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)

    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(prompt_details.get("cached_tokens") or 0)

    comp_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = int(
        comp_details.get("reasoning_tokens")
        or usage.get("reasoning_tokens")
        or 0
    )
    return prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens


def _parse_tool_calls(raw_tool_calls: Any) -> list[ToolCallRequest]:
    if not raw_tool_calls:
        return []
    parsed: list[ToolCallRequest] = []
    for idx, tc in enumerate(raw_tool_calls):
        fn = tc.get("function") or {}
        tc_id = str(tc.get("id") or f"call_{idx}")
        name = str(fn.get("name") or "")
        args = fn.get("arguments")
        args_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
        if name:
            parsed.append(ToolCallRequest(id=tc_id, name=name, arguments_raw=args_str))
    return parsed


class NimChatClient:
    """Thread-safe OpenAI-compatible client for NVIDIA NIM with RPM slot pacing."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = config.NVIDIA_BASE_URL,
        model: str = config.AGENT_MODEL,
        rpm_limit: int = config.AGENT_RPM_LIMIT,
        timeout_seconds: int = config.API_TIMEOUT_SECONDS,
        max_attempts: int = config.API_MAX_ATTEMPTS,
        transport: httpx.BaseTransport | None = None,
        enforce_pacing_with_mock: bool = False,
    ) -> None:
        self._api_key = api_key if api_key is not None else config.get_nvidia_api_key()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.rpm_limit = max(1, int(rpm_limit))
        self.timeout_seconds = max(10, int(timeout_seconds))
        self.max_attempts = max(1, int(max_attempts))
        self._transport = transport
        self._enforce_pacing_with_mock = enforce_pacing_with_mock
        self._pace_lock = threading.Lock()
        self._next_slot = 0.0

    def _pace_request(self) -> None:
        """Reserve next RPM slot safely under concurrent workers, honoring global 429 cooldown."""
        if self._transport is not None and not self._enforce_pacing_with_mock:
            return
        interval = 60.0 / float(self.rpm_limit)
        with self._pace_lock:
            now = time.monotonic()
            cooldown_until = get_global_429_cooldown_until()
            slot_start = max(now, self._next_slot, cooldown_until)
            wait_s = max(0.0, slot_start - now)
            self._next_slot = slot_start + interval
        if wait_s > 0:
            time.sleep(wait_s)

    def _post_with_retry(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        if not self._api_key and self._transport is None:
            raise NimApiError("NVIDIA_API_KEY is not configured in environment.")

        headers = {
            "Authorization": f"Bearer {self._api_key or 'test-key'}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        timeout = httpx.Timeout(timeout=max(120.0, float(self.timeout_seconds)), connect=30.0)

        last_exc: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            self._pace_request()
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=timeout, transport=self._transport) as client:
                    resp = client.post(url, headers=headers, json=body)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    return resp.json(), latency_ms

                status = resp.status_code
                detail = resp.text[:400]
                if status not in _RETRYABLE_STATUS_CODES:
                    raise NimApiError(
                        f"NVIDIA NIM returned non-retryable HTTP {status}: {detail}",
                        status_code=status,
                    )
                last_exc = NimApiError(
                    f"NVIDIA NIM returned retryable HTTP {status}: {detail}",
                    status_code=status,
                )
                retry_after = resp.headers.get("Retry-After")
                if status == 429:
                    cooldown_s = random.uniform(15.0, 20.0)
                    if retry_after:
                        try:
                            cooldown_s = max(cooldown_s, min(60.0, float(retry_after)))
                        except ValueError:
                            pass
                    trigger_global_429_cooldown(cooldown_s)
            except (
                TimeoutError,
                httpx.TimeoutException,
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                OSError,
            ) as exc:
                last_exc = exc
                retry_after = None

            if attempt >= self.max_attempts:
                break

            sched_idx = min(attempt - 1, len(_BACKOFF_SCHEDULE_SECONDS) - 1)
            backoff = _BACKOFF_SCHEDULE_SECONDS[sched_idx]
            if retry_after:
                try:
                    backoff = max(backoff, min(60.0, float(retry_after)))
                except ValueError:
                    pass
            cooldown_rem = max(0.0, get_global_429_cooldown_until() - time.monotonic())
            jitter = random.uniform(0.0, 2.0)
            time.sleep(max(backoff, cooldown_rem) + jitter)

        if isinstance(last_exc, NimApiError):
            raise last_exc
        raise NimApiError(f"NVIDIA NIM request failed after {self.max_attempts} attempts: {last_exc}")

    def _single_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
        model: str,
        tracker: telemetry.UsageTracker | None,
        phase: telemetry.PhaseType,
        case_id: str,
        purpose: str,
    ) -> ChatCompletionResult:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"

        payload, latency_ms = self._post_with_retry(body)
        choices = payload.get("choices") or []
        if not choices:
            raise NimApiError(f"NVIDIA NIM returned empty choices payload: {payload}")

        choice0 = choices[0]
        message = choice0.get("message") or {}
        raw_content = message.get("content") or ""
        reasoning_content = message.get("reasoning_content") or ""
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        cleaned_content = strip_thinking_and_fences(raw_content)

        prompt_tok, comp_tok, cached_tok, reasoning_tok = _extract_usage_counts(payload)
        total_tok = int((payload.get("usage") or {}).get("total_tokens") or (prompt_tok + comp_tok))
        used_model = str(payload.get("model") or model)

        if tracker is not None:
            tracker.record_call(
                case_id=case_id,
                phase=phase,
                model=used_model,
                purpose=purpose,
                input_tokens=prompt_tok,
                output_tokens=comp_tok,
                cached_tokens=cached_tok,
                reasoning_tokens=reasoning_tok,
                latency_ms=latency_ms,
                provider=config.lookup_model_pricing(used_model).provider,
            )

        return ChatCompletionResult(
            content=cleaned_content,
            raw_content=raw_content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            finish_reason=choice0.get("finish_reason"),
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            cached_tokens=cached_tok,
            reasoning_tokens=reasoning_tok,
            total_tokens=total_tok,
            latency_ms=latency_ms,
            model=used_model,
        )

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.0,
        max_tokens: int = 8192,
        model: str | None = None,
        tracker: telemetry.UsageTracker | None = None,
        phase: telemetry.PhaseType = "production",
        case_id: str = "unknown",
        purpose: str = "agent",
    ) -> ChatCompletionResult:
        """Run one chat completion call, retrying once with max_tokens=12288 if thinking empties content."""
        target_model = model or self.model
        res = self._single_completion(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            model=target_model,
            tracker=tracker,
            phase=phase,
            case_id=case_id,
            purpose=purpose,
        )
        if not res.tool_calls and not res.content.strip() and max_tokens < 12288:
            res = self._single_completion(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                temperature=temperature,
                max_tokens=12288,
                model=target_model,
                tracker=tracker,
                phase=phase,
                case_id=case_id,
                purpose=f"{purpose}_max_tokens_retry",
            )
        return res
