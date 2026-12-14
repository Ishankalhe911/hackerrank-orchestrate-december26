"""Thread-safe usage telemetry, per-case trace logging, and usage_report.md writer."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import config

PhaseType = Literal["production", "evaluator", "dev"]


@dataclass(frozen=True)
class UsageEvent:
    """Single LLM or VLM API call telemetry record."""

    timestamp: str
    case_id: str
    phase: PhaseType
    provider: str
    model: str
    purpose: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    run_id: str | None = None
    reasoning_tokens: int = 0


def extract_gemini_usage(response: Any) -> tuple[int, int, int]:
    """Safely extract (input_tokens, output_tokens, cached_tokens) from Gemini response."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0
    prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
    candidates_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
    thoughts_tokens = int(getattr(meta, "thoughts_token_count", 0) or 0)
    cached_tokens = int(getattr(meta, "cached_content_token_count", 0) or 0)
    total_tokens = int(getattr(meta, "total_token_count", 0) or 0)
    output_tokens = candidates_tokens + thoughts_tokens
    if output_tokens == 0 and total_tokens > prompt_tokens:
        output_tokens = total_tokens - prompt_tokens
    return prompt_tokens, output_tokens, cached_tokens


class UsageTracker:
    """Wraps every LLM/VLM call and writes per-case traces + usage_report.md."""

    def __init__(
        self,
        events_path: Path = config.USAGE_EVENTS_PATH,
        run_id: str | None = None,
    ) -> None:
        self.events_path = events_path
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._lock = threading.Lock()
        self._events: list[UsageEvent] = []

    def record_call(
        self,
        *,
        case_id: str,
        phase: PhaseType,
        model: str,
        purpose: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        provider: str | None = None,
    ) -> UsageEvent:
        """Record one LLM/VLM call and persist it to the JSONL event log."""
        pricing = config.lookup_model_pricing(model)
        resolved_provider = provider or pricing.provider
        cost = config.estimate_call_cost_usd(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )
        event = UsageEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            case_id=case_id,
            phase=phase,
            provider=resolved_provider,
            model=model.removeprefix("models/"),
            purpose=purpose,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cached_tokens=int(cached_tokens),
            total_tokens=int(input_tokens) + int(output_tokens),
            latency_ms=round(float(latency_ms), 2),
            estimated_cost_usd=cost,
            run_id=self.run_id,
            reasoning_tokens=int(reasoning_tokens),
        )
        with self._lock:
            self._events.append(event)
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        return event

    def record_gemini_response(
        self,
        *,
        case_id: str,
        phase: PhaseType,
        model: str,
        purpose: str,
        response: Any,
        latency_ms: float,
    ) -> UsageEvent:
        """Convenience wrapper extracting token counts from a google-genai response."""
        in_tok, out_tok, cached_tok = extract_gemini_usage(response)
        return self.record_call(
            case_id=case_id,
            phase=phase,
            model=model,
            purpose=purpose,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            latency_ms=latency_ms,
            provider="google-genai",
        )

    def append_trace_record(self, trace_path: Path, payload: dict[str, Any]) -> None:
        """Thread-safely append one JSONL trace/checkpoint record."""
        with self._lock:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    @property
    def events(self) -> list[UsageEvent]:
        with self._lock:
            return list(self._events)

    @staticmethod
    def load_events(events_path: Path) -> list[UsageEvent]:
        """Load persisted UsageEvent records from a JSONL file."""
        if not events_path.exists():
            return []
        loaded: list[UsageEvent] = []
        with events_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                loaded.append(UsageEvent(**data))
        return loaded


def _aggregate_by_model(events: list[UsageEvent]) -> dict[tuple[str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for ev in events:
        pricing = config.lookup_model_pricing(ev.model)
        provider = pricing.provider if pricing.provider != "unknown" else ev.provider
        recomputed_cost = config.estimate_call_cost_usd(
            model=ev.model,
            input_tokens=ev.input_tokens,
            output_tokens=ev.output_tokens,
            cached_tokens=ev.cached_tokens,
        )
        key = (provider, ev.model)
        bucket = grouped.setdefault(
            key,
            {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            },
        )
        bucket["calls"] += 1
        bucket["input_tokens"] += ev.input_tokens
        bucket["output_tokens"] += ev.output_tokens
        bucket["cached_tokens"] += ev.cached_tokens
        bucket["total_tokens"] += ev.total_tokens
        bucket["cost_usd"] += recomputed_cost
    return grouped


def _render_section_table(
    events: list[UsageEvent],
    request_count: int,
    include_per_request: bool = True,
) -> list[str]:
    if not events:
        return ["_No model calls recorded in this section._"]

    denom = max(1, request_count)
    grouped = _aggregate_by_model(events)
    lines = [
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    total_calls = 0
    total_in = 0
    total_out = 0
    total_cached = 0
    total_tok = 0
    total_cost = 0.0

    for (provider, model), stats in sorted(grouped.items()):
        total_calls += stats["calls"]
        total_in += stats["input_tokens"]
        total_out += stats["output_tokens"]
        total_cached += stats["cached_tokens"]
        total_tok += stats["total_tokens"]
        total_cost += stats["cost_usd"]
        lines.append(
            f"| `{provider}` | `{model}` | {stats['calls']} | {stats['input_tokens']:,} | "
            f"{stats['output_tokens']:,} | {stats['cached_tokens']:,} | "
            f"{stats['total_tokens']:,} | ${stats['cost_usd']:.6f} |"
        )

    lines.append(
        f"| **Total** | **All Models** | **{total_calls}** | **{total_in:,}** | "
        f"**{total_out:,}** | **{total_cached:,}** | **{total_tok:,}** | **${total_cost:.6f}** |"
    )
    if include_per_request:
        lines.extend(
            [
                "",
                f"- **Requests in Run:** {request_count}",
                f"- **Average Tokens / Request:** {total_tok / denom:,.2f}",
                f"- **Estimated Cost / Request (USD):** ${total_cost / denom:.6f}",
            ]
        )
    return lines


def load_combined_production_and_dev_events(
    scored_events_path: Path = config.USAGE_EVENTS_PATH,
    media_index_events_path: Path = config.MEDIA_INDEX_USAGE_EVENTS_PATH,
    dev_events_path: Path = config.DEV_USAGE_EVENTS_PATH,
) -> tuple[list[UsageEvent], list[UsageEvent]]:
    """Load production+evaluator events (including media index) separately from dev events."""
    main_events = UsageTracker.load_events(scored_events_path)
    if media_index_events_path.exists():
        main_events.extend(UsageTracker.load_events(media_index_events_path))
    dev_events = (
        UsageTracker.load_events(dev_events_path) if dev_events_path.exists() else []
    )
    return main_events, dev_events


def write_usage_report(
    events: list[UsageEvent],
    output_path: Path = config.USAGE_REPORT_MD_PATH,
    production_request_count: int = 500,
    evaluator_request_count: int | None = None,
    dev_events: list[UsageEvent] | None = None,
) -> Path:
    """Write code/evaluation/usage_report.md with separated production, evaluator, and dev stats."""
    prod_events = [ev for ev in events if ev.phase == "production"]
    eval_events = [ev for ev in events if ev.phase == "evaluator"]
    dev_list = (
        [ev for ev in dev_events if ev.phase == "dev"]
        if dev_events is not None
        else [ev for ev in events if ev.phase == "dev"]
    )
    eval_denom = evaluator_request_count or len({ev.case_id for ev in eval_events}) or 1
    dev_denom = len({ev.case_id for ev in dev_list}) or 1

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## Production Full-Dataset Run (Scored Requests)",
        "",
        *_render_section_table(
            prod_events,
            request_count=production_request_count,
            include_per_request=True,
        ),
        "",
        "## Appendix: Offline Evaluator Token Usage & Cost",
        "",
        "_Separated from the production figures above so offline evaluation does not affect per-request production averages._",
        "",
        *_render_section_table(
            eval_events,
            request_count=eval_denom,
            include_per_request=bool(eval_events),
        ),
        "",
        "## Appendix B: Dev & Sample Benchmark Token Usage & Cost",
        "",
        "_Separated from production and evaluator totals._",
        "",
        *_render_section_table(
            dev_list,
            request_count=dev_denom,
            include_per_request=bool(dev_list),
        ),
        "",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return output_path
