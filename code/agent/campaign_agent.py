"""Single tool-using campaign decision agent with online hard-gate repair and trace persistence."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config
import schemas
import telemetry
from agent import llm_client, prompts
from evaluation import validate_output
from tools import creative_inspector, metrics_engine, sql_evidence

_DELIVERY_ID_RE = re.compile(r"\bdelivery_\d+\b")
_MAX_TOOL_TURNS = 4


@dataclass(frozen=True)
class AgentRunResult:
    """Complete result for one campaign decision run."""

    plan: schemas.CampaignPlan
    trace: dict[str, Any]
    trace_path: Path
    validator_passed: bool
    fallback_used: bool
    repair_attempts: int


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse raw model text into a JSON dict, stripping thinking tags and wrappers."""
    cleaned = llm_client.strip_thinking_and_fences(raw_text)
    if not cleaned:
        raise ValueError("Model returned empty content.")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object for CampaignPlan.")
    return parsed


def _compact_slide_extract(media_type: str | None, extracted: dict[str, Any]) -> dict[str, Any]:
    """Keep only high-signal verbatim OCR/crop/timeline facts from cached VLM output."""
    if not extracted:
        return {}
    out: dict[str, Any] = {}
    if extracted.get("detected_languages"):
        out["langs"] = extracted["detected_languages"]
    if media_type == "video":
        if extracted.get("estimated_duration_seconds") is not None:
            out["dur_s"] = extracted["estimated_duration_seconds"]
        for k in ("opening_hook_summary", "cta_timing", "safe_zone_and_crop_risk", "summary"):
            if extracted.get(k):
                out[k] = extracted[k]
        if extracted.get("timeline"):
            out["timeline"] = [
                {
                    "t": f"{seg.get('start_timestamp', '')}-{seg.get('end_timestamp', '')}",
                    "text": seg.get("on_screen_text") or [],
                    "desc": seg.get("visual_description", ""),
                }
                for seg in extracted["timeline"]
            ]
    else:
        for k in ("verbatim_ocr_text", "safe_zone_and_crop_risk", "summary"):
            if extracted.get(k):
                out[k] = extracted[k]
        zones = extracted.get("spatial_zones") or {}
        compact_zones = {zk: zv for zk, zv in zones.items() if zv}
        if compact_zones:
            out["spatial_zones"] = compact_zones
    return out


def _compact_media_summary(media_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Format cached media facts concisely for Turn-1 context without verbose boilerplate."""
    compact_ads: list[dict[str, Any]] = []
    for ad in media_payload.get("ads", []):
        slides_out: list[dict[str, Any]] = []
        for slide in ad.get("slides", []):
            extracted = _compact_slide_extract(
                slide.get("media_type"), slide.get("extracted") or {}
            )
            slide_entry: dict[str, Any] = {
                "slide_index": slide.get("slide_index"),
                "media_path": slide.get("media_path"),
                "media_type": slide.get("media_type"),
            }
            if extracted:
                slide_entry["extracted"] = extracted
            slides_out.append(slide_entry)
        ad_entry: dict[str, Any] = {
            "ad_id": ad.get("ad_id"),
            "ad_source": ad.get("ad_source"),
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "media_type": ad.get("media_type"),
        }
        if ad.get("media_paths"):
            ad_entry["media_paths"] = ad["media_paths"]
        if slides_out:
            ad_entry["cached_media_slides"] = slides_out
        compact_ads.append(ad_entry)
    return compact_ads


def _check_extra_evidence_flags(
    *,
    raw_perf: dict[str, Any],
    ref_delivery_ids_in_text: list[str],
) -> dict[str, Any]:
    """Check lightweight availability of A/B tests, video segments, peer deliveries, and snapshots."""
    as_of = raw_perf["request"]["as_of"]
    deliveries = raw_perf["deliveries"]
    delivery_ids = [d["delivery_id"] for d in deliveries]

    ab_test_count = 0
    video_segment_count = 0
    if delivery_ids:
        placeholders = ",".join("?" for _ in delivery_ids)
        with sql_evidence._connect_ro(config.DATASET_DIR / "ab_tests.sqlite") as conn:
            row = conn.execute(
                f"SELECT COUNT(DISTINCT comparison_id) AS cnt FROM ab_tests "
                f"WHERE delivery_id IN ({placeholders}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            ).fetchone()
            ab_test_count = int(row["cnt"]) if row else 0
        with sql_evidence._connect_ro(config.DATASET_DIR / "video_segment_metrics.sqlite") as conn:
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM video_segment_metrics "
                f"WHERE delivery_id IN ({placeholders}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            ).fetchone()
            video_segment_count = int(row["cnt"]) if row else 0

    peer_ads = [a for a in raw_perf["ads"] if a.get("ad_source") == "peer"]
    has_prior_out = any(bool(d.get("prior_outcome_snapshots")) for d in deliveries)
    has_prior_sec = any(bool(d.get("prior_secondary_snapshots")) for d in deliveries)
    has_add_sec = any(bool(d.get("additional_secondary_reports")) for d in deliveries)
    has_funnel = any(bool(d.get("funnel_reports")) for d in deliveries)

    return {
        "has_ab_tests": ab_test_count > 0,
        "ab_test_count": ab_test_count,
        "has_video_segments": video_segment_count > 0,
        "video_segment_count": video_segment_count,
        "has_peer_deliveries": bool(peer_ads or ref_delivery_ids_in_text),
        "campaign_peer_ad_ids": [a["ad_id"] for a in peer_ads],
        "ref_delivery_ids_in_text": ref_delivery_ids_in_text,
        "has_prior_outcome_snapshots": has_prior_out,
        "has_prior_secondary_snapshots": has_prior_sec,
        "has_additional_secondary_reports": has_add_sec,
        "has_funnel_reports": has_funnel,
        "has_prior_ad_limit_snapshots": bool(raw_perf.get("prior_ad_limit_snapshots")),
        "future_release_count": len(raw_perf.get("future_releases", [])),
    }


def _build_pair_report_records(raw_perf: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Summarize exact DB report IDs and counts per eligible (scope_id, ad_id) pair."""
    by_pair: dict[str, dict[str, Any]] = {}
    for d in raw_perf["deliveries"]:
        if d["eligible"] != 1:
            continue
        key = f"{d['scope_id']}|{d['ad_id']}"
        bucket = by_pair.setdefault(
            key,
            {
                "scope_id": d["scope_id"],
                "ad_id": d["ad_id"],
                "deliveries": [],
                "outcome_reports": [],
                "secondary_reports": [],
            },
        )
        bucket["deliveries"].append(
            {
                "delivery_id": d["delivery_id"],
                "delivery_date": d["delivery_date"],
                "spend_usd": d["spend_usd"],
                "impressions": d["impressions"],
                "clicks": d["clicks"],
            }
        )
        if d.get("active_outcome_report"):
            o = d["active_outcome_report"]
            bucket["outcome_reports"].append(
                {
                    "report_id": o["report_id"],
                    "delivery_id": o["delivery_id"],
                    "event": o["event"],
                    "count": o["count"],
                    "reported_on": o["reported_on"],
                    "settles_on": o["settles_on"],
                    "measurement_definition": o["measurement_definition"],
                }
            )
        if d.get("active_secondary_report"):
            s = d["active_secondary_report"]
            bucket["secondary_reports"].append(
                {
                    "report_id": s["report_id"],
                    "delivery_id": s["delivery_id"],
                    "metric": s["metric"],
                    "numerator": s["numerator"],
                    "denominator": s["denominator"],
                    "window_days": s["window_days"],
                    "reported_on": s["reported_on"],
                    "settles_on": s["settles_on"],
                }
            )
    return by_pair


def _build_turn1_context(
    *,
    case_id: str,
    mode: sql_evidence.RequestMode,
    tracker: telemetry.UsageTracker | None,
    phase: telemetry.PhaseType,
    cache_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    """Compile pre-assembled Turn-1 deterministic context + cached VLM facts."""
    raw_perf = sql_evidence.get_case_raw_performance(case_id, mode=mode)
    perf_bundle = metrics_engine.get_performance_and_limits(case_id, mode=mode)

    all_ad_ids = [ad["ad_id"] for ad in raw_perf["ads"]]
    media_bundle = creative_inspector.inspect_creative_media(
        ad_ids=all_ad_ids,
        case_id=case_id,
        focus_question=None,
        mode=mode,
        tracker=tracker,
        phase=phase,
        cache_path=cache_path,
    )

    text_blob = f"{raw_perf['request']['question']}\n{raw_perf['campaign_brief']['content']}"
    ref_deliveries = list(dict.fromkeys(_DELIVERY_ID_RE.findall(text_blob)))
    extra_flags = _check_extra_evidence_flags(
        raw_perf=raw_perf,
        ref_delivery_ids_in_text=ref_deliveries,
    )

    clean_metrics = [
        {
            k: v
            for k, v in row.items()
            if k
            not in (
                "prior_outcome_snapshots",
                "prior_secondary_snapshots",
                "additional_secondary_reports",
                "funnel_reports",
                "source_ids",
            )
        }
        for row in perf_bundle["eligible_decision_metrics"]
    ]

    compact_ineligible = [
        {
            "scope_id": item["scope"]["scope_id"],
            "ad_id": item["ad_variant_id"],
            "dimensions": {
                dk: dv for dk, dv in (item.get("scope_dimensions") or {}).items() if dv is not None
            },
            "spend_usd": item.get("spend_usd"),
            "qualifying_outcomes": item.get("qualifying_outcomes"),
            "primary_value": item["primary"]["value"],
            "secondary_value": item["secondary"]["value"],
            "secondary_denominator": item["secondary"]["denominator"],
            "meets_limit": item["secondary"]["meets_limit"],
            "flags": item.get("flags", []),
        }
        for item in perf_bundle["ineligible_scope_diagnostics"]
    ]

    compact_eligible_scopes = [
        {k: v for k, v in sc.items() if v is not None}
        for sc in raw_perf["eligible_scopes"]
    ]
    compact_ineligible_scopes = [
        {k: v for k, v in sc.items() if v is not None}
        for sc in raw_perf["ineligible_scopes"]
    ]

    context_payload = {
        "request": {
            **raw_perf["request"],
            "budget_usd": int(round(float(raw_perf["request"]["budget_usd"]))),
        },
        "campaign_brief": raw_perf["campaign_brief"],
        "eligible_scopes": compact_eligible_scopes,
        "ineligible_scopes": compact_ineligible_scopes,
        "ads_and_cached_media": _compact_media_summary(media_bundle),
        "active_ad_limits": raw_perf["active_ad_limits"],
        "future_releases_informational_only": raw_perf["future_releases"],
        "eligible_decision_metrics": clean_metrics,
        "deterministic_greedy_baseline": perf_bundle["deterministic_greedy_baseline"],
        "pair_report_records": _build_pair_report_records(raw_perf),
        "ineligible_scope_diagnostics": compact_ineligible,
        "available_extra_evidence": extra_flags,
    }
    return context_payload, raw_perf, perf_bundle, ref_deliveries


def _build_prior_snapshots_payload(
    raw_perf: dict[str, Any],
    ad_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build prior-snapshot and dual-guardrail diagnostics payload from raw_perf."""
    request = raw_perf["request"]
    ad_filter = set(ad_ids) if ad_ids else None
    out_items: list[dict[str, Any]] = []
    for d in raw_perf["deliveries"]:
        if ad_filter and d["ad_id"] not in ad_filter:
            continue
        if not (
            d.get("prior_outcome_snapshots")
            or d.get("prior_secondary_snapshots")
            or d.get("additional_secondary_reports")
            or d.get("funnel_reports")
        ):
            continue

        sec_priors_eval = []
        for snap in d.get("prior_secondary_snapshots", []):
            rate, meets = metrics_engine.check_secondary_limit(
                snap.get("numerator"),
                snap.get("denominator"),
                request["secondary_operator"],
                request["secondary_limit_pct"],
            )
            sec_priors_eval.append(
                {**snap, "computed_rate_pct": rate, "meets_limit": meets}
            )

        add_sec_eval = []
        for rep in d.get("additional_secondary_reports", []):
            num = rep.get("numerator")
            den = rep.get("denominator")
            rate = round(100.0 * num / den, 2) if (num is not None and den) else None
            add_sec_eval.append({**rep, "computed_rate_pct": rate})

        out_items.append(
            {
                "delivery_id": d["delivery_id"],
                "scope_id": d["scope_id"],
                "ad_id": d["ad_id"],
                "eligible": d["eligible"],
                "prior_outcome_snapshots": d.get("prior_outcome_snapshots", []),
                "prior_secondary_snapshots": sec_priors_eval,
                "additional_secondary_reports": add_sec_eval,
                "funnel_reports": d.get("funnel_reports", []),
            }
        )

    return {
        "case_id": raw_perf["request"]["case_id"],
        "deliveries": out_items,
        "prior_ad_limit_snapshots": raw_perf.get("prior_ad_limit_snapshots", []),
    }


def _strip_optional_metric_fields(item: dict[str, Any]) -> dict[str, Any]:
    """Convert internal metrics_engine dict into clean DecisionMetricItem kwargs."""
    sec_in = item["secondary"]
    sec_clean = {
        "name": sec_in["name"],
        "value": sec_in["value"],
        "unit": sec_in.get("unit", "percent"),
        "status": sec_in["status"],
        "operator": sec_in["operator"],
        "limit": sec_in["limit"],
        "meets_limit": sec_in["meets_limit"],
    }
    for opt in (
        "numerator",
        "denominator",
        "best_case_rate",
        "worst_case_rate",
        "max_additional_failures_tolerable",
    ):
        if sec_in.get(opt) is not None:
            sec_clean[opt] = sec_in[opt]

    prim_in = item["primary"]
    prim_clean = {
        "name": prim_in["name"],
        "value": prim_in["value"],
        "unit": prim_in["unit"],
        "status": prim_in["status"],
    }
    if prim_in.get("projected_outcomes") is not None:
        prim_clean["projected_outcomes"] = prim_in["projected_outcomes"]

    out: dict[str, Any] = {
        "ad_variant_id": item["ad_variant_id"],
        "scope": {"scope_id": item["scope"]["scope_id"]},
        "primary": prim_clean,
        "secondary": sec_clean,
    }
    if item.get("spend_usd") is not None:
        out["spend_usd"] = item["spend_usd"]
    if item.get("qualifying_outcomes") is not None:
        out["qualifying_outcomes"] = item["qualifying_outcomes"]
    return out


def _build_deterministic_fallback(
    *,
    case_id: str,
    raw_perf: dict[str, Any],
    perf_bundle: dict[str, Any],
    mode: sql_evidence.RequestMode,
    extra_delivery_ids: list[str],
    failure_reasons: list[str],
) -> schemas.CampaignPlan:
    """Build a schema-valid, hard-gate-verified deterministic fallback if repair fails."""
    budget_int = int(round(float(raw_perf["request"]["budget_usd"])))
    dm_items = [
        schemas.DecisionMetricItem(**_strip_optional_metric_fields(m))
        for m in perf_bundle["eligible_decision_metrics"]
    ]
    refs: list[schemas.EvidenceRefItem] = [
        schemas.EvidenceRefItem(
            source_id=case_id,
            detail=f"Fallback allocation for {raw_perf['request']['objective']} within ${budget_int} budget.",
        )
    ]
    seen_ref_ids = {case_id}
    for m in perf_bundle["eligible_decision_metrics"]:
        for sid in m.get("source_ids", []):
            if sid not in seen_ref_ids:
                seen_ref_ids.add(sid)
                refs.append(
                    schemas.EvidenceRefItem(source_id=sid, detail="Supporting eligible case record.")
                )

    baseline = perf_bundle["deterministic_greedy_baseline"]
    candidate_allocs = [
        schemas.AllocationItem(
            ad_variant_id=a["ad_variant_id"],
            scope=schemas.ScopeRef(scope_id=a["scope"]["scope_id"]),
            allocation_usd=int(a["allocation_usd"]),
        )
        for a in baseline["allocations"]
    ]
    baseline_plan = schemas.CampaignPlan(
        case_id=case_id,
        allocations_json=candidate_allocs,
        unallocated_budget_usd=int(baseline["unallocated_budget_usd"]),
        decision_metrics_json=dm_items,
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=refs,
        rationale=(
            f"Deterministic baseline fallback applied after online verification errors "
            f"({'; '.join(failure_reasons[:2])})."
        ),
    )
    if not validate_output.validate_plan_against_case(
        baseline_plan, mode=mode, extra_delivery_ids=extra_delivery_ids
    ):
        return baseline_plan

    unallocated_plan = schemas.CampaignPlan(
        case_id=case_id,
        allocations_json=[],
        unallocated_budget_usd=budget_int,
        decision_metrics_json=dm_items,
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=refs,
        rationale=(
            f"Conservative unallocated fallback applied because baseline and repaired plans "
            f"failed hard-gate checks ({'; '.join(failure_reasons[:2])})."
        ),
    )
    return unallocated_plan


def _compute_baseline_diff(
    plan: schemas.CampaignPlan,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    """Record non-blocking allocation differences vs greedy deterministic baseline."""
    plan_map = {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in plan.allocations_json}
    base_map = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): int(a["allocation_usd"])
        for a in baseline["allocations"]
    }
    return {
        "matches_baseline_exact": plan_map == base_map
        and plan.unallocated_budget_usd == int(baseline["unallocated_budget_usd"]),
        "plan_total_allocated": sum(plan_map.values()),
        "baseline_total_allocated": sum(base_map.values()),
        "plan_unallocated": plan.unallocated_budget_usd,
        "baseline_unallocated": int(baseline["unallocated_budget_usd"]),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def run_case(
    case_id: str,
    *,
    mode: sql_evidence.RequestMode = "scored",
    client: llm_client.NimChatClient | None = None,
    tracker: telemetry.UsageTracker | None = None,
    phase: telemetry.PhaseType = "production",
    cache_path: Path = config.MEDIA_CACHE_PATH,
    traces_dir: Path | None = None,
) -> AgentRunResult:
    """Execute the single decision agent + tool loop + online validator repair for one case."""
    nim = client or llm_client.NimChatClient()
    resolved_traces_dir = traces_dir or (
        config.DEV_TRACES_DIR if phase == "dev" else config.SCORED_TRACES_DIR
    )
    trace_path = resolved_traces_dir / f"{case_id}.json"

    context_payload, raw_perf, perf_bundle, extra_delivery_ids = _build_turn1_context(
        case_id=case_id,
        mode=mode,
        tracker=tracker,
        phase=phase,
        cache_path=cache_path,
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": prompts.SYSTEM_PROMPT},
        {"role": "user", "content": prompts.build_turn1_user_message(context_payload)},
    ]

    live_tool_calls: list[dict[str, Any]] = []
    llm_turns: list[dict[str, Any]] = []

    def _execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "recompute_allocation_with_overrides":
            return metrics_engine.recompute_case_plan_metrics(
                case_id,
                mode=mode,
                excluded_pairs=args.get("excluded_pairs"),
                forced_scope_caps=args.get("forced_scope_caps"),
                forced_ad_caps=args.get("forced_ad_caps"),
                shared_ad_caps=args.get("shared_ad_caps"),
                min_confirmed_outcomes=args.get("min_confirmed_outcomes"),
                custom_unit_values_usd=args.get("custom_unit_values_usd"),
                indivisible_blocks=args.get("indivisible_blocks"),
                reservation_options=args.get("reservation_options"),
                use_prior_snapshot_for_pairs=args.get("use_prior_snapshot_for_pairs"),
                uncertainty_overrides=args.get("uncertainty_overrides"),
            )
        if name == "get_comparisons_and_video_segments":
            ref_did = args.get("ref_delivery_id")
            if ref_did and ref_did not in extra_delivery_ids:
                extra_delivery_ids.append(ref_did)
            return sql_evidence.get_comparisons_and_video_segments(
                case_id,
                ref_delivery_id=ref_did,
                mode=mode,
            )
        if name == "get_prior_snapshots_and_diagnostics":
            return _build_prior_snapshots_payload(raw_perf, ad_ids=args.get("ad_ids"))
        if name == "inspect_creative_focus":
            return creative_inspector.inspect_ad_creative(
                ad_id=str(args["ad_id"]),
                case_id=case_id,
                focus_question=str(args["focus_question"]),
                mode=mode,
                tracker=tracker,
                phase=phase,
                cache_path=cache_path,
            )
        if name == "compute_test_feasibility":
            return metrics_engine.compute_test_feasibility(
                estimated_cost_usd=args["estimated_cost_usd"],
                available_for_test_usd=args["available_for_test_usd"],
                start_date_iso=args.get("start_date_iso"),
                recipients_per_arm=args.get("recipients_per_arm"),
                assigned_per_day=args.get("assigned_per_day"),
                review_days=args.get("review_days"),
                target_deadline_iso=args.get("target_deadline_iso"),
            )
        return {"error": f"Unknown tool: {name}"}

    def _run_tool_loop(purpose: str, max_turns: int) -> llm_client.ChatCompletionResult:
        res: llm_client.ChatCompletionResult | None = None
        for turn_idx in range(1, max_turns + 1):
            use_tools = prompts.OPENAI_TOOLS if turn_idx < max_turns else None
            res = nim.chat_completion(
                messages,
                tools=use_tools,
                tool_choice="auto" if use_tools else None,
                temperature=0.0,
                max_tokens=8192,
                tracker=tracker,
                phase=phase,
                case_id=case_id,
                purpose=purpose,
            )
            llm_turns.append(
                {
                    "purpose": purpose,
                    "turn": turn_idx,
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "reasoning_tokens": res.reasoning_tokens,
                    "total_tokens": res.total_tokens,
                    "latency_ms": round(res.latency_ms, 2),
                    "tool_call_count": len(res.tool_calls),
                }
            )
            if not res.tool_calls:
                return res

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": res.raw_content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments_raw},
                    }
                    for tc in res.tool_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in res.tool_calls:
                try:
                    parsed_args = tc.parsed_arguments()
                    tool_out = _execute_tool(tc.name, parsed_args)
                except Exception as exc:
                    parsed_args = {"raw": tc.arguments_raw}
                    tool_out = {"error": f"Tool {tc.name} failed: {exc}"}
                live_tool_calls.append(
                    {
                        "turn": turn_idx,
                        "tool_name": tc.name,
                        "arguments": parsed_args,
                        "result_keys": sorted(tool_out.keys()) if isinstance(tool_out, dict) else [],
                        "has_error": isinstance(tool_out, dict) and "error" in tool_out,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_out, ensure_ascii=False),
                    }
                )
        assert res is not None
        return res

    candidate_plan: schemas.CampaignPlan | None = None
    validation_errors: list[str] = []
    repair_attempts = 0
    fallback_used = False

    try:
        # Initial tool loop (up to _MAX_TOOL_TURNS tool turns + 1 final no-tool turn if needed)
        res = _run_tool_loop(purpose="agent", max_turns=_MAX_TOOL_TURNS + 1)
        last_raw_text = res.content

        for attempt in range(config.MAX_VERIFY_RETRIES + 1):
            validation_errors = []
            try:
                parsed_dict = _extract_json_object(last_raw_text)
                parsed_dict.setdefault("case_id", case_id)
                candidate_plan = schemas.CampaignPlan(**parsed_dict)
                validation_errors = validate_output.validate_plan_against_case(
                    candidate_plan,
                    mode=mode,
                    extra_delivery_ids=extra_delivery_ids,
                )
            except Exception as exc:
                validation_errors = [f"JSON/Schema validation error: {exc}"]
                candidate_plan = None

            if not validation_errors and candidate_plan is not None:
                break

            if attempt >= config.MAX_VERIFY_RETRIES:
                break

            repair_attempts += 1
            messages.append({"role": "assistant", "content": res.raw_content or last_raw_text})
            messages.append(
                {
                    "role": "user",
                    "content": prompts.build_repair_user_message(validation_errors),
                }
            )
            res = _run_tool_loop(purpose=f"agent_repair_{repair_attempts}", max_turns=2)
            last_raw_text = res.content

    except Exception as exc:
        validation_errors = [f"Agent execution exception: {exc}"]
        candidate_plan = None

    if validation_errors or candidate_plan is None:
        fallback_used = True
        final_plan = _build_deterministic_fallback(
            case_id=case_id,
            raw_perf=raw_perf,
            perf_bundle=perf_bundle,
            mode=mode,
            extra_delivery_ids=extra_delivery_ids,
            failure_reasons=validation_errors or ["Unknown failure"],
        )
        post_fallback_errors = validate_output.validate_plan_against_case(
            final_plan, mode=mode, extra_delivery_ids=extra_delivery_ids
        )
        validator_passed = len(post_fallback_errors) == 0
    else:
        final_plan = candidate_plan
        validator_passed = True

    total_prompt = sum(t["prompt_tokens"] for t in llm_turns)
    total_comp = sum(t["completion_tokens"] for t in llm_turns)
    total_reason = sum(t["reasoning_tokens"] for t in llm_turns)
    total_tok = sum(t["total_tokens"] for t in llm_turns)
    total_lat = round(sum(t["latency_ms"] for t in llm_turns), 2)

    trace_payload = {
        "case_id": case_id,
        "mode": mode,
        "phase": phase,
        "model": nim.model,
        "prompt_code_hash": config.PROMPT_CODE_HASH,
        "pre_assembled_tools": [
            "get_case_brief_and_scopes",
            "get_performance_and_limits",
            "inspect_creative_media(cache_only)",
        ],
        "available_extra_evidence": context_payload["available_extra_evidence"],
        "live_tool_calls": live_tool_calls,
        "llm_turns": llm_turns,
        "repair_attempts": repair_attempts,
        "validator_passed": validator_passed,
        "pre_fallback_errors": validation_errors if fallback_used else [],
        "fallback_used": fallback_used,
        "baseline_diff": _compute_baseline_diff(
            final_plan, perf_bundle["deterministic_greedy_baseline"]
        ),
        "usage_summary": {
            "llm_calls": len(llm_turns),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "reasoning_tokens": total_reason,
            "total_tokens": total_tok,
            "latency_ms": total_lat,
        },
        "final_plan": final_plan.model_dump(mode="json"),
    }
    _atomic_write_json(trace_path, trace_payload)

    return AgentRunResult(
        plan=final_plan,
        trace=trace_payload,
        trace_path=trace_path,
        validator_passed=validator_passed,
        fallback_used=fallback_used,
        repair_attempts=repair_attempts,
    )
