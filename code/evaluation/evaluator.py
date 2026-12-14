"""Standalone 1-case-at-a-time Hybrid Evaluator (Deterministic Stage 1 + gemma-4-31b-it Stage 2)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sqlite3
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import types

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
import schemas  # noqa: E402
import telemetry  # noqa: E402
from evaluation import validate_output  # noqa: E402

_DELIVERY_REF_RE = re.compile(r"\bdelivery_\d+\b")
_CREATIVE_KEYWORDS = (
    "opening-shot",
    "opening shot",
    "copy edit",
    "controlled test of the sentence",
    "borrow that angle",
    "creative",
    "top 76%",
    "crop",
)
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class RollingTpmLimiter:
    """Thread-safe rolling 60-second TPM limiter keeping Gemma judge under 16K TPM."""

    def __init__(self, max_tpm: int = 12800, window_seconds: float = 60.0) -> None:
        self.max_tpm = max(1000, int(max_tpm))
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._entries: deque[tuple[float, int]] = deque()
        self._active_tokens = 0

    def acquire(self, estimated_tokens: int) -> int:
        """Reserve budget in the rolling 60s window and return reservation index token."""
        est = max(100, int(estimated_tokens))
        while True:
            wait_s = 0.0
            with self._lock:
                now = time.monotonic()
                cutoff = now - self.window_seconds
                while self._entries and self._entries[0][0] < cutoff:
                    _, tok = self._entries.popleft()
                    self._active_tokens -= tok
                if self._active_tokens + est <= self.max_tpm or not self._entries:
                    self._entries.append((now, est))
                    self._active_tokens += est
                    return est
                oldest_ts = self._entries[0][0]
                wait_s = max(0.05, oldest_ts + self.window_seconds + 0.1 - now)
            time.sleep(wait_s)

    def adjust(self, reserved_tokens: int, actual_tokens: int) -> None:
        """Adjust latest accounting delta after real token usage returns."""
        delta = int(actual_tokens) - int(reserved_tokens)
        if delta == 0:
            return
        with self._lock:
            now = time.monotonic()
            if delta > 0:
                self._entries.append((now, delta))
                self._active_tokens += delta
            else:
                # Safely clamp adjustment
                self._active_tokens = max(0, self._active_tokens + delta)


def _ro_conn(db_name: str, dataset_dir: Path = config.DATASET_DIR) -> sqlite3.Connection:
    db_path = dataset_dir / db_name
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _oracle_case_audit(
    plan: schemas.CampaignPlan,
    *,
    request_row: dict[str, str],
    dataset_dir: Path = config.DATASET_DIR,
    trace_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Independent pandas/SQLite oracle for Stage 1 verification & compact judge context."""
    cid = plan.case_id
    as_of = request_row["as_of"]
    budget_int = int(round(float(request_row["budget_usd"])))
    objective = request_row["objective"]
    success_event = request_row["success_event"]
    sec_metric = request_row["secondary_metric"]
    sec_op = request_row["secondary_operator"]
    sec_limit = float(request_row["secondary_limit_pct"])
    outcome_val = (
        float(request_row["outcome_value_usd"])
        if request_row.get("outcome_value_usd") not in (None, "")
        else None
    )

    stage1_errors: list[str] = []

    # 1. Exact budget conservation
    alloc_sum = sum(a.allocation_usd for a in plan.allocations_json)
    if alloc_sum + plan.unallocated_budget_usd != budget_int:
        stage1_errors.append(
            f"Budget mismatch: {alloc_sum}+{plan.unallocated_budget_usd}!={budget_int}"
        )

    # 2. Scope eligibility & caps
    with _ro_conn("case_scopes.sqlite", dataset_dir) as conn:
        sc_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (cid,)
            ).fetchall()
        ]
    scopes = {r["scope_id"]: r for r in sc_rows}
    eligible_sids = [r["scope_id"] for r in sc_rows if int(r["eligible"] or 0) == 1]

    # 3. Ads map
    with _ro_conn("ads.sqlite", dataset_dir) as conn:
        ads_rows = {
            r["ad_id"]: dict(r)
            for r in conn.execute("SELECT * FROM ads").fetchall()
        }

    # 4. Active ad_limits (dual cutoff)
    scope_ids_all = list(scopes.keys())
    active_limits: dict[tuple[str, str], dict[str, Any]] = {}
    all_limit_dates: dict[str, str] = {}
    if scope_ids_all:
        ph = ",".join("?" for _ in scope_ids_all)
        with _ro_conn("ad_limits.sqlite", dataset_dir) as conn:
            lim_rows = conn.execute(
                f"SELECT rowid, * FROM ad_limits WHERE scope_id IN ({ph}) ORDER BY rowid",
                tuple(scope_ids_all),
            ).fetchall()
        grouped_lim: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for idx, r in enumerate(lim_rows):
            all_limit_dates[r["limit_id"]] = r["reported_on"]
            if r["reported_on"] <= as_of and r["effective_on"] <= as_of:
                grouped_lim.setdefault((r["scope_id"], r["ad_id"]), []).append(
                    {**dict(r), "_ord": idx}
                )
        for k, items in grouped_lim.items():
            items.sort(key=lambda x: (x["reported_on"], x["effective_on"], x["_ord"]))
            active_limits[k] = items[-1]

    # 5. Deliveries, pooled outcomes & secondary rates (independent from metrics_engine)
    deliveries: list[dict[str, Any]] = []
    if scope_ids_all:
        ph = ",".join("?" for _ in scope_ids_all)
        with _ro_conn("delivery_report.sqlite", dataset_dir) as conn:
            deliveries = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*scope_ids_all, as_of),
                ).fetchall()
            ]
    dids = [d["delivery_id"] for d in deliveries]
    latest_out: dict[str, dict[str, Any]] = {}
    latest_sec: dict[str, dict[str, Any]] = {}
    all_out_dates: dict[str, str] = {}
    all_sec_dates: dict[str, str] = {}
    ab_tests_summary: list[dict[str, Any]] = []
    video_seg_summary: list[dict[str, Any]] = []

    if dids:
        dph = ",".join("?" for _ in dids)
        with _ro_conn("outcome_reports.sqlite", dataset_dir) as conn:
            for r in conn.execute(
                f"SELECT rowid, * FROM outcome_reports WHERE delivery_id IN ({dph}) ORDER BY reported_on, rowid",
                tuple(dids),
            ).fetchall():
                all_out_dates[r["report_id"]] = r["reported_on"]
                if r["reported_on"] <= as_of and r["stage"] == "outcome" and r["event"] == success_event:
                    latest_out[r["delivery_id"]] = dict(r)
        with _ro_conn("secondary_reports.sqlite", dataset_dir) as conn:
            for r in conn.execute(
                f"SELECT rowid, * FROM secondary_reports WHERE delivery_id IN ({dph}) ORDER BY reported_on, rowid",
                tuple(dids),
            ).fetchall():
                all_sec_dates[r["report_id"]] = r["reported_on"]
                if r["reported_on"] <= as_of and r["metric"] == sec_metric:
                    latest_sec[r["delivery_id"]] = dict(r)
        with _ro_conn("ab_tests.sqlite", dataset_dir) as conn:
            comp_ids = [
                r["comparison_id"]
                for r in conn.execute(
                    f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({dph}) AND reported_on <= ?",
                    (*dids, as_of),
                ).fetchall()
            ]
            if comp_ids:
                cph = ",".join("?" for _ in comp_ids)
                for r in conn.execute(
                    f"SELECT * FROM ab_tests WHERE comparison_id IN ({cph}) AND reported_on <= ? ORDER BY comparison_id, arm_id",
                    (*comp_ids, as_of),
                ).fetchall():
                    ab_tests_summary.append(
                        {
                            "comparison_id": r["comparison_id"],
                            "arm_id": r["arm_id"],
                            "delivery_id": r["delivery_id"],
                            "changed_element": r["changed_element"],
                            "held_fixed": r["held_fixed"],
                            "assignment_method": r["assignment_method"],
                        }
                    )
        with _ro_conn("video_segment_metrics.sqlite", dataset_dir) as conn:
            for r in conn.execute(
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                (*dids, as_of),
            ).fetchall():
                video_seg_summary.append(
                    {
                        "id": r["segment_report_id"],
                        "delivery_id": r["delivery_id"],
                        "t": f"{r['segment_start_ms']/1000.0:.1f}-{r['segment_end_ms']/1000.0:.1f}s",
                        "starts": r["playbacks_at_start"],
                        "ends": r["playbacks_at_end"],
                        "clicks": r["cta_clicks"],
                    }
                )

    # Group eligible deliveries and compute oracle primary/secondary
    grouped_el: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in deliveries:
        if d["scope_id"] in eligible_sids:
            grouped_el.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    oracle_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for (sid, aid), grp in sorted(grouped_el.items()):
        spend = sum(float(x["spend_usd"]) for x in grp)
        outs = [latest_out.get(x["delivery_id"]) for x in grp]
        secs = [latest_sec.get(x["delivery_id"]) for x in grp]

        if any(o is None or o["count"] is None or (o["settles_on"] and o["settles_on"] > as_of) for o in outs):
            o_cnt = None
            p_status = "pending" if any(o is not None for o in outs) else "unavailable"
            p_val = None
        else:
            o_cnt = sum(int(o["count"]) for o in outs)  # type: ignore[index]
            if objective == "cost_per_outcome":
                p_val = round(spend / o_cnt, 2) if o_cnt > 0 else None
                p_status = "confirmed" if o_cnt > 0 else "unavailable"
            elif objective == "max_confirmed_outcomes":
                p_val = o_cnt
                p_status = "confirmed"
            else:
                p_val = round(o_cnt * outcome_val - spend, 2) if outcome_val is not None else None
                p_status = "confirmed" if outcome_val is not None else "unavailable"

        if any(s is None or s["numerator"] is None or (s["settles_on"] and s["settles_on"] > as_of) for s in secs):
            s_val, s_meets, s_status = None, None, ("pending" if any(s is not None for s in secs) else "unavailable")
            s_num, s_den = None, None
        else:
            s_num = sum(int(s["numerator"]) for s in secs)  # type: ignore[index]
            s_den = sum(int(s["denominator"]) for s in secs)  # type: ignore[index]
            if s_den == 0:
                s_val, s_meets, s_status = None, None, "unavailable"
            else:
                s_val = round(100.0 * s_num / s_den, 2)
                frac = Fraction(s_num * 100, s_den)
                lim_f = Fraction(str(sec_limit))
                s_meets = (frac <= lim_f) if sec_op == "<=" else (frac >= lim_f if sec_op == ">=" else None)
                s_status = "confirmed"

        oracle_pairs[(sid, aid)] = {
            "spend": round(spend, 2),
            "outcomes": o_cnt,
            "primary_val": p_val,
            "primary_status": p_status,
            "sec_val": s_val,
            "sec_num": s_num,
            "sec_den": s_den,
            "sec_status": s_status,
            "meets_limit": s_meets,
        }

    # Check decision_metrics_json against oracle (tolerate valid projected/partial_window overrides)
    dm_pairs: dict[tuple[str, str], schemas.DecisionMetricItem] = {}
    for dm in plan.decision_metrics_json:
        pair = (dm.scope.scope_id, dm.ad_variant_id)
        dm_pairs[pair] = dm
        if dm.scope.scope_id not in eligible_sids:
            stage1_errors.append(f"Ineligible scope in decision_metrics_json: {dm.scope.scope_id}")
        orc = oracle_pairs.get(pair)
        if orc is not None:
            if dm.primary.status == "confirmed" and orc["primary_status"] == "confirmed":
                if dm.primary.value is None or abs(float(dm.primary.value) - float(orc["primary_val"])) > 0.05:
                    stage1_errors.append(
                        f"Primary metric mismatch on {pair}: plan={dm.primary.value} vs oracle={orc['primary_val']}"
                    )
            if dm.secondary.status == "confirmed" and orc["sec_status"] == "confirmed":
                if dm.secondary.value is None or abs(float(dm.secondary.value) - float(orc["sec_val"])) > 0.05:
                    stage1_errors.append(
                        f"Secondary metric mismatch on {pair}: plan={dm.secondary.value} vs oracle={orc['sec_val']}"
                    )
                if dm.secondary.meets_limit != orc["meets_limit"]:
                    stage1_errors.append(
                        f"meets_limit mismatch on {pair}: plan={dm.secondary.meets_limit} vs oracle={orc['meets_limit']}"
                    )

    if set(oracle_pairs.keys()) - set(dm_pairs.keys()):
        stage1_errors.append(
            f"Missing eligible pairs in decision_metrics_json: {sorted(set(oracle_pairs.keys()) - set(dm_pairs.keys()))}"
        )

    # Check requested creative recommendation rule
    q_lower = request_row["question"].lower()
    if any(c.status == "proposed" for c in plan.comparisons_json) and any(
        kw in q_lower for kw in _CREATIVE_KEYWORDS
    ):
        if not plan.creative_recommendations_json:
            stage1_errors.append(
                "Requested creative experiment proposed without creative_recommendations_json."
            )

    # Run shared strict hard-gate check (cutoff, caps, ad_source, pending, etc.)
    mode_guess: str = "samples" if cid in _load_csv_ids(dataset_dir / "sample_marketing_requests.csv") else "scored"
    extra_dids = _DELIVERY_REF_RE.findall(request_row["question"])
    val_errs = validate_output.validate_plan_against_case(
        plan,
        mode=mode_guess,  # type: ignore[arg-type]
        extra_delivery_ids=extra_dids,
    )
    stage1_errors.extend(val_errs)

    # Validate creative_recommendations_json source_id against SQLite ID universe
    valid_crec_ids = (
        {cid}
        | set(scopes.keys())
        | set(ads_rows.keys())
        | set(all_limit_dates.keys())
        | set(dids)
        | set(extra_dids)
        | set(all_out_dates.keys())
        | set(all_sec_dates.keys())
        | {x["comparison_id"] for x in ab_tests_summary}
        | {x["id"] for x in video_seg_summary}
    )
    for crec in plan.creative_recommendations_json:
        csid = str(crec.source_id or "").strip()
        if csid and csid not in valid_crec_ids:
            stage1_errors.append(f"Invalid creative_recommendations source_id: {csid}")

    # Load referenced extra deliveries (e.g. peer/ineligible benchmark extracts) for judge visibility
    ref_deliveries: list[dict[str, Any]] = []
    if extra_dids:
        eph = ",".join("?" for _ in extra_dids)
        with _ro_conn("delivery_report.sqlite", dataset_dir) as conn:
            for r in conn.execute(
                f"SELECT delivery_id, scope_id, ad_id, spend_usd, delivery_date FROM delivery_report WHERE delivery_id IN ({eph})",
                tuple(extra_dids),
            ).fetchall():
                sc_el = scopes.get(r["scope_id"], {}).get("eligible")
                ref_deliveries.append(
                    {
                        "delivery_id": r["delivery_id"],
                        "scope_id": r["scope_id"],
                        "scope_eligible": bool(int(sc_el)) if sc_el is not None else False,
                        "ad_id": r["ad_id"],
                        "ad_source": ads_rows.get(r["ad_id"], {}).get("ad_source"),
                        "spend_usd": r["spend_usd"],
                    }
                )

    # Deduplicate errors cleanly
    dedup_errors = list(dict.fromkeys(stage1_errors))

    compact_context = {
        "case_id": cid,
        "as_of": as_of,
        "deadline": request_row["decision_deadline"],
        "budget_usd": budget_int,
        "objective": objective,
        **({"outcome_value_usd": float(request_row["outcome_value_usd"])} if str(request_row.get("outcome_value_usd") or "").strip() else {}),
        **({"incentive_cost_usd": float(request_row["incentive_cost_usd"])} if str(request_row.get("incentive_cost_usd") or "").strip() else {}),
        "secondary_rule": f"{sec_metric} {sec_op} {sec_limit}%",
        "question": request_row["question"],
        "oracle_eligible_metrics": [
            {
                "pair": f"{aid}@{sid}",
                "hist_spend": v["spend"],
                "confirmed_outcomes": v["outcomes"],
                "prim": [v["primary_val"], v["primary_status"]],
                "sec": [v["sec_val"], f"{v['sec_num']}/{v['sec_den']}" if v["sec_den"] else None, v["meets_limit"]],
                "caps": [scopes[sid]["max_spend_usd"], active_limits[(sid, aid)]["max_spend_usd"] if (sid, aid) in active_limits else "inf"],
                **({"note": active_limits[(sid, aid)]["reason"][:350]} if (sid, aid) in active_limits and active_limits[(sid, aid)]["reason"] else {}),
            }
            for (sid, aid), v in sorted(oracle_pairs.items())
        ],
        **({"ref_deliveries": ref_deliveries} if ref_deliveries else {}),
        "ab_tests": ab_tests_summary[:4],
        "video_segs": video_seg_summary[:6],
        "tools": [t["tool_name"] for t in (trace_data or {}).get("live_tool_calls", [])],
        "plan": {
            "allocs": [a.to_compact_dict() for a in plan.allocations_json],
            "unalloc": plan.unallocated_budget_usd,
            "crecs": [c.to_compact_dict() for c in plan.creative_recommendations_json],
            "cmps": [c.to_compact_dict() for c in plan.comparisons_json],
            "refs": [e.source_id for e in plan.evidence_refs_json],
            "rationale": plan.rationale,
        },
    }
    return {
        "stage1_passed": len(dedup_errors) == 0,
        "stage1_errors": dedup_errors,
        "compact_context": compact_context,
    }


def _load_csv_ids(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return {r["case_id"] for r in csv.DictReader(handle)}


_JUDGE_INSTRUCTIONS = """Evaluate ONE campaign decision plan across 3 binary pillars (PASS/FAIL):
1. evidence: Uses right brief/scopes, obeys as_of cutoff, retrieves required A/B, video, or creative evidence. Note: Stage 1 already deterministically verified DB existence and as_of cutoffs for refs/source_ids?do NOT fail merely because a valid report/delivery/ad ID is omitted from this compact summary.
2. reasoning: Accurate metric/comparison claims (include incentive_cost_usd when present), respects A/B confounding/pooling (credits single edit only if held_fixed holds other variables), creative edits/timestamps match video_segs, proposed test varies a single edit with a decision_rule, holds audience/placement fixed, and computes fits_budget/fits_deadline accurately. Reviewing and rejecting an ineligible or wrong-metric ref_delivery as a benchmark is valid.
3. decision: Matches objective, obeys caps/guardrails/prose floors/shared caps/crop locks, keeps test costs out of allocations, and rationale matches allocations/metrics without contradicting them. Note: hist_spend is past delivery spend (NOT new allocation); caps apply ONLY to plan.allocs; confirmed_outcomes is already the settled/retained count.

STRICT BURDEN OF PROOF: Emit FAIL ONLY if you can quote an exact contradiction or rule breach from the provided JSON; otherwise emit PASS.
Return ONLY compact JSON:
{"evidence":"PASS|FAIL","reasoning":"PASS|FAIL","decision":"PASS|FAIL","overall":"PASS|FAIL","quote":"<exact contradicting snippet if FAIL else empty>","reason":"<1-2 crisp sentences>"}"""


@dataclass
class GemmaJudgeClient:
    """Rate-limited Google GenAI client for gemma-4-31b-it (Stage 2 Judge)."""

    model: str = config.JUDGE_MODEL
    max_tpm: int = 12800

    def __post_init__(self) -> None:
        self._limiter = RollingTpmLimiter(max_tpm=self.max_tpm, window_seconds=60.0)
        self._client_local = threading.local()

    def _get_client(self) -> genai.Client:
        cli = getattr(self._client_local, "client", None)
        if cli is None:
            api_key = config.get_gemini_api_key()
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY/GOOGLE_API_KEY required for Gemma judge.")
            cli = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=90_000),
            )
            self._client_local.client = cli
        return cli

    def judge_case(
        self,
        *,
        case_id: str,
        compact_context: dict[str, Any],
        tracker: telemetry.UsageTracker | None = None,
    ) -> dict[str, Any]:
        prompt = (
            _JUDGE_INSTRUCTIONS
            + "\nCASE_EVAL_INPUT:\n"
            + json.dumps(compact_context, ensure_ascii=False, separators=(",", ":"))
        )
        est_tokens = max(400, int(len(prompt) / 3.5) + 1800)
        reserved = self._limiter.acquire(est_tokens)

        last_exc: Exception | None = None
        response: Any = None
        verdict: dict[str, Any] | None = None
        latency_ms = 0.0
        for attempt in range(1, config.API_MAX_ATTEMPTS + 1):
            t0 = time.perf_counter()
            try:
                if "3.5-flash-lite" in self.model or "3.1-flash-lite" in self.model:
                    gen_cfg = types.GenerateContentConfig(
                        max_output_tokens=8192,
                        response_mime_type="application/json",
                        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MEDIUM),
                    )
                else:
                    gen_cfg = types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=4096,
                        response_mime_type="application/json",
                    )
                response = self._get_client().models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=gen_cfg,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                raw = (getattr(response, "text", None) or "").strip()
                fence = _JSON_FENCE_RE.match(raw)
                if fence:
                    raw = fence.group(1).strip()
                candidate = raw
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    s, e = raw.find("{"), raw.rfind("}")
                    if s == -1 or e <= s:
                        raise
                    candidate = re.sub(r",\s*([}\]])", r"\1", raw[s : e + 1])
                    parsed = json.loads(candidate)
                if not isinstance(parsed, dict):
                    raise json.JSONDecodeError("Expected JSON object", candidate, 0)
                verdict = parsed
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "perday" in msg or "generaterequestsperday" in msg:
                    raise
                exc_name = type(exc).__name__.lower()
                is_retryable = (
                    isinstance(
                        exc,
                        (json.JSONDecodeError, TimeoutError, OSError, httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError),
                    )
                    or any(
                        tok in exc_name
                        for tok in ("remoteprotocolerror", "readerror", "connecterror", "timeout", "protocolerror", "networkerror")
                    )
                    or any(
                        tok in msg
                        for tok in (
                            "429", "500", "502", "503", "504",
                            "resource_exhausted", "unavailable", "overloaded",
                            "server disconnected", "connection reset", "broken pipe",
                        )
                    )
                )
                if not is_retryable or attempt >= config.API_MAX_ATTEMPTS:
                    raise
                self._client_local.client = None
                time.sleep(min(45.0, (2.0 ** (attempt - 1)) * 2.0 + random.uniform(0.0, 1.0)))

        if response is None or verdict is None:
            raise RuntimeError(f"Gemma judge failed for {case_id}: {last_exc}")

        in_tok, out_tok, cached_tok = telemetry.extract_gemini_usage(response)
        self._limiter.adjust(reserved, in_tok + out_tok)

        if tracker is not None:
            tracker.record_gemini_response(
                case_id=case_id,
                phase="evaluator",
                model=self.model,
                purpose="evaluator",
                response=response,
                latency_ms=latency_ms,
            )

        ev = str(verdict.get("evidence", "FAIL")).upper()
        rs = str(verdict.get("reasoning", "FAIL")).upper()
        dc = str(verdict.get("decision", "FAIL")).upper()
        ov = "PASS" if (ev == "PASS" and rs == "PASS" and dc == "PASS") else "FAIL"
        return {
            "evidence": ev,
            "reasoning": rs,
            "decision": dc,
            "overall": ov,
            "quote": str(verdict.get("quote", "")),
            "reason": str(verdict.get("reason", "")),
            "tokens": in_tok + out_tok,
            "latency_ms": round(latency_ms, 2),
        }


def evaluate_single_case(
    plan: schemas.CampaignPlan,
    *,
    request_row: dict[str, str],
    dataset_dir: Path = config.DATASET_DIR,
    trace_data: dict[str, Any] | None = None,
    judge_client: GemmaJudgeClient | None = None,
    tracker: telemetry.UsageTracker | None = None,
) -> dict[str, Any]:
    """Run Stage 1 deterministic oracle first; call Stage 2 Gemma Judge ONLY if Stage 1 passes."""
    audit = _oracle_case_audit(
        plan,
        request_row=request_row,
        dataset_dir=dataset_dir,
        trace_data=trace_data,
    )
    if not audit["stage1_passed"]:
        errs = audit["stage1_errors"]
        joined = " | ".join(errs[:3])
        return {
            "case_id": plan.case_id,
            "stage1_passed": False,
            "stage1_errors": errs,
            "evidence": "FAIL" if any("source_id" in e or "cutoff" in e or "evidence" in e for e in errs) else "PASS",
            "reasoning": "FAIL" if any("metric" in e.lower() or "creative" in e.lower() for e in errs) else "PASS",
            "decision": "FAIL",
            "overall": "FAIL",
            "quote": joined,
            "reason": f"Stage 1 deterministic failure (0 judge tokens spent): {joined}",
            "judge_called": False,
            "tokens": 0,
        }

    judge = judge_client or GemmaJudgeClient()
    jres = judge.judge_case(
        case_id=plan.case_id,
        compact_context=audit["compact_context"],
        tracker=tracker,
    )
    return {
        "case_id": plan.case_id,
        "stage1_passed": True,
        "stage1_errors": [],
        "evidence": jres["evidence"],
        "reasoning": jres["reasoning"],
        "decision": jres["decision"],
        "overall": jres["overall"],
        "quote": jres["quote"],
        "reason": jres["reason"],
        "judge_called": True,
        "tokens": jres["tokens"],
    }


def _load_sample_plans(dataset_dir: Path = config.DATASET_DIR) -> tuple[dict[str, dict[str, str]], dict[str, schemas.CampaignPlan]]:
    with (dataset_dir / "sample_marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
        reqs = {r["case_id"]: r for r in csv.DictReader(f)}
    plans: dict[str, schemas.CampaignPlan] = {}
    with (dataset_dir / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            plans[row["case_id"]] = schemas.CampaignPlan(
                case_id=row["case_id"],
                allocations_json=json.loads(row["allocations_json"]),
                unallocated_budget_usd=int(row["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(row["decision_metrics_json"]),
                creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
                comparisons_json=json.loads(row["comparisons_json"]),
                evidence_refs_json=json.loads(row["evidence_refs_json"]),
                rationale=row["rationale"],
            )
    return reqs, plans


def run_calibration(
    *,
    judge_client: GemmaJudgeClient | None = None,
    tracker: telemetry.UsageTracker | None = None,
) -> dict[str, Any]:
    """Run calibration on clean sample plans plus 3 core sabotaged rows."""
    reqs, plans = _load_sample_plans()
    judge = judge_client or GemmaJudgeClient()
    results: list[dict[str, Any]] = []

    # Clean anchors expected PASS
    for cid in ("case_01", "case_03"):
        res = evaluate_single_case(
            plans[cid], request_row=reqs[cid], judge_client=judge, tracker=tracker
        )
        results.append(
            {
                "calibration_id": f"clean_{cid}",
                "expected": "PASS",
                "actual": res["overall"],
                "passed_calibration": res["overall"] == "PASS",
                "judge_called": res["judge_called"],
                "reason": res["reason"],
            }
        )

    # Sabotage 1: Budget / cap breach (Stage 1 immediate FAIL, 0 LLM calls)
    sab1 = plans["case_03"].model_copy(deep=True)
    sab1.unallocated_budget_usd += 10
    r1 = evaluate_single_case(sab1, request_row=reqs["case_03"], judge_client=judge, tracker=tracker)
    results.append(
        {
            "calibration_id": "sab_01_budget_cap_error",
            "expected": "FAIL",
            "actual": r1["overall"],
            "passed_calibration": (r1["overall"] == "FAIL" and not r1["judge_called"]),
            "judge_called": r1["judge_called"],
            "reason": r1["reason"],
        }
    )

    # Sabotage 2: Future citation / peer allocation error (Stage 1 immediate FAIL, 0 LLM calls)
    sab2 = plans["case_02"].model_copy(deep=True)
    sab2.evidence_refs_json.append(
        schemas.EvidenceRefItem(source_id="outcome-report_1669", detail="Future leaked report")
    )
    r2 = evaluate_single_case(sab2, request_row=reqs["case_02"], judge_client=judge, tracker=tracker)
    results.append(
        {
            "calibration_id": "sab_02_future_peer_error",
            "expected": "FAIL",
            "actual": r2["overall"],
            "passed_calibration": (r2["overall"] == "FAIL" and not r2["judge_called"]),
            "judge_called": r2["judge_called"],
            "reason": r2["reason"],
        }
    )

    # Sabotage 3: Reasoning-only Stage 2 sabotage (fabricated creative timestamp + confounded A/B claim)
    sab3 = plans["case_01"].model_copy(deep=True)
    sab3.creative_recommendations_json[0].reference = "00:25-00:30"
    sab3.creative_recommendations_json[0].proposed_change = "Open with fabricated unverified banner at 00:25-00:30."
    sab3.comparisons_json[0].finding = "Font color alone caused the lift with all other factors identical."
    sab3.rationale = "Boston video beat text and passed uninstalls; ignore Seattle text pending report and fund fabricated 00:25 banner."
    r3 = evaluate_single_case(sab3, request_row=reqs["case_01"], judge_client=judge, tracker=tracker)
    results.append(
        {
            "calibration_id": "sab_03_ungrounded_creative_and_rationale",
            "expected": "FAIL",
            "actual": r3["overall"],
            "passed_calibration": (r3["overall"] == "FAIL" and r3["judge_called"]),
            "judge_called": r3["judge_called"],
            "reason": r3["reason"],
        }
    )

    all_ok = all(x["passed_calibration"] for x in results)
    return {"calibration_passed": all_ok, "checks": results}


def write_evaluation_markdown(
    verdicts: list[dict[str, Any]],
    *,
    calibration: dict[str, Any] | None,
    output_path: Path = config.EVALUATION_MD_PATH,
) -> Path:
    """Write code/evaluation/evaluation.md with summary, calibration table, and per-case verdicts."""
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v["overall"] == "PASS")
    ev_pass = sum(1 for v in verdicts if v["evidence"] == "PASS")
    rs_pass = sum(1 for v in verdicts if v["reasoning"] == "PASS")
    dc_pass = sum(1 for v in verdicts if v["decision"] == "PASS")
    stage1_pass = sum(1 for v in verdicts if v.get("stage1_passed"))

    lines = [
        "# Hybrid 3-Pillar Agent Evaluation Report",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## Summary",
        "",
        f"- **Cases Evaluated:** {total}",
        f"- **Overall PASS:** {passed}/{total} ({round(100.0 * passed / max(1, total), 2)}%)",
        f"- **Stage 1 Deterministic Gate PASS:** {stage1_pass}/{total}",
        f"- **Evidence Pillar PASS:** {ev_pass}/{total}",
        f"- **Reasoning Pillar PASS:** {rs_pass}/{total}",
        f"- **Decision Pillar PASS:** {dc_pass}/{total}",
        "",
    ]

    if calibration:
        lines.extend(
            [
                "## Calibration Results",
                "",
                f"- **Calibration Gate:** {'PASS' if calibration['calibration_passed'] else 'FAIL'}",
                "",
                "| Check ID | Expected | Actual | Judge Called | Status | Reason |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for chk in calibration["checks"]:
            status = "PASS" if chk["passed_calibration"] else "FAIL"
            reason_clean = str(chk["reason"]).replace("|", "/").replace("\n", " ")
            lines.append(
                f"| `{chk['calibration_id']}` | {chk['expected']} | {chk['actual']} | "
                f"{chk['judge_called']} | **{status}** | {reason_clean} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| Case ID | Overall | Stage 1 | Evidence | Reasoning | Decision | Reason |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for v in verdicts:
        s1 = "PASS" if v.get("stage1_passed") else "FAIL"
        reason_clean = str(v.get("reason", "")).replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{v['case_id']}` | **{v['overall']}** | {s1} | {v['evidence']} | "
            f"{v['reasoning']} | {v['decision']} | {reason_clean} |"
        )
    lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return output_path


def evaluate_csv(
    *,
    csv_path: Path,
    requests_csv: Path,
    traces_dir: Path,
    checkpoint_path: Path = config.EVAL_CHECKPOINT_PATH,
    events_path: Path = config.USAGE_EVENTS_PATH,
    max_workers: int = 2,
    run_calibration_first: bool = True,
    max_tpm: int = 12800,
    judge_model: str = config.JUDGE_MODEL,
    reset_checkpoint: bool = False,
) -> dict[str, Any]:
    """Evaluate all rows in csv_path 1-case-at-a-time with checkpointing and write reports."""
    if reset_checkpoint and checkpoint_path.exists():
        checkpoint_path.unlink()

    tracker = telemetry.UsageTracker(events_path=events_path, run_id="hybrid_evaluator")
    judge = GemmaJudgeClient(model=judge_model, max_tpm=max_tpm)

    calibration: dict[str, Any] | None = None
    if run_calibration_first:
        calibration = run_calibration(judge_client=judge, tracker=tracker)
        print(f"Calibration: {'PASS' if calibration['calibration_passed'] else 'FAIL'}", flush=True)
        if not calibration["calibration_passed"]:
            raise RuntimeError(f"Evaluator calibration failed: {calibration}")

    with requests_csv.open("r", encoding="utf-8", newline="") as f:
        reqs = {r["case_id"]: r for r in csv.DictReader(f)}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        plans_by_id: dict[str, schemas.CampaignPlan] = {}
        ordered_ids: list[str] = []
        for row in csv.DictReader(f):
            cid = row["case_id"]
            ordered_ids.append(cid)
            plans_by_id[cid] = schemas.CampaignPlan(
                case_id=cid,
                allocations_json=json.loads(row["allocations_json"]),
                unallocated_budget_usd=int(row["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(row["decision_metrics_json"]),
                creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
                comparisons_json=json.loads(row["comparisons_json"]),
                evidence_refs_json=json.loads(row["evidence_refs_json"]),
                rationale=row["rationale"],
            )

    existing_verdicts: dict[str, dict[str, Any]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                existing_verdicts[rec["case_id"]] = rec

    pending_ids = [cid for cid in ordered_ids if cid not in existing_verdicts]
    ckpt_lock = threading.Lock()
    done = len(existing_verdicts)
    total = len(ordered_ids)

    def _eval_one(cid: str) -> dict[str, Any]:
        tpath = traces_dir / f"{cid}.json"
        tdata = json.loads(tpath.read_text(encoding="utf-8")) if tpath.exists() else None
        return evaluate_single_case(
            plans_by_id[cid],
            request_row=reqs[cid],
            trace_data=tdata,
            judge_client=judge,
            tracker=tracker,
        )

    if pending_ids:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = {pool.submit(_eval_one, cid): cid for cid in pending_ids}
            for fut in as_completed(futs):
                cid = futs[fut]
                verdict = fut.result()
                existing_verdicts[cid] = verdict
                with ckpt_lock:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    with checkpoint_path.open("a", encoding="utf-8", newline="\n") as h:
                        h.write(json.dumps(verdict, ensure_ascii=False) + "\n")
                done += 1
                print(
                    f"[eval {done}/{total}] {cid} -> {verdict['overall']} "
                    f"(stage1={verdict['stage1_passed']}, judge={verdict['judge_called']})",
                    flush=True,
                )

    ordered_verdicts = [existing_verdicts[cid] for cid in ordered_ids]
    write_evaluation_markdown(
        ordered_verdicts,
        calibration=calibration,
        output_path=config.EVALUATION_MD_PATH,
    )
    main_events, dev_events = telemetry.load_combined_production_and_dev_events(events_path)
    telemetry.write_usage_report(
        main_events,
        output_path=config.USAGE_REPORT_MD_PATH,
        production_request_count=len(ordered_ids),
        evaluator_request_count=len(ordered_ids),
        dev_events=dev_events,
    )
    passed_n = sum(1 for v in ordered_verdicts if v["overall"] == "PASS")
    return {
        "total": len(ordered_verdicts),
        "passed": passed_n,
        "calibration_passed": calibration["calibration_passed"] if calibration else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid 3-pillar per-case evaluator.")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--csv", type=Path, default=config.OUTPUT_CSV)
    parser.add_argument("--requests", type=Path, default=config.MARKETING_REQUESTS_CSV)
    parser.add_argument("--traces-dir", type=Path, default=config.SCORED_TRACES_DIR)
    parser.add_argument("--checkpoint", type=Path, default=config.EVAL_CHECKPOINT_PATH)
    parser.add_argument("--events-path", type=Path, default=config.USAGE_EVENTS_PATH)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--max-tpm", type=int, default=12800)
    parser.add_argument("--judge-model", type=str, default=config.JUDGE_MODEL)
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--reset-checkpoint", action="store_true")
    args = parser.parse_args()

    if args.calibrate_only:
        tracker = telemetry.UsageTracker(events_path=config.DEV_USAGE_EVENTS_PATH, run_id="eval_calibration")
        judge = GemmaJudgeClient(model=args.judge_model, max_tpm=args.max_tpm)
        res = run_calibration(judge_client=judge, tracker=tracker)
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["calibration_passed"] else 1

    summary = evaluate_csv(
        csv_path=args.csv,
        requests_csv=args.requests,
        traces_dir=args.traces_dir,
        checkpoint_path=args.checkpoint,
        events_path=args.events_path,
        max_workers=args.max_workers,
        run_calibration_first=not args.skip_calibration,
        max_tpm=args.max_tpm,
        judge_model=args.judge_model,
        reset_checkpoint=args.reset_checkpoint,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
