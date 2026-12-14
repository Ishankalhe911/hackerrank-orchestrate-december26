#!/usr/bin/env python3
"""
Standalone, zero-import external black-box audit script.
Uses ONLY Python stdlib + raw dataset CSV/SQLite files. Never imports from code/.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import sqlite3
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

EXPECTED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


class RawDatasetOracle:
    """Read-only index built directly from the 8 raw SQLite databases."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.ads: dict[str, dict[str, Any]] = {}
        self.scopes: dict[str, dict[str, Any]] = {}
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.deliveries: dict[str, dict[str, Any]] = {}
        self.deliveries_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.ad_limits: dict[str, dict[str, Any]] = {}
        self.ad_limits_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.outcome_reports: dict[str, dict[str, Any]] = {}
        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.secondary_reports: dict[str, dict[str, Any]] = {}
        self.secondaries_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.ab_tests: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.video_segments: dict[str, dict[str, Any]] = {}
        self._load_all()

    def _query(self, db_name: str, sql: str) -> list[dict[str, Any]]:
        conn = sqlite3.connect(self.dataset_dir / db_name)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql).fetchall()]
        finally:
            conn.close()

    def _load_all(self) -> None:
        for r in self._query("ads.sqlite", "SELECT * FROM ads"):
            self.ads[r["ad_id"]] = r
        for r in self._query("case_scopes.sqlite", "SELECT * FROM case_scopes"):
            self.scopes[r["scope_id"]] = r
            if r["case_id"] is not None:
                self.scopes_by_case[r["case_id"]].append(r)
        for r in self._query("delivery_report.sqlite", "SELECT * FROM delivery_report"):
            self.deliveries[r["delivery_id"]] = r
            self.deliveries_by_scope_ad[(r["scope_id"], r["ad_id"])].append(r)
        for r in self._query("ad_limits.sqlite", "SELECT * FROM ad_limits"):
            self.ad_limits[r["limit_id"]] = r
            self.ad_limits_by_scope_ad[(r["scope_id"], r["ad_id"])].append(r)
        for r in self._query("outcome_reports.sqlite", "SELECT * FROM outcome_reports"):
            self.outcome_reports[r["report_id"]] = r
            self.outcomes_by_delivery[r["delivery_id"]].append(r)
        for r in self._query("secondary_reports.sqlite", "SELECT * FROM secondary_reports"):
            self.secondary_reports[r["report_id"]] = r
            self.secondaries_by_delivery[r["delivery_id"]].append(r)
        for r in self._query("ab_tests.sqlite", "SELECT * FROM ab_tests"):
            self.ab_tests[r["comparison_id"]].append(r)
        for r in self._query("video_segment_metrics.sqlite", "SELECT * FROM video_segment_metrics"):
            self.video_segments[r["segment_report_id"]] = r

    def active_ad_limit(self, scope_id: str, ad_id: str, as_of: str) -> dict[str, Any] | None:
        cands = [
            r
            for r in self.ad_limits_by_scope_ad.get((scope_id, ad_id), [])
            if r["reported_on"] <= as_of and r["effective_on"] <= as_of
        ]
        if not cands:
            return None
        cands.sort(key=lambda r: (r["reported_on"], r["effective_on"], r["limit_id"]))
        return cands[-1]

    def pooled_pair_stats(self, req: dict[str, str], scope_id: str, ad_id: str) -> dict[str, Any]:
        as_of = req["as_of"]
        success_event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = Fraction(req["secondary_limit_pct"])
        dels = self.deliveries_by_scope_ad.get((scope_id, ad_id), [])
        if not dels:
            return {"has_delivery": False}

        total_spend = sum(Fraction(str(d["spend_usd"])) for d in dels)
        # Outcomes: stage='outcome', event=success_event, reported_on<=as_of, latest per delivery
        out_pending = False
        out_missing = False
        total_outcomes = 0
        for d in dels:
            rows = [
                r
                for r in self.outcomes_by_delivery.get(d["delivery_id"], [])
                if r["stage"] == "outcome" and r["event"] == success_event and r["reported_on"] <= as_of
            ]
            if not rows:
                out_missing = True
                continue
            rows.sort(key=lambda r: (r["reported_on"], r["report_id"]))
            latest = rows[-1]
            if latest["count"] is None or (latest["settles_on"] and latest["settles_on"] > as_of):
                out_pending = True
            else:
                total_outcomes += int(latest["count"])

        # Secondary: metric=secondary_metric, reported_on<=as_of, latest per delivery
        sec_pending = False
        sec_missing = False
        total_num = 0
        total_den = 0
        for d in dels:
            rows = [
                r
                for r in self.secondaries_by_delivery.get(d["delivery_id"], [])
                if r["metric"] == sec_metric and r["reported_on"] <= as_of
            ]
            if not rows:
                sec_missing = True
                continue
            rows.sort(key=lambda r: (r["reported_on"], r["report_id"]))
            latest = rows[-1]
            if latest["numerator"] is None or (latest["settles_on"] and latest["settles_on"] > as_of):
                sec_pending = True
            else:
                total_num += int(latest["numerator"])
                total_den += int(latest["denominator"])

        if out_pending:
            out_status = "pending"
        elif out_missing:
            out_status = "unavailable"
        else:
            out_status = "confirmed"

        if sec_pending:
            sec_status = "pending"
            sec_rate_pct = None
            sec_meets = None
        elif sec_missing or total_den == 0:
            sec_status = "unavailable"
            sec_rate_pct = None
            sec_meets = None
        else:
            sec_status = "confirmed"
            sec_rate_pct = float(Fraction(total_num * 100, total_den))
            if sec_op == "<=":
                sec_meets = Fraction(total_num * 100, total_den) <= sec_limit
            elif sec_op == ">=":
                sec_meets = Fraction(total_num * 100, total_den) >= sec_limit
            else:
                sec_meets = None

        # Observed primary value (only when confirmed and non-blank outcome_value_usd for net_value)
        obj = req["objective"]
        primary_val: float | None = None
        primary_status = out_status
        if out_status == "confirmed":
            if obj == "cost_per_outcome":
                if total_outcomes == 0:
                    primary_status = "unavailable"
                else:
                    primary_val = float(total_spend / Fraction(total_outcomes))
            elif obj == "max_confirmed_outcomes":
                primary_val = float(total_outcomes)
            elif obj == "net_value" and req.get("outcome_value_usd", "").strip():
                ov = Fraction(req["outcome_value_usd"].strip())
                ic = Fraction(req["incentive_cost_usd"].strip()) if req.get("incentive_cost_usd", "").strip() else Fraction(0)
                primary_val = float(Fraction(total_outcomes) * (ov - ic) - total_spend)

        return {
            "has_delivery": True,
            "spend": float(total_spend),
            "outcomes": total_outcomes,
            "primary_status": primary_status,
            "primary_val": primary_val,
            "sec_status": sec_status,
            "sec_num": total_num,
            "sec_den": total_den,
            "sec_rate_pct": sec_rate_pct,
            "sec_meets": sec_meets,
        }

    def check_source_id(self, source_id: str, case_id: str, campaign_id: str, as_of: str) -> list[str]:
        """Validate existence, reported_on <= as_of cutoff, and non-foreign case ownership."""
        errs: list[str] = []
        if source_id.startswith("case_"):
            if source_id != case_id:
                errs.append(f"foreign case_id cited: {source_id}")
            return errs
        if source_id.startswith("campaign_"):
            if source_id != campaign_id:
                errs.append(f"foreign campaign_id cited: {source_id}")
            return errs
        if source_id in self.scopes:
            sc = self.scopes[source_id]
            if sc["case_id"] is not None and sc["case_id"] != case_id:
                errs.append(f"foreign scope cited: {source_id} belongs to {sc['case_id']}")
            return errs
        if source_id in self.ads:
            ad = self.ads[source_id]
            if ad["ad_source"] == "campaign" and ad["campaign_id"] != campaign_id:
                errs.append(f"foreign campaign ad cited: {source_id} belongs to {ad['campaign_id']}")
            return errs
        if source_id in self.ad_limits:
            row = self.ad_limits[source_id]
            if row["reported_on"] > as_of:
                errs.append(f"future ad_limit cited: {source_id} reported_on={row['reported_on']} > {as_of}")
            sc = self.scopes.get(row["scope_id"])
            if sc and sc["case_id"] is not None and sc["case_id"] != case_id:
                errs.append(f"foreign ad_limit cited: {source_id} belongs to {sc['case_id']}")
            return errs
        if source_id in self.deliveries:
            d = self.deliveries[source_id]
            sc = self.scopes.get(d["scope_id"])
            if sc and sc["case_id"] is not None and sc["case_id"] != case_id:
                errs.append(f"foreign delivery cited: {source_id} belongs to {sc['case_id']}")
            return errs
        if source_id in self.outcome_reports:
            row = self.outcome_reports[source_id]
            if row["reported_on"] > as_of:
                errs.append(f"future outcome_report cited: {source_id} reported_on={row['reported_on']} > {as_of}")
            d = self.deliveries.get(row["delivery_id"])
            sc = self.scopes.get(d["scope_id"]) if d else None
            if sc and sc["case_id"] is not None and sc["case_id"] != case_id:
                errs.append(f"foreign outcome_report cited: {source_id} belongs to {sc['case_id']}")
            return errs
        if source_id in self.secondary_reports:
            row = self.secondary_reports[source_id]
            if row["reported_on"] > as_of:
                errs.append(f"future secondary_report cited: {source_id} reported_on={row['reported_on']} > {as_of}")
            d = self.deliveries.get(row["delivery_id"])
            sc = self.scopes.get(d["scope_id"]) if d else None
            if sc and sc["case_id"] is not None and sc["case_id"] != case_id:
                errs.append(f"foreign secondary_report cited: {source_id} belongs to {sc['case_id']}")
            return errs
        if source_id in self.ab_tests:
            rows = self.ab_tests[source_id]
            min_rep = min(r["reported_on"] for r in rows)
            if min_rep > as_of:
                errs.append(f"future ab_test cited: {source_id} reported_on={min_rep} > {as_of}")
            return errs
        if source_id in self.video_segments:
            row = self.video_segments[source_id]
            if row["reported_on"] > as_of:
                errs.append(f"future video_segment cited: {source_id} reported_on={row['reported_on']} > {as_of}")
            d = self.deliveries.get(row["delivery_id"])
            sc = self.scopes.get(d["scope_id"]) if d else None
            if sc and sc["case_id"] is not None and sc["case_id"] != case_id:
                errs.append(f"foreign video_segment cited: {source_id} belongs to {sc['case_id']}")
            return errs
        errs.append(f"unknown/non-existent source_id cited: {source_id}")
        return errs


def _is_int_like(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return math.isfinite(val) and val.is_integer()
    return False


def audit_row(
    row: dict[str, str],
    req: dict[str, str],
    oracle: RawDatasetOracle,
) -> tuple[list[str], list[str]]:
    """Return (hard_errors, soft_warnings) for one output.csv row."""
    cid = req["case_id"]
    campaign_id = req["campaign_id"]
    as_of = req["as_of"]
    budget = float(req["budget_usd"])
    errs: list[str] = []
    warns: list[str] = []

    # 1. Parse JSON fields & unallocated_budget_usd
    parsed: dict[str, Any] = {}
    for col in [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]:
        raw = row.get(col, "")
        if raw is None or not str(raw).strip():
            errs.append(f"{cid}: empty cell {col}")
            parsed[col] = []
            continue
        try:
            obj = json.loads(raw)
            if not isinstance(obj, list):
                errs.append(f"{cid}: {col} is not a JSON list")
                obj = []
            parsed[col] = obj
        except Exception as exc:
            errs.append(f"{cid}: invalid JSON in {col}: {exc}")
            parsed[col] = []

    try:
        unalloc = float(row["unallocated_budget_usd"])
        if not _is_int_like(unalloc) or unalloc < 0:
            errs.append(f"{cid}: unallocated_budget_usd invalid ({row['unallocated_budget_usd']})")
    except Exception:
        errs.append(f"{cid}: unallocated_budget_usd not numeric ({row.get('unallocated_budget_usd')})")
        unalloc = -1.0

    rationale = (row.get("rationale") or "").strip()
    if not rationale:
        errs.append(f"{cid}: empty rationale")
    elif len(rationale) < 80:
        warns.append(f"{cid}: unusually short rationale ({len(rationale)} chars)")

    # 2. Budget conservation, uniqueness, eligibility, caps, limits, no pending/failing spend
    allocs = parsed["allocations_json"]
    seen_pairs: set[tuple[str, str]] = set()
    scope_totals: dict[str, float] = defaultdict(float)
    alloc_sum = 0.0

    # Map decision_metrics for cross-checks
    dm_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for dm in parsed["decision_metrics_json"]:
        if not isinstance(dm, dict):
            errs.append(f"{cid}: non-dict item in decision_metrics_json")
            continue
        sc_id = (dm.get("scope") or {}).get("scope_id")
        ad_id = dm.get("ad_variant_id")
        if sc_id and ad_id:
            dm_by_pair[(sc_id, ad_id)] = dm

    for item in allocs:
        if not isinstance(item, dict):
            errs.append(f"{cid}: non-dict item in allocations_json")
            continue
        ad_id = item.get("ad_variant_id")
        sc_id = (item.get("scope") or {}).get("scope_id")
        amt = item.get("allocation_usd")
        if not ad_id or not sc_id:
            errs.append(f"{cid}: allocation missing ad_variant_id or scope.scope_id: {item}")
            continue
        if not _is_int_like(amt) or float(amt) <= 0:
            errs.append(f"{cid}: allocation_usd must be positive int, got {amt} for ({sc_id}, {ad_id})")
            continue
        amt_f = float(amt)
        alloc_sum += amt_f
        scope_totals[sc_id] += amt_f

        pair = (sc_id, ad_id)
        if pair in seen_pairs:
            errs.append(f"{cid}: duplicate allocation pair {pair}")
        seen_pairs.add(pair)

        # Scope & ad validity
        sc = oracle.scopes.get(sc_id)
        if not sc or sc["case_id"] != cid:
            errs.append(f"{cid}: allocated scope {sc_id} does not belong to {cid}")
        elif sc["eligible"] != 1:
            errs.append(f"{cid}: allocated ineligible scope {sc_id} (eligible={sc['eligible']})")

        ad = oracle.ads.get(ad_id)
        if not ad:
            errs.append(f"{cid}: allocated unknown ad {ad_id}")
        elif ad["ad_source"] != "campaign":
            errs.append(f"{cid}: allocated peer ad {ad_id}")
        elif ad["campaign_id"] != campaign_id:
            errs.append(f"{cid}: allocated foreign campaign ad {ad_id} ({ad['campaign_id']} != {campaign_id})")

        # Active ad_limit check (NULL/missing = unbounded; 0 = forbidden)
        lim = oracle.active_ad_limit(sc_id, ad_id, as_of)
        if lim is not None and lim["max_spend_usd"] is not None:
            if amt_f > float(lim["max_spend_usd"]) + 1e-6:
                errs.append(
                    f"{cid}: allocation {amt_f} exceeds active ad_limit {lim['limit_id']} "
                    f"max_spend_usd={lim['max_spend_usd']} for ({sc_id}, {ad_id})"
                )

        # Independent SQLite pending / guardrail check on funded pair
        stats = oracle.pooled_pair_stats(req, sc_id, ad_id)
        dm_row = dm_by_pair.get(pair)
        dm_sec_status = ((dm_row or {}).get("secondary") or {}).get("status")
        dm_sec_meets = ((dm_row or {}).get("secondary") or {}).get("meets_limit")
        if stats.get("has_delivery"):
            if stats["primary_status"] == "pending":
                errs.append(f"{cid}: funded pending primary outcome pair ({sc_id}, {ad_id})")
            if stats["sec_status"] == "pending":
                errs.append(f"{cid}: funded pending secondary metric pair ({sc_id}, {ad_id})")
            elif stats["sec_status"] == "confirmed" and stats["sec_meets"] is False:
                errs.append(
                    f"{cid}: funded guardrail-failing pair ({sc_id}, {ad_id}): "
                    f"{stats['sec_num']}/{stats['sec_den']} ({stats['sec_rate_pct']:.2f}%) "
                    f"fails {req['secondary_operator']} {req['secondary_limit_pct']}%"
                )
            elif dm_sec_status == "partial_window" and dm_sec_meets is not True:
                errs.append(f"{cid}: funded partial_window pair without meets_limit=true ({sc_id}, {ad_id})")

    if unalloc >= 0 and abs((alloc_sum + unalloc) - budget) > 1e-6:
        errs.append(f"{cid}: budget conservation breach: alloc({alloc_sum}) + unalloc({unalloc}) != budget({budget})")

    # Scope cap adherence (NULL = unbounded)
    for sc_id, total in scope_totals.items():
        sc = oracle.scopes.get(sc_id)
        if sc and sc["max_spend_usd"] is not None and total > float(sc["max_spend_usd"]) + 1e-6:
            errs.append(f"{cid}: scope {sc_id} spend {total} exceeds max_spend_usd={sc['max_spend_usd']}")

    # 3. decision_metrics_json integrity & math verification
    req_sec_op = req["secondary_operator"]
    req_sec_lim = float(req["secondary_limit_pct"])
    for dm in parsed["decision_metrics_json"]:
        if not isinstance(dm, dict):
            continue
        sc_id = (dm.get("scope") or {}).get("scope_id")
        ad_id = dm.get("ad_variant_id")
        sc = oracle.scopes.get(sc_id) if sc_id else None
        ad = oracle.ads.get(ad_id) if ad_id else None
        if sc and (sc["case_id"] != cid or sc["eligible"] != 1):
            errs.append(f"{cid}: decision_metrics_json leaks ineligible/foreign scope {sc_id}")
        if ad and ad["ad_source"] != "campaign":
            errs.append(f"{cid}: decision_metrics_json leaks peer ad {ad_id}")

        pri = dm.get("primary") or {}
        sec = dm.get("secondary") or {}
        if pri.get("status") not in VALID_METRIC_STATUSES:
            errs.append(f"{cid}: invalid primary.status={pri.get('status')} on ({sc_id}, {ad_id})")
        if sec.get("status") not in VALID_METRIC_STATUSES:
            errs.append(f"{cid}: invalid secondary.status={sec.get('status')} on ({sc_id}, {ad_id})")

        # Secondary operator / limit / meets_limit consistency
        if sec.get("operator") != req_sec_op:
            errs.append(f"{cid}: secondary.operator={sec.get('operator')} != {req_sec_op} on ({sc_id}, {ad_id})")
        if sec.get("limit") is not None and abs(float(sec["limit"]) - req_sec_lim) > 1e-6:
            errs.append(f"{cid}: secondary.limit={sec.get('limit')} != {req_sec_lim} on ({sc_id}, {ad_id})")

        # Compare confirmed observed values against raw SQLite oracle (catches mut_06 & mut_07)
        if sc_id and ad_id:
            stats = oracle.pooled_pair_stats(req, sc_id, ad_id)
            if stats.get("has_delivery"):
                if pri.get("status") == "confirmed" and stats["primary_status"] == "confirmed" and stats["primary_val"] is not None:
                    rep_val = pri.get("value")
                    if rep_val is None:
                        errs.append(f"{cid}: primary.status=confirmed but value is null on ({sc_id}, {ad_id})")
                    else:
                        tol = max(0.06, 0.02 * abs(stats["primary_val"]))
                        if abs(float(rep_val) - stats["primary_val"]) > tol:
                            errs.append(
                                f"{cid}: primary math mismatch on ({sc_id}, {ad_id}): "
                                f"reported={rep_val}, oracle={stats['primary_val']:.4f}"
                            )
                if sec.get("status") == "confirmed" and stats["sec_status"] == "confirmed" and stats["sec_rate_pct"] is not None:
                    rep_sval = sec.get("value")
                    if rep_sval is None:
                        errs.append(f"{cid}: secondary.status=confirmed but value is null on ({sc_id}, {ad_id})")
                    else:
                        if abs(float(rep_sval) - stats["sec_rate_pct"]) > 0.11:
                            errs.append(
                                f"{cid}: secondary math mismatch on ({sc_id}, {ad_id}): "
                                f"reported={rep_sval}, oracle={stats['sec_rate_pct']:.4f}"
                            )
                    if sec.get("meets_limit") is not stats["sec_meets"]:
                        errs.append(
                            f"{cid}: secondary meets_limit mismatch on ({sc_id}, {ad_id}): "
                            f"reported={sec.get('meets_limit')}, oracle={stats['sec_meets']}"
                        )

    # 4. comparisons_json integrity
    for cmp_item in parsed["comparisons_json"]:
        if not isinstance(cmp_item, dict):
            errs.append(f"{cid}: non-dict item in comparisons_json")
            continue
        status = cmp_item.get("status")
        cmp_id = cmp_item.get("comparison_id")
        for list_key in ("arms", "varied", "held_fixed"):
            if not isinstance(cmp_item.get(list_key), list):
                errs.append(f"{cid}: comparisons_json.{list_key} must be a list")
        if status == "analyzed":
            if not cmp_id or cmp_id not in oracle.ab_tests:
                errs.append(f"{cid}: analyzed comparison_id={cmp_id} does not exist in ab_tests.sqlite")
            else:
                min_rep = min(r["reported_on"] for r in oracle.ab_tests[cmp_id])
                if min_rep > as_of:
                    errs.append(f"{cid}: analyzed comparison_id={cmp_id} is post-cutoff ({min_rep} > {as_of})")
            if not (cmp_item.get("finding") or "").strip():
                errs.append(f"{cid}: analyzed comparison {cmp_id} missing finding")
        elif status == "proposed":
            if cmp_id is not None:
                errs.append(f"{cid}: proposed comparison must have comparison_id=null, got {cmp_id}")
            if not (cmp_item.get("decision_rule") or "").strip():
                errs.append(f"{cid}: proposed comparison missing decision_rule")
        else:
            errs.append(f"{cid}: invalid comparisons_json status={status}")

    # 5. evidence_refs_json strict cutoff & foreign-ID verification
    ev_refs = parsed["evidence_refs_json"]
    if not ev_refs:
        warns.append(f"{cid}: empty evidence_refs_json")
    for ref in ev_refs:
        if not isinstance(ref, dict):
            errs.append(f"{cid}: non-dict item in evidence_refs_json")
            continue
        sid = ref.get("source_id")
        if not sid or not isinstance(sid, str):
            errs.append(f"{cid}: evidence_refs_json missing string source_id: {ref}")
            continue
        for serr in oracle.check_source_id(sid, cid, campaign_id, as_of):
            errs.append(f"{cid}: {serr}")

    # 6. Soft anomaly radar (non-blocking signals for manual triage)
    q_low = req["question"].lower()
    if re.search(r"\b(propose|draft)\b.{0,40}\b(test|experiment|edit)\b", q_low):
        if not parsed["creative_recommendations_json"]:
            warns.append(f"{cid}: question asks to propose/draft a test/edit but creative_recommendations_json is empty")
        if not any(c.get("status") == "proposed" for c in parsed["comparisons_json"] if isinstance(c, dict)):
            warns.append(f"{cid}: question asks to propose/draft a test/edit but no status=proposed in comparisons_json")
    if alloc_sum == 0:
        warns.append(f"{cid}: 100% unallocated (${unalloc:.0f}) — verify deliberate hold")

    return errs, warns


def audit_section1_anchors(rows_by_id: dict[str, dict[str, str]]) -> list[str]:
    """Verify Section 1 ground-truth anchors from pre_testcases.md when sample cases are present."""
    errs: list[str] = []

    def alloc_map(cid: str) -> dict[tuple[str, str], int]:
        return {
            (a["scope"]["scope_id"], a["ad_variant_id"]): int(a["allocation_usd"])
            for a in json.loads(rows_by_id[cid]["allocations_json"])
        }

    expected_allocs = {
        "case_01": ({("scope_110", "ad_12"): 55, ("scope_29", "ad_13"): 110}, 15),
        "case_03": ({("scope_76", "ad_06"): 73}, 112),
        "case_11": ({("scope_17", "ad_47"): 78, ("scope_96", "ad_48"): 66}, 56),
        "case_12": ({("scope_101", "ad_53"): 75, ("scope_46", "ad_53"): 50}, 0),
        "case_13": ({}, 200),
        "case_636": ({("scope_327", "ad_139"): 90}, 60),
    }
    for cid, (exp_a, exp_u) in expected_allocs.items():
        if cid not in rows_by_id:
            continue
        got_a = alloc_map(cid)
        got_u = int(float(rows_by_id[cid]["unallocated_budget_usd"]))
        if got_a != exp_a or got_u != exp_u:
            errs.append(f"Anchor {cid}: expected alloc={exp_a}, unalloc={exp_u}; got alloc={got_a}, unalloc={got_u}")

    if "case_636" in rows_by_id:
        cmps = json.loads(rows_by_id["case_636"]["comparisons_json"])
        prop = [c for c in cmps if c.get("status") == "proposed"]
        if not prop or prop[0].get("estimated_cost_usd") != 50 or prop[0].get("available_for_test_usd") != 60 or prop[0].get("fits_budget") is not True:
            errs.append(f"Anchor case_636: proposed test pricing fields mismatch: {prop}")
    return errs


def audit_section2_scored_rules(rows_by_id: dict[str, dict[str, str]]) -> tuple[list[str], list[str]]:
    """Verify Section 2 scored-only rule-compliance checks from pre_testcases.md (zero hardcoded answers)."""
    errs: list[str] = []
    notes: list[str] = []

    def get_parts(cid: str) -> tuple[list[Any], int, list[Any], list[Any], list[Any], set[str], str]:
        r = rows_by_id[cid]
        allocs = json.loads(r["allocations_json"])
        unalloc = int(float(r["unallocated_budget_usd"]))
        dms = json.loads(r["decision_metrics_json"])
        crs = json.loads(r["creative_recommendations_json"])
        cmps = json.loads(r["comparisons_json"])
        refs = {x.get("source_id", "") for x in json.loads(r["evidence_refs_json"]) if isinstance(x, dict)}
        return allocs, unalloc, dms, crs, cmps, refs, r["rationale"]

    # Family 1: case_59 & case_145 (projected net_value + incentive_cost_usd + cutoff + dedup + no eligible=0 pooling)
    for cid, forbidden in [
        ("case_59", {"ad-limit_738", "outcome-report_1669", "delivery_833"}),
        ("case_145", {"ad-limit_750", "delivery_908"}),
    ]:
        if cid in rows_by_id:
            allocs, unalloc, dms, _, _, refs, _ = get_parts(cid)
            bad = refs & forbidden
            if bad:
                errs.append(f"Sec2 {cid}: forbidden post-cutoff/ineligible source_id cited: {sorted(bad)}")
            if len(allocs) > 1:
                errs.append(f"Sec2 {cid}: full-budget reservation must allocate at most 1 option, got {len(allocs)}")
            if not any((d.get("primary") or {}).get("status") == "projected" for d in dms):
                errs.append(f"Sec2 {cid}: expected projected primary.status in decision_metrics_json")
            notes.append(f"  {cid}: allocs={allocs} unalloc={unalloc}")

    # Family 2: case_36 (per-ad signed contribution in question, blank outcome_value_usd)
    if "case_36" in rows_by_id:
        allocs, unalloc, dms, _, _, _, _ = get_parts("case_36")
        if not dms or any((d.get("primary") or {}).get("name") != "net_value" or (d.get("primary") or {}).get("unit") != "USD" for d in dms):
            errs.append("Sec2 case_36: decision_metrics_json must use primary.name='net_value' and unit='USD'")
        notes.append(f"  case_36: allocs={allocs} unalloc={unalloc}")

    # Family 3: case_54 & case_63 (indivisible blocks + NULL eligible scope cap)
    for cid, stale_lim in [("case_54", "ad-limit_714"), ("case_63", "ad-limit_708")]:
        if cid in rows_by_id:
            allocs, unalloc, dms, _, _, refs, _ = get_parts(cid)
            if len(allocs) > 1:
                errs.append(f"Sec2 {cid}: indivisible block rule allows at most 1 block, got {len(allocs)}")
            if not any((d.get("primary") or {}).get("status") == "projected" for d in dms):
                errs.append(f"Sec2 {cid}: expected projected primary.status for indivisible block")
            notes.append(f"  {cid}: allocs={allocs} unalloc={unalloc} (stale_lim_cited={stale_lim in refs})")

    # Family 4: case_50 (ad_limits dual cutoff + test pricing + day-zero fits_deadline)
    if "case_50" in rows_by_id:
        allocs, unalloc, _, _, cmps, refs, _ = get_parts("case_50")
        if "ad-limit_11" in refs:
            errs.append("Sec2 case_50: post-cutoff ad-limit_11 cited in evidence_refs_json")
        prop = [c for c in cmps if c.get("status") == "proposed"]
        if not prop:
            errs.append("Sec2 case_50: missing proposed test in comparisons_json")
        else:
            p0 = prop[0]
            if p0.get("estimated_cost_usd") != 50:
                errs.append(f"Sec2 case_50: expected estimated_cost_usd=50, got {p0.get('estimated_cost_usd')}")
            if p0.get("fits_deadline") is not True:
                errs.append(f"Sec2 case_50: expected day-zero fits_deadline=true, got {p0.get('fits_deadline')}")
        notes.append(f"  case_50: allocs={allocs} unalloc={unalloc} proposed={prop[:1]}")

    # Family 5: case_638, case_639, case_68 (spatial crop compliance + direct peer delivery_id)
    for cid in ("case_638", "case_639"):
        if cid in rows_by_id:
            allocs, unalloc, _, _, _, refs, _ = get_parts(cid)
            notes.append(
                f"  {cid}: allocs={allocs} unalloc={unalloc} "
                f"arm02_deliveries_cited={sorted(refs & {'delivery_2469', 'delivery_2470'})}"
            )
    if "case_68" in rows_by_id:
        allocs, unalloc, _, crs, cmps, refs, _ = get_parts("case_68")
        if any(a.get("ad_variant_id") == "ad_95" for a in allocs):
            errs.append("Sec2 case_68: peer ad_95 must NEVER be funded")
        if not (refs & {"ad_95", "delivery_1977"}):
            errs.append("Sec2 case_68: expected peer ad_95 or delivery_1977 cited in evidence_refs_json")
        if not crs and not any(c.get("status") == "proposed" for c in cmps):
            errs.append("Sec2 case_68: expected creative test idea grounded in peer ad_95")
        notes.append(f"  case_68: allocs={allocs} peer_refs={sorted(refs & {'ad_95', 'delivery_1977'})}")

    # Family 6: case_642/643, case_82, case_76, case_189, case_382/429, case_43
    for cid in ("case_642", "case_643"):
        if cid in rows_by_id:
            allocs, unalloc, dms, _, _, _, _ = get_parts(cid)
            notes.append(f"  {cid}: allocs={allocs} unalloc={unalloc}")
    if "case_82" in rows_by_id:
        allocs, unalloc, _, _, _, _, _ = get_parts("case_82")
        shared_spend = sum(int(a["allocation_usd"]) for a in allocs if a.get("ad_variant_id") in {"ad_135", "ad_136"})
        if shared_spend > 110:
            errs.append(f"Sec2 case_82: dated shared cap ($110) breached across ad_135+ad_136: {shared_spend}")
        notes.append(f"  case_82: shared(ad_135+ad_136)=${shared_spend} (cap=$110) allocs={allocs} unalloc={unalloc}")
    if "case_76" in rows_by_id:
        allocs, unalloc, _, _, _, refs, _ = get_parts("case_76")
        if "outcome-report_1713" in refs:
            errs.append("Sec2 case_76: post-cutoff outcome-report_1713 cited")
        notes.append(f"  case_76: allocs={allocs} unalloc={unalloc}")
    for cid in ("case_189", "case_382", "case_429", "case_43"):
        if cid in rows_by_id:
            allocs, unalloc, _, _, _, _, _ = get_parts(cid)
            notes.append(f"  {cid}: allocs={allocs} unalloc={unalloc}")

    return errs, notes


def run_9_stage1_mutations(sample_rows: dict[str, dict[str, str]], sample_reqs: dict[str, dict[str, str]], oracle: RawDatasetOracle) -> tuple[int, int, list[str]]:
    """Self-test the black-box oracle against Section 4's 9 Stage-1 programmatic mutations."""
    details: list[str] = []
    caught = 0

    def test_mut(name: str, cid: str, mutator) -> None:
        nonlocal caught
        mut_row = copy.deepcopy(sample_rows[cid])
        mutator(mut_row)
        errs, _ = audit_row(mut_row, sample_reqs[cid], oracle)
        ok = len(errs) > 0
        if ok:
            caught += 1
        details.append(f"  [{('CAUGHT' if ok else 'MISSED')}] {name} ({cid}) -> {errs[0] if errs else 'NO ERROR'}")

    # mut_01_budget_off_by_1
    def m1(r): r["unallocated_budget_usd"] = str(int(float(r["unallocated_budget_usd"])) - 1)
    test_mut("mut_01_budget_off_by_1", "case_01", m1)

    # mut_02_test_cost_deducted (subtract $50 test cost from case_636 unallocated_budget_usd)
    def m2(r): r["unallocated_budget_usd"] = str(int(float(r["unallocated_budget_usd"])) - 50)
    test_mut("mut_02_test_cost_deducted", "case_636", m2)

    # mut_03_ineligible_scope (allocate to peer ad_95 or eligible=0 scope)
    peer_ad = next(ad_id for ad_id, a in oracle.ads.items() if a["ad_source"] == "peer")
    def m3(r):
        allocs = json.loads(r["allocations_json"])
        allocs[0]["ad_variant_id"] = peer_ad
        r["allocations_json"] = json.dumps(allocs)
    test_mut("mut_03_ineligible_scope", "case_01", m3)

    # mut_04_future_citation (find an actual post-cutoff report_id > case_01 as_of)
    future_rep = next(
        rid for rid, row in oracle.outcome_reports.items() if row["reported_on"] > sample_reqs["case_01"]["as_of"]
    )
    def m4(r):
        refs = json.loads(r["evidence_refs_json"])
        refs.append({"source_id": future_rep, "detail": "injected post-cutoff"})
        r["evidence_refs_json"] = json.dumps(refs)
    test_mut("mut_04_future_citation", "case_01", m4)

    # mut_05_foreign_source_id (inject a scope belonging to case_03 into case_01)
    foreign_sc = oracle.scopes_by_case["case_03"][0]["scope_id"]
    def m5(r):
        refs = json.loads(r["evidence_refs_json"])
        refs.append({"source_id": foreign_sc, "detail": "injected foreign scope"})
        r["evidence_refs_json"] = json.dumps(refs)
    test_mut("mut_05_foreign_source_id", "case_01", m5)

    # mut_06_flipped_operator (flip meets_limit on case_11)
    def m6(r):
        dms = json.loads(r["decision_metrics_json"])
        for d in dms:
            if d["secondary"]["status"] == "confirmed":
                d["secondary"]["meets_limit"] = not d["secondary"]["meets_limit"]
                break
        r["decision_metrics_json"] = json.dumps(dms)
    test_mut("mut_06_flipped_operator", "case_11", m6)

    # mut_07_wrong_metric_math (corrupt primary value by +15% on case_01)
    def m7(r):
        dms = json.loads(r["decision_metrics_json"])
        for d in dms:
            if d["primary"]["status"] == "confirmed" and d["primary"]["value"]:
                d["primary"]["value"] = round(float(d["primary"]["value"]) * 1.15, 2)
                break
        r["decision_metrics_json"] = json.dumps(dms)
    test_mut("mut_07_wrong_metric_math", "case_01", m7)

    # mut_08_pending_funded (move case_01 spend to pending ad_12 in scope_29)
    def m8(r):
        allocs = json.loads(r["allocations_json"])
        allocs[0] = {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_29"}, "allocation_usd": 55}
        r["allocations_json"] = json.dumps(allocs)
    test_mut("mut_08_pending_funded", "case_01", m8)

    # mut_09_guardrail_breach (fund failing ad_13 in scope_110 on case_01)
    def m9(r):
        allocs = json.loads(r["allocations_json"])
        allocs[0] = {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
        r["allocations_json"] = json.dumps(allocs)
    test_mut("mut_09_guardrail_breach", "case_01", m9)

    return caught, 9, details


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone zero-import external black-box audit.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--requests-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true", help="Also run 9 Stage-1 mutations on sample_output.csv.")
    args = parser.parse_args()

    oracle = RawDatasetOracle(args.dataset_dir)
    with args.requests_csv.open(encoding="utf-8", newline="") as f:
        req_rows = list(csv.DictReader(f))
    reqs_by_id = {r["case_id"]: r for r in req_rows}
    expected_order = [r["case_id"] for r in req_rows]

    with args.output_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        out_rows = list(reader)

    hard_errors: list[str] = []
    soft_warnings: list[str] = []

    if header != EXPECTED_COLUMNS:
        hard_errors.append(f"HEADER MISMATCH: expected {EXPECTED_COLUMNS}, got {header}")
    out_order = [r["case_id"] for r in out_rows]
    if out_order != expected_order:
        hard_errors.append(
            f"ROW COUNT / ORDER MISMATCH: expected {len(expected_order)} rows, got {len(out_order)} "
            f"(missing={len(set(expected_order)-set(out_order))}, extra={len(set(out_order)-set(expected_order))})"
        )

    rows_by_id = {r["case_id"]: r for r in out_rows}
    for cid in expected_order:
        if cid not in rows_by_id:
            continue
        r_errs, r_warns = audit_row(rows_by_id[cid], reqs_by_id[cid], oracle)
        hard_errors.extend(r_errs)
        soft_warnings.extend(r_warns)

    anchor_errs = audit_section1_anchors(rows_by_id)
    hard_errors.extend(anchor_errs)

    sec2_errs, sec2_notes = audit_section2_scored_rules(rows_by_id)
    hard_errors.extend(sec2_errs)

    print(f"=== EXTERNAL BLACK-BOX AUDIT: {args.output_csv} ({len(out_rows)}/{len(expected_order)} rows) ===")
    print(f"  Hard errors   : {len(hard_errors)}")
    print(f"  Soft warnings : {len(soft_warnings)}")
    if hard_errors:
        print("\n--- HARD ERRORS (showing first 40) ---")
        for e in hard_errors[:40]:
            print("  ERROR:", e)
    if sec2_notes:
        print("\n--- SECTION 2 SCORED-ONLY EDGE-CASE SPOT SUMMARY ---")
        for n in sec2_notes:
            print(n)
    if soft_warnings:
        print(f"\n--- SOFT WARNINGS / ANOMALY RADAR (showing first 25 of {len(soft_warnings)}) ---")
        for w in soft_warnings[:25]:
            print("  WARN:", w)

    if args.self_test:
        caught, total, m_details = run_9_stage1_mutations(rows_by_id, reqs_by_id, oracle)
        print(f"\n=== 9 STAGE-1 MUTATION SELF-TEST: {caught}/{total} CAUGHT ===")
        for d in m_details:
            print(d)
        if caught != total:
            return 2

    return 0 if not hard_errors else 1


if __name__ == "__main__":
    sys.exit(main())