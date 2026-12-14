"""Deterministic SQLite & CSV retrieval strictly enforcing temporal cutoffs and deduplication."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any, Literal

import config

RequestMode = Literal["scored", "samples"]


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    """Open an isolated read-only connection to a SQLite file inside dataset/."""
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    return float(raw)


def _split_media_paths(raw_media_path: str | None) -> list[str]:
    """Split newline-separated carousel paths into a clean ordered list."""
    if not raw_media_path:
        return []
    return [line.strip() for line in raw_media_path.splitlines() if line.strip()]


def load_requests(mode: RequestMode = "scored") -> dict[str, dict[str, Any]]:
    """Load marketing requests keyed by case_id (never touches sample_output.csv)."""
    csv_path = (
        config.MARKETING_REQUESTS_CSV
        if mode == "scored"
        else config.SAMPLE_MARKETING_REQUESTS_CSV
    )
    requests: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            requests[row["case_id"]] = {
                "case_id": row["case_id"],
                "campaign_id": row["campaign_id"],
                "question": row["question"],
                "as_of": row["as_of"],
                "decision_deadline": row["decision_deadline"],
                "budget_usd": float(row["budget_usd"]),
                "objective": row["objective"],
                "success_event": row["success_event"],
                "outcome_value_usd": _parse_float(row.get("outcome_value_usd")),
                "incentive_cost_usd": _parse_float(row.get("incentive_cost_usd")),
                "secondary_metric": row["secondary_metric"],
                "secondary_operator": row["secondary_operator"],
                "secondary_limit_pct": float(row["secondary_limit_pct"]),
            }
    return requests


def get_request(case_id: str, mode: RequestMode = "scored") -> dict[str, Any]:
    """Fetch one request record by case_id and mode."""
    requests = load_requests(mode=mode)
    if case_id not in requests:
        raise KeyError(f"Unknown case_id={case_id!r} for mode={mode!r}")
    return requests[case_id]


def load_campaign_brief(campaign_id: str) -> dict[str, str]:
    """Find and read the campaign brief Markdown matching campaign_id."""
    pattern = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")
    for md_path in sorted(config.CAMPAIGN_BRIEFS_DIR.glob("*.md")):
        content = md_path.read_text(encoding="utf-8")
        match = pattern.search(content)
        if match and match.group(1) == campaign_id:
            return {"file": md_path.name, "content": content}
    raise FileNotFoundError(f"No campaign brief found for campaign_id={campaign_id!r}")


def _dedupe_ad_limits(
    rows: list[sqlite3.Row],
    as_of: str,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Enforce dual-date cutoff on ad_limits (reported_on <= as_of and effective_on <= as_of)."""
    active_candidates: dict[tuple[str, str], list[dict[str, Any]]] = {}
    future_releases: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        reported_on = row["reported_on"]
        effective_on = row["effective_on"]
        if reported_on > as_of:
            continue
        item = {
            "limit_id": row["limit_id"],
            "scope_id": row["scope_id"],
            "ad_id": row["ad_id"],
            "max_spend_usd": row["max_spend_usd"],
            "remaining_capacity": row["remaining_capacity"],
            "effective_on": effective_on,
            "reported_on": reported_on,
            "reason": row["reason"],
            "_row_order": idx,
        }
        if effective_on > as_of:
            future_releases.append(
                {k: v for k, v in item.items() if k != "_row_order"}
            )
        else:
            key = (row["scope_id"], row["ad_id"])
            active_candidates.setdefault(key, []).append(item)

    active_limits: dict[tuple[str, str], dict[str, Any]] = {}
    prior_limit_snapshots: list[dict[str, Any]] = []
    for key, items in active_candidates.items():
        ordered = sorted(
            items,
            key=lambda x: (x["reported_on"], x["effective_on"], x["_row_order"]),
        )
        winner = {k: v for k, v in ordered[-1].items() if k != "_row_order"}
        active_limits[key] = winner
        for prior in ordered[:-1]:
            prior_limit_snapshots.append(
                {k: v for k, v in prior.items() if k != "_row_order"}
            )

    return active_limits, prior_limit_snapshots, future_releases


def _fetch_ads_map(ad_ids: list[str] | None = None, campaign_id: str | None = None) -> dict[str, dict[str, Any]]:
    """Fetch ad catalog records keyed by ad_id with parsed carousel media paths."""
    with _connect_ro(config.DATASET_DIR / "ads.sqlite") as conn:
        if ad_ids and campaign_id:
            placeholders = ",".join("?" for _ in ad_ids)
            rows = conn.execute(
                f"SELECT * FROM ads WHERE ad_id IN ({placeholders}) OR campaign_id = ? ORDER BY ad_id",
                (*ad_ids, campaign_id),
            ).fetchall()
        elif ad_ids:
            placeholders = ",".join("?" for _ in ad_ids)
            rows = conn.execute(
                f"SELECT * FROM ads WHERE ad_id IN ({placeholders}) ORDER BY ad_id",
                tuple(ad_ids),
            ).fetchall()
        elif campaign_id:
            rows = conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM ads ORDER BY ad_id").fetchall()

    ads_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        ads_map[row["ad_id"]] = {
            "ad_id": row["ad_id"],
            "campaign_id": row["campaign_id"],
            "ad_source": row["ad_source"],
            "brand": row["brand"],
            "ad_copy": row["ad_copy"],
            "cta": row["cta"],
            "media_paths": _split_media_paths(row["media_path"]),
        }
    return ads_map


def get_case_brief_and_scopes(case_id: str, mode: RequestMode = "scored") -> dict[str, Any]:
    """Tool 1: Retrieve request, brief, eligible/ineligible scopes, ads, and cutoff-filtered limits."""
    request = get_request(case_id, mode=mode)
    as_of = request["as_of"]
    brief = load_campaign_brief(request["campaign_id"])

    with _connect_ro(config.DATASET_DIR / "case_scopes.sqlite") as conn:
        scope_rows = conn.execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()

    eligible_scopes: list[dict[str, Any]] = []
    ineligible_scopes: list[dict[str, Any]] = []
    scope_ids: list[str] = []

    for row in scope_rows:
        scope_ids.append(row["scope_id"])
        max_spend = row["max_spend_usd"]
        cap_type = (
            "unbounded"
            if max_spend is None
            else ("zero" if float(max_spend) == 0.0 else "capped")
        )
        scope_dict = {
            "scope_id": row["scope_id"],
            "case_id": row["case_id"],
            "country": row["country"],
            "region": row["region"],
            "audience": row["audience"],
            "platform": row["platform"],
            "channel": row["channel"],
            "device": row["device"],
            "os": row["os"],
            "language": row["language"],
            "age_band": row["age_band"],
            "eligible": int(row["eligible"]) if row["eligible"] is not None else 0,
            "max_spend_usd": max_spend,
            "scope_cap_type": cap_type,
        }
        if scope_dict["eligible"] == 1:
            eligible_scopes.append(scope_dict)
        else:
            ineligible_scopes.append(scope_dict)

    delivered_ad_ids: list[str] = []
    if scope_ids:
        placeholders = ",".join("?" for _ in scope_ids)
        with _connect_ro(config.DATASET_DIR / "delivery_report.sqlite") as conn:
            dr_rows = conn.execute(
                f"SELECT DISTINCT ad_id FROM delivery_report WHERE scope_id IN ({placeholders})",
                tuple(scope_ids),
            ).fetchall()
            delivered_ad_ids = [r["ad_id"] for r in dr_rows]

    ads_map = _fetch_ads_map(ad_ids=delivered_ad_ids, campaign_id=request["campaign_id"])

    active_limits: dict[tuple[str, str], dict[str, Any]] = {}
    prior_limits: list[dict[str, Any]] = []
    future_releases: list[dict[str, Any]] = []
    if scope_ids:
        placeholders = ",".join("?" for _ in scope_ids)
        with _connect_ro(config.DATASET_DIR / "ad_limits.sqlite") as conn:
            limit_rows = conn.execute(
                f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) ORDER BY rowid",
                tuple(scope_ids),
            ).fetchall()
        active_limits, prior_limits, future_releases = _dedupe_ad_limits(limit_rows, as_of)

    return {
        "request": request,
        "campaign_brief": brief,
        "eligible_scopes": eligible_scopes,
        "ineligible_scopes": ineligible_scopes,
        "ads": list(ads_map.values()),
        "active_ad_limits": list(active_limits.values()),
        "prior_ad_limit_snapshots": prior_limits,
        "future_releases": future_releases,
    }


def _dedupe_outcome_reports(
    rows: list[sqlite3.Row],
    success_event: str,
    as_of: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Filter stage='outcome', event=success_event, reported_on<=as_of and keep latest + priors."""
    by_delivery_outcome: dict[str, list[dict[str, Any]]] = {}
    funnel_by_delivery: dict[str, list[dict[str, Any]]] = {}

    for idx, row in enumerate(rows):
        if row["reported_on"] > as_of:
            continue
        item = {
            "report_id": row["report_id"],
            "delivery_id": row["delivery_id"],
            "event": row["event"],
            "stage": row["stage"],
            "count": row["count"],
            "reported_on": row["reported_on"],
            "settles_on": row["settles_on"],
            "measurement_definition": row["measurement_definition"],
            "_row_order": idx,
        }
        if row["stage"] == "outcome" and row["event"] == success_event:
            by_delivery_outcome.setdefault(row["delivery_id"], []).append(item)
        elif row["stage"] == "funnel":
            funnel_by_delivery.setdefault(
                row["delivery_id"], []
            ).append({k: v for k, v in item.items() if k != "_row_order"})

    active_by_delivery: dict[str, dict[str, Any]] = {}
    prior_by_delivery: dict[str, list[dict[str, Any]]] = {}
    for delivery_id, items in by_delivery_outcome.items():
        ordered = sorted(items, key=lambda x: (x["reported_on"], x["_row_order"]))
        active_by_delivery[delivery_id] = {
            k: v for k, v in ordered[-1].items() if k != "_row_order"
        }
        if len(ordered) > 1:
            prior_by_delivery[delivery_id] = [
                {k: v for k, v in it.items() if k != "_row_order"} for it in ordered[:-1]
            ]

    return active_by_delivery, prior_by_delivery, funnel_by_delivery


def _dedupe_secondary_reports(
    rows: list[sqlite3.Row],
    target_metric: str,
    as_of: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Filter reported_on<=as_of; separate requested metric (latest+priors) from other metrics."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        if row["reported_on"] > as_of:
            continue
        item = {
            "report_id": row["report_id"],
            "delivery_id": row["delivery_id"],
            "metric": row["metric"],
            "numerator": row["numerator"],
            "denominator": row["denominator"],
            "window_days": row["window_days"],
            "reported_on": row["reported_on"],
            "settles_on": row["settles_on"],
            "_row_order": idx,
        }
        grouped.setdefault((row["delivery_id"], row["metric"]), []).append(item)

    active_target: dict[str, dict[str, Any]] = {}
    prior_target: dict[str, list[dict[str, Any]]] = {}
    additional_metrics: dict[str, list[dict[str, Any]]] = {}

    for (delivery_id, metric_name), items in grouped.items():
        ordered = sorted(items, key=lambda x: (x["reported_on"], x["_row_order"]))
        latest = {k: v for k, v in ordered[-1].items() if k != "_row_order"}
        if metric_name == target_metric:
            active_target[delivery_id] = latest
            if len(ordered) > 1:
                prior_target[delivery_id] = [
                    {k: v for k, v in it.items() if k != "_row_order"} for it in ordered[:-1]
                ]
        else:
            additional_metrics.setdefault(delivery_id, []).append(latest)

    return active_target, prior_target, additional_metrics


def get_case_raw_performance(case_id: str, mode: RequestMode = "scored") -> dict[str, Any]:
    """Retrieve cutoff-filtered, deduplicated SQLite delivery, outcome, secondary, and limit rows."""
    brief_bundle = get_case_brief_and_scopes(case_id, mode=mode)
    request = brief_bundle["request"]
    as_of = request["as_of"]
    all_scopes = {
        s["scope_id"]: s
        for s in (brief_bundle["eligible_scopes"] + brief_bundle["ineligible_scopes"])
    }
    ads_map = {a["ad_id"]: a for a in brief_bundle["ads"]}
    active_limits = {
        (lim["scope_id"], lim["ad_id"]): lim for lim in brief_bundle["active_ad_limits"]
    }

    if not all_scopes:
        return {
            **brief_bundle,
            "deliveries": [],
            "active_limits_map": active_limits,
        }

    scope_ids = list(all_scopes.keys())
    placeholders = ",".join("?" for _ in scope_ids)
    with _connect_ro(config.DATASET_DIR / "delivery_report.sqlite") as conn:
        dr_rows = conn.execute(
            f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders}) ORDER BY delivery_id",
            tuple(scope_ids),
        ).fetchall()

    delivery_ids = [r["delivery_id"] for r in dr_rows]
    if not delivery_ids:
        return {
            **brief_bundle,
            "deliveries": [],
            "active_limits_map": active_limits,
        }

    d_placeholders = ",".join("?" for _ in delivery_ids)
    with _connect_ro(config.DATASET_DIR / "outcome_reports.sqlite") as conn:
        or_rows = conn.execute(
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({d_placeholders}) ORDER BY rowid",
            tuple(delivery_ids),
        ).fetchall()

    with _connect_ro(config.DATASET_DIR / "secondary_reports.sqlite") as conn:
        sr_rows = conn.execute(
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({d_placeholders}) ORDER BY rowid",
            tuple(delivery_ids),
        ).fetchall()

    active_out, prior_out, funnel_out = _dedupe_outcome_reports(
        or_rows, success_event=request["success_event"], as_of=as_of
    )
    active_sec, prior_sec, additional_sec = _dedupe_secondary_reports(
        sr_rows, target_metric=request["secondary_metric"], as_of=as_of
    )

    deliveries: list[dict[str, Any]] = []
    for dr in dr_rows:
        did = dr["delivery_id"]
        sid = dr["scope_id"]
        aid = dr["ad_id"]
        if dr["delivery_date"] > as_of:
            continue
        scope_info = all_scopes[sid]
        ad_info = ads_map.get(aid, {})
        deliveries.append(
            {
                "delivery_id": did,
                "scope_id": sid,
                "ad_id": aid,
                "ad_source": ad_info.get("ad_source", "campaign"),
                "eligible": scope_info["eligible"],
                "delivery_date": dr["delivery_date"],
                "impressions": dr["impressions"],
                "clicks": dr["clicks"],
                "interactions": dr["interactions"],
                "video_starts": dr["video_starts"],
                "spend_usd": float(dr["spend_usd"]),
                "active_outcome_report": active_out.get(did),
                "prior_outcome_snapshots": prior_out.get(did, []),
                "funnel_reports": funnel_out.get(did, []),
                "active_secondary_report": active_sec.get(did),
                "prior_secondary_snapshots": prior_sec.get(did, []),
                "additional_secondary_reports": additional_sec.get(did, []),
            }
        )

    return {
        **brief_bundle,
        "deliveries": deliveries,
        "active_limits_map": active_limits,
    }


def _fetch_direct_delivery_record(
    delivery_id: str,
    as_of: str,
    success_event: str | None = None,
    secondary_metric: str | None = None,
) -> dict[str, Any] | None:
    """Direct delivery_id lookup (works for peer deliveries where scope.case_id IS NULL) with cutoff."""
    with _connect_ro(config.DATASET_DIR / "delivery_report.sqlite") as conn:
        dr = conn.execute(
            "SELECT * FROM delivery_report WHERE delivery_id = ?",
            (delivery_id,),
        ).fetchone()
    if dr is None or dr["delivery_date"] > as_of:
        return None

    with _connect_ro(config.DATASET_DIR / "case_scopes.sqlite") as conn:
        scope_row = conn.execute(
            "SELECT * FROM case_scopes WHERE scope_id = ?",
            (dr["scope_id"],),
        ).fetchone()

    ads_map = _fetch_ads_map(ad_ids=[dr["ad_id"]])
    ad_info = ads_map.get(dr["ad_id"])

    with _connect_ro(config.DATASET_DIR / "outcome_reports.sqlite") as conn:
        or_rows = conn.execute(
            "SELECT * FROM outcome_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on, rowid",
            (delivery_id, as_of),
        ).fetchall()

    with _connect_ro(config.DATASET_DIR / "secondary_reports.sqlite") as conn:
        sr_rows = conn.execute(
            "SELECT * FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on, rowid",
            (delivery_id, as_of),
        ).fetchall()

    with _connect_ro(config.DATASET_DIR / "ab_tests.sqlite") as conn:
        ab_rows = conn.execute(
            "SELECT * FROM ab_tests WHERE delivery_id = ? AND reported_on <= ? ORDER BY comparison_id, arm_id",
            (delivery_id, as_of),
        ).fetchall()

    with _connect_ro(config.DATASET_DIR / "video_segment_metrics.sqlite") as conn:
        vs_rows = conn.execute(
            "SELECT * FROM video_segment_metrics WHERE delivery_id = ? AND reported_on <= ? ORDER BY segment_start_ms, segment_end_ms",
            (delivery_id, as_of),
        ).fetchall()

    # Deduplicate outcome/secondary snapshots <= as_of for clean summary
    latest_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    for r in or_rows:
        latest_outcomes[(r["stage"], r["event"])] = dict(r)
    latest_secondaries: dict[str, dict[str, Any]] = {}
    for r in sr_rows:
        latest_secondaries[r["metric"]] = dict(r)

    return {
        "delivery": dict(dr),
        "scope": dict(scope_row) if scope_row is not None else None,
        "ad": ad_info,
        "outcome_reports": list(latest_outcomes.values()),
        "secondary_reports": list(latest_secondaries.values()),
        "ab_tests": [dict(r) for r in ab_rows],
        "video_segment_metrics": [dict(r) for r in vs_rows],
        "matches_client_event": any(
            o["stage"] == "outcome" and o["event"] == success_event
            for o in latest_outcomes.values()
        )
        if success_event
        else None,
        "matches_client_secondary": secondary_metric in latest_secondaries
        if secondary_metric
        else None,
    }


_CONFOUNDED_ASSIGNMENT_PATTERNS = (
    "repeat shoppers",
    "audience expansion",
    "legacy crm",
    "household overlap",
    "cannot clear household overlap",
    "unlinked roster",
    "cannot be joined",
    "browser session",
    "browser-session",
    "reconcile within each delivery only",
    "no cross-list",
    "never used the first-install assignment roster",
    "still open at the booking cutoff",
    "unadjusted",
)


def _is_confounded_assignment_method(assignment_method: str) -> bool:
    """Detect non-reconciled or confounded A/B arm assignment wording without flagging clean audits."""
    low = assignment_method.lower()
    if any(pat in low for pat in _CONFOUNDED_ASSIGNMENT_PATTERNS):
        return True
    if ("return" in low or "returns" in low) and (
        "removed from" not in low and "passed deduplication" not in low
    ):
        return True
    return False


def _aggregate_arm_deliveries(
    arm_dids: list[str],
    deliveries: dict[str, dict[str, Any]],
    as_of: str,
) -> dict[str, Any]:
    """Pool spend, outcomes, and secondary counts across a given list of delivery_ids."""
    if not arm_dids:
        return {
            "delivery_ids": [],
            "spend_usd": 0.0,
            "qualifying_outcomes": None,
            "outcome_status": "unavailable",
            "cost_per_outcome": None,
            "secondary_numerator": None,
            "secondary_denominator": None,
            "secondary_rate_pct": None,
            "secondary_status": "unavailable",
        }
    total_spend = 0.0
    total_outcomes = 0
    outcomes_pending = False
    outcomes_missing = False
    sec_num = 0
    sec_den = 0
    sec_pending = False
    sec_missing = False

    for did in arm_dids:
        d = deliveries.get(did)
        if not d:
            outcomes_missing = True
            sec_missing = True
            continue
        total_spend += float(d["spend_usd"])

        out = d.get("active_outcome_report")
        if out is None:
            outcomes_missing = True
        elif out["count"] is None or (out["settles_on"] and out["settles_on"] > as_of):
            outcomes_pending = True
        else:
            total_outcomes += int(out["count"])

        sec = d.get("active_secondary_report")
        if sec is None:
            sec_missing = True
        elif sec["numerator"] is None or (sec["settles_on"] and sec["settles_on"] > as_of):
            sec_pending = True
        else:
            sec_num += int(sec["numerator"])
            sec_den += int(sec["denominator"])

    cpo = (
        round(total_spend / total_outcomes, 2)
        if (not outcomes_pending and not outcomes_missing and total_outcomes > 0)
        else None
    )
    sec_rate = (
        round(100.0 * sec_num / sec_den, 2)
        if (not sec_pending and not sec_missing and sec_den > 0)
        else None
    )
    return {
        "delivery_ids": list(arm_dids),
        "spend_usd": round(total_spend, 2),
        "qualifying_outcomes": None if (outcomes_pending or outcomes_missing) else total_outcomes,
        "outcome_status": "pending"
        if outcomes_pending
        else ("unavailable" if outcomes_missing else "confirmed"),
        "cost_per_outcome": cpo,
        "secondary_numerator": None if (sec_pending or sec_missing) else sec_num,
        "secondary_denominator": None if (sec_pending or sec_missing) else sec_den,
        "secondary_rate_pct": sec_rate,
        "secondary_status": "pending"
        if sec_pending
        else ("unavailable" if sec_missing or sec_den == 0 else "confirmed"),
    }


def get_ab_test_min_reported_dates(comparison_ids: list[str]) -> dict[str, str]:
    """Return {comparison_id: min(reported_on)} for comparison_ids existing in ab_tests.sqlite."""
    clean_ids = sorted({cid for cid in comparison_ids if cid})
    if not clean_ids:
        return {}
    placeholders = ",".join("?" for _ in clean_ids)
    with _connect_ro(config.DATASET_DIR / "ab_tests.sqlite") as conn:
        rows = conn.execute(
            f"SELECT comparison_id, MIN(reported_on) AS min_reported_on "
            f"FROM ab_tests WHERE comparison_id IN ({placeholders}) GROUP BY comparison_id",
            tuple(clean_ids),
        ).fetchall()
    return {r["comparison_id"]: r["min_reported_on"] for r in rows}


def get_comparisons_and_video_segments(
    case_id: str,
    ref_delivery_id: str | None = None,
    mode: RequestMode = "scored",
) -> dict[str, Any]:
    """Tool 3: Fetch cutoff-filtered ab_tests (pooled arms), video segments, and peer ref_delivery_id."""
    raw_perf = get_case_raw_performance(case_id, mode=mode)
    request = raw_perf["request"]
    as_of = request["as_of"]
    deliveries = {d["delivery_id"]: d for d in raw_perf["deliveries"]}
    delivery_ids = list(deliveries.keys())

    ab_comparisons: list[dict[str, Any]] = []
    video_segments: list[dict[str, Any]] = []

    if delivery_ids:
        placeholders = ",".join("?" for _ in delivery_ids)
        with _connect_ro(config.DATASET_DIR / "ab_tests.sqlite") as conn:
            # First find all comparison_ids touching this case's deliveries by as_of
            comp_rows = conn.execute(
                f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({placeholders}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            ).fetchall()
            comp_ids = [r["comparison_id"] for r in comp_rows]
            all_ab_rows: list[sqlite3.Row] = []
            if comp_ids:
                c_placeholders = ",".join("?" for _ in comp_ids)
                all_ab_rows = conn.execute(
                    f"SELECT * FROM ab_tests WHERE comparison_id IN ({c_placeholders}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                    (*comp_ids, as_of),
                ).fetchall()

        # Fetch any external arm deliveries if needed (still enforcing <= as_of)
        missing_dids = [
            r["delivery_id"] for r in all_ab_rows if r["delivery_id"] not in deliveries
        ]
        if missing_dids:
            for mdid in sorted(set(missing_dids)):
                rec = _fetch_direct_delivery_record(
                    mdid,
                    as_of=as_of,
                    success_event=request["success_event"],
                    secondary_metric=request["secondary_metric"],
                )
                if rec is not None:
                    matching_out = next(
                        (
                            o
                            for o in rec["outcome_reports"]
                            if o["stage"] == "outcome" and o["event"] == request["success_event"]
                        ),
                        None,
                    )
                    matching_sec = next(
                        (
                            s
                            for s in rec["secondary_reports"]
                            if s["metric"] == request["secondary_metric"]
                        ),
                        None,
                    )
                    deliveries[mdid] = {
                        "delivery_id": mdid,
                        "scope_id": rec["delivery"]["scope_id"],
                        "ad_id": rec["delivery"]["ad_id"],
                        "eligible": (
                            int(rec["scope"]["eligible"])
                            if rec["scope"] and rec["scope"].get("eligible") is not None
                            else 0
                        ),
                        "spend_usd": float(rec["delivery"]["spend_usd"]),
                        "impressions": rec["delivery"]["impressions"],
                        "clicks": rec["delivery"]["clicks"],
                        "active_outcome_report": matching_out,
                        "active_secondary_report": matching_sec,
                    }

        by_comp: dict[str, dict[str, list[sqlite3.Row]]] = {}
        for row in all_ab_rows:
            by_comp.setdefault(row["comparison_id"], {}).setdefault(
                row["arm_id"], []
            ).append(row)

        for comp_id, arms_dict in sorted(by_comp.items()):
            arms_summary: list[dict[str, Any]] = []
            for arm_id, arm_rows in sorted(arms_dict.items()):
                arm_dids = [r["delivery_id"] for r in arm_rows]
                row_by_did = {r["delivery_id"]: r for r in arm_rows}
                ad_ids_in_arm = [
                    deliveries[did]["ad_id"] for did in arm_dids if did in deliveries
                ]
                eligible_dids = [
                    did
                    for did in arm_dids
                    if deliveries.get(did, {}).get("eligible") == 1
                ]
                has_ineligible_delivery = any(
                    deliveries.get(did, {}).get("eligible") == 0 for did in arm_dids
                )
                full_assignment_method = " | ".join(
                    dict.fromkeys(r["assignment_method"] for r in arm_rows)
                )
                has_confounded_method = _is_confounded_assignment_method(full_assignment_method)
                arm_confounded = has_ineligible_delivery or has_confounded_method

                raw_agg = _aggregate_arm_deliveries(arm_dids, deliveries, as_of)
                elig_agg = _aggregate_arm_deliveries(eligible_dids, deliveries, as_of)

                delivery_details: list[dict[str, Any]] = []
                for did in arm_dids:
                    d = deliveries.get(did)
                    d_agg = _aggregate_arm_deliveries([did], deliveries, as_of)
                    delivery_details.append(
                        {
                            "delivery_id": did,
                            "scope_id": d["scope_id"] if d else None,
                            "scope_eligible": (
                                int(d["eligible"])
                                if d and d.get("eligible") is not None
                                else 0
                            )
                            if d
                            else None,
                            "ad_id": d["ad_id"] if d else None,
                            "spend_usd": d_agg["spend_usd"] if d else None,
                            "qualifying_outcomes": d_agg["qualifying_outcomes"],
                            "outcome_status": d_agg["outcome_status"],
                            "cost_per_outcome": d_agg["cost_per_outcome"],
                            "secondary_numerator": d_agg["secondary_numerator"],
                            "secondary_denominator": d_agg["secondary_denominator"],
                            "secondary_rate_pct": d_agg["secondary_rate_pct"],
                            "secondary_status": d_agg["secondary_status"],
                            "assignment_method": row_by_did[did]["assignment_method"],
                        }
                    )

                confounding_reasons: list[str] = []
                if has_ineligible_delivery:
                    confounding_reasons.append("contains scope_eligible == 0 delivery")
                if has_confounded_method:
                    confounding_reasons.append("non-reconciled or confounded assignment_method")

                arm_entry: dict[str, Any] = {
                    "arm_id": arm_id,
                    "ad_ids": sorted(set(ad_ids_in_arm)),
                    "delivery_ids": arm_dids,
                    "deliveries": delivery_details,
                    "is_multi_delivery": len(arm_dids) > 1,
                    "reported_on": max(r["reported_on"] for r in arm_rows),
                    "assignment_method": full_assignment_method,
                    "changed_element": " | ".join(
                        dict.fromkeys(r["changed_element"] for r in arm_rows)
                    ),
                    "held_fixed": " | ".join(
                        dict.fromkeys(r["held_fixed"] for r in arm_rows)
                    ),
                    "arm_confounded_or_mixed_eligibility": arm_confounded,
                    "eligible_scope_only_metrics": elig_agg,
                    "raw_mixed_dashboard_metrics": raw_agg,
                }
                if arm_confounded:
                    arm_entry["confounding_reasons"] = confounding_reasons
                    arm_entry["pooling_warning"] = (
                        "DO NOT POOL BLINDLY: This arm includes scope_eligible == 0 deliveries or "
                        "confounded/non-reconciled assignment. Never override the confirmed "
                        "eligible-scope metrics using raw_mixed_dashboard_metrics."
                    )
                    arm_entry["pooled_spend_usd"] = None
                    arm_entry["pooled_qualifying_outcomes"] = None
                    arm_entry["outcome_status"] = "confounded_do_not_pool"
                    arm_entry["pooled_cost_per_outcome"] = None
                    arm_entry["pooled_secondary_numerator"] = None
                    arm_entry["pooled_secondary_denominator"] = None
                    arm_entry["pooled_secondary_rate_pct"] = None
                    arm_entry["secondary_status"] = "confounded_do_not_pool"
                else:
                    arm_entry["pooled_spend_usd"] = raw_agg["spend_usd"]
                    arm_entry["pooled_qualifying_outcomes"] = raw_agg["qualifying_outcomes"]
                    arm_entry["outcome_status"] = raw_agg["outcome_status"]
                    arm_entry["pooled_cost_per_outcome"] = raw_agg["cost_per_outcome"]
                    arm_entry["pooled_secondary_numerator"] = raw_agg["secondary_numerator"]
                    arm_entry["pooled_secondary_denominator"] = raw_agg["secondary_denominator"]
                    arm_entry["pooled_secondary_rate_pct"] = raw_agg["secondary_rate_pct"]
                    arm_entry["secondary_status"] = raw_agg["secondary_status"]

                arms_summary.append(arm_entry)
            ab_comparisons.append({"comparison_id": comp_id, "arms": arms_summary})

        with _connect_ro(config.DATASET_DIR / "video_segment_metrics.sqlite") as conn:
            vs_rows = conn.execute(
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms, segment_end_ms",
                (*delivery_ids, as_of),
            ).fetchall()
        for r in vs_rows:
            starts = int(r["playbacks_at_start"])
            ends = int(r["playbacks_at_end"])
            clicks = int(r["cta_clicks"])
            start_s = r["segment_start_ms"] / 1000.0
            end_s = r["segment_end_ms"] / 1000.0
            d_meta = deliveries.get(r["delivery_id"], {})
            video_segments.append(
                {
                    "segment_report_id": r["segment_report_id"],
                    "delivery_id": r["delivery_id"],
                    "ad_id": d_meta.get("ad_id"),
                    "scope_id": d_meta.get("scope_id"),
                    "segment_start_ms": r["segment_start_ms"],
                    "segment_end_ms": r["segment_end_ms"],
                    "segment_start_s": start_s,
                    "segment_end_s": end_s,
                    "playbacks_at_start": starts,
                    "playbacks_at_end": ends,
                    "completion_rate_pct": round(100.0 * ends / starts, 2) if starts > 0 else None,
                    "cta_clicks": clicks,
                    "cta_clicks_per_100_starts": round(100.0 * clicks / starts, 2) if starts > 0 else None,
                    "reported_on": r["reported_on"],
                }
            )

    peer_reference = None
    if ref_delivery_id:
        peer_reference = _fetch_direct_delivery_record(
            ref_delivery_id,
            as_of=as_of,
            success_event=request["success_event"],
            secondary_metric=request["secondary_metric"],
        )

    # Also surface peer deliveries linked to peer ads under this campaign_id (<= as_of)
    peer_ad_ids = [
        a["ad_id"] for a in raw_perf["ads"] if a.get("ad_source") == "peer"
    ]
    campaign_peer_deliveries: list[dict[str, Any]] = []
    if peer_ad_ids:
        p_placeholders = ",".join("?" for _ in peer_ad_ids)
        with _connect_ro(config.DATASET_DIR / "delivery_report.sqlite") as conn:
            p_rows = conn.execute(
                f"SELECT delivery_id FROM delivery_report WHERE ad_id IN ({p_placeholders}) AND delivery_date <= ? ORDER BY delivery_id",
                (*peer_ad_ids, as_of),
            ).fetchall()
        for pr in p_rows:
            rec = _fetch_direct_delivery_record(
                pr["delivery_id"],
                as_of=as_of,
                success_event=request["success_event"],
                secondary_metric=request["secondary_metric"],
            )
            if rec is not None:
                campaign_peer_deliveries.append(rec)

    return {
        "case_id": case_id,
        "as_of": as_of,
        "ab_tests": ab_comparisons,
        "video_segment_metrics": video_segments,
        "peer_reference": peer_reference,
        "campaign_peer_deliveries": campaign_peer_deliveries,
    }


def get_case_valid_source_ids(
    case_id: str,
    mode: RequestMode = "scored",
    extra_delivery_ids: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return all DB/request source_ids valid for this case_id (with reported_on metadata)."""
    raw = get_case_raw_performance(case_id, mode=mode)
    request = raw["request"]
    as_of = request["as_of"]
    valid: dict[str, dict[str, Any]] = {
        case_id: {"table": "marketing_requests", "reported_on": as_of}
    }

    for sc in raw["eligible_scopes"] + raw["ineligible_scopes"]:
        valid[sc["scope_id"]] = {"table": "case_scopes", "reported_on": None}
    for ad in raw["ads"]:
        valid[ad["ad_id"]] = {"table": "ads", "reported_on": None}

    # Include all pre-cutoff ad_limits for this case's scopes (active, prior, future_releases)
    for lim in (
        raw["active_ad_limits"]
        + raw["prior_ad_limit_snapshots"]
        + raw["future_releases"]
    ):
        valid[lim["limit_id"]] = {"table": "ad_limits", "reported_on": lim["reported_on"]}

    delivery_ids: list[str] = []
    for d in raw["deliveries"]:
        did = d["delivery_id"]
        delivery_ids.append(did)
        valid[did] = {"table": "delivery_report", "reported_on": d["delivery_date"]}
        if d.get("active_outcome_report"):
            o = d["active_outcome_report"]
            valid[o["report_id"]] = {"table": "outcome_reports", "reported_on": o["reported_on"]}
        for o in d.get("prior_outcome_snapshots", []):
            valid[o["report_id"]] = {"table": "outcome_reports", "reported_on": o["reported_on"]}
        for o in d.get("funnel_reports", []):
            valid[o["report_id"]] = {"table": "outcome_reports", "reported_on": o["reported_on"]}
        if d.get("active_secondary_report"):
            s = d["active_secondary_report"]
            valid[s["report_id"]] = {"table": "secondary_reports", "reported_on": s["reported_on"]}
        for s in d.get("prior_secondary_snapshots", []):
            valid[s["report_id"]] = {"table": "secondary_reports", "reported_on": s["reported_on"]}
        for s in d.get("additional_secondary_reports", []):
            valid[s["report_id"]] = {"table": "secondary_reports", "reported_on": s["reported_on"]}

    comps = get_comparisons_and_video_segments(case_id, mode=mode)
    for comp in comps["ab_tests"]:
        max_rep = max(a["reported_on"] for a in comp["arms"])
        valid[comp["comparison_id"]] = {"table": "ab_tests", "reported_on": max_rep}
        for arm in comp["arms"]:
            valid[arm["arm_id"]] = {"table": "ab_tests", "reported_on": arm["reported_on"]}
            for arm_did in arm["delivery_ids"]:
                if arm_did not in valid:
                    rec = _fetch_direct_delivery_record(arm_did, as_of=as_of)
                    if rec:
                        valid[arm_did] = {
                            "table": "delivery_report",
                            "reported_on": rec["delivery"]["delivery_date"],
                        }
                        for o in rec["outcome_reports"]:
                            valid[o["report_id"]] = {
                                "table": "outcome_reports",
                                "reported_on": o["reported_on"],
                            }
                        for s in rec["secondary_reports"]:
                            valid[s["report_id"]] = {
                                "table": "secondary_reports",
                                "reported_on": s["reported_on"],
                            }

    for vs in comps["video_segment_metrics"]:
        valid[vs["segment_report_id"]] = {
            "table": "video_segment_metrics",
            "reported_on": vs["reported_on"],
        }

    for peer_rec in comps.get("campaign_peer_deliveries", []):
        pdid = peer_rec["delivery"]["delivery_id"]
        valid[pdid] = {
            "table": "delivery_report",
            "reported_on": peer_rec["delivery"]["delivery_date"],
        }
        if peer_rec["ad"]:
            valid[peer_rec["ad"]["ad_id"]] = {"table": "ads", "reported_on": None}
        if peer_rec["scope"]:
            valid[peer_rec["scope"]["scope_id"]] = {"table": "case_scopes", "reported_on": None}
        for o in peer_rec["outcome_reports"]:
            valid[o["report_id"]] = {"table": "outcome_reports", "reported_on": o["reported_on"]}
        for s in peer_rec["secondary_reports"]:
            valid[s["report_id"]] = {"table": "secondary_reports", "reported_on": s["reported_on"]}
        for ab in peer_rec["ab_tests"]:
            valid[ab["comparison_id"]] = {"table": "ab_tests", "reported_on": ab["reported_on"]}
        for vs in peer_rec["video_segment_metrics"]:
            valid[vs["segment_report_id"]] = {
                "table": "video_segment_metrics",
                "reported_on": vs["reported_on"],
            }

    for ref_did in extra_delivery_ids or []:
        rec = _fetch_direct_delivery_record(ref_did, as_of=as_of)
        if rec:
            valid[ref_did] = {
                "table": "delivery_report",
                "reported_on": rec["delivery"]["delivery_date"],
            }
            if rec["ad"]:
                valid[rec["ad"]["ad_id"]] = {"table": "ads", "reported_on": None}
            if rec["scope"]:
                valid[rec["scope"]["scope_id"]] = {"table": "case_scopes", "reported_on": None}
            for o in rec["outcome_reports"]:
                valid[o["report_id"]] = {"table": "outcome_reports", "reported_on": o["reported_on"]}
            for s in rec["secondary_reports"]:
                valid[s["report_id"]] = {"table": "secondary_reports", "reported_on": s["reported_on"]}
            for ab in rec["ab_tests"]:
                valid[ab["comparison_id"]] = {"table": "ab_tests", "reported_on": ab["reported_on"]}
            for vs in rec["video_segment_metrics"]:
                valid[vs["segment_report_id"]] = {
                    "table": "video_segment_metrics",
                    "reported_on": vs["reported_on"],
                }

    return valid
