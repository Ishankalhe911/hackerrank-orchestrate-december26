"""Standalone and online hard-gate validator for output.csv, CampaignPlan, and checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
import schemas  # noqa: E402
from tools import metrics_engine, sql_evidence  # noqa: E402

_DELIVERY_REF_RE = re.compile(r"\bdelivery_\d+\b")
_AD_LIMIT_ID_RE = re.compile(r"\bad-limit_\d+\b")


def check_checkpoint_compatibility(
    checkpoint_path: Path,
    expected_hash: str = config.PROMPT_CODE_HASH,
) -> tuple[bool, list[str]]:
    """Verify every record in a JSONL checkpoint matches expected PROMPT_CODE_HASH."""
    if not checkpoint_path.exists():
        return True, []
    mismatches: list[str] = []
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                mismatches.append(f"Line {line_no}: invalid JSON ({exc})")
                continue
            found = rec.get("prompt_code_hash")
            if found != expected_hash:
                cid = rec.get("case_id", "<unknown>")
                mismatches.append(
                    f"Line {line_no} ({cid}): prompt_code_hash={found!r} != expected={expected_hash!r}"
                )
    return (len(mismatches) == 0), mismatches


def validate_plan_against_case(
    plan: schemas.CampaignPlan,
    mode: sql_evidence.RequestMode = "scored",
    extra_delivery_ids: list[str] | None = None,
) -> list[str]:
    """Run all deterministic hard-gate checks for one CampaignPlan against SQLite evidence."""
    errors: list[str] = []
    perf = metrics_engine.get_performance_and_limits(plan.case_id, mode=mode)
    raw = sql_evidence.get_case_raw_performance(plan.case_id, mode=mode)
    request = raw["request"]
    as_of = request["as_of"]
    budget_int = int(round(float(request["budget_usd"])))

    # 1. Integer budget conservation (rollout allocations only)
    alloc_sum = sum(a.allocation_usd for a in plan.allocations_json)
    if alloc_sum + plan.unallocated_budget_usd != budget_int:
        errors.append(
            f"Budget conservation failed: allocations({alloc_sum}) + unallocated({plan.unallocated_budget_usd}) != budget({budget_int})."
        )

    eligible_scopes = {s["scope_id"]: s for s in raw["eligible_scopes"]}
    ads_map = {a["ad_id"]: a for a in raw["ads"]}
    active_limits = raw["active_limits_map"]
    metric_by_pair = {
        (m["scope"]["scope_id"], m["ad_variant_id"]): m
        for m in perf["eligible_decision_metrics"]
    }

    # 2. Validate decision_metrics_json eligibility & completeness
    seen_dm_pairs: set[tuple[str, str]] = set()
    dm_by_pair: dict[tuple[str, str], schemas.DecisionMetricItem] = {}
    for dm in plan.decision_metrics_json:
        sid = dm.scope.scope_id
        aid = dm.ad_variant_id
        pair = (sid, aid)
        if sid not in eligible_scopes:
            errors.append(
                f"decision_metrics_json contains ineligible/unknown scope {sid!r} for {aid!r}."
            )
            continue
        if pair in seen_dm_pairs:
            errors.append(f"decision_metrics_json has duplicate entry for ({aid}, {sid}).")
        seen_dm_pairs.add(pair)
        dm_by_pair[pair] = dm

        if dm.primary.name != request["objective"]:
            errors.append(
                f"decision_metrics_json ({aid}, {sid}) primary.name={dm.primary.name!r} != {request['objective']!r}."
            )
        if dm.secondary.operator != request["secondary_operator"] or float(
            dm.secondary.limit
        ) != float(request["secondary_limit_pct"]):
            errors.append(
                f"decision_metrics_json ({aid}, {sid}) secondary operator/limit mismatch."
            )

    missing_eligible_pairs = set(metric_by_pair.keys()) - seen_dm_pairs
    if missing_eligible_pairs:
        errors.append(
            f"decision_metrics_json missing eligible delivered pairs: {sorted(missing_eligible_pairs)}"
        )

    # 3. Validate allocations_json eligibility, ad_source, caps, and status/limit compliance
    scope_totals: dict[str, int] = defaultdict(int)
    pair_totals: dict[tuple[str, str], int] = defaultdict(int)
    prior_auth_phrase = "latest published snapshot" in request["question"].lower()

    for alloc in plan.allocations_json:
        sid = alloc.scope.scope_id
        aid = alloc.ad_variant_id
        pair = (sid, aid)
        scope_totals[sid] += alloc.allocation_usd
        pair_totals[pair] += alloc.allocation_usd

        if sid not in eligible_scopes:
            errors.append(f"Allocation uses ineligible or unknown scope {sid!r}.")
        ad_info = ads_map.get(aid)
        if ad_info is None:
            errors.append(f"Allocation uses unknown ad_variant_id {aid!r}.")
        elif ad_info.get("ad_source") != "campaign":
            errors.append(
                f"Allocation funds non-campaign (ad_source={ad_info.get('ad_source')!r}) ad {aid!r}."
            )

        dm_item = dm_by_pair.get(pair)
        eng_item = metric_by_pair.get(pair)
        allows_prose_net_value = (
            request["objective"] == "net_value" and request["outcome_value_usd"] is None
        )

        if dm_item is not None:
            if dm_item.primary.status not in ("confirmed", "projected"):
                errors.append(
                    f"Allocation funds ({aid}, {sid}) with primary.status={dm_item.primary.status!r}."
                )
            elif dm_item.primary.status == "projected":
                eng_p_status = eng_item["primary"]["status"] if eng_item else None
                if eng_p_status != "confirmed" and not allows_prose_net_value:
                    errors.append(
                        f"Allocation funds ({aid}, {sid}) with primary.status='projected' without confirmed/prose backing (SQLite status={eng_p_status!r})."
                    )
            if (
                eng_item is not None
                and eng_item["primary"]["status"] == "pending"
                and not allows_prose_net_value
            ):
                errors.append(
                    f"Allocation funds ({aid}, {sid}) whose SQLite outcome is pending at as_of."
                )

            is_valid_partial_window = (
                dm_item.secondary.status == "partial_window"
                and dm_item.secondary.worst_case_rate is not None
                and dm_item.secondary.meets_limit is True
            )

            if dm_item.secondary.status not in ("confirmed", "projected") and not is_valid_partial_window:
                # Allow only if explicit prior-snapshot prose authorization exists
                has_valid_prior = False
                if prior_auth_phrase and eng_item:
                    for snap in eng_item.get("prior_secondary_snapshots", []):
                        _, ok = metrics_engine.check_secondary_limit(
                            snap.get("numerator"),
                            snap.get("denominator"),
                            request["secondary_operator"],
                            request["secondary_limit_pct"],
                        )
                        if ok is True:
                            has_valid_prior = True
                            break
                if not has_valid_prior:
                    errors.append(
                        f"Allocation funds ({aid}, {sid}) with secondary.status={dm_item.secondary.status!r}."
                    )
            elif dm_item.secondary.meets_limit is not True:
                errors.append(
                    f"Allocation funds ({aid}, {sid}) with secondary.meets_limit={dm_item.secondary.meets_limit!r}."
                )
            elif (
                eng_item is not None
                and eng_item["secondary"]["status"] == "pending"
                and not is_valid_partial_window
                and not prior_auth_phrase
            ):
                errors.append(
                    f"Allocation funds ({aid}, {sid}) whose SQLite secondary metric is pending at as_of."
                )
        elif eng_item is not None:
            if eng_item["primary"]["status"] not in ("confirmed", "projected"):
                errors.append(
                    f"Allocation funds ({aid}, {sid}) whose engine primary status is {eng_item['primary']['status']!r}."
                )
            if eng_item["secondary"]["meets_limit"] is not True:
                errors.append(
                    f"Allocation funds ({aid}, {sid}) failing secondary limit in SQLite records."
                )

    for sid, total in scope_totals.items():
        sc = eligible_scopes.get(sid)
        if sc is None:
            continue
        cap = sc["max_spend_usd"]
        if cap is not None:
            if float(cap) <= 0.0:
                errors.append(f"Scope {sid!r} has cap {cap}; cannot allocate ${total}.")
            elif total > float(cap) + 1e-9:
                errors.append(f"Scope {sid!r} allocation ${total} exceeds scope cap ${cap}.")

    for (sid, aid), total in pair_totals.items():
        lim = active_limits.get((sid, aid))
        if lim is not None:
            cap = lim["max_spend_usd"]
            if cap is not None:
                if float(cap) <= 0.0:
                    errors.append(
                        f"Ad ({aid}, {sid}) has active cap {cap} ({lim['limit_id']}); cannot allocate ${total}."
                    )
                elif total > float(cap) + 1e-9:
                    errors.append(
                        f"Ad ({aid}, {sid}) allocation ${total} exceeds active cap ${cap} ({lim['limit_id']})."
                    )

    # 4. Validate evidence_refs_json DB existence, case ownership, and cutoff
    mentioned_deliveries = _DELIVERY_REF_RE.findall(request["question"])
    combined_extras = list(dict.fromkeys([*(extra_delivery_ids or []), *mentioned_deliveries]))
    valid_sources = sql_evidence.get_case_valid_source_ids(
        plan.case_id, mode=mode, extra_delivery_ids=combined_extras
    )
    for ref in plan.evidence_refs_json:
        meta = valid_sources.get(ref.source_id)
        if meta is None:
            errors.append(
                f"evidence_refs_json cites unknown, foreign, or post-cutoff source_id {ref.source_id!r}."
            )
            continue
        rep_on = meta.get("reported_on")
        if rep_on is not None and rep_on > as_of:
            errors.append(
                f"evidence_refs_json cites post-cutoff source_id {ref.source_id!r} (reported_on={rep_on} > as_of={as_of})."
            )

    # 5. Validate analyzed comparisons_json IDs exist in ab_tests.sqlite with min(reported_on) <= as_of
    analyzed_comp_ids = [
        comp.comparison_id
        for comp in plan.comparisons_json
        if comp.status == "analyzed" and comp.comparison_id
    ]
    if analyzed_comp_ids:
        ab_min_dates = sql_evidence.get_ab_test_min_reported_dates(analyzed_comp_ids)
        for comp in plan.comparisons_json:
            if comp.status != "analyzed":
                continue
            cid_ref = comp.comparison_id
            if not cid_ref or cid_ref not in ab_min_dates:
                errors.append(
                    f"comparisons_json analyzed comparison_id {cid_ref!r} does not exist in ab_tests.sqlite."
                )
            elif ab_min_dates[cid_ref] > as_of:
                errors.append(
                    f"comparisons_json analyzed comparison_id {cid_ref!r} is post-cutoff "
                    f"(min reported_on={ab_min_dates[cid_ref]} > as_of={as_of})."
                )

    return errors


def validate_csv(
    csv_path: Path,
    mode: sql_evidence.RequestMode = "scored",
) -> tuple[bool, list[str]]:
    """Validate an entire output CSV against formatting, schema, and deterministic hard gates."""
    errors: list[str] = []
    if not csv_path.exists():
        return False, [f"CSV file does not exist: {csv_path}"]

    raw_bytes = csv_path.read_bytes()
    if b"\r\n" in raw_bytes:
        errors.append("CSV contains CRLF (\\r\\n) line endings; LF (\\n) required.")
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return False, [f"CSV is not valid UTF-8: {exc}"]

    requests = sql_evidence.load_requests(mode=mode)
    expected_ids = set(requests.keys())

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != schemas.CSV_COLUMNS:
            errors.append(
                f"CSV header mismatch: got {reader.fieldnames!r}, expected {schemas.CSV_COLUMNS!r}."
            )
            return False, errors

        seen_ids: list[str] = []
        json_cols = (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        )
        for row_idx, row in enumerate(reader, start=1):
            cid = row.get("case_id", "")
            seen_ids.append(cid)
            if cid not in expected_ids:
                errors.append(f"Row {row_idx}: case_id {cid!r} not in {mode} requests CSV.")
                continue

            parsed_payload: dict[str, Any] = {"case_id": cid}
            row_bad_json = False
            for col in json_cols:
                cell = row.get(col, "")
                if "\n" in cell or "\r" in cell:
                    errors.append(f"{cid} ({col}): JSON cell is not single-line.")
                    row_bad_json = True
                    continue
                try:
                    val = json.loads(cell)
                except json.JSONDecodeError as exc:
                    errors.append(f"{cid} ({col}): invalid JSON ({exc}).")
                    row_bad_json = True
                    continue
                if not isinstance(val, list):
                    errors.append(f"{cid} ({col}): JSON cell must be an array.")
                    row_bad_json = True
                    continue
                # Verify compact formatting (no needless whitespace around delimiters)
                compact = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
                if cell != compact:
                    # Allow semantically equivalent compact JSON only if single-line? Enforce strict compact!
                    errors.append(f"{cid} ({col}): JSON cell is not compact single-line format.")
                parsed_payload[col] = val

            try:
                parsed_payload["unallocated_budget_usd"] = int(row["unallocated_budget_usd"])
            except (TypeError, ValueError):
                errors.append(
                    f"{cid}: unallocated_budget_usd={row.get('unallocated_budget_usd')!r} is not an integer."
                )
                row_bad_json = True

            parsed_payload["rationale"] = row.get("rationale", "")
            if row_bad_json:
                continue

            try:
                plan = schemas.CampaignPlan(**parsed_payload)
            except Exception as exc:
                errors.append(f"{cid}: Pydantic schema error: {exc}")
                continue

            case_errors = validate_plan_against_case(plan, mode=mode)
            for err in case_errors:
                errors.append(f"{cid}: {err}")

    seen_set = set(seen_ids)
    if len(seen_ids) != len(seen_set):
        errors.append(f"Duplicate case_id rows detected (rows={len(seen_ids)}, unique={len(seen_set)}).")
    missing = sorted(expected_ids - seen_set)
    extra = sorted(seen_set - expected_ids)
    if missing:
        errors.append(f"Missing {len(missing)} case_ids from CSV: {missing[:10]}")
    if extra:
        errors.append(f"Unexpected {len(extra)} case_ids in CSV: {extra[:10]}")

    return (len(errors) == 0), errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate generated campaign plans CSV.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=config.OUTPUT_CSV,
        help="Path to CSV to validate (default: repo-root output.csv).",
    )
    parser.add_argument(
        "--mode",
        choices=("scored", "samples"),
        default="scored",
        help="Request dataset mode to validate against.",
    )
    args = parser.parse_args()
    ok, errs = validate_csv(args.csv, mode=args.mode)
    if ok:
        print(f"VALIDATION PASSED: {args.csv} ({args.mode})")
        return 0
    print(f"VALIDATION FAILED ({len(errs)} error(s)) for {args.csv}:")
    for err in errs[:50]:
        print(f"  - {err}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
