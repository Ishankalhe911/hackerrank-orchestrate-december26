"""Deterministic metric pooling, exact limit checks, greedy spillover baseline, and math helpers."""

from __future__ import annotations

import math
from datetime import date, timedelta
from fractions import Fraction
from typing import Any

from tools import sql_evidence


def check_secondary_limit(
    numerator: int | None,
    denominator: int | None,
    operator: str,
    limit: float | int,
) -> tuple[float | None, bool | None]:
    """Compute display rate (2 decimals) and exact fraction threshold evaluation."""
    if numerator is None or denominator is None or denominator <= 0:
        return None, None
    display_rate = round(100.0 * numerator / denominator, 2)
    exact_rate = Fraction(numerator * 100, denominator)
    exact_limit = Fraction(str(limit))
    if operator == "<=":
        meets = exact_rate <= exact_limit
    elif operator == ">=":
        meets = exact_rate >= exact_limit
    elif operator == "<":
        meets = exact_rate < exact_limit
    elif operator == ">":
        meets = exact_rate > exact_limit
    elif operator == "==":
        meets = exact_rate == exact_limit
    else:
        raise ValueError(f"Unsupported secondary operator: {operator!r}")
    return display_rate, meets


def compute_net_value_from_unit_value(
    qualifying_outcomes: int,
    spend_usd: float,
    unit_contribution_usd: float,
    incentive_cost_usd: float = 0.0,
) -> dict[str, float]:
    """Compute observed net_value and net_value per ad dollar."""
    effective_unit = float(unit_contribution_usd) - float(incentive_cost_usd)
    net_val = float(qualifying_outcomes) * effective_unit - float(spend_usd)
    net_per_dollar = (net_val / float(spend_usd)) if spend_usd > 0 else 0.0
    return {
        "net_value_usd": round(net_val, 2),
        "unrounded_net_value_usd": net_val,
        "net_value_per_spend": net_per_dollar,
    }


def project_indivisible_block(
    quoted_budget_usd: float,
    historical_spend_usd: float,
    historical_outcomes: int,
) -> dict[str, Any]:
    """Project whole outcomes for an indivisible full-block booking (floor rounding)."""
    if historical_spend_usd <= 0:
        raise ValueError("historical_spend_usd must be positive.")
    raw_projected = (float(quoted_budget_usd) / float(historical_spend_usd)) * float(
        historical_outcomes
    )
    projected_outcomes = math.floor(raw_projected + 1e-12)
    return {
        "quoted_budget_usd": quoted_budget_usd,
        "raw_projected_outcomes": raw_projected,
        "projected_outcomes": projected_outcomes,
    }


def project_net_value_reservation(
    reservation_price_usd: float,
    historical_spend_usd: float,
    historical_outcomes: int,
    signed_contribution_usd: float,
    incentive_cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Project whole outcomes and net value for a full-budget reservation option."""
    proj = project_indivisible_block(
        quoted_budget_usd=reservation_price_usd,
        historical_spend_usd=historical_spend_usd,
        historical_outcomes=historical_outcomes,
    )
    outcomes = proj["projected_outcomes"]
    net_unit = float(signed_contribution_usd) - float(incentive_cost_usd)
    net_val = float(outcomes) * net_unit - float(reservation_price_usd)
    return {
        "reservation_price_usd": reservation_price_usd,
        "projected_outcomes": outcomes,
        "net_unit_contribution_usd": round(net_unit, 4),
        "projected_net_value_usd": round(net_val, 2),
        "positive_net_value": net_val > 0,
    }


def compute_uncertainty_bounds(
    adjudicated_failures: int,
    adjudicated_count: int,
    total_cohort: int,
    operator: str,
    limit_pct: float | int,
) -> dict[str, Any]:
    """Compute best-case, worst-case, and tolerable additional failures for open cohorts."""
    if total_cohort <= 0 or adjudicated_count < 0 or adjudicated_count > total_cohort:
        raise ValueError("Invalid cohort counts for uncertainty bounds.")
    unresolved = total_cohort - adjudicated_count
    best_rate, best_meets = check_secondary_limit(
        adjudicated_failures, total_cohort, operator, limit_pct
    )
    worst_failures = adjudicated_failures + unresolved
    worst_rate, worst_meets = check_secondary_limit(
        worst_failures, total_cohort, operator, limit_pct
    )
    max_tolerable_total = math.floor(
        float(Fraction(str(limit_pct)) * Fraction(total_cohort, 100))
    )
    max_additional = max(0, max_tolerable_total - adjudicated_failures)
    return {
        "total_cohort": total_cohort,
        "adjudicated_count": adjudicated_count,
        "unresolved_count": unresolved,
        "adjudicated_failures": adjudicated_failures,
        "best_case_rate": best_rate,
        "best_case_meets_limit": best_meets,
        "worst_case_rate": worst_rate,
        "worst_case_meets_limit": worst_meets,
        "max_additional_failures_tolerable": max_additional,
    }


def compute_day_zero_deadline(
    start_date_iso: str,
    recipients_per_arm: int,
    assigned_per_day: int,
    review_days: int,
    target_deadline_iso: str,
) -> dict[str, Any]:
    """Compute day-zero experiment settlement date: start + ceil(N/rate) + review_days."""
    if assigned_per_day <= 0:
        raise ValueError("assigned_per_day must be positive.")
    start_dt = date.fromisoformat(start_date_iso)
    target_dt = date.fromisoformat(target_deadline_iso)
    delivery_days = math.ceil(recipients_per_arm / assigned_per_day)
    result_dt = start_dt + timedelta(days=delivery_days + int(review_days))
    return {
        "start_date": start_date_iso,
        "delivery_days": delivery_days,
        "review_days": int(review_days),
        "result_date": result_dt.isoformat(),
        "target_deadline": target_deadline_iso,
        "fits_deadline": result_dt <= target_dt,
    }


def _aggregate_group_metrics(
    deliveries: list[dict[str, Any]],
    request: dict[str, Any],
    scope_info: dict[str, Any],
    ad_limit_row: dict[str, Any] | None,
    future_releases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pool multi-delivery rows sharing (scope_id, ad_id) and compute primary/secondary metrics."""
    as_of = request["as_of"]
    deadline = request["decision_deadline"]
    objective = request["objective"]
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = request["secondary_limit_pct"]
    outcome_value_usd = request["outcome_value_usd"]

    ad_id = deliveries[0]["ad_id"]
    scope_id = deliveries[0]["scope_id"]
    ad_source = deliveries[0].get("ad_source", "campaign")

    total_spend = sum(float(d["spend_usd"]) for d in deliveries)
    delivery_ids = [d["delivery_id"] for d in deliveries]
    source_ids: list[str] = [scope_id, ad_id, *delivery_ids]

    # Outcome pooling across deliveries in (scope_id, ad_id)
    out_reports = [d["active_outcome_report"] for d in deliveries]
    prior_outcome_snapshots = [
        snap for d in deliveries for snap in d.get("prior_outcome_snapshots", [])
    ]
    funnel_reports = [rep for d in deliveries for rep in d.get("funnel_reports", [])]

    for rep in out_reports:
        if rep is not None:
            source_ids.append(rep["report_id"])

    if any(rep is None for rep in out_reports):
        # If at least one report exists and is pending, treat group as pending; else unavailable
        has_pending = any(
            rep is not None
            and (rep["count"] is None or (rep["settles_on"] and rep["settles_on"] > as_of))
            for rep in out_reports
        )
        out_status = "pending" if has_pending else "unavailable"
        qualifying_outcomes: int | None = None
    elif any(
        rep["count"] is None or (rep["settles_on"] and rep["settles_on"] > as_of)
        for rep in out_reports
    ):
        out_status = "pending"
        qualifying_outcomes = None
    else:
        out_status = "confirmed"
        qualifying_outcomes = sum(int(rep["count"]) for rep in out_reports)

    # Secondary pooling across deliveries in (scope_id, ad_id)
    sec_reports = [d["active_secondary_report"] for d in deliveries]
    prior_secondary_snapshots = [
        snap for d in deliveries for snap in d.get("prior_secondary_snapshots", [])
    ]
    additional_secondary_reports = [
        rep for d in deliveries for rep in d.get("additional_secondary_reports", [])
    ]
    for rep in sec_reports:
        if rep is not None:
            source_ids.append(rep["report_id"])

    sec_num: int | None = None
    sec_den: int | None = None
    if any(rep is None for rep in sec_reports):
        has_pending_sec = any(
            rep is not None
            and (
                rep["numerator"] is None
                or (rep["settles_on"] and rep["settles_on"] > as_of)
            )
            for rep in sec_reports
        )
        sec_status = "pending" if has_pending_sec else "unavailable"
        sec_value: float | None = None
        meets_limit: bool | None = None
    elif any(
        rep["numerator"] is None or (rep["settles_on"] and rep["settles_on"] > as_of)
        for rep in sec_reports
    ):
        sec_status = "pending"
        sec_value = None
        meets_limit = None
        # Preserve denominator if all denominators are present
        if all(rep["denominator"] is not None for rep in sec_reports):
            sec_den = sum(int(rep["denominator"]) for rep in sec_reports)
    else:
        sec_num = sum(int(rep["numerator"]) for rep in sec_reports)
        sec_den = sum(int(rep["denominator"]) for rep in sec_reports)
        if sec_den == 0:
            sec_status = "unavailable"
            sec_value = None
            meets_limit = None
        else:
            sec_status = "confirmed"
            sec_value, meets_limit = check_secondary_limit(
                sec_num, sec_den, sec_op, sec_limit
            )

    # Primary metric calculation
    primary_unit = "count" if objective == "max_confirmed_outcomes" else "USD"
    primary_value: float | int | None = None
    primary_status = out_status
    unrounded_sort_metric: float | None = None

    if out_status == "confirmed" and qualifying_outcomes is not None:
        if objective == "cost_per_outcome":
            if qualifying_outcomes > 0:
                unrounded_sort_metric = total_spend / qualifying_outcomes
                primary_value = round(unrounded_sort_metric, 2)
                primary_status = "confirmed"
            else:
                primary_value = None
                primary_status = "unavailable"
        elif objective == "max_confirmed_outcomes":
            primary_value = int(qualifying_outcomes)
            primary_status = "confirmed"
            unrounded_sort_metric = (
                (qualifying_outcomes / total_spend) if total_spend > 0 else 0.0
            )
        elif objective == "net_value":
            if outcome_value_usd is not None:
                nv = compute_net_value_from_unit_value(
                    qualifying_outcomes, total_spend, outcome_value_usd
                )
                primary_value = nv["net_value_usd"]
                primary_status = "confirmed"
                unrounded_sort_metric = nv["net_value_per_spend"]
            else:
                primary_value = None
                primary_status = "unavailable"

    scope_cap = scope_info["max_spend_usd"]
    ad_cap = ad_limit_row["max_spend_usd"] if ad_limit_row is not None else None
    if ad_limit_row is not None:
        source_ids.append(ad_limit_row["limit_id"])

    # Soft diagnostic flags
    flags: list[str] = []
    if meets_limit is False:
        flags.append("EXCEEDS_LIMIT")
    if primary_status == "pending" or sec_status == "pending":
        flags.append("PENDING_WINDOW")
    if out_status == "confirmed" and qualifying_outcomes == 0:
        flags.append("ZERO_OUTCOMES")
    if out_status == "confirmed" and qualifying_outcomes is not None and qualifying_outcomes < 10:
        flags.append("LOW_SAMPLE")
    if (scope_cap is not None and float(scope_cap) == 0.0) or (
        ad_cap is not None and float(ad_cap) == 0.0
    ):
        flags.append("CAP_ZERO")
    if objective == "net_value" and outcome_value_usd is None:
        flags.append("PROSE_CONTRIBUTION_OR_PROJECTION")

    matching_future = [
        fr
        for fr in future_releases
        if fr["scope_id"] == scope_id and fr["ad_id"] == ad_id
    ]
    if any(fr["effective_on"] > deadline for fr in matching_future):
        flags.append("FUTURE_RELEASE_AFTER_DEADLINE")

    return {
        "ad_variant_id": ad_id,
        "scope": {"scope_id": scope_id},
        "ad_source": ad_source,
        "delivery_ids": delivery_ids,
        "delivery_count": len(deliveries),
        "spend_usd": round(total_spend, 2),
        "qualifying_outcomes": qualifying_outcomes,
        "primary": {
            "name": objective,
            "value": primary_value,
            "unit": primary_unit,
            "status": primary_status,
        },
        "secondary": {
            "name": sec_metric,
            "value": sec_value,
            "unit": "percent",
            "status": sec_status,
            "operator": sec_op,
            "limit": sec_limit,
            "meets_limit": meets_limit,
            "numerator": sec_num,
            "denominator": sec_den,
        },
        "caps": {
            "scope_max_spend_usd": scope_cap,
            "scope_cap_type": scope_info["scope_cap_type"],
            "ad_max_spend_usd": ad_cap,
            "ad_cap_type": "unbounded"
            if ad_cap is None
            else ("zero" if float(ad_cap) == 0.0 else "capped"),
            "ad_limit_id": ad_limit_row["limit_id"] if ad_limit_row else None,
            "ad_limit_reason": ad_limit_row["reason"] if ad_limit_row else None,
            "remaining_capacity": ad_limit_row["remaining_capacity"] if ad_limit_row else None,
        },
        "flags": flags,
        "prior_outcome_snapshots": prior_outcome_snapshots,
        "prior_secondary_snapshots": prior_secondary_snapshots,
        "additional_secondary_reports": additional_secondary_reports,
        "funnel_reports": funnel_reports,
        "source_ids": list(dict.fromkeys(source_ids)),
        "_sort_metric": unrounded_sort_metric,
    }


def compute_greedy_baseline(
    eligible_metrics: list[dict[str, Any]],
    request: dict[str, Any],
    eligible_scopes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute deterministic ranked spillover allocations across eligible confirmed options."""
    objective = request["objective"]
    rem_budget = int(round(float(request["budget_usd"])))

    rem_scope_caps: dict[str, float] = {
        sc["scope_id"]: (
            float("inf") if sc["max_spend_usd"] is None else float(sc["max_spend_usd"])
        )
        for sc in eligible_scopes
    }

    candidates: list[dict[str, Any]] = []
    for row in eligible_metrics:
        if row["ad_source"] != "campaign":
            continue
        if row["primary"]["status"] != "confirmed" or row["primary"]["value"] is None:
            continue
        if row["secondary"]["status"] != "confirmed" or row["secondary"]["meets_limit"] is not True:
            continue
        scope_cap = row["caps"]["scope_max_spend_usd"]
        ad_cap = row["caps"]["ad_max_spend_usd"]
        if scope_cap is not None and float(scope_cap) <= 0.0:
            continue
        if ad_cap is not None and float(ad_cap) <= 0.0:
            continue
        if objective == "cost_per_outcome" and (row["qualifying_outcomes"] or 0) <= 0:
            continue
        if objective == "net_value" and float(row["primary"]["value"]) <= 0.0:
            continue
        if row["_sort_metric"] is None:
            continue
        candidates.append(row)

    if objective == "cost_per_outcome":
        candidates.sort(
            key=lambda r: (
                float(r["_sort_metric"]),
                r["ad_variant_id"],
                r["scope"]["scope_id"],
            )
        )
    else:
        candidates.sort(
            key=lambda r: (
                -float(r["_sort_metric"]),
                r["ad_variant_id"],
                r["scope"]["scope_id"],
            )
        )

    allocations: list[dict[str, Any]] = []
    for cand in candidates:
        if rem_budget <= 0:
            break
        sid = cand["scope"]["scope_id"]
        aid = cand["ad_variant_id"]
        s_rem = rem_scope_caps.get(sid, 0.0)
        a_cap = cand["caps"]["ad_max_spend_usd"]
        a_rem = float("inf") if a_cap is None else float(a_cap)
        alloc = int(math.floor(min(float(rem_budget), s_rem, a_rem) + 1e-12))
        if alloc <= 0:
            continue
        allocations.append(
            {
                "ad_variant_id": aid,
                "scope": {"scope_id": sid},
                "allocation_usd": alloc,
            }
        )
        rem_budget -= alloc
        rem_scope_caps[sid] = s_rem - alloc

    return {
        "allocations": allocations,
        "unallocated_budget_usd": rem_budget,
    }


def get_performance_and_limits(
    case_id: str,
    mode: sql_evidence.RequestMode = "scored",
) -> dict[str, Any]:
    """Tool 2: Return pooled eligible metrics, baseline allocation, and read-only diagnostics."""
    raw = sql_evidence.get_case_raw_performance(case_id, mode=mode)
    request = raw["request"]
    active_limits_map = raw["active_limits_map"]
    future_releases = raw["future_releases"]

    eligible_scopes_map = {s["scope_id"]: s for s in raw["eligible_scopes"]}
    ineligible_scopes_map = {s["scope_id"]: s for s in raw["ineligible_scopes"]}

    eligible_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    ineligible_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for d in raw["deliveries"]:
        key = (d["scope_id"], d["ad_id"])
        if d["eligible"] == 1:
            eligible_groups.setdefault(key, []).append(d)
        else:
            ineligible_groups.setdefault(key, []).append(d)

    decision_metrics_internal: list[dict[str, Any]] = []
    for (scope_id, _ad_id), group_deliveries in sorted(eligible_groups.items()):
        decision_metrics_internal.append(
            _aggregate_group_metrics(
                deliveries=group_deliveries,
                request=request,
                scope_info=eligible_scopes_map[scope_id],
                ad_limit_row=active_limits_map.get((scope_id, _ad_id)),
                future_releases=future_releases,
            )
        )

    baseline = compute_greedy_baseline(
        eligible_metrics=decision_metrics_internal,
        request=request,
        eligible_scopes=raw["eligible_scopes"],
    )

    ineligible_diagnostics: list[dict[str, Any]] = []
    for (scope_id, _ad_id), group_deliveries in sorted(ineligible_groups.items()):
        sc = ineligible_scopes_map[scope_id]
        agg = _aggregate_group_metrics(
            deliveries=group_deliveries,
            request=request,
            scope_info=sc,
            ad_limit_row=active_limits_map.get((scope_id, _ad_id)),
            future_releases=future_releases,
        )
        agg.pop("_sort_metric", None)
        agg["scope_dimensions"] = {
            "country": sc["country"],
            "region": sc["region"],
            "audience": sc["audience"],
            "platform": sc["platform"],
            "channel": sc["channel"],
            "device": sc["device"],
            "os": sc["os"],
            "language": sc["language"],
            "age_band": sc["age_band"],
        }
        ineligible_diagnostics.append(agg)

    eligible_rows_clean = [
        {k: v for k, v in row.items() if k != "_sort_metric"}
        for row in decision_metrics_internal
    ]

    return {
        "case_id": case_id,
        "as_of": request["as_of"],
        "decision_deadline": request["decision_deadline"],
        "budget_usd": int(round(float(request["budget_usd"]))),
        "objective": request["objective"],
        "eligible_decision_metrics": eligible_rows_clean,
        "deterministic_greedy_baseline": baseline,
        "future_releases": future_releases,
        "ineligible_scope_diagnostics": ineligible_diagnostics,
    }


def compute_test_feasibility(
    *,
    estimated_cost_usd: float | int,
    available_for_test_usd: float | int,
    start_date_iso: str | None = None,
    recipients_per_arm: int | None = None,
    assigned_per_day: int | None = None,
    review_days: int | None = None,
    target_deadline_iso: str | None = None,
) -> dict[str, Any]:
    """Deterministically verify proposed test budget fit and optional day-zero deadline fit."""
    est = float(estimated_cost_usd)
    avail = float(available_for_test_usd)
    out: dict[str, Any] = {
        "estimated_cost_usd": int(est) if est.is_integer() else round(est, 2),
        "available_for_test_usd": int(avail) if avail.is_integer() else round(avail, 2),
        "fits_budget": est <= avail + 1e-9,
        "remaining_after_test_usd": round(avail - est, 2),
    }
    if all(
        v is not None
        for v in (
            start_date_iso,
            recipients_per_arm,
            assigned_per_day,
            review_days,
            target_deadline_iso,
        )
    ):
        timing = compute_day_zero_deadline(
            start_date_iso=str(start_date_iso),
            recipients_per_arm=int(recipients_per_arm),  # type: ignore[arg-type]
            assigned_per_day=int(assigned_per_day),  # type: ignore[arg-type]
            review_days=int(review_days),  # type: ignore[arg-type]
            target_deadline_iso=str(target_deadline_iso),
        )
        out.update(timing)
    return out


def recompute_case_plan_metrics(
    case_id: str,
    *,
    mode: sql_evidence.RequestMode = "scored",
    excluded_pairs: list[dict[str, str]] | None = None,
    forced_scope_caps: dict[str, float] | None = None,
    forced_ad_caps: dict[str, float] | None = None,
    shared_ad_caps: list[dict[str, Any]] | None = None,
    min_confirmed_outcomes: int | None = None,
    custom_unit_values_usd: dict[str, float] | None = None,
    indivisible_blocks: list[dict[str, Any]] | None = None,
    reservation_options: list[dict[str, Any]] | None = None,
    use_prior_snapshot_for_pairs: list[dict[str, str]] | None = None,
    uncertainty_overrides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Recompute eligible metrics and deterministic allocation with prose-driven overrides."""
    raw = sql_evidence.get_case_raw_performance(case_id, mode=mode)
    request = raw["request"]
    active_limits_map = raw["active_limits_map"]
    future_releases = raw["future_releases"]
    eligible_scopes = [dict(s) for s in raw["eligible_scopes"]]
    eligible_scopes_map = {s["scope_id"]: s for s in eligible_scopes}

    if forced_scope_caps:
        for sid, cap_val in forced_scope_caps.items():
            if sid in eligible_scopes_map:
                eligible_scopes_map[sid]["max_spend_usd"] = float(cap_val)
                eligible_scopes_map[sid]["scope_cap_type"] = (
                    "zero" if float(cap_val) == 0.0 else "capped"
                )

    eligible_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in raw["deliveries"]:
        if d["eligible"] == 1:
            eligible_groups.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    excluded_set = {
        (item["scope_id"], item["ad_id"])
        for item in (excluded_pairs or [])
        if item.get("scope_id") and item.get("ad_id")
    }
    prior_override_set = {
        (item["scope_id"], item["ad_id"])
        for item in (use_prior_snapshot_for_pairs or [])
        if item.get("scope_id") and item.get("ad_id")
    }
    unc_map = {
        (item["scope_id"], item["ad_id"]): item
        for item in (uncertainty_overrides or [])
        if item.get("scope_id") and item.get("ad_id")
    }
    indiv_map = {
        (item["scope_id"], item["ad_id"]): item
        for item in (indivisible_blocks or [])
        if item.get("scope_id") and item.get("ad_id")
    }
    res_map = {
        (item["scope_id"], item["ad_id"]): item
        for item in (reservation_options or [])
        if item.get("scope_id") and item.get("ad_id")
    }

    decision_metrics_internal: list[dict[str, Any]] = []
    for (scope_id, ad_id), group_deliveries in sorted(eligible_groups.items()):
        agg = _aggregate_group_metrics(
            deliveries=group_deliveries,
            request=request,
            scope_info=eligible_scopes_map[scope_id],
            ad_limit_row=active_limits_map.get((scope_id, ad_id)),
            future_releases=future_releases,
        )

        # Apply prior secondary snapshot override when explicitly authorized by prose
        if (scope_id, ad_id) in prior_override_set and agg["secondary"]["status"] == "pending":
            priors = agg.get("prior_secondary_snapshots", [])
            if priors:
                ordered_priors = sorted(priors, key=lambda s: s["reported_on"])
                latest_prior = ordered_priors[-1]
                num = latest_prior.get("numerator")
                den = latest_prior.get("denominator")
                rate, meets = check_secondary_limit(
                    num,
                    den,
                    request["secondary_operator"],
                    request["secondary_limit_pct"],
                )
                agg["secondary"]["value"] = rate
                agg["secondary"]["meets_limit"] = meets
                agg["secondary"]["numerator"] = num
                agg["secondary"]["denominator"] = den
                agg["secondary"]["status"] = "confirmed" if rate is not None else "unavailable"

        # Apply worst-case uncertainty bounds override (ONLY for open cohorts with unresolved items)
        if (scope_id, ad_id) in unc_map:
            u = unc_map[(scope_id, ad_id)]
            adj_cnt = int(u["adjudicated_count"])
            tot_cnt = int(u["total_cohort"])
            if adj_cnt >= tot_cnt:
                raise ValueError(
                    f"uncertainty_overrides rejected for ({scope_id}, {ad_id}): cohort is already settled "
                    f"({adj_cnt}/{tot_cnt} adjudicated); keep confirmed secondary status instead."
                )
            bounds = compute_uncertainty_bounds(
                adjudicated_failures=int(u["adjudicated_failures"]),
                adjudicated_count=adj_cnt,
                total_cohort=tot_cnt,
                operator=request["secondary_operator"],
                limit_pct=request["secondary_limit_pct"],
            )
            agg["secondary"]["status"] = "partial_window"
            agg["secondary"]["value"] = bounds["best_case_rate"]
            agg["secondary"]["numerator"] = bounds["adjudicated_failures"]
            agg["secondary"]["denominator"] = bounds["total_cohort"]
            agg["secondary"]["best_case_rate"] = bounds["best_case_rate"]
            agg["secondary"]["worst_case_rate"] = bounds["worst_case_rate"]
            agg["secondary"]["max_additional_failures_tolerable"] = bounds[
                "max_additional_failures_tolerable"
            ]
            agg["secondary"]["meets_limit"] = bounds["worst_case_meets_limit"]

        # Apply custom per-ad or per-pair net_value unit contributions
        if custom_unit_values_usd and request["objective"] == "net_value":
            unit_val = custom_unit_values_usd.get(f"{scope_id}|{ad_id}")
            if unit_val is None:
                unit_val = custom_unit_values_usd.get(ad_id)
            if unit_val is not None and agg["qualifying_outcomes"] is not None:
                nv = compute_net_value_from_unit_value(
                    qualifying_outcomes=int(agg["qualifying_outcomes"]),
                    spend_usd=float(agg["spend_usd"]),
                    unit_contribution_usd=float(unit_val),
                    incentive_cost_usd=float(request.get("incentive_cost_usd") or 0.0),
                )
                agg["primary"]["value"] = nv["net_value_usd"]
                agg["primary"]["status"] = "confirmed"
                agg["_sort_metric"] = nv["net_value_per_spend"]

        # Apply forced ad-level cap
        if forced_ad_caps:
            cap_override = forced_ad_caps.get(f"{scope_id}|{ad_id}")
            if cap_override is None:
                cap_override = forced_ad_caps.get(ad_id)
            if cap_override is not None:
                agg["caps"]["ad_max_spend_usd"] = float(cap_override)
                agg["caps"]["ad_cap_type"] = "zero" if float(cap_override) == 0.0 else "capped"

        # Apply indivisible block projection ("No partial blocks")
        if (scope_id, ad_id) in indiv_map and agg["qualifying_outcomes"] is not None:
            blk = indiv_map[(scope_id, ad_id)]
            quoted = float(blk["quoted_budget_usd"])
            proj = project_indivisible_block(
                quoted_budget_usd=quoted,
                historical_spend_usd=float(agg["spend_usd"]),
                historical_outcomes=int(agg["qualifying_outcomes"]),
            )
            agg["primary"]["status"] = "projected"
            agg["primary"]["value"] = int(proj["projected_outcomes"])
            agg["primary"]["projected_outcomes"] = int(proj["projected_outcomes"])
            agg["_indivisible_quote_usd"] = quoted

        # Apply projected full-budget reservation (with incentive_cost_usd)
        if (scope_id, ad_id) in res_map and agg["qualifying_outcomes"] is not None:
            res_opt = res_map[(scope_id, ad_id)]
            price = float(res_opt["reservation_price_usd"])
            contrib = float(res_opt["signed_contribution_usd"])
            inc = float(request.get("incentive_cost_usd") or 0.0)
            proj_nv = project_net_value_reservation(
                reservation_price_usd=price,
                historical_spend_usd=float(agg["spend_usd"]),
                historical_outcomes=int(agg["qualifying_outcomes"]),
                signed_contribution_usd=contrib,
                incentive_cost_usd=inc,
            )
            agg["primary"]["status"] = "projected"
            agg["primary"]["value"] = proj_nv["projected_net_value_usd"]
            agg["primary"]["projected_outcomes"] = int(proj_nv["projected_outcomes"])
            agg["_reservation_price_usd"] = price
            agg["_positive_net_value"] = proj_nv["positive_net_value"]

        decision_metrics_internal.append(agg)

    budget_int = int(round(float(request["budget_usd"])))

    # Discrete single-option modes (indivisible blocks OR full-budget reservations)
    if indivisible_blocks:
        best_choice: dict[str, Any] | None = None
        for row in decision_metrics_internal:
            sid = row["scope"]["scope_id"]
            aid = row["ad_variant_id"]
            if (sid, aid) in excluded_set or (sid, aid) not in indiv_map:
                continue
            if row["ad_source"] != "campaign" or row["secondary"]["meets_limit"] is not True:
                continue
            if min_confirmed_outcomes is not None and (row["qualifying_outcomes"] or 0) < min_confirmed_outcomes:
                continue
            quote = int(round(float(row["_indivisible_quote_usd"])))
            sc_cap = row["caps"]["scope_max_spend_usd"]
            ad_cap = row["caps"]["ad_max_spend_usd"]
            if quote <= 0 or quote > budget_int:
                continue
            if sc_cap is not None and quote > float(sc_cap) + 1e-9:
                continue
            if ad_cap is not None and quote > float(ad_cap) + 1e-9:
                continue
            key = (-int(row["primary"]["projected_outcomes"]), aid, sid)
            if best_choice is None or key < best_choice["_key"]:
                best_choice = {"row": row, "quote": quote, "_key": key}

        if best_choice is not None:
            r = best_choice["row"]
            q = best_choice["quote"]
            alloc_res = {
                "allocations": [
                    {
                        "ad_variant_id": r["ad_variant_id"],
                        "scope": {"scope_id": r["scope"]["scope_id"]},
                        "allocation_usd": q,
                    }
                ],
                "unallocated_budget_usd": budget_int - q,
            }
        else:
            alloc_res = {"allocations": [], "unallocated_budget_usd": budget_int}

    elif reservation_options:
        best_res: dict[str, Any] | None = None
        for row in decision_metrics_internal:
            sid = row["scope"]["scope_id"]
            aid = row["ad_variant_id"]
            if (sid, aid) in excluded_set or (sid, aid) not in res_map:
                continue
            if row["ad_source"] != "campaign" or row["secondary"]["meets_limit"] is not True:
                continue
            if not row.get("_positive_net_value"):
                continue
            price = int(round(float(row["_reservation_price_usd"])))
            sc_cap = row["caps"]["scope_max_spend_usd"]
            ad_cap = row["caps"]["ad_max_spend_usd"]
            if price <= 0 or price > budget_int:
                continue
            if sc_cap is not None and price > float(sc_cap) + 1e-9:
                continue
            if ad_cap is not None and price > float(ad_cap) + 1e-9:
                continue
            key = (-float(row["primary"]["value"]), aid, sid)
            if best_res is None or key < best_res["_key"]:
                best_res = {"row": row, "price": price, "_key": key}

        if best_res is not None:
            r = best_res["row"]
            p = best_res["price"]
            alloc_res = {
                "allocations": [
                    {
                        "ad_variant_id": r["ad_variant_id"],
                        "scope": {"scope_id": r["scope"]["scope_id"]},
                        "allocation_usd": p,
                    }
                ],
                "unallocated_budget_usd": budget_int - p,
            }
        else:
            alloc_res = {"allocations": [], "unallocated_budget_usd": budget_int}

    else:
        # Filtered greedy baseline respecting exclusions, outcome floors, and shared multi-ad caps
        filtered_candidates: list[dict[str, Any]] = []
        for row in decision_metrics_internal:
            sid = row["scope"]["scope_id"]
            aid = row["ad_variant_id"]
            if (sid, aid) in excluded_set:
                continue
            if min_confirmed_outcomes is not None and (row["qualifying_outcomes"] or 0) < min_confirmed_outcomes:
                continue
            if row["secondary"]["status"] == "partial_window" and row["secondary"]["meets_limit"] is True:
                # Temporarily allow partial_window passing worst-case into greedy ranking
                row_copy = dict(row)
                row_copy["secondary"] = dict(row["secondary"], status="confirmed")
                filtered_candidates.append(row_copy)
            else:
                filtered_candidates.append(row)

        # Enforce shared multi-ad caps if specified alongside scope & individual caps
        if shared_ad_caps:
            # Run ranked greedy selection with extra shared pool constraints
            objective = request["objective"]
            rem_budget = budget_int
            rem_scope_caps: dict[str, float] = {
                sc["scope_id"]: (
                    float("inf") if sc["max_spend_usd"] is None else float(sc["max_spend_usd"])
                )
                for sc in eligible_scopes
            }
            shared_pools = [
                {
                    "ad_ids": set(rule.get("ad_ids", [])),
                    "scope_id": rule.get("scope_id"),
                    "remaining": float(rule["max_combined_spend_usd"]),
                }
                for rule in shared_ad_caps
            ]
            cands: list[dict[str, Any]] = []
            for r in filtered_candidates:
                if r["ad_source"] != "campaign":
                    continue
                if r["primary"]["status"] != "confirmed" or r["primary"]["value"] is None:
                    continue
                if r["secondary"]["status"] != "confirmed" or r["secondary"]["meets_limit"] is not True:
                    continue
                sc_cap = r["caps"]["scope_max_spend_usd"]
                ad_cap = r["caps"]["ad_max_spend_usd"]
                if sc_cap is not None and float(sc_cap) <= 0.0:
                    continue
                if ad_cap is not None and float(ad_cap) <= 0.0:
                    continue
                if objective == "cost_per_outcome" and (r["qualifying_outcomes"] or 0) <= 0:
                    continue
                if objective == "net_value" and float(r["primary"]["value"]) <= 0.0:
                    continue
                if r.get("_sort_metric") is None:
                    continue
                cands.append(r)
            if objective == "cost_per_outcome":
                cands.sort(key=lambda r: (float(r["_sort_metric"]), r["ad_variant_id"], r["scope"]["scope_id"]))
            else:
                cands.sort(key=lambda r: (-float(r["_sort_metric"]), r["ad_variant_id"], r["scope"]["scope_id"]))

            allocations: list[dict[str, Any]] = []
            for cand in cands:
                if rem_budget <= 0:
                    break
                sid = cand["scope"]["scope_id"]
                aid = cand["ad_variant_id"]
                s_rem = rem_scope_caps.get(sid, 0.0)
                a_cap = cand["caps"]["ad_max_spend_usd"]
                a_rem = float("inf") if a_cap is None else float(a_cap)
                shared_rem = float("inf")
                matching_pools = []
                for pool in shared_pools:
                    if aid in pool["ad_ids"] and (pool["scope_id"] is None or pool["scope_id"] == sid):
                        matching_pools.append(pool)
                        shared_rem = min(shared_rem, pool["remaining"])
                alloc = int(math.floor(min(float(rem_budget), s_rem, a_rem, shared_rem) + 1e-12))
                if alloc <= 0:
                    continue
                allocations.append(
                    {
                        "ad_variant_id": aid,
                        "scope": {"scope_id": sid},
                        "allocation_usd": alloc,
                    }
                )
                rem_budget -= alloc
                rem_scope_caps[sid] = s_rem - alloc
                for pool in matching_pools:
                    pool["remaining"] -= alloc
            alloc_res = {"allocations": allocations, "unallocated_budget_usd": rem_budget}
        else:
            alloc_res = compute_greedy_baseline(
                eligible_metrics=filtered_candidates,
                request=request,
                eligible_scopes=eligible_scopes,
            )

    clean_metrics = [
        {
            k: v
            for k, v in row.items()
            if not k.startswith("_")
        }
        for row in decision_metrics_internal
    ]
    return {
        "case_id": case_id,
        "budget_usd": budget_int,
        "allocations_json": alloc_res["allocations"],
        "unallocated_budget_usd": alloc_res["unallocated_budget_usd"],
        "decision_metrics_json": clean_metrics,
    }
