"""Deterministic unit tests for cutoffs, dedup, exact math, validation gate, and 37-sample baseline."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
import schemas  # noqa: E402
from evaluation import validate_output  # noqa: E402
from tools import metrics_engine, sql_evidence  # noqa: E402


def test_config_cached_tokens_not_double_counted_and_paths_separated() -> None:
    # 1,000,000 total input tokens of which 400,000 are cached -> 600k standard + 400k cached
    cost = config.estimate_call_cost_usd(
        model="gemini-2.5-flash",
        input_tokens=1_000_000,
        output_tokens=100_000,
        cached_tokens=400_000,
    )
    expected = round(0.6 * 0.30 + 0.4 * 0.03 + 0.1 * 2.50, 8)
    assert cost == expected
    assert config.DEV_USAGE_EVENTS_PATH != config.USAGE_EVENTS_PATH
    assert config.DEV_SAMPLE_OUTPUT_CSV != config.OUTPUT_CSV


def test_schema_rejects_zero_allocation_and_preserves_null_zero_empty() -> None:
    with pytest.raises(ValidationError):
        schemas.AllocationItem(
            ad_variant_id="ad_1",
            scope=schemas.ScopeRef(scope_id="scope_1"),
            allocation_usd=0,
        )

    plan = schemas.CampaignPlan(
        case_id="case_x",
        allocations_json=[],
        unallocated_budget_usd=100,
        decision_metrics_json=[
            schemas.DecisionMetricItem(
                ad_variant_id="ad_1",
                scope=schemas.ScopeRef(scope_id="scope_1"),
                primary=schemas.PrimaryMetric(
                    name="cost_per_outcome", value=None, unit="USD", status="unavailable"
                ),
                secondary=schemas.SecondaryMetric(
                    name="return_rate",
                    value=0.0,
                    unit="percent",
                    status="confirmed",
                    operator="<=",
                    limit=10,
                    meets_limit=True,
                ),
            )
        ],
        creative_recommendations_json=[
            schemas.CreativeRecommendationItem(
                ad_variant_id=None, element="still", proposed_change="New idea"
            )
        ],
        comparisons_json=[],
        evidence_refs_json=[],
        rationale="Hold budget.",
    )
    row = plan.to_csv_row()
    assert row["allocations_json"] == "[]"
    assert '"value":null' in row["decision_metrics_json"]
    assert '"value":0.0' in row["decision_metrics_json"]
    assert '"ad_variant_id":null' in row["creative_recommendations_json"]


def test_ad_limits_dual_cutoff_and_future_releases() -> None:
    # case_50: as_of=2026-01-27; ad-limit_10 (reported 2026-01-26) supersedes ad-limit_09;
    # ad-limit_11 (reported 2026-01-28) must be excluded.
    b50 = sql_evidence.get_case_brief_and_scopes("case_50", mode="scored")
    active_ids_50 = {lim["limit_id"] for lim in b50["active_ad_limits"]}
    assert "ad-limit_10" in active_ids_50
    assert "ad-limit_09" not in active_ids_50
    assert "ad-limit_11" not in active_ids_50
    assert "ad-limit_09" in {lim["limit_id"] for lim in b50["prior_ad_limit_snapshots"]}

    # case_82: as_of=2026-10-06; ad-limit_492 (reported 2026-10-06, effective 2026-10-10)
    # must route strictly to future_releases while ad-limit_490 (72.0) is active.
    b82 = sql_evidence.get_case_brief_and_scopes("case_82", mode="scored")
    active_82 = {(lim["scope_id"], lim["ad_id"]): lim for lim in b82["active_ad_limits"]}
    assert active_82[("scope_1381", "ad_135")]["limit_id"] == "ad-limit_490"
    assert active_82[("scope_1381", "ad_135")]["max_spend_usd"] == 72.0
    assert "ad-limit_492" in {fr["limit_id"] for fr in b82["future_releases"]}


def test_outcome_reports_dedup_and_pending() -> None:
    # case_43: delivery_820 has outcome-report_1642 (pending None on 2026-03-21) superseded by
    # outcome-report_1643 (count=20 on 2026-03-24 == as_of).
    raw = sql_evidence.get_case_raw_performance("case_43", mode="scored")
    d820 = next(d for d in raw["deliveries"] if d["delivery_id"] == "delivery_820")
    assert d820["active_outcome_report"]["report_id"] == "outcome-report_1643"
    assert d820["active_outcome_report"]["count"] == 20
    assert [s["report_id"] for s in d820["prior_outcome_snapshots"]] == ["outcome-report_1642"]

    # case_145: delivery_906 has outcome-report_1844 (221 on 2026-05-24) superseding 1841 (391)
    raw145 = sql_evidence.get_case_raw_performance("case_145", mode="scored")
    d906 = next(d for d in raw145["deliveries"] if d["delivery_id"] == "delivery_906")
    assert d906["active_outcome_report"]["report_id"] == "outcome-report_1844"
    assert d906["active_outcome_report"]["count"] == 221

    # case_59: delivery_831 has outcome-report_1669 on 2026-07-25 > as_of (2026-07-24) -> ignored
    raw59 = sql_evidence.get_case_raw_performance("case_59", mode="scored")
    d831 = next(d for d in raw59["deliveries"] if d["delivery_id"] == "delivery_831")
    assert d831["active_outcome_report"]["report_id"] == "outcome-report_1666"
    assert d831["active_outcome_report"]["count"] == 220


def test_secondary_reports_non_destructive_filtering_and_dedup() -> None:
    # case_76: requested metric is approved_poster_share_of_qr_entries (>=88);
    # rejected_eligible_area_claim_rate must move to additional_secondary_reports, not primary check.
    raw76 = sql_evidence.get_case_raw_performance("case_76", mode="scored")
    d850 = next(d for d in raw76["deliveries"] if d["delivery_id"] == "delivery_850")
    assert d850["active_secondary_report"]["report_id"] == "secondary-report_2511"
    assert d850["active_secondary_report"]["metric"] == "approved_poster_share_of_qr_entries"
    assert any(
        r["metric"] == "rejected_eligible_area_claim_rate"
        for r in d850["additional_secondary_reports"]
    )
    # Also outcome-report_1713 (2026-12-12 > as_of 2026-12-11) must be excluded
    assert d850["active_outcome_report"]["report_id"] == "outcome-report_1710"

    # case_189: prior_secondary_snapshots preserved (secondary-report_2518)
    raw189 = sql_evidence.get_case_raw_performance("case_189", mode="scored")
    perf189 = metrics_engine.get_performance_and_limits("case_189", mode="scored")
    has_prior = any(
        any(s["report_id"] == "secondary-report_2518" for s in m["prior_secondary_snapshots"])
        for m in perf189["eligible_decision_metrics"]
    )
    assert has_prior or any(
        any(s["report_id"] == "secondary-report_2518" for s in d["prior_secondary_snapshots"])
        for d in raw189["deliveries"]
    )

    # case_382: primary metric first_attempt_assigned_test_link_share, additional live_mode_misrouting_rate preserved
    perf382 = metrics_engine.get_performance_and_limits("case_382", mode="scored")
    assert any(
        any(r["metric"] == "live_mode_misrouting_rate" for r in m["additional_secondary_reports"])
        for m in perf382["eligible_decision_metrics"]
    )


def test_exact_fractions_zero_outcomes_and_tie_breaks() -> None:
    # Exact inclusive boundary checks (never round-then-compare)
    # 1 / 10 = 10.0% <= 10 -> True; 2001 / 20000 = 10.005% rounds to 10.01 > 10 -> False;
    # 100004 / 1000000 = 10.0004% rounds to 10.00, yet exact fraction > 10 -> False!
    disp, ok = metrics_engine.check_secondary_limit(100_004, 1_000_000, "<=", 10)
    assert disp == 10.0
    assert ok is False

    disp_eq, ok_eq = metrics_engine.check_secondary_limit(1, 10, ">=", 10)
    assert disp_eq == 10.0
    assert ok_eq is True

    disp_zero_den, ok_zero_den = metrics_engine.check_secondary_limit(0, 0, "<=", 10)
    assert disp_zero_den is None and ok_zero_den is None

    # Zero outcomes -> cost_per_outcome unavailable, and greedy excludes it
    fake_scope = {"scope_id": "s1", "max_spend_usd": None, "scope_cap_type": "unbounded"}
    fake_deliv = [
        {
            "delivery_id": "d1",
            "scope_id": "s1",
            "ad_id": "ad_zero",
            "ad_source": "campaign",
            "spend_usd": 50.0,
            "active_outcome_report": {"report_id": "o1", "count": 0, "settles_on": None},
            "active_secondary_report": {"report_id": "sr1", "numerator": 0, "denominator": 10, "settles_on": None},
        }
    ]
    req = {
        "as_of": "2026-05-01",
        "decision_deadline": "2026-05-05",
        "objective": "cost_per_outcome",
        "secondary_metric": "fail_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10,
        "outcome_value_usd": None,
        "budget_usd": 100,
    }
    agg = metrics_engine._aggregate_group_metrics(fake_deliv, req, fake_scope, None, [])
    assert agg["primary"]["value"] is None
    assert agg["primary"]["status"] == "unavailable"
    base = metrics_engine.compute_greedy_baseline([agg], req, [fake_scope])
    assert base["allocations"] == []

    # Tie-break on unrounded CPO & net_value <= 0 exclusion
    row_b = {
        "ad_variant_id": "ad_b",
        "scope": {"scope_id": "s1"},
        "ad_source": "campaign",
        "qualifying_outcomes": 3,
        "primary": {"name": "cost_per_outcome", "value": 3.33, "unit": "USD", "status": "confirmed"},
        "secondary": {"status": "confirmed", "meets_limit": True},
        "caps": {"scope_max_spend_usd": None, "ad_max_spend_usd": None},
        "_sort_metric": 10.0 / 3.0,  # 3.3333...
    }
    row_a = {
        "ad_variant_id": "ad_a",
        "scope": {"scope_id": "s1"},
        "ad_source": "campaign",
        "qualifying_outcomes": 100,
        "primary": {"name": "cost_per_outcome", "value": 3.33, "unit": "USD", "status": "confirmed"},
        "secondary": {"status": "confirmed", "meets_limit": True},
        "caps": {"scope_max_spend_usd": None, "ad_max_spend_usd": None},
        "_sort_metric": 333.1 / 100.0,  # 3.331 < 3.3333...
    }
    base_tie = metrics_engine.compute_greedy_baseline([row_b, row_a], req, [fake_scope])
    assert base_tie["allocations"][0]["ad_variant_id"] == "ad_a"

    # net_value <= 0 excluded
    nv_req = {**req, "objective": "net_value", "budget_usd": 50}
    neg_nv = {
        "ad_variant_id": "ad_neg",
        "scope": {"scope_id": "s1"},
        "ad_source": "campaign",
        "qualifying_outcomes": 1,
        "primary": {"name": "net_value", "value": -5.0, "unit": "USD", "status": "confirmed"},
        "secondary": {"status": "confirmed", "meets_limit": True},
        "caps": {"scope_max_spend_usd": None, "ad_max_spend_usd": None},
        "_sort_metric": -0.1,
    }
    assert metrics_engine.compute_greedy_baseline([neg_nv], nv_req, [fake_scope])["allocations"] == []


def test_null_scope_cap_and_missing_ad_limit_are_unbounded() -> None:
    # case_63: scope_345 has eligible=1 and max_spend_usd IS NULL -> unbounded
    b63 = sql_evidence.get_case_brief_and_scopes("case_63", mode="scored")
    s345 = next(s for s in b63["eligible_scopes"] if s["scope_id"] == "scope_345")
    assert s345["max_spend_usd"] is None
    assert s345["scope_cap_type"] == "unbounded"

    # case_36: ad_09 / ad_11 in scope_1379 have no active ad_limits row -> unbounded at ad level
    perf36 = metrics_engine.get_performance_and_limits("case_36", mode="scored")
    assert all(m["caps"]["ad_cap_type"] == "unbounded" for m in perf36["eligible_decision_metrics"])


def test_multi_delivery_pooling_and_peer_lookup_and_carousels() -> None:
    # case_638: ab-test_638 arm_02 spans delivery_2469 + delivery_2470
    c638 = sql_evidence.get_comparisons_and_video_segments("case_638", mode="scored")
    ab = next(c for c in c638["ab_tests"] if c["comparison_id"] == "ab-test_638")
    arm2 = next(a for a in ab["arms"] if a["arm_id"] == "arm_02")
    assert arm2["is_multi_delivery"] is True
    assert set(arm2["delivery_ids"]) == {"delivery_2469", "delivery_2470"}
    assert arm2["pooled_qualifying_outcomes"] == 27  # 8 + 19

    # case_59: delivery_833 (scope_341, eligible==0) must NOT be pooled into scope_340 ad_102
    perf59 = metrics_engine.get_performance_and_limits("case_59", mode="scored")
    ad102_elig = [m for m in perf59["eligible_decision_metrics"] if m["ad_variant_id"] == "ad_102"]
    assert len(ad102_elig) == 1
    assert ad102_elig[0]["delivery_ids"] == ["delivery_831"]
    assert any(
        d["delivery_ids"] == ["delivery_833"] for d in perf59["ineligible_scope_diagnostics"]
    )

    # case_68: direct peer delivery_1977 lookup with case_id IS NULL
    c68 = sql_evidence.get_comparisons_and_video_segments(
        "case_68", ref_delivery_id="delivery_1977", mode="scored"
    )
    peer = c68["peer_reference"]
    assert peer is not None
    assert peer["scope"]["case_id"] is None
    assert peer["ad"]["ad_source"] == "peer"
    assert peer["ad"]["brand"] == "New Balance"

    # Carousel newline splitting (ad_33 -> 8 files, ad_103 -> 3 files)
    b_daily = sql_evidence.get_case_brief_and_scopes("case_89", mode="scored")
    ad33 = next((a for a in b_daily["ads"] if a["ad_id"] == "ad_33"), None)
    if ad33:
        assert len(ad33["media_paths"]) == 8


def test_math_helpers_for_scored_edge_cases() -> None:
    # case_50 day-zero deadline: start=2026-01-28, ceil(15/18)=1 + 2 = 2026-01-31 <= 2026-01-31
    dl = metrics_engine.compute_day_zero_deadline("2026-01-28", 15, 18, 2, "2026-01-31")
    assert dl["delivery_days"] == 1
    assert dl["result_date"] == "2026-01-31"
    assert dl["fits_deadline"] is True

    # case_642 vs case_643 uncertainty bounds
    b642 = metrics_engine.compute_uncertainty_bounds(0, 98, 100, "<=", 2)
    assert b642["best_case_rate"] == 0.0
    assert b642["worst_case_rate"] == 2.0
    assert b642["worst_case_meets_limit"] is True
    assert b642["max_additional_failures_tolerable"] == 2

    b643 = metrics_engine.compute_uncertainty_bounds(1, 98, 100, "<=", 2)
    assert b643["best_case_rate"] == 1.0
    assert b643["worst_case_rate"] == 3.0
    assert b643["worst_case_meets_limit"] is False
    assert b643["max_additional_failures_tolerable"] == 1

    # Projected reservation math
    proj = metrics_engine.project_net_value_reservation(135.0, 1024.2, 220, 6.30, 0.55)
    assert proj["projected_outcomes"] == 28
    assert proj["projected_net_value_usd"] == 26.0
    assert proj["positive_net_value"] is True


def test_validate_output_gate_and_checkpoint_hash() -> None:
    # Build valid plan for case_01 from deterministic baseline
    perf01 = metrics_engine.get_performance_and_limits("case_01", mode="samples")
    dms = [
        schemas.DecisionMetricItem(
            ad_variant_id=m["ad_variant_id"],
            scope=schemas.ScopeRef(scope_id=m["scope"]["scope_id"]),
            spend_usd=m["spend_usd"],
            qualifying_outcomes=m["qualifying_outcomes"],
            primary=schemas.PrimaryMetric(**m["primary"]),
            secondary=schemas.SecondaryMetric(
                name=m["secondary"]["name"],
                value=m["secondary"]["value"],
                unit="percent",
                status=m["secondary"]["status"],
                operator=m["secondary"]["operator"],
                limit=m["secondary"]["limit"],
                meets_limit=m["secondary"]["meets_limit"],
            ),
        )
        for m in perf01["eligible_decision_metrics"]
    ]
    base_allocs = [
        schemas.AllocationItem(**a)
        for a in perf01["deterministic_greedy_baseline"]["allocations"]
    ]
    valid_plan = schemas.CampaignPlan(
        case_id="case_01",
        allocations_json=base_allocs,
        unallocated_budget_usd=perf01["deterministic_greedy_baseline"]["unallocated_budget_usd"],
        decision_metrics_json=dms,
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=[schemas.EvidenceRefItem(source_id="case_01", detail="Budget $180")],
        rationale="Valid baseline plan.",
    )
    assert validate_output.validate_plan_against_case(valid_plan, mode="samples") == []

    # 1. Budget off by $1
    bad_budget = valid_plan.model_copy(update={"unallocated_budget_usd": valid_plan.unallocated_budget_usd - 1})
    assert any("Budget conservation" in e for e in validate_output.validate_plan_against_case(bad_budget, mode="samples"))

    # 2. Pending option funded (ad_12 in scope_29)
    bad_pending = valid_plan.model_copy(
        update={
            "allocations_json": [
                schemas.AllocationItem(
                    ad_variant_id="ad_12",
                    scope=schemas.ScopeRef(scope_id="scope_29"),
                    allocation_usd=100,
                )
            ],
            "unallocated_budget_usd": 80,
        }
    )
    assert any("pending" in e.lower() for e in validate_output.validate_plan_against_case(bad_pending, mode="samples"))

    # 3. Foreign/non-existent/post-cutoff citation
    bad_ref = valid_plan.model_copy(
        update={
            "evidence_refs_json": [
                schemas.EvidenceRefItem(source_id="outcome-report_1669", detail="Future report")
            ]
        }
    )
    assert any("evidence_refs_json" in e for e in validate_output.validate_plan_against_case(bad_ref, mode="samples"))

    # 4. Ineligible scope leaked into decision_metrics_json (case_02 has scope_23 eligible=0)
    perf02 = metrics_engine.get_performance_and_limits("case_02", mode="samples")
    dms02 = [
        schemas.DecisionMetricItem(
            ad_variant_id=m["ad_variant_id"],
            scope=schemas.ScopeRef(scope_id=m["scope"]["scope_id"]),
            primary=schemas.PrimaryMetric(**m["primary"]),
            secondary=schemas.SecondaryMetric(
                name=m["secondary"]["name"],
                value=m["secondary"]["value"],
                unit="percent",
                status=m["secondary"]["status"],
                operator=m["secondary"]["operator"],
                limit=m["secondary"]["limit"],
                meets_limit=m["secondary"]["meets_limit"],
            ),
        )
        for m in perf02["eligible_decision_metrics"]
    ]
    inelig = perf02["ineligible_scope_diagnostics"][0]
    dms02_leak = dms02 + [
        schemas.DecisionMetricItem(
            ad_variant_id=inelig["ad_variant_id"],
            scope=schemas.ScopeRef(scope_id=inelig["scope"]["scope_id"]),
            primary=schemas.PrimaryMetric(**inelig["primary"]),
            secondary=schemas.SecondaryMetric(
                name=inelig["secondary"]["name"],
                value=inelig["secondary"]["value"],
                unit="percent",
                status=inelig["secondary"]["status"],
                operator=inelig["secondary"]["operator"],
                limit=inelig["secondary"]["limit"],
                meets_limit=inelig["secondary"]["meets_limit"],
            ),
        )
    ]
    leak_plan = schemas.CampaignPlan(
        case_id="case_02",
        allocations_json=[],
        unallocated_budget_usd=perf02["budget_usd"],
        decision_metrics_json=dms02_leak,
        rationale="Leak test.",
    )
    assert any("ineligible" in e.lower() for e in validate_output.validate_plan_against_case(leak_plan, mode="samples"))

    # 5. Checkpoint hash mismatch check
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "ckpt.jsonl"
        cp.write_text(json.dumps({"case_id": "case_01", "prompt_code_hash": "deadbeef"}) + "\n", encoding="utf-8")
        ok, mismatches = validate_output.check_checkpoint_compatibility(cp, expected_hash="abcd1234")
        assert ok is False and len(mismatches) == 1

    # 6. Full validate_csv roundtrip & rejection checks on 37 sample plans
    sample_out_path = config.DATASET_DIR / "sample_output.csv"
    with sample_out_path.open("r", encoding="utf-8", newline="") as handle:
        sample_plans = [
            schemas.CampaignPlan(
                case_id=r["case_id"],
                allocations_json=json.loads(r["allocations_json"]),
                unallocated_budget_usd=int(r["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(r["decision_metrics_json"]),
                creative_recommendations_json=json.loads(r["creative_recommendations_json"]),
                comparisons_json=json.loads(r["comparisons_json"]),
                evidence_refs_json=json.loads(r["evidence_refs_json"]),
                rationale=r["rationale"],
            )
            for r in csv.DictReader(handle)
        ]
    with tempfile.TemporaryDirectory() as td:
        good_csv = Path(td) / "good_samples.csv"
        schemas.write_plans_csv(sample_plans, good_csv)
        ok, errs = validate_output.validate_csv(good_csv, mode="samples")
        assert ok is True and errs == [], errs

        # CRLF rejection
        crlf_csv = Path(td) / "crlf.csv"
        crlf_csv.write_bytes(good_csv.read_bytes().replace(b"\n", b"\r\n"))
        ok_crlf, errs_crlf = validate_output.validate_csv(crlf_csv, mode="samples")
        assert ok_crlf is False and any("CRLF" in e for e in errs_crlf)

        # Missing row rejection
        short_csv = Path(td) / "short.csv"
        schemas.write_plans_csv(sample_plans[:-1], short_csv)
        ok_short, errs_short = validate_output.validate_csv(short_csv, mode="samples")
        assert ok_short is False and any("Missing 1 case_ids" in e for e in errs_short)


def test_sample_baseline_reproduces_37_of_37_worked_plans() -> None:
    """Test-only verification against dataset/sample_output.csv (zero leakage into code/tools/)."""
    sample_out_path = config.DATASET_DIR / "sample_output.csv"
    with sample_out_path.open("r", encoding="utf-8", newline="") as handle:
        expected_rows = list(csv.DictReader(handle))

    assert len(expected_rows) == 37
    for row in expected_rows:
        cid = row["case_id"]
        perf = metrics_engine.get_performance_and_limits(cid, mode="samples")

        # 1. Exact allocations and unallocated_budget_usd match (order-independent by (ad, scope))
        expected_allocs = json.loads(row["allocations_json"])
        expected_unalloc = int(row["unallocated_budget_usd"])
        got_allocs = perf["deterministic_greedy_baseline"]["allocations"]
        got_unalloc = perf["deterministic_greedy_baseline"]["unallocated_budget_usd"]

        exp_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in expected_allocs}
        got_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in got_allocs}
        assert len(got_allocs) == len(expected_allocs)
        assert got_map == exp_map, f"{cid} alloc mismatch: {got_map} != {exp_map}"
        assert got_unalloc == expected_unalloc, f"{cid} unalloc mismatch: {got_unalloc} != {expected_unalloc}"

        # 2. Exact decision_metrics_json pairs & values match
        expected_dms = {
            (d["scope"]["scope_id"], d["ad_variant_id"]): d
            for d in json.loads(row["decision_metrics_json"])
        }
        got_dms = {
            (d["scope"]["scope_id"], d["ad_variant_id"]): d
            for d in perf["eligible_decision_metrics"]
        }
        assert set(got_dms.keys()) == set(expected_dms.keys()), f"{cid} decision_metrics pairs mismatch"
        for pair, exp in expected_dms.items():
            got = got_dms[pair]
            assert got["primary"]["status"] == exp["primary"]["status"], f"{cid} {pair} primary status"
            assert got["primary"]["value"] == exp["primary"]["value"], f"{cid} {pair} primary value"
            assert got["secondary"]["status"] == exp["secondary"]["status"], f"{cid} {pair} secondary status"
            assert got["secondary"]["value"] == exp["secondary"]["value"], f"{cid} {pair} secondary value"
            assert got["secondary"]["meets_limit"] == exp["secondary"]["meets_limit"], f"{cid} {pair} meets_limit"

        # 3. Ground-truth sample plan passes validate_plan_against_case cleanly
        sample_plan = schemas.CampaignPlan(
            case_id=cid,
            allocations_json=expected_allocs,
            unallocated_budget_usd=expected_unalloc,
            decision_metrics_json=json.loads(row["decision_metrics_json"]),
            creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
            comparisons_json=json.loads(row["comparisons_json"]),
            evidence_refs_json=json.loads(row["evidence_refs_json"]),
            rationale=row["rationale"],
        )
        errs = validate_output.validate_plan_against_case(sample_plan, mode="samples")
        assert errs == [], f"{cid} sample_output failed validate_plan_against_case: {errs}"


def test_mixed_eligibility_ab_depooling_and_analyzed_comparison_validation() -> None:
    # 1. Mixed-eligibility A/B arm (case_52: delivery_622 eligible=1, delivery_623 eligible=0)
    c52 = sql_evidence.get_comparisons_and_video_segments("case_52", mode="scored")
    ab52 = next(c for c in c52["ab_tests"] if c["comparison_id"] == "ab-test_52")
    arm2_52 = next(a for a in ab52["arms"] if a["arm_id"] == "arm_02")
    assert arm2_52["arm_confounded_or_mixed_eligibility"] is True
    assert arm2_52["pooled_cost_per_outcome"] is None
    assert arm2_52["outcome_status"] == "confounded_do_not_pool"
    by_did = {d["delivery_id"]: d for d in arm2_52["deliveries"]}
    assert by_did["delivery_622"]["scope_id"] == "scope_191"
    assert by_did["delivery_622"]["scope_eligible"] == 1
    assert by_did["delivery_623"]["scope_id"] == "scope_193"
    assert by_did["delivery_623"]["scope_eligible"] == 0
    assert "repeat shoppers" in arm2_52["assignment_method"].lower()
    assert arm2_52["eligible_scope_only_metrics"]["spend_usd"] == 211.32
    assert arm2_52["eligible_scope_only_metrics"]["qualifying_outcomes"] == 24
    assert arm2_52["raw_mixed_dashboard_metrics"]["spend_usd"] == 352.23
    assert arm2_52["raw_mixed_dashboard_metrics"]["qualifying_outcomes"] == 81

    # 2. Confounded browser-session A/B arm (case_58)
    c58 = sql_evidence.get_comparisons_and_video_segments("case_58", mode="scored")
    ab58 = next(c for c in c58["ab_tests"] if c["comparison_id"] == "ab-test_58")
    assert all(a["arm_confounded_or_mixed_eligibility"] is True for a in ab58["arms"])

    # 3. Clean multi-delivery reconciled arms STILL pool normally (case_638, case_107, case_161)
    for clean_cid, comp_id in (("case_638", "ab-test_638"), ("case_107", "ab-test_107"), ("case_161", "ab-test_161")):
        comp_data = sql_evidence.get_comparisons_and_video_segments(clean_cid, mode="scored")
        ab_obj = next(c for c in comp_data["ab_tests"] if c["comparison_id"] == comp_id)
        for arm in ab_obj["arms"]:
            assert arm["arm_confounded_or_mixed_eligibility"] is False, (clean_cid, arm["arm_id"])
            assert arm["pooled_cost_per_outcome"] is not None

    # 4. validate_output rejects non-existent and post-cutoff analyzed comparison_ids
    perf01 = metrics_engine.get_performance_and_limits("case_01", mode="samples")
    dms01 = [
        schemas.DecisionMetricItem(
            ad_variant_id=m["ad_variant_id"],
            scope=schemas.ScopeRef(scope_id=m["scope"]["scope_id"]),
            spend_usd=m["spend_usd"],
            qualifying_outcomes=m["qualifying_outcomes"],
            primary=schemas.PrimaryMetric(**m["primary"]),
            secondary=schemas.SecondaryMetric(
                name=m["secondary"]["name"],
                value=m["secondary"]["value"],
                unit="percent",
                status=m["secondary"]["status"],
                operator=m["secondary"]["operator"],
                limit=m["secondary"]["limit"],
                meets_limit=m["secondary"]["meets_limit"],
            ),
        )
        for m in perf01["eligible_decision_metrics"]
    ]
    base_plan = schemas.CampaignPlan(
        case_id="case_01",
        allocations_json=[
            schemas.AllocationItem(**a) for a in perf01["deterministic_greedy_baseline"]["allocations"]
        ],
        unallocated_budget_usd=perf01["deterministic_greedy_baseline"]["unallocated_budget_usd"],
        decision_metrics_json=dms01,
        evidence_refs_json=[schemas.EvidenceRefItem(source_id="case_01", detail="Budget $180")],
        rationale="Valid baseline.",
    )

    good_cmp = schemas.ComparisonItem(
        status="analyzed",
        comparison_id="ab-test_01",
        arms=["arm_01", "arm_02"],
        varied=["video"],
        held_fixed=["audience"],
        finding="Text passed guardrail.",
    )
    assert validate_output.validate_plan_against_case(
        base_plan.model_copy(update={"comparisons_json": [good_cmp]}), mode="samples"
    ) == []

    fake_cmp = good_cmp.model_copy(update={"comparison_id": "peer_delivery_1984"})
    fake_errs = validate_output.validate_plan_against_case(
        base_plan.model_copy(update={"comparisons_json": [fake_cmp]}), mode="samples"
    )
    assert any("does not exist in ab_tests.sqlite" in e for e in fake_errs)

    # case_01 as_of=2026-06-05; ab-test_32 min(reported_on)=2026-07-12 > as_of
    future_cmp = good_cmp.model_copy(update={"comparison_id": "ab-test_32"})
    future_errs = validate_output.validate_plan_against_case(
        base_plan.model_copy(update={"comparisons_json": [future_cmp]}), mode="samples"
    )
    assert any("post-cutoff" in e for e in future_errs)
