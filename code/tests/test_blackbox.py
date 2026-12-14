"""Independent black-box verification suite (zero imports from code/agent or code/tools)."""

from __future__ import annotations

import ast
import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"

_DELIVERY_REF_RE = re.compile(r"\bdelivery_\d+\b")
_CREATIVE_REQUEST_KEYWORDS = (
    "opening-shot",
    "opening shot",
    "copy edit",
    "controlled test of the sentence",
    "borrow that angle",
    "creative",
    "edit",
)


def _ro_conn(db_name: str, dataset_dir: Path = DATASET_DIR) -> sqlite3.Connection:
    db_path = dataset_dir / db_name
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _active_ad_limits_and_all_valid(
    scope_ids: list[str],
    as_of: str,
    dataset_dir: Path,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, str]]:
    """Return active ad_limits <= as_of (reported_on & effective_on) + all limit_ids with reported_on."""
    if not scope_ids:
        return {}, {}
    ph = ",".join("?" for _ in scope_ids)
    with _ro_conn("ad_limits.sqlite", dataset_dir) as conn:
        rows = conn.execute(
            f"SELECT rowid, * FROM ad_limits WHERE scope_id IN ({ph}) ORDER BY rowid",
            tuple(scope_ids),
        ).fetchall()

    all_limit_dates: dict[str, str] = {}
    candidates: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for idx, r in enumerate(rows):
        all_limit_dates[r["limit_id"]] = r["reported_on"]
        if r["reported_on"] > as_of or r["effective_on"] > as_of:
            continue
        candidates.setdefault((r["scope_id"], r["ad_id"]), []).append(
            {
                "limit_id": r["limit_id"],
                "scope_id": r["scope_id"],
                "ad_id": r["ad_id"],
                "max_spend_usd": r["max_spend_usd"],
                "reported_on": r["reported_on"],
                "effective_on": r["effective_on"],
                "_ord": idx,
            }
        )

    active: dict[tuple[str, str], dict[str, Any]] = {}
    for key, items in candidates.items():
        items.sort(key=lambda x: (x["reported_on"], x["effective_on"], x["_ord"]))
        active[key] = items[-1]
    return active, all_limit_dates


def _collect_case_source_dates(
    case_id: str,
    campaign_id: str,
    as_of: str,
    question: str,
    dataset_dir: Path,
) -> dict[str, str | None]:
    """Independently index all DB IDs connected to case_id with their reported_on / delivery_date."""
    sources: dict[str, str | None] = {case_id: as_of}

    with _ro_conn("case_scopes.sqlite", dataset_dir) as conn:
        scope_rows = conn.execute(
            "SELECT scope_id FROM case_scopes WHERE case_id = ?", (case_id,)
        ).fetchall()
    scope_ids = [r["scope_id"] for r in scope_rows]
    for sid in scope_ids:
        sources[sid] = None

    with _ro_conn("ads.sqlite", dataset_dir) as conn:
        camp_ads = conn.execute(
            "SELECT ad_id, ad_source FROM ads WHERE campaign_id = ?", (campaign_id,)
        ).fetchall()
    for a in camp_ads:
        sources[a["ad_id"]] = None

    delivery_ids: list[str] = []
    if scope_ids:
        ph = ",".join("?" for _ in scope_ids)
        with _ro_conn("delivery_report.sqlite", dataset_dir) as conn:
            dr_rows = conn.execute(
                f"SELECT delivery_id, ad_id, delivery_date FROM delivery_report WHERE scope_id IN ({ph})",
                tuple(scope_ids),
            ).fetchall()
        for dr in dr_rows:
            delivery_ids.append(dr["delivery_id"])
            sources[dr["delivery_id"]] = dr["delivery_date"]
            sources[dr["ad_id"]] = None

        _, limit_dates = _active_ad_limits_and_all_valid(scope_ids, as_of, dataset_dir)
        sources.update(limit_dates)

    # Also include peer deliveries under campaign_id and delivery_XXXX cited in question
    peer_ad_ids = [a["ad_id"] for a in camp_ads if a["ad_source"] == "peer"]
    extra_dids = set(_DELIVERY_REF_RE.findall(question))
    if peer_ad_ids:
        pph = ",".join("?" for _ in peer_ad_ids)
        with _ro_conn("delivery_report.sqlite", dataset_dir) as conn:
            for pr in conn.execute(
                f"SELECT delivery_id FROM delivery_report WHERE ad_id IN ({pph})",
                tuple(peer_ad_ids),
            ).fetchall():
                extra_dids.add(pr["delivery_id"])

    # External A/B test arm deliveries + comparison IDs
    ab_comp_ids: set[str] = set()
    if delivery_ids:
        dph = ",".join("?" for _ in delivery_ids)
        with _ro_conn("ab_tests.sqlite", dataset_dir) as conn:
            for r in conn.execute(
                f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({dph})",
                tuple(delivery_ids),
            ).fetchall():
                ab_comp_ids.add(r["comparison_id"])
        if ab_comp_ids:
            cph = ",".join("?" for _ in ab_comp_ids)
            with _ro_conn("ab_tests.sqlite", dataset_dir) as conn:
                for r in conn.execute(
                    f"SELECT comparison_id, arm_id, delivery_id, reported_on FROM ab_tests WHERE comparison_id IN ({cph})",
                    tuple(ab_comp_ids),
                ).fetchall():
                    # Store earliest or latest consistent date respecting cutoff
                    prev_c = sources.get(r["comparison_id"])
                    if prev_c is None or r["reported_on"] > prev_c:
                        sources[r["comparison_id"]] = r["reported_on"]
                    sources[r["arm_id"]] = r["reported_on"]
                    if r["delivery_id"] not in delivery_ids:
                        extra_dids.add(r["delivery_id"])

    all_dids = sorted(set(delivery_ids) | extra_dids)
    if all_dids:
        aph = ",".join("?" for _ in all_dids)
        with _ro_conn("delivery_report.sqlite", dataset_dir) as conn:
            for dr in conn.execute(
                f"SELECT delivery_id, scope_id, ad_id, delivery_date FROM delivery_report WHERE delivery_id IN ({aph})",
                tuple(all_dids),
            ).fetchall():
                sources.setdefault(dr["delivery_id"], dr["delivery_date"])
                sources.setdefault(dr["scope_id"], None)
                sources.setdefault(dr["ad_id"], None)
        with _ro_conn("outcome_reports.sqlite", dataset_dir) as conn:
            for o in conn.execute(
                f"SELECT report_id, reported_on FROM outcome_reports WHERE delivery_id IN ({aph})",
                tuple(all_dids),
            ).fetchall():
                sources[o["report_id"]] = o["reported_on"]
        with _ro_conn("secondary_reports.sqlite", dataset_dir) as conn:
            for s in conn.execute(
                f"SELECT report_id, reported_on FROM secondary_reports WHERE delivery_id IN ({aph})",
                tuple(all_dids),
            ).fetchall():
                sources[s["report_id"]] = s["reported_on"]
        with _ro_conn("video_segment_metrics.sqlite", dataset_dir) as conn:
            for v in conn.execute(
                f"SELECT segment_report_id, reported_on FROM video_segment_metrics WHERE delivery_id IN ({aph})",
                tuple(all_dids),
            ).fetchall():
                sources[v["segment_report_id"]] = v["reported_on"]

    return sources


def audit_csv_blackbox(
    target_csv: Path,
    requests_csv: Path,
    dataset_dir: Path = DATASET_DIR,
) -> list[str]:
    """Independently audit a predictions CSV against dataset/ CSVs, output_json.md, and SQLite."""
    errors: list[str] = []
    if not target_csv.exists():
        return [f"Missing target CSV: {target_csv}"]

    raw_bytes = target_csv.read_bytes()
    if b"\r\n" in raw_bytes:
        errors.append("Target CSV contains CRLF line endings; LF required.")

    with (dataset_dir / "output.csv").open("r", encoding="utf-8", newline="") as f:
        expected_header = csv.DictReader(f).fieldnames

    with requests_csv.open("r", encoding="utf-8", newline="") as f:
        requests = {row["case_id"]: row for row in csv.DictReader(f)}

    with _ro_conn("ads.sqlite", dataset_dir) as conn:
        ads_source_map = {
            r["ad_id"]: r["ad_source"]
            for r in conn.execute("SELECT ad_id, ad_source FROM ads").fetchall()
        }

    with target_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_header:
            return [f"Header mismatch: {reader.fieldnames!r} != {expected_header!r}"]
        rows = list(reader)

    pred_ids = [r["case_id"] for r in rows]
    if len(pred_ids) != len(set(pred_ids)):
        errors.append("Duplicate case_id entries detected.")
    if set(pred_ids) != set(requests.keys()):
        missing = sorted(set(requests.keys()) - set(pred_ids))
        extra = sorted(set(pred_ids) - set(requests.keys()))
        errors.append(f"case_id alignment failed: missing={missing[:5]}, extra={extra[:5]}")

    for row in rows:
        cid = row["case_id"]
        req = requests.get(cid)
        if req is None:
            continue
        as_of = req["as_of"]
        budget_int = int(round(float(req["budget_usd"])))

        try:
            allocs = json.loads(row["allocations_json"])
            dmetrics = json.loads(row["decision_metrics_json"])
            crecs = json.loads(row["creative_recommendations_json"])
            comps = json.loads(row["comparisons_json"])
            erefs = json.loads(row["evidence_refs_json"])
            unalloc = int(row["unallocated_budget_usd"])
        except Exception as exc:
            errors.append(f"{cid}: JSON/integer parse failure: {exc}")
            continue

        if not (row.get("rationale") or "").strip():
            errors.append(f"{cid}: empty rationale.")

        # Unique pairs & budget conservation
        seen_alloc_pairs: set[tuple[str, str]] = set()
        alloc_sum = 0
        scope_spend: dict[str, int] = {}
        pair_spend: dict[tuple[str, str], int] = {}
        for item in allocs:
            aid = item.get("ad_variant_id")
            sid = (item.get("scope") or {}).get("scope_id")
            amt = item.get("allocation_usd")
            if not isinstance(amt, int) or amt <= 0:
                errors.append(f"{cid}: non-positive or non-int allocation_usd={amt!r}")
                continue
            pair = (sid, aid)
            if pair in seen_alloc_pairs:
                errors.append(f"{cid}: duplicate allocation pair {pair}")
            seen_alloc_pairs.add(pair)
            alloc_sum += amt
            scope_spend[sid] = scope_spend.get(sid, 0) + amt
            pair_spend[pair] = pair_spend.get(pair, 0) + amt

        if unalloc < 0 or alloc_sum + unalloc != budget_int:
            errors.append(
                f"{cid}: budget conservation failed ({alloc_sum} + {unalloc} != {budget_int})"
            )

        # Scope eligibility & caps + ad_limits dual cutoff
        with _ro_conn("case_scopes.sqlite", dataset_dir) as conn:
            sc_rows = conn.execute(
                "SELECT scope_id, eligible, max_spend_usd FROM case_scopes WHERE case_id = ?",
                (cid,),
            ).fetchall()
        scopes = {r["scope_id"]: dict(r) for r in sc_rows}
        eligible_sids = [sid for sid, sc in scopes.items() if sc["eligible"] == 1]
        active_ad_limits, _ = _active_ad_limits_and_all_valid(
            list(scopes.keys()), as_of, dataset_dir
        )

        # Eligible delivered pairs check
        if eligible_sids:
            eph = ",".join("?" for _ in eligible_sids)
            with _ro_conn("delivery_report.sqlite", dataset_dir) as conn:
                deliv_pairs = {
                    (r["scope_id"], r["ad_id"])
                    for r in conn.execute(
                        f"SELECT DISTINCT scope_id, ad_id FROM delivery_report "
                        f"WHERE scope_id IN ({eph}) AND delivery_date <= ?",
                        (*eligible_sids, as_of),
                    ).fetchall()
                }
        else:
            deliv_pairs = set()

        dm_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for dm in dmetrics:
            sid = dm["scope"]["scope_id"]
            aid = dm["ad_variant_id"]
            if sid not in scopes or scopes[sid]["eligible"] != 1:
                errors.append(f"{cid}: decision_metrics_json leaked ineligible scope {sid!r}")
            dm_by_pair[(sid, aid)] = dm

        missing_dm = deliv_pairs - set(dm_by_pair.keys())
        if missing_dm:
            errors.append(f"{cid}: decision_metrics_json missing pairs {sorted(missing_dm)}")

        for (sid, aid), amt in pair_spend.items():
            sc = scopes.get(sid)
            if sc is None or sc["eligible"] != 1:
                errors.append(f"{cid}: allocation to ineligible/unknown scope {sid!r}")
            if ads_source_map.get(aid) != "campaign":
                errors.append(f"{cid}: allocation to non-campaign ad {aid!r}")
            lim = active_ad_limits.get((sid, aid))
            if lim is not None and lim["max_spend_usd"] is not None:
                if amt > float(lim["max_spend_usd"]) + 1e-9:
                    errors.append(
                        f"{cid}: ({aid}, {sid}) spend ${amt} > active ad_limit ${lim['max_spend_usd']}"
                    )
            dm = dm_by_pair.get((sid, aid))
            if dm is not None:
                if dm["primary"]["status"] not in ("confirmed", "projected"):
                    errors.append(f"{cid}: funded unconfirmed primary {dm['primary']['status']!r}")
                if dm["secondary"]["meets_limit"] is not True:
                    errors.append(f"{cid}: funded failing/unconfirmed secondary limit")

        for sid, total_s in scope_spend.items():
            sc = scopes.get(sid)
            if sc and sc["max_spend_usd"] is not None:
                if total_s > float(sc["max_spend_usd"]) + 1e-9:
                    errors.append(
                        f"{cid}: scope {sid!r} spend ${total_s} > scope cap ${sc['max_spend_usd']}"
                    )

        # Temporal cutoff & source existence on evidence_refs_json
        src_dates = _collect_case_source_dates(
            cid, req["campaign_id"], as_of, req["question"], dataset_dir
        )
        for ref in erefs:
            sid_ref = ref.get("source_id", "")
            if sid_ref not in src_dates:
                errors.append(f"{cid}: invalid/foreign source_id {sid_ref!r}")
            elif src_dates[sid_ref] is not None and src_dates[sid_ref] > as_of:
                errors.append(
                    f"{cid}: post-cutoff citation {sid_ref!r} ({src_dates[sid_ref]} > {as_of})"
                )

        # Explicitly requested creative test check
        q_lower = req["question"].lower()
        has_proposed_creative_cmp = any(
            c.get("status") == "proposed" for c in comps
        )
        if has_proposed_creative_cmp and any(kw in q_lower for kw in _CREATIVE_REQUEST_KEYWORDS):
            if not crecs:
                errors.append(
                    f"{cid}: requested creative test proposed without creative_recommendations_json"
                )

    return errors


def test_blackbox_zero_imports_from_agent_or_tools() -> None:
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("agent", "tools", "code.agent", "code.tools"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("agent", "tools", "code.agent", "code.tools"))


def test_sample_output_passes_blackbox_37_of_37() -> None:
    errs = audit_csv_blackbox(
        target_csv=DATASET_DIR / "sample_output.csv",
        requests_csv=DATASET_DIR / "sample_marketing_requests.csv",
    )
    assert errs == []


def test_blackbox_6_ground_truth_anchors() -> None:
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}

    # case_01: Boston ad_12 $55 + Seattle ad_13 $110, 15 unallocated, ab-test_01, video-segment_02 00:03-00:04
    r01 = rows["case_01"]
    assert int(r01["unallocated_budget_usd"]) == 15
    assert any(c.get("comparison_id") == "ab-test_01" for c in json.loads(r01["comparisons_json"]))
    assert any(
        "00:03" in (cr.get("reference") or "") for cr in json.loads(r01["creative_recommendations_json"])
    )

    # case_03: max_confirmed_outcomes, $0 scope_115 blocked, $73 to ad_06/scope_76
    r03 = rows["case_03"]
    assert int(r03["unallocated_budget_usd"]) == 112
    assert json.loads(r03["allocations_json"]) == [
        {"ad_variant_id": "ad_06", "scope": {"scope_id": "scope_76"}, "allocation_usd": 73}
    ]

    # case_11: >= 92% secondary operator
    r11 = rows["case_11"]
    assert all(
        m["secondary"]["operator"] == ">=" and m["secondary"]["limit"] == 92
        for m in json.loads(r11["decision_metrics_json"])
    )

    # case_12: observed net_value, $0 unallocated
    r12 = rows["case_12"]
    assert int(r12["unallocated_budget_usd"]) == 0
    assert json.loads(r12["decision_metrics_json"])[0]["primary"]["name"] == "net_value"

    # case_13: 100% hold ($200 unallocated)
    r13 = rows["case_13"]
    assert json.loads(r13["allocations_json"]) == []
    assert int(r13["unallocated_budget_usd"]) == 200

    # case_636: test cost $50 NOT subtracted from unallocated $60
    r636 = rows["case_636"]
    assert int(r636["unallocated_budget_usd"]) == 60
    cmp636 = json.loads(r636["comparisons_json"])[0]
    assert cmp636["estimated_cost_usd"] == 50
    assert cmp636["available_for_test_usd"] == 60
    assert cmp636["fits_budget"] is True


def test_blackbox_4_mutant_sabotage_detection(tmp_path: Path) -> None:
    gold_path = DATASET_DIR / "sample_output.csv"
    with gold_path.open("r", encoding="utf-8", newline="") as f:
        fieldnames = list(csv.DictReader(f).fieldnames or [])
    with gold_path.open("r", encoding="utf-8", newline="") as f:
        base_rows = list(csv.DictReader(f))

    def _run_mutant(tag: str, mutator: Any) -> list[str]:
        mut_rows = [dict(r) for r in base_rows]
        mutator(mut_rows)
        out = tmp_path / f"{tag}.csv"
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(mut_rows)
        return audit_csv_blackbox(out, DATASET_DIR / "sample_marketing_requests.csv")

    # Mutant 1: +$10 budget conservation breach
    def mut_budget(rows: list[dict[str, str]]) -> None:
        r = next(x for x in rows if x["case_id"] == "case_01")
        r["unallocated_budget_usd"] = str(int(r["unallocated_budget_usd"]) + 10)

    assert any("budget conservation failed" in e for e in _run_mutant("mut_budget", mut_budget))

    # Mutant 2: future source_id (case_59/ad-limit_738 is reported_on > as_of or post-cutoff ad-limit_11 for case_01/scope)
    # Use case_01's own DB or an actual post-cutoff report_id from SQLite!
    with _ro_conn("secondary_reports.sqlite") as conn:
        # case_01 has delivery_04 whose secondary-report_04 settles Jun 8; pick any report_id > as_of for case_01 or ad-limit_09/future
        post_row = conn.execute(
            "SELECT report_id, reported_on FROM secondary_reports WHERE reported_on > '2026-06-05' AND delivery_id IN ('delivery_01','delivery_02','delivery_03','delivery_04') LIMIT 1"
        ).fetchone()
    if post_row is None:
        # Check outcome_reports or inject post-cutoff date via delivery_04 scope/campaign check: fallback to foreign source_id or find any case with post-cutoff row
        with _ro_conn("ad_limits.sqlite") as conn:
            row_lim = conn.execute(
                "SELECT l.limit_id, s.case_id FROM ad_limits l JOIN case_scopes s ON l.scope_id = s.scope_id WHERE s.case_id IN ('case_01','case_02','case_03','case_13') LIMIT 1"
            ).fetchone()
        def mut_future(rows: list[dict[str, str]]) -> None:
            r = next(x for x in rows if x["case_id"] == "case_02")
            refs = json.loads(r["evidence_refs_json"])
            refs.append({"source_id": "outcome-report_1669", "detail": "Post-cutoff leaked report"})
            r["evidence_refs_json"] = json.dumps(refs, separators=(",", ":"))
    else:
        pid = post_row["report_id"]
        def mut_future(rows: list[dict[str, str]]) -> None:
            r = next(x for x in rows if x["case_id"] == "case_01")
            refs = json.loads(r["evidence_refs_json"])
            refs.append({"source_id": pid, "detail": "Future leakage"})
            r["evidence_refs_json"] = json.dumps(refs, separators=(",", ":"))

    assert _run_mutant("mut_future", mut_future)

    # Mutant 3: Cap breach (exceed scope_110 cap on case_01)
    def mut_cap(rows: list[dict[str, str]]) -> None:
        r = next(x for x in rows if x["case_id"] == "case_01")
        allocs = json.loads(r["allocations_json"])
        allocs[0]["allocation_usd"] += 15
        r["allocations_json"] = json.dumps(allocs, separators=(",", ":"))
        r["unallocated_budget_usd"] = "0"

    assert any("exceed" in e or ">" in e for e in _run_mutant("mut_cap", mut_cap))

    # Mutant 4: Dropped requested creative test (empty creative_recommendations_json on case_636)
    def mut_drop_creative(rows: list[dict[str, str]]) -> None:
        r = next(x for x in rows if x["case_id"] == "case_636")
        r["creative_recommendations_json"] = "[]"

    assert any("creative_recommendations_json" in e for e in _run_mutant("mut_creative", mut_drop_creative))
