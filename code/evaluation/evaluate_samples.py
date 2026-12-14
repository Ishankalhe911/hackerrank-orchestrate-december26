"""37-sample dev benchmark comparing agent predictions against dataset/sample_output.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
import main as runner_main  # noqa: E402
from evaluation import validate_output  # noqa: E402
from tools import sql_evidence  # noqa: E402


def _normalize_allocs(allocs_raw: str) -> dict[tuple[str, str], int]:
    items = json.loads(allocs_raw)
    return {
        (it["scope"]["scope_id"], it["ad_variant_id"]): int(it["allocation_usd"])
        for it in items
    }


def _normalize_dm_map(dm_raw: str) -> dict[tuple[str, str], dict[str, Any]]:
    items = json.loads(dm_raw)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for it in items:
        key = (it["scope"]["scope_id"], it["ad_variant_id"])
        out[key] = {
            "primary_name": it["primary"]["name"],
            "primary_status": it["primary"]["status"],
            "primary_value": it["primary"]["value"],
            "secondary_status": it["secondary"]["status"],
            "secondary_value": it["secondary"]["value"],
            "secondary_meets_limit": it["secondary"]["meets_limit"],
        }
    return out


def _compare_sample_rows(
    pred_csv: Path,
    gold_csv: Path,
) -> dict[str, Any]:
    """Compare generated sample CSV against dataset/sample_output.csv."""
    with pred_csv.open("r", encoding="utf-8", newline="") as handle:
        pred_rows = {r["case_id"]: r for r in csv.DictReader(handle)}
    with gold_csv.open("r", encoding="utf-8", newline="") as handle:
        gold_rows = {r["case_id"]: r for r in csv.DictReader(handle)}

    total = len(gold_rows)
    budget_parity = 0
    action_parity = 0
    mismatches: list[dict[str, Any]] = []

    for cid, gold in gold_rows.items():
        pred = pred_rows.get(cid)
        if pred is None:
            mismatches.append({"case_id": cid, "reasons": ["missing row in prediction CSV"]})
            continue

        reasons: list[str] = []

        # 1. Budget / allocation parity
        gold_alloc = _normalize_allocs(gold["allocations_json"])
        pred_alloc = _normalize_allocs(pred["allocations_json"])
        gold_unalloc = int(gold["unallocated_budget_usd"])
        pred_unalloc = int(pred["unallocated_budget_usd"])
        alloc_ok = gold_alloc == pred_alloc and gold_unalloc == pred_unalloc
        if alloc_ok:
            budget_parity += 1
        else:
            reasons.append(
                f"allocation/budget diff (pred={pred_alloc}, unalloc={pred_unalloc} vs "
                f"gold={gold_alloc}, unalloc={gold_unalloc})"
            )

        # 2. Decision metrics parity
        gold_dm = _normalize_dm_map(gold["decision_metrics_json"])
        pred_dm = _normalize_dm_map(pred["decision_metrics_json"])
        if gold_dm != pred_dm:
            diff_keys = [k for k in set(gold_dm) | set(pred_dm) if gold_dm.get(k) != pred_dm.get(k)]
            reasons.append(f"decision_metrics diff on pairs={diff_keys[:4]}")

        # 3. Creative recommendation parity (presence & target ad_variant_ids)
        gold_cr = json.loads(gold["creative_recommendations_json"])
        pred_cr = json.loads(pred["creative_recommendations_json"])
        gold_cr_ads = sorted(str(x.get("ad_variant_id")) for x in gold_cr)
        pred_cr_ads = sorted(str(x.get("ad_variant_id")) for x in pred_cr)
        if bool(gold_cr) != bool(pred_cr):
            reasons.append(
                f"creative_recommendations presence diff (pred={len(pred_cr)}, gold={len(gold_cr)})"
            )
        elif gold_cr and gold_cr_ads != pred_cr_ads:
            reasons.append(
                f"creative_recommendations target diff (pred={pred_cr_ads}, gold={gold_cr_ads})"
            )

        # 4. Comparisons parity (analyzed IDs + proposed status count)
        gold_cmp = json.loads(gold["comparisons_json"])
        pred_cmp = json.loads(pred["comparisons_json"])
        gold_analyzed = sorted(str(c["comparison_id"]) for c in gold_cmp if c["status"] == "analyzed")
        pred_analyzed = sorted(str(c["comparison_id"]) for c in pred_cmp if c["status"] == "analyzed")
        gold_prop_n = sum(1 for c in gold_cmp if c["status"] == "proposed")
        pred_prop_n = sum(1 for c in pred_cmp if c["status"] == "proposed")
        if gold_analyzed != pred_analyzed or gold_prop_n != pred_prop_n:
            reasons.append(
                f"comparisons diff (pred analyzed={pred_analyzed}, proposed={pred_prop_n} vs "
                f"gold analyzed={gold_analyzed}, proposed={gold_prop_n})"
            )

        if not reasons:
            action_parity += 1
        else:
            mismatches.append({"case_id": cid, "reasons": reasons})

    return {
        "total_cases": total,
        "budget_allocation_parity_count": budget_parity,
        "budget_allocation_parity_pct": round(100.0 * budget_parity / max(1, total), 2),
        "action_parity_count": action_parity,
        "action_parity_pct": round(100.0 * action_parity / max(1, total), 2),
        "mismatches": mismatches,
    }


def _summarize_trace_metrics(case_ids: list[str], traces_dir: Path) -> dict[str, Any]:
    latencies_ms: list[float] = []
    total_tokens = 0
    fallback_cases: list[str] = []
    repair_cases: list[str] = []
    tool_cases = 0

    for cid in case_ids:
        tpath = traces_dir / f"{cid}.json"
        if not tpath.exists():
            continue
        rec = json.loads(tpath.read_text(encoding="utf-8"))
        u = rec.get("usage_summary", {})
        latencies_ms.append(float(u.get("latency_ms", 0.0)))
        total_tokens += int(u.get("total_tokens", 0))
        if rec.get("fallback_used"):
            fallback_cases.append(cid)
        if int(rec.get("repair_attempts", 0)) > 0:
            repair_cases.append(cid)
        if rec.get("live_tool_calls"):
            tool_cases += 1

    avg_lat_s = (
        round((sum(latencies_ms) / len(latencies_ms)) / 1000.0, 2) if latencies_ms else 0.0
    )
    return {
        "traces_found": len(latencies_ms),
        "avg_latency_seconds": avg_lat_s,
        "total_tokens": total_tokens,
        "fallback_cases": fallback_cases,
        "repair_cases": repair_cases,
        "cases_using_live_tools": tool_cases,
    }


def run_sample_benchmark(
    *,
    max_workers: int = 4,
    reset_checkpoint: bool = False,
) -> int:
    """Run all 37 sample requests, validate dev_sample_output.csv, and report parity."""
    requests = sql_evidence.load_requests(mode="samples")
    case_ids = list(requests.keys())

    runner_main.run_batch(
        case_ids=case_ids,
        request_mode="samples",
        phase="dev",
        output_csv_path=config.DEV_SAMPLE_OUTPUT_CSV,
        checkpoint_path=config.SAMPLE_CHECKPOINT_PATH,
        events_path=config.DEV_USAGE_EVENTS_PATH,
        traces_dir=config.DEV_TRACES_DIR,
        max_workers=max_workers,
        reset_checkpoint=reset_checkpoint,
    )

    val_ok, val_errors = validate_output.validate_csv(
        config.DEV_SAMPLE_OUTPUT_CSV, mode="samples"
    )
    gold_csv = config.DATASET_DIR / "sample_output.csv"
    parity = _compare_sample_rows(config.DEV_SAMPLE_OUTPUT_CSV, gold_csv)
    trace_stats = _summarize_trace_metrics(case_ids, config.DEV_TRACES_DIR)

    report = {
        "validator_passed": val_ok,
        "validator_error_count": len(val_errors),
        "validator_errors": val_errors[:20],
        **parity,
        **trace_stats,
    }
    print("\n=== 37-SAMPLE BENCHMARK REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if val_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 37-sample baseline benchmark.")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--reset-checkpoint", action="store_true")
    args = parser.parse_args()
    return run_sample_benchmark(
        max_workers=args.max_workers,
        reset_checkpoint=args.reset_checkpoint,
    )


if __name__ == "__main__":
    raise SystemExit(main())
