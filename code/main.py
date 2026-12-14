"""CLI orchestration entrypoint for dev, sample benchmark, and 500-case scored runs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
import schemas  # noqa: E402
import telemetry  # noqa: E402
from agent import campaign_agent, llm_client  # noqa: E402
from evaluation import validate_output  # noqa: E402
from tools import sql_evidence  # noqa: E402


def _load_checkpoints(
    checkpoint_path: Path,
    *,
    expected_hash: str = config.PROMPT_CODE_HASH,
) -> dict[str, schemas.CampaignPlan]:
    """Load compatible checkpointed CampaignPlans; raise clearly on version mismatch."""
    ok, mismatches = validate_output.check_checkpoint_compatibility(
        checkpoint_path, expected_hash=expected_hash
    )
    if not ok:
        raise RuntimeError(
            f"Incompatible checkpoint file {checkpoint_path} (expected PROMPT_CODE_HASH={expected_hash}):\n"
            + "\n".join(mismatches[:10])
        )
    loaded: dict[str, schemas.CampaignPlan] = {}
    if not checkpoint_path.exists():
        return loaded
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            plan = schemas.CampaignPlan(**rec["plan"])
            loaded[plan.case_id] = plan
    return loaded


def _append_checkpoint(
    checkpoint_path: Path,
    lock: threading.Lock,
    result: campaign_agent.AgentRunResult,
) -> None:
    payload = {
        "case_id": result.plan.case_id,
        "prompt_code_hash": config.PROMPT_CODE_HASH,
        "validator_passed": result.validator_passed,
        "fallback_used": result.fallback_used,
        "repair_attempts": result.repair_attempts,
        "usage_summary": result.trace.get("usage_summary", {}),
        "plan": result.plan.model_dump(mode="json"),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with lock:
        with checkpoint_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


def run_batch(
    *,
    case_ids: list[str],
    request_mode: sql_evidence.RequestMode,
    phase: telemetry.PhaseType,
    output_csv_path: Path | None,
    checkpoint_path: Path | None,
    events_path: Path,
    traces_dir: Path,
    max_workers: int,
    reset_checkpoint: bool = False,
    display_total: int | None = None,
) -> tuple[list[schemas.CampaignPlan], dict[str, campaign_agent.AgentRunResult]]:
    """Run a list of cases concurrently with checkpointing and live progress."""
    if reset_checkpoint and checkpoint_path and checkpoint_path.exists():
        checkpoint_path.unlink()

    all_cached_plans: dict[str, schemas.CampaignPlan] = (
        _load_checkpoints(checkpoint_path) if checkpoint_path else {}
    )
    target_set = set(case_ids)
    cached_plans = {k: v for k, v in all_cached_plans.items() if k in target_set}
    pending_ids = [cid for cid in case_ids if cid not in cached_plans]

    tracker = telemetry.UsageTracker(events_path=events_path, run_id=f"{request_mode}_{phase}")
    nim_client = llm_client.NimChatClient()
    ckpt_lock = threading.Lock()
    results_by_id: dict[str, campaign_agent.AgentRunResult] = {}

    total = display_total or len(case_ids)
    done_count = len(cached_plans)
    if done_count:
        print(
            f"[resume] Loaded {done_count}/{total} compatible checkpoints from {checkpoint_path}",
            flush=True,
        )

    def _run_one(cid: str) -> campaign_agent.AgentRunResult:
        return campaign_agent.run_case(
            cid,
            mode=request_mode,
            client=nim_client,
            tracker=tracker,
            phase=phase,
            traces_dir=traces_dir,
        )

    t0_batch = time.perf_counter()
    if pending_ids:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            future_map = {pool.submit(_run_one, cid): cid for cid in pending_ids}
            for fut in as_completed(future_map):
                cid = future_map[fut]
                res = fut.result()
                results_by_id[cid] = res
                if checkpoint_path and not res.fallback_used:
                    _append_checkpoint(checkpoint_path, ckpt_lock, res)
                done_count += 1
                u = res.trace.get("usage_summary", {})
                tools_used = [t["tool_name"] for t in res.trace.get("live_tool_calls", [])]
                status_tag = (
                    "[FALLBACK-NOT-CHECKPOINTED]"
                    if res.fallback_used
                    else ("OK" if res.validator_passed else "FAIL")
                )
                print(
                    f"[{done_count}/{total}] {cid} -> {status_tag} | "
                    f"{u.get('latency_ms', 0)/1000.0:.1f}s | tok={u.get('total_tokens', 0)} | "
                    f"repairs={res.repair_attempts} | tools={tools_used}",
                    flush=True,
                )

    ordered_plans: list[schemas.CampaignPlan] = []
    for cid in case_ids:
        if cid in results_by_id:
            ordered_plans.append(results_by_id[cid].plan)
        else:
            ordered_plans.append(cached_plans[cid])

    if output_csv_path is not None:
        schemas.write_plans_csv(ordered_plans, output_csv_path)

    elapsed = time.perf_counter() - t0_batch
    print(f"Batch complete: {len(ordered_plans)} cases in {elapsed:.1f}s", flush=True)
    return ordered_plans, results_by_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CampaignAgent in dev, samples, or scored mode.")
    parser.add_argument(
        "--mode",
        choices=("dev", "samples", "scored"),
        default="dev",
        help="Execution mode.",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Case IDs for --mode dev or targeted --mode scored smoke check.",
    )
    parser.add_argument(
        "--dataset-mode",
        choices=("samples", "scored"),
        default="samples",
        help="Dataset table for --mode dev (default: samples).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=config.MAX_CONCURRENCY,
        help="Worker concurrency limit.",
    )
    parser.add_argument(
        "--reset-checkpoint",
        action="store_true",
        help="Delete existing checkpoint before starting.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional slice limit for --mode scored smoke check (saves checkpoints without overwriting root output.csv).",
    )
    args = parser.parse_args()

    if args.mode == "dev":
        target_ids = args.case_ids or ["case_01", "case_03", "case_11", "case_12", "case_636"]
        _, results = run_batch(
            case_ids=target_ids,
            request_mode=args.dataset_mode,
            phase="dev",
            output_csv_path=None,
            checkpoint_path=None,
            events_path=config.DEV_USAGE_EVENTS_PATH,
            traces_dir=config.DEV_TRACES_DIR,
            max_workers=args.max_workers,
        )
        all_ok = all(r.validator_passed for r in results.values())
        print("\n=== DEV RUN SUMMARY ===")
        for cid in target_ids:
            r = results[cid]
            u = r.trace["usage_summary"]
            print(
                json.dumps(
                    {
                        "case_id": cid,
                        "validator_passed": r.validator_passed,
                        "fallback_used": r.fallback_used,
                        "repair_attempts": r.repair_attempts,
                        "baseline_exact": r.trace["baseline_diff"]["matches_baseline_exact"],
                        "tools": [t["tool_name"] for t in r.trace["live_tool_calls"]],
                        "tokens": u["total_tokens"],
                        "latency_s": round(u["latency_ms"] / 1000.0, 2),
                    }
                )
            )
        return 0 if all_ok else 1

    if args.mode == "samples":
        from evaluation import evaluate_samples  # noqa: E402

        return evaluate_samples.run_sample_benchmark(
            max_workers=args.max_workers,
            reset_checkpoint=args.reset_checkpoint,
        )

    # --mode scored (500 production cases, or targeted --case-ids / --limit smoke check)
    requests = sql_evidence.load_requests(mode="scored")
    all_case_ids = list(requests.keys())
    if args.case_ids:
        unknown = [cid for cid in args.case_ids if cid not in requests]
        if unknown:
            raise ValueError(f"Unknown scored case_ids: {unknown}")
        target_ids = list(dict.fromkeys(args.case_ids))
        is_partial = len(target_ids) < len(all_case_ids)
    else:
        is_partial = args.limit is not None and args.limit < len(all_case_ids)
        target_ids = all_case_ids[: args.limit] if is_partial else all_case_ids
    out_csv = (
        config.TRACES_DIR / f"scored_smoke_{len(target_ids)}.csv"
        if is_partial
        else config.OUTPUT_CSV
    )
    run_batch(
        case_ids=target_ids,
        request_mode="scored",
        phase="production",
        output_csv_path=out_csv,
        checkpoint_path=config.SCORED_CHECKPOINT_PATH,
        events_path=config.USAGE_EVENTS_PATH,
        traces_dir=config.SCORED_TRACES_DIR,
        max_workers=args.max_workers,
        reset_checkpoint=args.reset_checkpoint,
        display_total=len(all_case_ids),
    )

    if is_partial:
        print(
            f"Scored partial smoke check complete ({len(target_ids)}/{len(all_case_ids)}). "
            f"Checkpoints saved to {config.SCORED_CHECKPOINT_PATH}; root output.csv untouched.",
            flush=True,
        )
        return 0

    ok, errs = validate_output.validate_csv(config.OUTPUT_CSV, mode="scored")
    print(f"Scored CSV Validation: {'PASS' if ok else 'FAIL'} ({len(errs)} errors)")
    if errs:
        for e in errs[:25]:
            print(f"  - {e}")

    main_events, dev_events = telemetry.load_combined_production_and_dev_events(
        config.USAGE_EVENTS_PATH
    )
    telemetry.write_usage_report(
        main_events,
        output_path=config.USAGE_REPORT_MD_PATH,
        production_request_count=len(all_case_ids),
        dev_events=dev_events,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
