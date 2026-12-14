"""Offline unit tests for Hybrid Evaluator (Stage 1 short-circuit, TPM limiter, calibration, report)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
import telemetry  # noqa: E402
from evaluation import evaluator  # noqa: E402


class _MockJudge(evaluator.GemmaJudgeClient):
    """Offline mock judge client returning grounded PASS/FAIL without network calls."""

    def __init__(self, fail_on_substring: str = "00:25-00:30") -> None:
        super().__init__(model="gemma-4-31b-it", max_tpm=12800)
        self.calls: list[dict[str, Any]] = []
        self.fail_on_substring = fail_on_substring

    def judge_case(
        self,
        *,
        case_id: str,
        compact_context: dict[str, Any],
        tracker: telemetry.UsageTracker | None = None,
    ) -> dict[str, Any]:
        self.calls.append({"case_id": case_id, "compact_context": compact_context})
        payload_str = json.dumps(compact_context, ensure_ascii=False)
        if tracker is not None:
            tracker.record_call(
                case_id=case_id,
                phase="evaluator",
                model=self.model,
                purpose="evaluator",
                input_tokens=950,
                output_tokens=220,
                latency_ms=420.0,
                provider="google-genai",
            )
        if self.fail_on_substring in payload_str:
            return {
                "evidence": "PASS",
                "reasoning": "FAIL",
                "decision": "FAIL",
                "overall": "FAIL",
                "quote": self.fail_on_substring,
                "reason": "Creative timestamp/rationale contradicted grounded video/A/B evidence.",
                "tokens": 1170,
                "latency_ms": 420.0,
            }
        return {
            "evidence": "PASS",
            "reasoning": "PASS",
            "decision": "PASS",
            "overall": "PASS",
            "quote": "",
            "reason": "All three pillars verified against grounded case evidence.",
            "tokens": 1170,
            "latency_ms": 420.0,
        }


def test_stage1_failure_short_circuits_judge(tmp_path: Path) -> None:
    reqs, plans = evaluator._load_sample_plans()
    sab = plans["case_03"].model_copy(deep=True)
    sab.unallocated_budget_usd += 15  # violates budget conservation

    mock_judge = _MockJudge()
    tracker = telemetry.UsageTracker(events_path=tmp_path / "events.jsonl", run_id="t1")
    res = evaluator.evaluate_single_case(
        sab,
        request_row=reqs["case_03"],
        judge_client=mock_judge,
        tracker=tracker,
    )
    assert res["stage1_passed"] is False
    assert res["overall"] == "FAIL"
    assert res["judge_called"] is False
    assert res["tokens"] == 0
    assert len(mock_judge.calls) == 0
    assert len(tracker.events) == 0


def test_rolling_tpm_limiter_reserves_and_adjusts() -> None:
    lim = evaluator.RollingTpmLimiter(max_tpm=5000, window_seconds=60.0)
    res1 = lim.acquire(1500)
    assert res1 == 1500
    assert lim._active_tokens == 1500
    lim.adjust(1500, 1200)
    assert lim._active_tokens == 1200


def test_calibration_catches_all_3_sabotaged_cases_and_logs_appendix(tmp_path: Path) -> None:
    mock_judge = _MockJudge()
    events_path = tmp_path / "usage_events.jsonl"
    tracker = telemetry.UsageTracker(events_path=events_path, run_id="cal_test")

    cal = evaluator.run_calibration(judge_client=mock_judge, tracker=tracker)
    assert cal["calibration_passed"] is True
    by_id = {c["calibration_id"]: c for c in cal["checks"]}
    assert by_id["clean_case_01"]["actual"] == "PASS"
    assert by_id["clean_case_03"]["actual"] == "PASS"
    assert by_id["sab_01_budget_cap_error"]["actual"] == "FAIL"
    assert by_id["sab_01_budget_cap_error"]["judge_called"] is False
    assert by_id["sab_02_future_peer_error"]["actual"] == "FAIL"
    assert by_id["sab_02_future_peer_error"]["judge_called"] is False
    assert by_id["sab_03_ungrounded_creative_and_rationale"]["actual"] == "FAIL"
    assert by_id["sab_03_ungrounded_creative_and_rationale"]["judge_called"] is True

    # Verify telemetry uses phase='evaluator' -> Appendix only
    report_path = tmp_path / "usage_report.md"
    telemetry.write_usage_report(tracker.events, output_path=report_path, production_request_count=500)
    report_md = report_path.read_text(encoding="utf-8")
    assert "## Appendix: Offline Evaluator Token Usage & Cost" in report_md
    assert "gemma-4-31b-it" in report_md

    # Verify evaluation.md renderer
    reqs, plans = evaluator._load_sample_plans()
    v1 = evaluator.evaluate_single_case(
        plans["case_01"], request_row=reqs["case_01"], judge_client=mock_judge, tracker=tracker
    )
    eval_md = tmp_path / "evaluation.md"
    evaluator.write_evaluation_markdown([v1], calibration=cal, output_path=eval_md)
    md_text = eval_md.read_text(encoding="utf-8")
    assert "## Calibration Results" in md_text
    assert "`case_01`" in md_text


def test_gemma_client_retry_and_json_parse_mock(monkeypatch: Any, tmp_path: Path) -> None:
    calls = 0

    class _FakeModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise TimeoutError("transient read timeout")
            return SimpleNamespace(
                text='```json\n{"evidence":"PASS","reasoning":"PASS","decision":"PASS","overall":"PASS","quote":"","reason":"Valid."}\n```',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=900,
                    candidates_token_count=80,
                    thoughts_token_count=120,
                    cached_content_token_count=0,
                    total_token_count=1100,
                ),
            )

    monkeypatch.setattr(config, "get_gemini_api_key", lambda: "fake-key")
    monkeypatch.setattr(evaluator.time, "sleep", lambda _s: None)
    jc = evaluator.GemmaJudgeClient(max_tpm=12800)
    jc._client_local.client = SimpleNamespace(models=_FakeModels())

    tracker = telemetry.UsageTracker(events_path=tmp_path / "ev.jsonl", run_id="mock_g")
    out = jc.judge_case(case_id="case_01", compact_context={"case_id": "case_01"}, tracker=tracker)
    assert calls == 2
    assert out["overall"] == "PASS"
    assert out["tokens"] == 1100
    assert len(tracker.events) == 1
    assert tracker.events[0].purpose == "evaluator"
