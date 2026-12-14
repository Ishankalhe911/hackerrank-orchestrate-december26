"""Offline unit tests for NimChatClient and CampaignAgent using mocked HTTP transport."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import main  # noqa: E402
import schemas  # noqa: E402
import telemetry  # noqa: E402
from agent import campaign_agent, llm_client  # noqa: E402
from tools import metrics_engine, sql_evidence  # noqa: E402


def _make_nim_response(
    *,
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
    reasoning_tokens: int = 15,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


def _build_valid_plan_dict(case_id: str, mode: sql_evidence.RequestMode = "samples") -> dict[str, Any]:
    raw = sql_evidence.get_case_raw_performance(case_id, mode=mode)
    perf = metrics_engine.get_performance_and_limits(case_id, mode=mode)
    baseline = perf["deterministic_greedy_baseline"]
    dm = [
        campaign_agent._strip_optional_metric_fields(m)
        for m in perf["eligible_decision_metrics"]
    ]
    return {
        "case_id": case_id,
        "allocations_json": baseline["allocations"],
        "unallocated_budget_usd": baseline["unallocated_budget_usd"],
        "decision_metrics_json": dm,
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [
            {"source_id": case_id, "detail": "Request objective and budget limit."}
        ],
        "rationale": f"Allocated {raw['request']['objective']} across passing eligible placements.",
    }


def test_llm_client_strips_think_and_fences_and_retries_empty_content(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(
                200,
                json=_make_nim_response(
                    content="<think>unfinished reasoning consumed token budget",
                    completion_tokens=6144,
                    reasoning_tokens=6144,
                ),
            )
        return httpx.Response(
            200,
            json=_make_nim_response(
                content='<think>done</think>\n```json\n{"status":"ok"}\n```',
                completion_tokens=80,
                reasoning_tokens=50,
            ),
        )

    tracker = telemetry.UsageTracker(events_path=tmp_path / "events.jsonl", run_id="test_nim")
    client = llm_client.NimChatClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    res = client.chat_completion(
        [{"role": "user", "content": "hi"}],
        tracker=tracker,
        phase="dev",
        case_id="case_test",
        purpose="agent",
    )
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 8192
    assert calls[0]["temperature"] == 0.0
    assert calls[1]["max_tokens"] == 12288
    assert res.content == '{"status":"ok"}'
    events = tracker.events
    assert len(events) == 2
    assert events[0].purpose == "agent"
    assert events[1].purpose == "agent_max_tokens_retry"
    assert events[1].reasoning_tokens == 50


def test_campaign_agent_turn1_direct_answer_and_trace(tmp_path: Path) -> None:
    plan_dict = _build_valid_plan_dict("case_02", mode="samples")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_make_nim_response(
                content=f"<think>Verified metrics.</think>\n{json.dumps(plan_dict)}"
            ),
        )

    tracker = telemetry.UsageTracker(events_path=tmp_path / "dev_events.jsonl", run_id="dev1")
    client = llm_client.NimChatClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    result = campaign_agent.run_case(
        "case_02",
        mode="samples",
        client=client,
        tracker=tracker,
        phase="dev",
        traces_dir=tmp_path / "traces",
    )
    assert result.validator_passed is True
    assert result.fallback_used is False
    assert result.repair_attempts == 0
    assert result.trace_path.exists()
    saved = json.loads(result.trace_path.read_text(encoding="utf-8"))
    assert saved["case_id"] == "case_02"
    assert saved["usage_summary"]["llm_calls"] == 1
    assert saved["baseline_diff"]["matches_baseline_exact"] is True


def test_campaign_agent_tool_call_dispatch_to_recompute(tmp_path: Path) -> None:
    turn_count = 0
    observed_tool_msg: dict[str, Any] = {}
    valid_plan = _build_valid_plan_dict("case_03", mode="samples")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_count, observed_tool_msg
        turn_count += 1
        body = json.loads(request.content.decode("utf-8"))
        if turn_count == 1:
            assert body.get("tools")
            return httpx.Response(
                200,
                json=_make_nim_response(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_recomp_1",
                            "type": "function",
                            "function": {
                                "name": "recompute_allocation_with_overrides",
                                "arguments": json.dumps({"min_confirmed_outcomes": 5}),
                            },
                        }
                    ],
                ),
            )
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        assert tool_msgs
        observed_tool_msg = json.loads(tool_msgs[-1]["content"])
        return httpx.Response(
            200,
            json=_make_nim_response(content=json.dumps(valid_plan)),
        )

    client = llm_client.NimChatClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    result = campaign_agent.run_case(
        "case_03",
        mode="samples",
        client=client,
        phase="dev",
        traces_dir=tmp_path / "traces",
    )
    assert turn_count == 2
    assert observed_tool_msg["case_id"] == "case_03"
    assert "allocations_json" in observed_tool_msg
    assert result.trace["live_tool_calls"][0]["tool_name"] == "recompute_allocation_with_overrides"
    assert result.validator_passed is True


def test_campaign_agent_online_repair_loop_and_fallback(tmp_path: Path) -> None:
    valid_plan = _build_valid_plan_dict("case_02", mode="samples")
    broken_plan = dict(valid_plan)
    broken_plan["unallocated_budget_usd"] = int(valid_plan["unallocated_budget_usd"]) + 10

    # Part A: 1st response invalid budget -> repair prompt fixes it on 2nd response
    repair_bodies: list[dict[str, Any]] = []

    def handler_repair(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        repair_bodies.append(body)
        if len(repair_bodies) == 1:
            return httpx.Response(200, json=_make_nim_response(content=json.dumps(broken_plan)))
        return httpx.Response(200, json=_make_nim_response(content=json.dumps(valid_plan)))

    res_repaired = campaign_agent.run_case(
        "case_02",
        mode="samples",
        client=llm_client.NimChatClient(
            api_key="test-key", transport=httpx.MockTransport(handler_repair)
        ),
        phase="dev",
        traces_dir=tmp_path / "traces_repair",
    )
    assert res_repaired.repair_attempts == 1
    assert res_repaired.validator_passed is True
    assert res_repaired.fallback_used is False
    assert "Budget conservation failed" in repair_bodies[1]["messages"][-1]["content"]

    # Part B: All 3 attempts (initial + 2 repairs) fail -> deterministic fallback guarantees valid output
    fail_calls = 0

    def handler_always_fail(_request: httpx.Request) -> httpx.Response:
        nonlocal fail_calls
        fail_calls += 1
        return httpx.Response(200, json=_make_nim_response(content=json.dumps(broken_plan)))

    res_fallback = campaign_agent.run_case(
        "case_02",
        mode="samples",
        client=llm_client.NimChatClient(
            api_key="test-key", transport=httpx.MockTransport(handler_always_fail)
        ),
        phase="dev",
        traces_dir=tmp_path / "traces_fallback",
    )
    assert fail_calls == 3  # 1 initial + 2 repair turns
    assert res_fallback.repair_attempts == 2
    assert res_fallback.fallback_used is True
    assert res_fallback.validator_passed is True
    assert isinstance(res_fallback.plan, schemas.CampaignPlan)


def test_nim_429_global_cooldown_and_fallback_not_checkpointed(
    monkeypatch: Any, tmp_path: Path
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: sleeps.append(float(s)))
    llm_client.reset_global_429_cooldown()

    attempts = 0
    valid_plan = _build_valid_plan_dict("case_02", mode="samples")

    def handler_429(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "18"}, text="rate limited")
        return httpx.Response(200, json=_make_nim_response(content=json.dumps(valid_plan)))

    client = llm_client.NimChatClient(
        api_key="test-key",
        rpm_limit=18,
        max_attempts=8,
        transport=httpx.MockTransport(handler_429),
        enforce_pacing_with_mock=True,
    )
    res = client.chat_completion([{"role": "user", "content": "hi"}], case_id="case_02")
    assert attempts == 2
    assert json.loads(res.content)["case_id"] == "case_02"
    assert llm_client.get_global_429_cooldown_until() > 0.0
    assert any(s >= 18.0 for s in sleeps)
    llm_client.reset_global_429_cooldown()

    # Verify fallback_used=True is NOT written to checkpoint_path in main.run_batch
    ckpt_path = tmp_path / "checkpoints.jsonl"
    orig_nim_cls = llm_client.NimChatClient
    monkeypatch.setattr(
        main.llm_client,
        "NimChatClient",
        lambda: orig_nim_cls(
            api_key="test-key",
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json=_make_nim_response(content="not json"))
            ),
        ),
    )
    plans, results = main.run_batch(
        case_ids=["case_02"],
        request_mode="samples",
        phase="dev",
        output_csv_path=None,
        checkpoint_path=ckpt_path,
        events_path=tmp_path / "events.jsonl",
        traces_dir=tmp_path / "traces",
        max_workers=1,
    )
    assert len(plans) == 1
    assert results["case_02"].fallback_used is True
    assert results["case_02"].trace_path.exists()
    assert not ckpt_path.exists() or ckpt_path.read_text(encoding="utf-8").strip() == ""
