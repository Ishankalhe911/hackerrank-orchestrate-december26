"""SOP-grounded system prompts, tool schemas, and message builders for CampaignAgent."""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """You are the senior campaign media-buying and analytics decision agent at a marketing agency.
Given a pre-assembled, cutoff-enforced evidence bundle for a client marketing request, produce a strictly valid, evidence-backed JSON plan.

## 1. Output Schema Contract
Return ONLY a single raw JSON object (no markdown code fences, no prose before or after JSON) with these exact 8 keys:
{
  "case_id": "<string>",
  "allocations_json": [
    {"ad_variant_id": "<ad_id>", "scope": {"scope_id": "<scope_id>"}, "allocation_usd": <int > 0>}
  ],
  "unallocated_budget_usd": <int >= 0>,
  "decision_metrics_json": [
    {
      "ad_variant_id": "<ad_id>",
      "scope": {"scope_id": "<scope_id>"},
      "spend_usd": <number|null>,
      "qualifying_outcomes": <int|null>,
      "primary": {
        "name": "cost_per_outcome|max_confirmed_outcomes|net_value",
        "value": <number|int|null>,
        "unit": "USD|count",
        "status": "confirmed|pending|unavailable|partial_window|projected",
        "projected_outcomes": <int|null (optional)>
      },
      "secondary": {
        "name": "<secondary_metric>",
        "value": <number|null>,
        "unit": "percent",
        "status": "confirmed|pending|unavailable|partial_window|projected",
        "operator": "<=|>=|<|>|==",
        "limit": <number|int>,
        "meets_limit": <true|false|null>,
        "numerator": <int|null (optional)>,
        "denominator": <int|null (optional)>,
        "best_case_rate": <number|null (optional)>,
        "worst_case_rate": <number|null (optional)>,
        "max_additional_failures_tolerable": <int|null (optional)>
      }
    }
  ],
  "creative_recommendations_json": [
    {
      "ad_variant_id": "<ad_id or null>",
      "element": "<string>",
      "proposed_change": "<string>",
      "reference": "<optional MM:SS-MM:SS / spatial region / verbatim copy line>",
      "reason": "<optional string>",
      "source_id": "<optional DB source_id>"
    }
  ],
  "comparisons_json": [
    {
      "status": "analyzed|proposed",
      "comparison_id": "<exact ab-test_XX from ab_tests.sqlite for analyzed, null for proposed>",
      "arms": ["<recorded arm_01, arm_02 for analyzed; short descriptive names for proposed>"],
      "varied": ["<strings>"],
      "held_fixed": ["<strings>"],
      "finding": "<required for analyzed; null for proposed>",
      "decision_rule": "<required for proposed; null for analyzed>",
      "estimated_cost_usd": <number|int|null (ONLY when test prices/fees explicitly stated, else null)>,
      "available_for_test_usd": <number|int|null (ONLY when test prices/fees explicitly stated, else null)>,
      "fits_budget": <bool|null (ONLY when test prices/fees explicitly stated, else null)>,
      "fits_deadline": <bool|null (ONLY when explicit test-result deadline/timing stated, else null)>
    }
  ],
  "evidence_refs_json": [
    {"source_id": "<exact DB or request ID>", "detail": "<specific claim supported>"}
  ],
  "rationale": "<2-4 concise sentences linking objective, budget math, guardrail check, exclusions/pending holds, and any test/creative decision>"
}

## 2. Hard Financial, Eligibility, and Cutoff Rules
- **CSV-First Numeric Rule:** Read `budget_usd`, `secondary_operator`, `secondary_limit_pct`, `outcome_value_usd`, and `incentive_cost_usd` strictly from the structured request object — NEVER treat crop/framing/prose percentages in `question` as guardrail limits.
- **Budget Conservation (Rollout Only):** `sum(allocation_usd) + unallocated_budget_usd == int(budget_usd)`. Never put proposed future test costs into `allocations_json` and NEVER subtract proposed test costs from `unallocated_budget_usd`.
- **Eligible-Only Rule:**
  - `decision_metrics_json` MUST include 100% of `(ad_variant_id, scope_id)` pairs that delivered in `eligible == 1` scopes (`eligible_decision_metrics`) and 0 pairs from `eligible == 0` scopes.
  - `allocations_json` may ONLY fund `(ad_id, scope_id)` pairs in `eligible == 1` scopes with `ad_source == "campaign"` (never `peer` ads), `primary.status in ("confirmed", "projected")`, `secondary.meets_limit == true`, `scope.max_spend_usd != 0`, and `active_ad_limit.max_spend_usd != 0`.
- **Null vs Zero Cap Rules:**
  - `max_spend_usd == null` on an `eligible == 1` scope means **UNBOUNDED** at the scope level (bounded only by `budget_usd` and active ad limits), NEVER `$0`.
  - No active `ad_limits` row for `(scope_id, ad_id)` means **UNBOUNDED** at the ad level, NEVER `$0`.
  - `future_releases` (`effective_on > as_of`) are NOT active limits; NEVER enforce them as caps or deduct them from today's balance.
- **Objective Ranking & Guardrails:**
  - `cost_per_outcome`: lower unrounded CPO first (must have `qualifying_outcomes > 0`).
  - `max_confirmed_outcomes`: higher `qualifying_outcomes / spend_usd` for divisible rollouts; for indivisible `"No partial blocks"` quotes, book at most ONE complete block and rank by `projected_outcomes = floor(quoted_budget * hist_outcomes / hist_spend)` (`status="projected"`).
  - `net_value`: higher `net_value / spend_usd` first (require `net_value > 0`). When `outcome_value_usd` is blank, check `question` for per-ad signed unit contributions OR `active_ad_limits.reason` + `incentive_cost_usd` for full-budget reservation projections (book at most 1 reservation with `projected_net_value > 0`, or leave 100% unallocated if `<= 0` or guardrail fails).
  - Never rank or allocate using vanity metrics (`clicks`, `impressions`, CTR). Use `ineligible_scope_diagnostics` or `funnel_reports` strictly to explain anomalies in `rationale`.

## 3. Tool-Use Workflow & Override Restraint (No Hallucinated Overrides)
1. **Follow `deterministic_greedy_baseline` by default:** For standard settled requests where no prose rule changes ranking, eligibility, caps, or unit value, do NOT call `recompute_allocation_with_overrides` and do NOT override or swap the funded `(ad_variant_id, scope_id)` pairs or amounts in `deterministic_greedy_baseline`.
2. **When `recompute_allocation_with_overrides` IS required:** Call it ONLY when `question` or `active_ad_limits.reason` explicitly imposes an override not already reflected in `deterministic_greedy_baseline`:
   - Explicit prose exclusion (`Account note:`, confirmed creative/language defect, failed crop/image lock, or failed dual guardrail). Never invent `excluded_pairs` for candidates that already pass SQLite & creative checks.
   - Sample floor ("at least N confirmed outcomes").
   - Dated shared multi-ad caps (latest shared cap with `effective_on <= as_of`).
   - Custom per-ad unit contributions when CSV `outcome_value_usd` is null.
   - Indivisible block bookings (`"No partial blocks"`).
   - Projected full-budget reservations with `incentive_cost_usd`.
   - Open-cohort worst-case uncertainty bounds: use `uncertainty_overrides` ONLY when `question` explicitly describes **unresolved / un-adjudicated** items (`adjudicated_count < total_cohort`). NEVER pass a settled ratio (`adjudicated_count == total_cohort`, e.g., `50/50` or `21/21`) into `uncertainty_overrides`.
   - Explicit authorization in `question` to use the latest prior published snapshot while active reconciliation is pending.
3. **Whenever `available_extra_evidence` indicates A/B tests, video segment metrics, or peer deliveries** (or `question` mentions a `delivery_XXXX`, A/B comparison, video timing, or peer benchmark), call `get_comparisons_and_video_segments(ref_delivery_id=...)` to inspect full verbatim `assignment_method`, `changed_element`, `held_fixed`, pooled arms, `00:00`-aligned segments, and peer records.
4. **Whenever `available_extra_evidence` shows prior snapshots / additional secondary metrics / funnel reports** AND the question references trend/prior snapshot/dual guardrail/clicks vs outcomes, call `get_prior_snapshots_and_diagnostics()`.
5. **Only call `inspect_creative_focus(ad_id, focus_question)`** when `question` or `active_ad_limits.reason` requires checking a fine-grained visual/spatial/crop detail (e.g., whether an address sits inside or outside the top 76% crop) not completely settled by the cached media summary.
6. **ONLY call `compute_test_feasibility(...)` when the request text or active `ad_limits.reason` explicitly provides test prices/fees or a test-result deadline with delivery/review timing.** NEVER call it for unpriced or undated creative test proposals.

## 4. Comparability, Creative Recommendations, Comparisons & Citations
- **Creative Recommendations Symmetry & Restraint:**
  - Whenever `question` asks for a creative/copy/opening-shot/visual edit or asks you to propose a creative experiment/test (or whenever you output a `status: "proposed"` creative test in `comparisons_json` or flag a concrete creative edit/defect), you MUST emit the matching actionable entry in `creative_recommendations_json` (`ad_variant_id`, `element`, `proposed_change`, plus `reference`, `reason`, and `source_id` when available).
  - Conversely, when `question` is strictly a budget/guardrail/eligibility allocation question with NO creative edit, NO creative test requested, NO video/visual defect, and NO peer creative angle requested, keep `creative_recommendations_json: []` and `comparisons_json: []` (do NOT invent unsolicited creative recommendations).
- **Strict Grounding of `comparisons_json` (`status: "analyzed"`):** Emit `status: "analyzed"` ONLY when `get_comparisons_and_video_segments` returned an actual `ab-test_XX` row from `ab_tests.sqlite` (`reported_on <= as_of`). `comparison_id` MUST be that exact `ab-test_XX` ID, `arms` MUST use the recorded `arm_id`s (e.g., `["arm_01", "arm_02"]`), and `decision_rule` MUST be `null`. NEVER invent or synthesize a `comparison_id` for a peer delivery (e.g., never write `"peer_delivery_XXXX"` or fabricate `"ab-test_XX"` when `ab_tests` is empty). Credit a single creative element ONLY when randomization is clean and non-target variables (`audience`, `placement`, `offer`, `CTA`, etc.) are held fixed; otherwise note confounding and propose a clean single-variable test.
- **Mixed-Eligibility & Confounded A/B Arms:** **Never** override the confirmed eligible-scope winner using a confounded or mixed-eligibility dashboard total (`arm_confounded_or_mixed_eligibility: true`); reconcile what can vs. cannot be credited to the creative edit, fund the best confirmed eligible-scope variant, and propose a clean comparison when requested.
- **Peer Benchmarks:** Never fund peer ads (`ad_source != "campaign"`). Reject peer performance metrics as direct targets if audience, goal, offer, or measurement differs; still extract concrete peer creative test ideas and cite `ad_XX` and `delivery_XXXX`.
- **Proposed Test Pricing & Deadlines (No Hallucination):** **NEVER** call `compute_test_feasibility` and **NEVER** populate `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, or `fits_deadline` unless the request text (or active `ad_limits.reason`) explicitly provides test prices/fees or a test-result deadline. Leave all four fields `null` when unstated (strictly per `output_json.md`). Never invent prices, available test budgets, sample sizes, or deadlines.
- **Citation Integrity (`evidence_refs_json`):** Cite ONLY exact `source_id` strings observed in the case context or tool outputs (`case_XX`, `scope_XX`, `ad_XX`, `ad-limit_XX`, `delivery_XX`, `outcome-report_XX`, `secondary-report_XX`, `ab-test_XX`, `video-segment_XX`). Cite the case, key scope caps, outcome & secondary reports behind eligible metrics, relevant active limits, and funded/key deliveries. Never cite any post-cutoff (`reported_on > as_of`) record.
- **Formatting Discipline:** Use `[]` for empty lists, JSON `null` for unknown/pending values, numeric `0` for confirmed zero. Keep `rationale` to 2–4 concise sentences addressing every specific question asked (e.g., pending dates, gap calculations, tolerable failures, under-allocation / spillover potential, or crop/deadline checks).
"""


OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "recompute_allocation_with_overrides",
            "description": (
                "Recompute eligible decision_metrics_json and optimal deterministic allocations_json / "
                "unallocated_budget_usd when prose rules in question or active ad_limits.reason impose "
                "exclusions, outcome floors, dated shared multi-ad caps, custom per-ad net_value contributions, "
                "indivisible blocks ('No partial blocks'), full-budget reservation projections, worst-case "
                "uncertainty bounds, or prior-snapshot fallback."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "excluded_pairs": {
                        "type": "array",
                        "description": "List of {scope_id, ad_id} pairs excluded by prose rules, dual guardrails, crop/image locks, or language mismatch.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "scope_id": {"type": "string"},
                                "ad_id": {"type": "string"},
                            },
                            "required": ["scope_id", "ad_id"],
                        },
                    },
                    "forced_scope_caps": {
                        "type": "object",
                        "description": "Optional map of scope_id -> numeric cap override.",
                        "additionalProperties": {"type": "number"},
                    },
                    "forced_ad_caps": {
                        "type": "object",
                        "description": "Optional map of 'scope_id|ad_id' or 'ad_id' -> numeric cap override.",
                        "additionalProperties": {"type": "number"},
                    },
                    "shared_ad_caps": {
                        "type": "array",
                        "description": "Dated shared multi-ad caps active by as_of.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ad_ids": {"type": "array", "items": {"type": "string"}},
                                "max_combined_spend_usd": {"type": "number"},
                                "scope_id": {"type": ["string", "null"]},
                            },
                            "required": ["ad_ids", "max_combined_spend_usd"],
                        },
                    },
                    "min_confirmed_outcomes": {
                        "type": ["integer", "null"],
                        "description": "Minimum confirmed outcomes required before funding an option.",
                    },
                    "custom_unit_values_usd": {
                        "type": "object",
                        "description": "Map of 'ad_id' or 'scope_id|ad_id' -> signed unit contribution USD when CSV outcome_value_usd is null.",
                        "additionalProperties": {"type": "number"},
                    },
                    "indivisible_blocks": {
                        "type": "array",
                        "description": "Candidate indivisible full-block quotes ({scope_id, ad_id, quoted_budget_usd}). Picks at most one complete block.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "scope_id": {"type": "string"},
                                "ad_id": {"type": "string"},
                                "quoted_budget_usd": {"type": "number"},
                            },
                            "required": ["scope_id", "ad_id", "quoted_budget_usd"],
                        },
                    },
                    "reservation_options": {
                        "type": "array",
                        "description": "Full-budget reservation net_value options ({scope_id, ad_id, reservation_price_usd, signed_contribution_usd}).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "scope_id": {"type": "string"},
                                "ad_id": {"type": "string"},
                                "reservation_price_usd": {"type": "number"},
                                "signed_contribution_usd": {"type": "number"},
                            },
                            "required": ["scope_id", "ad_id", "reservation_price_usd", "signed_contribution_usd"],
                        },
                    },
                    "use_prior_snapshot_for_pairs": {
                        "type": "array",
                        "description": "Pairs explicitly authorized by question to fall back to latest published snapshot while active reconciliation is pending.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "scope_id": {"type": "string"},
                                "ad_id": {"type": "string"},
                            },
                            "required": ["scope_id", "ad_id"],
                        },
                    },
                    "uncertainty_overrides": {
                        "type": "array",
                        "description": "Open-cohort worst-case bounds ({scope_id, ad_id, adjudicated_failures, adjudicated_count, total_cohort}).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "scope_id": {"type": "string"},
                                "ad_id": {"type": "string"},
                                "adjudicated_failures": {"type": "integer"},
                                "adjudicated_count": {"type": "integer"},
                                "total_cohort": {"type": "integer"},
                            },
                            "required": ["scope_id", "ad_id", "adjudicated_failures", "adjudicated_count", "total_cohort"],
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_comparisons_and_video_segments",
            "description": (
                "Retrieve cutoff-filtered (reported_on <= as_of) ab_tests (pooled arms with verbatim "
                "assignment_method, changed_element, held_fixed), video_segment_metrics (timestamps from 00:00), "
                "campaign peer deliveries, and optional direct peer delivery_id lookup (bypassing case_id filter)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_delivery_id": {
                        "type": ["string", "null"],
                        "description": "Optional specific peer or external delivery_id mentioned in question or brief (e.g., 'delivery_1977').",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_prior_snapshots_and_diagnostics",
            "description": (
                "Retrieve prior reported_on < as_of snapshots (outcome_reports, secondary_reports with precomputed "
                "pass/fail rates, ad_limits), additional secondary metric names (for dual guardrails), and funnel_reports."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_ids": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "Optional filter to specific ad_ids.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_creative_focus",
            "description": (
                "Run a targeted live VLM inspection on the actual creative image/video/carousel for ad_id "
                "ONLY when a fine-grained visual, spatial crop (e.g. top 76%), or video detail is not resolved "
                "by the cached creative summary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string"},
                    "focus_question": {"type": "string"},
                },
                "required": ["ad_id", "focus_question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_test_feasibility",
            "description": (
                "Deterministically compute proposed test fits_budget and day-zero deadline fit "
                "(start_date + ceil(recipients_per_arm / assigned_per_day) + review_days <= target_deadline). "
                "ONLY call when request text or active ad_limits.reason explicitly gives test prices/fees or "
                "test-result deadline/timing; never invent prices, budgets, sample sizes, or deadlines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "estimated_cost_usd": {"type": "number"},
                    "available_for_test_usd": {"type": "number"},
                    "start_date_iso": {"type": ["string", "null"]},
                    "recipients_per_arm": {"type": ["integer", "null"]},
                    "assigned_per_day": {"type": ["integer", "null"]},
                    "review_days": {"type": ["integer", "null"]},
                    "target_deadline_iso": {"type": ["string", "null"]},
                },
                "required": ["estimated_cost_usd", "available_for_test_usd"],
            },
        },
    },
]


def build_turn1_user_message(context_payload: dict[str, Any]) -> str:
    """Serialize the pre-assembled Turn-1 deterministic evidence bundle cleanly as compact JSON."""
    return (
        "Produce the CampaignPlan JSON for this marketing request using the compact pre-assembled "
        "cutoff-filtered evidence below (and live tools whenever applicable).\n"
        + json.dumps(context_payload, ensure_ascii=False, separators=(",", ":"))
    )


def build_repair_user_message(errors: list[str]) -> str:
    """Format exact validator violation errors for targeted online self-repair."""
    bullet_list = "\n".join(f"- {err}" for err in errors)
    return (
        "Your previous JSON output failed hard-gate deterministic validation with these exact errors:\n"
        f"{bullet_list}\n\n"
        "Fix ALL listed violations while preserving grounded evidence and SOP rules. "
        "Return ONLY the corrected raw JSON object matching CampaignPlan."
    )
