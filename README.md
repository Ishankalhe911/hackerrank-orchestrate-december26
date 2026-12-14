# Are the Campaigns Working? — Campaign Budget Agent
 
HackerRank Orchestrate, December 2026.
A tool-using LLM/VLM agent that recommends which ads to fund, where to run them, and how to split each client's budget, plus a standalone evaluator that audits every plan.
 
- **Agent:** one decision agent with four tools, backed by deterministic SQL retrieval, cutoff filtering, deduplication, exact arithmetic and an online hard-gate verifier.
- **Evaluator:** a separate per-case, three-pillar auditor (Evidence, Reasoning, Decision) with an independent oracle and a mutation-based calibration gate.
- **Output:** `output.csv` with 500 plans, plus `evaluation/evaluation.md` and `evaluation/usage_report.md`.
 
> Placeholders marked `<TODO>` must be filled in before submission.
 
---
 
## 1. Repository layout
 
```text
<repo-root>/
├── AGENTS.md
├── log.txt                      # append-only dev transcript (not zipped into code.zip)
├── output.csv                   # generated: 500 scored rows only
├── dataset/                     # read-only inputs
└── code/                        # zipped into code.zip
    ├── README.md
    ├── requirements.txt
    ├── .env.example             # template only, never ship a real .env
    ├── main.py                  # CLI: --mode dev | samples | scored
    ├── config.py                # model IDs, pricing, concurrency, retry cap, PROMPT_CODE_HASH
    ├── schemas.py               # Pydantic v2 models for the full output_json.md contract
    ├── telemetry.py             # UsageTracker around every LLM/VLM call
    ├── tools/
    │   ├── sql_evidence.py      # SQLite queries enforcing cutoff and dedup rules
    │   ├── metrics_engine.py    # exact math, pooling, baseline ranking
    │   └── creative_inspector.py# disk-cached VLM inspection of the 88 media files
    ├── agent/
    │   ├── prompts.py           # decision prompts, no hardcoded case/ad IDs
    │   └── campaign_agent.py    # agent loop + online hard-gate verifier
    ├── traces/                  # scored agent traces, checkpoints, media cache
    ├── evaluation/
    │   ├── validate_output.py   # CSV / JSON / budget / ID / cutoff gate
    │   ├── evaluate_samples.py  # dev benchmark against the 37 worked samples
    │   ├── evaluator.py         # per-case 3-pillar evaluator + calibration
    │   ├── evaluation.md        # generated: 500 verdicts
    │   └── usage_report.md      # generated: tokens and cost
    └── tests/
        ├── test_deterministic.py
        └── test_blackbox.py
```
 
---
 
## 2. Setup
 
Requirements: Python `<TODO: version>`, API access to `<TODO: provider(s)>`.
 
```bash
cd code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add your own keys; .env is never packaged
```
 
Configuration lives in `config.py` and environment variables: decision model, VLM model, optional separate evaluator-judge model, token pricing table, concurrency, timeout/backoff, `MAX_VERIFY_RETRIES = 1`, and `PROMPT_CODE_HASH`.
 
---
 
## 3. Run commands
 
From the repository root:
 
| Goal | Command |
| --- | --- |
| Run specific cases (fast iteration) | `python3 code/main.py --mode dev --case-ids <id> [<id> ...]` |
| Run the 37 samples and benchmark them | `python3 code/main.py --mode samples` (writes `code/evaluation/dev_sample_output.csv`, then runs `evaluate_samples.py`) |
| Generate the scored submission | `python3 code/main.py --mode scored` (writes `output.csv` and `code/evaluation/usage_report.md`) |
| Validate `output.csv` | `python3 code/evaluation/validate_output.py` |
| Run the evaluator | `python3 code/evaluation/evaluator.py` `<TODO: flags>` (writes `code/evaluation/evaluation.md`) |
| Unit and black-box tests | `pytest code/tests` |
 
Only `--mode scored` writes the root `output.csv`. `output.csv` is never edited by hand.
 
Scored runs are checkpointed per case to `code/traces/scored_checkpoints.jsonl`, so an interrupted run resumes without re-spending tokens. Each checkpoint carries a `PROMPT_CODE_HASH`, and resume refuses to mix checkpoints from different prompt or code versions.
 
---
 
## 4. How the agent works
 
### 4.1 Inputs
 
One plan per row of `dataset/marketing_requests.csv` (500 rows). `case_id` finds the scopes, `scope_id` finds deliveries, `campaign_id` finds the brief. Case IDs are validated by exact set membership against the CSV, never by numeric range (the ID range has gaps and contains sample IDs).
 
Numeric rules (`budget_usd`, `secondary_operator`, `secondary_limit_pct`, `outcome_value_usd`, `incentive_cost_usd`) are read only from CSV columns, never scraped from the question text.
 
### 4.2 Four tools
 
| Tool | Purpose |
| --- | --- |
| `get_case_brief_and_scopes(case_id)` | Request row, campaign brief, all scopes (eligible and ineligible), ads and media paths, active ad limits and `future_releases` |
| `get_performance_and_limits(case_id)` | Deduplicated outcomes and secondary metrics, pooled per `(ad, scope)`, computed metrics and statuses, deterministic greedy baseline, diagnostic flags |
| `get_comparisons_and_video_segments(case_id, ref_delivery_id?)` | Completed A/B tests with full verbatim assignment details, video segment metrics, direct peer-delivery lookup |
| `inspect_creative_media(ad_ids, focus_question?)` | Cached full-asset VLM extraction, plus live targeted re-query for crops, UI wording or exact timestamps |
 
### 4.3 Temporal cutoff and deduplication (deterministic)
 
- **Everything is filtered by `reported_on <= as_of`.** Later records never influence metrics or citations.
- **`ad_limits`:** active only if `reported_on <= as_of` and `effective_on <= as_of`. Latest `reported_on` wins per `(scope_id, ad_id)`. Rows reported but not yet effective go to `future_releases` and are never deducted. `max_spend_usd` is the authoritative cap; `0` is a hard exclusion.
- **Scopes:** `max_spend_usd IS NULL` on an eligible scope means unbounded, never `$0`.
- **Outcomes:** `stage == 'outcome'` and `event == success_event`. Latest snapshot is active, earlier ones are kept as `prior_snapshots`. Funnel rows are diagnostic only.
- **Secondary metrics:** computed strictly from the requested metric. Other metrics are preserved in `additional_secondary_reports`, which supports dual guardrails.
- **Pooling:** multi-delivery `(ad, scope)` pairs and multi-delivery A/B arms are summed (spend, outcomes, numerator, denominator) before any rate or cost is divided.
 
### 4.4 Metrics
 
- `cost_per_outcome` = `round(spend / outcomes, 2)`; zero outcomes gives `null` with status `unavailable`.
- `max_confirmed_outcomes` = observed outcomes; indivisible blocks book at most one block at its exact quote with `floor` projected outcomes.
- `net_value` = observed, per-ad signed contribution from the request text, or projected full-budget reservation minus incentive cost and price.
- Secondary `meets_limit` uses exact fractions (`numerator * 100 <= limit * denominator`, or `>=`), never round-then-compare. Boundaries are inclusive.
- Statuses: `confirmed`, `pending`, `unavailable`, `partial_window`, `projected`. Pending gives `value: null` and `meets_limit: null`.
- The deterministic greedy baseline ranks passing candidates, breaks ties on unrounded value, then `ad_id`, then `scope_id`, and allocates `min(rem_budget, rem_scope_cap, active_ad_cap)`.
 
### 4.5 How comparisons are used
 
- **Completed tests (`status: analyzed`):** the agent reads the full `assignment_method`, `changed_element` and `held_fixed`, pools multi-delivery arms, and reports primary and secondary results for each arm, which arm met the limit, and what is pending. A single creative element gets credit only when randomization is clean and everything else was held fixed. Otherwise the result is attributed to the full ad and a clean single-variable follow-up is proposed.
- **Proposed tests (`status: proposed`):** `comparison_id: null`, with arms, what varies, what is held fixed, and a `decision_rule` on both metrics. When prices are given: `estimated_cost_usd = 2 * media_per_arm + setup_fees`, `available_for_test_usd` is the budget left after rollout, plus `fits_budget`. When a result deadline is given, `fits_deadline` uses day-zero arithmetic (delivery days from recipients per arm and assignments per day, plus review days). Test costs never enter `allocations_json` or `unallocated_budget_usd`.
- **Peer ads:** looked up directly by `delivery_id`. They are mined for creative ideas, but their performance is used as a benchmark only when goal, audience, offer and measurement window match. Peer ads are never funded.
- **Video:** segment timestamps are measured from `00:00` of the original linked video.
 
### 4.6 Prose rules read by the LLM
 
Handled via prompts (no regex over the question text): `Account note:` directives, outcome sample floors, dated shared multi-ad caps, worst-case uncertainty bounds, dual guardrails, language checks on both ad copy and scope language, test timing, and crop/asset-lock verification.
 
### 4.7 Online hard-gate verifier (pure Python)
 
Run on every plan, with at most one targeted repair pass:
 
1. Schema conformity.
2. Budget conservation: `sum(allocations) + unallocated == int(budget_usd)` (integers, rollout only).
3. Every funded pair is eligible, a campaign ad, has primary status `confirmed` or `projected`, `meets_limit == true` (unless grounded in a prior-snapshot prose rule), `active_cap > 0`, and is within scope and ad caps.
4. `decision_metrics_json` contains all and only eligible `(ad, scope)` pairs.
5. Every `source_id` exists, has `reported_on <= as_of`, and belongs to this case (or its explicit `ref_delivery_id`).
6. `null` / `0` / `[]` integrity.
7. Soft baseline diff (non-blocking): deviations and under-allocation are recorded in the trace for the evaluator to audit.
 
---
 
## 5. Output format
 
`output.csv` has exactly these columns in this order:
 
```text
case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale
```
 
UTF-8, LF line endings, 500 data rows in input order. Each `_json` cell is a compact single-line JSON array (`[]` when empty, `null` for pending, `0` for a measured zero).
 
---
 
## 6. Evaluator
 
`code/evaluation/evaluator.py` reviews one case at a time (never batched) and produces one PASS/FAIL verdict per case across three pillars.
 
**Stage 1: independent deterministic audit (all cases).** An independent pandas/SQL oracle inside the evaluator, which does not call `metrics_engine.py`, recomputes spend, outcomes, secondary rates, active caps and the greedy baseline. It also checks tool-trace completeness, temporal leakage, budget reconciliation, eligibility, valid case-owned citations, unexplained under-allocation, and creative-reference sanity (timestamps within segment bounds).
 
**Stage 2: per-case LLM judge (all cases).** Scores Evidence, Reasoning (metric math, A/B and pooling claims, creative grounding, test design, cost and timing) and Decision (objective, eligibility, budget, secondary limit, prose overrides). The judge must quote contradicting evidence before it may emit FAIL.
 
**Calibration gate (mandatory before the full run).** The evaluator must PASS the clean sample plans and FAIL each of 10 programmatic mutations, with the per-mutation detection rate written to `evaluation.md`:
 
| Mutation | What changes |
| --- | --- |
| `mut_01_budget_off_by_1` | unallocated reduced by $1 |
| `mut_02_test_cost_deducted` | test cost subtracted from unallocated or added to allocations |
| `mut_03_ineligible_scope` | funds an ineligible scope or peer ad |
| `mut_04_future_citation` | cites a record after `as_of` |
| `mut_05_foreign_source_id` | cites a record from another case |
| `mut_06_flipped_operator` | flips `meets_limit` and funds it |
| `mut_07_wrong_metric_math` | corrupts a metric by 15% |
| `mut_08_pending_funded` | funds a pending option |
| `mut_09_guardrail_breach` | funds a variant breaching the secondary limit |
| `mut_10_ungrounded_creative` | fabricated timestamp or unsupported single-element credit |
 
`evaluation.md` contains the summary, the calibration table, and 500 per-`case_id` verdicts.
 
---
 
## 7. Testing
 
- `tests/test_deterministic.py`: offline unit tests (no LLM): cutoffs, dedup, exact fractions and boundaries, zero outcomes, tie-breaks, NULL and zero caps, pooling and spillover, peer lookup and carousel parsing, and the output gate.
- `tests/test_blackbox.py`: six ground-truth anchors from the worked samples (`case_01`, `case_03`, `case_11`, `case_12`, `case_13`, `case_636`) and scored-only rule-compliance checks.
- `evaluate_samples.py`: full 37-sample benchmark.
 
The scored-only checks cover rule families with no coverage in the 37 samples (projected reservations, indivisible blocks, uncertainty bounds, dated shared caps, crop rules, peer lookup). They verify compliance with the stated rules, not sample ground truth.
 
**Firewall:** `code/agent/` and `code/tools/` never read `sample_output.csv` or any test expectation file, and contain no hardcoded `case_id`, `ad_id` or `scope_id`.
 
---
 
## 8. Token usage and cost
 
`telemetry.py` wraps every LLM and VLM call (decision, repair, live media queries, media-cache builds, evaluator judge) and tags each as `production` or `evaluator`. `evaluation/usage_report.md` is generated from the final 500-case production run only (per-request averages divide by 500) and lists providers, models, call counts, input/output/total tokens, and estimated total and per-request cost with a per-model breakdown. Evaluator usage appears in a separate appendix. Media-cache builds are cached on disk, keyed by file path and hash.
 
---
 
## 9. Nondeterminism and reproducibility
 
- Retrieval, cutoffs, dedup, metrics, baseline ranking and the verifier are deterministic.
- LLM and VLM calls may vary between runs even at low temperature: expect differences in rationale wording, creative briefs and proposed test wording. Allocations should be stable where the deterministic baseline applies; prose-rule cases rely on LLM judgement and may vary. `<TODO: temperature / seed settings used>`
- Media extractions are cached, so VLM output is stable across reruns.
- Checkpoint resume refuses to mix prompt/code versions.
 
---
 
## Benchmark & Evaluation (`v1` Baseline)

Evaluated across all **500** marketing campaign decision cases using a two-stage harness (`code/evaluation/evaluator.py`): a deterministic SQLite oracle (Stage 1) paired with a `gemini-3.5-flash-lite` judge (Stage 2).

| Metric | v1 Baseline |
| :--- | :---: |
| **Overall Automated Pass Rate** | **464 / 500 (92.8%)** |
| **Confirmed Budget Allocation Accuracy** | **499 / 500 (99.8%)** |
| **Stage 1 Deterministic Failures** | **6** *(5 invalid `source_id` strings, 1 oracle export filter edge case)* |
| **Stage 2 Judge Failures** | **30** *(23 real agent bugs, 7 evaluator/judge false positives)* |

* **Top finding:** 79% of real agent bugs (22/28) trace to three missing deterministic guardrails (`len(varied) == 1` on proposed tests, single valid `creative_recommendations.source_id`, and video-segment timestamp bounds).
* **Full 36-case post-mortem & v2 roadmap:** [docs/evaluation_baseline_500.md](docs/evaluation_baseline_500.md)
## 11. Packaging
 
```bash
# macOS / Linux, from the repository root
(cd code && zip -r ../code.zip . -x '__pycache__/*' '*/__pycache__/*' '.venv/*' '*/.venv/*' 'node_modules/*' '*/node_modules/*' '.env')
```
 
Submission files: `code.zip` (includes both evaluation reports), `output.csv`, and `chat_transcript.zip` (`log.txt` + `agent-trace.zip`). Exclude `.env`, `dataset/`, `docs/`, `dev_sample_output.csv` and nested zip archives. No API keys or credentials in any submitted file.
 

