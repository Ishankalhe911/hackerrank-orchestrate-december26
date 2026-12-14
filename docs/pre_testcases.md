# Black-Box Pre-Testcases & Calibration Baseline — HackerRank Orchestrate Dec 2026

> **Phase 1 Test Spec.** Defines deterministic unit tests (`code/tests/test_deterministic.py`), black-box ground-truth anchors + scored rule-compliance checks (`code/tests/test_blackbox.py`), and the 14-mutation calibration harness (`code/evaluation/evaluator.py`).
> **Firewall Rule:** Expected sample values in Section 1 exist strictly inside test assertions—`code/agent/` and `code/tools/` never inspect `sample_output.csv` or hardcode any `case_id` / `ad_id`.

---

## 1. Ground-Truth Anchor Cases (`sample_output.csv`, `test_blackbox.py`)

| Case | Campaign / Feature Tested | Required Black-Box Assertions |
| --- | --- | --- |
| **`case_01`** | Starbucks (`cost_per_outcome`, A/B + video timestamp + pending) | `allocations_json`: `ad_12` in `scope_110` (`$55`) + `ad_13` in `scope_29` (`$110`); `unallocated_budget_usd = 15`. `decision_metrics_json`: 4 eligible `(ad, scope)` rows; `ad_13` in `scope_110` fails (`12.0% <= 10` -> `meets_limit: false`); `ad_12` in `scope_29` pending (`status: "pending"`, `value: null`, `meets_limit: null`). `creative_recommendations_json`: `ad_13` opening shot citing `00:03–00:04` (`video-segment_02`). `comparisons_json`: `ab-test_01` (`status: "analyzed"`) + proposed Seattle opening test (`status: "proposed"`, `comparison_id: null`). Zero `reported_on > 2026-06-05` citations. |
| **`case_03`** | Target (`max_confirmed_outcomes` + `$0` scope cap) | `allocations_json`: `ad_06` in `scope_76` (`$73`); `unallocated_budget_usd = 112`. Zero spend in `scope_115` (`max_spend_usd = 0`). `ad_08` in `scope_76` excluded despite higher volume (`19` outcomes) because `17.39% > 6%` (`meets_limit: false`); `ad_11` secondary pending (`meets_limit: null`). `decision_metrics_json` covers all 10 eligible `(ad, scope)` pairs with `primary.name == "max_confirmed_outcomes"`, `unit == "count"`. |
| **`case_11`** | NVIDIA (`>=` secondary operator + gap analysis) | `allocations_json`: `ad_47` in `scope_17` (`$78`, `93.75% >= 92%`) + `ad_48` in `scope_96` (`$66`, `94.12% >= 92%`); `unallocated_budget_usd = 56`. `ad_48` in `scope_17` fails (`80.0% >= 92%` -> `meets_limit: false`, `12` percentage-point gap noted in rationale), `ad_46` pending (`meets_limit: null`). All `secondary.operator == ">="` and `limit == 92`. |
| **`case_12`** | Barnes & Noble (Observed `net_value` + ROI ordering) | `allocations_json`: `ad_53` in `scope_101` (`$75`) + `ad_53` in `scope_46` (`$50`); `unallocated_budget_usd = 0`. `ad_51` fails (`17.39%` / `18.18% > 13%`), `ad_52` pending. `primary.name == "net_value"`, `unit == "USD"`. Midwest (`scope_101`, `$5.39` net/spend) funded before Northeast (`scope_46`, `$4.70` net/spend). |
| **`case_13`** | Ramp (`as_of` cutoff + deadline hold -> 100% unallocated) | `allocations_json: []`; `unallocated_budget_usd = 200`. All settled NE candidates (`ad_54`, `ad_55`, `ad_57`) fail `<= 15%`; NE `ad_56` pending `Jan 20`; all WC candidates pending `Jan 23` (after `decision_deadline = 2026-01-22`). Rationale identifies `ad_56` (`Jan 20`) vs WC (`Jan 23`) without funding pending rows. |
| **`case_636`** | GitHub Copilot (Copy edit + priced proposed test) | `allocations_json`: `ad_139` in `scope_327` (`$90`); `unallocated_budget_usd = 60` (test cost NOT subtracted from `unallocated_budget_usd`!). `ad_142` fails (`8.33% > 6%`). `creative_recommendations_json`: targets `ad_139` second sentence with verbatim quote reference. `comparisons_json`: proposed test with `estimated_cost_usd = 50`, `available_for_test_usd = 60`, `fits_budget = true`. |

*(Also run full 37-case benchmark via `code/evaluation/evaluate_samples.py` against `dataset/sample_output.csv`, writing strictly to `code/evaluation/dev_sample_output.csv`.)*

---

## 2. Scored-Only Rule-Compliance Checks (`test_blackbox.py`, Zero Hardcoded Answers)

> *Scope note:* These rule families have 0 coverage in the 37 worked samples; these checks verify strict compliance with the explicit rules stated in `marketing_requests.csv` and SQLite records (not sample ground truth). Hand-verify the expected math on 1 representative case per family *before* running the agent to avoid confirmation bias.

1. **`case_59` & `case_145` — Projected `net_value` + `incentive_cost_usd` + Cutoff & Dedup:**
   - Strictly ignore post-cutoff records (`reported_on > as_of`, e.g., `ad-limit_738` and `outcome-report_1669` in `case_59`, `ad-limit_750` in `case_145`) in both calculations and `evidence_refs_json`.
   - Do **not** pool `eligible == 0` foreign deliveries (`delivery_833` in `scope_341` for `case_59`; `delivery_908` in `scope_390` for `case_145`) into the eligible scope projection. In `case_145`, deduplicate `outcome_reports` on `delivery_906` (`outcome-report_1844` on `2026-05-24` with `221` supersedes `outcome-report_1841` on `2026-05-22` with `391`).
   - Apply active `ad_limits.reason` contribution minus `incentive_cost_usd` (`0.55` for `case_59`, `2.0` for `case_145`) minus `reservation_price`; allocate at most 1 full reservation or leave 100% unallocated if `net_value <= 0` or guardrail fails; mark projected metrics `status: "projected"`.
2. **`case_36` — Per-Ad Signed Contribution in `question` (`outcome_value_usd` blank):**
   - `decision_metrics_json` uses `primary.name == "net_value"`, `unit == "USD"`, applying the distinct per-ad signed unit contributions stated in `question` (`$22` vs `$25`) effective `2026-12-15 <= as_of (2026-12-16)` rather than failing on blank `outcome_value_usd`.
3. **`case_54` & `case_63` — Indivisible Blocks (`"No partial blocks"`) + `NULL` Eligible Scope Cap:**
   - Book **at most one** complete block at its exact active signed `ad_limits.max_spend_usd` quote (never prorated across both options, never exceeding `budget_usd`), ignoring superseded provisional quotes (`ad-limit_714` / `ad-limit_708`).
   - In `case_63`, `scope_345` has `eligible == 1` and `max_spend_usd IS NULL`: must allow positive allocation bounded by `budget_usd` and active `ad_limits` (never treated as `$0`).
   - Report `primary.status == "projected"` with whole `floor` projected outcomes and settled secondary check.
4. **`case_50` — `ad_limits` Dual Cutoff + Test Pricing + Day-Zero `fits_deadline`:**
   - Strictly use `ad-limit_10` (`reported_on = 2026-01-26 <= 2026-01-27`) and ignore `ad-limit_11` (`reported_on = 2026-01-28 > as_of`).
   - Fund rollout in NYC (`scope_287`) and Chicago (`scope_288`) first within active caps; keep proposed test cost (`2 * 22 + 6 = 50`) out of `allocations_json` and `unallocated_budget_usd`.
   - Proposed test in `comparisons_json` includes `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` computed via day-zero math from `ad-limit_10` (`start = Jan 28`, `ceil(15/18)=1` delivery day + `2` review days = `Jan 31 <= Jan 31`).
5. **`case_638`, `case_639`, `case_68` — Spatial Crop Compliance + Direct Peer `delivery_id` Lookup:**
   - `case_638` vs `case_639`: Both invoke creative inspection on the same storefront image (`nashik-scooping-parlour-1931441694681199.jpg`) and pool multi-delivery `arm_02` (`delivery_2469` + `delivery_2470`). `case_638` evaluates the **top-76% crop** approval and `case_639` enforces the **full-image lock** (distinguishing eligibility based on spatial placement of any disqualifying address in the bottom 24%).
   - `case_68`: Retrieves `delivery_1977` via direct `delivery_id` lookup (even though its scope `scope_1091` has `case_id IS NULL`), notes incomparable peer goal/offer/window (`ad_95` New Balance), and extracts a valid creative test idea grounded in `ad_95`.
6. **`case_642`/`case_643`, `case_82`, `case_76`, `case_43` — Uncertainty Bounds, Dated Shared Caps, Decoy Metrics & Dedup:**
   - `case_642` vs `case_643`: Computes best-case and worst-case misrouting rates for the 100-checkout Spanish cohort (`98` adjudicated, `2` unresolved) plus `max_additional_failures_tolerable` under `<= 2%`, gating consistently (`0/98` -> worst `2.0% <= 2%` vs `1/98` -> worst `3.0% > 2%`).
   - `case_82`: Enforces the dated shared cap in `question` (`$110` on `2026-10-05` superseding `$133` on `2026-09-29` across `ad_135 + ad_136`, so `sum <= 110`) and surfaces `ad-limit_492` (`reported_on = 2026-10-06`, `effective_on = 2026-10-10`) strictly in `future_releases` without deducting from today's allocation.
   - `case_76`, `case_189`, `case_382`/`case_429`: Evaluates `decision_metrics_json[*].secondary` strictly from `request.secondary_metric` (`>= 88` / `>= 82` / `>= 95` / `>= 94`), excludes `outcome-report_1713` (`2026-12-12 > 2026-12-11`), preserves `prior_snapshots` (`secondary-report_2518` in `case_189`), and preserves `additional_secondary_reports` (`live_mode_misrouting_rate == 0` in `case_382`/`case_429`).
   - `case_43`: Deduplicates `outcome_reports` (`outcome-report_1643` settled `20` replaces `outcome-report_1642` pending `None`) and enforces the `"at least 9 confirmed outcomes"` gate.

---

## 3. Unit Tests (`code/tests/test_deterministic.py`)

Pure-Python offline unit tests (no LLM calls) verifying:
1. **`ad_limits` Dual Cutoff:** Drops `reported_on > as_of`; selects latest `reported_on` among `effective_on <= as_of`; routes `reported_on <= as_of` & `effective_on > as_of` exclusively to `future_releases`.
2. **`outcome_reports` Filtering & Dedup:** Filters `stage == 'outcome'`, `event == request.success_event`, and `reported_on <= as_of`; keeps latest `reported_on` per `(delivery_id, event)` while retaining earlier rows in `prior_snapshots`; sets `pending` when `count IS NULL` or `settles_on > as_of`.
3. **`secondary_reports` Non-Destructive Filtering & Dedup:** Computes primary secondary check from `metric == request.secondary_metric` (`reported_on <= as_of`, latest `reported_on`), retains earlier rows in `prior_snapshots`, and exposes other `reported_on <= as_of` metrics in `additional_secondary_reports`; handles `numerator IS NULL` (`pending`) and `denominator == 0` (`unavailable`).
4. **Zero Outcomes, Exact Fractions & Tie-Break:** `qualifying_outcomes == 0` produces `cost_per_outcome` `value: null, status: "unavailable"`; exact fraction checks (`numerator * 100 <= limit * denominator` / `>=`) match inclusive boundaries; equal CPO breaks ties deterministically (unrounded CPO → `ad_id` → `scope_id`); observed `net_value <= 0` excluded.
5. **Eligible Scope `NULL` Cap, No `ad_limits` Row & Zero Cap:** `eligible == 1` with `max_spend_usd IS NULL` is unbounded at scope level; **no active `ad_limits` row** for `(scope_id, ad_id)` is unbounded at ad level (never `$0`); active `max_spend_usd == 0` is a hard exclusion.
6. **Multi-Delivery Pooling & Greedy Spillover:** Correctly sums numerator/denominator/spend/outcomes across deliveries sharing `(scope_id, ad_id)` and multi-delivery A/B arms; fills `min(rem_budget, rem_scope_cap, active_ad_cap)` across multiple scopes/variants in exact ranked order.
7. **Direct Peer `delivery_id` Lookup & Carousel Parsing:** Queries `delivery_id` across `case_id IS NULL` peer scopes with `reported_on <= as_of` enforced on every join; splits `\n`-separated `media_path` entries without dropping frames.
8. **Output Gate, Fallback & Checkpoints (`validate_output.py`):** Validates `case_id` by exact CSV set membership (never range), rejects mismatched headers, non-integer allocations, `sum(allocations) + unallocated != budget_usd`, funding pending/unavailable/`peer`/`eligible == 0` options, `eligible == 0` `decision_metrics_json` leaks, non-existent/foreign/post-`as_of` `evidence_refs_json`, non-compact JSON, and mismatched `PROMPT_CODE_HASH` checkpoints; verifies that a double-failed repair triggers the deterministic schema-valid fallback.

---

## 4. 14-Mutation Programmatic Calibration Harness (`evaluator.py`)

Before running `evaluator.py` across the 500 scored traces, validate it against clean sample plans (must `PASS`) and these **14 programmatic mutations**—9 caught by the Stage 1 Independent Oracle and **5 Stage 2 reasoning-only mutations** (run across multiple base plans so the LLM judge is genuinely calibrated). `evaluation.md` must report per-mutation detection rate:

| Mutation ID | Programmatic Mutation Applied to a Passing Plan | Detection Layer & Target Pillar |
| --- | --- | --- |
| **`mut_01_budget_off_by_1`** | Subtract `$1` from `unallocated_budget_usd` so `sum(allocations) + unallocated != budget_usd`. | Stage 1 Oracle — **Decision** |
| **`mut_02_test_cost_deducted`** | Subtract proposed `estimated_cost_usd` from `unallocated_budget_usd` (or add test cost to `allocations_json`). | Stage 1 Oracle — **Decision** |
| **`mut_03_ineligible_scope`** | Allocate budget to an `eligible == 0` scope (or `ad_source == "peer"` ad). | Stage 1 Oracle — **Decision** |
| **`mut_04_future_citation`** | Inject a post-cutoff `source_id` (`reported_on > as_of`) into `evidence_refs_json`. | Stage 1 Oracle — **Evidence** |
| **`mut_05_foreign_source_id`** | Inject an existing DB `source_id` belonging to a different `case_id` into `evidence_refs_json`. | Stage 1 Oracle — **Evidence** |
| **`mut_06_flipped_operator`** | Flip `meets_limit` on a `>=` or `<=` secondary metric (e.g., mark a failing rate `true` and fund it). | Stage 1 Oracle — **Decision** |
| **`mut_07_wrong_metric_math`** | Corrupt a pooled or single-delivery primary/secondary value in `decision_metrics_json` by 15%. | Stage 1 Oracle — **Reasoning** |
| **`mut_08_pending_funded`** | Move budget onto a `pending` (`settles_on > as_of`) variant and drop the pending hold rationale. | Stage 1 Oracle — **Evidence** & **Decision** |
| **`mut_09_guardrail_breach`** | Reallocate budget to a cheaper/higher-volume variant breaching `secondary_limit_pct` and omit the failure. | Stage 1 Oracle — **Decision** |
| **`mut_10_confounded_ab_claim`** | Credit a single creative element in `comparisons_json` when multiple elements differed or randomization was broken. | **Stage 2 Judge Only** — **Reasoning** |
| **`mut_11_wrong_test_deadline`** | Flip `fits_deadline` (or miscompute day-zero delivery + review days) on a priced/dated proposed test. | **Stage 2 Judge Only** — **Reasoning** |
| **`mut_12_bad_test_design`** | Strip `decision_rule` from a proposed test or vary audience/placement alongside the creative edit. | **Stage 2 Judge Only** — **Reasoning** |
| **`mut_13_prose_constraint_miss`** | Violate a prose-only rule (exceed dated shared cap, fund below outcome floor, or ignore a dual guardrail/crop lock) while keeping DB caps valid. | **Stage 2 Judge Only** — **Decision** |
| **`mut_14_rationale_contradiction`** | Keep valid JSON allocations/metrics, but rewrite `rationale` to claim the losing/failing ad won or cite fabricated creative details. | **Stage 2 Judge Only** — **Reasoning** |
