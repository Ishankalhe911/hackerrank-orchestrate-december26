# Standard Operating Procedure (SOP) — HackerRank Orchestrate Dec 2026

> **Phase 1 Frozen Contract.** Grounded directly in `problem_statement.md`, `SUBMISSION.md`, `AGENTS.md`, `agent_trace_instructions.md`, `dataset/output_json.md`, `dataset/output.csv`, and verified schemas/conventions from `dataset/`.

---

## 1. Mission & Scope
- **Input Corpus:** 30 campaign briefs (`dataset/campaign_briefs/*.md`), 8 SQLite databases (`ads`, `case_scopes`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`), 88 creative media assets in `dataset/media/` (`60 .jpg`, `28 .mp4`), 37 dev samples (`dataset/sample_marketing_requests.csv` + `dataset/sample_output.csv`), and **500 scored requests** (`dataset/marketing_requests.csv`, exact CSV set membership, zero overlap with samples).
- **Non-Negotiable Principle:** Build a **single tool-using LLM/VLM decision agent** backed by deterministic SQL retrieval, cutoff filtering, deduplication, exact arithmetic, and hard-gate validation. Do **not** build a purely deterministic/regex solver, and do **not** hardcode `case_id`s, `ad_id`s, or sample labels.

---

## 2. Output Contract (`output.csv`)

### 2.1 File-Level Contract
- **Path:** `<repo-root>/output.csv` (strictly reserved for the **500 scored requests**; dev/sample runs write only to `code/evaluation/dev_sample_output.csv`).
- **Generation Rule:** Produced strictly by running `code/main.py` (`--mode scored`). Never edit, patch, or post-process `output.csv` by hand.
- **Encoding & Structure:** UTF-8, LF (`\n`) line endings, exact 8-column header matching `dataset/output.csv`, **500 data rows** validated by exact set membership against `dataset/marketing_requests.csv` (never by numeric range, because scored IDs have gaps and sample IDs sit inside the numeric span):
  ```text
  case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale
  ```
- **JSON Discipline:** Every `_json` cell is a compact single-line JSON array of objects (`separators=(",", ":")`). Use `[]` for empty lists, JSON `null` for pending/undefined values, and numeric `0` for confirmed measured zeros.

### 2.2 Column Schemas & Budget Conservation
1. **`allocations_json`**:
   - Objects: `{"ad_variant_id": "<ad_id>", "scope": {"scope_id": "<scope_id>"}, "allocation_usd": <int>}`.
   - Every funded `(ad_id, scope_id)` must belong to a scope with `eligible == 1`, use a campaign ad (`ad_source == "campaign"`; never fund `peer` ads), have `primary.status in ("confirmed", "projected")`, have `secondary.meets_limit == true` (unless explicitly authorized by a prior-snapshot prose rule), have `active_cap > 0`, and obey active scope & ad caps.
   - `allocation_usd` and `unallocated_budget_usd` must be **non-negative integers** satisfying:
     $$\sum \text{allocation\_usd} + \text{unallocated\_budget\_usd} = \text{int}(\text{budget\_usd})$$
   - **Test-Cost Separation Rule:** `allocations_json` and `unallocated_budget_usd` reflect **rollout allocations only**. Never put proposed future test spend into `allocations_json` and never subtract proposed test costs from `unallocated_budget_usd`.
2. **`decision_metrics_json`**:
   - **Scope Filter Rule (37/37 verified on samples):** Include **100%** of `(ad_id, scope_id)` pairs that delivered in `eligible == 1` scopes, and **0** pairs from `eligible == 0` scopes.
   - Object shape:
     - `ad_variant_id`, `scope: {"scope_id": "<scope_id>"}`
     - Optional context counts when available: `spend_usd`, `qualifying_outcomes`
     - `primary`: `{"name": "<cost_per_outcome|max_confirmed_outcomes|net_value>", "value": <number|null>, "unit": "<USD|count>", "status": "<confirmed|pending|unavailable|partial_window|projected>"}` (plus optional `projected_outcomes` when `status == "projected"`)
     - `secondary`: `{"name": "<secondary_metric>", "value": <number|null>, "unit": "percent", "status": "<confirmed|pending|unavailable|partial_window|projected>", "operator": "<=|>=|...>", "limit": <number>, "meets_limit": <true|false|null>}` (optional `numerator`, `denominator`, `best_case_rate`, `worst_case_rate`, `max_additional_failures_tolerable` when uncertainty bounds apply).
   - **All 5 Statuses:**
     - `confirmed`: settled report available by `as_of` with valid non-zero denominator.
     - `pending`: report has `count IS NULL` / `numerator IS NULL` or `settles_on > as_of` (set `value: null`, `meets_limit: null`).
     - `unavailable`: missing report by `as_of` or `denominator == 0` / `qualifying_outcomes == 0` for `cost_per_outcome` (set `value: null`, `meets_limit: null` if secondary).
     - `partial_window`: available report covers only part of the measurement window.
     - `projected`: forecast from fixed booking quotes / discrete reservations.
3. **`creative_recommendations_json`**:
   - Objects: `ad_variant_id` (`string | null` — `null` only for a brand-new creative brief with no base variant), `element`, `proposed_change`, plus `reference` (exact `MM:SS–MM:SS` video timestamp from original video start, image spatial region/detail, or verbatim copy line), `reason`, and `source_id` where applicable.
4. **`comparisons_json`**:
   - Completed test: `status: "analyzed"`, `comparison_id` (exact `ab-test_XX`), `arms` (list of exact `arm_XX` IDs), `varied` (list of strings), `held_fixed` (list of strings), `finding` (explicit primary & secondary numbers/counts for each arm, secondary pass/fail, pending status, multi-delivery pooling notes, and whether multi-element confounding blocks single-element attribution).
   - Proposed test: `status: "proposed"`, `comparison_id: null`, `arms` (short descriptive arm names), `varied`, `held_fixed`, `decision_rule` (exact primary & secondary threshold for switching). When prices/quotes exist, add `estimated_cost_usd` (`2 * media_per_arm + setup_fees`), `available_for_test_usd` (unallocated balance after rollout), `fits_budget` (`bool`), and—only when a test result deadline is specified—`fits_deadline` (`bool`), plus sample size & timing feasibility notes.
5. **`evidence_refs_json`**:
   - Objects: `{"source_id": "<id>", "detail": "<claim supported>"}`.
   - `source_id` must use exact DB/request primary keys (`case_XX`, `scope_XX`, `ad_XX`, `ad-limit_XX`, `delivery_XX`, `outcome-report_XX`, `secondary-report_XX`, `ab-test_XX`, `video-segment_XX`), must exist in the DB and belong to this `case_id` (or its explicit `ref_delivery_id`), and **must never reference any record with `reported_on > as_of`**.
6. **`rationale`**:
   - Concise 2–4 sentence explanation linking the objective, budget reconciliation, secondary guardrail check, key exclusions/pending holds, and any creative/test decision.

---

## 3. Deterministic Retrieval, Temporal Cutoff & Deduplication Rules

### 3.1 `case_scopes` Rules
- Join `case_scopes` by `case_id`. Surface all rows (`eligible == 1` and `eligible == 0`) with full dimensions (`country`, `region`, `audience`, `platform`, `channel`, `device`, `os`, `language`, `age_band`) to the agent.
- **`max_spend_usd IS NULL` on `eligible == 1` scopes:** Means **unbounded at the scope level** (bounded only by `budget_usd` and active `ad_limits`), **never** `$0`.

### 3.2 `ad_limits` Dual-Date Cutoff & Precedence
- **Temporal Cutoff:** Discard any `ad_limits` row with `reported_on > as_of`.
- **Active Limits:** Require **both** `reported_on <= as_of` **and** `effective_on <= as_of`.
  - When multiple rows exist for `(scope_id, ad_id)`, select the latest `reported_on` (breaking ties by latest `effective_on`, then row order), superseding earlier provisional limits.
- **Future Scheduled Releases:** Rows with `reported_on <= as_of` **and** `effective_on > as_of` are **not** active limits. Surface them separately in `future_releases` context only; never enforce them as caps or subtract them from today's budget.
- Use `max_spend_usd` as the authoritative dollar cap (`max_spend_usd == 0` is a hard exclusion, not a soft flag). **No active `ad_limits` row** for an eligible `(scope_id, ad_id)` means **unbounded at the ad level** (bounded only by scope cap and `budget_usd`), never `$0`. Always preserve `remaining_capacity` and the **full verbatim `reason`** (contains signed block quotes, finance contribution terms, test arm minimums, setup fees, recipient pools, daily throughput, and review-lag formulas).

### 3.3 `outcome_reports` Filtering & Deduplication
- Filter `stage == 'outcome'`, `event == request.success_event`, **and** `reported_on <= as_of`. (Separate `stage == 'funnel'` rows may be shown as context to explain vanity vs. qualifying-outcome discrepancies, never used as qualifying outcomes.)
- Deduplicate per `(delivery_id, event)` by taking the **latest `reported_on`** (`<= as_of`) as the active snapshot, while preserving any earlier `reported_on <= as_of` rows in a compact read-only `prior_snapshots` list.
- If the latest row has `count IS NULL` or `settles_on > as_of`, mark outcome `status = "pending"`.

### 3.4 `secondary_reports` Filtering & Deduplication
- Compute `decision_metrics_json[*].secondary` strictly from rows where `metric == request.secondary_metric` **and** `reported_on <= as_of`, taking the **latest `reported_on`** per `(delivery_id, metric)`.
- **Non-destructive context preservation:** Do **not** discard other metrics or earlier snapshots on the same delivery—return latest `reported_on <= as_of` rows for other metric names in a separate read-only `additional_secondary_reports` list (required for dual-guardrail requests such as `live_mode_misrouting_rate == 0`), and keep earlier `reported_on <= as_of` rows for the requested metric in a compact read-only `prior_snapshots` list (required when a request explicitly authorizes using the last published snapshot while reconciliation is pending).
- If the latest row for the requested metric has `numerator IS NULL` or `settles_on > as_of`, mark secondary `status = "pending"`, `value = null`, `meets_limit = null`. If `denominator == 0`, mark `status = "unavailable"`.

### 3.5 Multi-Delivery Pooling & Greedy Spillover Allocation
- **Pooling:** When an `(ad_id, scope_id)` pair has multiple deliveries (or an A/B arm has multiple `delivery_id`s), sum `spend_usd`, `qualifying_outcomes`, `numerator`, and `denominator` across those deliveries **before** dividing rates/CPO.
- **Greedy Rollout Baseline:** Rank eligible `(ad_id, scope_id)` pairs that pass the secondary limit (confirmed):
  - `cost_per_outcome`: ascending unrounded `spend_usd / qualifying_outcomes` (deterministic tie-break: `ad_id`, then `scope_id`)
  - `net_value`: descending `net_value / spend_usd` (require `net_value > 0`)
  - `max_confirmed_outcomes`: descending `qualifying_outcomes / spend_usd` (outcomes per dollar) for normal divisible rollouts; descending raw `projected_outcomes` strictly for indivisible `"No partial blocks"` bookings (tie-break: `ad_id`, then `scope_id`)
  - Allocate iteratively with within-scope spillover:
    $$\text{alloc} = \min(\text{rem\_budget}, \text{rem\_scope\_cap}, \text{active\_ad\_cap})$$
    respecting `0` caps and any shared multi-ad caps.

---

## 4. Metric & Projection Formulas

> *Verification scope:* Observed `cost_per_outcome`, observed `net_value`, observed `max_confirmed_outcomes`, and inclusive `<=`/`>=` guardrails are verified 37/37 against `dataset/sample_output.csv`. Scored-only formulas (projected reservations, indivisible blocks, uncertainty bounds) follow the exact prose specifications inside `dataset/marketing_requests.csv`.

1. **Cost Per Outcome (`cost_per_outcome`, `USD`)**:
   - If `qualifying_outcomes > 0`: `round(spend_usd / qualifying_outcomes, 2)`, `status = "confirmed"`.
   - If `qualifying_outcomes == 0`: `value = null`, `status = "unavailable"`.
2. **Maximum Confirmed Outcomes (`max_confirmed_outcomes`, `count`)**:
   - Standard: observed `qualifying_outcomes` (`status = "confirmed"`).
   - **Indivisible Block Bookings (`"No partial blocks"`):** Book **at most one** complete block at its exact active `ad_limits.max_spend_usd` quote (no proration). Project whole outcomes:
     $$\text{projected\_outcomes} = \left\lfloor \frac{\text{quoted\_budget}}{\text{historical\_spend}} \times \text{historical\_outcomes} \right\rfloor$$
     Report `status = "projected"` and check eligibility using the settled historical secondary rate.
3. **Net Value (`net_value`, `USD`)**:
   - **Observed (`outcome_value_usd` provided):** $\text{net\_value} = \text{round}(\text{qualifying\_outcomes} \times \text{outcome\_value\_usd} - \text{spend\_usd}, 2)$, ranked by $\text{net\_value} / \text{spend\_usd}$.
   - **Per-Ad Signed Contribution in `question` (`outcome_value_usd` blank):** Apply each ad's stated signed contribution per qualifying unit from the request text (verify effective date $\le \text{as\_of}$).
   - **Projected Full-Budget Reservations (`incentive_cost_usd` provided):** Book at most one full-budget reservation option; leave 100% unallocated if neither option passes the secondary guardrail or yields positive net value ($\le 0$):
     $$\text{projected\_outcomes} = \left\lfloor \text{reservation\_price} \times \frac{\text{historical\_outcomes}}{\text{historical\_spend}} \right\rfloor$$
     $$\text{net\_value} = \text{projected\_outcomes} \times (\text{signed\_contribution} - \text{incentive\_cost\_usd}) - \text{reservation\_price}$$
     Read `signed_contribution` from active `ad_limits.reason` (`reported_on <= as_of` and `effective_on <= as_of`), mark `status = "projected"`, and check the settled historical secondary rate.
4. **Combinatorial Fixed Bundles:** When a signed media plan specifies fixed non-proratable standalone and overlapping bundle options, evaluate feasible combinations subject to SQLite scope/ad caps, overlap exclusion, combined secondary rate, and any per-market secondary cap stated in `question`.
5. **Secondary Rate & Inclusive Thresholds (`<=` / `>=`):**
   - Display value: $\text{rate} = \text{round}(100.0 \times \text{numerator} / \text{denominator}, 2)$.
   - Evaluate `meets_limit` using exact fraction arithmetic (never round-then-compare): `numerator * 100 <= limit * denominator` for `<=`; `numerator * 100 >= limit * denominator` for `>=`.

---

## 5. LLM-Read Prose Rules (No Brittle Regex Over `question`)

- **CSV-First Numeric Rule:** Always read `budget_usd`, `secondary_operator`, `secondary_limit_pct`, `outcome_value_usd`, and `incentive_cost_usd` strictly from the CSV columns—never regex-scrape percentages from `question` (e.g., `"top 76% of the image"` is a crop rule, not a metric limit).
- **Prose Directives Enforced by System Prompts:**
  - `Account note:` directives (e.g., *"Recommend a follow-up creative test for ad_XX only if the current cohort has a settled count of zero"*; *"Use the available room in each approved market..."*).
  - **Outcome Sample Floors:** *"Require at least N confirmed outcomes before funding an unproven option"* $\implies$ gate out candidates below $N$ confirmed outcomes.
  - **Dated Shared Multi-Ad Caps:** When `question` specifies shared cap revisions effective on dates across multiple ads (e.g., `ad_135` + `ad_136`), apply only the **latest shared cap with `effective_on <= as_of`** across their combined rollout sum.
  - **Worst-Case Uncertainty Bounds:** When a cohort has unresolved items (e.g., $k$ adjudicated failures in $m$ adjudicated out of fixed denominator $N$, with $u = N - m$ unresolved where each can add at most 1 failure), compute `best_case_rate` ($100 \times k / N$), `worst_case_rate` ($100 \times (k + u) / N$), and `max_additional_failures_tolerable` ($\lfloor \text{limit} \times N / 100 \rfloor - k$); withhold funding if `worst_case_rate` breaches the limit.
  - **Dual Guardrails:** Enforce secondary constraints stated in prose alongside the CSV secondary limit (e.g., *"Require zero live-mode misroutes"* alongside `>= 94%` first-attempt share; per-market cap alongside combined cap).
  - **Language Comparisons:** Check **both** `ads.ad_copy` language and `case_scopes.language` (and trafficking approvals) before authorizing spend or attributing translation lift.
  - **Test Timing (`fits_deadline`):** Parse delivery capacity (`recipients_per_arm`, `available_per_arm`, `assigned_per_day`) and `review_days` from `ad_limits.reason` / `question` and apply day-zero arithmetic: $\text{delivery\_days} = \lceil \text{recipients\_per\_arm} / \text{assigned\_per\_day} \rceil$, $\text{result\_date} = \text{start\_date} + \text{delivery\_days} + \text{review\_days}$, comparing $\text{result\_date} \le \text{target\_date}$.
  - **Original-Video Playback Bounds & Cropped/Locked Assets:** Measure video segments from `00:00` of the linked original video; inspect uncropped full assets first and verify proposed crop percentages (e.g., top 76%) or asset locks before recommending rollout.

---

## 6. Comparability & Creative Rules
- **No Vanity Optimization:** Never fund or rank on clicks, CTR, or impressions when qualifying outcomes or secondary limits decide eligibility; use funnel metrics only to diagnose drop-off or answer reconciliation questions.
- **Breakdown Explanations (`eligible == 0` & Dimensions):** When asked *"which breakdown matters"*, compare across region, placement, OS/device, language, or age band (including `eligible == 0` diagnostic context) while keeping `decision_metrics_json` strictly `eligible == 1`.
- **A/B Attribution Discipline:** Inspect full verbatim `assignment_method`, `changed_element`, and `held_fixed`. Credit a single creative element **only** when randomization is clean and all other elements (audience, placement, offer, CTA, asset/copy) were held fixed; when multiple elements changed or assignment overlapped/pooled unevenly, attribute only at full-variant level and propose a clean single-variable follow-up.
- **Peer Benchmarks:** Query peer `delivery_id` directly (`delivery_report` without `case_id` filter) while still enforcing `reported_on <= as_of` on every joined table (`outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`). Never fund `ad_source != "campaign"` ads. Reject peer performance metrics as direct client targets unless goal, audience, offer, and measurement window match; still mine peer copy/images/videos for grounded test ideas and cite `ad_XX` + `delivery_XXXX`.

---

## 7. Zero-Leakage Firewall
1. `code/agent/` and `code/tools/` must **never** read `dataset/sample_output.csv`, `code/evaluation/dev_sample_output.csv`, or any test expectation file.
2. Zero hardcoded `case_id`s, `ad_id`s, `scope_id`s, or case-specific answers anywhere in `code/`.
3. `code/main.py --mode samples` writes to `code/evaluation/dev_sample_output.csv`; only `--mode scored` writes `<repo-root>/output.csv`.

---

## 8. Evaluator, Usage Report, Logging & Packaging

### 8.1 `code/evaluation/evaluation.md`
- Generated by `code/evaluation/evaluator.py` across all 500 scored requests (exact CSV set from `dataset/marketing_requests.csv`), evaluating **one case at a time** across 3 pillars (**Evidence**, **Reasoning**, **Decision**) using an independent pandas/SQL oracle (not circularly calling `metrics_engine.py`) after passing calibration on real samples + a 14-mutation programmatic harness (including Stage 2 reasoning-only mutations).
- Must report **one explicit verdict per scored `case_id` (500 verdicts)** with reason, relevant check details, calibration results, and aggregate summary.

### 8.2 `code/evaluation/usage_report.md`
- Generated by `code/telemetry.py` strictly from the **final 500-case production run** that produced `<repo-root>/output.csv` (denominator = `500` for per-request averages).
- Required sections:
  - Model providers and model names used
  - Number of model calls, input tokens, output tokens, total tokens, and average tokens per request
  - Estimated total cost (USD) and estimated cost per request (USD)
  - Per-model breakdown + overall totals
  - Offline Evaluator LLM token usage & cost recorded in a clearly separated **Appendix** (never mixed into the 500-case production averages).
- Zero API keys, secrets, or credentials anywhere in `evaluation/` or `code/`.

### 8.3 Development Transcript (`log.txt`) & Traces (`SUBMISSION.md`)
- Maintain one append-only `log.txt` beside `AGENTS.md` (UTF-8, LF line endings): `SESSION START` header + one dated turn block per turn with exact plain-text labels in order (`User Prompt:`, `Agent Response Summary:`, `Actions:`, `Context:`), zero template placeholders, secrets redacted, summaries/omissions labeled.
- Keep `log.txt`, `agent-trace/`, `output.csv`, `code.zip`, and `chat_transcript.zip` out of git version control.
- **Submission Uploads:**
  1. `code.zip`: contents of `code/` (`README.md`, `requirements.txt`, `.env.example`, `main.py`, `config.py`, `schemas.py`, `telemetry.py`, `tools/`, `agent/`, `traces/`, `evaluation/evaluation.md`, `evaluation/usage_report.md`, `tests/`) — excluding `.venv/`, `__pycache__/`, `.env`, `dataset/`, `docs/`, `evaluation/dev_sample_output.csv`, and zip archives.
  2. `output.csv`: 500 scored rows at repo root.
  3. `chat_transcript.zip`: `log.txt` and `agent-trace.zip` (exported Antigravity `.system_generated/logs/transcript.jsonl` + subagent/session files scrubbed of secrets) at archive root.
