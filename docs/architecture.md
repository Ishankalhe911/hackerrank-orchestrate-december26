# Architecture Specification — HackerRank Orchestrate Dec 2026

> **Phase 1 Frozen Design.** Lean single tool-using decision agent (`code/agent/campaign_agent.py`) backed by deterministic SQL/metric tools, disk-cached + targeted spatial VLM inspection, online Python hard-gate verification (`max 1` retry), per-case trace telemetry, and a standalone 1-case-at-a-time hybrid evaluator.
> **Anti-Patterns Rejected:** No multi-agent swarm at runtime; no second critic LLM in the decision loop; no deterministic/regex-only bypass; no batching multiple cases into one evaluator prompt.

---

## 1. Repository & Code Structure

```text
<repo-root>/
├── AGENTS.md
├── log.txt                             # Append-only UTF-8 LF dev transcript (4 required labels)
├── output.csv                          # SACRED: 500 scored rows ONLY (exact marketing_requests.csv set)
├── docs/                               # Phase 1 planning docs (excluded from code.zip)
│   ├── SOP.md
│   ├── architecture.md
│   └── pre_testcases.md
├── dataset/                            # Read-only input corpus (excluded from code.zip)
└── code/                               # Contents of code/ are zipped into code.zip
    ├── README.md                       # Setup, run commands, comparisons, evaluator & nondeterminism notes
    ├── requirements.txt
    ├── .env.example                    # Template only (never commit/zip real .env)
    ├── main.py                         # CLI: --mode dev|samples|scored -> root output.csv + usage_report.md
    ├── config.py                       # Model IDs, concurrency, retry cap=1, token pricing table
    ├── schemas.py                      # Strict Pydantic models covering full dataset/output_json.md
    ├── telemetry.py                    # UsageTracker wrapping every LLM/VLM call -> traces + usage_report.md
    ├── tools/
    │   ├── sql_evidence.py             # Deterministic SQLite queries strictly enforcing cutoff & dedup rules
    │   ├── metrics_engine.py           # Exact math (3 objectives, <= / >=, projected math, pooling, baseline rank)
    │   └── creative_inspector.py       # Disk-cached spatial VLM tool over the 88 media files + targeted re-query
    ├── agent/
    │   ├── prompts.py                  # Decision prompts (comparability & prose rules; zero hardcoded cases/ads)
    │   └── campaign_agent.py           # 4-tool decision agent + online hard-gate verifier (max 1 retry)
    ├── traces/                         # Checkpointed scored agent traces + media cache (traces included in code.zip)
    ├── evaluation/
    │   ├── validate_output.py          # Zero-error CSV, JSON schema, budget, ID & cutoff gate
    │   ├── evaluate_samples.py         # Dev benchmark against 37 sample_output.csv (writes separate temp CSV)
    │   ├── evaluator.py                # Standalone per-case hybrid 3-pillar evaluator + calibration
    │   ├── evaluation.md               # Generated: 500 per-case verdicts + summary + calibration results
    │   └── usage_report.md             # Generated: final 500-case production tokens & cost (+ eval appendix)
    └── tests/
        ├── test_deterministic.py       # Unit tests for cutoffs, dedup, math, caps & edge cases
        └── test_blackbox.py            # 6 ground-truth anchor cases + 6 scored-only contract checks
```

---

## 2. Core Infrastructure Modules

### 2.1 `code/config.py`
- Loads runtime configuration from environment variables (`.env` loaded locally if present, never packaged).
- Holds:
  - Primary decision LLM model ID and VLM model ID (plus optional distinct evaluator judge model ID)
  - Token pricing table (`input_per_1m_usd`, `output_per_1m_usd`, cached token rate if applicable) per model
  - Async worker concurrency limit, API timeout/backoff parameters, **`MAX_VERIFY_RETRIES = 1`**, and a computed `PROMPT_CODE_HASH` (stamping checkpoints so resume refuses to mix incompatible versions)
  - Canonical paths (`DATASET_DIR`, `OUTPUT_CSV`, `DEV_SAMPLE_OUTPUT_CSV`, `TRACES_DIR`, `MEDIA_CACHE_PATH`, `EVALUATION_DIR`).

### 2.2 `code/schemas.py`
- Strict Pydantic v2 models enforcing the full `dataset/output_json.md` contract and `sample_output.csv` field conventions:
  - `AllocationItem`: `ad_variant_id: str`, `scope: ScopeRef`, `allocation_usd: int` ($\ge 0$).
  - `PrimaryMetric`: `name: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]`, `value: float | int | None`, `unit: Literal["USD", "count"]`, `status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]`, `projected_outcomes: int | None = None`.
  - `SecondaryMetric`: `name: str`, `value: float | None`, `unit: Literal["percent"]`, `status: StatusEnum`, `operator: str`, `limit: float`, `meets_limit: bool | None`, plus optional `numerator: int | None`, `denominator: int | None`, `best_case_rate: float | None`, `worst_case_rate: float | None`, `max_additional_failures_tolerable: int | None`.
  - `DecisionMetricItem`: `ad_variant_id: str`, `scope: ScopeRef`, `spend_usd: float | None = None`, `qualifying_outcomes: int | None = None`, `primary: PrimaryMetric`, `secondary: SecondaryMetric`.
  - `CreativeRecommendationItem`: `ad_variant_id: str | None`, `element: str`, `proposed_change: str`, `reference: str | None = None`, `reason: str | None = None`, `source_id: str | None = None`.
  - `ComparisonItem`: `status: Literal["analyzed", "proposed"]`, `comparison_id: str | None`, `arms: list[str]`, `varied: list[str]`, `held_fixed: list[str]`, optional `finding: str`, `decision_rule: str`, `estimated_cost_usd: float | int`, `available_for_test_usd: float | int`, `fits_budget: bool`, `fits_deadline: bool`.
  - `EvidenceRefItem`: `source_id: str`, `detail: str`.
  - `CampaignPlan`: complete 8-field plan model with compact JSON serializer (`separators=(",", ":")`) guaranteeing `[]`, `null`, and numeric `0`.

### 2.3 `code/telemetry.py`
- **`UsageTracker`** wraps **every** LLM and VLM call (agent decision calls, retry repair calls, live `focus_question` VLM calls, base media cache builds, and offline evaluator judge calls — tagged by `phase="production"` vs `phase="evaluator"`).
- Records per call: `case_id`, `phase`, `provider`, `model`, `purpose`, `input_tokens`, `output_tokens`, `total_tokens`, `latency_ms`, `estimated_cost_usd`, plus full tool call arguments/results into per-case JSONL traces under `code/traces/`.
- Generates `code/evaluation/usage_report.md` solely from the **final 500-case scored production run** (`denominator = 500`), including:
  - Per-model breakdown (provider, model name, call count, input/output/total tokens, estimated USD cost)
  - Overall 500-case totals and per-request averages (`total_tokens / 500`, `total_cost / 500`)
  - Separate **Appendix: Evaluator Token Usage & Cost** so offline judging never inflates or distorts production averages.

---

## 3. Four Agent Tool Contracts (`code/tools/`)

Every tool invocation by `campaign_agent.py` is deterministic (except live VLM calls in Tool 4) and logged verbatim to `code/traces/`.

### Tool 1: `get_case_brief_and_scopes(case_id: str) -> dict`
Implemented in `sql_evidence.py`:
- Reads the request row (`marketing_requests.csv` or `sample_marketing_requests.csv` depending on `--mode`; never `sample_output.csv`) and matching `dataset/campaign_briefs/<campaign>.md`.
- Queries ALL `case_scopes` rows for `case_id`, partitioning into `eligible_scopes` (`eligible == 1`) and `ineligible_scopes` (`eligible == 0`) with full dimensions (`country`, `region`, `audience`, `platform`, `channel`, `device`, `os`, `language`, `age_band`, `max_spend_usd`).
- Enforces **`max_spend_usd IS NULL` on `eligible == 1` $\implies$ unbounded at scope level** (explicitly annotated `"scope_cap_type": "unbounded"` so it is never treated as `$0`).
- Queries all ads linked via `delivery_report` in the case's scopes (and any campaign ads in `ads.sqlite` for the `campaign_id`), returning `ad_id`, `ad_source`, `brand`, `ad_copy`, `cta`, and parsed `media_paths: list[str]` (splitting newline-separated carousel paths cleanly).
- Enforces **`ad_limits` dual-date cutoff**:
  - Drops rows with `reported_on > as_of`.
  - **Active limits** (`reported_on <= as_of` AND `effective_on <= as_of`): deduplicates per `(scope_id, ad_id)` keeping the latest `reported_on` (tie-break latest `effective_on`), using `max_spend_usd` as the authoritative dollar cap (`0` = hard exclusion; **no active row = unbounded at the ad level**, never `$0`) and returning `max_spend_usd`, `remaining_capacity`, `effective_on`, `reported_on`, and **full verbatim `reason`**.
  - **Future scheduled releases** (`reported_on <= as_of` AND `effective_on > as_of`): returned in a separate `future_releases` list strictly for informational awareness (never active caps, never deducted from current budget).

### Tool 2: `get_performance_and_limits(case_id: str) -> dict`
Implemented in `sql_evidence.py` + `metrics_engine.py`:
- Fetches all `delivery_report` rows in the case's scopes (`eligible == 1` and `eligible == 0` handled in distinct buckets; note `delivery_date <= as_of` checked alongside report cutoffs).
- **Deduplicates `outcome_reports` (`stage == 'outcome'`, `event == request.success_event`, `reported_on <= as_of`):** keeps latest `reported_on` per `(delivery_id, event)` as active while preserving earlier `reported_on <= as_of` rows in a read-only `prior_snapshots` list. Separately retrieves `stage == 'funnel'` (`reported_on <= as_of`) as read-only diagnostic context.
- **Non-destructive `secondary_reports` filtering (`reported_on <= as_of`):** computes `decision_metrics_json[*].secondary` strictly from `metric == request.secondary_metric` (latest `reported_on`), while preserving earlier `reported_on <= as_of` rows in `prior_snapshots` and latest `reported_on <= as_of` rows for other metric names in `additional_secondary_reports` (supports dual guardrails and prior-snapshot prose rules).
- **Pools multi-delivery `(scope_id, ad_id)` pairs** before computing rates/CPO.
- Computes exact primary & secondary metrics (display rounded to 2 decimals; `meets_limit` evaluated via exact integer fraction `numerator * 100 <= limit * denominator` / `>=`), statuses (`confirmed`, `pending`, `unavailable`, `partial_window`).
- Computes **deterministic baseline ranking & greedy spillover allocation** across `eligible == 1` confirmed passing candidates (with deterministic tie-breaking on unrounded CPO → `ad_id` → `scope_id`, observed `net_value > 0` guard, and `active_cap == 0` hard exclusion):
  $$\text{alloc} = \min(\text{rem\_budget}, \text{rem\_scope\_cap}, \text{active\_ad\_cap})$$
  (Note: `prompts.py` + LLM handle prose-specific overrides such as `"No partial blocks"`, `net_value` reservations with `incentive_cost_usd`, outcome sample floors, dated shared multi-ad caps, and worst-case uncertainty bounds — using helper calculations in `metrics_engine.py` where invoked or verified.)
- Attaches soft diagnostic flags per `(ad_id, scope_id)`: `EXCEEDS_LIMIT`, `PENDING_WINDOW`, `ZERO_OUTCOMES`, `LOW_SAMPLE`, `CAP_ZERO`, `FUTURE_RELEASE_AFTER_DEADLINE`.
- Surfaces a compact read-only `ineligible_scope_diagnostics` summary (`eligible == 0` deliveries + dimensions) for breakdown/Simpson's-paradox explanations while prohibiting their entry into `decision_metrics_json` or `allocations_json`.

### Tool 3: `get_comparisons_and_video_segments(case_id: str, ref_delivery_id: str | None = None) -> dict`
Implemented in `sql_evidence.py` + `metrics_engine.py`:
- Retrieves all `ab_tests` rows touching any delivery in the case's scopes with `reported_on <= as_of`.
  - Pools metrics across multi-delivery arms (`arm_01`, `arm_02`).
  - Passes **full verbatim** `assignment_method`, `changed_element`, `held_fixed`, and `reported_on` (never truncated) so the LLM spots non-randomization, overlapping rosters, or multi-element confounding.
- Retrieves `video_segment_metrics` (`reported_on <= as_of`) for all video deliveries in the case, computing segment playback completion & CTA clicks per 100 segment starts with timestamps measured from `00:00` of the linked original video.
- **Direct Peer Delivery Lookup (`ref_delivery_id`):** When `ref_delivery_id` is passed (e.g., `"delivery_1977"`), queries `delivery_report` directly by `delivery_id` (without `case_id` filtering), enforcing `reported_on <= as_of` on **every** joined table (`outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`) alongside `ads` (`ad_source`, `brand`, `ad_copy`, `cta`, `media_path`) and `case_scopes` (`case_id IS NULL`), enabling comparability audits + peer creative extraction.

### Tool 4: `inspect_creative_media(ad_ids: list[str], focus_question: str | None = None) -> dict`
Implemented in `creative_inspector.py`:
- Resolves each `ad_id` via `ads.sqlite`, splitting newline-separated `media_path` entries so multi-image carousels (3 or 8 `.jpg` files) are inspected frame-by-frame in order, while text-only ads return `ad_copy` + `cta`.
- **Two-Stage Inspection Strategy:**
  1. **Base Disk-Cached Spatial Extraction (88 unique files):** Always inspects the **full, uncropped original asset** first. Stores structured JSON in `code/traces/media_cache.json` keyed by normalized relative path + file hash:
     - Images (`.jpg`): verbatim visible text/badges/addresses tagged by spatial zone (`top`, `middle`, `bottom`, `overlay`, `cta_button`), product/SKU shown, visual composition (cup count, framing, UI states), and language.
     - Videos (`.mp4`): passed natively to Gemini VLM when using Gemini API (handles frames + audio directly; if a frame-only VLM is configured, sample key frames aligned to `video_segment_metrics` timestamps), producing a timestamped scene-by-scene log (`MM:SS–MM:SS`), on-screen text/captions (critical for silent playback), demo vs. intro timestamps, and CTA reveal timing. Handle any missing/unreadable file gracefully with an explicit error payload.
  2. **Targeted Live VLM Re-Query (`focus_question`):** Whenever `focus_question` is supplied (e.g., verifying whether a disqualifying address sits outside the top 76% crop, checking fine-grained UI/button wording, or inspecting exact seconds played in a cut), performs a **live VLM call** against the full original asset (and, ONLY if the request explicitly evaluates a proposed client crop like *"display only the top 76% of the image"*, generates a temporary in-memory/scratch cropped preview alongside the full image so the VLM verifies both before/after crop visibility). Every live call is recorded via `telemetry.py`.

---

## 4. Decision Agent, Prompting & Online Hard-Gate Verifier (`code/agent/`)

- **`prompts.py`**: Encodes the complete SOP reasoning discipline (zero hardcoded `case_id`s or `ad_id`s):
  - Tool-calling workflow: (1) Always fetch brief + scopes and performance + limits; (2) Call `get_comparisons_and_video_segments` whenever tests, video metrics, creative lifts, or `delivery_XXXX` references appear; (3) Call `inspect_creative_media` whenever creative copy/visuals/timestamps/language/crops/placement rules or peer creative ideas affect the decision; pass `focus_question` for spatial/crop/silent-frame/UI checks.
  - Explicit handling instructions for all prose rule families (with zero specific `case_XXX` IDs in `prompts.py`): `Account note:`, outcome floors, dated shared multi-ad caps, `"No partial blocks"`, projected `net_value` reservations with `incentive_cost_usd`, combinatorial bundles, worst-case audit bounds, dual guardrails, day-zero `fits_deadline` arithmetic, A/B confounding audits, and peer benchmark comparability checks.
- **`campaign_agent.py`**:
  - Runs the single LLM conversation loop with the 4 tool functions, producing a structured `CampaignPlan`.
  - **Online Hard-Gate Verifier (Pure Python, Max 1 Retry):** Validates before returning:
    1. Exact Pydantic schema conformity (`schemas.py`).
    2. Integer budget conservation: `sum(allocation_usd) + unallocated_budget_usd == int(budget_usd)` (rollout only; no test costs mixed in).
    3. Every funded `(ad_id, scope_id)` is `eligible == 1`, uses a client ad (`ad_source == "campaign"`), has `primary.status in ("confirmed", "projected")`, has `secondary.meets_limit == true` (unless the request text contains an explicit prior-snapshot rule verified against `question`), has `active_cap > 0` (treating missing `ad_limits` row as unbounded), and stays within `scope.max_spend_usd` (`NULL == unbounded`) and active `ad_limits` (`reported_on <= as_of` and `effective_on <= as_of`).
    4. `decision_metrics_json` contains **only** `eligible == 1` `(ad_id, scope_id)` pairs (100% of eligible deliveries, 0 ineligible).
    5. Every `evidence_refs_json` `source_id` exists in the DB, has `reported_on <= as_of`, and belongs to this `case_id` (or its explicit `ref_delivery_id`).
    6. `null` vs `0` and `[]` formatting integrity.
    7. **Soft Baseline Diff (non-blocking):** compares allocations against the deterministic greedy baseline and records any under-allocation or deviation in the trace so the rationale explains it and offline Stage 1 can audit it (never hard-blocked online, since prose rules legitimately hold spend).
  - On violation, sends the exact deterministic error list back to the agent for **at most 1 targeted repair pass**.
  - **Deterministic Fallback (Zero Broken Rows Guarantee):** If the plan *still* fails any hard gate after the 1 repair pass, never emit the invalid plan to `output.csv`—automatically substitute a verified schema-valid deterministic fallback (the passing greedy baseline if valid under all hard gates, otherwise an all-unallocated plan with `allocations_json = []`, `unallocated_budget_usd = int(budget_usd)`, exact deterministic `decision_metrics_json`, and a clear fallback flag logged in `code/traces/`).

---

## 5. Execution Orchestration (`code/main.py`) & Validation (`validate_output.py`)

- **CLI Modes:**
  - `--mode dev`: runs specific `--case-ids` (e.g., the 6 anchors or subset) to stdout/temp path for fast iteration.
  - `--mode samples`: runs all 37 `sample_marketing_requests.csv` cases $\rightarrow$ `code/evaluation/dev_sample_output.csv`, then invokes `evaluate_samples.py`.
  - `--mode scored`: runs all 500 `marketing_requests.csv` cases concurrently (`asyncio` semaphore + exponential backoff), checkpointing each completed `case_id` trace, plan, and `PROMPT_CODE_HASH` immediately to `code/traces/scored_checkpoints.jsonl` (refusing to silently mix checkpoints from mismatched prompt/code versions). Writes `<repo-root>/output.csv` in exact input row order, runs `validate_output.py`, and generates `code/evaluation/usage_report.md` from the final 500-case trace log.
- **`validate_output.py`:** Standalone verification script checking exact header, 500 `case_id` exact set membership against `marketing_requests.csv` (never numeric range), UTF-8 + LF endings, compact single-line JSON, budget reconciliation, scope eligibility, active caps, non-pending/campaign-only funding, and valid case-owned `reported_on <= as_of` citations.

---

## 6. Standalone Hybrid 3-Pillar Evaluator (`code/evaluation/evaluator.py`)

- **Strict 1-Case-at-a-Time Principle:** Processes each `case_id` independently (never batches multiple cases into one judge prompt). Runs asynchronously with JSONL checkpointing (`code/traces/eval_checkpoints.jsonl`).
- **Stage 1 — Independent Deterministic Audit (All 500 Cases):**
  - Uses a **separate, independent pandas/SQL oracle** inside `evaluator.py` (never circularly calling `metrics_engine.py`) to recompute spend, outcomes, secondary rates, active caps, and greedy baseline diff.
  - Verifies tool trace completeness (brief/scopes, performance, A/B or video segments when applicable, creative inspection when media/placement/copy/peer ideas apply).
  - Verifies zero temporal leakage (`reported_on <= as_of`, `effective_on <= as_of` for active caps, `future_releases` not deducted), exact budget reconciliation, scope eligibility, caps, valid case-owned `source_id`s, unexplained under-allocation flags, and lightweight creative reference sanity checks (e.g., cited video timestamps within segment bounds).
- **Stage 2 — Per-Case Binary LLM-as-a-Judge (All 500 Cases; use a distinct judge model from the agent where configured to avoid correlated errors):**
  - Evaluates the 3 contract pillars per case:
    1. **Evidence:** Right brief, right scopes, cutoff compliance, required tool evidence gathered.
    2. **Reasoning:** Metric math, A/B confounding/pooling claims, creative timestamp/visual/copy grounding, proposed test design + cost/timing feasibility (`fits_budget`, `fits_deadline`).
    3. **Decision:** Objective alignment, eligibility, budget conservation, secondary guardrail enforcement (including prose overrides & uncertainty bounds).
  - Enforces a **strict burden-of-proof rule**: the judge must quote exact contradicting evidence before emitting `FAIL` on any pillar (eliminates nitpicking and sycophancy).
- **Calibration Gate (Mandatory Before Full 500-Case Eval Run):**
  - Run `evaluator.py` on clean sample plans (expect `PASS`) AND a **14-mutation programmatic calibration harness** (see `docs/pre_testcases.md` Section 4): 9 Stage 1 deterministic mutations + **5 Stage 2 reasoning-only mutations** that Stage 1 cannot catch (confounded A/B single-element attribution, wrong `fits_deadline` day-zero math, proposed test missing `decision_rule` or failing to hold audience fixed, violated prose shared cap / outcome floor, and rationale contradicting metrics). Run Stage 2 mutations across multiple base plans so Stage 2 calibration is statistically credible.
  - Report per-mutation detection rate in `evaluation.md` and proceed to the 500-case evaluation only after calibration achieves 100% expected discrimination.
- **Stage 3 — Report Aggregation:**
  - Writes `code/evaluation/evaluation.md` containing: summary pass/fail metrics across all 3 pillars, calibration verification table, and **500 explicit per-`case_id` verdicts** (`PASS`/`FAIL` + pillar statuses + concise grounded reason).
  - Writes evaluator LLM token/cost usage strictly into the **Evaluator Appendix** of `code/evaluation/usage_report.md`.

---

## 7. Strict Build & Verification Order (Phase 2 Execution Sequence)

1. **Step 1 — Foundation & Deterministic Core:**
   - Implement `config.py`, `schemas.py`, `telemetry.py`, `tools/sql_evidence.py`, `tools/metrics_engine.py`, `evaluation/validate_output.py`, and `tests/test_deterministic.py`.
   - Verify all unit tests pass (`100%`) before touching any LLM/VLM API.
2. **Step 2 — Creative Inspector & Media Cache:**
   - Implement `tools/creative_inspector.py`.
   - Test live on 3–5 representative `.jpg` and `.mp4` assets (including a multi-image carousel and a crop/timestamp asset) first; validate spatial tag + timestamp extraction; then populate `code/traces/media_cache.json` across all 88 unique files.
3. **Step 3 — Agent Loop & Sample Benchmarking:**
   - Implement `agent/prompts.py`, `agent/campaign_agent.py`, `main.py`, `evaluation/evaluate_samples.py`, and `tests/test_blackbox.py`.
   - Pass the **6 ground-truth anchor cases** (`case_01`, `case_03`, `case_11`, `case_12`, `case_13`, `case_636`) $\rightarrow$ pass the **37-sample benchmark** (`dev_sample_output.csv`) $\rightarrow$ pass the **6 scored-only black-box property checks**.
4. **Step 4 — Evaluator Calibration, Full 500-Case Run & Final Packaging:**
   - Implement `evaluation/evaluator.py` (with its independent pandas/SQL oracle) and pass the **14-mutation (Stage 1 + Stage 2 reasoning-only) + real-sample calibration gate**.
   - Execute `python3 code/main.py --mode scored` $\rightarrow$ generate `<repo-root>/output.csv` (500 rows) + `code/evaluation/usage_report.md`.
   - Execute `evaluator.py` across all 500 scored traces $\rightarrow$ generate `code/evaluation/evaluation.md` + evaluator appendix.
   - Run `validate_output.py`, inspect `code/README.md`, stage & verify `code.zip`, `output.csv`, and `chat_transcript.zip` (`log.txt` + `agent-trace.zip`).
