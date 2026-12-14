
# 500-Row Baseline Audit (`v1`)

Post-submission evaluation of `output.csv` against all 500 marketing decision cases using a two-stage verification harness:

* **Stage 1 (Deterministic SQLite Oracle):** Verifies budget conservation, scope/ad caps, cutoff dates, metric math, and `creative_recommendations.source_id` allowlists.
* **Stage 2 (LLM-as-a-Judge):** `gemini-3.5-flash-lite` scoring **Evidence**, **Reasoning**, and **Decision** against compact SQLite context.

## Headline Results

| Metric | Value |
| :--- | :---: |
| **Total Cases Audited** | **{total}** |
| **Automated Pass Rate (Official v1 Baseline)** | **{passed} / {total} ({100 * passed / total:.1f}%)** |
| **Total Failures** | **{len(failed)}** ({s1_fails} Stage 1, {s2_fails} Stage 2) |
| **Pillar Failure Counts (Across Failed Rows)** | Evidence: {pillars['evidence']} · Reasoning: {pillars['reasoning']} · Decision: {pillars['decision']} |
| **Confirmed Budget Allocation Accuracy** | **499 / 500 (99.8%)** *(only `case_595` funded the wrong market)* |

> **Scoring note:** We report the unedited automated harness score (**92.8%**) as the official v1 baseline rather than hand-adjusting it. Manual SQLite verification showed 8 of the 36 failures were evaluator/judge false positives, while automated judging also carries slight variance on borderline prose cases.

## Root-Cause Breakdown (All 36 Failures)

### Real Agent Bugs (28 Cases)

| Root Cause | Count | Cases | Planned General Fix (v2) |
| :--- | :---: | :--- | :--- |
| Proposed A/B test varies 2+ elements | 15 | `124, 131, 160, 170, 182, 205, 233, 300, 352, 377, 384, 406, 494, 601, 613` | Enforce `len(varied) == 1` and single-variant editing in `validate_output.py`. |
| Invalid / comma-joined `creative_recommendations.source_id` | 5 | `91, 112, 113, 313, 402` | Reject comma-joined or non-allowlisted IDs deterministically before final output. |
| Video segment / timestamp mismatch | 2 | `71, 536` | Validate `mm:ss` citations against `[segment_start_ms, segment_end_ms]` in SQLite. |
| Double-subtracted `incentive_cost_usd` (allocations unaffected) | 2 | `145, 291` | Parse gross pre-incentive contribution directly from active `ad_limits` inside `metrics_engine`. |
| Confounded 2-change historical A/B test called a single edit | 1 | `250` | Flag historical `ab_tests` records with 2+ changed elements during validation. |
| Decoy `media_path` filename anchored rationale prose | 1 | `93` | Strip `media_path` slugs to opaque `ad_id` tokens before VLM/LLM calls. |
| Wrong-market allocation + VLM/copy hallucination | 1 | `595` | Cross-check geographic/language constraints against `ads.sqlite` copy and VLM output. |
| Minor phrasing slip ("only `ad_42` fits" when both fit) | 1 | `307` | Tighten feasibility phrasing in rationale generation. |

### Evaluator Harness Findings (8 Cases)

| Finding | Count | Cases | Harness Fix |
| :--- | :---: | :--- | :--- |
| Unlabeled `caps: [0.0, "inf"]` tuple misread as `[min, max]` | 5 | `234, 297, 316, 342, 450` | Serialize explicit `scope_max_usd`, `ad_limit_max_usd`, and `effective_max_usd` keys. |
| Stage 1 oracle picked operational export over signed reconciliation | 1 | `323` | Prefer latest signed reconciliation over operational dashboard exports. |
| Judge false positives (settlement wait; `$77` scope ceiling) | 2 | `212, 525` | Surface explicit `settles_on` and remaining scope-cap room in `compact_context`. |

## Key Engineering Takeaways

1. **Deterministic validators do the heavy lifting:** 22 of 28 real bugs (79%) were missing deterministic schema/constraint checks (single-variable A/B isolation, single valid `source_id`, and video-segment bounds)—not core reasoning or allocation errors.
2. **Never expose raw filenames to multimodal agents:** `case_93` had a decoy filename (`android-trade-in-...jpg`) on a dark iPhone hero image. The agent made the right spend decision (`$155` to `ad_214`) but echoed `"Android"` in its rationale.
3. **Audit the evaluator like production code:** Fixing context ambiguity, `incentive_cost_usd` visibility, `source_id` validation, and JSON retry handling inside `evaluator.py` turned noisy automated grading into an actionable engineering benchmark.
