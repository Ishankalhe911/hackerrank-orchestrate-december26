# Token Usage and Cost Analysis

Generated: `2026-12-14T03:51:22.553644+00:00`

## Production Full-Dataset Run (Scored Requests)

| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `google-genai` | `gemini-3.5-flash-lite` | 50 | 74,646 | 17,442 | 0 | 92,088 | $0.014441 |
| `google-genai` | `gemini-3.6-flash` | 42 | 71,073 | 59,593 | 0 | 130,666 | $0.170304 |
| `google-genai` | `gemini-3.8-flash` | 15 | 20,288 | 16,686 | 0 | 36,974 | $0.047801 |
| `nvidia` | `nvidia/nemotron-3-ultra-550b-a55b` | 1100 | 13,084,713 | 2,375,633 | 4,331,392 | 15,460,346 | $0.000000 |
| **Total** | **All Models** | **1207** | **13,250,720** | **2,469,354** | **4,331,392** | **15,720,074** | **$0.232547** |

- **Requests in Run:** 500
- **Average Tokens / Request:** 31,440.15
- **Estimated Cost / Request (USD):** $0.000465

## Appendix: Offline Evaluator Token Usage & Cost

_Separated from the production figures above so offline evaluation does not affect per-request production averages._

| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `google-genai` | `gemini-3.5-flash-lite` | 824 | 1,015,401 | 728,331 | 0 | 1,743,732 | $0.392872 |
| **Total** | **All Models** | **824** | **1,015,401** | **728,331** | **0** | **1,743,732** | **$0.392872** |

- **Requests in Run:** 500
- **Average Tokens / Request:** 3,487.46
- **Estimated Cost / Request (USD):** $0.000786

## Appendix B: Dev & Sample Benchmark Token Usage & Cost

_Separated from production and evaluator totals._

| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nvidia` | `nvidia/nemotron-3-ultra-550b-a55b` | 140 | 2,633,430 | 500,715 | 1,135,456 | 3,134,145 | $0.000000 |
| **Total** | **All Models** | **140** | **2,633,430** | **500,715** | **1,135,456** | **3,134,145** | **$0.000000** |

- **Requests in Run:** 37
- **Average Tokens / Request:** 84,706.62
- **Estimated Cost / Request (USD):** $0.000000
