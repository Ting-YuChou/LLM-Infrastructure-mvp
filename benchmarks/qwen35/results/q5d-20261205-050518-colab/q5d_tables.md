# Q5d tables: q5d-20261205-050518-colab

## Accuracy (greedy, c=64, every GSM8K test problem)

**gsm8k_eval_c64** (thinking off)

| server | accuracy % | 95% CI | correct | boxed | last number | no answer | at the cap | right at the cap | reasoning unclosed | failed | output tokens | median output |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM bf16 | 95.22 | 93.94-96.25 | 1256 / 1319 | 1298 | 21 | 0 | 23 | 6 | — | 0 | 557,921 | 365 |
| nano bf16 | 94.69 | 93.35-95.78 | 1249 / 1319 | 1294 | 25 | 0 | 29 | 3 | — | 0 | 566,226 | 364 |
| nano int8 | 94.77 | 93.43-95.85 | 1250 / 1319 | 1302 | 17 | 0 | 22 | 3 | — | 0 | 557,932 | 366 |

## Paired comparisons (the same problems; McNemar's exact test on the problems only one got right)

**gsm8k_eval_c64**

| b against a | a % | b % | b - a (pp) | 95% CI (pp) | only a right | only b right | McNemar p | same answer | same text | first difference (chars, median) |
|---|---|---|---|---|---|---|---|---|---|---|
| the T2 gate: nano int8 against vLLM bf16 | 95.22 | 94.77 | -0.45 | -1.18 to +0.27 | 15 | 9 | 0.307 | 1279 / 1319 | 576 / 1319 | 339 |
| the engines: nano bf16 against vLLM bf16 | 95.22 | 94.69 | -0.53 | -1.21 to +0.15 | 14 | 7 | 0.189 | 1283 / 1319 | 660 / 1319 | 371 |
| the cache alone: nano int8 against nano bf16 | 94.69 | 94.77 | +0.08 | -0.67 to +0.82 | 12 | 13 | 1.000 | 1276 / 1319 | 589 / 1319 | 350 |

## The gate

- gsm8k_eval: nano int8 - vLLM bf16 = -0.45 pp (95% CI -1.18 to +0.27), McNemar p = 0.307: **pass** (at most 1.0 pp lower, and not significantly lower at p < 0.05)
  - the engines alone (nano bf16 - vLLM bf16): -0.53 pp, p = 0.189
  - problems only one of them got right (first 6 of 24):
    - #12: reference 13, vLLM bf16 12 (boxed, 539 tokens), nano int8 13 (boxed, 825 tokens)
    - #62: reference 25000, vLLM bf16 25000 (boxed, 1298 tokens), nano int8 26250 (boxed, 1709 tokens)
    - #197: reference 6277, vLLM bf16 6277 (boxed, 418 tokens), nano int8 16277 (boxed, 486 tokens)
    - #234: reference 21, vLLM bf16 21 (boxed, 438 tokens), nano int8 14 (boxed, 347 tokens)
    - #245: reference 7, vLLM bf16 7 (last_number, 2048 tokens), nano int8 14 (boxed, 468 tokens)
    - #403: reference 81, vLLM bf16 81 (boxed, 514 tokens), nano int8 135 (boxed, 1158 tokens)

## The runs (vllm bench serve)

| server | workload | completed | failed | duration s | output tok/s | E2EL p50 ms | startup s |
|---|---|---|---|---|---|---|---|
| vLLM bf16 | gsm8k_eval_c64 | 1319 | 0 | 176 | 3,170 | 6,902 | 206 |
| nano bf16 | gsm8k_eval_c64 | 1319 | 0 | 146 | 3,890 | 5,827 | 366 |
| nano int8 | gsm8k_eval_c64 | 1319 | 0 | 143 | 3,912 | 5,710 | 45 |

