# Q7 tables: q7a-20261129-054740-colab

## Offline decode at long contexts (w4a, async, ms a step)

| batch | prompt | nano mean | nano p50 | vLLM mean | vLLM p50 | vLLM steps | nano / vLLM (p50) |
|---|---|---|---|---|---|---|---|
| 1 | 4096 | 6.20 | 6.20 | 6.53 | 6.55 | 254 | 0.95 |
| 1 | 16384 | 6.56 | 6.55 | 6.86 | 6.88 | 254 | 0.95 |
| 1 | 32768 | — | — | 7.29 | 7.29 | 254 | — | error: its process exited with code -6 and no result
| 16 | 8192 | 10.70 | 10.69 | 11.05 | 11.03 | 254 | 0.97 |
| 16 | 16384 | 13.67 | 13.65 | 14.04 | 14.02 | 254 | 0.97 |
| 32 | 8192 | 15.59 | 15.58 | 15.91 | 15.88 | 254 | 0.98 |
| 64 | 4096 | 19.79 | 19.78 | 21.14 | 21.13 | 254 | 0.94 |

**Note:** the nano rows are invalid. Each decode child loaded the model with a 4,096-position RoPE table and ran its engine past it: positions from 4,096 on read outside the table (the 1 x 32,768 child aborted). The engine now extends a hybrid model's table to its max_model_len (core.py); Q7a2 (results/q7a2-20261129-152311-colab) measures these rows again, nano and vLLM on one VM.

## W4: long outputs (1,024-token prompts, --ignore-eos, greedy)

Each cell: nano / nano ckpt16 (c64 only) / vLLM / SGLang. **Bold**: the best opponent beats nano's best.

| level | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | preemptions |
|---|---|---|---|---|---|---|---|
| c1 | 174.69 / — / 149.17 / 155.14 | 113.35 / — / 139.02 / 119.89 | 120.76 / — / 144.76 / 130.15 | 5.72 / — / 6.70 / 6.44 | 6.00 / — / 6.98 / 6.70 | 93,786 / — / 109,837 / 105,607 | 0 / — / 0 (nano, ck16, vLLM) |
| c16 | 1,530 / — / 1,392 / 1,412 | 805.57 / — / 933.26 / 900.25 | 1,346 / — / 1,503 / 1,453 | 10.40 / — / 11.44 / 11.27 | 13.60 / — / 14.38 / 14.24 | 171,247 / — / 188,270 / 185,617 | 0 / — / 0 (nano, ck16, vLLM) |
| c64 | 2,402 / 2,933 / 2,745 / 999.75 | 2,702 / 2,687 / 3,107 / 2,986 | 5,276 / 5,257 / 5,976 / 423,422 | 20.41 / 21.46 / 22.91 / 51.08 | 56.84 / 27.68 / 29.03 / 54.36 | 182,962 / 178,437 / 190,690 / 458,542 | 25 / 0 / 0 (nano, ck16, vLLM) |

Requests SGLang retracted (its log's #retracted_reqs, all levels): 2

## W4: ms a token by output position (long_positions.py)

**w4_c1**

| server | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|
| nano_q7 | exact | 5.532 | 5.574 | 5.663 | 5.827 |
| vllm_q7 | exact | 6.501 | 6.560 | 6.648 | 6.802 |
| sglang_q7 | exact | 6.251 | 6.304 | 6.395 | 6.541 |

**w4_c16**

| server | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|
| nano_q7 | exact | 8.031 | 8.529 | 9.639 | 11.847 |
| vllm_q7 | exact | 9.090 | 9.542 | 10.649 | 12.887 |
| sglang_q7 | exact | 8.879 | 9.381 | 10.501 | 12.727 |

**w4_c64**

| server | positions | 0-2048 | 2048-4096 | 4096-8192 |
|---|---|---|---|---|
| nano_q7 | exact | 17.854 | 19.681 | 25.235 |
| nano_q7_ck16 | exact | 17.869 | 19.746 | 24.094 |
| vllm_q7 | exact | 19.044 | 20.982 | 25.781 |
| sglang_q7 | exact | 37.258 | 36.790 | 37.558 |

## Every W4 loss (nano's best server, and nano's default where it is not the best, against the best opponent)

| nano | level | metric | nano | opponent | who | worse by | winner's tok/s, TTFT p50 (nano default's) |
|---|---|---|---|---|---|---|---|
| nano default | c64 | tok/s | 2,402 | 2,745 | vllm_q7 | 14.3% | 2,745, 3,107 (2,402, 2,702) |
| nano default | c64 | ITL p99 | 56.84 | 29.03 | vllm_q7 | 95.8% | 2,745, 3,107 (2,402, 2,702) |

## Positions past 8,192 (nano_q35.py longctx; vLLM on the same chunks)

**long16384**

| label | ppl | top-1 agreement | ppl by position |
|---|---|---|---|
| nano_w4a | 8.2673 | reference | 0-2048: 9.446, 2048-4096: 9.255, 4096-8192: 9.807, 8192-16384: 7.137 |
| vllm_w4a | 8.2765 | 98.79% vs nano_w4a | 0-2048: 9.444, 2048-4096: 9.257, 4096-8192: 9.830, 8192-16384: 7.145 |

- nano: the last 1024 positions as decode steps against prompt batches: top-1 0.9902 of 2046, max abs logit diff 3.836, mean 0.0229, KL 0.000976
- nano: greedy after a 15360-token prompt, decode graphs against eager: 256 of 256 tokens the same

**long32768**

| label | ppl | top-1 agreement | ppl by position |
|---|---|---|---|
| nano_w4a | 7.2257 | reference | 0-2048: 7.175, 2048-4096: 10.161, 4096-8192: 9.602, 8192-16384: 4.849, 16384-32768: 7.880 |
| vllm_w4a | 7.2061 | 98.84% vs nano_w4a | 0-2048: 7.152, 2048-4096: 10.155, 4096-8192: 9.531, 8192-16384: 4.834, 16384-32768: 7.867 |

- nano: the last 1024 positions as decode steps against prompt batches: top-1 0.9922 of 1023, max abs logit diff 2.125, mean 0.0217, KL 0.000735
- nano: greedy after a 31744-token prompt, decode graphs against eager: 256 of 256 tokens the same

