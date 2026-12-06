# Run q4f-20261124-221404-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 65 |
| install_venv | 0 | 101 |
| download_w4a | 0 | 105 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 14 |
| tests | 0 | 306 |
| head | 0 | 353 |
| serve | 0 | 639 |
| environment | 0 | 5 |

## Tests on the GPU

```text
32 passed in 303.84s (0:05:03)
```

## Two-stage lm_head: vocab rows the bound keeps per position (K5)

| copy | GB | positions | p50 | p90 | p99 | p99.9 | max | > 256 | > 1024 | > 4096 | token dropped | bound used at the token p50 / max | ‖W − W'‖ / ‖W‖ p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int8_row | 1.018 | 16384 | 3 | 11 | 29 | 64 | 131 | 0.00% | 0.00% | 0.00% | 0 | 0.010 / 0.060 | 0.0098 |
| int8_g128 | 1.033 | 16384 | 2 | 8 | 17 | 37 | 83 | 0.00% | 0.00% | 0.00% | 0 | 0.009 / 0.052 | 0.0067 |
| int4_g32 | 0.572 | 16384 | 225056 | 247855 | 248320 | 248320 | 248320 | 99.81% | 99.19% | 97.76% | 0 | 0.010 / 0.060 | 0.0987 |
| int4_g128 | 0.524 | 16384 | 248317 | 248320 | 248320 | 248320 | 248320 | 100.00% | 100.00% | 100.00% | 0 | 0.010 / 0.058 | 0.1213 |

The head's product alone (ms, a CUDA graph replay):

| rows | bf16 | w8a16 | w4a16 |
|---|---|---|---|
| 1 | 1.370 | 0.706 | 0.400 |
| 16 | 1.433 | 0.753 | 0.421 |
| 64 | 1.538 | 1.120 | 0.806 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4f | warmup | True | 445.2 | 66.86 | 171.93 | 0.05 | 56.45 | 4.93 | 240.15 |
| nano_q4f | alpaca_c1 | True | 319.6 | 33.88 | 39.08 | 0.06 | 8.90 | 2.96 | 768.79 |
| nano_q4f | alpaca_c4 | True | 923.4 | 61.07 | 85.17 | 0.06 | 14.37 | 3.95 | 999.58 |
| nano_q4f | alpaca_c16 | True | 1978.5 | 73.90 | 102.71 | 0.05 | 56.81 | 7.15 | 1649.27 |
| nano_q4f | alpaca_c64 | True | 3583.0 | 103.59 | 297.39 | 12.93 | 77.86 | 16.76 | 4151.16 |
| nano_q4f | humaneval_c1 | True | 968.8 | 40.58 | 42.90 | 0.06 | 8.67 | 0.71 | 150.81 |
| nano_q4f | humaneval_c4 | True | 1835.6 | 72.16 | 105.72 | 0.05 | 42.09 | 1.44 | 288.10 |
| nano_q4f | humaneval_c16 | True | 3069.0 | 158.66 | 296.78 | 0.05 | 92.45 | 4.00 | 983.42 |
| nano_q4f | humaneval_c64 | True | 4611.8 | 233.11 | 377.51 | 0.05 | 151.92 | 11.34 | 2661.81 |
| nano_q4f | gsm8k_c1 | True | 661.6 | 35.97 | 42.63 | 0.05 | 8.83 | 1.36 | 363.54 |
| nano_q4f | gsm8k_c16 | True | 2858.0 | 87.22 | 167.70 | 0.05 | 61.32 | 4.95 | 1308.68 |
| nano_q4f | long_c1 | True | 224.2 | 119.03 | 217.79 | 0.09 | 9.16 | 3.45 | 549.21 |
| nano_q4f | long_c16 | True | 751.3 | 264.88 | 1843.11 | 0.11 | 144.09 | 18.34 | 2539.86 |
| nano_q4f | gsm8k_think_c1 | True | 693.1 | 36.03 | 36.71 | 0.05 | 8.86 | 1.31 | 369.78 |
| nano_q4f | gsm8k_think_c16 | True | 2935.4 | 86.56 | 177.19 | 0.05 | 59.84 | 4.64 | 1279.26 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4f | 319.6 | - | 0.06 | 2.96 | 33.9 | 2.89 | 1898 | Q16:1064 Q10:840 |
| alpaca_c16 | nano_q4f | 1978.5 | - | 0.05 | 7.15 | 73.9 | 2.51 | 4990 | Q10:2 Q6:38 Q4:2345 Q3:2641 Q1:208 |
| alpaca_c4 | nano_q4f | 923.4 | - | 0.06 | 3.95 | 61.1 | 2.78 | 1875 | Q10:47 Q6:1273 Q4:572 Q1:15 |
| alpaca_c64 | nano_q4f | 3583.0 | - | 12.93 | 16.76 | 103.6 | 2.07 | 16955 | Q10:3 Q6:6 Q4:770 Q3:8230 Q2:7986 Q1:18881 |
| gsm8k_c1 | nano_q4f | 661.6 | - | 0.05 | 1.36 | 36.0 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q4f | 2858.0 | - | 0.05 | 4.95 | 87.2 | 4.72 | 3280 | Q16:60 Q10:43 Q6:3205 Q1:29 |
| gsm8k_think_c1 | nano_q4f | 693.1 | - | 0.05 | 1.31 | 36.0 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q4f | 2935.4 | - | 0.05 | 4.64 | 86.6 | 4.67 | 3523 | Q16:48 Q10:48 Q6:3459 Q1:29 |
| humaneval_c1 | nano_q4f | 968.8 | - | 0.06 | 0.71 | 40.6 | 11.26 | 356 | Q16:373 Q10:4 |
| humaneval_c16 | nano_q4f | 3069.0 | - | 0.05 | 4.00 | 158.7 | 11.10 | 1217 | Q16:1247 Q1:28 |
| humaneval_c4 | nano_q4f | 1835.6 | - | 0.05 | 1.44 | 72.2 | 10.74 | 397 | Q16:416 Q1:7 |
| humaneval_c64 | nano_q4f | 4611.8 | - | 0.05 | 11.34 | 233.1 | 5.55 | 6074 | Q16:69 Q10:58 Q6:6017 Q1:177 |
| long_c1 | nano_q4f | 224.2 | - | 0.09 | 3.45 | 119.0 | 2.57 | 1180 | Q16:1204 |
| long_c16 | nano_q4f | 751.3 | - | 0.11 | 18.34 | 264.9 | 2.12 | 3583 | Q16:11 Q4:101 Q3:3511 Q1:128 |
| warmup | nano_q4f | 445.2 | - | 0.05 | 4.93 | 66.9 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4f_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4f_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4f_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4f_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4f_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4f_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4f_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4f_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4f_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4f_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4f_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4f_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4f_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4f_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4f_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |

## What each server logged

### nano_q4f

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 101.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 47.8 s
```

