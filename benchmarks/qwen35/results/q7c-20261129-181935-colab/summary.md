# Run q7c-20261129-181935-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 61 |
| install_venv | 0 | 100 |
| download_w4a | 0 | 108 |
| download_bf16 | 0 | 109 |
| nano_deps | 0 | 15 |
| tests | 0 | 404 |
| serve | 0 | 2126 |
| environment | 0 | 7 |

## Tests on the GPU

```text
283 passed in 401.97s (0:06:41)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7c_dla | warmup | True | 574.1 | 81.45 | 196.27 | 0.05 | 38.84 | 3.09 | 214.42 |
| nano_q7c_dla | math_think_c1 | True | 986.5 | 27.65 | 30.68 | 0.06 | 9.52 | 0.99 | 12616.61 |
| nano_q7c_dla | math_think_c16 | True | 2903.3 | 173.52 | 201.91 | 0.06 | 49.58 | 4.75 | 62069.43 |
| nano_q7c_dla | warmup | True | 568.8 | 51.51 | 71.81 | 0.06 | 30.79 | 4.55 | 189.11 |
| nano_q7c_dla | alpaca_c1 | True | 358.5 | 22.81 | 27.02 | 0.10 | 8.67 | 2.68 | 695.35 |
| nano_q7c_dla | alpaca_c4 | True | 1054.3 | 39.90 | 49.90 | 0.07 | 23.65 | 3.51 | 837.72 |
| nano_q7c_dla | alpaca_c16 | True | 2194.8 | 53.86 | 87.92 | 0.08 | 29.71 | 6.29 | 1509.33 |
| nano_q7c_dla | alpaca_c64 | True | 3815.7 | 79.25 | 261.60 | 14.12 | 35.58 | 15.37 | 3984.32 |
| nano_q7c_dla | humaneval_c1 | True | 1146.1 | 28.18 | 32.19 | 0.06 | 8.30 | 0.65 | 132.53 |
| nano_q7c_dla | humaneval_c4 | True | 2125.7 | 58.94 | 77.82 | 0.05 | 17.65 | 1.28 | 283.75 |
| nano_q7c_dla | humaneval_c16 | True | 3139.4 | 112.54 | 236.30 | 0.05 | 50.67 | 4.06 | 973.77 |
| nano_q7c_dla | humaneval_c64 | True | 3891.7 | 222.27 | 824.75 | 0.05 | 123.99 | 14.28 | 3155.97 |
| nano_q7c_dla | gsm8k_c1 | True | 747.7 | 24.51 | 30.27 | 0.06 | 8.36 | 1.26 | 325.53 |
| nano_q7c_dla | gsm8k_c16 | True | 3122.8 | 64.53 | 160.57 | 0.06 | 27.98 | 4.46 | 1177.76 |
| nano_q7c_dla | long_c1 | True | 245.7 | 116.32 | 217.99 | 0.08 | 8.63 | 3.11 | 500.23 |
| nano_q7c_dla | long_c16 | True | 773.5 | 273.20 | 1777.88 | 10.93 | 128.97 | 17.59 | 2453.23 |
| nano_q7c_dla | gsm8k_think_c1 | True | 799.5 | 24.36 | 25.47 | 0.07 | 8.39 | 1.11 | 307.50 |
| nano_q7c_dla | gsm8k_think_c16 | True | 3244.6 | 67.13 | 164.17 | 0.06 | 28.04 | 4.23 | 1169.76 |
| nano_q7c_off | warmup | True | 694.9 | 96.90 | 138.80 | 0.05 | 27.20 | 2.84 | 176.81 |
| nano_q7c_off | math_think_c1 | True | 592.4 | 26.88 | 31.25 | 0.06 | 8.94 | 1.50 | 19619.31 |
| nano_q7c_off | math_think_c16 | True | 2145.1 | 114.11 | 203.53 | 0.06 | 30.22 | 5.70 | 75629.82 |
| nano_q7c_off | warmup | True | 658.7 | 46.37 | 61.85 | 0.07 | 29.42 | 3.72 | 157.34 |
| nano_q7c_off | alpaca_c1 | True | 346.4 | 22.15 | 29.10 | 0.09 | 8.55 | 2.78 | 705.64 |
| nano_q7c_off | alpaca_c4 | True | 1051.7 | 39.41 | 61.11 | 0.08 | 22.58 | 3.42 | 884.00 |
| nano_q7c_off | alpaca_c16 | True | 2248.0 | 51.21 | 85.14 | 0.06 | 26.51 | 6.31 | 1452.79 |
| nano_q7c_off | alpaca_c64 | True | 3795.4 | 68.36 | 264.79 | 14.14 | 42.14 | 15.67 | 3961.82 |
| nano_q7c_off | humaneval_c1 | True | 1113.3 | 27.23 | 31.39 | 0.06 | 8.06 | 0.66 | 129.28 |
| nano_q7c_off | humaneval_c4 | True | 2081.0 | 57.07 | 78.30 | 0.06 | 18.04 | 1.28 | 264.47 |
| nano_q7c_off | humaneval_c16 | True | 3144.8 | 114.98 | 219.97 | 0.05 | 46.54 | 4.06 | 971.47 |
| nano_q7c_off | humaneval_c64 | True | 3858.9 | 219.62 | 960.84 | 0.05 | 119.51 | 14.41 | 3165.13 |
| nano_q7c_off | gsm8k_c1 | True | 733.0 | 23.84 | 29.18 | 0.06 | 8.15 | 1.26 | 328.62 |
| nano_q7c_off | gsm8k_c16 | True | 3193.9 | 60.36 | 162.09 | 0.06 | 27.50 | 4.46 | 1157.80 |
| nano_q7c_off | long_c1 | True | 237.7 | 116.35 | 217.54 | 0.11 | 8.88 | 3.21 | 519.23 |
| nano_q7c_off | long_c16 | True | 763.6 | 278.56 | 1836.22 | 9.11 | 128.15 | 17.86 | 2437.15 |
| nano_q7c_off | gsm8k_think_c1 | True | 766.2 | 23.77 | 25.57 | 0.07 | 8.49 | 1.22 | 334.08 |
| nano_q7c_off | gsm8k_think_c16 | True | 3317.8 | 61.46 | 160.31 | 0.06 | 29.31 | 4.15 | 1150.98 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|---|---|
| nano_q7c_dla_math_think_c1 | 4 | 47851 | 1.00 | exact | 1.053 | 0.968 | 0.987 | 1.032 |
| nano_q7c_dla_math_think_c16 | 32 | 407181 | 1.00 | exact | 4.855 | 4.932 | 5.270 | 4.003 |
| nano_q7c_off_math_think_c1 | 4 | 48487 | 1.00 | exact | 1.070 | 0.869 | 1.360 | 2.674 |
| nano_q7c_off_math_think_c16 | 32 | 393327 | 1.00 | exact | 4.650 | 4.961 | 5.192 | 7.411 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q7c_dla | 358.5 | - | 0.10 | 2.68 | 22.8 | 3.00 | 1826 | Q16:1831 |
| alpaca_c1 | nano_q7c_off | 346.4 | - | 0.09 | 2.78 | 22.1 | 2.88 | 1901 | Q16:1536 Q10:370 |
| alpaca_c16 | nano_q7c_dla | 2194.8 | - | 0.08 | 6.29 | 53.9 | 2.50 | 4908 | Q16:5 Q6:59 Q4:2251 Q3:2634 Q1:447 |
| alpaca_c16 | nano_q7c_off | 2248.0 | - | 0.06 | 6.31 | 51.2 | 2.57 | 4753 | Q6:178 Q4:2914 Q3:1705 Q1:509 |
| alpaca_c4 | nano_q7c_dla | 1054.3 | - | 0.07 | 3.51 | 39.9 | 2.62 | 1952 | Q16:34 Q6:32 Q4:1906 Q1:66 |
| alpaca_c4 | nano_q7c_off | 1051.7 | - | 0.08 | 3.42 | 39.4 | 2.62 | 1968 | Q16:27 Q6:137 Q4:1822 Q1:51 |
| alpaca_c64 | nano_q7c_dla | 3815.7 | - | 14.12 | 15.37 | 79.2 | 1.87 | 7092 | Q16:3 Q6:8 Q4:669 Q3:60 Q2:6381 Q1:41020 |
| alpaca_c64 | nano_q7c_off | 3795.4 | - | 14.14 | 15.67 | 68.4 | 1.94 | 16611 | Q16:9 Q6:22 Q4:435 Q3:4486 Q2:11715 Q1:21886 |
| gsm8k_c1 | nano_q7c_dla | 747.7 | - | 0.06 | 1.26 | 24.5 | 6.66 | 871 | Q16:879 |
| gsm8k_c1 | nano_q7c_off | 733.0 | - | 0.06 | 1.26 | 23.8 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q7c_dla | 3122.8 | - | 0.06 | 4.46 | 64.5 | 4.71 | 3187 | Q16:46 Q10:46 Q6:3128 Q4:14 Q1:380 |
| gsm8k_c16 | nano_q7c_off | 3193.9 | - | 0.06 | 4.46 | 60.4 | 4.70 | 3208 | Q16:27 Q10:47 Q6:3161 Q4:14 Q2:1 Q1:346 |
| gsm8k_think_c1 | nano_q7c_dla | 799.5 | - | 0.07 | 1.11 | 24.4 | 7.11 | 876 | Q16:876 |
| gsm8k_think_c1 | nano_q7c_off | 766.2 | - | 0.07 | 1.22 | 23.8 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q7c_dla | 3244.6 | - | 0.06 | 4.23 | 67.1 | 4.74 | 3402 | Q16:68 Q10:58 Q6:3288 Q4:26 Q2:8 Q1:340 |
| gsm8k_think_c16 | nano_q7c_off | 3317.8 | - | 0.06 | 4.15 | 61.5 | 4.75 | 3415 | Q16:57 Q10:48 Q6:3331 Q4:14 Q1:243 |
| humaneval_c1 | nano_q7c_dla | 1146.1 | - | 0.06 | 0.65 | 28.2 | 11.83 | 339 | Q16:360 |
| humaneval_c1 | nano_q7c_off | 1113.3 | - | 0.06 | 0.66 | 27.2 | 11.31 | 354 | Q16:375 |
| humaneval_c16 | nano_q7c_dla | 3139.4 | - | 0.05 | 4.06 | 112.5 | 11.22 | 1158 | Q16:1175 Q6:14 Q2:13 Q1:375 |
| humaneval_c16 | nano_q7c_off | 3144.8 | - | 0.05 | 4.06 | 115.0 | 11.03 | 1185 | Q16:1200 Q6:28 Q2:1 Q1:401 |
| humaneval_c4 | nano_q7c_dla | 2125.7 | - | 0.05 | 1.28 | 58.9 | 10.91 | 388 | Q16:399 Q6:8 Q4:2 Q1:24 |
| humaneval_c4 | nano_q7c_off | 2081.0 | - | 0.06 | 1.28 | 57.1 | 10.88 | 386 | Q16:400 Q6:5 Q1:34 |
| humaneval_c64 | nano_q7c_dla | 3891.7 | - | 0.05 | 14.28 | 222.3 | 5.46 | 6091 | Q16:69 Q10:432 Q6:5111 Q4:415 Q2:139 Q1:516 |
| humaneval_c64 | nano_q7c_off | 3858.9 | - | 0.05 | 14.41 | 219.6 | 5.60 | 5881 | Q16:64 Q10:523 Q6:5076 Q4:238 Q2:70 Q1:861 |
| long_c1 | nano_q7c_dla | 245.7 | - | 0.08 | 3.11 | 116.3 | 2.69 | 1129 | Q16:1153 |
| long_c1 | nano_q7c_off | 237.7 | - | 0.11 | 3.21 | 116.3 | 2.57 | 1180 | Q16:1204 |
| long_c16 | nano_q7c_dla | 773.5 | - | 10.93 | 17.59 | 273.2 | 2.13 | 3224 | Q16:1 Q6:14 Q4:149 Q3:3103 Q2:6 Q1:924 |
| long_c16 | nano_q7c_off | 763.6 | - | 9.11 | 17.86 | 278.6 | 2.11 | 3169 | Q16:5 Q6:22 Q4:57 Q3:3053 Q2:82 Q1:1033 |
| math_think_c1 | nano_q7c_dla | 986.5 | - | 0.06 | 0.99 | 27.6 | 8.38 | 5709 | Q16:5711 |
| math_think_c1 | nano_q7c_off | 592.4 | - | 0.06 | 1.50 | 26.9 | 4.98 | 9741 | Q16:4701 Q10:1006 Q6:3181 Q4:855 Q1:4 |
| math_think_c16 | nano_q7c_dla | 2903.3 | - | 0.06 | 4.75 | 173.5 | 7.18 | 56682 | Q16:33558 Q10:459 Q6:22695 Q1:91 |
| math_think_c16 | nano_q7c_off | 2145.1 | - | 0.06 | 5.70 | 114.1 | 3.96 | 99265 | Q10:1510 Q6:88133 Q4:9647 Q2:1 Q1:102 |
| warmup | nano_q7c_dla | 574.1 | - | 0.05 | 3.09 | 81.5 | - | - | - |
| warmup | nano_q7c_dla | 568.8 | 0.99x | 0.06 | 4.55 | 51.5 | - | - | - |
| warmup | nano_q7c_off | 694.9 | 1.21x | 0.05 | 2.84 | 96.9 | - | - | - |
| warmup | nano_q7c_off | 658.7 | 1.15x | 0.07 | 3.72 | 46.4 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7c_dla_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7c_dla_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7c_dla_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7c_dla_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 212 | 212 | 16 / 16 |
| nano_q7c_dla_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7c_dla_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7c_dla_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7c_dla_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7c_dla_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 16 / 16 |
| nano_q7c_dla_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 16 / 16 |
| nano_q7c_dla_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 16 / 16 |
| nano_q7c_dla_humaneval_c64 | 26896 | 0 | 0.0% | 0 | 157 | 157 | 16 / 16 |
| nano_q7c_dla_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 16 / 16 |
| nano_q7c_dla_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 16 / 16 |
| nano_q7c_dla_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 32 | 16 / 16 |
| nano_q7c_dla_math_think_c1 | 495 | 0 | 0.0% | 0 | 4 | 4 | 16 / 16 |
| nano_q7c_dla_spec | 179669 | 1296 | 0.7% | 81 | 967 | 967 | 16 / 16 |
| nano_q7c_dla_think | 7493 | 0 | 0.0% | 0 | 52 | 36 | 16 / 16 |
| nano_q7c_off_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7c_off_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7c_off_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7c_off_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 209 | 209 | 16 / 16 |
| nano_q7c_off_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7c_off_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7c_off_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7c_off_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7c_off_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 16 / 16 |
| nano_q7c_off_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 16 / 16 |
| nano_q7c_off_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 16 / 16 |
| nano_q7c_off_humaneval_c64 | 26896 | 0 | 0.0% | 0 | 166 | 166 | 16 / 16 |
| nano_q7c_off_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 16 / 16 |
| nano_q7c_off_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 16 / 16 |
| nano_q7c_off_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 32 | 16 / 16 |
| nano_q7c_off_math_think_c1 | 495 | 0 | 0.0% | 0 | 4 | 4 | 16 / 16 |
| nano_q7c_off_spec | 179669 | 1296 | 0.7% | 81 | 973 | 973 | 16 / 16 |
| nano_q7c_off_think | 7493 | 0 | 0.0% | 0 | 52 | 36 | 16 / 16 |

## What each server logged

### nano_q7c_dla

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 16 state checkpoints, 0.77 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18912 blocks (302592 tokens, 16.16 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 5.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 116.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 3.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 72.8 s
```

### nano_q7c_off

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 16 state checkpoints, 0.77 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18912 blocks (302592 tokens, 16.16 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 3.9 s
```

