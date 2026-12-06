# Run q7h-20261130-201409-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 36 |
| download_w4a | 0 | 90 |
| download_bf16 | 0 | 93 |
| install_venv | 0 | 279 |
| nano_deps | 0 | 13 |
| tests | 0 | 363 |
| ncu | 0 | 117 |
| serve | 0 | 1910 |
| environment | 0 | 7 |

## Tests on the GPU

```text
22 passed in 361.37s (0:06:01)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7h_blk | warmup | True | 607.1 | 80.50 | 181.67 | 0.06 | 38.59 | 2.98 | 208.19 |
| nano_q7h_blk | math_think_c1 | True | 985.4 | 27.23 | 30.79 | 0.06 | 9.50 | 0.99 | 12631.56 |
| nano_q7h_blk | math_think_c16 | True | 3058.2 | 182.90 | 191.23 | 0.06 | 46.68 | 4.36 | 59504.64 |
| nano_q7h_blk | warmup | True | 594.4 | 50.29 | 78.12 | 0.06 | 28.74 | 4.32 | 179.52 |
| nano_q7h_blk | alpaca_c1 | True | 358.1 | 22.92 | 27.11 | 0.08 | 8.57 | 2.68 | 696.46 |
| nano_q7h_blk | alpaca_c4 | True | 1046.6 | 39.63 | 50.91 | 0.11 | 22.66 | 3.50 | 842.81 |
| nano_q7h_blk | alpaca_c16 | True | 2233.7 | 54.89 | 103.33 | 0.07 | 28.80 | 6.29 | 1449.24 |
| nano_q7h_blk | alpaca_c64 | True | 3798.7 | 81.83 | 282.75 | 14.12 | 37.02 | 15.38 | 3988.80 |
| nano_q7h_blk | humaneval_c1 | True | 1146.8 | 28.08 | 31.80 | 0.06 | 8.16 | 0.65 | 132.93 |
| nano_q7h_blk | humaneval_c4 | True | 2040.2 | 54.09 | 79.47 | 0.05 | 18.16 | 1.35 | 304.98 |
| nano_q7h_blk | humaneval_c16 | True | 3196.4 | 132.09 | 236.58 | 0.05 | 48.03 | 3.94 | 947.53 |
| nano_q7h_blk | humaneval_c64 | True | 4603.0 | 186.48 | 231.59 | 0.05 | 103.97 | 11.62 | 2630.29 |
| nano_q7h_blk | gsm8k_c1 | True | 749.7 | 23.91 | 28.21 | 0.06 | 8.11 | 1.25 | 325.83 |
| nano_q7h_blk | gsm8k_c16 | True | 3246.0 | 64.67 | 164.14 | 0.06 | 30.35 | 4.26 | 1125.36 |
| nano_q7h_blk | long_c1 | True | 244.8 | 117.69 | 218.61 | 0.09 | 8.74 | 3.11 | 501.39 |
| nano_q7h_blk | long_c16 | True | 759.7 | 278.65 | 1869.39 | 6.35 | 131.67 | 17.49 | 2501.61 |
| nano_q7h_blk | gsm8k_think_c1 | True | 801.7 | 23.67 | 24.37 | 0.07 | 8.23 | 1.11 | 306.74 |
| nano_q7h_blk | gsm8k_think_c16 | True | 3207.2 | 68.94 | 168.49 | 0.06 | 31.15 | 4.35 | 1192.60 |
| nano_q7h_off | warmup | True | 656.2 | 60.58 | 128.69 | 0.05 | 38.59 | 2.96 | 197.25 |
| nano_q7h_off | math_think_c1 | True | 986.5 | 27.31 | 30.64 | 0.06 | 9.51 | 0.99 | 12617.90 |
| nano_q7h_off | math_think_c16 | True | 2986.2 | 182.09 | 205.06 | 0.06 | 49.72 | 4.49 | 61878.48 |
| nano_q7h_off | warmup | True | 588.5 | 49.66 | 70.17 | 0.07 | 28.34 | 4.58 | 182.40 |
| nano_q7h_off | alpaca_c1 | True | 359.0 | 22.42 | 26.60 | 0.07 | 8.58 | 2.67 | 694.09 |
| nano_q7h_off | alpaca_c4 | True | 1062.2 | 39.50 | 61.21 | 0.09 | 11.34 | 3.39 | 835.63 |
| nano_q7h_off | alpaca_c16 | True | 2235.2 | 54.92 | 96.94 | 0.06 | 28.02 | 6.30 | 1472.05 |
| nano_q7h_off | alpaca_c64 | True | 3845.2 | 81.24 | 272.55 | 14.10 | 34.55 | 15.28 | 3983.18 |
| nano_q7h_off | humaneval_c1 | True | 1152.8 | 27.69 | 32.10 | 0.06 | 8.19 | 0.64 | 132.27 |
| nano_q7h_off | humaneval_c4 | True | 2117.6 | 54.65 | 78.15 | 0.06 | 16.93 | 1.32 | 289.26 |
| nano_q7h_off | humaneval_c16 | True | 3186.4 | 118.53 | 236.40 | 0.05 | 47.26 | 3.93 | 977.30 |
| nano_q7h_off | humaneval_c64 | True | 4607.5 | 151.76 | 221.44 | 0.05 | 96.67 | 11.51 | 2623.30 |
| nano_q7h_off | gsm8k_c1 | True | 752.6 | 23.56 | 27.88 | 0.06 | 8.07 | 1.24 | 324.53 |
| nano_q7h_off | gsm8k_c16 | True | 3160.6 | 68.10 | 165.37 | 0.05 | 27.55 | 4.45 | 1193.09 |
| nano_q7h_off | long_c1 | True | 245.4 | 117.52 | 218.77 | 0.09 | 8.48 | 3.10 | 501.13 |
| nano_q7h_off | long_c16 | True | 760.6 | 254.20 | 1806.15 | 12.07 | 130.62 | 17.93 | 2405.26 |
| nano_q7h_off | gsm8k_think_c1 | True | 804.0 | 23.20 | 24.26 | 0.06 | 8.24 | 1.11 | 305.23 |
| nano_q7h_off | gsm8k_think_c16 | True | 3221.5 | 59.38 | 163.54 | 0.06 | 27.73 | 4.28 | 1173.81 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|---|---|
| nano_q7h_blk_math_think_c1 | 4 | 47851 | 1.00 | exact | 1.055 | 0.969 | 0.988 | 1.033 |
| nano_q7h_blk_math_think_c16 | 32 | 440838 | 1.00 | exact | 4.714 | 4.728 | 4.894 | 3.683 |
| nano_q7h_off_math_think_c1 | 4 | 47851 | 1.00 | exact | 1.053 | 0.968 | 0.987 | 1.032 |
| nano_q7h_off_math_think_c16 | 32 | 415155 | 1.00 | exact | 4.840 | 5.036 | 5.135 | 3.703 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q7h_blk | 358.1 | - | 0.08 | 2.68 | 22.9 | 3.00 | 1826 | Q16:1831 |
| alpaca_c1 | nano_q7h_off | 359.0 | - | 0.07 | 2.67 | 22.4 | 3.00 | 1826 | Q16:1831 |
| alpaca_c16 | nano_q7h_blk | 2233.7 | - | 0.07 | 6.29 | 54.9 | 2.50 | 5035 | Q16:1 Q6:84 Q4:2340 Q3:2643 Q2:1 Q1:125 |
| alpaca_c16 | nano_q7h_off | 2235.2 | - | 0.06 | 6.30 | 54.9 | 2.60 | 4855 | Q16:5 Q10:5 Q6:124 Q4:3865 Q3:870 Q2:28 Q1:212 |
| alpaca_c4 | nano_q7h_blk | 1046.6 | - | 0.11 | 3.50 | 39.6 | 2.61 | 1977 | Q16:37 Q6:30 Q4:1932 Q1:47 |
| alpaca_c4 | nano_q7h_off | 1062.2 | - | 0.09 | 3.39 | 39.5 | 2.64 | 1948 | Q16:32 Q10:2 Q6:122 Q4:1811 Q1:42 |
| alpaca_c64 | nano_q7h_blk | 3798.7 | - | 14.12 | 15.38 | 81.8 | 1.80 | 17730 | Q16:4 Q6:9 Q4:304 Q3:263 Q2:17201 Q1:22131 |
| alpaca_c64 | nano_q7h_off | 3845.2 | - | 14.10 | 15.28 | 81.2 | 1.86 | 11111 | Q16:3 Q6:32 Q4:554 Q3:816 Q2:9743 Q1:33462 |
| gsm8k_c1 | nano_q7h_blk | 749.7 | - | 0.06 | 1.25 | 23.9 | 6.66 | 871 | Q16:879 |
| gsm8k_c1 | nano_q7h_off | 752.6 | - | 0.06 | 1.24 | 23.6 | 6.66 | 871 | Q16:879 |
| gsm8k_c16 | nano_q7h_blk | 3246.0 | - | 0.06 | 4.26 | 64.7 | 4.67 | 3298 | Q16:35 Q10:46 Q6:3113 Q4:107 Q3:11 Q2:13 Q1:28 |
| gsm8k_c16 | nano_q7h_off | 3160.6 | - | 0.05 | 4.45 | 68.1 | 4.74 | 3160 | Q16:44 Q10:46 Q6:3115 Q1:379 |
| gsm8k_think_c1 | nano_q7h_blk | 801.7 | - | 0.07 | 1.11 | 23.7 | 7.11 | 876 | Q16:876 |
| gsm8k_think_c1 | nano_q7h_off | 804.0 | - | 0.06 | 1.11 | 23.2 | 7.11 | 876 | Q16:876 |
| gsm8k_think_c16 | nano_q7h_blk | 3207.2 | - | 0.06 | 4.35 | 68.9 | 4.74 | 3393 | Q16:47 Q10:66 Q6:3320 Q1:409 |
| gsm8k_think_c16 | nano_q7h_off | 3221.5 | - | 0.06 | 4.28 | 59.4 | 4.70 | 3421 | Q16:66 Q10:64 Q6:3325 Q3:13 Q2:1 Q1:379 |
| humaneval_c1 | nano_q7h_blk | 1146.8 | - | 0.06 | 0.65 | 28.1 | 11.83 | 339 | Q16:360 |
| humaneval_c1 | nano_q7h_off | 1152.8 | - | 0.06 | 0.64 | 27.7 | 11.83 | 339 | Q16:360 |
| humaneval_c16 | nano_q7h_blk | 3196.4 | - | 0.05 | 3.94 | 132.1 | 10.16 | 1316 | Q16:1117 Q6:130 Q4:55 Q3:13 Q2:48 Q1:78 |
| humaneval_c16 | nano_q7h_off | 3186.4 | - | 0.05 | 3.93 | 118.5 | 11.28 | 1163 | Q16:1193 Q6:14 Q1:338 |
| humaneval_c4 | nano_q7h_blk | 2040.2 | - | 0.05 | 1.35 | 54.1 | 11.09 | 381 | Q16:398 Q6:2 Q1:43 |
| humaneval_c4 | nano_q7h_off | 2117.6 | - | 0.06 | 1.32 | 54.6 | 10.93 | 388 | Q16:397 Q6:8 Q4:3 Q1:27 |
| humaneval_c64 | nano_q7h_blk | 4603.0 | - | 0.05 | 11.62 | 186.5 | 5.58 | 5990 | Q16:46 Q10:431 Q6:5339 Q4:238 Q1:452 |
| humaneval_c64 | nano_q7h_off | 4607.5 | - | 0.05 | 11.51 | 151.8 | 5.63 | 5912 | Q16:75 Q10:464 Q6:5233 Q4:178 Q2:33 Q1:654 |
| long_c1 | nano_q7h_blk | 244.8 | - | 0.09 | 3.11 | 117.7 | 2.69 | 1129 | Q16:1153 |
| long_c1 | nano_q7h_off | 245.4 | - | 0.09 | 3.10 | 117.5 | 2.69 | 1129 | Q16:1153 |
| long_c16 | nano_q7h_blk | 759.7 | - | 6.35 | 17.49 | 278.6 | 2.09 | 3534 | Q16:3 Q6:2 Q4:111 Q3:3326 Q2:140 Q1:341 |
| long_c16 | nano_q7h_off | 760.6 | - | 12.07 | 17.93 | 254.2 | 2.10 | 3324 | Q16:6 Q6:4 Q4:108 Q3:3224 Q2:20 Q1:796 |
| math_think_c1 | nano_q7h_blk | 985.4 | - | 0.06 | 0.99 | 27.2 | 8.38 | 5709 | Q16:5711 |
| math_think_c1 | nano_q7h_off | 986.5 | - | 0.06 | 0.99 | 27.3 | 8.38 | 5709 | Q16:5711 |
| math_think_c16 | nano_q7h_blk | 3058.2 | - | 0.06 | 4.36 | 182.9 | 7.29 | 60467 | Q16:35065 Q10:394 Q6:25037 Q2:1 Q1:119 |
| math_think_c16 | nano_q7h_off | 2986.2 | - | 0.06 | 4.49 | 182.1 | 7.51 | 55314 | Q16:34515 Q10:362 Q6:20464 Q2:1 Q1:60 |
| warmup | nano_q7h_blk | 607.1 | - | 0.06 | 2.98 | 80.5 | - | - | - |
| warmup | nano_q7h_blk | 594.4 | 0.98x | 0.06 | 4.32 | 50.3 | - | - | - |
| warmup | nano_q7h_off | 656.2 | 1.08x | 0.05 | 2.96 | 60.6 | - | - | - |
| warmup | nano_q7h_off | 588.5 | 0.97x | 0.07 | 4.58 | 49.7 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7h_blk_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 1 | 128 / 330 |
| nano_q7h_blk_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 2 | 43 / 330 |
| nano_q7h_blk_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 2 | 65 / 330 |
| nano_q7h_blk_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 221 | 95 | 254 / 330 |
| nano_q7h_blk_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 42 | 253 / 330 |
| nano_q7h_blk_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 27 | 231 / 330 |
| nano_q7h_blk_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 55 | 203 / 330 |
| nano_q7h_blk_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 18 | 194 / 330 |
| nano_q7h_blk_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 74 | 242 / 330 |
| nano_q7h_blk_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 254 / 330 |
| nano_q7h_blk_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 27 | 251 / 330 |
| nano_q7h_blk_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 62 | 234 / 330 |
| nano_q7h_blk_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 193 | 188 / 330 |
| nano_q7h_blk_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 52 | 251 / 330 |
| nano_q7h_blk_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 46 | 6 / 330 |
| nano_q7h_blk_math_think_c1 | 495 | 0 | 0.0% | 0 | 4 | 0 | 20 / 330 |
| nano_q7h_blk_spec | 179669 | 17360 | 9.7% | 193 | 873 | 676 | 203 / 330 |
| nano_q7h_blk_think | 7493 | 0 | 0.0% | 0 | 52 | 46 | 6 / 330 |
| nano_q7h_off_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 1 | 128 / 330 |
| nano_q7h_off_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 3 | 42 / 330 |
| nano_q7h_off_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 1 | 65 / 330 |
| nano_q7h_off_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 213 | 88 | 253 / 330 |
| nano_q7h_off_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 40 | 254 / 330 |
| nano_q7h_off_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 28 | 230 / 330 |
| nano_q7h_off_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 55 | 203 / 330 |
| nano_q7h_off_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 18 | 194 / 330 |
| nano_q7h_off_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 74 | 242 / 330 |
| nano_q7h_off_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 26 | 252 / 330 |
| nano_q7h_off_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 25 | 251 / 330 |
| nano_q7h_off_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 62 | 234 / 330 |
| nano_q7h_off_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 193 | 188 / 330 |
| nano_q7h_off_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 53 | 251 / 330 |
| nano_q7h_off_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 45 | 7 / 330 |
| nano_q7h_off_math_think_c1 | 495 | 0 | 0.0% | 0 | 4 | 0 | 20 / 330 |
| nano_q7h_off_spec | 179669 | 17360 | 9.7% | 193 | 865 | 669 | 203 / 330 |
| nano_q7h_off_think | 7493 | 0 | 0.0% | 0 | 52 | 45 | 7 / 330 |

## What each server logged

### nano_q7h_blk

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18855 blocks (301680 tokens, 16.11 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 118.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 66.2 s
```

### nano_q7h_off

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18855 blocks (301680 tokens, 16.11 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 53.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 42.2 s
```

