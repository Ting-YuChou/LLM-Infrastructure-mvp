# Run q7d-20261129-203133-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 58 |
| install_venv | 0 | 100 |
| download_w4a | 0 | 104 |
| download_bf16 | 0 | 109 |
| nano_deps | 0 | 13 |
| serve | 0 | 3276 |
| environment | 0 | 8 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7d_cpl | warmup | True | 608.5 | 106.55 | 190.28 | 0.06 | 30.24 | 2.74 | 206.67 |
| nano_q7d_cpl | math_think_c1 | True | 987.4 | 27.90 | 30.43 | 0.06 | 9.49 | 0.99 | 12604.12 |
| nano_q7d_cpl | math_think_c16 | True | 3016.1 | 178.42 | 201.64 | 0.06 | 49.10 | 4.62 | 63814.57 |
| nano_q7d_cpl | warmup | True | 617.5 | 48.31 | 56.33 | 0.10 | 28.08 | 4.38 | 178.87 |
| nano_q7d_cpl | alpaca_c1 | True | 359.2 | 22.79 | 27.54 | 0.08 | 8.61 | 2.67 | 694.52 |
| nano_q7d_cpl | alpaca_c4 | True | 1038.0 | 41.26 | 62.67 | 0.12 | 24.30 | 3.50 | 857.86 |
| nano_q7d_cpl | alpaca_c16 | True | 2226.5 | 55.54 | 90.06 | 0.06 | 29.91 | 6.25 | 1476.43 |
| nano_q7d_cpl | alpaca_c64 | True | 3816.0 | 83.00 | 282.37 | 9.41 | 43.68 | 15.50 | 3893.03 |
| nano_q7d_cpl | humaneval_c1 | True | 1140.1 | 28.90 | 32.44 | 0.06 | 8.26 | 0.65 | 133.67 |
| nano_q7d_cpl | humaneval_c4 | True | 2111.7 | 58.24 | 78.93 | 0.06 | 17.74 | 1.29 | 275.41 |
| nano_q7d_cpl | humaneval_c16 | True | 3174.7 | 119.25 | 237.60 | 0.05 | 52.68 | 4.05 | 970.64 |
| nano_q7d_cpl | humaneval_c64 | True | 3863.6 | 206.09 | 895.66 | 0.05 | 115.01 | 14.35 | 3144.20 |
| nano_q7d_cpl | gsm8k_c1 | True | 750.4 | 24.22 | 28.48 | 0.06 | 8.11 | 1.24 | 325.25 |
| nano_q7d_cpl | gsm8k_c16 | True | 3124.4 | 60.90 | 159.97 | 0.06 | 32.21 | 4.55 | 1203.36 |
| nano_q7d_cpl | long_c1 | True | 245.4 | 118.37 | 216.64 | 0.08 | 8.86 | 3.10 | 500.63 |
| nano_q7d_cpl | long_c16 | True | 758.1 | 277.66 | 1822.41 | 0.07 | 130.25 | 17.62 | 2492.50 |
| nano_q7d_cpl | gsm8k_think_c1 | True | 803.3 | 23.86 | 25.02 | 0.07 | 8.27 | 1.11 | 305.85 |
| nano_q7d_cpl | gsm8k_think_c16 | True | 3295.0 | 63.78 | 164.09 | 0.06 | 30.83 | 4.15 | 1147.87 |
| nano_q7d_off | warmup | True | 656.7 | 55.04 | 146.72 | 0.05 | 38.25 | 3.04 | 175.29 |
| nano_q7d_off | math_think_c1 | True | 987.4 | 25.69 | 32.04 | 0.07 | 9.47 | 0.99 | 12601.85 |
| nano_q7d_off | math_think_c16 | True | 2905.6 | 187.56 | 198.43 | 0.06 | 50.18 | 4.64 | 65961.97 |
| nano_q7d_off | warmup | True | 563.4 | 50.95 | 70.27 | 0.07 | 28.68 | 4.59 | 188.29 |
| nano_q7d_off | alpaca_c1 | True | 358.5 | 22.48 | 26.82 | 0.08 | 8.69 | 2.67 | 695.05 |
| nano_q7d_off | alpaca_c4 | True | 1070.0 | 40.24 | 61.55 | 0.07 | 11.39 | 3.44 | 828.14 |
| nano_q7d_off | alpaca_c16 | True | 2249.9 | 54.98 | 86.16 | 0.08 | 28.28 | 6.21 | 1435.64 |
| nano_q7d_off | alpaca_c64 | True | 3805.5 | 72.74 | 289.08 | 14.14 | 40.45 | 15.43 | 3964.55 |
| nano_q7d_off | humaneval_c1 | True | 1151.7 | 27.44 | 32.14 | 0.06 | 8.13 | 0.65 | 131.80 |
| nano_q7d_off | humaneval_c4 | True | 2071.9 | 56.79 | 74.10 | 0.06 | 17.90 | 1.32 | 276.90 |
| nano_q7d_off | humaneval_c16 | True | 3237.7 | 115.75 | 234.48 | 0.05 | 46.44 | 3.92 | 963.88 |
| nano_q7d_off | humaneval_c64 | True | 3908.9 | 207.47 | 924.77 | 0.05 | 117.15 | 14.15 | 3156.22 |
| nano_q7d_off | gsm8k_c1 | True | 752.1 | 23.36 | 27.80 | 0.08 | 8.09 | 1.24 | 324.17 |
| nano_q7d_off | gsm8k_c16 | True | 3277.9 | 65.74 | 163.40 | 0.06 | 31.60 | 4.26 | 1140.83 |
| nano_q7d_off | long_c1 | True | 245.7 | 117.96 | 217.88 | 0.10 | 8.58 | 3.10 | 501.47 |
| nano_q7d_off | long_c16 | True | 754.1 | 244.18 | 1848.88 | 0.12 | 130.13 | 17.77 | 2469.38 |
| nano_q7d_off | gsm8k_think_c1 | True | 800.6 | 24.06 | 27.79 | 0.06 | 8.40 | 1.11 | 307.89 |
| nano_q7d_off | gsm8k_think_c16 | True | 3334.4 | 64.72 | 161.62 | 0.06 | 31.16 | 4.15 | 1131.54 |
| vllm_q7d_df7 | warmup | True | 369.0 | 189.30 | 290.67 | 13.32 | 112.47 | 4.47 | 348.53 |
| vllm_q7d_df7 | math_think_c1 | True | 428.3 | 75.54 | 80.08 | 14.54 | 18.06 | 2.30 | 35993.56 |
| vllm_q7d_df7 | math_think_c16 | True | 2298.4 | 175.86 | 267.33 | 35.47 | 42.24 | 5.73 | 83819.75 |
| vllm_q7d_mtp2 | warmup | True | 415.3 | 151.65 | 222.43 | 11.15 | 62.16 | 4.12 | 291.65 |
| vllm_q7d_mtp2 | math_think_c1 | True | 224.0 | 68.42 | 69.90 | 12.36 | 16.71 | 4.38 | 53451.91 |
| vllm_q7d_mtp2 | math_think_c16 | True | 1591.3 | 138.47 | 247.83 | 22.98 | 31.56 | 7.99 | 115486.06 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|---|---|
| nano_q7d_cpl_math_think_c1 | 4 | 47851 | 1.00 | exact | 1.051 | 0.967 | 0.987 | 1.032 |
| nano_q7d_cpl_math_think_c16 | 32 | 430913 | 1.00 | exact | 4.887 | 4.895 | 4.954 | 3.877 |
| nano_q7d_off_math_think_c1 | 4 | 47851 | 1.00 | exact | 1.051 | 0.968 | 0.987 | 1.031 |
| nano_q7d_off_math_think_c16 | 32 | 427704 | 1.00 | exact | 4.959 | 5.136 | 5.383 | 3.886 |
| vllm_q7d_df7_math_think_c1 | 4 | 60678 | 6.27 | estimated | 1.889 | 2.044 | 2.248 | 2.592 |
| vllm_q7d_df7_math_think_c16 | 32 | 415061 | 6.03 | estimated | 5.366 | 5.614 | 5.840 | 5.716 |
| vllm_q7d_mtp2_math_think_c1 | 4 | 46205 | 2.86 | estimated | 3.649 | 3.940 | 4.338 | 5.225 |
| vllm_q7d_mtp2_math_think_c16 | 32 | 397180 | 2.82 | estimated | 7.035 | 7.627 | 8.412 | 8.293 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q7d_cpl | 359.2 | - | 0.08 | 2.67 | 22.8 | 3.00 | 1826 | Q16:1831 |
| alpaca_c1 | nano_q7d_off | 358.5 | - | 0.08 | 2.67 | 22.5 | 3.00 | 1826 | Q16:1831 |
| alpaca_c16 | nano_q7d_cpl | 2226.5 | - | 0.06 | 6.25 | 55.5 | 2.57 | 4852 | Q16:1 Q6:128 Q4:3551 Q3:1212 Q2:1 Q1:256 |
| alpaca_c16 | nano_q7d_off | 2249.9 | - | 0.08 | 6.21 | 55.0 | 2.61 | 4774 | Q16:4 Q6:90 Q4:3719 Q3:1001 Q1:279 |
| alpaca_c4 | nano_q7d_cpl | 1038.0 | - | 0.12 | 3.50 | 41.3 | 2.59 | 1984 | Q16:25 Q6:40 Q4:1935 Q2:1 Q1:65 |
| alpaca_c4 | nano_q7d_off | 1070.0 | - | 0.07 | 3.44 | 40.2 | 2.61 | 1974 | Q16:24 Q10:2 Q6:38 Q4:1931 Q1:44 |
| alpaca_c64 | nano_q7d_cpl | 3816.0 | - | 9.41 | 15.50 | 83.0 | 2.17 | 21983 | Q16:4 Q6:37 Q4:1216 Q3:14627 Q2:6179 Q1:6256 |
| alpaca_c64 | nano_q7d_off | 3805.5 | - | 14.14 | 15.43 | 72.7 | 1.83 | 16058 | Q16:3 Q6:32 Q4:526 Q3:505 Q2:15036 Q1:24698 |
| gsm8k_c1 | nano_q7d_cpl | 750.4 | - | 0.06 | 1.24 | 24.2 | 6.66 | 871 | Q16:879 |
| gsm8k_c1 | nano_q7d_off | 752.1 | - | 0.08 | 1.24 | 23.4 | 6.66 | 871 | Q16:879 |
| gsm8k_c16 | nano_q7d_cpl | 3124.4 | - | 0.06 | 4.55 | 60.9 | 3.67 | 4199 | Q16:26 Q6:489 Q4:3669 Q3:25 Q2:21 Q1:31 |
| gsm8k_c16 | nano_q7d_off | 3277.9 | - | 0.06 | 4.26 | 65.7 | 4.68 | 3305 | Q16:45 Q10:47 Q6:3097 Q4:105 Q3:48 Q2:1 Q1:14 |
| gsm8k_think_c1 | nano_q7d_cpl | 803.3 | - | 0.07 | 1.11 | 23.9 | 7.11 | 876 | Q16:876 |
| gsm8k_think_c1 | nano_q7d_off | 800.6 | - | 0.06 | 1.11 | 24.1 | 7.11 | 876 | Q16:876 |
| gsm8k_think_c16 | nano_q7d_cpl | 3295.0 | - | 0.06 | 4.15 | 63.8 | 4.69 | 3490 | Q16:54 Q10:47 Q6:3319 Q4:104 Q2:1 Q1:88 |
| gsm8k_think_c16 | nano_q7d_off | 3334.4 | - | 0.06 | 4.15 | 64.7 | 4.69 | 3502 | Q16:55 Q10:48 Q6:3308 Q4:55 Q3:51 Q2:24 Q1:29 |
| humaneval_c1 | nano_q7d_cpl | 1140.1 | - | 0.06 | 0.65 | 28.9 | 11.83 | 339 | Q16:360 |
| humaneval_c1 | nano_q7d_off | 1151.7 | - | 0.06 | 0.65 | 27.4 | 11.83 | 339 | Q16:360 |
| humaneval_c16 | nano_q7d_cpl | 3174.7 | - | 0.05 | 4.05 | 119.2 | 9.17 | 1464 | Q16:1033 Q6:226 Q4:187 Q3:14 Q2:38 Q1:43 |
| humaneval_c16 | nano_q7d_off | 3237.7 | - | 0.05 | 3.92 | 115.8 | 10.07 | 1330 | Q16:1091 Q6:187 Q4:54 Q3:40 Q2:1 Q1:103 |
| humaneval_c4 | nano_q7d_cpl | 2111.7 | - | 0.06 | 1.29 | 58.2 | 10.97 | 386 | Q16:397 Q6:4 Q4:3 Q2:3 Q1:24 |
| humaneval_c4 | nano_q7d_off | 2071.9 | - | 0.06 | 1.32 | 56.8 | 10.97 | 386 | Q16:393 Q6:4 Q4:3 Q2:2 Q1:33 |
| humaneval_c64 | nano_q7d_cpl | 3863.6 | - | 0.05 | 14.35 | 206.1 | 5.87 | 5588 | Q16:94 Q10:792 Q6:4712 Q4:61 Q2:18 Q1:1012 |
| humaneval_c64 | nano_q7d_off | 3908.9 | - | 0.05 | 14.15 | 207.5 | 5.59 | 5891 | Q16:48 Q10:562 Q6:4851 Q4:471 Q2:37 Q1:792 |
| long_c1 | nano_q7d_cpl | 245.4 | - | 0.08 | 3.10 | 118.4 | 2.69 | 1129 | Q16:1153 |
| long_c1 | nano_q7d_off | 245.7 | - | 0.10 | 3.10 | 118.0 | 2.69 | 1129 | Q16:1153 |
| long_c16 | nano_q7d_cpl | 758.1 | - | 0.07 | 17.62 | 277.7 | 2.21 | 3431 | Q16:1 Q6:33 Q4:1789 Q3:1534 Q2:110 Q1:154 |
| long_c16 | nano_q7d_off | 754.1 | - | 0.12 | 17.77 | 244.2 | 2.11 | 3555 | Q16:10 Q4:115 Q3:3373 Q2:94 Q1:199 |
| math_think_c1 | nano_q7d_cpl | 987.4 | - | 0.06 | 0.99 | 27.9 | 8.38 | 5709 | Q16:5711 |
| math_think_c1 | nano_q7d_off | 987.4 | - | 0.07 | 0.99 | 25.7 | 8.38 | 5709 | Q16:5711 |
| math_think_c1 | vllm_q7d_df7 | 428.3 | - | 14.54 | 2.30 | 75.5 | 6.27 | 9683 | 0.94 0.86 0.80 0.74 0.69 0.64 0.60 |
| math_think_c1 | vllm_q7d_mtp2 | 224.0 | - | 12.36 | 4.38 | 68.4 | 2.87 | 16107 | 0.96 0.91 |
| math_think_c16 | nano_q7d_cpl | 3016.1 | - | 0.06 | 4.62 | 178.4 | 6.52 | 66081 | Q16:22687 Q10:4428 Q6:38994 Q2:1 Q1:60 |
| math_think_c16 | nano_q7d_off | 2905.6 | - | 0.06 | 4.64 | 187.6 | 7.58 | 56434 | Q16:39477 Q10:256 Q6:16731 Q1:106 |
| math_think_c16 | vllm_q7d_df7 | 2298.4 | - | 35.47 | 5.73 | 175.9 | 6.03 | 68860 | 0.93 0.84 0.76 0.70 0.65 0.60 0.55 |
| math_think_c16 | vllm_q7d_mtp2 | 1591.3 | - | 22.98 | 7.99 | 138.5 | 2.83 | 140198 | 0.95 0.88 |
| warmup | nano_q7d_cpl | 608.5 | - | 0.06 | 2.74 | 106.5 | - | - | - |
| warmup | nano_q7d_cpl | 617.5 | 1.01x | 0.10 | 4.38 | 48.3 | - | - | - |
| warmup | nano_q7d_off | 656.7 | 1.08x | 0.05 | 3.04 | 55.0 | - | - | - |
| warmup | nano_q7d_off | 563.4 | 0.93x | 0.07 | 4.59 | 51.0 | - | - | - |
| warmup | vllm_q7d_df7 | 369.0 | - | 13.32 | 4.47 | 189.3 | - | - | - |
| warmup | vllm_q7d_mtp2 | 415.3 | 1.13x | 11.15 | 4.12 | 151.7 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7d_cpl_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7d_cpl_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7d_cpl_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7d_cpl_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 210 | 210 | 16 / 16 |
| nano_q7d_cpl_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7d_cpl_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7d_cpl_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7d_cpl_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7d_cpl_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 16 / 16 |
| nano_q7d_cpl_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 16 / 16 |
| nano_q7d_cpl_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 16 / 16 |
| nano_q7d_cpl_humaneval_c64 | 26896 | 0 | 0.0% | 0 | 158 | 158 | 16 / 16 |
| nano_q7d_cpl_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 16 / 16 |
| nano_q7d_cpl_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 16 / 16 |
| nano_q7d_cpl_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 32 | 16 / 16 |
| nano_q7d_cpl_math_think_c1 | 495 | 0 | 0.0% | 0 | 4 | 4 | 16 / 16 |
| nano_q7d_cpl_spec | 179669 | 1296 | 0.7% | 81 | 966 | 966 | 16 / 16 |
| nano_q7d_cpl_think | 7493 | 0 | 0.0% | 0 | 52 | 36 | 16 / 16 |
| nano_q7d_off_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7d_off_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7d_off_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7d_off_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 212 | 212 | 16 / 16 |
| nano_q7d_off_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7d_off_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7d_off_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7d_off_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 16 / 16 |
| nano_q7d_off_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 66 | 66 | 16 / 16 |
| nano_q7d_off_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 16 / 16 |
| nano_q7d_off_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 16 / 16 |
| nano_q7d_off_humaneval_c64 | 26896 | 0 | 0.0% | 0 | 160 | 160 | 16 / 16 |
| nano_q7d_off_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 16 / 16 |
| nano_q7d_off_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 16 / 16 |
| nano_q7d_off_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 32 | 16 / 16 |
| nano_q7d_off_math_think_c1 | 495 | 0 | 0.0% | 0 | 4 | 4 | 16 / 16 |
| nano_q7d_off_spec | 179669 | 1296 | 0.7% | 81 | 971 | 971 | 16 / 16 |
| nano_q7d_off_think | 7493 | 0 | 0.0% | 0 | 52 | 36 | 16 / 16 |

## vLLM's prefix cache over each workload (/metrics before and after)

| server and workload | prompt tokens | from the cache | share |
|---|---|---|---|
| vllm_q7d_df7_math_think_c16 | 4157 | 0 | 0.0% |
| vllm_q7d_df7_math_think_c1 | 495 | 0 | 0.0% |
| vllm_q7d_df7_think | 7493 | 0 | 0.0% |
| vllm_q7d_mtp2_math_think_c16 | 4157 | 0 | 0.0% |
| vllm_q7d_mtp2_math_think_c1 | 495 | 0 | 0.0% |
| vllm_q7d_mtp2_think | 7493 | 0 | 0.0% |

## What each server logged

### nano_q7d_cpl

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 16 state checkpoints, 0.77 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18912 blocks (302592 tokens, 16.16 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 123.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 75.8 s
```

### nano_q7d_off

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 16 state checkpoints, 0.77 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18912 blocks (302592 tokens, 16.16 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.1 s
```

### vllm_q7d_df7

```text
(APIServer pid=13499) INFO 11-30 05:17:34 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=13499) INFO 11-30 05:17:34 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 20480, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mo
(APIServer pid=13499) INFO 11-30 05:17:59 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=13499) INFO 11-30 05:18:12 [speculative.py:1478] Overriding draft model max model len from 262144 to 20480
(APIServer pid=13499) INFO 11-30 05:18:12 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=13499) INFO 11-30 05:18:12 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=13499) WARNING 11-30 05:18:12 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=13895) INFO 11-30 05:18:29 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=7), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=No
(EngineCore pid=13895) INFO 11-30 05:18:33 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=13895) INFO 11-30 05:18:33 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=13895) INFO 11-30 05:18:33 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=13895) INFO 11-30 05:18:33 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=13895) INFO 11-30 05:18:33 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=13895) INFO 11-30 05:18:33 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=13895) INFO 11-30 05:18:37 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=13895) WARNING 11-30 05:18:37 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_b
```

### vllm_q7d_mtp2

```text
(APIServer pid=16761) INFO 11-30 05:27:46 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=16761) INFO 11-30 05:27:46 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 20480, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_s
(APIServer pid=16761) INFO 11-30 05:27:50 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=16761) WARNING 11-30 05:28:05 [config.py:94] Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer,which may result in lower acceptance rate
(APIServer pid=16761) INFO 11-30 05:28:05 [speculative.py:1478] Overriding draft model max model len from 262144 to 20480
(APIServer pid=16761) INFO 11-30 05:28:05 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=16761) INFO 11-30 05:28:05 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=16761) WARNING 11-30 05:28:05 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=17022) INFO 11-30 05:28:21 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=2), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=Non
(EngineCore pid=17022) INFO 11-30 05:28:25 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=17022) INFO 11-30 05:28:25 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=17022) INFO 11-30 05:28:25 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=17022) INFO 11-30 05:28:25 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=17022) INFO 11-30 05:28:25 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=17022) INFO 11-30 05:28:25 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=17022) INFO 11-30 05:28:32 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCor
```

