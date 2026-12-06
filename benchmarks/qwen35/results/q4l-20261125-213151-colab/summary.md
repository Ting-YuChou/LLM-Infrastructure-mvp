# Run q4l-20261125-213151-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 71 |
| install_venv | 0 | 101 |
| download_w4a | 0 | 106 |
| download_bf16 | 0 | 107 |
| nano_deps | 0 | 15 |
| serve | 0 | 2751 |
| environment | 0 | 5 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4l | warmup | True | 478.8 | 63.13 | 173.61 | 0.05 | 52.79 | 4.61 | 227.80 |
| nano_q4l | fewshot_c1 | True | 619.9 | 43.44 | 208.02 | 0.06 | 8.59 | 1.16 | 208.01 |
| nano_q4l | fewshot_c16 | True | 2105.8 | 90.86 | 227.72 | 0.05 | 65.71 | 6.23 | 809.36 |
| nano_q4l | fewshot_c64 | True | 3260.6 | 226.62 | 694.97 | 0.05 | 155.68 | 16.64 | 2111.72 |
| nano_q4l | docqa_c1 | True | 350.9 | 68.51 | 282.99 | 0.05 | 8.68 | 2.16 | 584.43 |
| nano_q4l | docqa_c16 | True | 1142.2 | 127.90 | 3995.72 | 0.05 | 132.82 | 8.04 | 1997.84 |
| nano_q4l | docqa_c64 | True | 2123.8 | 167.15 | 10448.66 | 0.06 | 146.07 | 18.38 | 4834.53 |
| nano_q4lp | warmup | True | 499.0 | 66.96 | 89.80 | 5.82 | 6.85 | 5.83 | 247.20 |
| nano_q4lp | fewshot_c1 | True | 170.4 | 41.70 | 189.14 | 5.52 | 5.78 | 5.52 | 713.90 |
| nano_q4lp | fewshot_c16 | True | 1426.8 | 75.88 | 242.45 | 7.37 | 39.01 | 9.61 | 1161.01 |
| nano_q4lp | fewshot_c64 | True | 2652.2 | 107.64 | 677.44 | 15.34 | 44.70 | 21.46 | 2568.11 |
| nano_q4lp | docqa_c1 | True | 164.5 | 65.66 | 279.74 | 5.53 | 5.73 | 5.54 | 1279.34 |
| nano_q4lp | docqa_c16 | True | 1028.5 | 118.48 | 3616.98 | 8.15 | 119.41 | 9.83 | 2474.60 |
| nano_q4lp | docqa_c64 | True | 2120.2 | 128.83 | 9365.14 | 16.96 | 128.87 | 19.49 | 5073.57 |
| vllm_q4l | warmup | True | 413.3 | 93.74 | 107.09 | 6.81 | 7.97 | 6.76 | 301.88 |
| vllm_q4l | fewshot_c1 | True | 143.5 | 63.21 | 207.15 | 6.47 | 6.83 | 6.47 | 919.81 |
| vllm_q4l | fewshot_c16 | True | 1038.2 | 111.95 | 734.66 | 8.56 | 52.83 | 13.02 | 1591.23 |
| vllm_q4l | fewshot_c64 | True | 1456.8 | 216.15 | 2761.74 | 17.17 | 171.37 | 40.34 | 4847.94 |
| vllm_q4l | docqa_c1 | True | 140.0 | 99.21 | 294.96 | 6.46 | 6.79 | 6.46 | 1464.50 |
| vllm_q4l | docqa_c16 | True | 901.2 | 165.73 | 4107.66 | 9.15 | 144.75 | 11.85 | 3050.06 |
| vllm_q4l | docqa_c64 | True | 1716.9 | 223.34 | 9521.92 | 18.40 | 155.04 | 27.12 | 7085.38 |
| vllm_q4l_df7 | warmup | True | 323.6 | 146.19 | 264.76 | 12.95 | 71.19 | 5.88 | 352.16 |
| vllm_q4l_df7 | fewshot_c1 | True | 361.1 | 72.27 | 217.96 | 12.43 | 12.88 | 2.13 | 348.67 |
| vllm_q4l_df7 | fewshot_c16 | True | 1203.4 | 252.15 | 844.26 | 28.83 | 121.61 | 10.26 | 1366.43 |
| vllm_q4l_df7 | fewshot_c64 | True | 1558.3 | 1306.33 | 3833.07 | 157.56 | 208.85 | 28.77 | 4639.09 |
| vllm_q4l_df7 | docqa_c1 | True | 231.9 | 111.86 | 325.29 | 12.78 | 13.29 | 3.44 | 892.24 |
| vllm_q4l_df7 | docqa_c16 | True | 904.4 | 216.07 | 4580.59 | 30.21 | 174.77 | 11.21 | 2670.70 |
| vllm_q4l_df7 | docqa_c64 | True | 613.5 | 10854.71 | 16145.59 | 197.65 | 222.95 | 54.11 | 22781.20 |
| vllm_q4l_df15 | warmup | True | 357.2 | 140.44 | 156.78 | 17.30 | 70.55 | 5.60 | 306.43 |
| vllm_q4l_df15 | fewshot_c1 | True | 400.2 | 72.30 | 211.33 | 14.01 | 14.49 | 1.84 | 331.65 |
| vllm_q4l_df15 | fewshot_c16 | True | 1360.6 | 238.70 | 597.78 | 44.50 | 118.11 | 8.46 | 1199.15 |
| vllm_q4l_df15 | fewshot_c64 | True | 1494.7 | 3565.40 | 4487.09 | 111.94 | 144.10 | 14.31 | 5066.36 |
| vllm_q4l_df15 | docqa_c1 | True | 230.1 | 75.83 | 309.88 | 14.37 | 14.89 | 3.55 | 908.21 |
| vllm_q4l_df15 | docqa_c16 | True | 772.7 | 230.96 | 4911.72 | 46.79 | 175.33 | 13.79 | 3177.40 |
| vllm_q4l_df15 | docqa_c64 | True | 475.8 | 20583.90 | 24382.82 | 161.74 | 202.69 | 40.66 | 29434.91 |
| vllm_q4l_mtp3 | warmup | True | 410.7 | 130.59 | 183.73 | 12.84 | 64.22 | 5.73 | 290.34 |
| vllm_q4l_mtp3 | fewshot_c1 | True | 237.5 | 67.01 | 210.04 | 12.73 | 13.13 | 3.64 | 562.36 |
| vllm_q4l_mtp3 | fewshot_c16 | True | 1154.3 | 213.78 | 828.08 | 21.28 | 115.60 | 11.10 | 1443.69 |
| vllm_q4l_mtp3 | fewshot_c64 | True | 1640.8 | 413.25 | 3283.49 | 106.98 | 202.81 | 33.52 | 4331.45 |
| vllm_q4l_mtp3 | docqa_c1 | True | 190.6 | 106.26 | 332.29 | 13.00 | 13.46 | 4.46 | 1110.18 |
| vllm_q4l_mtp3 | docqa_c16 | True | 949.0 | 219.89 | 4534.80 | 22.59 | 168.37 | 10.74 | 2636.97 |
| vllm_q4l_mtp3 | docqa_c64 | True | 1601.4 | 315.63 | 10801.00 | 66.05 | 194.80 | 27.63 | 7270.81 |

## nano's step trace: nano_q4l (7 sessions, one per workload)

### Session 0

Session: 1.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 47 | 0.50 | 50% | 10.7 | 0.5 / 0.7 | 0 | 3.2 |
| prompt rows 1-256 | 12 | 0.50 | 50% | 41.7 | 41.1 / 43.4 | 421 | 2.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.5 / 0.8 / 57.1 | 20.5 / 7.6 / 50.2 | 6.5 / 8.2 / 10.2 | 1.0 | 42.8 / 41.6 / 54.2 | 2.8 / 2.6 / 4.9 | 84.1 / 61.5 / 166.3 |

### Session 1

Session: 5.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 481 | 3.93 | 78% | 8.2 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 23 | 0.87 | 17% | 37.9 | 31.3 / 33.5 | 1,739 | 0.0 |
| 257-896 | 1 | 0.09 | 2% | 91.7 | 38.2 / 38.2 | 647 | 0.0 |
| 897-2,048 | 1 | 0.15 | 3% | 151.2 | 62.0 / 62.0 | 1,536 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 23 | 7.1 / 7.1 / 7.5 | 1.1 / 1.1 / 1.2 | 1.3 / 1.2 / 1.4 | 1.0 | 32.1 / 31.5 / 33.7 | 0.5 / 0.4 / 0.5 | 42.1 / 41.6 / 43.4 |
| miss | 1 | 8.6 / 8.6 / 8.6 | 1.2 / 1.2 / 1.2 | 0.1 / 0.1 / 0.1 | 2.0 | 242.9 / 242.9 / 242.9 | 0.7 / 0.7 / 0.7 | 253.5 / 253.5 / 253.5 |

### Session 2

Session: 3.92 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 109 | 2.02 | 52% | 18.5 | 0.8 / 0.9 | 0 | 12.0 |
| prompt rows 1-256 | 41 | 1.73 | 44% | 42.1 | 39.9 / 40.9 | 3,191 | 13.6 |
| 257-896 | 2 | 0.17 | 4% | 85.5 | 47.4 / 47.4 | 1,106 | 3.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 19.6 / 7.7 / 61.0 | 24.2 / 22.7 / 50.6 | 9.5 / 5.3 / 21.5 | 1.0 | 49.6 / 40.8 / 90.0 | 7.1 / 5.7 / 9.8 | 110.1 / 87.9 / 212.3 |

### Session 3

Session: 10.19 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 94 | 3.55 | 35% | 37.8 | 1.5 / 2.1 | 0 | 37.0 |
| prompt rows 1-256 | 63 | 4.76 | 47% | 75.6 | 45.2 / 48.1 | 8,528 | 57.1 |
| 257-896 | 14 | 1.40 | 14% | 100.3 | 48.5 / 51.5 | 5,731 | 52.9 |
| 897-2,048 | 3 | 0.47 | 5% | 155.4 | 69.6 / 69.9 | 3,668 | 27.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 65.0 / 20.7 / 244.1 | 56.9 / 50.7 / 114.2 | 15.2 / 6.5 / 60.3 | 1.0 | 92.1 / 84.2 / 141.5 | 25.3 / 20.1 / 40.0 | 254.5 / 207.7 / 472.4 |

### Session 4

Session: 13.48 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1318 | 10.83 | 80% | 8.2 | 0.5 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 12 | 0.57 | 4% | 47.2 | 30.3 / 31.4 | 386 | 0.0 |
| 257-896 | 5 | 0.46 | 3% | 92.1 | 38.0 / 39.1 | 3,814 | 0.0 |
| 897-2,048 | 13 | 1.62 | 12% | 124.8 | 59.8 / 68.0 | 18,094 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 11.1 / 11.2 / 11.5 | 1.1 / 1.0 / 1.2 | 1.3 / 1.3 / 1.4 | 1.0 | 49.7 / 31.5 / 91.8 | 0.5 / 0.4 / 0.7 | 63.7 / 45.2 / 105.7 |
| miss | 6 | 12.8 / 13.0 / 13.4 | 1.0 / 1.1 / 1.1 | 0.1 / 0.1 / 0.1 | 2.0 | 243.6 / 241.5 / 270.8 | 0.8 / 0.8 / 0.8 | 258.3 / 255.9 / 286.1 |

### Session 5

Session: 11.10 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 243 | 4.55 | 41% | 18.7 | 0.8 / 1.0 | 0 | 14.1 |
| prompt rows 1-256 | 31 | 1.34 | 12% | 43.2 | 40.7 / 41.6 | 1,429 | 14.3 |
| 257-896 | 8 | 0.69 | 6% | 86.2 | 46.7 / 46.9 | 5,182 | 13.9 |
| 897-2,048 | 35 | 4.52 | 41% | 129.1 | 65.9 / 76.2 | 51,341 | 7.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 15.2 / 12.2 / 24.2 | 33.4 / 18.1 / 91.1 | 15.5 / 18.6 / 23.4 | 1.0 | 59.8 / 41.0 / 113.2 | 5.8 / 5.7 / 8.0 | 129.7 / 103.3 / 213.2 |
| miss | 16 | 93.6 / 98.5 / 163.1 | 75.2 / 85.2 / 129.4 | 1663.1 / 1782.0 / 3230.4 | 2.9 | 380.1 / 392.8 / 441.0 | 26.3 / 3.1 / 129.2 | 2238.4 / 2335.2 / 3917.2 |

### Session 6

Session: 26.81 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 354 | 9.93 | 37% | 28.1 | 2.0 / 2.8 | 0 | 56.7 |
| prompt rows 1-256 | 114 | 6.33 | 24% | 55.5 | 43.3 / 47.7 | 5,670 | 60.8 |
| 897-2,048 | 78 | 10.55 | 39% | 135.3 | 73.9 / 78.4 | 115,058 | 20.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 91.0 / 21.1 / 429.1 | 41.7 / 29.3 / 87.1 | 1271.7 / 5.4 / 7996.4 | 1.1 | 73.5 / 53.5 / 142.6 | 20.7 / 14.7 / 25.6 | 1498.6 / 145.6 / 8666.4 |
| miss | 32 | 185.8 / 177.9 / 318.2 | 71.4 / 78.6 / 121.8 | 3791.6 / 3788.1 / 7009.8 | 3.0 | 403.3 / 398.9 / 455.9 | 46.2 / 5.2 / 139.2 | 4498.4 / 4471.8 / 7829.7 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| docqa_c1 | nano_q4l | 350.9 | 2.13x | 0.05 | 2.16 | 68.5 | 3.67 | 1306 | Q16:1318 |
| docqa_c1 | nano_q4lp | 164.5 | - | 5.53 | 5.54 | 65.7 | - | - | - |
| docqa_c1 | vllm_q4l | 140.0 | - | 6.46 | 6.46 | 99.2 | - | - | - |
| docqa_c1 | vllm_q4l_df15 | 230.1 | 1.64x | 14.37 | 3.55 | 75.8 | 3.88 | 1225 | 0.79 0.54 0.39 0.29 0.22 0.16 0.12 0.10 |
| docqa_c1 | vllm_q4l_df7 | 231.9 | 1.66x | 12.78 | 3.44 | 111.9 | 3.63 | 1305 | 0.81 0.57 0.42 0.31 0.23 0.17 0.12 |
| docqa_c1 | vllm_q4l_mtp3 | 190.6 | 1.36x | 13.00 | 4.46 | 106.3 | 2.91 | 1634 | 0.81 0.63 0.47 |
| docqa_c16 | nano_q4l | 1142.2 | 1.11x | 0.05 | 8.04 | 127.9 | 3.07 | 4101 | Q16:3 Q10:16 Q6:2228 Q4:1614 Q3:271 Q1:136 |
| docqa_c16 | nano_q4lp | 1028.5 | - | 8.15 | 9.83 | 118.5 | - | - | - |
| docqa_c16 | vllm_q4l | 901.2 | - | 9.15 | 11.85 | 165.7 | - | - | - |
| docqa_c16 | vllm_q4l_df15 | 772.7 | 0.86x | 46.79 | 13.79 | 231.0 | 3.77 | 3403 | 0.77 0.55 0.38 0.28 0.21 0.16 0.12 0.09 |
| docqa_c16 | vllm_q4l_df7 | 904.4 | 1.00x | 30.21 | 11.21 | 216.1 | 3.53 | 3607 | 0.78 0.55 0.40 0.29 0.22 0.17 0.12 |
| docqa_c16 | vllm_q4l_mtp3 | 949.0 | 1.05x | 22.59 | 10.74 | 219.9 | 2.84 | 4461 | 0.80 0.60 0.44 |
| docqa_c64 | nano_q4l | 2123.8 | 1.00x | 0.06 | 18.38 | 167.2 | 2.60 | 17889 | Q16:1 Q6:61 Q4:8741 Q3:8842 Q2:307 Q1:10649 |
| docqa_c64 | nano_q4lp | 2120.2 | - | 16.96 | 19.49 | 128.8 | - | - | - |
| docqa_c64 | vllm_q4l | 1716.9 | - | 18.40 | 27.12 | 223.3 | - | - | - |
| docqa_c64 | vllm_q4l_df15 | 475.8 | 0.28x | 161.74 | 40.66 | 20583.9 | 3.57 | 16149 | 0.76 0.52 0.35 0.25 0.18 0.14 0.10 0.07 |
| docqa_c64 | vllm_q4l_df7 | 613.5 | 0.36x | 197.65 | 54.11 | 10854.7 | 3.38 | 16928 | 0.77 0.53 0.37 0.27 0.20 0.15 0.10 |
| docqa_c64 | vllm_q4l_mtp3 | 1601.4 | 0.93x | 66.05 | 27.63 | 315.6 | 2.81 | 20289 | 0.80 0.59 0.42 |
| fewshot_c1 | nano_q4l | 619.9 | 3.64x | 0.06 | 1.16 | 43.4 | 6.89 | 459 | Q16:481 |
| fewshot_c1 | nano_q4lp | 170.4 | - | 5.52 | 5.52 | 41.7 | - | - | - |
| fewshot_c1 | vllm_q4l | 143.5 | - | 6.47 | 6.47 | 63.2 | - | - | - |
| fewshot_c1 | vllm_q4l_df15 | 400.2 | 2.79x | 14.01 | 1.84 | 72.3 | 7.20 | 456 | 0.92 0.82 0.71 0.63 0.55 0.47 0.39 0.35 |
| fewshot_c1 | vllm_q4l_df7 | 361.1 | 2.52x | 12.43 | 2.13 | 72.3 | 5.79 | 551 | 0.93 0.85 0.75 0.68 0.60 0.54 0.45 |
| fewshot_c1 | vllm_q4l_mtp3 | 237.5 | 1.66x | 12.73 | 3.64 | 67.0 | 3.50 | 951 | 0.95 0.84 0.71 |
| fewshot_c16 | nano_q4l | 2105.8 | 1.48x | 0.05 | 6.23 | 90.9 | 4.68 | 1761 | Q16:42 Q10:16 Q6:1732 Q1:86 |
| fewshot_c16 | nano_q4lp | 1426.8 | - | 7.37 | 9.61 | 75.9 | - | - | - |
| fewshot_c16 | vllm_q4l | 1038.2 | - | 8.56 | 13.02 | 112.0 | - | - | - |
| fewshot_c16 | vllm_q4l_df15 | 1360.6 | 1.31x | 44.50 | 8.46 | 238.7 | 6.80 | 1219 | 0.90 0.78 0.67 0.58 0.50 0.44 0.38 0.33 |
| fewshot_c16 | vllm_q4l_df7 | 1203.4 | 1.16x | 28.83 | 10.26 | 252.2 | 5.52 | 1492 | 0.91 0.82 0.72 0.63 0.55 0.48 0.41 |
| fewshot_c16 | vllm_q4l_mtp3 | 1154.3 | 1.11x | 21.28 | 11.10 | 213.8 | 3.47 | 2376 | 0.94 0.83 0.70 |
| fewshot_c64 | nano_q4l | 3260.6 | 1.23x | 0.05 | 16.64 | 226.6 | 4.50 | 7339 | Q16:14 Q10:18 Q6:6402 Q4:989 Q1:480 |
| fewshot_c64 | nano_q4lp | 2652.2 | - | 15.34 | 21.46 | 107.6 | - | - | - |
| fewshot_c64 | vllm_q4l | 1456.8 | - | 17.17 | 40.34 | 216.2 | - | - | - |
| fewshot_c64 | vllm_q4l_df15 | 1494.7 | 1.03x | 111.94 | 14.31 | 3565.4 | 6.74 | 4989 | 0.90 0.78 0.66 0.57 0.49 0.42 0.37 0.32 |
| fewshot_c64 | vllm_q4l_df7 | 1558.3 | 1.07x | 157.56 | 28.77 | 1306.3 | 5.44 | 6127 | 0.91 0.81 0.71 0.62 0.54 0.47 0.40 |
| fewshot_c64 | vllm_q4l_mtp3 | 1640.8 | 1.13x | 106.98 | 33.52 | 413.2 | 3.46 | 9672 | 0.93 0.83 0.70 |
| warmup | nano_q4l | 478.8 | - | 0.05 | 4.61 | 63.1 | - | - | - |
| warmup | nano_q4lp | 499.0 | 1.04x | 5.82 | 5.83 | 67.0 | - | - | - |
| warmup | vllm_q4l | 413.3 | - | 6.81 | 6.76 | 93.7 | - | - | - |
| warmup | vllm_q4l_df15 | 357.2 | 0.86x | 17.30 | 5.60 | 140.4 | - | - | - |
| warmup | vllm_q4l_df7 | 323.6 | 0.78x | 12.95 | 5.88 | 146.2 | - | - | - |
| warmup | vllm_q4l_mtp3 | 410.7 | 0.99x | 12.84 | 5.73 | 130.6 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4l_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4l_docqa_c1 | 68470 | 46176 | 67.4% | 18 | 42 | 42 | 176 / 176 |
| nano_q4l_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q4l_fewshot_c16 | 140489 | 136192 | 96.9% | 64 | 64 | 0 | 107 / 176 |
| nano_q4l_fewshot_c1 | 52786 | 48864 | 92.6% | 23 | 27 | 0 | 43 / 176 |
| nano_q4l_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 187 | 176 / 176 |
| nano_q4l_specpc | 1780917 | 1553376 | 87.2% | 633 | 890 | 714 | 176 / 176 |
| nano_q4lp_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 232 / 232 |
| nano_q4lp_docqa_c1 | 68470 | 46176 | 67.4% | 18 | 42 | 42 | 232 / 232 |
| nano_q4lp_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 232 / 232 |
| nano_q4lp_fewshot_c16 | 140489 | 136192 | 96.9% | 64 | 64 | 0 | 107 / 232 |
| nano_q4lp_fewshot_c1 | 52786 | 48864 | 92.6% | 23 | 27 | 0 | 43 / 232 |
| nano_q4lp_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 131 | 232 / 232 |
| nano_q4lp_specpc | 1780917 | 1553376 | 87.2% | 633 | 890 | 658 | 232 / 232 |

## vLLM's prefix cache over each workload (/metrics before and after)

| server and workload | prompt tokens | from the cache | share |
|---|---|---|---|
| vllm_q4l_df15_docqa_c16 | 187712 | 128640 | 68.5% |
| vllm_q4l_df15_docqa_c1 | 68470 | 46080 | 67.3% |
| vllm_q4l_df15_docqa_c64 | 768344 | 0 | 0.0% |
| vllm_q4l_df15_fewshot_c16 | 140489 | 122880 | 87.5% |
| vllm_q4l_df15_fewshot_c1 | 52786 | 44160 | 83.7% |
| vllm_q4l_df15_fewshot_c64 | 562695 | 491520 | 87.4% |
| vllm_q4l_df15_specpc | 1780917 | 833280 | 46.8% |
| vllm_q4l_df7_docqa_c16 | 187712 | 122688 | 65.4% |
| vllm_q4l_df7_docqa_c1 | 68470 | 40896 | 59.7% |
| vllm_q4l_df7_docqa_c64 | 768344 | 67392 | 8.8% |
| vllm_q4l_df7_fewshot_c16 | 140489 | 110592 | 78.7% |
| vllm_q4l_df7_fewshot_c1 | 52786 | 39744 | 75.3% |
| vllm_q4l_df7_fewshot_c64 | 562695 | 442368 | 78.6% |
| vllm_q4l_df7_specpc | 1780917 | 823680 | 46.3% |
| vllm_q4l_docqa_c16 | 187712 | 122688 | 65.4% |
| vllm_q4l_docqa_c1 | 68470 | 40896 | 59.7% |
| vllm_q4l_docqa_c64 | 768344 | 604800 | 78.7% |
| vllm_q4l_fewshot_c16 | 140489 | 110592 | 78.7% |
| vllm_q4l_fewshot_c1 | 52786 | 39744 | 75.3% |
| vllm_q4l_fewshot_c64 | 562695 | 442368 | 78.6% |
| vllm_q4l_mtp3_docqa_c16 | 187712 | 122688 | 65.4% |
| vllm_q4l_mtp3_docqa_c1 | 68470 | 40896 | 59.7% |
| vllm_q4l_mtp3_docqa_c64 | 768344 | 604800 | 78.7% |
| vllm_q4l_mtp3_fewshot_c16 | 140489 | 110592 | 78.7% |
| vllm_q4l_mtp3_fewshot_c1 | 52786 | 39744 | 75.3% |
| vllm_q4l_mtp3_fewshot_c64 | 562695 | 442368 | 78.6% |
| vllm_q4l_mtp3_specpc | 1780917 | 1361088 | 76.4% |
| vllm_q4l_specpc | 1780917 | 1361088 | 76.4% |

## What each server logged

### nano_q4l

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 107.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 50.4 s
```

### nano_q4lp

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 232 state checkpoints, 11.13 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22842 blocks (365472 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.31 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### vllm_q4l_df15

```text
(APIServer pid=13579) INFO 11-26 06:50:17 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=13579) INFO 11-26 06:50:17 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mod
(APIServer pid=13579) INFO 11-26 06:50:20 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=13579) INFO 11-26 06:50:21 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=13579) INFO 11-26 06:50:21 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=13579) INFO 11-26 06:50:21 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=13579) WARNING 11-26 06:50:21 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(APIServer pid=13579) WARNING 11-26 06:50:21 [vllm.py:2310] The dflash draft pass fits at most 128 requests within max_num_batched_tokens=2048. Overriding max_num_active_seqs from 256 to 128.
(EngineCore pid=13731) INFO 11-26 06:50:37 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=15), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=N
(EngineCore pid=13731) INFO 11-26 06:50:41 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=13731) INFO 11-26 06:50:41 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=13731) INFO 11-26 06:50:41 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=13731) INFO 11-26 06:50:41 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=13731) INFO 11-26 06:50:41 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=13731) INFO 11-26 06:50:41 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=13731) INFO 11-26 06:50:45 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=13731) W
```

### vllm_q4l_df7

```text
(APIServer pid=11267) INFO 11-26 06:44:00 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=11267) INFO 11-26 06:44:00 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mod
(APIServer pid=11267) INFO 11-26 06:44:04 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=11267) INFO 11-26 06:44:17 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=11267) INFO 11-26 06:44:17 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=11267) INFO 11-26 06:44:17 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=11267) WARNING 11-26 06:44:17 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=11515) INFO 11-26 06:44:34 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=7), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=No
(EngineCore pid=11515) INFO 11-26 06:44:38 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=11515) INFO 11-26 06:44:38 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=11515) INFO 11-26 06:44:38 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=11515) INFO 11-26 06:44:38 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=11515) INFO 11-26 06:44:38 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=11515) INFO 11-26 06:44:38 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=11515) INFO 11-26 06:44:42 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=11515) WARNING 11-26 06:44:42 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_ba
```

### vllm_q4l

```text
(APIServer pid=8454) INFO 11-26 06:36:23 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=8454) INFO 11-26 06:36:48 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=8454) INFO 11-26 06:36:48 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=8454) INFO 11-26 06:36:48 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=8747) INFO 11-26 06:37:05 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=8747) INFO 11-26 06:37:09 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=8747) INFO 11-26 06:37:09 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=8747) INFO 11-26 06:37:09 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=8747) INFO 11-26 06:37:09 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=8747) INFO 11-26 06:37:09 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=8747) INFO 11-26 06:37:14 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=8747) INFO 11-26 06:37:14 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=8747) INFO 11-26 06:37:14 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=8747) INFO 11-26 06:39:03 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=8747) INFO 11-26 06:39:03 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=8747) INFO 11-26 06:39:03 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=8747) INFO 11-26 06:39:03 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=8747) INFO 11-26 06:39:03 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=8747) INFO 11-26 06:39:23 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:08,  6.24it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.42it/s]
Capturing CUDA grap
```

### vllm_q4l_mtp3

```text
(APIServer pid=15819) INFO 11-26 06:56:37 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=15819) INFO 11-26 06:56:37 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_sp
(APIServer pid=15819) INFO 11-26 06:56:41 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=15819) WARNING 11-26 06:56:56 [config.py:94] Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer,which may result in lower acceptance rate
(APIServer pid=15819) INFO 11-26 06:56:56 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=15819) INFO 11-26 06:56:56 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=15819) INFO 11-26 06:56:56 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=15819) WARNING 11-26 06:56:56 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=16080) INFO 11-26 06:57:12 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=3), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=Non
(EngineCore pid=16080) INFO 11-26 06:57:16 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=16080) INFO 11-26 06:57:16 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=16080) INFO 11-26 06:57:16 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=16080) INFO 11-26 06:57:16 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=16080) INFO 11-26 06:57:16 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=16080) INFO 11-26 06:57:16 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=16080) INFO 11-26 06:57:23 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore
```

