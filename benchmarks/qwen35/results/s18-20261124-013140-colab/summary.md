# Run s18-20261124-013140-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 98 |
| download_bf16 | 0 | 100 |
| install_sglang | 0 | 288 |
| install_venv | 0 | 301 |
| nano_deps | 0 | 14 |
| tests | 1 | 482 |
| serve | 0 | 2625 |
| environment | 0 | 16 |

## Tests on the GPU

```text
2 failed, 143 passed in 479.39s (0:07:59)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_def | warmup | True | 563.9 | 470.80 | 1395.48 | 8.05 | 118.24 | 19.96 | 1775.53 |
| nano_def | w1_c1 | True | 159.5 | 33.12 | 45.49 | 6.15 | 6.51 | 6.15 | 1601.89 |
| nano_def | w1_c4 | True | 589.6 | 57.78 | 68.43 | 6.56 | 7.11 | 6.57 | 1731.62 |
| nano_def | w1_c16 | True | 1488.1 | 144.96 | 1210.38 | 8.08 | 115.96 | 8.30 | 2329.06 |
| nano_def | w1_c64 | True | 2081.5 | 525.27 | 4847.42 | 15.49 | 124.79 | 32.16 | 8648.60 |
| nano_def | w1u_c1 | True | 144.5 | 101.64 | 118.89 | 6.15 | 6.58 | 6.15 | 883.10 |
| nano_def | w1u_c16 | True | 899.5 | 473.12 | 1311.96 | 8.06 | 118.48 | 14.01 | 2255.78 |
| nano_def | w2b | True | 696.5 | 178.34 | 4406.91 | 9.19 | 130.48 | 14.62 | 2232.69 |
| nano_def | w1r_r4 | True | 961.3 | 128.49 | 365.85 | 8.03 | 77.85 | 12.61 | 3360.48 |
| nano_tok1 | warmup | True | 569.0 | 472.54 | 1357.68 | 8.05 | 118.75 | 20.00 | 1759.69 |
| nano_tok1 | w1_c1 | True | 159.4 | 32.83 | 46.44 | 6.15 | 6.72 | 6.15 | 1601.92 |
| nano_tok1 | w1_c4 | True | 588.7 | 58.94 | 67.88 | 6.56 | 7.13 | 6.57 | 1733.14 |
| nano_tok1 | w1_c16 | True | 1485.9 | 149.42 | 1216.72 | 8.08 | 115.59 | 8.27 | 2333.28 |
| nano_tok1 | w1_c64 | True | 2096.5 | 495.33 | 4214.31 | 15.50 | 124.37 | 32.26 | 8695.48 |
| nano_tok1 | w1u_c1 | True | 144.4 | 101.02 | 119.75 | 6.15 | 6.72 | 6.15 | 882.52 |
| nano_tok1 | w1u_c16 | True | 899.0 | 471.90 | 1328.46 | 8.06 | 118.40 | 14.01 | 2251.59 |
| nano_tok1 | w2b | True | 699.6 | 188.34 | 4047.20 | 9.20 | 129.14 | 14.44 | 2161.88 |
| nano_tok1 | w1r_r4 | True | 961.3 | 128.12 | 369.46 | 8.04 | 75.55 | 12.59 | 3352.46 |
| nano_b16k | warmup | True | 571.9 | 472.72 | 1338.45 | 8.06 | 118.98 | 20.03 | 1750.19 |
| nano_b16k | w1_c1 | True | 159.4 | 31.92 | 44.99 | 6.15 | 6.71 | 6.16 | 1601.84 |
| nano_b16k | w1_c4 | True | 588.8 | 58.52 | 68.09 | 6.56 | 7.14 | 6.57 | 1733.20 |
| nano_b16k | w1_c16 | True | 1487.9 | 143.14 | 1054.41 | 8.08 | 116.34 | 8.86 | 2393.96 |
| nano_b16k | w1_c64 | True | 2154.3 | 1414.76 | 4078.64 | 15.48 | 123.15 | 25.22 | 8389.31 |
| nano_b16k | w1u_c1 | True | 144.5 | 101.48 | 118.58 | 6.15 | 6.53 | 6.16 | 883.11 |
| nano_b16k | w1u_c16 | True | 898.8 | 471.93 | 1330.17 | 8.07 | 118.37 | 14.01 | 2251.92 |
| nano_b16k | w2b | True | 706.9 | 575.19 | 4313.53 | 9.16 | 157.18 | 12.50 | 2177.62 |
| nano_b32k | warmup | True | 571.8 | 471.85 | 1340.66 | 8.05 | 118.61 | 19.98 | 1750.48 |
| nano_b32k | w1_c1 | True | 159.5 | 32.03 | 44.32 | 6.15 | 6.39 | 6.16 | 1602.36 |
| nano_b32k | w1_c4 | True | 588.8 | 57.58 | 67.91 | 6.56 | 7.16 | 6.57 | 1731.52 |
| nano_b32k | w1_c16 | True | 1484.3 | 141.56 | 1156.76 | 8.08 | 116.33 | 8.50 | 2356.55 |
| nano_b32k | w1_c64 | True | 2096.4 | 750.45 | 4481.66 | 15.49 | 124.04 | 26.93 | 8607.99 |
| nano_b32k | w2b | True | 706.5 | 163.29 | 3995.30 | 9.19 | 130.59 | 14.70 | 2238.91 |
| vllm_w4a | warmup | True | 511.5 | 662.81 | 1521.16 | 8.46 | 137.51 | 20.51 | 1964.38 |
| vllm_w4a | w1_c1 | True | 150.3 | 56.90 | 66.56 | 6.45 | 6.72 | 6.45 | 1701.11 |
| vllm_w4a | w1_c4 | True | 524.8 | 173.65 | 217.15 | 6.93 | 7.22 | 6.93 | 1941.08 |
| vllm_w4a | w1_c16 | True | 1271.7 | 504.32 | 1273.94 | 8.50 | 128.45 | 10.05 | 2961.46 |
| vllm_w4a | w1_c64 | True | 1800.2 | 880.45 | 4098.81 | 16.44 | 152.64 | 34.84 | 9650.44 |
| vllm_w4a | w2b | True | 644.3 | 271.35 | 4800.28 | 9.61 | 153.69 | 15.47 | 2508.20 |
| vllm_w4a | w1r_r4 | True | 954.5 | 225.32 | 421.86 | 9.22 | 86.86 | 16.23 | 4361.16 |
| sglang_w4a_nobuf | warmup | True | 395.2 | 1138.19 | 2327.89 | 10.22 | 615.49 | 23.47 | 2588.07 |
| sglang_w4a_nobuf | w1_c1 | True | 119.8 | 101.93 | 120.13 | 7.95 | 8.55 | 7.96 | 2131.49 |
| sglang_w4a_nobuf | w1_c4 | True | 395.9 | 361.15 | 410.70 | 8.50 | 8.82 | 8.54 | 2536.36 |
| sglang_w4a_nobuf | w1_c16 | True | 1006.3 | 838.15 | 1460.46 | 10.28 | 11.02 | 12.68 | 4068.25 |
| sglang_w4a_nobuf | w1_c64 | True | 877.5 | 2953.18 | 5631.54 | 50.64 | 55.76 | 61.48 | 18625.23 |
| sglang_w4a_nobuf | w1u_c1 | True | 113.1 | 104.98 | 219.59 | 7.95 | 8.54 | 7.96 | 1115.79 |
| sglang_w4a_nobuf | w1u_c16 | True | 746.1 | 842.02 | 1484.53 | 10.24 | 20.29 | 15.11 | 2726.14 |
| sglang_w4a_nobuf | w2b | True | 381.9 | 2202.20 | 5041.60 | 11.36 | 23.87 | 23.31 | 5210.74 |

## nano's step trace: nano_b16k (8 sessions, one per workload)

### Session 0

Session: 3.55 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 118 | 0.99 | 28% | 8.4 | 0.5 / 0.7 | 0 | 15.2 |
| prompt rows 1-256 | 2 | 0.04 | 1% | 17.6 | 67.7 / 67.7 | 179 | 15.0 |
| 897-2,048 | 22 | 2.52 | 71% | 114.4 | 102.1 / 103.0 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 6.1 / 5.9 / 7.8 | 72.2 / 83.1 / 108.7 | 209.1 / 100.2 / 708.7 | 1.6 | 282.6 / 299.5 / 353.1 | 1.6 / 1.6 / 2.3 | 571.5 / 469.7 / 1098.0 |

### Session 1

Session: 16.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.72 | 98% | 6.2 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.32 | 2% | 32.0 | 22.8 / 23.6 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.7 / 4.6 / 5.7 | 0.9 / 0.9 / 1.0 | 2.0 / 0.7 / 13.4 | 1.0 | 24.0 / 23.9 / 24.7 | 0.3 / 0.2 / 0.3 | 31.9 / 30.3 / 44.5 |

### Session 2

Session: 6.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.70 | 97% | 6.6 | 0.5 / 0.6 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.24 | 3% | 30.1 | 29.0 / 29.9 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.5 / 4.5 / 5.2 | 11.0 / 12.3 / 19.1 | 1.5 / 1.7 / 1.7 | 1.0 | 36.8 / 30.4 / 56.0 | 0.5 / 0.5 / 0.7 | 54.3 / 54.5 / 63.5 |

### Session 3

Session: 10.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1012 | 8.33 | 76% | 8.2 | 0.5 / 0.5 | 0 | 15.9 |
| prompt rows 1-256 | 10 | 0.23 | 2% | 22.8 | 29.9 / 66.9 | 700 | 6.0 |
| 897-2,048 | 22 | 2.43 | 22% | 110.7 | 102.3 / 102.9 | 32,580 | 9.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 4.7 / 4.4 / 6.1 | 23.8 / 23.5 / 42.6 | 3.4 / 3.8 / 5.1 | 1.0 | 45.9 / 31.1 / 67.5 | 3.1 / 1.6 / 3.8 | 81.0 / 81.4 / 96.7 |
| miss | 32 | 5.9 / 5.8 / 7.4 | 72.7 / 78.3 / 108.2 | 144.3 / 101.9 / 468.1 | 1.6 | 283.9 / 329.2 / 353.4 | 1.8 / 1.6 / 2.4 | 508.7 / 469.3 / 896.1 |

### Session 4

Session: 30.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1016 | 15.66 | 52% | 15.4 | 0.8 / 0.9 | 0 | 60.2 |
| prompt rows 1-256 | 3 | 0.08 | 0% | 25.5 | 27.5 / 68.7 | 88 | 21.3 |
| 257-896 | 3 | 0.26 | 1% | 88.0 | 85.0 / 89.1 | 1,654 | 41.7 |
| 897-2,048 | 72 | 8.01 | 26% | 111.3 | 105.6 / 107.1 | 100,958 | 49.7 |
| past 2,048 | 12 | 6.36 | 21% | 530.4 | 465.2 / 465.9 | 97,956 | 29.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.1 / 5.1 / 6.8 | 150.8 / 158.7 / 239.5 | 16.3 / 14.5 / 16.4 | 1.0 | 142.5 / 147.3 / 177.5 | 16.9 / 7.0 / 9.6 | 331.7 / 334.4 / 389.2 |
| miss | 195 | 6.0 / 5.9 / 7.7 | 202.4 / 101.6 / 514.2 | 814.5 / 648.5 / 1706.9 | 1.4 | 642.6 / 585.1 / 1062.1 | 7.4 / 5.0 / 7.4 | 1673.0 / 1580.4 / 2754.6 |

### Session 5

Session: 8.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.82 | 88% | 6.2 | 0.4 / 0.5 | 0 | 1.0 |
| 897-2,048 | 10 | 1.02 | 12% | 102.3 | 53.1 / 53.3 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.1 / 7.3 / 8.7 | 1.0 / 1.0 / 1.1 | 0.1 / 0.1 / 0.1 | 1.0 | 92.6 / 90.7 / 110.5 | 0.4 / 0.4 / 0.5 | 101.1 / 100.0 / 118.7 |

### Session 6

Session: 9.09 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 484 | 4.05 | 45% | 8.4 | 0.5 / 0.5 | 0 | 15.8 |
| prompt rows 1-256 | 4 | 0.07 | 1% | 18.4 | 66.9 / 66.9 | 395 | 15.0 |
| 897-2,048 | 44 | 4.97 | 55% | 113.0 | 102.2 / 102.9 | 65,141 | 9.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 6.2 / 6.1 / 7.9 | 71.6 / 91.1 / 109.3 | 124.9 / 0.3 / 487.9 | 1.6 | 285.9 / 333.8 / 353.2 | 1.9 / 1.8 / 2.6 | 490.4 / 464.9 / 892.2 |

### Session 7

Session: 34.72 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1571 | 16.13 | 46% | 10.3 | 0.7 / 0.7 | 0 | 14.6 |
| prompt rows 1-256 | 68 | 1.45 | 4% | 21.4 | 36.2 / 37.3 | 17,408 | 13.0 |
| 257-896 | 9 | 0.62 | 2% | 68.7 | 40.6 / 101.2 | 5,110 | 12.0 |
| 897-2,048 | 38 | 5.18 | 15% | 136.4 | 103.3 / 243.6 | 57,155 | 9.3 |
| past 2,048 | 25 | 11.34 | 33% | 453.5 | 531.6 / 554.3 | 184,525 | 6.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 140 | 25.5 / 25.0 / 27.1 | 61.9 / 22.2 / 204.7 | 106.9 / 2.4 / 301.5 | 1.0 | 247.9 / 77.4 / 639.4 | 15.3 / 2.1 / 60.8 | 457.5 / 193.2 / 1072.1 |
| miss | 52 | 25.0 / 24.7 / 26.7 | 121.5 / 85.9 / 234.1 | 757.9 / 301.5 / 1856.2 | 2.0 | 1048.8 / 1091.1 / 1651.6 | 1.8 / 1.7 / 2.6 | 1955.0 / 2011.5 / 3424.0 |

## nano's step trace: nano_b32k (6 sessions, one per workload)

### Session 0

Session: 3.55 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 118 | 0.99 | 28% | 8.4 | 0.5 / 0.5 | 0 | 15.2 |
| prompt rows 1-256 | 2 | 0.04 | 1% | 17.7 | 67.2 / 67.2 | 179 | 15.0 |
| 897-2,048 | 22 | 2.52 | 71% | 114.5 | 102.1 / 103.1 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 6.1 / 6.1 / 7.6 | 77.7 / 85.6 / 107.4 | 203.7 / 102.9 / 656.5 | 1.6 | 282.8 / 304.6 / 352.6 | 1.6 / 1.6 / 2.4 | 571.9 / 468.8 / 1099.6 |

### Session 1

Session: 16.04 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.71 | 98% | 6.2 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.32 | 2% | 32.0 | 22.8 / 23.4 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.8 / 4.6 / 5.8 | 0.9 / 0.9 / 1.0 | 2.0 / 0.7 / 13.2 | 1.0 | 23.9 / 23.9 / 24.6 | 0.3 / 0.3 / 0.3 | 31.9 / 30.4 / 43.6 |

### Session 2

Session: 6.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.71 | 97% | 6.6 | 0.4 / 0.4 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.23 | 3% | 29.3 | 28.4 / 29.6 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.3 / 4.4 / 5.3 | 10.9 / 12.9 / 18.4 | 1.5 / 1.7 / 1.8 | 1.0 | 36.6 / 30.5 / 55.7 | 0.4 / 0.4 / 0.6 | 53.7 / 54.1 / 62.5 |

### Session 3

Session: 11.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1011 | 8.30 | 75% | 8.2 | 0.5 / 0.8 | 0 | 15.9 |
| prompt rows 1-256 | 11 | 0.29 | 3% | 26.6 | 29.7 / 66.6 | 691 | 6.6 |
| 897-2,048 | 22 | 2.43 | 22% | 110.4 | 102.4 / 103.1 | 32,589 | 8.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 4.7 / 4.5 / 6.0 | 25.0 / 26.5 / 44.7 | 2.8 / 2.8 / 3.9 | 1.0 | 56.4 / 61.4 / 66.2 | 2.5 / 1.3 / 1.8 | 91.4 / 92.8 / 114.8 |
| miss | 32 | 6.2 / 5.7 / 8.0 | 64.7 / 56.6 / 107.8 | 194.5 / 95.4 / 678.8 | 1.6 | 283.5 / 325.8 / 353.3 | 1.7 / 1.7 / 2.5 | 550.5 / 469.1 / 1031.2 |

### Session 4

Session: 31.22 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 997 | 15.11 | 48% | 15.2 | 0.9 / 0.9 | 0 | 59.3 |
| prompt rows 1-256 | 3 | 0.15 | 0% | 51.7 | 27.3 / 33.0 | 240 | 1.0 |
| 257-896 | 3 | 0.25 | 1% | 83.9 | 85.5 / 85.6 | 2,028 | 63.0 |
| 897-2,048 | 119 | 13.91 | 45% | 116.9 | 105.7 / 106.9 | 170,052 | 49.7 |
| past 2,048 | 4 | 1.79 | 6% | 447.0 | 462.7 / 463.4 | 28,336 | 15.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.1 / 5.1 / 6.7 | 215.1 / 229.5 / 321.8 | 20.9 / 24.6 / 25.3 | 1.0 | 241.1 / 280.1 / 280.1 | 15.2 / 4.9 / 7.5 | 497.3 / 484.6 / 607.0 |
| miss | 195 | 6.2 / 6.2 / 7.8 | 107.4 / 105.7 / 161.6 | 862.0 / 351.5 / 2421.1 | 1.5 | 394.8 / 362.7 / 649.1 | 8.2 / 5.4 / 7.2 | 1378.6 / 1060.5 / 2952.8 |

### Session 5

Session: 34.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1401 | 14.41 | 41% | 10.3 | 0.7 / 0.7 | 0 | 15.4 |
| prompt rows 1-256 | 97 | 2.83 | 8% | 29.2 | 35.3 / 36.6 | 24,039 | 13.3 |
| 257-896 | 16 | 0.71 | 2% | 44.2 | 39.0 / 92.9 | 7,901 | 13.4 |
| 897-2,048 | 113 | 14.01 | 40% | 123.9 | 109.7 / 143.6 | 171,870 | 11.1 |
| past 2,048 | 6 | 2.78 | 8% | 464.1 | 548.5 / 551.6 | 49,124 | 4.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 25.6 / 25.3 / 26.9 | 26.9 / 13.3 / 64.8 | 139.7 / 1.4 / 217.8 | 1.1 | 112.7 / 72.7 / 248.7 | 6.0 / 1.9 / 21.7 | 310.9 / 117.0 / 487.0 |
| miss | 49 | 25.5 / 25.1 / 27.1 | 73.1 / 62.9 / 163.2 | 732.3 / 419.7 / 1786.7 | 3.2 | 690.1 / 622.6 / 1101.2 | 2.0 / 1.7 / 3.4 | 1523.0 / 1536.7 / 2631.9 |

## nano's step trace: nano_def (9 sessions, one per workload)

### Session 0

Session: 3.54 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 118 | 0.99 | 28% | 8.4 | 0.5 / 0.6 | 0 | 15.2 |
| prompt rows 1-256 | 2 | 0.04 | 1% | 17.6 | 67.3 / 67.3 | 179 | 15.0 |
| 897-2,048 | 22 | 2.51 | 71% | 114.0 | 101.8 / 103.1 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 6.1 / 6.1 / 7.8 | 72.8 / 80.7 / 107.2 | 209.7 / 97.1 / 710.8 | 1.6 | 281.7 / 299.3 / 352.3 | 1.7 / 1.7 / 2.5 | 572.0 / 466.5 / 1096.6 |

### Session 1

Session: 16.04 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.70 | 98% | 6.2 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.33 | 2% | 32.9 | 23.6 / 24.0 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.8 / 4.8 / 5.8 | 0.9 / 0.9 / 1.0 | 2.1 / 0.8 / 13.8 | 1.0 | 24.6 / 24.8 / 25.2 | 0.3 / 0.3 / 0.4 | 32.8 / 31.4 / 44.8 |

### Session 2

Session: 6.93 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.70 | 97% | 6.6 | 0.4 / 0.4 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.24 | 3% | 29.6 | 29.5 / 30.7 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.3 / 4.4 / 5.3 | 10.7 / 12.3 / 19.1 | 1.5 / 1.8 / 1.8 | 1.0 | 37.3 / 31.0 / 55.7 | 0.5 / 0.5 / 0.7 | 54.2 / 54.7 / 63.2 |

### Session 3

Session: 10.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1012 | 8.29 | 75% | 8.2 | 0.5 / 0.5 | 0 | 15.9 |
| prompt rows 1-256 | 10 | 0.27 | 2% | 26.7 | 30.8 / 66.3 | 691 | 6.0 |
| 897-2,048 | 22 | 2.43 | 22% | 110.4 | 102.1 / 102.8 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 4.7 / 4.4 / 6.1 | 23.3 / 24.6 / 45.2 | 3.4 / 3.9 / 4.9 | 1.0 | 52.1 / 62.8 / 67.8 | 2.3 / 1.2 / 1.7 | 85.8 / 87.2 / 109.0 |
| miss | 32 | 6.0 / 6.1 / 7.5 | 64.7 / 54.2 / 107.0 | 193.4 / 97.6 / 675.4 | 1.6 | 283.1 / 323.5 / 352.9 | 2.0 / 2.1 / 2.7 | 549.3 / 468.6 / 1053.5 |

### Session 4

Session: 31.44 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 983 | 14.87 | 47% | 15.1 | 0.9 / 1.0 | 0 | 59.2 |
| prompt rows 1-256 | 3 | 0.13 | 0% | 44.6 | 28.1 / 33.1 | 224 | 1.0 |
| 257-896 | 4 | 0.28 | 1% | 70.0 | 96.0 / 156.1 | 2,377 | 61.8 |
| 897-2,048 | 137 | 16.16 | 51% | 117.9 | 106.0 / 106.7 | 198,055 | 50.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.0 / 5.0 / 6.6 | 212.6 / 226.2 / 320.8 | 35.8 / 18.8 / 82.5 | 1.0 | 144.6 / 142.1 / 191.0 | 14.1 / 4.1 / 5.4 | 412.2 / 418.9 / 465.4 |
| miss | 195 | 6.2 / 6.2 / 7.8 | 124.6 / 110.3 / 222.2 | 629.4 / 0.4 / 2739.6 | 1.6 | 310.5 / 358.4 / 368.6 | 7.8 / 5.7 / 6.7 | 1078.6 / 491.3 / 3315.9 |

### Session 5

Session: 8.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.82 | 88% | 6.2 | 0.4 / 0.4 | 0 | 1.0 |
| 897-2,048 | 10 | 1.03 | 12% | 102.8 | 54.2 / 56.9 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.1 / 7.3 / 8.5 | 1.0 / 1.0 / 1.1 | 0.1 / 0.1 / 0.1 | 1.0 | 92.8 / 90.8 / 110.7 | 0.5 / 0.5 / 0.8 | 101.5 / 100.1 / 118.7 |

### Session 6

Session: 9.09 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 485 | 4.06 | 45% | 8.4 | 0.5 / 0.5 | 0 | 15.8 |
| prompt rows 1-256 | 4 | 0.07 | 1% | 18.4 | 66.9 / 67.0 | 385 | 15.0 |
| 897-2,048 | 44 | 4.95 | 54% | 112.5 | 102.2 / 102.9 | 65,151 | 9.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 6.4 / 6.1 / 8.1 | 70.0 / 75.3 / 109.3 | 142.8 / 91.9 / 467.4 | 1.6 | 284.9 / 326.4 / 353.6 | 2.0 / 2.0 / 2.7 | 506.1 / 470.1 / 873.2 |

### Session 7

Session: 35.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1382 | 14.30 | 41% | 10.3 | 0.7 / 0.8 | 0 | 15.4 |
| prompt rows 1-256 | 83 | 2.46 | 7% | 29.7 | 36.1 / 37.2 | 20,308 | 12.9 |
| 257-896 | 23 | 0.98 | 3% | 42.7 | 40.5 / 80.4 | 11,505 | 12.7 |
| 897-2,048 | 146 | 17.50 | 50% | 119.8 | 120.5 / 142.5 | 221,121 | 11.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 25.4 / 25.1 / 26.8 | 26.7 / 15.6 / 65.9 | 88.4 / 1.4 / 147.7 | 1.1 | 105.6 / 76.2 / 247.6 | 8.4 / 2.7 / 25.8 | 254.5 / 132.9 / 462.8 |
| miss | 49 | 25.9 / 26.0 / 27.5 | 62.2 / 79.2 / 105.6 | 526.4 / 102.3 / 2327.4 | 3.7 | 543.7 / 615.1 / 627.7 | 2.8 / 2.6 / 4.2 | 1161.1 / 783.1 / 3026.1 |

### Session 8

Session: 31.40 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2597 | 24.44 | 78% | 9.4 | 0.5 / 0.6 | 0 | 11.2 |
| 257-896 | 2 | 0.13 | 0% | 64.9 | 65.8 / 65.8 | 1,052 | 15.0 |
| 897-2,048 | 117 | 6.83 | 22% | 58.4 | 59.2 / 60.7 | 121,828 | 12.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 120 | 6.4 / 6.5 / 8.1 | 13.6 / 6.2 / 42.2 | 1.5 / 0.2 / 0.2 | 1.0 | 121.3 / 104.7 / 140.8 | 1.5 / 1.5 / 2.0 | 144.4 / 127.6 / 203.5 |

## nano's step trace: nano_tok1 (9 sessions, one per workload)

### Session 0

Session: 3.56 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 118 | 0.99 | 28% | 8.4 | 0.5 / 0.7 | 0 | 15.2 |
| prompt rows 1-256 | 2 | 0.04 | 1% | 17.7 | 67.6 / 67.6 | 179 | 15.0 |
| 897-2,048 | 22 | 2.53 | 71% | 115.1 | 102.3 / 102.9 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 30.5 / 14.1 / 78.0 | 79.5 / 91.9 / 109.9 | 216.0 / 96.7 / 728.6 | 1.6 | 284.1 / 318.6 / 353.0 | 1.7 / 1.7 / 2.5 | 611.8 / 469.5 / 1214.0 |

### Session 1

Session: 16.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.71 | 98% | 6.2 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.33 | 2% | 32.6 | 23.5 / 23.9 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.9 / 4.7 / 5.9 | 0.9 / 0.8 / 0.9 | 2.1 / 0.7 / 14.1 | 1.0 | 24.5 / 24.5 / 25.0 | 0.2 / 0.2 / 0.3 | 32.6 / 31.1 / 45.9 |

### Session 2

Session: 6.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.71 | 97% | 6.6 | 0.4 / 0.4 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.24 | 3% | 29.9 | 29.3 / 30.4 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 7.9 / 7.4 / 12.6 | 12.1 / 14.0 / 20.6 | 1.5 / 1.7 / 1.8 | 1.0 | 37.1 / 30.6 / 56.4 | 0.5 / 0.5 / 0.6 | 59.0 / 57.2 / 64.0 |

### Session 3

Session: 11.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1012 | 8.30 | 75% | 8.2 | 0.5 / 0.5 | 0 | 15.9 |
| prompt rows 1-256 | 10 | 0.27 | 2% | 26.9 | 31.0 / 67.1 | 691 | 7.1 |
| 897-2,048 | 22 | 2.43 | 22% | 110.6 | 102.3 / 103.1 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 37.0 / 37.5 / 63.6 | 18.0 / 17.8 / 33.1 | 3.4 / 3.7 / 4.5 | 1.0 | 58.8 / 63.3 / 68.4 | 1.3 / 1.3 / 1.8 | 118.4 / 125.8 / 134.5 |
| miss | 32 | 15.2 / 10.6 / 33.2 | 57.1 / 48.7 / 107.4 | 212.3 / 101.1 / 679.1 | 1.6 | 283.6 / 326.0 / 353.6 | 1.6 / 1.6 / 2.4 | 569.9 / 469.2 / 1089.7 |

### Session 4

Session: 31.23 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 932 | 14.48 | 46% | 15.5 | 0.9 / 0.9 | 0 | 62.1 |
| prompt rows 1-256 | 8 | 0.32 | 1% | 40.6 | 32.1 / 32.5 | 736 | 15.6 |
| 257-896 | 4 | 0.32 | 1% | 79.0 | 76.0 / 84.6 | 2,406 | 61.2 |
| 897-2,048 | 137 | 16.11 | 52% | 117.6 | 106.1 / 106.7 | 197,514 | 51.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 152.3 / 153.2 / 281.0 | 21.6 / 20.9 / 37.3 | 12.4 / 4.5 / 76.0 | 1.0 | 97.1 / 69.4 / 183.4 | 3.3 / 3.5 / 5.5 | 286.7 / 232.3 / 597.4 |
| miss | 195 | 16.8 / 8.5 / 31.2 | 90.2 / 104.1 / 111.4 | 636.2 / 0.4 / 2742.5 | 1.6 | 310.6 / 359.1 / 367.8 | 5.5 / 5.8 / 6.8 | 1059.4 / 491.5 / 3218.8 |

### Session 5

Session: 8.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.83 | 88% | 6.2 | 0.4 / 0.4 | 0 | 1.0 |
| 897-2,048 | 10 | 1.02 | 12% | 102.3 | 53.3 / 54.5 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.2 / 7.3 / 8.8 | 0.9 / 0.9 / 1.0 | 0.1 / 0.1 / 0.1 | 1.0 | 92.6 / 90.6 / 111.5 | 0.3 / 0.3 / 0.4 | 101.1 / 99.2 / 119.9 |

### Session 6

Session: 9.09 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 484 | 4.05 | 45% | 8.4 | 0.5 / 0.6 | 0 | 15.8 |
| prompt rows 1-256 | 4 | 0.07 | 1% | 18.4 | 66.9 / 67.6 | 395 | 15.0 |
| 897-2,048 | 44 | 4.96 | 55% | 112.8 | 102.3 / 102.8 | 65,141 | 9.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 18.5 / 8.9 / 58.8 | 71.7 / 89.3 / 109.0 | 125.5 / 0.3 / 541.8 | 1.6 | 285.6 / 327.1 / 353.2 | 1.9 / 1.9 / 2.6 | 503.2 / 469.3 / 954.6 |

### Session 7

Session: 35.08 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1383 | 13.62 | 39% | 9.8 | 0.7 / 0.7 | 0 | 15.5 |
| prompt rows 1-256 | 67 | 2.57 | 7% | 38.4 | 36.1 / 36.7 | 16,422 | 12.4 |
| 257-896 | 28 | 1.20 | 3% | 42.9 | 39.0 / 80.4 | 14,185 | 13.1 |
| 897-2,048 | 147 | 17.69 | 50% | 120.3 | 109.9 / 141.9 | 222,327 | 11.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 58.0 / 47.7 / 95.3 | 26.4 / 17.7 / 66.5 | 88.5 / 2.4 / 218.4 | 1.1 | 117.3 / 77.8 / 247.5 | 1.9 / 1.6 / 2.8 | 292.1 / 160.9 / 559.2 |
| miss | 49 | 80.7 / 27.1 / 240.1 | 62.1 / 76.2 / 111.9 | 543.6 / 127.3 / 2327.4 | 3.7 | 545.7 / 615.8 / 626.1 | 2.1 / 1.7 / 4.4 | 1234.2 / 872.5 / 3254.3 |

### Session 8

Session: 31.40 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2595 | 24.45 | 78% | 9.4 | 0.5 / 0.6 | 0 | 11.2 |
| 257-896 | 2 | 0.13 | 0% | 64.5 | 66.2 / 66.2 | 1,052 | 15.0 |
| 897-2,048 | 117 | 6.82 | 22% | 58.3 | 59.2 / 61.8 | 121,828 | 12.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 120 | 7.0 / 7.0 / 8.8 | 12.8 / 6.3 / 38.1 | 2.0 / 0.2 / 0.2 | 1.0 | 121.3 / 104.8 / 140.6 | 1.4 / 1.4 / 2.0 | 144.5 / 127.7 / 202.5 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_b16k_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 30 | 232 / 232 |
| nano_b16k_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 232 / 232 |
| nano_b16k_w2b | 835590 | 571392 | 68.4% | 140 | 392 | 392 | 232 / 232 |
| nano_b32k_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 30 | 232 / 232 |
| nano_b32k_w2b | 835590 | 582656 | 69.7% | 143 | 392 | 392 | 232 / 232 |
| nano_def_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_def_w1r | 122880 | 0 | 0.0% | 0 | 120 | 120 | 241 / 241 |
| nano_def_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_def_w2b | 835590 | 582656 | 69.7% | 143 | 392 | 392 | 241 / 241 |
| nano_tok1_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_tok1_w1r | 122880 | 0 | 0.0% | 0 | 120 | 120 | 241 / 241 |
| nano_tok1_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_tok1_w2b | 835590 | 582656 | 69.7% | 143 | 392 | 392 | 241 / 241 |

## What each server logged

### nano_b16k

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 232 state checkpoints, 11.13 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22967 blocks (367472 tokens, 11.21 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.16 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_b32k

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 232 state checkpoints, 11.13 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22967 blocks (367472 tokens, 11.21 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.16 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_def

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23828 blocks (381248 tokens, 11.63 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.31 GiB for 1536 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_tok1

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23828 blocks (381248 tokens, 11.63 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.31 GiB for 1536 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### sglang_w4a_nobuf

```text
[2026-11-24 10:55:28] Attention backend not specified. Use flashinfer backend by default.
[2026-11-24 10:55:34] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-24 10:55:52] Multimodal attention backend not set. Use triton_attn.
[2026-11-24 10:55:52] Using triton_attn as multimodal attention backend.
[2026-11-24 10:55:52] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-24 10:56:06] max_running_requests is capped to 69 by the mamba state cache (max_mamba_cache_size=207, 3 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-24 10:56:06] Mamba Cache is allocated. max_mamba_cache_size: 207, conv_state size: 0.23GB, ssm_state size: 9.75GB 
[2026-11-24 10:56:08] Warmed fused Mamba slot copy kernel in 1900.597 ms
[2026-11-24 10:56:08] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 365459, K size: 5.58 GB, V size: 5.58 GB
[2026-11-24 10:56:08] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-24 10:56:08] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-24 10:56:08] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=8.98 GB
[2026-11-24 11:03:42] Capture target prefill CUDA graph end. elapsed=453.42 s, mem usage=1.13 GB, avail mem=7.85 GB.
[2026-11-24 11:03:42] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.85 GB

  0%|          | 0/8 [00:00<?, ?it/s]
Capturing batches (bs=32 avail_mem=7.85 GB):   0%|          | 0/8 [00:00<?, ?it/s][2026-11-24 11:03:42] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-24 11:03:46] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32], elapsed=4.35 s, mem usage=0.11 GB, avail mem=7.74 GB.
[2026-11-24 11:03:46] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
[2026-11-24 11:03:46] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=True hicache_attached=False
```

### vllm_w4a

```text
(APIServer pid=12341) INFO 11-24 10:47:31 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=12341) INFO 11-24 10:47:56 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=12341) INFO 11-24 10:47:56 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=12341) INFO 11-24 10:47:56 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=12631) INFO 11-24 10:48:12 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=12631) INFO 11-24 10:48:17 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=12631) INFO 11-24 10:48:17 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=12631) INFO 11-24 10:48:17 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=12631) INFO 11-24 10:48:17 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=12631) INFO 11-24 10:48:17 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=12631) INFO 11-24 10:48:21 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=12631) INFO 11-24 10:48:21 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=12631) INFO 11-24 10:48:21 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=12631) INFO 11-24 10:50:09 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=12631) INFO 11-24 10:50:09 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=12631) INFO 11-24 10:50:09 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=12631) INFO 11-24 10:50:09 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=12631) INFO 11-24 10:50:09 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=12631) INFO 11-24 10:50:29 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:08,  6.25it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.44it/s]
C
```

