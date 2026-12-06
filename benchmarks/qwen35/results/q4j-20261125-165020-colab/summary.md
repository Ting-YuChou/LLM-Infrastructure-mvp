# Run q4j-20261125-165020-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 64 |
| install_venv | 0 | 102 |
| download_w4a | 0 | 106 |
| download_bf16 | 0 | 109 |
| nano_deps | 0 | 14 |
| serve | 0 | 2200 |
| environment | 0 | 5 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4j | warmup | True | 478.8 | 65.37 | 190.65 | 0.05 | 52.50 | 4.55 | 220.74 |
| nano_q4j | alpaca_c1 | True | 346.2 | 33.52 | 38.05 | 0.06 | 8.40 | 2.75 | 712.99 |
| nano_q4j | alpaca_c4 | True | 964.8 | 56.78 | 90.24 | 0.06 | 38.12 | 3.85 | 914.48 |
| nano_q4j | alpaca_c16 | True | 1976.4 | 74.37 | 105.12 | 0.06 | 56.51 | 7.09 | 1644.85 |
| nano_q4j | alpaca_c64 | True | 3583.8 | 119.06 | 287.12 | 0.06 | 82.17 | 16.41 | 4166.24 |
| nano_q4j | humaneval_c1 | True | 1024.8 | 40.63 | 41.24 | 0.05 | 8.38 | 0.66 | 142.44 |
| nano_q4j | humaneval_c4 | True | 1804.8 | 72.99 | 102.71 | 0.05 | 49.69 | 1.47 | 342.15 |
| nano_q4j | humaneval_c16 | True | 3089.9 | 153.11 | 286.94 | 0.05 | 86.13 | 3.82 | 977.58 |
| nano_q4j | humaneval_c64 | True | 4591.4 | 186.79 | 293.38 | 0.05 | 130.73 | 11.34 | 2623.32 |
| nano_q4j | gsm8k_c1 | True | 710.3 | 35.58 | 41.45 | 0.08 | 8.07 | 1.25 | 338.93 |
| nano_q4j | gsm8k_c16 | True | 2858.8 | 91.15 | 171.45 | 0.05 | 62.11 | 4.88 | 1308.50 |
| nano_q4j | long_c1 | True | 238.3 | 117.65 | 217.92 | 0.06 | 8.43 | 3.19 | 517.87 |
| nano_q4j | long_c16 | True | 751.5 | 295.00 | 1860.69 | 6.79 | 141.27 | 17.58 | 2490.61 |
| nano_q4j | gsm8k_think_c1 | True | 745.6 | 35.89 | 37.11 | 0.05 | 8.15 | 1.21 | 343.30 |
| nano_q4j | gsm8k_think_c16 | True | 2898.8 | 88.22 | 178.28 | 0.05 | 61.09 | 4.78 | 1315.55 |
| nano_q4j0 | warmup | True | 492.9 | 60.21 | 101.29 | 0.05 | 53.71 | 4.68 | 206.08 |
| nano_q4j0 | alpaca_c1 | True | 322.8 | 33.74 | 40.59 | 0.06 | 8.97 | 2.97 | 766.80 |
| nano_q4j0 | alpaca_c4 | True | 927.7 | 56.53 | 85.29 | 0.08 | 32.96 | 3.87 | 958.21 |
| nano_q4j0 | alpaca_c16 | True | 1969.6 | 74.17 | 103.48 | 0.06 | 55.84 | 6.97 | 1650.34 |
| nano_q4j0 | alpaca_c64 | True | 3660.0 | 113.87 | 292.87 | 13.95 | 79.84 | 16.10 | 4140.23 |
| nano_q4j0 | humaneval_c1 | True | 976.3 | 39.90 | 42.52 | 0.05 | 8.84 | 0.71 | 148.83 |
| nano_q4j0 | humaneval_c4 | True | 1806.7 | 73.74 | 106.78 | 0.05 | 44.89 | 1.47 | 317.57 |
| nano_q4j0 | humaneval_c16 | True | 3059.1 | 164.14 | 302.85 | 0.05 | 92.12 | 3.82 | 965.76 |
| nano_q4j0 | humaneval_c64 | True | 4626.9 | 219.24 | 285.07 | 0.05 | 139.34 | 11.23 | 2632.48 |
| nano_q4j0 | gsm8k_c1 | True | 664.3 | 36.29 | 40.81 | 0.05 | 8.72 | 1.34 | 363.01 |
| nano_q4j0 | gsm8k_c16 | True | 2859.6 | 86.88 | 175.31 | 0.05 | 61.30 | 4.81 | 1295.16 |
| nano_q4j0 | long_c1 | True | 225.4 | 116.68 | 217.46 | 0.08 | 8.99 | 3.43 | 547.15 |
| nano_q4j0 | long_c16 | True | 744.2 | 233.03 | 1868.74 | 0.07 | 142.11 | 18.71 | 2458.42 |
| nano_q4j0 | gsm8k_think_c1 | True | 696.1 | 35.35 | 38.38 | 0.05 | 8.86 | 1.30 | 367.09 |
| nano_q4j0 | gsm8k_think_c16 | True | 2916.4 | 86.77 | 175.40 | 0.05 | 60.32 | 4.76 | 1311.84 |
| nano_q4jf | warmup | True | 534.7 | 61.71 | 97.84 | 0.05 | 51.45 | 4.27 | 205.70 |
| nano_q4jf | alpaca_c16 | True | 1850.4 | 81.98 | 101.24 | 0.06 | 60.30 | 7.47 | 1676.62 |
| nano_q4jf | alpaca_c64 | True | 3012.3 | 179.67 | 288.56 | 0.05 | 120.63 | 19.47 | 4829.32 |
| nano_q4jf | humaneval_c16 | True | 2834.3 | 101.73 | 248.46 | 0.05 | 62.62 | 4.72 | 1067.57 |
| nano_q4jf | humaneval_c64 | True | 4393.4 | 226.84 | 744.39 | 0.05 | 133.19 | 11.86 | 2675.38 |
| nano_q4jf | gsm8k_c16 | True | 2856.9 | 85.06 | 169.78 | 0.05 | 60.81 | 4.80 | 1269.88 |
| nano_q4jf | long_c16 | True | 701.1 | 261.91 | 1884.05 | 0.05 | 150.77 | 19.80 | 2613.99 |
| nano_q4jf | gsm8k_think_c16 | True | 2969.8 | 85.99 | 170.26 | 0.05 | 59.60 | 4.70 | 1297.39 |
| nano_q4jf0 | warmup | True | 544.2 | 59.44 | 94.25 | 0.05 | 49.28 | 4.17 | 199.39 |
| nano_q4jf0 | alpaca_c16 | True | 1844.4 | 82.28 | 102.20 | 0.06 | 60.07 | 7.48 | 1687.82 |
| nano_q4jf0 | alpaca_c64 | True | 3000.3 | 178.81 | 363.67 | 0.05 | 120.26 | 19.51 | 4883.37 |
| nano_q4jf0 | humaneval_c16 | True | 2855.6 | 108.29 | 266.62 | 0.05 | 64.37 | 4.70 | 1049.81 |
| nano_q4jf0 | humaneval_c64 | True | 4402.9 | 250.55 | 771.50 | 0.05 | 129.54 | 11.86 | 2694.93 |
| nano_q4jf0 | gsm8k_c16 | True | 2853.3 | 84.65 | 169.76 | 0.05 | 60.01 | 4.79 | 1267.70 |
| nano_q4jf0 | long_c16 | True | 704.5 | 267.88 | 1897.41 | 0.05 | 150.56 | 19.49 | 2620.21 |
| nano_q4jf0 | gsm8k_think_c16 | True | 2979.9 | 84.08 | 172.82 | 0.05 | 59.40 | 4.62 | 1287.18 |
| nano_q4jp | warmup | True | 580.1 | 475.20 | 1354.09 | 7.40 | 118.91 | 19.54 | 1728.75 |
| nano_q4jp | w1_c16 | True | 1580.0 | 131.42 | 1222.55 | 7.43 | 116.82 | 7.64 | 2169.56 |
| nano_q4jp | w2b | True | 718.2 | 200.84 | 4611.78 | 8.52 | 131.08 | 13.81 | 2022.41 |
| nano_q4jp0 | warmup | True | 570.7 | 472.59 | 1349.97 | 8.03 | 118.59 | 19.97 | 1754.34 |
| nano_q4jp0 | w1_c16 | True | 1492.0 | 135.42 | 1216.81 | 8.05 | 115.71 | 8.24 | 2324.25 |
| nano_q4jp0 | w2b | True | 693.9 | 189.78 | 4300.77 | 9.15 | 141.68 | 14.41 | 2139.14 |

## nano's step trace: nano_q4j0 (15 sessions, one per workload)

### Session 0

Session: 1.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 51 | 0.54 | 54% | 10.7 | 0.5 / 0.6 | 0 | 3.0 |
| prompt rows 1-256 | 12 | 0.47 | 46% | 39.4 | 40.7 / 46.0 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.6 / 0.9 / 14.7 | 12.3 / 7.3 / 33.7 | 7.3 / 9.9 / 10.1 | 1.0 | 40.0 / 41.1 / 46.2 | 1.6 / 1.5 / 2.5 | 64.8 / 59.7 / 96.0 |

### Session 1

Session: 16.89 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1888 | 16.10 | 95% | 8.5 | 0.4 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.79 | 5% | 32.8 | 28.8 / 30.2 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.6 / 0.6 / 0.7 | 2.0 / 0.8 / 5.6 | 0.1 / 0.1 / 0.1 | 1.0 | 30.0 / 29.8 / 31.0 | 0.4 / 0.4 / 0.4 | 33.0 / 32.0 / 36.2 |

### Session 2

Session: 5.61 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 489 | 4.86 | 87% | 9.9 | 0.5 / 0.7 | 0 | 3.8 |
| prompt rows 1-256 | 21 | 0.75 | 13% | 35.6 | 33.2 / 40.3 | 571 | 2.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.7 / 1.3 | 13.6 / 7.0 / 37.4 | 6.9 / 9.1 / 10.1 | 1.0 | 37.6 / 34.3 / 43.9 | 2.1 / 2.4 / 3.0 | 61.0 / 54.9 / 77.2 |

### Session 3

Session: 6.42 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 346 | 4.62 | 72% | 13.3 | 0.5 / 0.6 | 0 | 13.0 |
| prompt rows 1-256 | 45 | 1.75 | 27% | 38.8 | 38.7 / 39.6 | 1,131 | 14.4 |
| 257-896 | 1 | 0.05 | 1% | 54.9 | 40.5 / 40.5 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.7 / 0.7 / 10.1 | 15.8 / 10.7 / 33.0 | 9.3 / 13.0 / 15.1 | 1.0 | 42.2 / 39.0 / 54.2 | 4.9 / 4.7 / 6.1 | 74.9 / 71.2 / 88.3 |

### Session 4

Session: 14.79 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 536 | 10.21 | 69% | 19.1 | 0.8 / 2.0 | 0 | 55.7 |
| prompt rows 1-256 | 113 | 4.34 | 29% | 38.4 | 39.8 / 42.2 | 4,165 | 60.1 |
| 257-896 | 1 | 0.07 | 0% | 73.3 | 46.2 / 46.2 | 408 | 44.0 |
| 897-2,048 | 1 | 0.17 | 1% | 166.0 | 66.4 / 66.4 | 1,304 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 12.4 / 1.9 / 28.9 | 28.3 / 28.1 / 52.7 | 7.1 / 1.0 / 32.5 | 1.0 | 70.2 / 42.3 / 163.9 | 12.5 / 10.7 / 17.7 | 130.6 / 99.9 / 239.4 |

### Session 5

Session: 4.06 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 375 | 3.27 | 81% | 8.7 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.78 | 19% | 32.7 | 30.3 / 31.1 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.1 / 1.3 | 4.7 / 5.1 / 5.6 | 0.5 / 0.5 / 0.6 | 1.0 | 31.4 / 31.3 / 32.1 | 0.3 / 0.3 / 0.4 | 38.0 / 38.4 / 39.0 |
| miss | 9 | 1.0 / 0.9 / 1.2 | 3.8 / 5.2 / 5.7 | 0.1 / 0.1 / 0.1 | 1.0 | 31.9 / 31.7 / 34.8 | 0.3 / 0.3 / 0.5 | 37.1 / 37.7 / 41.4 |

### Session 6

Session: 2.34 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 108 | 1.44 | 61% | 13.3 | 0.5 / 0.7 | 0 | 3.5 |
| prompt rows 1-256 | 20 | 0.81 | 35% | 40.5 | 41.5 / 42.6 | 2,630 | 2.5 |
| 257-896 | 2 | 0.09 | 4% | 45.4 | 43.1 / 43.1 | 587 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.1 / 1.1 / 1.6 | 31.3 / 33.0 / 52.4 | 4.1 / 1.1 / 13.8 | 1.0 | 44.1 / 46.1 / 46.1 | 2.1 / 2.4 / 2.6 | 82.8 / 82.9 / 98.1 |
| miss | 20 | 1.1 / 1.1 / 1.6 | 14.9 / 9.1 / 45.2 | 9.9 / 13.2 / 13.4 | 1.0 | 40.4 / 41.6 / 43.1 | 9.6 / 3.4 / 45.0 | 76.0 / 70.6 / 104.7 |

### Session 7

Session: 4.30 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 68 | 2.11 | 49% | 31.1 | 0.9 / 1.1 | 0 | 12.2 |
| prompt rows 1-256 | 20 | 0.98 | 23% | 48.8 | 42.6 / 43.3 | 3,161 | 13.3 |
| 257-896 | 14 | 1.05 | 25% | 75.3 | 46.6 / 49.6 | 6,057 | 12.8 |
| 897-2,048 | 1 | 0.15 | 4% | 154.6 | 63.7 / 63.7 | 1,535 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.2 / 2.0 / 8.1 | 39.1 / 25.8 / 82.7 | 18.2 / 0.5 / 34.7 | 1.0 | 84.4 / 70.1 / 153.8 | 32.0 / 16.3 / 95.6 | 176.8 / 164.4 / 287.0 |

### Session 8

Session: 7.25 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 83 | 3.57 | 49% | 43.0 | 1.3 / 1.6 | 0 | 41.7 |
| prompt rows 1-256 | 35 | 2.08 | 29% | 59.3 | 35.4 / 43.4 | 1,992 | 56.9 |
| 257-896 | 13 | 1.19 | 16% | 91.7 | 43.8 / 46.8 | 5,583 | 55.3 |
| 897-2,048 | 3 | 0.42 | 6% | 138.6 | 64.1 / 64.3 | 3,257 | 58.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 17.6 / 16.7 / 39.3 | 32.6 / 32.8 / 50.3 | 17.6 / 21.3 / 22.1 | 1.0 | 63.7 / 76.8 / 76.8 | 16.0 / 8.6 / 25.6 | 147.4 / 169.5 / 175.0 |
| miss | 52 | 2.6 / 2.3 / 4.4 | 58.1 / 46.2 / 117.7 | 18.9 / 0.5 / 54.5 | 1.0 | 104.1 / 98.2 / 137.0 | 33.0 / 23.3 / 39.6 | 216.7 / 228.0 / 260.4 |

### Session 9

Session: 8.61 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.76 | 90% | 8.6 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.85 | 10% | 35.5 | 31.1 / 32.4 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.8 / 1.0 | 1.8 / 0.8 / 5.1 | 0.1 / 0.1 / 0.1 | 1.0 | 32.4 / 32.0 / 33.3 | 0.3 / 0.3 / 0.4 | 35.5 / 34.6 / 38.9 |

### Session 10

Session: 5.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 211 | 3.84 | 71% | 18.2 | 0.7 / 0.8 | 0 | 13.7 |
| prompt rows 1-256 | 34 | 1.37 | 25% | 40.3 | 39.4 / 41.3 | 3,235 | 13.4 |
| 257-896 | 1 | 0.04 | 1% | 45.0 | 41.4 / 41.4 | 329 | 9.0 |
| 897-2,048 | 1 | 0.12 | 2% | 125.0 | 45.4 / 45.4 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.8 / 1.3 / 7.9 | 21.7 / 18.8 / 49.6 | 9.2 / 1.2 / 18.9 | 1.0 | 59.9 / 40.1 / 124.1 | 8.0 / 6.9 / 10.1 | 101.6 / 82.8 / 158.8 |

### Session 11

Session: 13.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1204 | 10.38 | 78% | 8.6 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.06 | 0% | 31.9 | 30.7 / 30.7 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 61.1 | 32.1 / 36.5 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.74 | 21% | 114.2 | 66.7 / 69.5 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 6.7 / 6.3 / 8.8 | 1.0 / 1.0 / 1.4 | 0.7 / 0.7 / 0.7 | 1.2 | 122.9 / 106.4 / 170.4 | 0.5 / 0.5 / 0.5 | 131.8 / 114.6 / 181.4 |
| miss | 6 | 6.9 / 7.3 / 9.0 | 1.0 / 1.0 / 1.1 | 0.2 / 0.2 / 0.2 | 1.2 | 119.1 / 121.4 / 153.6 | 0.5 / 0.5 / 0.6 | 127.7 / 128.8 / 163.0 |

### Session 12

Session: 10.31 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 212 | 2.90 | 28% | 13.7 | 0.6 / 0.9 | 0 | 13.9 |
| prompt rows 1-256 | 1 | 0.04 | 0% | 40.6 | 39.7 / 39.7 | 24 | 15.0 |
| 257-896 | 2 | 0.14 | 1% | 67.9 | 45.1 / 45.1 | 1,027 | 15.0 |
| 897-2,048 | 61 | 7.24 | 70% | 118.7 | 75.0 / 78.3 | 79,115 | 12.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 14.5 / 6.3 / 45.9 | 60.9 / 81.7 / 128.7 | 164.1 / 14.6 / 778.7 | 1.3 | 155.8 / 118.2 / 257.1 | 15.3 / 4.7 / 7.3 | 410.7 / 229.6 / 1315.2 |
| miss | 20 | 18.5 / 10.2 / 68.9 | 64.8 / 83.9 / 132.9 | 228.8 / 13.8 / 1285.8 | 1.3 | 156.1 / 127.0 / 256.6 | 9.5 / 4.3 / 6.5 | 477.8 / 255.8 / 1703.9 |

### Session 13

Session: 8.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.95 | 90% | 8.6 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.87 | 10% | 36.3 | 30.7 / 32.8 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.1 | 0.7 / 0.7 / 0.8 | 0.1 / 0.1 / 0.1 | 1.0 | 32.0 / 31.7 / 33.8 | 0.4 / 0.4 / 0.4 | 34.1 / 33.7 / 36.1 |

### Session 14

Session: 5.60 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 216 | 3.98 | 71% | 18.4 | 0.7 / 0.8 | 0 | 14.2 |
| prompt rows 1-256 | 37 | 1.50 | 27% | 40.5 | 39.6 / 40.7 | 3,614 | 13.5 |
| 897-2,048 | 1 | 0.13 | 2% | 128.3 | 67.6 / 67.6 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.7 / 1.3 / 7.8 | 25.4 / 23.3 / 53.8 | 7.5 / 0.6 / 18.8 | 1.0 | 60.4 / 40.2 / 127.4 | 5.6 / 5.0 / 8.8 | 101.6 / 82.4 / 162.0 |

## nano's step trace: nano_q4j (15 sessions, one per workload)

### Session 0

Session: 1.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 47 | 0.49 | 49% | 10.5 | 0.5 / 0.6 | 0 | 3.2 |
| prompt rows 1-256 | 12 | 0.50 | 51% | 42.0 | 41.5 / 47.5 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 13.0 / 1.0 / 64.7 | 23.4 / 8.6 / 51.8 | 5.7 / 7.8 / 10.3 | 1.0 | 46.6 / 42.2 / 63.9 | 2.6 / 2.5 / 5.4 | 91.4 / 65.6 / 185.8 |

### Session 1

Session: 15.75 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1897 | 14.96 | 95% | 7.9 | 0.4 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.79 | 5% | 33.0 | 29.6 / 30.2 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.7 / 0.6 / 0.7 | 1.8 / 0.8 / 5.0 | 0.1 / 0.1 / 0.1 | 1.0 | 30.1 / 29.8 / 30.5 | 0.4 / 0.4 / 0.4 | 33.0 / 31.9 / 36.1 |

### Session 2

Session: 5.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 534 | 4.55 | 85% | 8.5 | 0.5 / 0.5 | 0 | 3.7 |
| prompt rows 1-256 | 22 | 0.83 | 15% | 37.5 | 35.3 / 41.7 | 571 | 2.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.8 / 0.6 / 1.0 | 13.2 / 5.5 / 38.7 | 5.9 / 8.3 / 8.4 | 1.0 | 37.9 / 36.8 / 44.7 | 2.1 / 2.5 / 2.7 | 59.8 / 55.6 / 77.6 |

### Session 3

Session: 6.41 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 357 | 4.65 | 73% | 13.0 | 0.6 / 0.7 | 0 | 13.0 |
| prompt rows 1-256 | 43 | 1.71 | 27% | 39.7 | 39.7 / 40.1 | 1,131 | 14.2 |
| 257-896 | 1 | 0.06 | 1% | 55.1 | 43.1 / 43.1 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.2 / 0.7 / 7.7 | 16.4 / 10.3 / 34.4 | 9.1 / 13.0 / 15.0 | 1.0 | 42.7 / 40.0 / 54.3 | 5.0 / 4.7 / 6.2 | 75.4 / 71.6 / 92.3 |

### Session 4

Session: 15.09 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 431 | 10.14 | 67% | 23.5 | 1.0 / 1.2 | 0 | 50.8 |
| prompt rows 1-256 | 116 | 4.77 | 32% | 41.1 | 40.5 / 42.1 | 4,393 | 60.6 |
| 257-896 | 1 | 0.05 | 0% | 49.2 | 46.7 / 46.7 | 277 | 1.0 |
| 897-2,048 | 1 | 0.14 | 1% | 142.0 | 69.4 / 69.4 | 1,207 | 12.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 7.7 / 1.5 / 29.7 | 29.9 / 26.0 / 58.2 | 10.4 / 1.1 / 32.6 | 1.0 | 61.7 / 41.6 / 140.2 | 14.3 / 11.7 / 19.4 | 123.9 / 109.2 / 223.4 |

### Session 5

Session: 3.87 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 376 | 3.06 | 79% | 8.1 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.81 | 21% | 33.8 | 32.4 / 32.7 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.0 / 1.2 | 4.1 / 4.3 / 4.8 | 0.6 / 0.6 / 0.6 | 1.0 | 32.4 / 32.4 / 32.8 | 0.5 / 0.4 / 0.5 | 38.7 / 38.9 / 39.4 |
| miss | 9 | 1.0 / 1.0 / 1.3 | 3.2 / 4.1 / 4.8 | 0.1 / 0.1 / 0.1 | 1.0 | 32.8 / 32.9 / 33.3 | 0.5 / 0.5 / 0.6 | 37.6 / 38.6 / 39.1 |

### Session 6

Session: 2.33 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 104 | 1.40 | 60% | 13.4 | 0.5 / 0.6 | 0 | 3.5 |
| prompt rows 1-256 | 20 | 0.84 | 36% | 42.1 | 42.3 / 43.1 | 2,630 | 2.5 |
| 257-896 | 2 | 0.09 | 4% | 44.8 | 43.0 / 43.0 | 587 | 1.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.5 / 1.6 / 2.5 | 33.3 / 33.2 / 56.4 | 4.8 / 0.9 / 17.0 | 1.0 | 43.7 / 44.8 / 44.8 | 2.0 / 2.3 / 2.6 | 85.3 / 82.0 / 102.1 |
| miss | 20 | 1.2 / 1.1 / 1.9 | 15.4 / 9.1 / 52.4 | 10.0 / 13.2 / 13.3 | 1.0 | 41.9 / 42.5 / 43.2 | 3.4 / 3.6 / 5.6 | 71.9 / 69.9 / 97.4 |

### Session 7

Session: 4.30 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 63 | 1.99 | 46% | 31.7 | 1.0 / 1.5 | 0 | 12.4 |
| prompt rows 1-256 | 26 | 1.29 | 30% | 49.7 | 43.5 / 46.8 | 4,316 | 13.2 |
| 257-896 | 11 | 0.86 | 20% | 78.0 | 48.4 / 49.7 | 4,902 | 12.7 |
| 897-2,048 | 1 | 0.15 | 4% | 153.5 | 63.4 / 63.4 | 1,535 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.9 / 1.8 / 7.2 | 39.0 / 30.5 / 70.8 | 16.4 / 0.4 / 34.8 | 1.0 | 81.5 / 70.2 / 152.6 | 25.9 / 12.8 / 79.5 | 165.7 / 143.6 / 271.6 |

### Session 8

Session: 7.31 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 79 | 3.33 | 46% | 42.2 | 1.4 / 1.6 | 0 | 40.6 |
| prompt rows 1-256 | 40 | 2.41 | 33% | 60.2 | 36.7 / 44.8 | 2,713 | 57.4 |
| 257-896 | 15 | 1.43 | 20% | 95.2 | 45.1 / 50.6 | 6,913 | 54.4 |
| 897-2,048 | 1 | 0.14 | 2% | 141.3 | 66.7 / 66.7 | 1,206 | 55.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 17.4 / 17.3 / 41.8 | 35.7 / 33.5 / 67.4 | 13.3 / 11.4 / 54.0 | 1.0 | 56.0 / 52.8 / 70.7 | 25.6 / 22.7 / 41.7 | 148.1 / 118.7 / 208.6 |
| miss | 52 | 2.5 / 2.2 / 4.6 | 56.0 / 51.4 / 100.3 | 10.2 / 0.5 / 54.4 | 1.0 | 98.5 / 96.2 / 138.3 | 39.3 / 33.1 / 92.3 | 206.5 / 201.3 / 245.3 |

### Session 9

Session: 8.06 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.21 | 89% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.85 | 11% | 35.4 | 31.6 / 32.2 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.1 | 1.6 / 0.8 / 4.1 | 0.1 / 0.1 / 0.1 | 1.0 | 32.2 / 31.9 / 32.5 | 0.4 / 0.3 / 0.4 | 35.0 / 33.9 / 38.0 |

### Session 10

Session: 5.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 206 | 3.71 | 69% | 18.0 | 0.7 / 0.8 | 0 | 13.6 |
| prompt rows 1-256 | 37 | 1.54 | 29% | 41.7 | 40.0 / 44.2 | 3,564 | 13.4 |
| 897-2,048 | 1 | 0.12 | 2% | 123.0 | 48.4 / 48.4 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.5 / 1.3 / 7.3 | 23.9 / 23.6 / 43.2 | 8.1 / 0.4 / 18.8 | 1.0 | 60.1 / 41.8 / 122.2 | 7.7 / 6.3 / 10.8 | 102.3 / 86.6 / 157.5 |

### Session 11

Session: 12.64 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1204 | 9.63 | 76% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.06 | 1% | 32.1 | 31.9 / 31.9 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 61.3 | 34.1 / 39.0 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.76 | 22% | 115.1 | 69.1 / 70.4 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 6.6 / 6.2 / 8.8 | 1.0 / 1.1 / 1.2 | 0.7 / 0.7 / 0.8 | 1.2 | 123.4 / 106.7 / 170.4 | 0.6 / 0.6 / 0.7 | 132.4 / 115.5 / 181.1 |
| miss | 6 | 6.3 / 6.1 / 7.5 | 1.0 / 1.0 / 1.0 | 0.2 / 0.2 / 0.3 | 1.2 | 119.7 / 122.2 / 153.9 | 0.6 / 0.6 / 0.8 | 127.7 / 130.0 / 163.0 |

### Session 12

Session: 10.26 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 244 | 2.92 | 28% | 12.0 | 0.6 / 0.9 | 0 | 14.5 |
| prompt rows 1-256 | 3 | 0.13 | 1% | 42.3 | 41.1 / 41.3 | 322 | 14.7 |
| 257-896 | 4 | 0.19 | 2% | 47.9 | 43.3 / 44.6 | 1,315 | 14.0 |
| 897-2,048 | 57 | 7.02 | 68% | 123.2 | 75.5 / 80.8 | 78,529 | 12.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 13.7 / 6.2 / 40.4 | 67.0 / 89.8 / 129.0 | 167.3 / 13.9 / 779.1 | 1.5 | 177.4 / 168.0 / 257.0 | 12.4 / 3.8 / 5.9 | 437.8 / 282.6 / 1308.1 |
| miss | 20 | 17.4 / 8.5 / 65.1 | 74.7 / 93.9 / 128.4 | 243.5 / 14.1 / 1284.4 | 1.5 | 181.6 / 170.4 / 258.3 | 22.4 / 4.4 / 127.8 | 539.5 / 398.9 / 1694.4 |

### Session 13

Session: 8.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.36 | 89% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.87 | 11% | 36.4 | 31.8 / 32.3 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.0 | 0.8 / 0.8 / 0.8 | 0.1 / 0.1 / 0.1 | 1.0 | 32.1 / 32.0 / 32.5 | 0.4 / 0.3 / 0.4 | 34.2 / 34.2 / 34.7 |

### Session 14

Session: 5.64 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 216 | 3.99 | 71% | 18.5 | 0.7 / 1.0 | 0 | 14.1 |
| prompt rows 1-256 | 35 | 1.42 | 25% | 40.6 | 39.8 / 42.4 | 2,868 | 13.6 |
| 257-896 | 2 | 0.10 | 2% | 50.3 | 42.2 / 42.2 | 714 | 11.5 |
| 897-2,048 | 1 | 0.13 | 2% | 129.9 | 71.0 / 71.0 | 1,087 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.1 / 7.0 | 22.9 / 22.0 / 37.9 | 8.7 / 0.7 / 18.8 | 1.0 | 62.4 / 40.8 / 128.8 | 6.3 / 5.5 / 9.3 | 102.9 / 83.6 / 164.9 |

## nano's step trace: nano_q4jf0 (8 sessions, one per workload)

### Session 0

Session: 0.92 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.49 | 54% | 10.3 | 0.4 / 0.5 | 0 | 3.3 |
| prompt rows 1-256 | 11 | 0.43 | 46% | 38.7 | 38.8 / 39.5 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 2.7 / 0.8 / 13.9 | 16.7 / 7.9 / 46.1 | 5.8 / 8.4 / 10.1 | 1.0 | 39.1 / 39.3 / 42.1 | 1.1 / 1.2 / 1.6 | 65.4 / 57.9 / 88.9 |

### Session 1

Session: 6.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 307 | 5.11 | 74% | 16.6 | 0.6 / 0.9 | 0 | 12.1 |
| prompt rows 1-256 | 45 | 1.77 | 26% | 39.4 | 38.7 / 40.0 | 1,131 | 14.2 |
| 257-896 | 1 | 0.05 | 1% | 54.6 | 42.7 / 42.7 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.0 / 0.6 / 6.7 | 20.8 / 14.6 / 52.3 | 11.7 / 18.4 / 18.7 | 1.0 | 42.6 / 39.2 / 53.9 | 4.8 / 5.3 / 7.2 | 81.8 / 79.1 / 95.9 |

### Session 2

Session: 18.10 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 237 | 11.03 | 61% | 46.5 | 1.4 / 1.9 | 0 | 50.4 |
| prompt rows 1-256 | 117 | 6.91 | 38% | 59.1 | 40.1 / 45.4 | 4,603 | 59.8 |
| 897-2,048 | 1 | 0.16 | 1% | 163.2 | 69.3 / 69.3 | 1,274 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 8.4 / 1.7 / 33.7 | 47.0 / 40.0 / 97.7 | 15.2 / 0.4 / 53.2 | 1.0 | 80.4 / 58.9 / 161.5 | 16.1 / 12.9 / 23.9 | 167.0 / 169.0 / 221.8 |

### Session 3

Session: 4.60 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 146 | 2.65 | 58% | 18.1 | 0.6 / 0.8 | 0 | 13.3 |
| prompt rows 1-256 | 28 | 1.11 | 24% | 39.7 | 38.5 / 39.1 | 4,255 | 13.8 |
| 257-896 | 11 | 0.69 | 15% | 62.8 | 39.4 / 42.4 | 4,968 | 13.3 |
| 897-2,048 | 1 | 0.15 | 3% | 153.1 | 65.3 / 65.3 | 1,530 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.2 / 1.9 / 8.3 | 22.6 / 14.1 / 50.7 | 14.6 / 18.3 / 19.2 | 1.0 | 72.0 / 49.4 / 152.4 | 7.4 / 9.0 / 11.5 | 119.8 / 104.6 / 190.1 |

### Session 4

Session: 7.63 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 74 | 2.94 | 39% | 39.7 | 1.2 / 1.5 | 0 | 39.1 |
| prompt rows 1-256 | 40 | 2.55 | 33% | 63.8 | 37.3 / 44.2 | 3,614 | 57.5 |
| 257-896 | 15 | 1.43 | 19% | 95.6 | 43.8 / 47.0 | 5,932 | 60.1 |
| 897-2,048 | 5 | 0.70 | 9% | 139.9 | 63.9 / 75.4 | 6,822 | 28.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 83 | 15.3 / 15.5 / 38.4 | 28.8 / 28.2 / 47.9 | 113.7 / 4.2 / 421.2 | 1.0 | 87.5 / 56.9 / 141.6 | 23.9 / 22.1 / 41.2 | 269.2 / 189.8 / 632.9 |
| miss | 81 | 10.9 / 2.5 / 31.3 | 52.9 / 47.0 / 76.6 | 87.7 / 0.4 / 281.5 | 1.1 | 112.7 / 110.5 / 141.6 | 21.3 / 22.7 / 36.1 | 285.6 / 213.8 / 632.4 |

### Session 5

Session: 5.36 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 209 | 3.73 | 70% | 17.8 | 0.6 / 0.7 | 0 | 13.5 |
| prompt rows 1-256 | 37 | 1.47 | 27% | 39.6 | 38.9 / 39.7 | 3,294 | 13.5 |
| 257-896 | 1 | 0.04 | 1% | 44.9 | 40.5 / 40.5 | 270 | 11.0 |
| 897-2,048 | 1 | 0.12 | 2% | 123.3 | 46.4 / 46.4 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.5 / 1.1 / 7.3 | 24.7 / 24.5 / 39.0 | 6.6 / 0.3 / 18.7 | 1.0 | 58.9 / 39.4 / 122.6 | 5.2 / 4.6 / 9.1 | 98.0 / 80.7 / 155.9 |

### Session 6

Session: 11.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 175 | 3.28 | 30% | 18.7 | 0.7 / 0.8 | 0 | 13.3 |
| prompt rows 1-256 | 4 | 0.17 | 2% | 41.5 | 40.4 / 40.5 | 445 | 14.8 |
| 257-896 | 5 | 0.45 | 4% | 90.5 | 44.3 / 51.4 | 3,408 | 14.0 |
| 897-2,048 | 57 | 7.12 | 65% | 124.9 | 73.2 / 76.4 | 76,361 | 12.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 41 | 14.3 / 6.3 / 46.0 | 72.7 / 97.3 / 132.4 | 166.8 / 19.8 / 783.0 | 1.5 | 178.1 / 169.8 / 258.1 | 3.8 / 3.6 / 4.9 | 435.8 / 266.8 / 1199.4 |
| miss | 23 | 17.6 / 7.2 / 53.2 | 65.5 / 78.4 / 140.7 | 230.2 / 20.3 / 1038.4 | 1.4 | 179.4 / 148.7 / 259.3 | 3.6 / 3.2 / 6.1 | 496.3 / 228.7 / 1456.5 |

### Session 7

Session: 5.48 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 221 | 3.93 | 72% | 17.8 | 0.6 / 0.7 | 0 | 13.9 |
| prompt rows 1-256 | 35 | 1.39 | 25% | 39.6 | 38.8 / 39.7 | 3,337 | 13.2 |
| 257-896 | 1 | 0.04 | 1% | 43.1 | 38.9 / 38.9 | 277 | 13.0 |
| 897-2,048 | 1 | 0.13 | 2% | 126.7 | 65.3 / 65.3 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.5 / 1.4 / 7.1 | 24.6 / 24.8 / 35.8 | 6.6 / 0.5 / 18.9 | 1.0 | 59.5 / 39.5 / 125.8 | 5.2 / 4.8 / 8.4 | 98.5 / 80.2 / 159.0 |

## nano's step trace: nano_q4jf (8 sessions, one per workload)

### Session 0

Session: 0.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.49 | 52% | 10.2 | 0.5 / 0.7 | 0 | 3.3 |
| prompt rows 1-256 | 11 | 0.45 | 48% | 40.6 | 41.0 / 41.6 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.5 / 1.1 / 14.4 | 17.0 / 7.5 / 47.6 | 5.6 / 7.8 / 10.2 | 1.0 | 41.0 / 41.3 / 43.8 | 1.2 / 1.3 / 1.8 | 68.4 / 59.8 / 92.5 |

### Session 1

Session: 6.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 307 | 5.09 | 74% | 16.6 | 0.6 / 0.9 | 0 | 12.1 |
| prompt rows 1-256 | 45 | 1.77 | 26% | 39.2 | 38.8 / 39.6 | 1,131 | 14.2 |
| 257-896 | 1 | 0.05 | 1% | 53.9 | 43.1 / 43.1 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 1.9 / 0.7 / 6.5 | 20.4 / 14.3 / 51.3 | 11.7 / 18.4 / 18.7 | 1.0 | 42.2 / 39.1 / 53.2 | 4.9 / 5.3 / 8.4 | 81.2 / 79.3 / 94.9 |

### Session 2

Session: 17.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 244 | 11.26 | 63% | 46.2 | 1.3 / 1.5 | 0 | 50.2 |
| prompt rows 1-256 | 110 | 6.53 | 36% | 59.3 | 39.6 / 40.9 | 4,625 | 59.8 |
| 897-2,048 | 1 | 0.16 | 1% | 156.2 | 63.9 / 63.9 | 1,252 | 10.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 7.8 / 1.6 / 31.0 | 46.6 / 40.5 / 97.5 | 16.2 / 0.8 / 53.0 | 1.0 | 79.0 / 58.8 / 154.2 | 13.8 / 12.6 / 23.2 | 163.4 / 170.6 / 232.2 |

### Session 3

Session: 4.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 142 | 2.56 | 55% | 18.0 | 0.6 / 0.7 | 0 | 13.3 |
| prompt rows 1-256 | 32 | 1.29 | 28% | 40.2 | 39.3 / 39.7 | 4,796 | 13.9 |
| 257-896 | 12 | 0.66 | 14% | 54.7 | 39.8 / 42.8 | 4,427 | 13.6 |
| 897-2,048 | 1 | 0.15 | 3% | 147.6 | 64.9 / 64.9 | 1,530 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.3 / 1.5 / 9.9 | 25.2 / 17.7 / 56.2 | 13.0 / 0.4 / 19.0 | 1.0 | 67.2 / 45.3 / 147.0 | 6.8 / 6.2 / 10.3 | 115.4 / 97.3 / 180.9 |

### Session 4

Session: 7.62 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 82 | 3.33 | 44% | 40.6 | 1.3 / 1.5 | 0 | 40.8 |
| prompt rows 1-256 | 33 | 2.06 | 27% | 62.4 | 35.8 / 44.5 | 2,529 | 58.2 |
| 257-896 | 15 | 1.56 | 21% | 104.3 | 46.0 / 47.5 | 7,660 | 58.3 |
| 897-2,048 | 5 | 0.66 | 9% | 132.5 | 63.2 / 79.5 | 6,291 | 24.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 76 | 13.7 / 4.0 / 40.9 | 62.4 / 82.7 / 119.8 | 95.5 / 3.1 / 410.4 | 1.0 | 83.5 / 57.1 / 129.8 | 19.6 / 19.5 / 22.4 | 274.7 / 161.2 / 686.1 |
| miss | 88 | 11.9 / 3.8 / 32.9 | 70.8 / 79.0 / 116.2 | 65.0 / 1.7 / 269.3 | 1.0 | 113.6 / 118.9 / 134.8 | 20.3 / 21.2 / 39.7 | 281.5 / 213.4 / 557.4 |

### Session 5

Session: 5.35 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 209 | 3.71 | 69% | 17.7 | 0.6 / 0.7 | 0 | 13.5 |
| prompt rows 1-256 | 37 | 1.48 | 28% | 40.1 | 39.2 / 40.3 | 3,294 | 13.5 |
| 257-896 | 1 | 0.04 | 1% | 44.9 | 40.2 / 40.2 | 270 | 11.0 |
| 897-2,048 | 1 | 0.12 | 2% | 120.6 | 47.9 / 47.9 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.2 / 8.3 | 25.5 / 27.3 / 39.9 | 6.6 / 0.3 / 18.7 | 1.0 | 58.6 / 39.9 / 119.9 | 5.1 / 4.4 / 9.1 | 98.5 / 81.1 / 155.9 |

### Session 6

Session: 11.03 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 174 | 3.31 | 30% | 19.0 | 0.7 / 0.8 | 0 | 13.5 |
| prompt rows 1-256 | 2 | 0.08 | 1% | 40.4 | 39.9 / 39.9 | 101 | 15.0 |
| 257-896 | 5 | 0.46 | 4% | 92.8 | 45.7 / 46.6 | 3,501 | 14.8 |
| 897-2,048 | 58 | 7.18 | 65% | 123.7 | 74.4 / 76.4 | 76,596 | 12.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 42 | 14.8 / 6.5 / 47.9 | 57.3 / 12.2 / 137.9 | 170.4 / 20.1 / 769.3 | 1.4 | 165.2 / 127.9 / 258.9 | 4.0 / 4.1 / 5.7 | 411.6 / 246.2 / 1183.5 |
| miss | 22 | 18.9 / 8.5 / 63.1 | 70.8 / 91.7 / 136.0 | 224.0 / 19.4 / 1156.5 | 1.5 | 185.4 / 169.6 / 258.5 | 3.5 / 3.3 / 5.1 | 502.7 / 285.9 / 1573.7 |

### Session 7

Session: 5.50 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 221 | 3.92 | 71% | 17.7 | 0.6 / 0.8 | 0 | 13.9 |
| prompt rows 1-256 | 35 | 1.42 | 26% | 40.5 | 39.3 / 42.4 | 3,337 | 13.2 |
| 257-896 | 1 | 0.04 | 1% | 43.6 | 38.1 / 38.1 | 277 | 13.0 |
| 897-2,048 | 1 | 0.12 | 2% | 122.8 | 68.7 / 68.7 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.5 / 1.3 / 7.1 | 25.9 / 27.1 / 39.7 | 6.6 / 0.4 / 18.9 | 1.0 | 59.3 / 40.3 / 121.9 | 5.1 / 4.6 / 8.5 | 99.5 / 82.9 / 156.8 |

## nano's step trace: nano_q4jp0 (3 sessions, one per workload)

### Session 0

Session: 3.55 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 118 | 0.99 | 28% | 8.4 | 0.5 / 0.5 | 0 | 15.2 |
| prompt rows 1-256 | 2 | 0.04 | 1% | 17.7 | 66.9 / 66.9 | 179 | 15.0 |
| 897-2,048 | 22 | 2.53 | 71% | 114.8 | 102.3 / 103.2 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 30.5 / 13.6 / 77.6 | 79.6 / 92.3 / 109.8 | 213.0 / 99.6 / 720.3 | 1.6 | 283.6 / 309.7 / 353.2 | 1.8 / 1.7 / 2.8 | 608.4 / 469.5 / 1208.0 |

### Session 1

Session: 10.96 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1012 | 8.24 | 75% | 8.1 | 0.5 / 0.5 | 0 | 15.9 |
| prompt rows 1-256 | 9 | 0.26 | 2% | 29.1 | 30.6 / 67.4 | 691 | 6.6 |
| 897-2,048 | 22 | 2.44 | 22% | 110.8 | 102.3 / 103.8 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 33.1 / 32.1 / 57.8 | 19.0 / 19.3 / 32.6 | 4.2 / 3.4 / 6.2 | 1.0 | 54.0 / 63.8 / 65.3 | 2.1 / 2.1 / 3.7 | 112.4 / 116.9 / 119.9 |
| miss | 32 | 14.7 / 10.7 / 27.1 | 58.0 / 48.9 / 106.4 | 210.3 / 100.5 / 678.8 | 1.6 | 284.1 / 326.0 / 355.4 | 1.7 / 1.7 / 2.7 | 568.7 / 469.9 / 1090.3 |

### Session 2

Session: 35.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1380 | 13.51 | 38% | 9.8 | 0.7 / 0.7 | 0 | 15.5 |
| prompt rows 1-256 | 71 | 2.81 | 8% | 39.6 | 36.5 / 37.4 | 17,545 | 12.4 |
| 257-896 | 27 | 1.18 | 3% | 43.8 | 39.4 / 79.5 | 14,240 | 13.0 |
| 897-2,048 | 149 | 17.87 | 51% | 119.9 | 108.1 / 143.9 | 224,221 | 11.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 58.1 / 46.5 / 99.0 | 27.7 / 16.0 / 77.2 | 87.8 / 2.4 / 214.3 | 1.1 | 116.0 / 78.0 / 251.7 | 2.5 / 2.3 / 3.8 | 292.1 / 161.3 / 565.5 |
| miss | 49 | 80.6 / 27.6 / 265.2 | 64.1 / 76.2 / 112.0 | 554.7 / 117.6 / 2702.9 | 3.5 | 529.9 / 600.1 / 628.0 | 2.2 / 2.0 / 3.1 | 1231.5 / 859.6 / 3507.0 |

## nano's step trace: nano_q4jp (3 sessions, one per workload)

### Session 0

Session: 3.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 118 | 0.92 | 26% | 7.8 | 0.7 / 0.8 | 0 | 15.2 |
| prompt rows 1-256 | 2 | 0.04 | 1% | 18.6 | 67.1 / 67.1 | 179 | 15.0 |
| 897-2,048 | 22 | 2.53 | 73% | 115.0 | 102.4 / 103.1 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 31.9 / 13.8 / 81.9 | 80.7 / 95.2 / 111.2 | 210.9 / 101.4 / 714.7 | 1.6 | 284.1 / 300.0 / 354.7 | 2.2 / 2.3 / 3.2 | 609.7 / 472.5 / 1209.7 |

### Session 1

Session: 10.35 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1012 | 7.62 | 74% | 7.5 | 0.5 / 0.5 | 0 | 15.9 |
| prompt rows 1-256 | 9 | 0.27 | 3% | 29.6 | 30.5 / 67.7 | 691 | 6.6 |
| 897-2,048 | 22 | 2.45 | 24% | 111.2 | 102.5 / 103.7 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 36.1 / 35.0 / 62.9 | 17.0 / 16.9 / 30.0 | 4.1 / 3.2 / 5.9 | 1.0 | 54.0 / 63.6 / 65.0 | 1.0 / 1.1 / 1.4 | 112.2 / 116.1 / 120.5 |
| miss | 32 | 14.4 / 10.4 / 29.1 | 58.4 / 50.2 / 108.2 | 210.7 / 98.8 / 680.7 | 1.6 | 285.3 / 325.6 / 357.8 | 1.8 / 1.8 / 2.7 | 570.7 / 472.7 / 1094.4 |

### Session 2

Session: 34.17 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1391 | 12.76 | 37% | 9.2 | 0.7 / 0.7 | 0 | 15.5 |
| prompt rows 1-256 | 66 | 2.50 | 7% | 37.9 | 35.6 / 36.7 | 16,233 | 12.3 |
| 257-896 | 29 | 1.32 | 4% | 45.4 | 38.8 / 98.0 | 15,486 | 13.1 |
| 897-2,048 | 146 | 17.59 | 51% | 120.5 | 121.8 / 130.7 | 222,239 | 11.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 61.2 / 50.1 / 100.7 | 25.1 / 18.7 / 57.0 | 97.7 / 2.4 / 215.4 | 1.1 | 119.2 / 77.0 / 249.8 | 2.0 / 1.6 / 3.3 | 305.0 / 166.2 / 566.1 |
| miss | 49 | 81.4 / 29.9 / 239.9 | 56.5 / 56.1 / 96.8 | 583.5 / 146.6 / 2321.6 | 3.7 | 553.8 / 615.9 / 627.4 | 2.3 / 1.9 / 4.3 | 1277.5 / 870.8 / 3235.1 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4j | 346.2 | - | 0.06 | 2.75 | 33.5 | 2.90 | 1891 | Q16:955 Q10:942 |
| alpaca_c1 | nano_q4j0 | 322.8 | - | 0.06 | 2.97 | 33.7 | 2.91 | 1882 | Q16:1165 Q10:723 |
| alpaca_c16 | nano_q4j | 1976.4 | - | 0.06 | 7.09 | 74.4 | 2.50 | 4997 | Q10:6 Q6:64 Q4:2329 Q3:2631 Q1:215 |
| alpaca_c16 | nano_q4j0 | 1969.6 | - | 0.06 | 6.97 | 74.2 | 2.54 | 4901 | Q10:5 Q6:94 Q4:2762 Q3:2069 Q1:210 |
| alpaca_c16 | nano_q4jf | 1850.4 | - | 0.06 | 7.47 | 82.0 | 2.97 | 4323 | Q6:4364 |
| alpaca_c16 | nano_q4jf0 | 1844.4 | - | 0.06 | 7.48 | 82.3 | 2.97 | 4323 | Q6:4364 |
| alpaca_c4 | nano_q4j | 964.8 | - | 0.06 | 3.85 | 56.8 | 2.60 | 1978 | Q10:35 Q6:35 Q4:1926 Q1:57 |
| alpaca_c4 | nano_q4j0 | 927.7 | - | 0.08 | 3.87 | 56.5 | 2.83 | 1829 | Q16:1 Q10:52 Q6:1316 Q4:477 Q1:44 |
| alpaca_c64 | nano_q4j | 3583.8 | - | 0.06 | 16.41 | 119.1 | 2.04 | 24197 | Q10:8 Q6:10 Q4:728 Q3:11244 Q2:12281 Q1:4653 |
| alpaca_c64 | nano_q4j0 | 3660.0 | - | 13.95 | 16.10 | 113.9 | 2.20 | 14598 | Q16:3 Q10:3 Q6:10 Q4:709 Q3:10630 Q2:3309 Q1:22012 |
| alpaca_c64 | nano_q4jf | 3012.3 | - | 0.05 | 19.47 | 179.7 | 2.90 | 18739 | Q6:18833 |
| alpaca_c64 | nano_q4jf0 | 3000.3 | - | 0.05 | 19.51 | 178.8 | 2.89 | 18866 | Q6:18953 |
| gsm8k_c1 | nano_q4j | 710.3 | - | 0.08 | 1.25 | 35.6 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q4j0 | 664.3 | - | 0.05 | 1.34 | 36.3 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q4j | 2858.8 | - | 0.05 | 4.88 | 91.2 | 4.76 | 3245 | Q16:41 Q10:41 Q6:3194 Q1:27 |
| gsm8k_c16 | nano_q4j0 | 2859.6 | - | 0.05 | 4.81 | 86.9 | 4.68 | 3301 | Q16:30 Q10:43 Q6:3256 Q1:27 |
| gsm8k_c16 | nano_q4jf | 2856.9 | - | 0.05 | 4.80 | 85.1 | 4.66 | 3306 | Q6:3333 |
| gsm8k_c16 | nano_q4jf0 | 2853.3 | - | 0.05 | 4.79 | 84.7 | 4.66 | 3306 | Q6:3333 |
| gsm8k_think_c1 | nano_q4j | 745.6 | - | 0.05 | 1.21 | 35.9 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q4j0 | 696.1 | - | 0.05 | 1.30 | 35.4 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q4j | 2898.8 | - | 0.05 | 4.78 | 88.2 | 4.71 | 3492 | Q16:48 Q10:48 Q6:3424 Q1:28 |
| gsm8k_think_c16 | nano_q4j0 | 2916.4 | - | 0.05 | 4.76 | 86.8 | 4.67 | 3519 | Q16:43 Q10:48 Q6:3458 Q1:28 |
| gsm8k_think_c16 | nano_q4jf | 2969.8 | - | 0.05 | 4.70 | 86.0 | 4.68 | 3513 | Q6:3539 |
| gsm8k_think_c16 | nano_q4jf0 | 2979.9 | - | 0.05 | 4.62 | 84.1 | 4.68 | 3513 | Q6:3539 |
| humaneval_c1 | nano_q4j | 1024.8 | - | 0.05 | 0.66 | 40.6 | 11.28 | 355 | Q16:373 Q10:3 |
| humaneval_c1 | nano_q4j0 | 976.3 | - | 0.05 | 0.71 | 39.9 | 11.31 | 354 | Q16:375 |
| humaneval_c16 | nano_q4j | 3089.9 | - | 0.05 | 3.82 | 153.1 | 11.13 | 1211 | Q16:1235 Q1:29 |
| humaneval_c16 | nano_q4j0 | 3059.1 | - | 0.05 | 3.82 | 164.1 | 10.99 | 1214 | Q16:1248 Q1:27 |
| humaneval_c16 | nano_q4jf | 2834.3 | - | 0.05 | 4.72 | 101.7 | 5.40 | 2458 | Q6:2497 |
| humaneval_c16 | nano_q4jf0 | 2855.6 | - | 0.05 | 4.70 | 108.3 | 5.42 | 2442 | Q6:2479 |
| humaneval_c4 | nano_q4j | 1804.8 | - | 0.05 | 1.47 | 73.0 | 10.77 | 395 | Q16:410 Q1:3 |
| humaneval_c4 | nano_q4j0 | 1806.7 | - | 0.05 | 1.47 | 73.7 | 10.65 | 401 | Q16:418 Q1:11 |
| humaneval_c64 | nano_q4j | 4591.4 | - | 0.05 | 11.34 | 186.8 | 5.54 | 6076 | Q16:58 Q10:61 Q6:6020 Q1:238 |
| humaneval_c64 | nano_q4j0 | 4626.9 | - | 0.05 | 11.23 | 219.2 | 5.53 | 6094 | Q16:55 Q10:64 Q6:6049 Q1:183 |
| humaneval_c64 | nano_q4jf | 4393.4 | - | 0.05 | 11.86 | 226.8 | 5.46 | 6182 | Q6:6258 |
| humaneval_c64 | nano_q4jf0 | 4402.9 | - | 0.05 | 11.86 | 250.6 | 5.48 | 6175 | Q6:6239 |
| long_c1 | nano_q4j | 238.3 | - | 0.06 | 3.19 | 117.7 | 2.57 | 1180 | Q16:1204 |
| long_c1 | nano_q4j0 | 225.4 | - | 0.08 | 3.43 | 116.7 | 2.57 | 1180 | Q16:1204 |
| long_c16 | nano_q4j | 751.5 | - | 6.79 | 17.58 | 295.0 | 2.13 | 3030 | Q16:6 Q10:2 Q6:8 Q4:65 Q3:2947 Q2:32 Q1:1261 |
| long_c16 | nano_q4j0 | 744.2 | - | 0.07 | 18.71 | 233.0 | 2.13 | 3509 | Q16:8 Q6:8 Q4:85 Q3:3448 Q1:206 |
| long_c16 | nano_q4jf | 701.1 | - | 0.05 | 19.80 | 261.9 | 2.49 | 3129 | Q6:3172 |
| long_c16 | nano_q4jf0 | 704.5 | - | 0.05 | 19.49 | 267.9 | 2.51 | 3118 | Q6:3151 |
| w1_c16 | nano_q4jp | 1580.0 | - | 7.43 | 7.64 | 131.4 | - | - | - |
| w1_c16 | nano_q4jp0 | 1492.0 | 0.94x | 8.05 | 8.24 | 135.4 | - | - | - |
| w2b | nano_q4jp | 718.2 | - | 8.52 | 13.81 | 200.8 | - | - | - |
| w2b | nano_q4jp0 | 693.9 | 0.97x | 9.15 | 14.41 | 189.8 | - | - | - |
| warmup | nano_q4j | 478.8 | - | 0.05 | 4.55 | 65.4 | - | - | - |
| warmup | nano_q4j0 | 492.9 | 1.03x | 0.05 | 4.68 | 60.2 | - | - | - |
| warmup | nano_q4jf | 534.7 | 1.12x | 0.05 | 4.27 | 61.7 | - | - | - |
| warmup | nano_q4jf0 | 544.2 | 1.14x | 0.05 | 4.17 | 59.4 | - | - | - |
| warmup | nano_q4jp | 580.1 | 1.21x | 7.40 | 19.54 | 475.2 | - | - | - |
| warmup | nano_q4jp0 | 570.7 | 1.19x | 8.03 | 19.97 | 472.6 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4j0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4j0_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4j0_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4j0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4j0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4j0_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4j0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4j0_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4j0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4j0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4j0_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4j0_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4j0_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4j0_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4j0_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |
| nano_q4j_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4j_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4j_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4j_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4j_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4j_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4j_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4j_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4j_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 66 | 66 | 176 / 176 |
| nano_q4j_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4j_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4j_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4j_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4j_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4j_spec | 179669 | 17360 | 9.7% | 193 | 909 | 733 | 176 / 176 |
| nano_q4jf0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 80 / 201 |
| nano_q4jf0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 135 | 201 / 201 |
| nano_q4jf0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 201 / 201 |
| nano_q4jf0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 201 / 201 |
| nano_q4jf0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 64 | 64 | 201 / 201 |
| nano_q4jf0_humaneval_c64 | 26896 | 10528 | 39.1% | 83 | 104 | 104 | 201 / 201 |
| nano_q4jf0_long_c16 | 80870 | 656 | 0.8% | 41 | 130 | 130 | 201 / 201 |
| nano_q4jf0_spechi | 135491 | 11184 | 8.3% | 124 | 762 | 561 | 201 / 201 |
| nano_q4jf_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 80 / 192 |
| nano_q4jf_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 144 | 192 / 192 |
| nano_q4jf_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 192 / 192 |
| nano_q4jf_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 192 / 192 |
| nano_q4jf_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 192 / 192 |
| nano_q4jf_humaneval_c64 | 26896 | 10416 | 38.7% | 76 | 104 | 104 | 192 / 192 |
| nano_q4jf_long_c16 | 80870 | 672 | 0.8% | 42 | 130 | 130 | 192 / 192 |
| nano_q4jf_spechi | 135491 | 11088 | 8.2% | 118 | 763 | 571 | 192 / 192 |
| nano_q4jp0_w1 | 98304 | 32256 | 32.8% | 32 | 64 | 0 | 64 / 241 |
| nano_q4jp0_w2b | 835590 | 579584 | 69.4% | 143 | 393 | 216 | 241 / 241 |
| nano_q4jp_w1 | 98304 | 32256 | 32.8% | 32 | 64 | 0 | 64 / 232 |
| nano_q4jp_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 224 | 232 / 232 |

## What each server logged

### nano_q4j0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

### nano_q4j

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 105.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 50.4 s
```

### nano_q4jf0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 201 state checkpoints, 9.64 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 11383 blocks (182128 tokens, 9.73 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.06), activation peak 0.44 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [6] tokens in 2.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [6] tokens, in 0.8 s
```

### nano_q4jf

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 192 state checkpoints, 9.21 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10786 blocks (172576 tokens, 9.22 GiB); 12.59 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.06, allocated 12.03), activation peak 0.44 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [6] tokens in 2.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [6] tokens, in 0.8 s
```

### nano_q4jp0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23828 blocks (381248 tokens, 11.63 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.31 GiB for 1536 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_q4jp

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 232 state checkpoints, 11.13 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22842 blocks (365472 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.31 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

