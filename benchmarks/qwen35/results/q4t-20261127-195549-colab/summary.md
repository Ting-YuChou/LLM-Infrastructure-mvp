# Run q4t-20261127-195549-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 47 |
| download_w4a | 0 | 103 |
| download_bf16 | 0 | 110 |
| install_venv | 0 | 113 |
| nano_deps | 0 | 14 |
| tests | 0 | 761 |
| serve | 0 | 1241 |
| environment | 0 | 4 |

## Tests on the GPU

```text
63 passed in 759.40s (0:12:39)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4t0 | warmup | True | 586.3 | 44.73 | 150.85 | 0.08 | 25.87 | 3.76 | 174.40 |
| nano_q4t0 | alpaca_c1 | True | 348.9 | 23.02 | 27.17 | 0.06 | 8.76 | 2.75 | 706.54 |
| nano_q4t0 | alpaca_c4 | True | 1014.1 | 41.83 | 60.93 | 0.06 | 22.75 | 3.62 | 886.11 |
| nano_q4t0 | alpaca_c16 | True | 2154.4 | 56.86 | 90.40 | 0.06 | 29.04 | 6.47 | 1539.44 |
| nano_q4t0 | alpaca_c64 | True | 3746.1 | 68.19 | 314.19 | 14.19 | 42.15 | 15.90 | 4048.64 |
| nano_q4t0 | humaneval_c1 | True | 1099.8 | 28.42 | 33.95 | 0.05 | 8.45 | 0.66 | 130.30 |
| nano_q4t0 | humaneval_c4 | True | 2063.6 | 55.58 | 75.43 | 0.09 | 18.20 | 1.34 | 279.54 |
| nano_q4t0 | humaneval_c16 | True | 3104.7 | 127.26 | 239.20 | 0.05 | 49.80 | 4.05 | 984.80 |
| nano_q4t0 | humaneval_c64 | True | 4490.4 | 167.42 | 327.87 | 0.05 | 102.30 | 11.79 | 2707.82 |
| nano_q4t0 | gsm8k_c1 | True | 730.2 | 25.71 | 28.55 | 0.05 | 8.43 | 1.26 | 329.43 |
| nano_q4t0 | gsm8k_c16 | True | 3059.2 | 67.08 | 159.21 | 0.05 | 30.53 | 4.61 | 1199.96 |
| nano_q4t0 | long_c1 | True | 236.7 | 119.17 | 221.30 | 0.06 | 8.64 | 3.21 | 521.47 |
| nano_q4t0 | long_c16 | True | 741.9 | 290.08 | 1868.80 | 0.10 | 132.16 | 18.10 | 2524.63 |
| nano_q4t0 | gsm8k_think_c1 | True | 765.1 | 24.50 | 27.90 | 0.05 | 8.59 | 1.22 | 336.35 |
| nano_q4t0 | gsm8k_think_c16 | True | 3128.8 | 67.09 | 162.19 | 0.05 | 31.14 | 4.44 | 1214.88 |
| nano_q4t | warmup | True | 644.1 | 47.20 | 74.52 | 0.06 | 29.95 | 3.54 | 156.99 |
| nano_q4t | alpaca_c1 | True | 350.1 | 22.86 | 28.11 | 0.07 | 8.74 | 2.75 | 706.10 |
| nano_q4t | alpaca_c4 | True | 1061.8 | 40.05 | 60.45 | 0.06 | 11.85 | 3.41 | 878.15 |
| nano_q4t | alpaca_c16 | True | 2243.3 | 55.25 | 89.13 | 0.06 | 28.51 | 6.19 | 1466.06 |
| nano_q4t | alpaca_c64 | True | 3849.7 | 82.98 | 284.02 | 14.13 | 37.17 | 15.24 | 3934.61 |
| nano_q4t | humaneval_c1 | True | 1103.2 | 27.75 | 33.79 | 0.05 | 8.58 | 0.66 | 130.32 |
| nano_q4t | humaneval_c4 | True | 2052.2 | 52.83 | 77.80 | 0.09 | 18.16 | 1.31 | 268.74 |
| nano_q4t | humaneval_c16 | True | 3114.5 | 118.08 | 231.07 | 0.05 | 49.45 | 4.03 | 953.49 |
| nano_q4t | humaneval_c64 | True | 4598.2 | 171.17 | 357.59 | 0.05 | 92.12 | 11.62 | 2650.94 |
| nano_q4t | gsm8k_c1 | True | 733.8 | 24.41 | 27.86 | 0.05 | 8.26 | 1.25 | 328.38 |
| nano_q4t | gsm8k_c16 | True | 3243.7 | 64.66 | 156.94 | 0.05 | 30.64 | 4.37 | 1149.33 |
| nano_q4t | long_c1 | True | 236.8 | 118.85 | 219.41 | 0.06 | 8.60 | 3.23 | 520.75 |
| nano_q4t | long_c16 | True | 756.4 | 268.51 | 1848.64 | 0.13 | 131.95 | 18.33 | 2473.40 |
| nano_q4t | gsm8k_think_c1 | True | 765.7 | 24.29 | 27.19 | 0.05 | 8.56 | 1.21 | 333.49 |
| nano_q4t | gsm8k_think_c16 | True | 3262.3 | 65.66 | 170.24 | 0.06 | 28.21 | 4.22 | 1185.75 |

## nano's step trace: nano_q4t0 (15 sessions, one per workload)

### Session 0

Session: 16.33 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 49 | 0.55 | 68% | 11.1 | 0.7 / 2.0 | 0 | 3.3 |
| prompt rows 1-256 | 9 | 0.26 | 32% | 28.9 | 24.8 / 36.3 | 421 | 1.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 12.1 / 0.8 / 60.2 | 17.4 / 8.2 / 42.6 | 4.3 / 0.3 / 10.5 | 1.0 | 28.3 / 27.9 / 36.6 | 2.0 / 0.8 / 5.7 | 64.1 / 43.6 / 144.9 |

### Session 1

Session: 30.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1903 | 15.09 | 97% | 7.9 | 0.6 / 0.7 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.54 | 3% | 22.3 | 18.8 / 19.7 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.7 / 0.7 / 0.7 | 1.8 / 0.9 / 4.8 | 0.1 / 0.1 / 0.1 | 1.0 | 19.1 / 19.0 / 19.9 | 0.5 / 0.5 / 0.6 | 22.3 / 21.3 / 25.1 |

### Session 2

Session: 20.54 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 538 | 4.60 | 90% | 8.6 | 0.6 / 0.7 | 0 | 3.7 |
| prompt rows 1-256 | 21 | 0.52 | 10% | 24.8 | 23.1 / 28.3 | 571 | 2.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.8 / 0.6 / 1.1 | 7.5 / 5.2 / 18.3 | 6.4 / 8.4 / 8.5 | 1.0 | 25.8 / 23.7 / 28.8 | 0.7 / 0.6 / 0.9 | 41.1 / 40.0 / 50.0 |

### Session 3

Session: 21.20 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 359 | 4.72 | 80% | 13.2 | 0.7 / 1.0 | 0 | 13.0 |
| prompt rows 1-256 | 40 | 1.11 | 19% | 27.8 | 27.2 / 28.5 | 1,131 | 14.3 |
| 257-896 | 1 | 0.05 | 1% | 54.2 | 33.3 / 33.3 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.4 / 0.8 / 7.8 | 10.8 / 9.6 / 15.6 | 9.1 / 13.2 / 15.2 | 1.0 | 33.4 / 27.7 / 53.3 | 1.3 / 1.1 / 2.1 | 57.0 / 54.0 / 76.1 |

### Session 4

Session: 29.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 586 | 10.95 | 76% | 18.7 | 1.0 / 2.4 | 0 | 53.3 |
| prompt rows 1-256 | 115 | 3.26 | 23% | 28.4 | 27.5 / 29.6 | 4,415 | 60.5 |
| 257-896 | 2 | 0.21 | 1% | 106.1 | 40.0 / 40.0 | 1,462 | 14.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 9.3 / 1.6 / 33.8 | 24.8 / 16.5 / 72.7 | 6.7 / 0.7 / 25.7 | 1.0 | 51.4 / 31.6 / 124.4 | 2.7 / 2.2 / 4.6 | 94.9 / 62.9 / 247.2 |

### Session 5

Session: 19.16 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 3.08 | 85% | 8.2 | 0.5 / 0.7 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.53 | 15% | 22.2 | 19.9 / 20.3 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.1 / 1.2 | 4.0 / 4.3 / 4.7 | 0.7 / 0.6 / 0.7 | 1.0 | 20.5 / 20.2 / 22.7 | 0.5 / 0.6 / 0.6 | 26.8 / 26.7 / 28.5 |
| miss | 9 | 1.1 / 1.0 / 1.5 | 3.2 / 4.1 / 4.7 | 0.1 / 0.1 / 0.1 | 1.0 | 21.7 / 20.5 / 29.4 | 0.6 / 0.6 / 0.8 | 26.5 / 26.2 / 32.9 |

### Session 6

Session: 17.14 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 112 | 1.51 | 74% | 13.5 | 0.7 / 0.8 | 0 | 3.6 |
| prompt rows 1-256 | 14 | 0.35 | 17% | 24.7 | 24.2 / 28.3 | 1,819 | 2.5 |
| 257-896 | 4 | 0.18 | 9% | 46.2 | 29.4 / 29.9 | 1,398 | 1.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.5 / 1.6 / 2.4 | 13.8 / 20.0 / 21.9 | 4.4 / 1.1 / 14.4 | 1.0 | 36.2 / 44.8 / 44.8 | 0.9 / 0.9 / 1.2 | 56.8 / 69.4 / 70.0 |
| miss | 20 | 1.3 / 1.1 / 2.0 | 10.6 / 8.5 / 20.9 | 8.0 / 13.3 / 13.6 | 1.0 | 35.2 / 31.2 / 52.4 | 0.8 / 0.7 / 1.1 | 55.9 / 53.0 / 71.1 |

### Session 7

Session: 19.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 84 | 2.77 | 65% | 33.0 | 1.2 / 1.4 | 0 | 13.3 |
| prompt rows 1-256 | 14 | 0.50 | 12% | 35.5 | 29.1 / 29.9 | 2,351 | 13.4 |
| 257-896 | 13 | 0.85 | 20% | 65.1 | 30.7 / 32.2 | 6,868 | 12.5 |
| 897-2,048 | 1 | 0.15 | 4% | 151.7 | 58.2 / 58.2 | 1,534 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.5 / 2.2 / 9.5 | 22.6 / 21.0 / 28.8 | 17.7 / 0.4 / 35.9 | 1.0 | 78.1 / 65.1 / 150.8 | 1.5 / 1.5 / 1.9 | 123.5 / 120.9 / 175.4 |

### Session 8

Session: 23.20 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 91 | 4.10 | 55% | 45.1 | 1.6 / 2.0 | 0 | 43.7 |
| prompt rows 1-256 | 34 | 1.89 | 25% | 55.6 | 28.0 / 32.3 | 1,671 | 57.2 |
| 257-896 | 14 | 1.36 | 18% | 97.5 | 33.5 / 36.6 | 8,073 | 56.1 |
| 897-2,048 | 1 | 0.11 | 1% | 111.4 | 55.5 / 55.5 | 1,088 | 59.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 20.6 / 21.3 / 46.8 | 26.2 / 28.4 / 37.1 | 16.4 / 23.8 / 25.0 | 1.0 | 50.3 / 57.8 / 60.6 | 4.3 / 4.4 / 5.7 | 117.7 / 142.5 / 150.0 |
| miss | 52 | 2.4 / 2.2 / 3.9 | 45.1 / 33.0 / 87.7 | 15.1 / 0.6 / 56.4 | 1.0 | 96.8 / 100.0 / 116.3 | 13.3 / 4.0 / 6.8 | 172.7 / 156.8 / 226.1 |

### Session 9

Session: 23.31 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.25 | 92% | 8.1 | 0.7 / 0.7 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.59 | 8% | 24.6 | 20.6 / 21.5 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 1.0 / 1.0 / 1.2 | 1.7 / 1.0 / 4.0 | 0.1 / 0.1 / 0.1 | 1.0 | 20.9 / 20.7 / 21.7 | 0.6 / 0.6 / 0.6 | 24.2 / 23.8 / 26.5 |

### Session 10

Session: 20.58 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 214 | 3.91 | 78% | 18.3 | 0.9 / 1.0 | 0 | 13.8 |
| prompt rows 1-256 | 29 | 0.86 | 17% | 29.5 | 27.9 / 29.3 | 2,673 | 13.6 |
| 257-896 | 3 | 0.12 | 2% | 41.1 | 29.7 / 29.8 | 891 | 12.3 |
| 897-2,048 | 1 | 0.12 | 2% | 122.2 | 34.7 / 34.7 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.1 / 8.1 | 15.8 / 13.5 / 25.2 | 7.4 / 0.4 / 19.2 | 1.0 | 52.2 / 30.2 / 121.3 | 1.5 / 1.5 / 2.1 | 79.5 / 63.5 / 144.6 |

### Session 11

Session: 28.40 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1206 | 9.70 | 76% | 8.0 | 0.6 / 0.7 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.04 | 0% | 20.8 | 20.3 / 20.3 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 61.6 | 23.2 / 26.7 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.81 | 22% | 116.9 | 59.3 / 65.3 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 6.9 / 6.5 / 9.1 | 1.2 / 1.2 / 1.3 | 0.8 / 0.8 / 0.9 | 1.2 | 123.7 / 107.9 / 172.6 | 0.8 / 0.8 / 0.9 | 133.5 / 117.7 / 184.6 |
| miss | 6 | 6.7 / 6.6 / 7.7 | 1.3 / 1.4 / 1.4 | 0.2 / 0.2 / 0.3 | 1.2 | 118.7 / 122.3 / 144.6 | 0.8 / 0.8 / 1.0 | 127.7 / 131.6 / 154.5 |

### Session 12

Session: 25.67 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 219 | 2.99 | 29% | 13.7 | 1.1 / 1.2 | 0 | 14.1 |
| prompt rows 1-256 | 1 | 0.03 | 0% | 26.3 | 25.1 / 25.1 | 24 | 15.0 |
| 257-896 | 5 | 0.42 | 4% | 84.3 | 32.7 / 33.8 | 3,457 | 15.0 |
| 897-2,048 | 55 | 6.93 | 67% | 125.9 | 65.4 / 67.3 | 76,685 | 11.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 16.0 / 7.3 / 47.9 | 58.0 / 11.9 / 126.6 | 189.7 / 14.9 / 780.1 | 1.5 | 180.2 / 129.1 / 260.7 | 1.4 / 1.4 / 1.9 | 445.2 / 271.2 / 1186.0 |
| miss | 20 | 19.8 / 8.9 / 77.6 | 52.9 / 17.5 / 128.9 | 257.3 / 14.5 / 1421.1 | 1.6 | 213.5 / 254.6 / 262.5 | 1.3 / 1.3 / 1.5 | 544.8 / 344.4 / 1838.1 |

### Session 13

Session: 23.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.42 | 92% | 8.1 | 0.6 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.61 | 8% | 25.3 | 20.1 / 20.7 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 1.0 / 1.0 / 1.4 | 0.9 / 0.9 / 1.0 | 0.1 / 0.1 / 0.1 | 1.0 | 20.4 / 20.3 / 20.9 | 0.6 / 0.6 / 0.6 | 23.0 / 22.8 / 23.9 |

### Session 14

Session: 5.22 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 227 | 4.23 | 81% | 18.6 | 0.9 / 0.9 | 0 | 14.3 |
| prompt rows 1-256 | 27 | 0.81 | 16% | 30.1 | 27.2 / 28.5 | 3,186 | 13.6 |
| 257-896 | 1 | 0.06 | 1% | 55.3 | 28.3 / 28.3 | 428 | 12.0 |
| 897-2,048 | 1 | 0.13 | 2% | 125.6 | 57.4 / 57.4 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.8 / 1.4 / 8.2 | 13.7 / 12.8 / 18.5 | 8.2 / 0.6 / 19.2 | 1.0 | 53.6 / 31.2 / 124.6 | 1.5 / 1.4 / 2.2 | 79.8 / 63.0 / 148.0 |

## nano's step trace: nano_q4t (15 sessions, one per workload)

### Session 0

Session: 15.90 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.49 | 64% | 10.3 | 0.6 / 2.0 | 0 | 3.4 |
| prompt rows 1-256 | 11 | 0.28 | 36% | 25.4 | 23.2 / 28.6 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.8 / 0.8 / 16.3 | 12.1 / 7.2 / 24.4 | 4.8 / 8.0 / 10.0 | 1.0 | 28.6 / 27.2 / 45.5 | 0.8 / 0.8 / 1.0 | 50.1 / 45.2 / 69.3 |

### Session 1

Session: 30.77 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1900 | 15.04 | 97% | 7.9 | 0.5 / 0.7 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.53 | 3% | 22.0 | 18.7 / 19.4 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.7 / 0.7 / 0.7 | 1.8 / 0.9 / 4.7 | 0.1 / 0.1 / 0.1 | 1.0 | 18.9 / 18.9 / 19.5 | 0.5 / 0.5 / 0.6 | 22.0 / 21.1 / 24.8 |

### Session 2

Session: 20.17 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 524 | 4.40 | 90% | 8.4 | 0.5 / 0.7 | 0 | 3.8 |
| prompt rows 1-256 | 20 | 0.49 | 10% | 24.7 | 22.6 / 29.2 | 571 | 2.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.8 / 0.7 / 1.3 | 7.3 / 5.0 / 19.4 | 6.0 / 8.2 / 8.4 | 1.0 | 25.9 / 23.7 / 29.3 | 0.7 / 0.7 / 0.9 | 40.7 / 38.3 / 51.8 |

### Session 3

Session: 20.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 354 | 4.52 | 80% | 12.8 | 0.7 / 1.0 | 0 | 13.0 |
| prompt rows 1-256 | 39 | 1.08 | 19% | 27.6 | 26.9 / 28.0 | 1,131 | 14.2 |
| 257-896 | 1 | 0.05 | 1% | 52.1 | 27.9 / 27.9 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.2 / 0.8 / 7.7 | 11.0 / 9.6 / 17.2 | 7.5 / 12.6 / 14.3 | 1.0 | 32.6 / 27.3 / 51.3 | 1.2 / 1.1 / 1.9 | 54.5 / 52.3 / 72.6 |

### Session 4

Session: 29.19 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 668 | 11.38 | 81% | 17.0 | 0.9 / 2.3 | 0 | 54.9 |
| prompt rows 1-256 | 91 | 2.35 | 17% | 25.9 | 26.5 / 28.0 | 3,549 | 60.6 |
| 257-896 | 2 | 0.12 | 1% | 59.3 | 28.7 / 28.7 | 957 | 26.5 |
| 897-2,048 | 1 | 0.16 | 1% | 162.4 | 57.0 / 57.0 | 1,371 | 6.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 10.1 / 1.7 / 29.7 | 16.9 / 15.4 / 29.5 | 6.9 / 1.0 / 25.2 | 1.0 | 68.6 / 34.7 / 159.9 | 3.6 / 2.3 / 8.2 | 106.1 / 73.9 / 223.4 |

### Session 5

Session: 18.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 375 | 3.06 | 85% | 8.2 | 0.6 / 0.8 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.53 | 15% | 21.9 | 19.6 / 20.1 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.2 / 1.2 / 1.4 | 3.7 / 3.9 / 4.2 | 0.7 / 0.6 / 0.7 | 1.0 | 20.1 / 19.7 / 22.7 | 0.5 / 0.5 / 0.6 | 26.2 / 26.1 / 28.6 |
| miss | 9 | 1.1 / 1.0 / 1.9 | 3.0 / 3.7 / 4.7 | 0.1 / 0.1 / 0.1 | 1.0 | 21.6 / 19.9 / 29.4 | 0.6 / 0.5 / 0.7 | 26.4 / 25.6 / 32.8 |

### Session 6

Session: 17.21 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 115 | 1.55 | 75% | 13.4 | 0.7 / 0.8 | 0 | 3.5 |
| prompt rows 1-256 | 13 | 0.34 | 16% | 26.0 | 23.7 / 27.2 | 1,866 | 2.3 |
| 257-896 | 4 | 0.17 | 8% | 42.0 | 28.0 / 28.1 | 1,351 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.8 / 2.5 / 2.8 | 10.2 / 8.0 / 24.8 | 4.3 / 1.1 / 14.5 | 1.0 | 28.6 / 27.4 / 35.5 | 0.8 / 0.9 / 1.0 | 45.7 / 51.4 / 64.7 |
| miss | 20 | 1.3 / 1.2 / 2.2 | 10.6 / 8.2 / 24.1 | 8.2 / 13.3 / 13.5 | 1.0 | 34.7 / 35.5 / 51.7 | 0.8 / 0.8 / 1.2 | 55.6 / 51.9 / 69.1 |

### Session 7

Session: 19.46 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 82 | 2.70 | 64% | 32.9 | 1.1 / 1.3 | 0 | 13.4 |
| prompt rows 1-256 | 13 | 0.46 | 11% | 35.6 | 27.2 / 28.1 | 2,003 | 13.5 |
| 257-896 | 15 | 0.80 | 19% | 53.4 | 27.7 / 29.3 | 6,241 | 12.9 |
| 897-2,048 | 2 | 0.26 | 6% | 129.0 | 52.6 / 52.6 | 2,509 | 6.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.3 / 1.9 / 8.9 | 20.9 / 21.2 / 29.9 | 15.5 / 0.5 / 35.3 | 1.0 | 78.7 / 52.4 / 149.8 | 1.4 / 1.5 / 1.9 | 119.9 / 110.0 / 173.7 |

### Session 8

Session: 22.70 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 90 | 4.01 | 55% | 44.5 | 1.6 / 1.9 | 0 | 45.6 |
| prompt rows 1-256 | 34 | 2.01 | 28% | 59.2 | 26.4 / 31.3 | 1,932 | 57.3 |
| 257-896 | 11 | 0.88 | 12% | 80.0 | 30.7 / 34.7 | 5,214 | 51.8 |
| 897-2,048 | 3 | 0.37 | 5% | 123.9 | 52.5 / 64.8 | 3,686 | 55.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 19.6 / 20.2 / 46.2 | 23.7 / 24.1 / 35.2 | 12.1 / 11.9 / 15.2 | 1.0 | 55.8 / 54.6 / 67.7 | 3.3 / 3.5 / 4.6 | 114.6 / 116.2 / 142.4 |
| miss | 52 | 4.2 / 2.7 / 7.0 | 36.5 / 30.2 / 62.9 | 38.0 / 53.1 / 54.9 | 1.0 | 99.0 / 91.4 / 131.7 | 3.4 / 2.8 / 5.1 | 181.1 / 165.9 / 241.3 |

### Session 9

Session: 22.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.23 | 93% | 8.0 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.56 | 7% | 23.5 | 19.8 / 20.0 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.1 | 1.7 / 0.9 / 4.2 | 0.1 / 0.1 / 0.1 | 1.0 | 20.0 / 20.0 / 20.2 | 0.5 / 0.5 / 0.6 | 23.2 / 22.7 / 25.6 |

### Session 10

Session: 20.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 211 | 3.69 | 78% | 17.5 | 0.8 / 0.9 | 0 | 14.3 |
| prompt rows 1-256 | 26 | 0.76 | 16% | 29.1 | 26.8 / 28.3 | 2,435 | 13.7 |
| 257-896 | 4 | 0.16 | 3% | 40.2 | 28.1 / 29.3 | 1,157 | 12.5 |
| 897-2,048 | 1 | 0.12 | 3% | 120.3 | 35.3 / 35.3 | 953 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.3 / 8.1 | 13.0 / 11.1 / 22.0 | 8.1 / 0.6 / 17.7 | 1.0 | 51.8 / 30.5 / 119.4 | 1.5 / 1.4 / 2.2 | 77.0 / 60.7 / 142.1 |

### Session 11

Session: 28.14 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1207 | 9.70 | 76% | 8.0 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.04 | 0% | 20.3 | 20.0 / 20.0 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 61.2 | 22.6 / 26.4 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.80 | 22% | 116.5 | 57.2 / 58.6 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 6.9 / 6.6 / 9.3 | 1.2 / 1.2 / 1.3 | 0.8 / 0.8 / 0.8 | 1.2 | 123.4 / 107.9 / 172.2 | 0.7 / 0.8 / 0.8 | 133.0 / 117.5 / 183.5 |
| miss | 6 | 6.7 / 6.6 / 7.8 | 1.2 / 1.2 / 1.4 | 0.2 / 0.2 / 0.2 | 1.2 | 118.3 / 121.9 / 144.4 | 0.8 / 0.8 / 0.9 | 127.2 / 131.0 / 154.3 |

### Session 12

Session: 25.35 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 216 | 2.84 | 28% | 13.2 | 0.8 / 0.9 | 0 | 14.2 |
| prompt rows 1-256 | 1 | 0.04 | 0% | 42.1 | 28.0 / 28.0 | 231 | 15.0 |
| 257-896 | 7 | 0.58 | 6% | 82.3 | 32.1 / 34.4 | 4,572 | 14.7 |
| 897-2,048 | 54 | 6.76 | 66% | 125.2 | 63.5 / 67.6 | 75,363 | 12.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 15.7 / 6.9 / 49.1 | 57.8 / 53.8 / 123.9 | 165.4 / 13.8 / 762.2 | 1.6 | 192.1 / 220.7 / 260.6 | 1.4 / 1.4 / 1.9 | 432.5 / 274.5 / 1168.9 |
| miss | 20 | 19.6 / 7.4 / 82.0 | 47.9 / 14.5 / 121.1 | 225.9 / 14.2 / 1403.7 | 1.4 | 179.8 / 130.4 / 261.2 | 1.3 / 1.3 / 1.5 | 474.5 / 257.7 / 1818.2 |

### Session 13

Session: 23.27 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.42 | 93% | 8.1 | 0.5 / 0.7 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.60 | 7% | 25.0 | 19.8 / 20.4 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 1.0 / 0.9 / 1.2 | 0.9 / 0.8 / 1.0 | 0.1 / 0.1 / 0.1 | 1.0 | 20.2 / 20.1 / 20.6 | 0.5 / 0.5 / 0.6 | 22.6 / 22.5 / 23.2 |

### Session 14

Session: 5.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 235 | 4.13 | 82% | 17.6 | 0.9 / 1.3 | 0 | 14.5 |
| prompt rows 1-256 | 27 | 0.71 | 14% | 26.4 | 24.0 / 26.0 | 3,299 | 13.3 |
| 257-896 | 1 | 0.04 | 1% | 43.4 | 28.1 / 28.1 | 315 | 12.0 |
| 897-2,048 | 1 | 0.13 | 2% | 125.1 | 54.5 / 54.5 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.5 / 1.4 / 12.3 | 13.0 / 11.5 / 19.2 | 6.7 / 0.8 / 17.9 | 1.0 | 55.8 / 42.0 / 123.8 | 1.6 / 1.2 / 3.0 | 80.6 / 62.1 / 155.1 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4t | 350.1 | - | 0.07 | 2.75 | 22.9 | 2.89 | 1894 | Q16:863 Q10:1037 |
| alpaca_c1 | nano_q4t0 | 348.9 | - | 0.06 | 2.75 | 23.0 | 2.89 | 1897 | Q16:1022 Q10:881 |
| alpaca_c16 | nano_q4t | 2243.3 | - | 0.06 | 6.19 | 55.2 | 2.55 | 4913 | Q10:6 Q6:87 Q4:3198 Q3:1651 Q2:13 Q1:185 |
| alpaca_c16 | nano_q4t0 | 2154.4 | - | 0.06 | 6.47 | 56.9 | 2.50 | 5003 | Q10:1 Q6:84 Q4:2430 Q3:2526 Q2:1 Q1:203 |
| alpaca_c4 | nano_q4t | 1061.8 | - | 0.06 | 3.41 | 40.0 | 2.61 | 1984 | Q10:30 Q6:94 Q4:1875 Q3:1 Q1:37 |
| alpaca_c4 | nano_q4t0 | 1014.1 | - | 0.06 | 3.62 | 41.8 | 2.58 | 1993 | Q16:1 Q10:35 Q6:31 Q4:1942 Q3:1 Q1:56 |
| alpaca_c64 | nano_q4t | 3849.7 | - | 14.13 | 15.24 | 83.0 | 1.84 | 13890 | Q16:5 Q10:3 Q6:1 Q4:617 Q3:692 Q2:12624 Q1:28286 |
| alpaca_c64 | nano_q4t0 | 3746.1 | - | 14.19 | 15.90 | 68.2 | 1.86 | 18339 | Q10:3 Q4:43 Q3:2871 Q2:15473 Q1:19810 |
| gsm8k_c1 | nano_q4t | 733.8 | - | 0.05 | 1.25 | 24.4 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q4t0 | 730.2 | - | 0.05 | 1.26 | 25.7 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q4t | 3243.7 | - | 0.05 | 4.37 | 64.7 | 4.60 | 3355 | Q16:18 Q10:52 Q6:3195 Q4:28 Q3:101 Q2:1 Q1:27 |
| gsm8k_c16 | nano_q4t0 | 3059.2 | - | 0.05 | 4.61 | 67.1 | 4.63 | 3328 | Q16:25 Q10:48 Q6:3135 Q4:81 Q3:72 Q1:31 |
| gsm8k_think_c1 | nano_q4t | 765.7 | - | 0.05 | 1.21 | 24.3 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q4t0 | 765.1 | - | 0.05 | 1.22 | 24.5 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q4t | 3262.3 | - | 0.06 | 4.22 | 65.7 | 4.74 | 3395 | Q16:33 Q10:80 Q6:3301 Q4:13 Q2:12 Q1:348 |
| gsm8k_think_c16 | nano_q4t0 | 3128.8 | - | 0.05 | 4.44 | 67.1 | 4.62 | 3552 | Q16:26 Q10:63 Q6:3383 Q4:54 Q3:39 Q2:24 Q1:39 |
| humaneval_c1 | nano_q4t | 1103.2 | - | 0.05 | 0.66 | 27.8 | 11.31 | 354 | Q16:375 |
| humaneval_c1 | nano_q4t0 | 1099.8 | - | 0.05 | 0.66 | 28.4 | 11.26 | 356 | Q16:372 Q10:5 |
| humaneval_c16 | nano_q4t | 3114.5 | - | 0.05 | 4.03 | 118.1 | 9.81 | 1351 | Q16:1096 Q6:207 Q4:38 Q3:24 Q2:24 Q1:88 |
| humaneval_c16 | nano_q4t0 | 3104.7 | - | 0.05 | 4.05 | 127.3 | 9.63 | 1400 | Q16:1120 Q6:148 Q4:14 Q3:63 Q2:97 Q1:29 |
| humaneval_c4 | nano_q4t | 2052.2 | - | 0.09 | 1.31 | 52.8 | 10.62 | 399 | Q16:408 Q6:12 Q1:26 |
| humaneval_c4 | nano_q4t0 | 2063.6 | - | 0.09 | 1.34 | 55.6 | 10.76 | 393 | Q16:402 Q6:4 Q4:3 Q2:3 Q1:30 |
| humaneval_c64 | nano_q4t | 4598.2 | - | 0.05 | 11.62 | 171.2 | 5.49 | 6016 | Q16:39 Q10:448 Q6:5142 Q4:411 Q2:51 Q1:701 |
| humaneval_c64 | nano_q4t0 | 4490.4 | - | 0.05 | 11.79 | 167.4 | 5.45 | 6112 | Q16:157 Q10:64 Q6:5388 Q4:503 Q2:72 Q1:583 |
| long_c1 | nano_q4t | 236.8 | - | 0.06 | 3.23 | 118.8 | 2.57 | 1179 | Q16:1203 Q1:4 |
| long_c1 | nano_q4t0 | 236.7 | - | 0.06 | 3.21 | 119.2 | 2.58 | 1178 | Q16:1202 Q1:4 |
| long_c16 | nano_q4t | 756.4 | - | 0.13 | 18.33 | 268.5 | 2.11 | 3560 | Q16:3 Q6:12 Q4:63 Q3:3429 Q2:94 Q1:238 |
| long_c16 | nano_q4t0 | 741.9 | - | 0.10 | 18.10 | 290.1 | 2.10 | 3563 | Q16:3 Q6:15 Q4:81 Q3:3309 Q2:201 Q1:226 |
| warmup | nano_q4t | 644.1 | 1.10x | 0.06 | 3.54 | 47.2 | - | - | - |
| warmup | nano_q4t0 | 586.3 | - | 0.08 | 3.76 | 44.7 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4t0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4t0_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4t0_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4t0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4t0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4t0_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4t0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4t0_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4t0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q4t0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4t0_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4t0_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4t0_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4t0_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4t0_spec | 179669 | 17360 | 9.7% | 193 | 908 | 732 | 176 / 176 |
| nano_q4t_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4t_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4t_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4t_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4t_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4t_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4t_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4t_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4t_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q4t_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4t_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4t_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4t_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4t_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4t_spec | 179669 | 17360 | 9.7% | 193 | 908 | 732 | 176 / 176 |

## What each server logged

### nano_q4t0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 109.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 51.5 s
```

### nano_q4t

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 13.4 s
```

