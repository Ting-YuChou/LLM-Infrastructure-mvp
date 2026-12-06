# Run q4o-20261126-035155-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 62 |
| install_venv | 0 | 101 |
| download_w4a | 0 | 106 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 15 |
| tests | 0 | 17 |
| serve | 0 | 1703 |
| environment | 0 | 5 |

## Tests on the GPU

```text
15 passed in 14.03s
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4o0 | warmup | True | 502.3 | 61.59 | 169.76 | 0.05 | 41.94 | 4.17 | 222.41 |
| nano_q4o0 | fewshot_c16 | True | 2005.4 | 84.55 | 534.41 | 0.05 | 44.83 | 6.14 | 804.08 |
| nano_q4o0 | fewshot_c64 | True | 3317.6 | 153.24 | 649.39 | 0.05 | 90.29 | 16.66 | 2091.00 |
| nano_q4o0 | docqa_c16 | True | 1145.9 | 116.57 | 3894.16 | 0.07 | 132.08 | 8.02 | 1994.50 |
| nano_q4o0 | docqa_c64 | True | 2146.1 | 129.84 | 10037.79 | 15.56 | 141.13 | 18.76 | 4850.69 |
| nano_q4o0 | warmup | True | 582.1 | 61.46 | 87.75 | 0.06 | 43.19 | 4.00 | 182.86 |
| nano_q4o0 | alpaca_c16 | True | 1953.9 | 71.70 | 103.48 | 0.11 | 42.94 | 7.19 | 1643.25 |
| nano_q4o0 | alpaca_c64 | True | 3578.7 | 95.61 | 290.09 | 14.13 | 47.63 | 16.50 | 4253.87 |
| nano_q4o0 | humaneval_c16 | True | 2857.1 | 93.45 | 249.39 | 0.05 | 50.49 | 4.76 | 1031.45 |
| nano_q4o0 | humaneval_c64 | True | 4335.4 | 219.33 | 626.71 | 0.05 | 119.01 | 12.21 | 2705.03 |
| nano_q4o0 | gsm8k_c16 | True | 2911.1 | 80.13 | 174.86 | 0.05 | 42.03 | 4.75 | 1275.53 |
| nano_q4o0 | long_c16 | True | 746.8 | 280.16 | 1844.28 | 0.07 | 130.61 | 17.84 | 2508.01 |
| nano_q4o0 | gsm8k_think_c16 | True | 2913.7 | 79.74 | 175.21 | 0.05 | 40.80 | 4.73 | 1299.12 |
| nano_q4o | warmup | True | 555.2 | 57.13 | 89.73 | 0.05 | 40.89 | 4.01 | 193.13 |
| nano_q4o | fewshot_c16 | True | 2098.9 | 83.00 | 503.95 | 0.06 | 43.84 | 5.72 | 789.80 |
| nano_q4o | fewshot_c64 | True | 3320.9 | 148.91 | 746.71 | 0.05 | 95.39 | 16.49 | 2050.69 |
| nano_q4o | docqa_c16 | True | 1148.6 | 113.28 | 3945.47 | 0.06 | 131.39 | 8.20 | 1969.16 |
| nano_q4o | docqa_c64 | True | 2154.0 | 145.35 | 9932.79 | 15.59 | 140.71 | 18.41 | 4736.67 |
| nano_q4o | warmup | True | 506.7 | 59.33 | 82.93 | 0.06 | 41.47 | 4.83 | 201.54 |
| nano_q4o | alpaca_c16 | True | 1997.1 | 69.86 | 102.59 | 0.06 | 41.44 | 6.94 | 1628.21 |
| nano_q4o | alpaca_c64 | True | 3565.8 | 94.01 | 300.81 | 14.20 | 45.11 | 16.54 | 4270.20 |
| nano_q4o | humaneval_c16 | True | 2872.2 | 88.78 | 233.82 | 0.05 | 44.91 | 4.79 | 1067.45 |
| nano_q4o | humaneval_c64 | True | 4332.5 | 199.55 | 669.87 | 0.05 | 119.58 | 12.25 | 2772.21 |
| nano_q4o | gsm8k_c16 | True | 2875.0 | 79.12 | 173.11 | 0.05 | 41.95 | 4.84 | 1280.62 |
| nano_q4o | long_c16 | True | 745.2 | 274.19 | 1814.99 | 7.64 | 146.64 | 18.04 | 2461.76 |
| nano_q4o | gsm8k_think_c16 | True | 2866.4 | 92.42 | 174.53 | 0.05 | 36.08 | 4.87 | 1334.26 |
| nano_q4o4 | warmup | True | 553.0 | 56.60 | 89.99 | 0.06 | 41.35 | 4.02 | 193.88 |
| nano_q4o4 | fewshot_c16 | True | 2071.1 | 83.38 | 506.70 | 0.05 | 43.47 | 5.88 | 791.87 |
| nano_q4o4 | fewshot_c64 | True | 3332.0 | 158.65 | 793.67 | 0.05 | 98.59 | 16.40 | 2103.99 |
| nano_q4o4 | docqa_c16 | True | 1154.8 | 107.74 | 3862.75 | 0.07 | 131.58 | 7.88 | 1940.49 |
| nano_q4o4 | docqa_c64 | True | 2135.0 | 136.68 | 10080.18 | 16.59 | 141.60 | 18.53 | 4841.07 |

## nano's step trace: nano_q4o0 (13 sessions, one per workload)

### Session 0

Session: 16.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.52 | 54% | 10.8 | 0.5 / 1.9 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.43 | 46% | 39.5 | 36.0 / 43.9 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.6 / 0.7 / 57.9 | 21.4 / 9.1 / 56.8 | 4.7 / 0.3 / 10.4 | 1.0 | 40.9 / 36.3 / 49.8 | 1.7 / 0.7 / 4.1 | 80.4 / 59.4 / 163.0 |

### Session 1

Session: 20.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 113 | 2.11 | 52% | 18.7 | 0.8 / 0.9 | 0 | 12.3 |
| prompt rows 1-256 | 33 | 1.42 | 35% | 43.2 | 39.9 / 41.2 | 3,111 | 14.1 |
| 257-896 | 1 | 0.06 | 2% | 64.8 | 39.9 / 39.9 | 452 | 9.0 |
| 897-2,048 | 3 | 0.45 | 11% | 149.7 | 67.4 / 77.1 | 4,606 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 19.3 / 7.3 / 62.3 | 36.3 / 20.6 / 107.8 | 58.3 / 21.0 / 164.6 | 1.0 | 58.7 / 40.5 / 133.5 | 1.6 / 1.4 / 2.2 | 174.1 / 81.2 / 519.6 |
| miss | 1 | 10.1 / 10.1 / 10.1 | 1.2 / 1.2 / 1.2 | 0.1 / 0.1 / 0.1 | 2.0 | 306.8 / 306.8 / 306.8 | 1.0 / 1.0 / 1.0 | 319.2 / 319.2 / 319.2 |

### Session 2

Session: 25.63 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 103 | 4.05 | 40% | 39.4 | 1.5 / 2.0 | 0 | 38.1 |
| prompt rows 1-256 | 59 | 3.73 | 37% | 63.2 | 42.5 / 44.8 | 6,702 | 59.6 |
| 257-896 | 21 | 1.81 | 18% | 86.0 | 46.7 / 48.3 | 7,647 | 52.1 |
| 897-2,048 | 3 | 0.43 | 4% | 142.8 | 63.4 / 69.0 | 3,578 | 28.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 61.2 / 15.0 / 237.9 | 40.6 / 33.6 / 73.8 | 19.4 / 6.5 / 65.3 | 1.0 | 79.7 / 77.7 / 120.7 | 5.5 / 3.8 / 5.5 | 206.5 / 142.2 / 458.5 |

### Session 3

Session: 28.03 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 255 | 4.99 | 45% | 19.6 | 0.8 / 1.3 | 0 | 14.4 |
| prompt rows 1-256 | 24 | 1.04 | 9% | 43.2 | 40.4 / 42.6 | 1,341 | 14.4 |
| 257-896 | 4 | 0.31 | 3% | 78.1 | 47.4 / 50.2 | 2,292 | 14.2 |
| 897-2,048 | 36 | 4.71 | 43% | 130.9 | 71.7 / 79.0 | 54,319 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 13.1 / 11.6 / 21.8 | 19.8 / 7.6 / 63.5 | 14.4 / 18.1 / 25.7 | 1.1 | 76.0 / 40.9 / 180.0 | 1.3 / 1.2 / 2.1 | 124.6 / 88.0 / 237.5 |
| miss | 16 | 92.7 / 96.9 / 161.4 | 78.2 / 84.5 / 143.8 | 1662.4 / 1802.8 / 3205.0 | 2.9 | 384.1 / 389.7 / 449.4 | 1.1 / 1.1 / 1.4 | 2218.4 / 2342.7 / 3785.6 |

### Session 4

Session: 41.81 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 10.68 | 40% | 28.3 | 1.8 / 2.9 | 0 | 58.1 |
| prompt rows 1-256 | 101 | 5.90 | 22% | 58.4 | 45.3 / 50.7 | 5,626 | 60.6 |
| 257-896 | 1 | 0.09 | 0% | 93.3 | 44.5 / 44.5 | 578 | 63.0 |
| 897-2,048 | 76 | 10.00 | 37% | 131.6 | 74.3 / 112.4 | 114,524 | 20.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 96.6 / 21.2 / 466.7 | 29.7 / 25.1 / 50.8 | 1201.5 / 5.4 / 8001.8 | 1.1 | 73.1 / 54.9 / 140.2 | 4.0 / 3.5 / 7.0 | 1405.0 / 113.4 / 8816.0 |
| miss | 32 | 172.8 / 175.0 / 305.0 | 72.4 / 78.6 / 118.2 | 3563.6 / 3550.6 / 6511.0 | 3.0 | 442.4 / 424.0 / 527.1 | 1.3 / 1.1 / 1.6 | 4252.5 / 4333.5 / 7445.6 |

### Session 5

Session: 15.71 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 54 | 0.49 | 56% | 9.0 | 0.6 / 0.9 | 0 | 3.4 |
| prompt rows 1-256 | 10 | 0.38 | 44% | 38.4 | 37.2 / 44.2 | 421 | 1.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 0.9 / 0.7 / 1.6 | 13.7 / 5.9 / 33.6 | 3.5 / 0.2 / 9.1 | 1.0 | 43.1 / 42.5 / 72.5 | 0.8 / 0.7 / 1.1 | 61.9 / 60.4 / 79.8 |

### Session 6

Session: 21.53 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 366 | 4.87 | 75% | 13.3 | 0.6 / 0.8 | 0 | 12.8 |
| prompt rows 1-256 | 39 | 1.57 | 24% | 40.3 | 40.3 / 42.2 | 1,131 | 14.2 |
| 257-896 | 1 | 0.06 | 1% | 56.2 | 45.4 / 45.4 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.2 / 0.7 / 7.9 | 14.4 / 10.0 / 30.9 | 7.6 / 13.0 / 15.3 | 1.0 | 45.5 / 41.2 / 55.2 | 1.2 / 1.1 / 2.1 | 71.0 / 67.8 / 86.6 |

### Session 7

Session: 30.32 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 597 | 11.01 | 73% | 18.4 | 0.8 / 2.1 | 0 | 56.9 |
| prompt rows 1-256 | 95 | 3.73 | 25% | 39.3 | 40.1 / 41.9 | 3,775 | 60.9 |
| 257-896 | 3 | 0.21 | 1% | 68.4 | 45.4 / 61.1 | 963 | 29.7 |
| 897-2,048 | 1 | 0.14 | 1% | 141.0 | 67.7 / 67.7 | 1,139 | 15.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 10.2 / 1.8 / 39.4 | 25.6 / 24.7 / 49.0 | 7.4 / 1.2 / 26.0 | 1.0 | 65.8 / 42.3 / 138.6 | 2.8 / 2.2 / 5.1 | 111.9 / 89.2 / 233.5 |

### Session 8

Session: 19.60 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 148 | 2.76 | 60% | 18.6 | 0.7 / 1.0 | 0 | 13.9 |
| prompt rows 1-256 | 21 | 0.87 | 19% | 41.5 | 40.2 / 42.6 | 3,277 | 13.8 |
| 257-896 | 13 | 0.72 | 16% | 55.7 | 41.9 / 44.1 | 4,886 | 14.0 |
| 897-2,048 | 2 | 0.26 | 6% | 129.3 | 73.0 / 73.0 | 2,590 | 5.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.1 / 1.7 / 7.5 | 19.0 / 13.2 / 34.9 | 13.5 / 0.8 / 19.5 | 1.0 | 75.4 / 52.2 / 153.3 | 1.6 / 1.5 / 2.0 | 112.5 / 89.5 / 188.8 |

### Session 9

Session: 22.78 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 91 | 3.96 | 51% | 43.6 | 1.5 / 1.8 | 0 | 43.6 |
| prompt rows 1-256 | 30 | 1.77 | 23% | 58.9 | 37.5 / 45.2 | 2,388 | 58.6 |
| 257-896 | 12 | 1.33 | 17% | 110.5 | 46.9 / 48.2 | 7,165 | 59.8 |
| 897-2,048 | 5 | 0.66 | 9% | 132.1 | 64.4 / 82.2 | 6,975 | 27.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 73 | 22.0 / 4.0 / 62.2 | 56.4 / 30.9 / 130.5 | 76.6 / 4.3 / 268.8 | 1.0 | 75.5 / 52.7 / 132.2 | 8.6 / 3.8 / 4.8 | 239.2 / 140.0 / 567.8 |
| miss | 91 | 17.1 / 3.7 / 49.4 | 61.3 / 48.9 / 123.8 | 56.8 / 4.4 / 268.6 | 1.0 | 118.4 / 119.8 / 141.2 | 3.5 / 3.8 / 5.1 | 257.0 / 200.8 / 567.7 |

### Session 10

Session: 20.54 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 209 | 3.88 | 73% | 18.6 | 0.7 / 0.9 | 0 | 14.2 |
| prompt rows 1-256 | 29 | 1.19 | 23% | 41.2 | 40.1 / 41.9 | 3,010 | 13.4 |
| 257-896 | 2 | 0.08 | 2% | 41.8 | 42.2 / 42.2 | 554 | 12.5 |
| 897-2,048 | 1 | 0.13 | 2% | 126.8 | 49.9 / 49.9 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.7 / 1.4 / 8.0 | 22.0 / 21.1 / 36.2 | 7.4 / 0.7 / 19.1 | 1.0 | 60.4 / 41.5 / 125.7 | 1.4 / 1.3 / 2.2 | 94.0 / 77.5 / 161.1 |

### Session 11

Session: 25.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 218 | 3.04 | 29% | 14.0 | 0.8 / 1.1 | 0 | 13.7 |
| prompt rows 1-256 | 1 | 0.04 | 0% | 41.9 | 40.8 / 40.8 | 24 | 15.0 |
| 257-896 | 6 | 0.43 | 4% | 71.6 | 46.6 / 49.5 | 3,106 | 14.7 |
| 897-2,048 | 56 | 6.91 | 66% | 123.4 | 76.4 / 79.1 | 77,068 | 12.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 42 | 15.0 / 6.5 / 47.0 | 48.7 / 9.3 / 119.0 | 166.7 / 15.0 / 645.4 | 1.5 | 189.8 / 169.1 / 257.8 | 1.4 / 1.3 / 1.9 | 421.6 / 250.6 / 1165.9 |
| miss | 22 | 18.5 / 9.2 / 60.3 | 68.9 / 90.0 / 139.3 | 248.9 / 15.6 / 1138.0 | 1.5 | 191.7 / 175.4 / 261.2 | 1.3 / 1.3 / 1.7 | 529.4 / 383.2 / 1421.6 |

### Session 12

Session: 5.61 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 226 | 4.14 | 74% | 18.3 | 0.8 / 0.9 | 0 | 14.2 |
| prompt rows 1-256 | 32 | 1.30 | 23% | 40.5 | 39.8 / 40.8 | 3,349 | 13.5 |
| 257-896 | 1 | 0.04 | 1% | 40.1 | 39.0 / 39.0 | 265 | 13.0 |
| 897-2,048 | 1 | 0.13 | 2% | 128.3 | 68.4 / 68.4 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.1 / 7.6 | 21.5 / 19.1 / 35.0 | 6.5 / 0.6 / 19.2 | 1.0 | 61.9 / 40.8 / 127.2 | 1.5 / 1.3 / 2.2 | 94.0 / 76.2 / 161.1 |

## nano's step trace: nano_q4o4 (5 sessions, one per workload)

### Session 0

Session: 15.88 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 57% | 10.7 | 0.5 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.39 | 43% | 35.8 | 34.4 / 40.0 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.2 / 0.5 / 14.0 | 14.3 / 8.9 / 32.4 | 4.7 / 0.3 / 10.4 | 1.0 | 37.7 / 36.8 / 40.9 | 0.6 / 0.6 / 0.9 | 60.4 / 56.1 / 84.5 |

### Session 1

Session: 19.79 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 122 | 2.27 | 57% | 18.6 | 0.8 / 0.9 | 0 | 12.3 |
| prompt rows 1-256 | 28 | 1.19 | 30% | 42.4 | 38.8 / 40.2 | 3,111 | 13.8 |
| 257-896 | 1 | 0.06 | 2% | 64.4 | 39.0 / 39.0 | 452 | 9.0 |
| 897-2,048 | 3 | 0.42 | 11% | 141.6 | 73.6 / 74.0 | 4,606 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 21.5 / 5.5 / 70.1 | 31.6 / 12.8 / 80.1 | 54.2 / 21.0 / 143.8 | 1.0 | 57.8 / 39.5 / 134.9 | 1.4 / 1.4 / 2.0 | 166.6 / 80.3 / 493.3 |
| miss | 1 | 7.3 / 7.3 / 7.3 | 1.4 / 1.4 / 1.4 | 0.1 / 0.1 / 0.1 | 2.0 | 281.7 / 281.7 / 281.7 | 0.9 / 0.9 / 0.9 | 291.4 / 291.4 / 291.4 |

### Session 2

Session: 24.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 136 | 4.59 | 46% | 33.8 | 1.2 / 1.9 | 0 | 34.8 |
| prompt rows 1-256 | 58 | 3.43 | 35% | 59.1 | 41.4 / 43.0 | 6,984 | 58.5 |
| 257-896 | 16 | 1.46 | 15% | 91.1 | 46.4 / 49.9 | 6,585 | 57.0 |
| 897-2,048 | 3 | 0.44 | 4% | 146.3 | 73.1 / 115.5 | 4,358 | 23.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 80.8 / 16.0 / 284.8 | 31.4 / 23.7 / 55.9 | 36.7 / 7.9 / 111.1 | 1.0 | 102.0 / 78.2 / 207.8 | 4.0 / 3.4 / 5.0 | 255.0 / 146.8 / 630.9 |

### Session 3

Session: 27.46 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 253 | 4.84 | 44% | 19.1 | 0.9 / 1.2 | 0 | 14.4 |
| prompt rows 1-256 | 24 | 1.04 | 10% | 43.5 | 39.7 / 43.0 | 1,341 | 14.1 |
| 257-896 | 3 | 0.27 | 3% | 91.2 | 43.9 / 45.2 | 2,113 | 14.7 |
| 897-2,048 | 37 | 4.77 | 44% | 129.1 | 70.6 / 77.9 | 54,498 | 8.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 12.6 / 10.5 / 21.6 | 23.8 / 10.9 / 76.5 | 14.2 / 3.7 / 24.5 | 1.0 | 65.1 / 40.8 / 131.0 | 1.3 / 1.2 / 1.9 | 117.2 / 86.8 / 239.4 |
| miss | 16 | 124.9 / 132.3 / 132.9 | 22.3 / 23.4 / 24.9 | 1633.1 / 1645.3 / 3333.9 | 2.9 | 390.0 / 388.5 / 488.7 | 0.9 / 0.9 / 1.2 | 2171.1 / 2182.7 / 3755.2 |

### Session 4

Session: 26.71 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 445 | 11.03 | 41% | 24.8 | 1.4 / 2.6 | 0 | 58.0 |
| prompt rows 1-256 | 94 | 5.33 | 20% | 56.7 | 42.4 / 45.6 | 5,595 | 60.8 |
| 257-896 | 2 | 0.23 | 1% | 115.2 | 55.1 / 55.1 | 1,287 | 63.0 |
| 897-2,048 | 77 | 10.11 | 38% | 131.4 | 73.6 / 126.3 | 115,638 | 22.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 94.8 / 20.5 / 527.8 | 29.4 / 21.8 / 56.6 | 1148.9 / 5.6 / 7327.3 | 1.1 | 75.5 / 53.7 / 143.3 | 3.6 / 2.9 / 7.1 | 1352.1 / 117.6 / 8023.1 |
| miss | 32 | 496.3 / 528.5 / 529.1 | 27.3 / 22.1 / 25.4 | 3384.3 / 3289.0 / 6448.6 | 2.9 | 434.9 / 446.2 / 507.8 | 2.0 / 1.0 / 1.4 | 4344.7 / 4339.2 / 7471.4 |

## nano's step trace: nano_q4o (13 sessions, one per workload)

### Session 0

Session: 15.76 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 56% | 10.6 | 0.5 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.40 | 44% | 35.9 | 34.8 / 40.2 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.2 / 0.5 / 14.3 | 14.4 / 9.1 / 32.4 | 4.6 / 0.2 / 10.3 | 1.0 | 37.9 / 35.5 / 40.7 | 0.5 / 0.5 / 0.7 | 60.6 / 56.7 / 85.2 |

### Session 1

Session: 19.60 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 119 | 2.21 | 57% | 18.5 | 0.7 / 0.8 | 0 | 12.3 |
| prompt rows 1-256 | 28 | 1.19 | 31% | 42.5 | 39.1 / 41.9 | 3,111 | 13.8 |
| 257-896 | 1 | 0.06 | 2% | 64.0 | 38.7 / 38.7 | 452 | 9.0 |
| 897-2,048 | 3 | 0.42 | 11% | 140.7 | 65.2 / 73.6 | 4,606 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 22.2 / 6.0 / 70.9 | 32.6 / 20.0 / 82.9 | 52.9 / 21.6 / 140.9 | 1.0 | 57.5 / 39.9 / 131.7 | 1.4 / 1.3 / 1.9 | 166.6 / 79.8 / 490.2 |
| miss | 1 | 6.4 / 6.4 / 6.4 | 1.5 / 1.5 / 1.5 | 0.1 / 0.1 / 0.1 | 2.0 | 282.2 / 282.2 / 282.2 | 0.8 / 0.8 / 0.8 | 291.1 / 291.1 / 291.1 |

### Session 2

Session: 25.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 115 | 4.15 | 42% | 36.1 | 1.5 / 2.5 | 0 | 34.3 |
| prompt rows 1-256 | 64 | 3.93 | 39% | 61.5 | 42.4 / 46.8 | 7,176 | 58.8 |
| 257-896 | 17 | 1.43 | 14% | 84.1 | 46.6 / 49.8 | 6,329 | 57.1 |
| 897-2,048 | 3 | 0.46 | 5% | 152.8 | 65.5 / 68.2 | 4,422 | 22.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 66.6 / 19.4 / 206.4 | 30.2 / 29.7 / 50.6 | 40.6 / 6.1 / 114.6 | 1.0 | 90.5 / 74.4 / 154.3 | 3.7 / 3.6 / 5.4 | 231.6 / 138.1 / 525.0 |

### Session 3

Session: 27.55 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 246 | 4.81 | 44% | 19.5 | 0.8 / 0.9 | 0 | 14.5 |
| prompt rows 1-256 | 27 | 1.16 | 11% | 43.1 | 40.4 / 42.4 | 1,458 | 14.4 |
| 257-896 | 5 | 0.43 | 4% | 85.2 | 46.1 / 50.7 | 3,308 | 14.2 |
| 897-2,048 | 36 | 4.62 | 42% | 128.5 | 65.7 / 79.1 | 53,186 | 8.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 12.2 / 9.5 / 18.5 | 19.5 / 9.2 / 50.2 | 11.0 / 4.3 / 23.4 | 1.0 | 62.2 / 41.3 / 123.4 | 1.4 / 1.2 / 2.2 | 106.3 / 81.9 / 182.0 |
| miss | 16 | 129.2 / 137.1 / 137.3 | 20.3 / 21.4 / 23.3 | 1660.2 / 1702.2 / 3328.4 | 2.9 | 385.7 / 393.2 / 445.5 | 1.1 / 1.1 / 1.3 | 2196.5 / 2302.5 / 3884.6 |

### Session 4

Session: 41.17 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 398 | 11.25 | 43% | 28.3 | 1.8 / 2.9 | 0 | 57.4 |
| prompt rows 1-256 | 88 | 5.07 | 19% | 57.6 | 43.5 / 47.5 | 5,626 | 60.5 |
| 257-896 | 2 | 0.14 | 1% | 69.4 | 63.5 / 63.5 | 597 | 31.5 |
| 897-2,048 | 76 | 9.91 | 38% | 130.4 | 74.8 / 127.0 | 114,505 | 21.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 94.7 / 25.3 / 522.7 | 32.1 / 29.9 / 59.9 | 1163.3 / 7.1 / 7415.0 | 1.1 | 76.1 / 53.4 / 143.8 | 3.4 / 2.9 / 5.2 | 1369.6 / 125.1 / 8140.7 |
| miss | 32 | 491.4 / 523.1 / 524.0 | 64.4 / 65.0 / 66.2 | 3292.2 / 3269.9 / 6346.2 | 2.9 | 431.0 / 446.8 / 502.3 | 1.0 / 0.9 / 1.4 | 4280.0 / 4361.1 / 7331.2 |

### Session 5

Session: 15.70 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 51 | 0.55 | 55% | 10.8 | 0.6 / 2.0 | 0 | 3.3 |
| prompt rows 1-256 | 12 | 0.45 | 45% | 37.7 | 35.7 / 41.7 | 421 | 2.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 0.6 / 0.5 / 0.9 | 15.4 / 7.2 / 38.4 | 5.0 / 8.2 / 11.8 | 1.0 | 38.5 / 40.3 / 42.5 | 0.6 / 0.5 / 1.0 | 60.1 / 58.7 / 78.6 |

### Session 6

Session: 21.20 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 358 | 4.81 | 76% | 13.4 | 0.6 / 0.7 | 0 | 13.0 |
| prompt rows 1-256 | 38 | 1.49 | 23% | 39.2 | 39.3 / 41.4 | 1,131 | 14.2 |
| 257-896 | 1 | 0.06 | 1% | 56.7 | 44.7 / 44.7 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 1.3 / 0.6 / 3.8 | 16.0 / 11.7 / 28.6 | 8.4 / 13.1 / 15.3 | 1.0 | 43.0 / 39.6 / 55.6 | 1.1 / 0.9 / 1.8 | 69.8 / 66.9 / 90.2 |

### Session 7

Session: 29.93 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 538 | 11.12 | 73% | 20.7 | 0.9 / 2.0 | 0 | 56.1 |
| prompt rows 1-256 | 95 | 3.74 | 25% | 39.4 | 39.9 / 41.6 | 3,856 | 60.2 |
| 257-896 | 2 | 0.09 | 1% | 46.4 | 44.0 / 44.0 | 557 | 45.5 |
| 897-2,048 | 1 | 0.18 | 1% | 180.8 | 77.4 / 77.4 | 1,464 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 4.8 / 1.1 / 14.6 | 27.2 / 27.7 / 46.6 | 8.2 / 1.3 / 26.0 | 1.0 | 78.0 / 41.4 / 178.5 | 3.3 / 2.0 / 7.8 | 121.4 / 88.0 / 247.5 |

### Session 8

Session: 19.40 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 150 | 2.87 | 62% | 19.2 | 0.7 / 0.8 | 0 | 14.1 |
| prompt rows 1-256 | 21 | 0.85 | 18% | 40.3 | 39.5 / 40.5 | 3,396 | 13.9 |
| 257-896 | 13 | 0.65 | 14% | 50.1 | 39.9 / 41.7 | 4,876 | 13.8 |
| 897-2,048 | 2 | 0.25 | 5% | 125.6 | 68.7 / 68.7 | 2,481 | 6.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.9 / 1.7 / 12.4 | 18.2 / 13.6 / 35.3 | 14.3 / 18.7 / 19.5 | 1.0 | 70.8 / 45.2 / 145.9 | 1.2 / 1.2 / 1.7 | 108.3 / 86.3 / 181.9 |

### Session 9

Session: 22.69 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 94 | 4.04 | 52% | 43.0 | 1.5 / 1.7 | 0 | 42.7 |
| prompt rows 1-256 | 30 | 1.82 | 24% | 60.8 | 36.3 / 45.6 | 2,773 | 56.4 |
| 257-896 | 10 | 0.95 | 12% | 95.5 | 45.6 / 47.6 | 4,432 | 60.4 |
| 897-2,048 | 7 | 0.94 | 12% | 133.6 | 61.7 / 69.6 | 9,163 | 36.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 83 | 17.6 / 3.5 / 34.3 | 30.6 / 30.4 / 34.5 | 113.0 / 4.8 / 428.9 | 1.0 | 84.3 / 57.0 / 156.0 | 6.5 / 3.0 / 4.4 | 252.1 / 163.2 / 615.5 |
| miss | 81 | 13.0 / 4.4 / 33.9 | 38.8 / 32.0 / 57.3 | 99.8 / 18.3 / 294.4 | 1.0 | 112.7 / 122.2 / 128.6 | 3.5 / 3.8 / 4.8 | 267.7 / 197.2 / 615.1 |

### Session 10

Session: 20.14 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 211 | 3.92 | 74% | 18.6 | 0.7 / 0.8 | 0 | 13.9 |
| prompt rows 1-256 | 29 | 1.19 | 22% | 40.9 | 40.1 / 41.7 | 2,979 | 13.7 |
| 257-896 | 2 | 0.09 | 2% | 44.1 | 45.6 / 45.6 | 585 | 11.5 |
| 897-2,048 | 1 | 0.13 | 2% | 126.3 | 48.5 / 48.5 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.3 / 1.0 / 6.7 | 19.1 / 13.7 / 35.0 | 8.1 / 0.6 / 19.2 | 1.0 | 60.6 / 41.0 / 125.3 | 1.5 / 1.2 / 2.7 | 91.6 / 75.8 / 159.6 |

### Session 11

Session: 25.17 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 252 | 3.33 | 32% | 13.2 | 0.6 / 0.8 | 0 | 14.3 |
| prompt rows 1-256 | 1 | 0.01 | 0% | 12.3 | 72.4 / 72.4 | 31 | 15.0 |
| 257-896 | 9 | 0.68 | 7% | 76.1 | 45.3 / 82.7 | 5,142 | 14.7 |
| 897-2,048 | 53 | 6.32 | 61% | 119.2 | 73.1 / 110.1 | 75,025 | 12.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 42 | 16.3 / 5.0 / 62.8 | 38.8 / 8.8 / 92.1 | 152.0 / 14.1 / 652.6 | 1.6 | 220.0 / 227.2 / 357.7 | 1.0 / 0.9 / 1.5 | 428.1 / 262.1 / 1170.5 |
| miss | 22 | 24.1 / 8.5 / 63.2 | 50.3 / 69.3 / 93.1 | 207.8 / 14.4 / 1016.4 | 1.5 | 201.0 / 184.3 / 288.0 | 0.9 / 0.9 / 1.2 | 484.2 / 307.2 / 1413.5 |

### Session 12

Session: 5.70 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 241 | 4.44 | 78% | 18.4 | 0.7 / 0.8 | 0 | 14.4 |
| prompt rows 1-256 | 29 | 1.06 | 19% | 36.4 | 36.2 / 39.3 | 3,308 | 13.6 |
| 257-896 | 1 | 0.08 | 1% | 76.6 | 38.9 / 38.9 | 306 | 10.0 |
| 897-2,048 | 1 | 0.13 | 2% | 126.6 | 61.7 / 61.7 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.7 / 1.1 / 8.3 | 19.6 / 13.8 / 31.8 | 6.8 / 0.6 / 19.1 | 1.0 | 69.4 / 72.8 / 125.6 | 1.3 / 1.1 / 2.1 | 99.8 / 89.3 / 161.2 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c16 | nano_q4o | 1997.1 | - | 0.06 | 6.94 | 69.9 | 2.59 | 4798 | Q16:9 Q6:339 Q4:2498 Q3:1992 Q2:1 Q1:339 |
| alpaca_c16 | nano_q4o0 | 1953.9 | - | 0.11 | 7.19 | 71.7 | 2.54 | 4897 | Q16:13 Q10:2 Q6:118 Q4:2784 Q3:2020 Q2:1 Q1:290 |
| alpaca_c64 | nano_q4o | 3565.8 | - | 14.20 | 16.54 | 94.0 | 1.94 | 19288 | Q16:1 Q6:63 Q4:590 Q3:5182 Q2:13538 Q1:16597 |
| alpaca_c64 | nano_q4o0 | 3578.7 | - | 14.13 | 16.50 | 95.6 | 1.99 | 14365 | Q16:4 Q6:28 Q4:750 Q3:4773 Q2:8886 Q1:25417 |
| docqa_c16 | nano_q4o | 1148.6 | - | 0.06 | 8.20 | 113.3 | 3.06 | 4103 | Q16:11 Q10:40 Q6:2341 Q4:1264 Q3:374 Q2:111 Q1:175 |
| docqa_c16 | nano_q4o0 | 1145.9 | - | 0.07 | 8.02 | 116.6 | 3.11 | 3998 | Q16:5 Q10:25 Q6:2561 Q4:1202 Q3:159 Q2:92 Q1:317 |
| docqa_c16 | nano_q4o4 | 1154.8 | - | 0.07 | 7.88 | 107.7 | 3.06 | 4088 | Q16:7 Q10:28 Q6:2271 Q4:1388 Q3:314 Q2:114 Q1:212 |
| docqa_c64 | nano_q4o | 2154.0 | - | 15.59 | 18.41 | 145.3 | 2.66 | 16303 | Q16:8 Q10:2 Q6:77 Q4:12004 Q3:2469 Q2:1803 Q1:13502 |
| docqa_c64 | nano_q4o0 | 2146.1 | - | 15.56 | 18.76 | 129.8 | 2.68 | 16551 | Q10:1 Q6:96 Q4:11445 Q3:3959 Q2:1109 Q1:13045 |
| docqa_c64 | nano_q4o4 | 2135.0 | - | 16.59 | 18.53 | 136.7 | 2.68 | 14136 | Q16:6 Q10:1 Q6:10 Q4:10497 Q3:2224 Q2:1444 Q1:19164 |
| fewshot_c16 | nano_q4o | 2098.9 | - | 0.06 | 5.72 | 83.0 | 4.65 | 1752 | Q16:33 Q10:43 Q6:1596 Q4:84 Q3:24 Q2:12 Q1:64 |
| fewshot_c16 | nano_q4o0 | 2005.4 | - | 0.05 | 6.14 | 84.5 | 4.62 | 1761 | Q16:27 Q10:46 Q6:1587 Q4:98 Q3:39 Q2:1 Q1:65 |
| fewshot_c16 | nano_q4o4 | 2071.1 | - | 0.05 | 5.88 | 83.4 | 4.58 | 1783 | Q16:39 Q10:38 Q6:1546 Q4:155 Q3:49 Q2:1 Q1:65 |
| fewshot_c64 | nano_q4o | 3320.9 | - | 0.05 | 16.49 | 148.9 | 4.03 | 8150 | Q16:34 Q10:91 Q6:3746 Q4:4176 Q2:204 Q1:500 |
| fewshot_c64 | nano_q4o0 | 3317.6 | - | 0.05 | 16.66 | 153.2 | 4.11 | 8007 | Q16:2 Q10:82 Q6:4313 Q4:3548 Q2:152 Q1:532 |
| fewshot_c64 | nano_q4o4 | 3332.0 | - | 0.05 | 16.40 | 158.7 | 3.93 | 8273 | Q16:47 Q10:14 Q6:3087 Q4:5030 Q2:211 Q1:722 |
| gsm8k_c16 | nano_q4o | 2875.0 | - | 0.05 | 4.84 | 79.1 | 4.68 | 3285 | Q16:55 Q10:41 Q6:3081 Q4:79 Q3:52 Q2:12 Q1:27 |
| gsm8k_c16 | nano_q4o0 | 2911.1 | - | 0.05 | 4.75 | 80.1 | 4.65 | 3323 | Q16:30 Q10:48 Q6:3152 Q4:55 Q3:61 Q2:11 Q1:26 |
| gsm8k_think_c16 | nano_q4o | 2866.4 | - | 0.05 | 4.87 | 92.4 | 4.63 | 3476 | Q16:24 Q10:48 Q6:3334 Q4:32 Q3:80 Q1:360 |
| gsm8k_think_c16 | nano_q4o0 | 2913.7 | - | 0.05 | 4.73 | 79.7 | 4.60 | 3559 | Q16:30 Q10:48 Q6:3312 Q4:74 Q3:128 Q2:1 Q1:65 |
| humaneval_c16 | nano_q4o | 2872.2 | - | 0.05 | 4.79 | 88.8 | 5.50 | 2408 | Q16:85 Q10:31 Q6:2207 Q4:80 Q3:32 Q2:13 Q1:151 |
| humaneval_c16 | nano_q4o0 | 2857.1 | - | 0.05 | 4.76 | 93.5 | 5.38 | 2459 | Q16:15 Q10:24 Q6:2357 Q4:48 Q3:32 Q2:24 Q1:45 |
| humaneval_c64 | nano_q4o | 4332.5 | - | 0.05 | 12.25 | 199.6 | 5.33 | 6333 | Q16:33 Q10:63 Q6:5746 Q4:411 Q2:153 Q1:159 |
| humaneval_c64 | nano_q4o0 | 4335.4 | - | 0.05 | 12.21 | 219.3 | 5.38 | 6225 | Q16:30 Q10:56 Q6:5882 Q4:233 Q2:101 Q1:271 |
| long_c16 | nano_q4o | 745.2 | - | 7.64 | 18.04 | 274.2 | 2.12 | 3022 | Q16:2 Q6:113 Q4:359 Q3:2562 Q2:30 Q1:1312 |
| long_c16 | nano_q4o0 | 746.8 | - | 0.07 | 17.84 | 280.2 | 2.14 | 3577 | Q16:13 Q10:16 Q6:101 Q4:371 Q3:2984 Q2:132 Q1:147 |
| warmup | nano_q4o | 555.2 | 1.11x | 0.05 | 4.01 | 57.1 | - | - | - |
| warmup | nano_q4o | 506.7 | 1.01x | 0.06 | 4.83 | 59.3 | - | - | - |
| warmup | nano_q4o0 | 502.3 | - | 0.05 | 4.17 | 61.6 | - | - | - |
| warmup | nano_q4o0 | 582.1 | 1.16x | 0.06 | 4.00 | 61.5 | - | - | - |
| warmup | nano_q4o4 | 553.0 | 1.10x | 0.06 | 4.02 | 56.6 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4o0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4o0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 256 | 176 / 176 |
| nano_q4o0_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4o0_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q4o0_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4o0_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4o0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4o0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4o0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4o0_humaneval_c64 | 26896 | 10368 | 38.5% | 73 | 104 | 104 | 176 / 176 |
| nano_q4o0_long_c16 | 80870 | 672 | 0.8% | 42 | 130 | 130 | 176 / 176 |
| nano_q4o0_spechi | 135491 | 11040 | 8.1% | 115 | 762 | 762 | 176 / 176 |
| nano_q4o0_specpchi | 1659661 | 1454464 | 87.6% | 591 | 825 | 649 | 176 / 176 |
| nano_q4o4_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4o4_docqa_c64 | 768344 | 645824 | 84.1% | 224 | 370 | 370 | 176 / 176 |
| nano_q4o4_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4o4_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4o4_specpchi | 1659661 | 1452672 | 87.5% | 591 | 826 | 650 | 176 / 176 |
| nano_q4o_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4o_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 256 | 176 / 176 |
| nano_q4o_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4o_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q4o_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4o_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4o_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4o_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4o_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4o_humaneval_c64 | 26896 | 10528 | 39.1% | 83 | 104 | 104 | 176 / 176 |
| nano_q4o_long_c16 | 80870 | 672 | 0.8% | 42 | 130 | 130 | 176 / 176 |
| nano_q4o_spechi | 135491 | 11200 | 8.3% | 125 | 762 | 762 | 176 / 176 |
| nano_q4o_specpchi | 1659661 | 1454464 | 87.6% | 591 | 825 | 649 | 176 / 176 |

## What each server logged

### nano_q4o0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 8.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 106.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 50.1 s
```

### nano_q4o4

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.4 s
```

### nano_q4o

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

