# Run q4m-20261126-003644-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 50 |
| download_w4a | 0 | 93 |
| download_bf16 | 0 | 97 |
| install_venv | 0 | 208 |
| nano_deps | 0 | 13 |
| tests | 0 | 43 |
| serve | 0 | 1989 |
| environment | 0 | 5 |

## Tests on the GPU

```text
82 passed in 40.29s
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4m | warmup | True | 461.2 | 64.28 | 170.67 | 0.05 | 51.87 | 4.51 | 239.52 |
| nano_q4m | fewshot_c16 | True | 1997.1 | 105.38 | 518.37 | 0.05 | 64.12 | 6.00 | 847.56 |
| nano_q4m | fewshot_c64 | True | 3278.3 | 237.89 | 709.96 | 0.05 | 163.23 | 16.24 | 2101.05 |
| nano_q4m | docqa_c16 | True | 1141.7 | 130.79 | 4019.78 | 0.10 | 133.98 | 7.76 | 1968.78 |
| nano_q4m | docqa_c64 | True | 2119.1 | 167.27 | 10467.77 | 0.08 | 144.36 | 18.29 | 4779.77 |
| nano_q4m | warmup | True | 538.9 | 79.69 | 93.36 | 0.05 | 46.95 | 4.76 | 222.04 |
| nano_q4m | alpaca_c16 | True | 1955.4 | 75.33 | 103.65 | 0.06 | 57.64 | 7.21 | 1622.39 |
| nano_q4m | alpaca_c64 | True | 3622.6 | 104.07 | 291.13 | 14.02 | 76.36 | 16.46 | 4215.75 |
| nano_q4m | humaneval_c16 | True | 2799.5 | 113.68 | 274.50 | 0.05 | 64.33 | 4.89 | 1123.34 |
| nano_q4m | humaneval_c64 | True | 4366.3 | 240.94 | 717.95 | 0.05 | 137.05 | 11.86 | 2753.64 |
| nano_q4m | gsm8k_c16 | True | 2881.4 | 85.20 | 175.58 | 0.05 | 60.73 | 4.92 | 1283.25 |
| nano_q4m | long_c16 | True | 739.9 | 233.05 | 1897.18 | 0.06 | 144.28 | 18.85 | 2532.48 |
| nano_q4m | gsm8k_think_c16 | True | 2929.9 | 90.79 | 182.51 | 0.05 | 61.32 | 4.69 | 1309.52 |
| nano_q4m1 | warmup | True | 575.4 | 58.74 | 92.21 | 0.06 | 48.99 | 3.46 | 181.17 |
| nano_q4m1 | fewshot_c16 | True | 2035.1 | 101.96 | 497.53 | 0.05 | 62.49 | 5.83 | 822.64 |
| nano_q4m1 | fewshot_c64 | True | 3355.6 | 218.11 | 739.40 | 0.05 | 146.99 | 15.95 | 2038.65 |
| nano_q4m1 | docqa_c16 | True | 1134.3 | 128.53 | 3974.02 | 0.05 | 132.81 | 8.27 | 2005.84 |
| nano_q4m1 | docqa_c64 | True | 2135.9 | 170.66 | 10222.67 | 0.06 | 143.86 | 18.31 | 4744.57 |
| nano_q4m1 | warmup | True | 533.2 | 59.39 | 118.39 | 0.11 | 46.79 | 4.26 | 198.10 |
| nano_q4m1 | alpaca_c16 | True | 1963.6 | 73.10 | 101.60 | 0.05 | 55.27 | 7.07 | 1634.90 |
| nano_q4m1 | alpaca_c64 | True | 3708.0 | 100.73 | 269.20 | 14.00 | 64.80 | 15.94 | 4100.17 |
| nano_q4m1 | humaneval_c16 | True | 2849.7 | 101.50 | 247.52 | 0.05 | 62.60 | 4.78 | 1100.50 |
| nano_q4m1 | humaneval_c64 | True | 4348.0 | 242.15 | 706.83 | 0.05 | 140.65 | 12.11 | 2732.38 |
| nano_q4m1 | gsm8k_c16 | True | 2932.2 | 84.87 | 174.47 | 0.05 | 59.51 | 4.72 | 1259.14 |
| nano_q4m1 | long_c16 | True | 748.9 | 267.83 | 1871.27 | 0.06 | 142.10 | 18.13 | 2516.72 |
| nano_q4m1 | gsm8k_think_c16 | True | 2989.7 | 89.08 | 174.29 | 0.06 | 59.18 | 4.50 | 1282.00 |
| nano_q4m4 | warmup | True | 555.6 | 57.41 | 91.90 | 0.05 | 49.12 | 4.03 | 192.64 |
| nano_q4m4 | fewshot_c16 | True | 1908.2 | 106.50 | 525.35 | 0.05 | 65.36 | 6.33 | 877.29 |
| nano_q4m4 | fewshot_c64 | True | 3351.6 | 205.79 | 669.37 | 0.05 | 135.93 | 16.19 | 2036.19 |
| nano_q4m4 | docqa_c16 | True | 1131.5 | 118.58 | 3876.93 | 0.05 | 130.89 | 8.18 | 2014.69 |
| nano_q4m4 | docqa_c64 | True | 2136.5 | 166.25 | 10137.09 | 14.84 | 145.45 | 18.48 | 4759.07 |
| nano_q4m4 | warmup | True | 522.0 | 68.70 | 120.78 | 0.05 | 49.03 | 4.37 | 216.10 |
| nano_q4m4 | alpaca_c16 | True | 1966.6 | 74.76 | 103.45 | 0.06 | 56.71 | 7.15 | 1646.00 |
| nano_q4m4 | alpaca_c64 | True | 3553.9 | 113.59 | 284.68 | 14.02 | 75.62 | 16.56 | 4240.84 |
| nano_q4m4 | humaneval_c16 | True | 2848.5 | 99.68 | 243.50 | 0.05 | 64.32 | 4.82 | 1056.68 |
| nano_q4m4 | humaneval_c64 | True | 4348.8 | 221.52 | 655.10 | 0.05 | 139.95 | 12.25 | 2764.19 |
| nano_q4m4 | gsm8k_c16 | True | 2886.9 | 86.02 | 172.80 | 0.05 | 60.37 | 4.87 | 1302.39 |
| nano_q4m4 | long_c16 | True | 747.8 | 267.90 | 1843.06 | 0.13 | 140.32 | 17.92 | 2519.91 |
| nano_q4m4 | gsm8k_think_c16 | True | 2914.3 | 85.78 | 177.32 | 0.05 | 60.06 | 4.71 | 1314.28 |
| nano_q4mp | warmup | True | 501.9 | 64.14 | 89.95 | 5.83 | 6.84 | 5.83 | 244.11 |
| nano_q4mp | fewshot_c16 | True | 1319.1 | 80.97 | 666.00 | 7.39 | 37.87 | 9.72 | 1268.85 |
| nano_q4mp | fewshot_c64 | True | 2724.8 | 103.98 | 665.20 | 15.38 | 45.09 | 20.91 | 2495.20 |
| nano_q4mp | docqa_c16 | True | 1026.5 | 96.91 | 3684.38 | 8.15 | 120.38 | 9.78 | 2466.69 |
| nano_q4mp | docqa_c64 | True | 2110.2 | 119.83 | 9495.37 | 17.08 | 130.28 | 19.53 | 5084.58 |

## nano's step trace: nano_q4m1 (13 sessions, one per workload)

### Session 0

Session: 0.87 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 49 | 0.50 | 58% | 10.3 | 0.6 / 1.9 | 0 | 3.1 |
| prompt rows 1-256 | 10 | 0.36 | 42% | 36.4 | 36.3 / 40.8 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.7 / 1.0 / 15.0 | 11.8 / 7.2 / 32.1 | 6.6 / 8.0 / 10.0 | 1.0 | 36.9 / 36.7 / 40.9 | 2.2 / 2.5 / 3.0 | 61.1 / 57.2 / 86.9 |

### Session 1

Session: 3.98 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 109 | 2.02 | 51% | 18.5 | 0.7 / 0.8 | 0 | 12.1 |
| prompt rows 1-256 | 36 | 1.43 | 36% | 39.8 | 37.6 / 38.6 | 2,819 | 13.9 |
| 257-896 | 2 | 0.11 | 3% | 57.1 | 39.4 / 39.4 | 744 | 9.0 |
| 897-2,048 | 3 | 0.41 | 10% | 137.8 | 63.9 / 73.0 | 4,606 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 20.1 / 7.5 / 60.9 | 43.9 / 40.0 / 103.1 | 51.1 / 20.7 / 136.1 | 1.0 | 56.3 / 38.0 / 131.2 | 7.3 / 4.7 / 9.7 | 178.7 / 99.3 / 483.7 |
| miss | 1 | 9.9 / 9.9 / 9.9 | 1.0 / 1.0 / 1.0 | 0.1 / 0.1 / 0.1 | 2.0 | 273.9 / 273.9 / 273.9 | 0.7 / 0.7 / 0.7 | 285.7 / 285.7 / 285.7 |

### Session 2

Session: 9.88 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 101 | 3.89 | 39% | 38.5 | 1.4 / 1.8 | 0 | 40.4 |
| prompt rows 1-256 | 64 | 4.25 | 43% | 66.4 | 40.4 / 43.6 | 8,291 | 57.6 |
| 257-896 | 16 | 1.41 | 14% | 88.3 | 44.8 / 46.1 | 6,647 | 50.1 |
| 897-2,048 | 2 | 0.33 | 3% | 165.2 | 64.6 / 64.6 | 2,989 | 31.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 65.9 / 20.5 / 242.7 | 52.3 / 43.5 / 104.6 | 18.8 / 6.5 / 61.2 | 1.0 | 85.7 / 81.0 / 138.5 | 31.4 / 18.0 / 74.3 | 254.0 / 207.1 / 446.8 |

### Session 3

Session: 11.15 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 234 | 4.61 | 41% | 19.7 | 0.8 / 1.0 | 0 | 14.3 |
| prompt rows 1-256 | 33 | 1.37 | 12% | 41.6 | 39.0 / 40.8 | 1,149 | 14.5 |
| 257-896 | 7 | 0.66 | 6% | 93.8 | 43.6 / 45.0 | 5,057 | 14.6 |
| 897-2,048 | 35 | 4.52 | 40% | 129.0 | 62.8 / 79.3 | 51,746 | 7.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 12.8 / 11.4 / 20.6 | 27.3 / 18.2 / 66.6 | 15.0 / 18.2 / 23.0 | 1.0 | 65.2 / 40.2 / 116.8 | 16.5 / 5.9 / 97.6 | 136.8 / 100.8 / 265.4 |
| miss | 16 | 91.3 / 95.1 / 158.4 | 78.1 / 86.1 / 139.3 | 1655.0 / 1717.7 / 3212.4 | 2.9 | 384.6 / 394.9 / 446.2 | 10.3 / 2.4 / 3.5 | 2219.3 / 2327.8 / 3910.9 |

### Session 4

Session: 26.60 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 358 | 10.19 | 38% | 28.5 | 1.6 / 2.5 | 0 | 56.3 |
| prompt rows 1-256 | 109 | 6.15 | 23% | 56.5 | 41.0 / 42.4 | 5,626 | 60.3 |
| 897-2,048 | 77 | 10.26 | 39% | 133.3 | 72.6 / 111.9 | 115,102 | 21.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 89.5 / 22.5 / 407.1 | 40.1 / 28.1 / 80.1 | 1203.5 / 4.8 / 7836.7 | 1.1 | 73.6 / 53.2 / 140.4 | 19.7 / 13.8 / 26.3 | 1426.4 / 155.5 / 8768.9 |
| miss | 32 | 164.7 / 164.9 / 286.5 | 63.3 / 68.3 / 109.0 | 3639.1 / 3737.5 / 6680.5 | 3.0 | 416.9 / 400.3 / 464.5 | 20.4 / 2.9 / 134.0 | 4304.3 / 4383.4 / 7512.0 |

### Session 5

Session: 0.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 51 | 0.49 | 52% | 9.7 | 0.7 / 2.0 | 0 | 3.2 |
| prompt rows 1-256 | 13 | 0.46 | 48% | 35.4 | 33.4 / 40.0 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 1.0 / 1.0 / 1.8 | 16.8 / 8.9 / 44.8 | 5.3 / 7.9 / 10.1 | 1.0 | 35.9 / 34.7 / 41.7 | 5.1 / 3.0 / 3.6 | 64.1 / 58.3 / 85.9 |

### Session 6

Session: 6.50 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 354 | 4.69 | 72% | 13.2 | 0.6 / 0.6 | 0 | 12.6 |
| prompt rows 1-256 | 46 | 1.75 | 27% | 38.1 | 37.8 / 38.6 | 1,131 | 14.3 |
| 257-896 | 1 | 0.06 | 1% | 55.8 | 43.5 / 43.5 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 1.9 / 0.7 / 6.4 | 15.3 / 10.8 / 24.4 | 9.8 / 13.1 / 15.1 | 1.0 | 41.8 / 38.4 / 54.9 | 4.8 / 4.6 / 6.4 | 73.7 / 70.1 / 85.3 |

### Session 7

Session: 14.58 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 648 | 9.71 | 67% | 15.0 | 0.8 / 2.0 | 0 | 56.2 |
| prompt rows 1-256 | 118 | 4.67 | 32% | 39.6 | 39.1 / 40.2 | 4,369 | 60.5 |
| 257-896 | 1 | 0.06 | 0% | 55.8 | 39.1 / 39.1 | 267 | 51.0 |
| 897-2,048 | 1 | 0.14 | 1% | 138.8 | 66.8 / 66.8 | 1,241 | 11.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 9.8 / 1.7 / 35.6 | 21.7 / 21.3 / 48.7 | 6.2 / 1.6 / 14.3 | 1.0 | 61.0 / 40.5 / 136.7 | 15.2 / 12.3 / 16.0 | 113.9 / 89.0 / 211.7 |

### Session 8

Session: 4.62 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 145 | 2.67 | 58% | 18.4 | 0.7 / 0.8 | 0 | 13.6 |
| prompt rows 1-256 | 29 | 1.15 | 25% | 39.6 | 38.2 / 39.5 | 4,486 | 13.9 |
| 257-896 | 10 | 0.55 | 12% | 54.7 | 38.9 / 42.0 | 3,781 | 13.6 |
| 897-2,048 | 2 | 0.26 | 6% | 129.6 | 63.5 / 63.5 | 2,486 | 5.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.8 / 1.7 / 10.9 | 23.1 / 19.8 / 51.0 | 14.4 / 18.5 / 19.2 | 1.0 | 71.9 / 44.3 / 152.9 | 7.2 / 6.3 / 10.3 | 120.4 / 98.0 / 191.4 |

### Session 9

Session: 7.69 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 90 | 3.75 | 49% | 41.7 | 1.4 / 1.6 | 0 | 43.5 |
| prompt rows 1-256 | 31 | 1.81 | 23% | 58.3 | 35.6 / 42.7 | 2,206 | 58.1 |
| 257-896 | 13 | 1.33 | 17% | 102.2 | 44.2 / 48.9 | 6,599 | 58.7 |
| 897-2,048 | 6 | 0.80 | 10% | 133.9 | 61.0 / 74.0 | 7,659 | 29.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 77 | 14.9 / 3.4 / 42.3 | 63.4 / 35.2 / 124.2 | 98.4 / 3.9 / 401.3 | 1.0 | 74.5 / 52.7 / 129.9 | 25.5 / 21.5 / 39.1 | 276.7 / 184.8 / 645.7 |
| miss | 87 | 12.3 / 4.7 / 33.4 | 76.2 / 92.8 / 124.9 | 60.2 / 4.0 / 266.2 | 1.0 | 117.0 / 125.3 / 138.3 | 29.7 / 21.9 / 41.5 | 295.5 / 253.0 / 553.2 |

### Session 10

Session: 5.23 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 208 | 3.79 | 72% | 18.2 | 0.6 / 0.7 | 0 | 13.8 |
| prompt rows 1-256 | 34 | 1.31 | 25% | 38.7 | 37.9 / 38.4 | 3,564 | 13.1 |
| 897-2,048 | 1 | 0.13 | 2% | 126.3 | 47.5 / 47.5 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.4 / 7.3 | 21.8 / 22.2 / 47.7 | 8.7 / 0.6 / 18.9 | 1.0 | 58.5 / 38.3 / 125.3 | 7.9 / 7.5 / 12.9 | 99.5 / 80.5 / 160.8 |

### Session 11

Session: 10.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 222 | 2.99 | 29% | 13.5 | 0.6 / 0.8 | 0 | 13.8 |
| prompt rows 1-256 | 1 | 0.04 | 0% | 40.0 | 39.0 / 39.0 | 24 | 15.0 |
| 257-896 | 3 | 0.21 | 2% | 70.0 | 43.6 / 45.3 | 1,519 | 14.7 |
| 897-2,048 | 59 | 7.14 | 69% | 121.1 | 72.5 / 74.9 | 78,671 | 12.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 41 | 15.8 / 6.6 / 49.4 | 61.4 / 72.0 / 118.6 | 163.1 / 14.6 / 662.2 | 1.3 | 158.3 / 119.4 / 257.9 | 15.9 / 4.5 / 6.7 | 414.5 / 247.9 / 1308.1 |
| miss | 23 | 19.9 / 10.1 / 64.8 | 79.8 / 100.1 / 141.7 | 223.7 / 14.3 / 1150.5 | 1.5 | 187.3 / 150.8 / 262.3 | 8.6 / 3.1 / 5.4 | 519.3 / 328.1 / 1437.9 |

### Session 12

Session: 5.47 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 242 | 4.21 | 77% | 17.4 | 0.6 / 0.8 | 0 | 14.4 |
| prompt rows 1-256 | 26 | 1.04 | 19% | 40.1 | 38.6 / 42.7 | 2,995 | 12.5 |
| 257-896 | 2 | 0.08 | 2% | 41.7 | 45.3 / 45.3 | 587 | 10.5 |
| 897-2,048 | 1 | 0.13 | 2% | 128.8 | 65.9 / 65.9 | 1,087 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.4 / 6.6 | 25.1 / 22.6 / 52.5 | 7.7 / 0.6 / 18.8 | 1.0 | 60.6 / 41.1 / 127.8 | 7.4 / 5.0 / 10.6 | 103.3 / 83.7 / 160.3 |

## nano's step trace: nano_q4m4 (13 sessions, one per workload)

### Session 0

Session: 0.90 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.50 | 56% | 10.5 | 0.5 / 1.9 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.40 | 44% | 36.0 | 34.7 / 39.8 | 421 | 2.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.5 / 0.9 / 14.5 | 14.5 / 7.3 / 32.6 | 6.4 / 8.8 / 10.1 | 1.0 | 36.1 / 35.2 / 39.9 | 2.1 / 2.5 / 2.8 | 62.6 / 55.4 / 86.7 |

### Session 1

Session: 4.27 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 108 | 2.04 | 48% | 18.9 | 0.9 / 1.2 | 0 | 12.5 |
| prompt rows 1-256 | 41 | 1.73 | 40% | 42.1 | 39.4 / 42.5 | 3,111 | 14.0 |
| 257-896 | 1 | 0.07 | 2% | 65.8 | 41.3 / 41.3 | 452 | 9.0 |
| 897-2,048 | 3 | 0.44 | 10% | 146.3 | 65.0 / 74.2 | 4,606 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 20.3 / 7.5 / 64.3 | 43.3 / 30.2 / 104.5 | 56.3 / 19.6 / 157.3 | 1.0 | 60.6 / 40.6 / 131.3 | 6.4 / 4.8 / 9.7 | 186.8 / 102.6 / 511.4 |
| miss | 1 | 9.3 / 9.3 / 9.3 | 1.1 / 1.1 / 1.1 | 0.1 / 0.1 / 0.1 | 2.0 | 299.5 / 299.5 / 299.5 | 0.7 / 0.7 / 0.7 | 310.7 / 310.7 / 310.7 |

### Session 2

Session: 9.89 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 106 | 4.24 | 43% | 40.0 | 1.5 / 1.8 | 0 | 40.3 |
| prompt rows 1-256 | 63 | 3.74 | 38% | 59.3 | 41.1 / 42.9 | 7,867 | 57.4 |
| 257-896 | 19 | 1.64 | 17% | 86.4 | 45.1 / 47.0 | 7,593 | 51.5 |
| 897-2,048 | 2 | 0.27 | 3% | 137.2 | 62.8 / 62.8 | 2,467 | 29.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 61.5 / 19.9 / 230.4 | 45.4 / 37.3 / 92.1 | 18.3 / 5.4 / 62.1 | 1.0 | 82.9 / 71.9 / 139.0 | 21.8 / 15.1 / 53.6 | 229.9 / 195.5 / 423.1 |

### Session 3

Session: 11.14 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 246 | 4.75 | 43% | 19.3 | 0.8 / 0.9 | 0 | 14.2 |
| prompt rows 1-256 | 30 | 1.28 | 11% | 42.6 | 40.0 / 41.2 | 1,149 | 14.3 |
| 257-896 | 8 | 0.75 | 7% | 93.3 | 45.1 / 46.4 | 5,933 | 13.9 |
| 897-2,048 | 34 | 4.37 | 39% | 128.5 | 64.9 / 75.0 | 50,870 | 7.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 14.1 / 11.9 / 21.8 | 26.7 / 15.8 / 55.4 | 21.9 / 18.3 / 23.1 | 1.0 | 69.2 / 40.4 / 134.8 | 8.2 / 5.7 / 8.2 | 140.1 / 95.5 / 377.8 |
| miss | 16 | 91.7 / 95.9 / 159.3 | 75.3 / 84.6 / 126.8 | 1622.9 / 1779.6 / 3079.3 | 2.9 | 377.2 / 390.3 / 399.7 | 18.3 / 2.2 / 130.1 | 2185.5 / 2322.7 / 3767.6 |

### Session 4

Session: 26.72 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 417 | 9.99 | 37% | 23.9 | 1.3 / 2.6 | 0 | 57.7 |
| prompt rows 1-256 | 119 | 6.50 | 24% | 54.6 | 41.5 / 43.1 | 5,626 | 60.7 |
| 257-896 | 1 | 0.13 | 0% | 131.8 | 47.9 / 47.9 | 799 | 63.0 |
| 897-2,048 | 76 | 10.10 | 38% | 132.9 | 73.0 / 111.3 | 114,303 | 20.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 92.5 / 23.1 / 435.4 | 35.1 / 27.2 / 75.6 | 1220.3 / 3.9 / 8135.5 | 1.1 | 72.5 / 52.7 / 141.7 | 23.1 / 13.7 / 31.8 | 1443.4 / 148.3 / 8904.3 |
| miss | 32 | 171.3 / 178.8 / 302.6 | 72.2 / 79.9 / 121.3 | 3620.1 / 3712.1 / 6677.1 | 3.0 | 414.5 / 397.6 / 491.9 | 40.8 / 3.4 / 138.0 | 4319.0 / 4520.0 / 7540.8 |

### Session 5

Session: 0.97 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 52 | 0.51 | 53% | 9.9 | 0.5 / 0.6 | 0 | 3.1 |
| prompt rows 1-256 | 12 | 0.46 | 47% | 38.3 | 36.0 / 47.5 | 421 | 1.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 1.0 / 0.9 / 2.1 | 22.8 / 29.4 / 47.1 | 3.8 / 0.3 / 10.0 | 1.0 | 42.0 / 40.4 / 69.9 | 1.7 / 1.5 / 2.5 | 71.4 / 70.0 / 118.5 |

### Session 6

Session: 6.48 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 341 | 4.59 | 71% | 13.5 | 0.6 / 0.7 | 0 | 13.0 |
| prompt rows 1-256 | 46 | 1.83 | 28% | 39.8 | 39.3 / 40.6 | 1,126 | 14.4 |
| 257-896 | 1 | 0.06 | 1% | 55.9 | 43.8 / 43.8 | 334 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.3 / 0.8 / 7.6 | 17.7 / 11.0 / 34.3 | 9.3 / 13.2 / 15.1 | 1.0 | 43.1 / 39.9 / 55.0 | 4.1 / 4.8 / 6.2 | 76.5 / 72.1 / 91.0 |

### Session 7

Session: 15.25 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 569 | 10.48 | 69% | 18.4 | 0.8 / 2.0 | 0 | 56.1 |
| prompt rows 1-256 | 117 | 4.59 | 30% | 39.2 | 39.3 / 41.9 | 4,117 | 60.2 |
| 257-896 | 1 | 0.01 | 0% | 7.6 | 40.6 / 40.6 | 318 | 45.0 |
| 897-2,048 | 1 | 0.16 | 1% | 165.0 | 66.1 / 66.1 | 1,442 | 3.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 6.8 / 1.5 / 27.1 | 26.7 / 24.9 / 50.0 | 6.7 / 1.3 / 25.2 | 1.0 | 73.1 / 41.2 / 162.8 | 13.1 / 8.7 / 25.8 | 126.4 / 105.8 / 224.1 |

### Session 8

Session: 4.62 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 144 | 2.65 | 57% | 18.4 | 0.7 / 0.8 | 0 | 13.6 |
| prompt rows 1-256 | 30 | 1.20 | 26% | 39.9 | 38.8 / 39.5 | 4,668 | 14.0 |
| 257-896 | 11 | 0.62 | 13% | 56.1 | 39.9 / 42.9 | 4,551 | 13.3 |
| 897-2,048 | 1 | 0.15 | 3% | 153.9 | 65.2 / 65.2 | 1,534 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.1 / 1.7 / 7.4 | 20.6 / 12.7 / 51.8 | 15.6 / 18.7 / 19.2 | 1.0 | 69.3 / 42.9 / 152.9 | 6.4 / 6.5 / 10.1 | 115.0 / 97.4 / 187.4 |

### Session 9

Session: 7.70 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 80 | 3.53 | 46% | 44.2 | 1.4 / 1.9 | 0 | 44.4 |
| prompt rows 1-256 | 36 | 2.09 | 27% | 58.2 | 36.8 / 47.6 | 2,898 | 56.6 |
| 257-896 | 14 | 1.40 | 18% | 99.9 | 51.3 / 59.2 | 6,245 | 60.5 |
| 897-2,048 | 5 | 0.68 | 9% | 135.5 | 74.3 / 82.6 | 7,225 | 28.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 83 | 14.1 / 3.9 / 37.9 | 40.1 / 30.6 / 83.8 | 96.7 / 4.7 / 359.8 | 1.0 | 97.1 / 57.4 / 182.5 | 16.7 / 14.6 / 35.1 | 264.6 / 184.7 / 593.3 |
| miss | 81 | 10.7 / 3.3 / 29.5 | 45.7 / 32.9 / 101.8 | 81.7 / 0.7 / 293.1 | 1.0 | 114.6 / 111.6 / 154.9 | 17.7 / 20.1 / 37.8 | 270.4 / 211.8 / 486.5 |

### Session 10

Session: 5.32 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 206 | 3.80 | 71% | 18.4 | 0.7 / 0.9 | 0 | 14.1 |
| prompt rows 1-256 | 35 | 1.40 | 26% | 40.0 | 39.4 / 40.2 | 3,564 | 13.3 |
| 897-2,048 | 1 | 0.13 | 2% | 126.2 | 48.1 / 48.1 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.3 / 7.1 | 25.9 / 23.5 / 52.8 | 7.5 / 0.6 / 18.8 | 1.0 | 59.5 / 39.9 / 125.2 | 6.7 / 4.6 / 9.5 | 102.3 / 81.9 / 159.1 |

### Session 11

Session: 10.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 229 | 3.20 | 31% | 14.0 | 0.7 / 1.0 | 0 | 14.5 |
| 257-896 | 3 | 0.26 | 2% | 85.8 | 42.1 / 43.4 | 1,550 | 14.7 |
| 897-2,048 | 59 | 6.91 | 67% | 117.1 | 73.7 / 76.8 | 78,648 | 12.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 42 | 15.8 / 6.6 / 46.4 | 53.9 / 75.0 / 114.4 | 179.3 / 14.9 / 640.3 | 1.4 | 174.8 / 144.6 / 260.3 | 15.5 / 2.8 / 9.8 | 439.2 / 262.7 / 1289.3 |
| miss | 22 | 17.4 / 7.2 / 57.0 | 68.8 / 79.6 / 137.5 | 217.9 / 14.2 / 1004.3 | 1.5 | 186.9 / 150.7 / 258.9 | 13.8 / 3.5 / 8.7 | 504.8 / 343.3 / 1417.6 |

### Session 12

Session: 5.61 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 225 | 4.13 | 74% | 18.3 | 0.7 / 0.9 | 0 | 14.3 |
| prompt rows 1-256 | 33 | 1.31 | 23% | 39.7 | 39.1 / 39.9 | 3,220 | 13.3 |
| 257-896 | 1 | 0.04 | 1% | 43.2 | 38.5 / 38.5 | 362 | 11.0 |
| 897-2,048 | 1 | 0.13 | 2% | 127.4 | 61.4 / 61.4 | 1,087 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.7 / 1.2 / 7.8 | 24.0 / 23.8 / 51.8 | 8.1 / 0.8 / 18.9 | 1.0 | 60.7 / 39.4 / 126.3 | 7.5 / 4.5 / 9.9 | 103.0 / 81.9 / 162.8 |

## nano's step trace: nano_q4m (13 sessions, one per workload)

### Session 0

Session: 1.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.50 | 48% | 10.4 | 0.6 / 1.8 | 0 | 3.1 |
| prompt rows 1-256 | 14 | 0.55 | 52% | 39.2 | 40.4 / 45.2 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.3 / 0.6 / 56.6 | 25.4 / 9.4 / 50.5 | 5.7 / 9.9 / 10.3 | 1.0 | 42.4 / 40.9 / 51.4 | 3.1 / 2.9 / 6.3 | 87.9 / 62.4 / 164.8 |

### Session 1

Session: 4.08 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 111 | 2.07 | 51% | 18.6 | 0.7 / 0.8 | 0 | 12.2 |
| prompt rows 1-256 | 36 | 1.52 | 37% | 42.3 | 39.3 / 42.5 | 3,111 | 13.8 |
| 257-896 | 1 | 0.07 | 2% | 67.2 | 41.4 / 41.4 | 451 | 9.0 |
| 897-2,048 | 3 | 0.43 | 10% | 142.7 | 67.9 / 70.9 | 4,607 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 19.7 / 7.4 / 60.6 | 47.0 / 42.7 / 109.5 | 52.5 / 19.5 / 144.2 | 1.0 | 58.8 / 39.9 / 131.9 | 15.6 / 5.9 / 69.2 | 193.5 / 102.0 / 504.1 |
| miss | 1 | 9.3 / 9.3 / 9.3 | 1.1 / 1.1 / 1.1 | 0.1 / 0.1 / 0.1 | 2.0 | 287.6 / 287.6 / 287.6 | 0.9 / 0.9 / 0.9 | 299.0 / 299.0 / 299.0 |

### Session 2

Session: 10.16 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 105 | 4.16 | 41% | 39.6 | 1.5 / 1.9 | 0 | 38.6 |
| prompt rows 1-256 | 52 | 3.92 | 39% | 75.3 | 43.5 / 46.8 | 8,017 | 57.7 |
| 257-896 | 19 | 1.76 | 17% | 92.6 | 46.7 / 48.1 | 7,077 | 48.5 |
| 897-2,048 | 2 | 0.32 | 3% | 161.3 | 70.8 / 70.8 | 2,833 | 29.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 64.7 / 20.7 / 240.8 | 49.7 / 37.7 / 114.5 | 23.7 / 8.1 / 63.7 | 1.0 | 88.8 / 83.5 / 137.9 | 36.6 / 22.9 / 90.5 | 263.6 / 218.3 / 409.7 |

### Session 3

Session: 11.06 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 246 | 4.66 | 42% | 18.9 | 0.8 / 0.9 | 0 | 13.9 |
| prompt rows 1-256 | 28 | 1.20 | 11% | 42.8 | 40.3 / 41.3 | 1,341 | 14.2 |
| 257-896 | 6 | 0.51 | 5% | 84.2 | 45.6 / 50.4 | 3,813 | 14.2 |
| 897-2,048 | 36 | 4.70 | 42% | 130.5 | 71.5 / 76.9 | 52,798 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 14.7 / 11.8 / 25.8 | 35.5 / 21.5 / 117.6 | 16.0 / 18.8 / 22.8 | 1.0 | 64.1 / 41.0 / 132.3 | 13.7 / 7.6 / 14.5 | 144.0 / 108.9 / 214.1 |
| miss | 16 | 95.3 / 99.2 / 166.0 | 77.4 / 89.9 / 128.8 | 1670.0 / 1792.3 / 3252.6 | 2.9 | 385.6 / 396.9 / 439.3 | 43.2 / 3.3 / 135.1 | 2271.4 / 2340.2 / 3938.2 |

### Session 4

Session: 26.84 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 359 | 9.85 | 37% | 27.4 | 1.6 / 2.6 | 0 | 56.5 |
| prompt rows 1-256 | 117 | 6.42 | 24% | 54.9 | 42.4 / 43.9 | 5,480 | 60.8 |
| 897-2,048 | 78 | 10.57 | 39% | 135.5 | 74.0 / 77.7 | 115,248 | 20.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 89.4 / 15.0 / 430.9 | 39.8 / 27.7 / 85.9 | 1284.7 / 3.9 / 8557.9 | 1.1 | 74.4 / 53.2 / 140.8 | 23.1 / 14.8 / 36.1 | 1511.3 / 147.2 / 9369.2 |
| miss | 32 | 176.2 / 179.9 / 301.5 | 64.8 / 70.2 / 112.7 | 3732.2 / 3796.2 / 6874.4 | 3.0 | 406.2 / 399.3 / 461.1 | 28.7 / 4.6 / 131.2 | 4408.2 / 4476.2 / 7680.3 |

### Session 5

Session: 0.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 51 | 0.46 | 49% | 9.0 | 0.4 / 0.6 | 0 | 3.4 |
| prompt rows 1-256 | 13 | 0.48 | 51% | 37.2 | 33.8 / 41.5 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 0.9 / 0.6 / 1.7 | 21.5 / 31.4 / 45.4 | 3.7 / 0.3 / 8.4 | 1.0 | 38.0 / 39.9 / 43.8 | 4.2 / 1.5 / 2.7 | 68.3 / 78.8 / 84.1 |

### Session 6

Session: 6.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 342 | 4.62 | 71% | 13.5 | 0.6 / 0.7 | 0 | 13.0 |
| prompt rows 1-256 | 46 | 1.82 | 28% | 39.5 | 39.6 / 42.1 | 1,131 | 14.3 |
| 257-896 | 1 | 0.06 | 1% | 56.5 | 45.3 / 45.3 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 1.9 / 0.7 / 6.5 | 15.5 / 10.6 / 26.5 | 9.1 / 13.1 / 15.1 | 1.0 | 43.6 / 40.8 / 55.5 | 5.4 / 5.2 / 8.2 | 75.5 / 72.2 / 87.2 |

### Session 7

Session: 14.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 647 | 10.30 | 69% | 15.9 | 0.8 / 2.1 | 0 | 56.7 |
| prompt rows 1-256 | 111 | 4.38 | 29% | 39.4 | 40.4 / 42.1 | 4,095 | 60.1 |
| 257-896 | 1 | 0.07 | 0% | 68.0 | 47.0 / 47.0 | 441 | 40.0 |
| 897-2,048 | 1 | 0.16 | 1% | 160.3 | 69.9 / 69.9 | 1,341 | 7.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 8.7 / 1.9 / 29.2 | 24.0 / 24.3 / 51.5 | 7.0 / 1.8 / 14.5 | 1.0 | 70.2 / 42.7 / 158.1 | 11.3 / 10.9 / 15.8 | 121.2 / 94.0 / 232.5 |

### Session 8

Session: 4.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 143 | 2.69 | 57% | 18.8 | 0.9 / 1.1 | 0 | 13.8 |
| prompt rows 1-256 | 28 | 1.15 | 24% | 41.2 | 40.6 / 42.9 | 4,107 | 13.9 |
| 257-896 | 12 | 0.76 | 16% | 63.7 | 42.9 / 44.1 | 5,382 | 13.3 |
| 897-2,048 | 1 | 0.13 | 3% | 133.7 | 67.8 / 67.8 | 1,264 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 9.2 / 1.7 / 10.5 | 24.8 / 13.2 / 53.7 | 11.0 / 18.7 / 19.1 | 1.0 | 67.0 / 47.6 / 132.7 | 11.0 / 8.7 / 10.5 | 122.9 / 108.8 / 168.6 |

### Session 9

Session: 7.70 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 88 | 3.72 | 48% | 42.3 | 1.4 / 1.7 | 0 | 42.2 |
| prompt rows 1-256 | 30 | 1.77 | 23% | 59.1 | 36.3 / 45.5 | 2,225 | 55.3 |
| 257-896 | 14 | 1.35 | 18% | 96.7 | 45.0 / 47.1 | 6,134 | 59.9 |
| 897-2,048 | 6 | 0.85 | 11% | 142.1 | 65.8 / 77.2 | 8,009 | 32.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 83 | 14.9 / 4.0 / 41.4 | 40.5 / 28.4 / 87.0 | 108.5 / 4.5 / 435.3 | 1.0 | 91.0 / 57.0 / 156.8 | 22.4 / 21.3 / 40.9 | 277.2 / 179.0 / 638.0 |
| miss | 81 | 12.2 / 3.7 / 32.9 | 51.4 / 34.9 / 112.9 | 91.2 / 4.4 / 300.1 | 1.0 | 116.9 / 122.4 / 156.8 | 41.5 / 22.9 / 160.2 | 313.2 / 222.6 / 638.6 |

### Session 10

Session: 5.32 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 206 | 3.71 | 70% | 18.0 | 0.6 / 0.7 | 0 | 13.7 |
| prompt rows 1-256 | 35 | 1.39 | 26% | 39.8 | 39.0 / 39.8 | 3,058 | 13.5 |
| 257-896 | 2 | 0.09 | 2% | 43.2 | 39.3 / 39.3 | 534 | 12.0 |
| 897-2,048 | 1 | 0.13 | 2% | 126.4 | 49.9 / 49.9 | 953 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.8 / 1.2 / 8.7 | 22.6 / 20.5 / 38.4 | 8.5 / 0.8 / 18.9 | 1.0 | 59.5 / 39.6 / 125.3 | 6.3 / 5.1 / 9.3 | 99.8 / 80.4 / 161.0 |

### Session 11

Session: 10.47 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 212 | 2.96 | 28% | 13.9 | 0.6 / 0.8 | 0 | 13.8 |
| prompt rows 1-256 | 3 | 0.13 | 1% | 42.4 | 40.7 / 41.6 | 466 | 13.7 |
| 257-896 | 2 | 0.14 | 1% | 71.8 | 45.6 / 45.6 | 981 | 14.5 |
| 897-2,048 | 60 | 7.25 | 69% | 120.8 | 74.7 / 77.2 | 78,767 | 12.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 41 | 14.3 / 6.2 / 46.5 | 55.6 / 29.6 / 117.3 | 167.0 / 14.1 / 778.1 | 1.3 | 151.6 / 119.9 / 257.4 | 16.8 / 4.6 / 6.1 | 405.3 / 199.4 / 1326.7 |
| miss | 23 | 18.0 / 7.7 / 60.0 | 80.3 / 99.5 / 140.3 | 232.9 / 13.9 / 1165.6 | 1.5 | 180.1 / 152.3 / 262.6 | 3.4 / 3.6 / 5.1 | 514.6 / 278.8 / 1585.8 |

### Session 12

Session: 5.58 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 225 | 4.08 | 73% | 18.1 | 0.7 / 0.8 | 0 | 14.3 |
| prompt rows 1-256 | 31 | 1.25 | 22% | 40.5 | 39.6 / 40.6 | 2,829 | 13.3 |
| 257-896 | 2 | 0.12 | 2% | 57.7 | 53.3 / 53.3 | 785 | 11.0 |
| 897-2,048 | 1 | 0.13 | 2% | 127.0 | 63.1 / 63.1 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.3 / 1.4 / 10.7 | 22.3 / 22.7 / 34.8 | 9.3 / 0.9 / 18.9 | 1.0 | 62.8 / 40.4 / 125.8 | 8.5 / 6.5 / 12.0 | 106.2 / 87.1 / 168.3 |

## nano's step trace: nano_q4mp (5 sessions, one per workload)

### Session 0

Session: 1.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 124 | 0.74 | 74% | 5.9 | 0.4 / 0.4 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.26 | 26% | 32.6 | 33.7 / 34.7 | 421 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.5 / 0.9 / 14.4 | 21.5 / 24.9 / 32.6 | 0.1 / 0.1 / 0.2 | 1.0 | 42.3 / 34.8 / 63.7 | 0.5 / 0.5 / 0.8 | 67.9 / 62.5 / 84.3 |

### Session 1

Session: 6.16 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 571 | 5.04 | 82% | 8.8 | 0.6 / 0.8 | 0 | 13.1 |
| prompt rows 1-256 | 46 | 0.48 | 8% | 10.4 | 34.4 / 35.4 | 3,111 | 14.7 |
| 897-2,048 | 5 | 0.64 | 10% | 129.0 | 67.7 / 103.1 | 7,586 | 1.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 62 | 19.0 / 7.3 / 60.1 | 19.1 / 5.3 / 46.7 | 66.4 / 1.2 / 280.3 | 1.0 | 85.2 / 36.7 / 224.3 | 1.8 / 1.6 / 2.5 | 191.5 / 78.0 / 651.9 |
| miss | 2 | 11.4 / 12.8 / 12.8 | 26.9 / 52.8 / 52.8 | 0.3 / 0.6 / 0.6 | 2.0 | 341.0 / 347.8 / 347.8 | 0.8 / 0.8 / 0.8 | 380.4 / 414.8 / 414.8 |

### Session 2

Session: 12.21 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 560 | 8.90 | 73% | 15.9 | 1.1 / 1.6 | 0 | 43.4 |
| prompt rows 1-256 | 143 | 2.78 | 23% | 19.4 | 35.8 / 37.0 | 12,913 | 61.1 |
| 257-896 | 10 | 0.53 | 4% | 53.3 | 40.6 / 58.0 | 5,014 | 33.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 60.5 / 9.1 / 255.3 | 20.9 / 21.6 / 39.5 | 3.7 / 2.3 / 9.0 | 1.0 | 70.8 / 74.6 / 137.9 | 6.4 / 6.2 / 8.8 | 162.3 / 98.5 / 455.4 |

### Session 3

Session: 12.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 812 | 7.36 | 59% | 9.1 | 0.6 / 0.9 | 0 | 14.5 |
| prompt rows 1-256 | 33 | 0.43 | 3% | 13.1 | 34.9 / 36.1 | 1,341 | 14.5 |
| 257-896 | 11 | 0.61 | 5% | 55.9 | 40.2 / 46.5 | 7,308 | 14.5 |
| 897-2,048 | 33 | 3.96 | 32% | 120.1 | 107.2 / 125.9 | 49,303 | 7.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 12.7 / 11.5 / 16.7 | 16.4 / 7.8 / 40.2 | 2.8 / 1.3 / 2.2 | 1.0 | 68.8 / 61.1 / 127.8 | 2.2 / 1.7 / 4.1 | 102.9 / 86.9 / 197.9 |
| miss | 16 | 95.9 / 99.4 / 165.2 | 56.5 / 46.4 / 135.1 | 1473.9 / 1595.3 / 2915.4 | 2.9 | 465.2 / 484.3 / 491.6 | 1.3 / 1.5 / 1.9 | 2092.8 / 2119.0 / 3585.7 |

### Session 4

Session: 27.11 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 825 | 15.05 | 56% | 18.2 | 1.3 / 1.4 | 0 | 57.5 |
| prompt rows 1-256 | 131 | 2.53 | 9% | 19.3 | 36.9 / 38.7 | 5,706 | 61.5 |
| 897-2,048 | 76 | 9.53 | 35% | 125.5 | 121.2 / 129.5 | 115,102 | 21.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 84.7 / 18.1 / 410.1 | 26.9 / 21.0 / 45.7 | 1087.7 / 2.6 / 7300.4 | 1.1 | 91.8 / 74.9 / 257.5 | 6.9 / 7.1 / 8.7 | 1297.9 / 112.5 / 8074.3 |
| miss | 32 | 172.1 / 167.6 / 290.8 | 59.5 / 64.2 / 116.3 | 3387.5 / 3422.7 / 6275.2 | 3.0 | 488.3 / 492.9 / 510.6 | 2.1 / 2.1 / 3.0 | 4109.7 / 4177.1 / 7171.9 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c16 | nano_q4m | 1955.4 | - | 0.06 | 7.21 | 75.3 | 2.54 | 4968 | Q16:4 Q6:69 Q4:3029 Q3:1902 Q1:118 |
| alpaca_c16 | nano_q4m1 | 1963.6 | - | 0.05 | 7.07 | 73.1 | 2.57 | 4925 | Q16:9 Q6:107 Q4:3103 Q3:1739 Q2:1 Q1:150 |
| alpaca_c16 | nano_q4m4 | 1966.6 | - | 0.06 | 7.15 | 74.8 | 2.58 | 4883 | Q16:3 Q6:96 Q4:3069 Q3:1751 Q2:1 Q1:171 |
| alpaca_c64 | nano_q4m | 3622.6 | - | 14.02 | 16.46 | 104.1 | 2.11 | 9624 | Q16:7 Q6:20 Q4:708 Q3:4732 Q2:4186 Q1:33748 |
| alpaca_c64 | nano_q4m1 | 3708.0 | - | 14.00 | 15.94 | 100.7 | 2.23 | 8481 | Q16:5 Q6:41 Q4:1147 Q3:5024 Q2:2286 Q1:35116 |
| alpaca_c64 | nano_q4m4 | 3553.9 | - | 14.02 | 16.56 | 113.6 | 1.99 | 15388 | Q16:9 Q6:30 Q4:826 Q3:4982 Q2:9605 Q1:23562 |
| docqa_c16 | nano_q4m | 1141.7 | 1.11x | 0.10 | 7.76 | 130.8 | 3.12 | 4025 | Q16:4 Q10:35 Q6:2686 Q4:985 Q3:358 Q1:132 |
| docqa_c16 | nano_q4m1 | 1134.3 | 1.11x | 0.05 | 8.27 | 128.5 | 3.15 | 3967 | Q16:1 Q10:32 Q6:2691 Q4:1173 Q3:93 Q2:13 Q1:202 |
| docqa_c16 | nano_q4m4 | 1131.5 | 1.10x | 0.05 | 8.18 | 118.6 | 3.06 | 4076 | Q10:16 Q6:2440 Q4:1329 Q3:206 Q2:123 Q1:189 |
| docqa_c16 | nano_q4mp | 1026.5 | - | 8.15 | 9.78 | 96.9 | - | - | - |
| docqa_c64 | nano_q4m | 2119.1 | 1.00x | 0.08 | 18.29 | 167.3 | 2.60 | 17583 | Q16:1 Q6:71 Q4:9371 Q3:7563 Q2:630 Q1:11362 |
| docqa_c64 | nano_q4m1 | 2135.9 | 1.01x | 0.06 | 18.31 | 170.7 | 2.71 | 16680 | Q16:2 Q6:42 Q4:13766 Q3:1834 Q2:1086 Q1:11663 |
| docqa_c64 | nano_q4m4 | 2136.5 | 1.01x | 14.84 | 18.48 | 166.2 | 2.68 | 14495 | Q6:94 Q4:10105 Q3:3022 Q2:1319 Q1:18352 |
| docqa_c64 | nano_q4mp | 2110.2 | - | 17.08 | 19.53 | 119.8 | - | - | - |
| fewshot_c16 | nano_q4m | 1997.1 | 1.51x | 0.05 | 6.00 | 105.4 | 4.70 | 1735 | Q16:34 Q10:28 Q6:1676 Q4:41 Q1:84 |
| fewshot_c16 | nano_q4m1 | 2035.1 | 1.54x | 0.05 | 5.83 | 102.0 | 4.71 | 1716 | Q16:33 Q10:44 Q6:1635 Q4:41 Q2:1 Q1:80 |
| fewshot_c16 | nano_q4m4 | 1908.2 | 1.45x | 0.05 | 6.33 | 106.5 | 4.59 | 1767 | Q16:42 Q10:34 Q6:1636 Q4:72 Q3:12 Q2:10 Q1:125 |
| fewshot_c16 | nano_q4mp | 1319.1 | - | 7.39 | 9.72 | 81.0 | - | - | - |
| fewshot_c64 | nano_q4m | 3278.3 | 1.20x | 0.05 | 16.24 | 237.9 | 4.41 | 7499 | Q16:4 Q10:77 Q6:6101 Q4:1396 Q1:458 |
| fewshot_c64 | nano_q4m1 | 3355.6 | 1.23x | 0.05 | 15.95 | 218.1 | 4.11 | 8005 | Q16:6 Q10:18 Q6:4245 Q4:3808 Q3:12 Q2:21 Q1:527 |
| fewshot_c64 | nano_q4m4 | 3351.6 | 1.23x | 0.05 | 16.19 | 205.8 | 3.97 | 8290 | Q16:4 Q10:84 Q6:3476 Q4:4715 Q2:119 Q1:530 |
| fewshot_c64 | nano_q4mp | 2724.8 | - | 15.38 | 20.91 | 104.0 | - | - | - |
| gsm8k_c16 | nano_q4m | 2881.4 | - | 0.05 | 4.92 | 85.2 | 4.74 | 3252 | Q16:35 Q10:45 Q6:3201 Q1:27 |
| gsm8k_c16 | nano_q4m1 | 2932.2 | - | 0.05 | 4.72 | 84.9 | 4.72 | 3267 | Q16:27 Q10:46 Q6:3219 Q2:1 Q1:28 |
| gsm8k_c16 | nano_q4m4 | 2886.9 | - | 0.05 | 4.87 | 86.0 | 4.68 | 3306 | Q16:27 Q10:48 Q6:3166 Q4:39 Q3:61 Q2:1 Q1:27 |
| gsm8k_think_c16 | nano_q4m | 2929.9 | - | 0.05 | 4.69 | 90.8 | 4.63 | 3535 | Q16:27 Q10:41 Q6:3382 Q4:48 Q3:64 Q1:92 |
| gsm8k_think_c16 | nano_q4m1 | 2989.7 | - | 0.06 | 4.50 | 89.1 | 4.65 | 3468 | Q16:27 Q10:47 Q6:3303 Q4:74 Q3:48 Q2:1 Q1:328 |
| gsm8k_think_c16 | nano_q4m4 | 2914.3 | - | 0.05 | 4.71 | 85.8 | 4.59 | 3563 | Q16:32 Q10:52 Q6:3305 Q4:129 Q3:77 Q1:79 |
| humaneval_c16 | nano_q4m | 2799.5 | - | 0.05 | 4.89 | 113.7 | 5.46 | 2445 | Q16:10 Q10:32 Q6:2376 Q4:60 Q1:40 |
| humaneval_c16 | nano_q4m1 | 2849.7 | - | 0.05 | 4.78 | 101.5 | 5.40 | 2454 | Q10:55 Q6:2346 Q4:80 Q3:13 Q2:1 Q1:28 |
| humaneval_c16 | nano_q4m4 | 2848.5 | - | 0.05 | 4.82 | 99.7 | 5.43 | 2435 | Q16:9 Q10:39 Q6:2329 Q4:80 Q2:13 Q1:55 |
| humaneval_c64 | nano_q4m | 4366.3 | - | 0.05 | 11.86 | 240.9 | 5.50 | 6129 | Q16:20 Q10:28 Q6:6153 Q1:206 |
| humaneval_c64 | nano_q4m1 | 4348.0 | - | 0.05 | 12.11 | 242.2 | 5.44 | 6119 | Q16:19 Q10:25 Q6:6055 Q4:51 Q3:1 Q2:42 Q1:460 |
| humaneval_c64 | nano_q4m4 | 4348.8 | - | 0.05 | 12.25 | 221.5 | 5.36 | 6254 | Q16:8 Q10:74 Q6:5766 Q4:407 Q2:73 Q1:247 |
| long_c16 | nano_q4m | 739.9 | - | 0.06 | 18.85 | 233.1 | 2.13 | 3582 | Q16:22 Q6:119 Q4:293 Q3:3184 Q1:133 |
| long_c16 | nano_q4m1 | 748.9 | - | 0.06 | 18.13 | 267.8 | 2.15 | 3430 | Q16:6 Q6:102 Q4:512 Q3:2840 Q2:1 Q1:388 |
| long_c16 | nano_q4m4 | 747.8 | - | 0.13 | 17.92 | 267.9 | 2.14 | 3257 | Q16:2 Q6:147 Q4:412 Q3:2652 Q2:84 Q1:792 |
| warmup | nano_q4m | 461.2 | - | 0.05 | 4.51 | 64.3 | - | - | - |
| warmup | nano_q4m | 538.9 | 1.17x | 0.05 | 4.76 | 79.7 | - | - | - |
| warmup | nano_q4m1 | 575.4 | 1.25x | 0.06 | 3.46 | 58.7 | - | - | - |
| warmup | nano_q4m1 | 533.2 | 1.16x | 0.11 | 4.26 | 59.4 | - | - | - |
| warmup | nano_q4m4 | 555.6 | 1.20x | 0.05 | 4.03 | 57.4 | - | - | - |
| warmup | nano_q4m4 | 522.0 | 1.13x | 0.05 | 4.37 | 68.7 | - | - | - |
| warmup | nano_q4mp | 501.9 | 1.09x | 5.83 | 5.83 | 64.1 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4m1_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m1_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 256 | 176 / 176 |
| nano_q4m1_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4m1_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q4m1_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4m1_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4m1_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m1_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m1_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m1_humaneval_c64 | 26896 | 10432 | 38.8% | 77 | 104 | 104 | 176 / 176 |
| nano_q4m1_long_c16 | 80870 | 656 | 0.8% | 41 | 130 | 130 | 176 / 176 |
| nano_q4m1_spechi | 135491 | 11088 | 8.2% | 118 | 762 | 762 | 176 / 176 |
| nano_q4m1_specpchi | 1659661 | 1454464 | 87.6% | 591 | 825 | 649 | 176 / 176 |
| nano_q4m4_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m4_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 256 | 176 / 176 |
| nano_q4m4_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4m4_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q4m4_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4m4_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4m4_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m4_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m4_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m4_humaneval_c64 | 26896 | 10528 | 39.1% | 83 | 104 | 104 | 176 / 176 |
| nano_q4m4_long_c16 | 80870 | 672 | 0.8% | 42 | 130 | 130 | 176 / 176 |
| nano_q4m4_spechi | 135491 | 11200 | 8.3% | 125 | 762 | 762 | 176 / 176 |
| nano_q4m4_specpchi | 1659661 | 1454464 | 87.6% | 591 | 825 | 649 | 176 / 176 |
| nano_q4m_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 256 | 176 / 176 |
| nano_q4m_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4m_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q4m_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4m_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4m_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4m_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q4m_humaneval_c64 | 26896 | 10528 | 39.1% | 83 | 104 | 104 | 176 / 176 |
| nano_q4m_long_c16 | 80870 | 656 | 0.8% | 41 | 130 | 130 | 176 / 176 |
| nano_q4m_spechi | 135491 | 11184 | 8.3% | 124 | 763 | 763 | 176 / 176 |
| nano_q4m_specpchi | 1659661 | 1454464 | 87.6% | 591 | 825 | 649 | 176 / 176 |
| nano_q4mp_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 232 / 232 |
| nano_q4mp_docqa_c64 | 768344 | 647536 | 84.3% | 224 | 370 | 370 | 232 / 232 |
| nano_q4mp_fewshot_c16 | 140489 | 129792 | 92.4% | 62 | 68 | 0 | 84 / 232 |
| nano_q4mp_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 108 | 232 / 232 |
| nano_q4mp_specpchi | 1659661 | 1451856 | 87.5% | 590 | 826 | 594 | 232 / 232 |

## What each server logged

### nano_q4m1

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

### nano_q4m4

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

### nano_q4m

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 103.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 49.3 s
```

### nano_q4mp

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 232 state checkpoints, 11.13 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22842 blocks (365472 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.31 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

