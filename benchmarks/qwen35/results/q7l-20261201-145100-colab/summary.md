# Run q7l-20261201-145100-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 65 |
| install_venv | 0 | 108 |
| download_w4a | 0 | 112 |
| download_bf16 | 0 | 112 |
| nano_deps | 0 | 14 |
| serve | 0 | 1897 |
| environment | 0 | 7 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7l_on | warmup | True | 607.1 | 47.86 | 143.20 | 0.04 | 29.33 | 3.58 | 173.54 |
| nano_q7l_on | humaneval_c16_r1 | True | 3065.5 | 82.75 | 241.65 | 0.04 | 48.12 | 4.47 | 1022.75 |
| nano_q7l_on | humaneval_c64_r1 | True | 4384.5 | 192.08 | 673.04 | 0.04 | 113.55 | 12.23 | 2735.24 |
| nano_q7l_on | humaneval_c16_r2 | True | 3807.0 | 67.77 | 99.06 | 0.04 | 39.36 | 3.53 | 790.19 |
| nano_q7l_on | humaneval_c64_r2 | True | 5308.7 | 125.84 | 215.69 | 0.03 | 65.06 | 10.21 | 2274.24 |
| nano_q7l_on | humaneval_c16_r3 | True | 3859.4 | 71.35 | 102.73 | 0.04 | 40.09 | 3.47 | 793.14 |
| nano_q7l_on | humaneval_c64_r3 | True | 5307.8 | 130.93 | 234.42 | 0.03 | 66.73 | 10.18 | 2256.91 |
| nano_q7l_on | humaneval_c16_r4 | True | 3838.9 | 64.77 | 100.27 | 0.04 | 39.69 | 3.37 | 800.25 |
| nano_q7l_on | humaneval_c64_r4 | True | 5293.8 | 142.76 | 258.97 | 0.06 | 67.36 | 10.14 | 2257.28 |
| nano_q7l_on | humaneval_c16_r5 | True | 3838.0 | 64.11 | 100.94 | 0.03 | 38.52 | 3.46 | 786.79 |
| nano_q7l_on | humaneval_c64_r5 | True | 5272.9 | 145.15 | 304.74 | 0.03 | 64.82 | 10.05 | 2295.05 |
| nano_q7l_on | humaneval_c16_r6 | True | 3875.3 | 62.34 | 102.89 | 0.03 | 39.45 | 3.42 | 779.74 |
| nano_q7l_on | humaneval_c64_r6 | True | 5320.9 | 121.70 | 262.65 | 0.03 | 66.17 | 10.08 | 2210.18 |
| nano_q7l_on | humaneval_c16_r7 | True | 3913.4 | 65.00 | 97.57 | 0.03 | 38.52 | 3.25 | 765.25 |
| nano_q7l_on | humaneval_c64_r7 | True | 5318.5 | 129.64 | 226.42 | 0.03 | 64.63 | 10.12 | 2263.40 |
| nano_q7l_on | humaneval_c16_r8 | True | 3839.3 | 67.21 | 100.13 | 0.04 | 40.10 | 3.37 | 772.19 |
| nano_q7l_on | humaneval_c64_r8 | True | 5304.6 | 129.08 | 228.58 | 0.06 | 66.46 | 10.15 | 2264.86 |
| nano_q7l_on | warmup | True | 661.5 | 59.64 | 134.88 | 0.05 | 42.60 | 3.35 | 169.55 |
| nano_q7l_on | math_think_c16 | True | 3113.5 | 159.46 | 204.32 | 0.04 | 45.25 | 4.43 | 56870.32 |
| nano_q7l_off | warmup | True | 678.7 | 44.89 | 67.95 | 0.06 | 28.93 | 3.45 | 154.21 |
| nano_q7l_off | humaneval_c16_r1 | True | 3089.4 | 87.34 | 236.56 | 0.06 | 50.62 | 4.36 | 987.33 |
| nano_q7l_off | humaneval_c64_r1 | True | 4395.1 | 190.31 | 666.22 | 0.05 | 113.66 | 12.18 | 2725.62 |
| nano_q7l_off | humaneval_c16_r2 | True | 3736.1 | 64.44 | 106.04 | 0.05 | 38.75 | 3.70 | 792.01 |
| nano_q7l_off | humaneval_c64_r2 | True | 5308.2 | 135.51 | 233.97 | 0.05 | 66.51 | 10.14 | 2243.12 |
| nano_q7l_off | humaneval_c16_r3 | True | 3888.8 | 59.14 | 95.87 | 0.05 | 39.33 | 3.33 | 773.41 |
| nano_q7l_off | humaneval_c64_r3 | True | 5299.5 | 140.08 | 345.25 | 0.05 | 65.55 | 10.02 | 2257.28 |
| nano_q7l_off | humaneval_c16_r4 | True | 3931.7 | 59.17 | 96.51 | 0.05 | 39.02 | 3.34 | 776.41 |
| nano_q7l_off | humaneval_c64_r4 | True | 5302.4 | 112.75 | 216.95 | 0.05 | 67.34 | 10.21 | 2263.33 |
| nano_q7l_off | humaneval_c16_r5 | True | 3858.3 | 59.92 | 96.63 | 0.05 | 40.68 | 3.42 | 768.18 |
| nano_q7l_off | humaneval_c64_r5 | True | 5320.5 | 149.43 | 339.51 | 0.05 | 65.07 | 10.00 | 2287.91 |
| nano_q7l_off | humaneval_c16_r6 | True | 3947.9 | 58.23 | 97.99 | 0.05 | 40.46 | 3.30 | 780.96 |
| nano_q7l_off | humaneval_c64_r6 | True | 5292.2 | 143.60 | 206.04 | 0.05 | 66.35 | 10.11 | 2273.14 |
| nano_q7l_off | humaneval_c16_r7 | True | 3935.9 | 61.62 | 101.51 | 0.05 | 41.27 | 3.32 | 762.41 |
| nano_q7l_off | humaneval_c64_r7 | True | 5287.9 | 136.00 | 315.02 | 0.05 | 65.18 | 10.09 | 2292.29 |
| nano_q7l_off | humaneval_c16_r8 | True | 3861.3 | 59.42 | 109.51 | 0.05 | 40.90 | 3.31 | 770.53 |
| nano_q7l_off | humaneval_c64_r8 | True | 5342.9 | 120.47 | 206.80 | 0.05 | 68.30 | 10.17 | 2281.15 |
| nano_q7l_off | warmup | True | 677.3 | 73.16 | 125.42 | 0.06 | 50.68 | 3.49 | 168.13 |
| nano_q7l_off | math_think_c16 | True | 3074.5 | 180.17 | 203.33 | 0.06 | 44.78 | 4.32 | 60538.45 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|---|---|
| nano_q7l_on_math_think_c16 | 32 | 419931 | 1.00 | exact | 4.532 | 4.857 | 4.892 | 3.742 |
| nano_q7l_off_math_think_c16 | 32 | 409580 | 1.00 | exact | 4.563 | 4.737 | 4.858 | 3.718 |

## nano's step trace: nano_q7l_off (19 sessions, one per workload)

### Session 0

Session: 15.20 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.48 | 65% | 10.0 | 0.5 / 0.6 | 0 | 3.3 |
| prompt rows 1-256 | 10 | 0.25 | 35% | 25.5 | 26.2 / 29.6 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 2.6 / 0.7 / 13.9 | 11.1 / 7.1 / 22.3 | 4.4 / 0.3 / 9.9 | 1.0 | 27.3 / 26.9 / 29.7 | 0.5 / 0.5 / 0.7 | 45.8 / 44.0 / 63.5 |

### Session 1

Session: 18.88 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 142 | 2.53 | 60% | 17.8 | 0.7 / 0.9 | 0 | 14.0 |
| prompt rows 1-256 | 21 | 0.71 | 17% | 33.6 | 26.3 / 28.9 | 3,227 | 13.9 |
| 257-896 | 14 | 0.76 | 18% | 53.9 | 28.9 / 30.5 | 5,040 | 13.7 |
| 897-2,048 | 2 | 0.26 | 6% | 127.6 | 59.0 / 59.0 | 2,486 | 6.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.2 / 1.9 / 8.0 | 15.7 / 10.9 / 33.7 | 12.3 / 0.5 / 17.8 | 1.0 | 71.6 / 50.0 / 153.2 | 1.1 / 1.1 / 1.5 | 104.0 / 84.5 / 175.2 |

### Session 2

Session: 22.18 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 92 | 3.72 | 49% | 40.4 | 1.3 / 1.5 | 0 | 43.7 |
| prompt rows 1-256 | 36 | 2.01 | 26% | 56.0 | 25.8 / 30.2 | 2,974 | 59.1 |
| 257-896 | 12 | 1.20 | 16% | 99.7 | 31.3 / 34.9 | 6,621 | 60.5 |
| 897-2,048 | 5 | 0.68 | 9% | 135.6 | 56.6 / 73.1 | 6,885 | 25.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 76 | 19.6 / 3.4 / 59.6 | 57.5 / 36.2 / 126.3 | 78.9 / 4.6 / 285.5 | 1.0 | 75.1 / 52.3 / 140.5 | 6.4 / 2.5 / 3.8 | 237.6 / 133.7 / 573.2 |
| miss | 88 | 16.0 / 3.5 / 46.8 | 61.4 / 55.6 / 117.9 | 59.4 / 0.5 / 285.4 | 1.0 | 110.0 / 110.9 / 138.1 | 2.9 / 2.8 / 4.4 | 249.8 / 171.9 / 573.6 |

### Session 3

Session: 18.11 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 92 | 2.73 | 78% | 29.7 | 1.1 / 1.6 | 0 | 13.9 |
| prompt rows 1-256 | 28 | 0.78 | 22% | 28.0 | 25.9 / 27.9 | 529 | 12.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 2.7 / 1.6 / 7.0 | 19.2 / 20.1 / 23.9 | 14.8 / 6.5 / 36.2 | 1.0 | 25.5 / 25.1 / 29.0 | 1.0 / 1.0 / 1.5 | 63.1 / 52.6 / 87.5 |

### Session 4

Session: 20.83 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 79 | 3.56 | 57% | 45.1 | 1.4 / 1.8 | 0 | 43.5 |
| prompt rows 1-256 | 51 | 2.64 | 42% | 51.8 | 25.2 / 26.2 | 1,002 | 58.3 |
| 257-896 | 1 | 0.09 | 1% | 87.5 | 25.8 / 25.8 | 422 | 18.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 18.5 / 2.6 / 57.2 | 26.9 / 30.4 / 40.1 | 16.6 / 12.6 / 54.3 | 1.0 | 50.2 / 51.8 / 67.7 | 3.3 / 3.1 / 4.6 | 115.5 / 98.5 / 172.9 |

### Session 5

Session: 17.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 83 | 2.67 | 79% | 32.2 | 0.9 / 1.0 | 0 | 13.6 |
| prompt rows 1-256 | 27 | 0.71 | 21% | 26.2 | 24.1 / 25.2 | 529 | 12.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 2.9 / 1.8 / 7.3 | 17.0 / 17.9 / 23.4 | 13.2 / 6.3 / 35.5 | 1.0 | 23.6 / 24.0 / 25.3 | 1.1 / 1.0 / 1.5 | 57.7 / 49.1 / 84.7 |

### Session 6

Session: 21.04 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 82 | 3.70 | 58% | 45.1 | 1.4 / 1.6 | 0 | 42.9 |
| prompt rows 1-256 | 51 | 2.59 | 41% | 50.8 | 24.9 / 26.9 | 1,116 | 55.9 |
| 257-896 | 1 | 0.06 | 1% | 58.6 | 22.3 / 22.3 | 308 | 29.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 57.8 / 2.7 / 197.8 | 28.0 / 29.0 / 44.8 | 13.8 / 3.1 / 54.1 | 1.0 | 43.5 / 43.1 / 57.2 | 7.8 / 3.5 / 5.5 | 150.9 / 121.9 / 278.6 |

### Session 7

Session: 17.97 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 81 | 2.60 | 77% | 32.1 | 1.1 / 1.2 | 0 | 13.6 |
| prompt rows 1-256 | 29 | 0.77 | 23% | 26.6 | 24.8 / 25.6 | 529 | 12.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 3.0 / 1.5 / 8.9 | 17.1 / 18.4 / 24.0 | 11.6 / 6.3 / 35.6 | 1.0 | 23.9 / 24.8 / 25.3 | 1.0 / 1.0 / 1.5 | 56.6 / 47.3 / 85.6 |

### Session 8

Session: 20.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 79 | 3.60 | 57% | 45.5 | 1.4 / 1.5 | 0 | 43.5 |
| prompt rows 1-256 | 52 | 2.65 | 42% | 51.0 | 24.7 / 25.7 | 1,011 | 58.3 |
| 257-896 | 1 | 0.08 | 1% | 77.6 | 22.9 / 22.9 | 413 | 13.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 14.4 / 2.4 / 42.7 | 25.6 / 29.9 / 38.0 | 16.4 / 6.0 / 54.6 | 1.0 | 46.9 / 52.0 / 57.9 | 2.9 / 3.0 / 4.1 | 106.2 / 98.6 / 137.7 |

### Session 9

Session: 18.16 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 84 | 2.65 | 78% | 31.6 | 1.1 / 1.3 | 0 | 13.4 |
| prompt rows 1-256 | 28 | 0.76 | 22% | 27.0 | 25.0 / 26.3 | 529 | 12.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 3.0 / 1.7 / 7.6 | 17.5 / 19.0 / 23.3 | 14.3 / 6.4 / 35.7 | 1.0 | 24.1 / 24.7 / 25.7 | 1.0 / 1.0 / 1.4 | 59.9 / 50.8 / 85.0 |

### Session 10

Session: 20.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 82 | 3.75 | 60% | 45.7 | 1.4 / 1.6 | 0 | 44.6 |
| prompt rows 1-256 | 50 | 2.48 | 39% | 49.5 | 24.8 / 25.6 | 1,028 | 57.9 |
| 257-896 | 1 | 0.07 | 1% | 72.5 | 23.0 / 23.0 | 396 | 13.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 14.1 / 2.4 / 43.6 | 29.7 / 30.1 / 40.3 | 15.9 / 5.6 / 54.0 | 1.0 | 45.3 / 51.3 / 57.1 | 23.6 / 3.7 / 52.2 | 128.7 / 132.7 / 175.7 |

### Session 11

Session: 17.96 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 79 | 2.59 | 77% | 32.8 | 1.1 / 1.3 | 0 | 13.9 |
| prompt rows 1-256 | 29 | 0.77 | 23% | 26.4 | 24.9 / 25.3 | 529 | 12.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 2.9 / 1.6 / 7.8 | 16.8 / 17.0 / 23.5 | 11.2 / 2.7 / 35.4 | 1.0 | 23.8 / 24.7 / 25.3 | 1.0 / 1.0 / 1.4 | 55.7 / 46.7 / 84.1 |

### Session 12

Session: 21.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 87 | 3.88 | 61% | 44.6 | 1.4 / 1.6 | 0 | 43.7 |
| prompt rows 1-256 | 48 | 2.42 | 38% | 50.3 | 25.0 / 26.0 | 1,093 | 57.8 |
| 257-896 | 1 | 0.03 | 0% | 27.7 | 24.0 / 24.0 | 331 | 15.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 16.3 / 2.9 / 50.0 | 26.4 / 29.8 / 39.5 | 13.8 / 6.1 / 54.8 | 1.0 | 48.4 / 51.9 / 57.8 | 3.1 / 3.0 / 4.6 | 108.0 / 106.9 / 150.1 |

### Session 13

Session: 18.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 81 | 2.60 | 78% | 32.1 | 1.2 / 1.3 | 0 | 13.7 |
| prompt rows 1-256 | 27 | 0.74 | 22% | 27.3 | 25.0 / 26.4 | 529 | 12.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 2.9 / 1.5 / 7.9 | 18.1 / 19.9 / 23.8 | 13.8 / 6.3 / 35.8 | 1.0 | 24.0 / 24.6 / 25.7 | 1.0 / 1.0 / 1.5 | 59.8 / 51.7 / 84.7 |

### Session 14

Session: 20.89 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 90 | 3.88 | 61% | 43.2 | 1.4 / 1.6 | 0 | 41.7 |
| prompt rows 1-256 | 47 | 2.40 | 38% | 51.0 | 24.8 / 26.3 | 996 | 56.6 |
| 257-896 | 1 | 0.07 | 1% | 68.7 | 22.3 / 22.3 | 428 | 16.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 53.2 / 2.6 / 165.6 | 26.9 / 29.5 / 39.4 | 15.4 / 8.6 / 54.5 | 1.0 | 45.3 / 47.7 / 57.0 | 4.1 / 3.0 / 4.1 | 145.0 / 122.0 / 259.3 |

### Session 15

Session: 18.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 83 | 2.66 | 78% | 32.1 | 1.1 / 1.3 | 0 | 13.6 |
| prompt rows 1-256 | 28 | 0.74 | 22% | 26.3 | 24.8 / 25.8 | 529 | 12.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 2.9 / 1.7 / 7.6 | 17.0 / 19.1 / 23.7 | 14.3 / 6.4 / 35.7 | 1.0 | 24.4 / 24.7 / 25.9 | 1.0 / 1.0 / 1.4 | 59.6 / 47.9 / 86.5 |

### Session 16

Session: 20.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 78 | 3.43 | 55% | 44.0 | 1.4 / 1.5 | 0 | 42.1 |
| prompt rows 1-256 | 53 | 2.77 | 44% | 52.2 | 24.7 / 25.8 | 978 | 58.6 |
| 257-896 | 1 | 0.08 | 1% | 84.7 | 22.5 / 22.5 | 446 | 14.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 14.9 / 2.6 / 45.4 | 24.5 / 29.0 / 37.1 | 15.3 / 6.0 / 54.5 | 1.0 | 49.1 / 52.5 / 62.6 | 3.0 / 3.1 / 4.4 | 106.8 / 97.3 / 146.9 |

### Session 17

Session: 15.18 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 23 | 0.32 | 43% | 14.0 | 0.6 / 0.7 | 0 | 3.6 |
| prompt rows 1-256 | 8 | 0.22 | 30% | 27.9 | 23.6 / 27.7 | 939 | 1.9 |
| 257-896 | 3 | 0.20 | 27% | 67.8 | 29.2 / 29.5 | 1,902 | 1.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 1.6 / 1.4 / 2.7 | 14.6 / 18.6 / 21.6 | 3.9 / 0.2 / 13.4 | 1.0 | 51.8 / 50.1 / 101.3 | 0.6 / 0.5 / 0.9 | 72.4 / 71.8 / 123.3 |

### Session 18

Session: 133.20 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 4810 | 131.92 | 99% | 27.4 | 1.1 / 1.8 | 0 | 12.4 |
| prompt rows 1-256 | 16 | 1.06 | 1% | 66.0 | 31.3 / 32.2 | 2,280 | 14.0 |
| 257-896 | 1 | 0.07 | 0% | 68.2 | 30.2 / 30.2 | 391 | 15.0 |
| 897-2,048 | 1 | 0.15 | 0% | 154.7 | 55.9 / 55.9 | 1,486 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 4.1 / 1.8 / 9.7 | 27.5 / 27.1 / 32.6 | 17.3 / 1.5 / 40.3 | 1.0 | 97.3 / 61.8 / 153.7 | 8.6 / 3.0 / 25.1 | 154.8 / 188.4 / 190.1 |

## nano's step trace: nano_q7l_on (19 sessions, one per workload)

### Session 0

Session: 15.62 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 47 | 0.49 | 64% | 10.5 | 0.6 / 0.7 | 0 | 3.3 |
| prompt rows 1-256 | 10 | 0.28 | 36% | 28.4 | 28.4 / 35.4 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.4 / 0.7 / 57.1 | 16.7 / 7.1 / 38.2 | 4.4 / 0.3 / 9.9 | 1.0 | 30.1 / 28.7 / 35.6 | 1.6 / 0.7 / 4.8 | 64.3 / 45.9 / 135.7 |

### Session 1

Session: 18.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 154 | 2.75 | 64% | 17.8 | 0.7 / 0.9 | 0 | 14.1 |
| prompt rows 1-256 | 23 | 0.73 | 17% | 31.8 | 26.3 / 28.0 | 3,866 | 14.0 |
| 257-896 | 11 | 0.55 | 13% | 50.2 | 25.5 / 29.0 | 4,401 | 13.7 |
| 897-2,048 | 2 | 0.26 | 6% | 129.5 | 61.7 / 61.7 | 2,486 | 6.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.0 / 1.4 / 9.7 | 14.6 / 12.5 / 21.9 | 14.8 / 17.0 / 18.0 | 1.0 | 69.7 / 49.9 / 154.7 | 0.9 / 0.8 / 1.4 | 102.9 / 82.4 / 180.4 |

### Session 2

Session: 22.30 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 90 | 3.94 | 52% | 43.8 | 1.4 / 1.7 | 0 | 44.5 |
| prompt rows 1-256 | 30 | 1.67 | 22% | 55.6 | 26.7 / 32.2 | 1,958 | 58.6 |
| 257-896 | 14 | 1.25 | 16% | 89.4 | 31.8 / 34.1 | 6,297 | 59.6 |
| 897-2,048 | 6 | 0.77 | 10% | 128.5 | 58.6 / 79.7 | 8,385 | 31.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 66 | 14.0 / 2.1 / 48.1 | 58.6 / 41.7 / 118.6 | 113.6 / 3.2 / 395.2 | 1.0 | 46.1 / 43.0 / 58.1 | 7.9 / 2.7 / 4.0 | 240.2 / 124.2 / 603.2 |
| miss | 98 | 14.4 / 4.5 / 36.0 | 70.4 / 55.1 / 140.8 | 48.5 / 9.1 / 150.2 | 1.0 | 122.2 / 120.4 / 183.3 | 2.5 / 1.9 / 4.5 | 258.1 / 182.5 / 555.5 |

### Session 3

Session: 18.09 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 89 | 2.78 | 80% | 31.2 | 1.1 / 1.8 | 0 | 13.8 |
| prompt rows 1-256 | 25 | 0.70 | 20% | 28.1 | 25.5 / 28.6 | 529 | 12.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 3.0 / 1.7 / 8.3 | 20.3 / 22.9 / 26.3 | 15.9 / 6.8 / 36.2 | 1.0 | 25.5 / 26.1 / 28.7 | 0.9 / 0.9 / 1.3 | 65.7 / 55.8 / 89.7 |

### Session 4

Session: 20.88 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 87 | 3.92 | 62% | 45.1 | 1.5 / 1.8 | 0 | 44.7 |
| prompt rows 1-256 | 46 | 2.31 | 37% | 50.1 | 26.4 / 28.1 | 1,085 | 57.4 |
| 257-896 | 1 | 0.07 | 1% | 69.6 | 23.2 / 23.2 | 339 | 16.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 18.1 / 2.7 / 56.2 | 30.6 / 36.2 / 43.5 | 12.9 / 5.9 / 54.0 | 1.0 | 46.4 / 51.6 / 56.9 | 3.2 / 3.2 / 4.3 | 111.1 / 102.3 / 154.2 |

### Session 5

Session: 18.12 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 83 | 2.68 | 78% | 32.2 | 1.0 / 1.4 | 0 | 13.6 |
| prompt rows 1-256 | 27 | 0.76 | 22% | 28.1 | 25.1 / 28.8 | 529 | 12.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 3.2 / 1.8 / 9.6 | 20.5 / 21.9 / 27.2 | 13.8 / 8.0 / 35.9 | 1.0 | 25.7 / 25.3 / 27.2 | 1.1 / 1.0 / 1.7 | 64.3 / 56.6 / 89.0 |

### Session 6

Session: 20.88 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 86 | 3.82 | 61% | 44.4 | 1.4 / 1.7 | 0 | 43.5 |
| prompt rows 1-256 | 47 | 2.40 | 38% | 51.0 | 26.3 / 27.4 | 1,043 | 57.5 |
| 257-896 | 1 | 0.08 | 1% | 75.8 | 22.8 / 22.8 | 381 | 14.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 15.6 / 2.8 / 47.2 | 29.8 / 35.1 / 43.7 | 16.1 / 6.3 / 54.0 | 1.0 | 47.4 / 51.6 / 57.1 | 3.3 / 3.3 / 4.6 | 112.1 / 105.3 / 156.5 |

### Session 7

Session: 18.14 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 82 | 2.68 | 77% | 32.6 | 1.0 / 1.6 | 0 | 13.7 |
| prompt rows 1-256 | 28 | 0.78 | 23% | 27.8 | 24.9 / 29.3 | 529 | 12.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 3.2 / 2.0 / 8.3 | 19.4 / 21.6 / 26.3 | 15.0 / 6.8 / 35.9 | 1.0 | 25.7 / 25.8 / 27.5 | 1.2 / 1.0 / 1.9 | 64.4 / 54.9 / 89.1 |

### Session 8

Session: 21.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 83 | 3.71 | 59% | 44.6 | 1.4 / 1.7 | 0 | 42.8 |
| prompt rows 1-256 | 49 | 2.57 | 41% | 52.5 | 25.8 / 28.1 | 1,038 | 58.0 |
| 257-896 | 1 | 0.03 | 1% | 34.6 | 25.0 / 25.0 | 386 | 17.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 15.2 / 2.6 / 45.1 | 26.1 / 28.7 / 38.9 | 16.3 / 8.8 / 54.0 | 1.0 | 52.2 / 52.5 / 59.8 | 3.2 / 3.4 / 4.8 | 113.1 / 114.4 / 146.6 |

### Session 9

Session: 18.04 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 77 | 2.46 | 72% | 31.9 | 1.2 / 1.3 | 0 | 13.5 |
| prompt rows 1-256 | 35 | 0.97 | 28% | 27.7 | 25.3 / 26.8 | 529 | 13.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 2.8 / 1.5 / 7.2 | 20.6 / 23.1 / 30.9 | 13.1 / 6.6 / 35.5 | 1.0 | 25.9 / 25.6 / 27.1 | 1.1 / 1.1 / 1.3 | 63.6 / 52.9 / 94.2 |

### Session 10

Session: 21.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 90 | 3.89 | 61% | 43.3 | 1.4 / 2.2 | 0 | 41.6 |
| prompt rows 1-256 | 47 | 2.45 | 39% | 52.2 | 27.3 / 30.8 | 1,056 | 56.7 |
| 257-896 | 1 | 0.02 | 0% | 24.0 | 24.1 / 24.1 | 368 | 24.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 42.4 / 2.4 / 142.9 | 30.1 / 36.0 / 43.8 | 14.7 / 10.7 / 54.2 | 1.0 | 49.6 / 48.3 / 69.6 | 4.0 / 2.9 / 4.2 | 140.8 / 135.5 / 248.0 |

### Session 11

Session: 18.17 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 77 | 2.45 | 72% | 31.8 | 1.0 / 1.2 | 0 | 13.5 |
| prompt rows 1-256 | 34 | 0.94 | 28% | 27.7 | 25.5 / 27.3 | 529 | 12.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 3.7 / 2.0 / 10.3 | 20.8 / 22.8 / 29.9 | 11.3 / 2.1 / 35.8 | 1.0 | 25.6 / 25.8 / 27.4 | 1.1 / 1.1 / 1.4 | 62.5 / 53.0 / 90.2 |

### Session 12

Session: 20.84 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 86 | 3.86 | 61% | 44.9 | 1.5 / 1.7 | 0 | 43.8 |
| prompt rows 1-256 | 45 | 2.33 | 37% | 51.8 | 26.3 / 29.6 | 930 | 57.5 |
| 257-896 | 1 | 0.10 | 2% | 99.1 | 28.4 / 28.4 | 494 | 10.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 15.4 / 3.6 / 44.4 | 31.0 / 35.4 / 43.2 | 16.5 / 4.8 / 54.4 | 1.0 | 54.7 / 52.1 / 74.4 | 4.7 / 3.3 / 4.4 | 122.2 / 109.3 / 163.7 |

### Session 13

Session: 18.06 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 81 | 2.59 | 76% | 31.9 | 1.0 / 1.1 | 0 | 13.7 |
| prompt rows 1-256 | 30 | 0.80 | 24% | 26.8 | 24.8 / 25.7 | 529 | 12.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 2.9 / 1.6 / 8.5 | 20.2 / 22.8 / 27.3 | 14.3 / 6.7 / 35.8 | 1.0 | 25.4 / 25.1 / 27.4 | 1.0 / 1.0 / 1.3 | 63.8 / 54.4 / 89.9 |

### Session 14

Session: 21.06 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 79 | 3.40 | 54% | 43.0 | 1.4 / 1.8 | 0 | 42.7 |
| prompt rows 1-256 | 54 | 2.84 | 45% | 52.6 | 26.4 / 27.5 | 1,075 | 58.0 |
| 257-896 | 1 | 0.08 | 1% | 77.3 | 27.2 / 27.2 | 349 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 14.5 / 3.2 / 44.9 | 37.0 / 38.9 / 59.7 | 15.6 / 11.5 / 54.7 | 1.0 | 46.5 / 50.3 / 53.0 | 3.1 / 3.1 / 4.4 | 116.8 / 116.3 / 166.3 |

### Session 15

Session: 18.13 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 83 | 2.69 | 78% | 32.4 | 1.0 / 1.2 | 0 | 13.6 |
| prompt rows 1-256 | 27 | 0.76 | 22% | 28.0 | 25.1 / 28.9 | 529 | 12.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 2.9 / 1.7 / 8.0 | 19.9 / 20.1 / 26.6 | 14.9 / 6.6 / 35.8 | 1.0 | 26.0 / 25.9 / 29.0 | 1.0 / 1.0 / 1.4 | 64.8 / 55.1 / 89.9 |

### Session 16

Session: 31.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 91 | 4.14 | 66% | 45.5 | 1.4 / 1.7 | 0 | 44.9 |
| prompt rows 1-256 | 42 | 2.11 | 33% | 50.2 | 26.0 / 27.9 | 1,061 | 57.0 |
| 257-896 | 1 | 0.07 | 1% | 67.5 | 22.8 / 22.8 | 363 | 12.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 164 | 15.6 / 3.6 / 45.2 | 29.2 / 31.8 / 42.3 | 20.5 / 16.8 / 55.0 | 1.0 | 42.3 / 44.0 / 53.0 | 3.4 / 3.3 / 5.4 | 110.9 / 116.7 / 162.0 |

### Session 17

Session: 15.47 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 23 | 0.32 | 42% | 13.9 | 0.6 / 0.7 | 0 | 3.5 |
| prompt rows 1-256 | 6 | 0.19 | 24% | 30.9 | 28.0 / 30.2 | 631 | 1.8 |
| 257-896 | 4 | 0.26 | 34% | 64.9 | 29.6 / 32.7 | 2,210 | 1.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 1.8 / 2.0 / 2.8 | 16.6 / 11.9 / 38.6 | 3.0 / 0.2 / 13.4 | 1.0 | 49.0 / 44.4 / 89.7 | 0.7 / 0.6 / 1.0 | 71.1 / 58.3 / 132.1 |

### Session 18

Session: 134.87 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 4669 | 133.60 | 99% | 28.6 | 1.2 / 1.9 | 0 | 12.5 |
| prompt rows 1-256 | 16 | 1.02 | 1% | 64.0 | 30.8 / 34.3 | 2,280 | 14.0 |
| 257-896 | 1 | 0.08 | 0% | 81.8 | 30.6 / 30.6 | 391 | 15.0 |
| 897-2,048 | 1 | 0.16 | 0% | 156.3 | 62.3 / 62.3 | 1,486 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 4.2 / 1.9 / 9.9 | 27.3 / 28.3 / 33.0 | 17.4 / 1.4 / 40.9 | 1.0 | 97.9 / 67.8 / 155.4 | 7.5 / 2.9 / 20.4 | 154.3 / 156.1 / 191.1 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| humaneval_c16_r1 | nano_q7l_off | 3089.4 | - | 0.06 | 4.36 | 87.3 | 5.56 | 2367 | Q16:14 Q10:115 Q6:2231 Q4:44 Q2:1 Q1:83 |
| humaneval_c16_r1 | nano_q7l_on | 3065.5 | - | 0.04 | 4.47 | 82.8 | 5.60 | 2319 | Q16:21 Q10:109 Q6:2189 Q4:32 Q2:12 Q1:295 |
| humaneval_c16_r2 | nano_q7l_off | 3736.1 | - | 0.05 | 3.70 | 64.4 | 8.74 | 1516 | Q16:843 Q10:246 Q6:392 Q4:40 Q3:14 Q2:24 Q1:78 |
| humaneval_c16_r2 | nano_q7l_on | 3807.0 | - | 0.04 | 3.53 | 67.8 | 9.87 | 1354 | Q16:1071 Q10:48 Q6:230 Q4:41 Q2:14 Q1:140 |
| humaneval_c16_r3 | nano_q7l_off | 3888.8 | - | 0.05 | 3.33 | 59.1 | 9.50 | 1406 | Q16:1096 Q6:159 Q4:97 Q3:37 Q2:58 Q1:16 |
| humaneval_c16_r3 | nano_q7l_on | 3859.4 | - | 0.04 | 3.47 | 71.3 | 9.65 | 1391 | Q16:1109 Q6:170 Q4:56 Q3:27 Q2:70 Q1:30 |
| humaneval_c16_r4 | nano_q7l_off | 3931.7 | - | 0.05 | 3.34 | 59.2 | 9.49 | 1418 | Q16:1072 Q6:192 Q4:84 Q3:75 Q2:32 Q1:15 |
| humaneval_c16_r4 | nano_q7l_on | 3838.9 | - | 0.04 | 3.37 | 64.8 | 9.60 | 1402 | Q16:1101 Q6:176 Q4:66 Q3:27 Q2:72 Q1:28 |
| humaneval_c16_r5 | nano_q7l_off | 3858.3 | - | 0.05 | 3.42 | 59.9 | 9.42 | 1416 | Q16:1081 Q6:208 Q4:56 Q3:38 Q2:74 Q1:30 |
| humaneval_c16_r5 | nano_q7l_on | 3838.0 | - | 0.03 | 3.46 | 64.1 | 9.24 | 1444 | Q16:993 Q6:350 Q4:54 Q3:53 Q2:25 Q1:27 |
| humaneval_c16_r6 | nano_q7l_off | 3947.9 | - | 0.05 | 3.30 | 58.2 | 9.62 | 1397 | Q16:1069 Q6:236 Q4:28 Q3:46 Q2:58 Q1:30 |
| humaneval_c16_r6 | nano_q7l_on | 3875.3 | - | 0.03 | 3.42 | 62.3 | 9.40 | 1417 | Q16:1024 Q6:244 Q4:80 Q3:77 Q2:25 Q1:29 |
| humaneval_c16_r7 | nano_q7l_off | 3935.9 | - | 0.05 | 3.32 | 61.6 | 9.95 | 1332 | Q16:1086 Q6:136 Q4:136 Q2:22 Q1:66 |
| humaneval_c16_r7 | nano_q7l_on | 3913.4 | - | 0.03 | 3.25 | 65.0 | 9.39 | 1433 | Q16:1063 Q6:254 Q4:14 Q3:92 Q2:50 Q1:24 |
| humaneval_c16_r8 | nano_q7l_off | 3861.3 | - | 0.05 | 3.31 | 59.4 | 9.65 | 1376 | Q16:1080 Q6:190 Q4:82 Q3:39 Q2:26 Q1:65 |
| humaneval_c16_r8 | nano_q7l_on | 3839.3 | - | 0.04 | 3.37 | 67.2 | 9.54 | 1412 | Q16:1112 Q6:136 Q4:69 Q3:79 Q2:61 Q1:15 |
| humaneval_c64_r1 | nano_q7l_off | 4395.1 | - | 0.05 | 12.18 | 190.3 | 5.26 | 6294 | Q16:13 Q10:133 Q6:5349 Q4:734 Q2:133 Q1:639 |
| humaneval_c64_r1 | nano_q7l_on | 4384.5 | - | 0.04 | 12.23 | 192.1 | 5.49 | 6032 | Q16:20 Q10:393 Q6:5205 Q4:449 Q2:37 Q1:679 |
| humaneval_c64_r2 | nano_q7l_off | 5308.2 | - | 0.05 | 10.14 | 135.5 | 5.44 | 6177 | Q16:72 Q10:419 Q6:5035 Q4:597 Q2:129 Q1:180 |
| humaneval_c64_r2 | nano_q7l_on | 5308.7 | - | 0.03 | 10.21 | 125.8 | 5.48 | 6112 | Q16:84 Q10:395 Q6:5028 Q4:671 Q2:1 Q1:368 |
| humaneval_c64_r3 | nano_q7l_off | 5299.5 | - | 0.05 | 10.02 | 140.1 | 5.51 | 6119 | Q16:93 Q10:434 Q6:5065 Q4:532 Q2:65 Q1:210 |
| humaneval_c64_r3 | nano_q7l_on | 5307.8 | - | 0.03 | 10.18 | 130.9 | 5.42 | 6192 | Q16:68 Q10:450 Q6:4863 Q4:821 Q2:55 Q1:197 |
| humaneval_c64_r4 | nano_q7l_off | 5302.4 | - | 0.05 | 10.21 | 112.8 | 5.42 | 6223 | Q16:71 Q10:448 Q6:4979 Q4:620 Q2:171 Q1:195 |
| humaneval_c64_r4 | nano_q7l_on | 5293.8 | - | 0.06 | 10.14 | 142.8 | 5.51 | 6086 | Q16:83 Q10:482 Q6:5004 Q4:528 Q2:54 Q1:261 |
| humaneval_c64_r5 | nano_q7l_off | 5320.5 | - | 0.05 | 10.00 | 149.4 | 5.34 | 6303 | Q16:63 Q10:428 Q6:4819 Q4:948 Q2:114 Q1:195 |
| humaneval_c64_r5 | nano_q7l_on | 5272.9 | - | 0.03 | 10.05 | 145.2 | 5.48 | 6147 | Q16:77 Q10:440 Q6:4997 Q4:651 Q2:57 Q1:207 |
| humaneval_c64_r6 | nano_q7l_off | 5292.2 | - | 0.05 | 10.11 | 143.6 | 5.40 | 6205 | Q16:67 Q10:401 Q6:4989 Q4:712 Q2:111 Q1:313 |
| humaneval_c64_r6 | nano_q7l_on | 5320.9 | - | 0.03 | 10.08 | 121.7 | 5.45 | 6179 | Q16:64 Q10:495 Q6:4852 Q4:768 Q2:68 Q1:121 |
| humaneval_c64_r7 | nano_q7l_off | 5287.9 | - | 0.05 | 10.09 | 136.0 | 5.43 | 6216 | Q16:89 Q10:396 Q6:4977 Q4:767 Q2:59 Q1:137 |
| humaneval_c64_r7 | nano_q7l_on | 5318.5 | - | 0.03 | 10.12 | 129.6 | 5.53 | 6069 | Q16:59 Q10:439 Q6:5125 Q4:471 Q2:40 Q1:369 |
| humaneval_c64_r8 | nano_q7l_off | 5342.9 | - | 0.05 | 10.17 | 120.5 | 5.48 | 6137 | Q16:62 Q10:412 Q6:5118 Q4:562 Q2:56 Q1:192 |
| humaneval_c64_r8 | nano_q7l_on | 5304.6 | - | 0.06 | 10.15 | 129.1 | 5.41 | 6217 | Q16:62 Q10:456 Q6:5155 Q4:301 Q2:327 Q1:190 |
| math_think_c16 | nano_q7l_off | 3074.5 | - | 0.06 | 4.32 | 180.2 | 6.85 | 59828 | Q16:30633 Q10:1089 Q6:28133 Q1:16 |
| math_think_c16 | nano_q7l_on | 3113.5 | - | 0.04 | 4.43 | 159.5 | 7.15 | 58771 | Q16:35079 Q10:452 Q6:23267 Q2:1 Q1:15 |
| warmup | nano_q7l_off | 678.7 | 1.12x | 0.06 | 3.45 | 44.9 | - | - | - |
| warmup | nano_q7l_off | 677.3 | 1.12x | 0.06 | 3.49 | 73.2 | - | - | - |
| warmup | nano_q7l_on | 607.1 | - | 0.04 | 3.58 | 47.9 | - | - | - |
| warmup | nano_q7l_on | 661.5 | 1.09x | 0.05 | 3.35 | 59.6 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7l_off_humaneval_c16_r1 | 10753 | 0 | 0.0% | 0 | 65 | 0 | 81 / 330 |
| nano_q7l_off_humaneval_c16_r2 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c16_r3 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c16_r4 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c16_r5 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c16_r6 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c16_r7 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c16_r8 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c64_r1 | 26896 | 10416 | 38.7% | 76 | 104 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c64_r2 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c64_r3 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c64_r4 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c64_r5 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c64_r6 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c64_r7 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humaneval_c64_r8 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 185 / 330 |
| nano_q7l_off_humrep | 301613 | 260288 | 86.3% | 1672 | 185 | 0 | 185 / 330 |
| nano_q7l_off_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 227 | 6 / 330 |
| nano_q7l_off_think16 | 6998 | 0 | 0.0% | 0 | 48 | 227 | 6 / 330 |
| nano_q7l_on_humaneval_c16_r1 | 10753 | 0 | 0.0% | 0 | 64 | 0 | 80 / 330 |
| nano_q7l_on_humaneval_c16_r2 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c16_r3 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c16_r4 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c16_r5 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c16_r6 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c16_r7 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c16_r8 | 10753 | 10224 | 95.1% | 64 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c64_r1 | 26896 | 10256 | 38.1% | 66 | 104 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c64_r2 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c64_r3 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c64_r4 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c64_r5 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c64_r6 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c64_r7 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humaneval_c64_r8 | 26896 | 25472 | 94.7% | 164 | 0 | 0 | 184 / 330 |
| nano_q7l_on_humrep | 301613 | 260128 | 86.2% | 1662 | 184 | 0 | 184 / 330 |
| nano_q7l_on_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 227 | 5 / 330 |
| nano_q7l_on_think16 | 6998 | 0 | 0.0% | 0 | 48 | 227 | 5 / 330 |

## What each server logged

### nano_q7l_off

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18855 blocks (301680 tokens, 16.11 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 3.9 s
```

### nano_q7l_on

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18855 blocks (301680 tokens, 16.11 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 122.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 71.2 s
```

