# Run q4q-20261127-164529-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 63 |
| install_venv | 0 | 96 |
| download_w4a | 0 | 107 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 15 |
| tests | 1 | 2266 |
| serve | 0 | 1170 |
| environment | 0 | 5 |

## Tests on the GPU

```text
1 failed, 346 passed, 1 warning in 2263.44s (0:37:43)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4q0 | warmup | True | 549.2 | 53.40 | 152.97 | 0.07 | 35.10 | 3.73 | 198.06 |
| nano_q4q0 | alpaca_c1 | True | 348.7 | 26.63 | 31.02 | 0.06 | 8.39 | 2.75 | 709.24 |
| nano_q4q0 | alpaca_c4 | True | 1023.5 | 44.14 | 66.52 | 0.06 | 10.92 | 3.57 | 909.19 |
| nano_q4q0 | alpaca_c16 | True | 2055.4 | 63.32 | 93.95 | 0.06 | 34.26 | 6.96 | 1587.57 |
| nano_q4q0 | alpaca_c64 | True | 3641.6 | 86.87 | 274.92 | 14.11 | 60.25 | 16.14 | 4125.18 |
| nano_q4q0 | humaneval_c1 | True | 1069.7 | 33.36 | 34.78 | 0.05 | 8.29 | 0.66 | 135.43 |
| nano_q4q0 | humaneval_c4 | True | 2008.4 | 58.03 | 86.40 | 0.05 | 16.94 | 1.29 | 276.06 |
| nano_q4q0 | humaneval_c16 | True | 3064.3 | 115.27 | 223.22 | 0.05 | 49.64 | 4.16 | 980.40 |
| nano_q4q0 | humaneval_c64 | True | 4540.8 | 170.39 | 227.04 | 0.05 | 103.90 | 11.81 | 2587.34 |
| nano_q4q0 | gsm8k_c1 | True | 722.2 | 28.87 | 32.76 | 0.05 | 8.31 | 1.26 | 333.14 |
| nano_q4q0 | gsm8k_c16 | True | 2890.6 | 67.95 | 167.28 | 0.05 | 30.68 | 4.95 | 1311.66 |
| nano_q4q0 | long_c1 | True | 238.0 | 118.10 | 217.06 | 0.07 | 8.52 | 3.20 | 518.57 |
| nano_q4q0 | long_c16 | True | 761.1 | 262.63 | 1810.17 | 8.71 | 132.16 | 17.69 | 2416.98 |
| nano_q4q0 | gsm8k_think_c1 | True | 756.2 | 28.91 | 31.31 | 0.05 | 8.38 | 1.22 | 340.00 |
| nano_q4q0 | gsm8k_think_c16 | True | 3045.3 | 67.56 | 161.16 | 0.05 | 33.84 | 4.58 | 1255.01 |
| nano_q4q | warmup | True | 636.0 | 45.23 | 71.04 | 0.08 | 31.20 | 3.48 | 167.95 |
| nano_q4q | alpaca_c1 | True | 349.5 | 22.06 | 26.54 | 0.07 | 8.47 | 2.75 | 705.32 |
| nano_q4q | alpaca_c4 | True | 1043.5 | 39.92 | 56.06 | 0.07 | 11.45 | 3.52 | 889.26 |
| nano_q4q | alpaca_c16 | True | 2183.6 | 55.97 | 87.59 | 0.06 | 29.13 | 6.55 | 1538.42 |
| nano_q4q | alpaca_c64 | True | 3912.7 | 64.56 | 258.43 | 14.11 | 33.07 | 15.18 | 3927.13 |
| nano_q4q | humaneval_c1 | True | 1112.3 | 27.28 | 31.43 | 0.05 | 8.13 | 0.66 | 129.41 |
| nano_q4q | humaneval_c4 | True | 2093.6 | 57.66 | 77.07 | 0.05 | 16.88 | 1.28 | 287.55 |
| nano_q4q | humaneval_c16 | True | 3117.1 | 119.41 | 231.30 | 0.05 | 46.72 | 4.07 | 965.07 |
| nano_q4q | humaneval_c64 | True | 4513.9 | 158.73 | 232.75 | 0.05 | 105.19 | 11.95 | 2662.51 |
| nano_q4q | gsm8k_c1 | True | 735.8 | 23.15 | 26.97 | 0.05 | 8.19 | 1.26 | 327.56 |
| nano_q4q | gsm8k_c16 | True | 2962.4 | 65.74 | 161.30 | 0.05 | 28.45 | 4.65 | 1222.41 |
| nano_q4q | long_c1 | True | 238.4 | 116.95 | 216.69 | 0.06 | 8.57 | 3.20 | 517.77 |
| nano_q4q | long_c16 | True | 755.2 | 273.65 | 1777.75 | 7.62 | 127.88 | 18.17 | 2433.62 |
| nano_q4q | gsm8k_think_c1 | True | 768.5 | 23.39 | 26.43 | 0.05 | 8.40 | 1.21 | 333.28 |
| nano_q4q | gsm8k_think_c16 | True | 3139.4 | 67.40 | 156.95 | 0.05 | 31.29 | 4.36 | 1213.10 |
| nano_q4q_py | warmup | True | 542.1 | 57.98 | 95.13 | 0.06 | 45.50 | 4.07 | 200.90 |
| nano_q4q_py | alpaca_c64at16 | True | 2021.3 | 64.68 | 106.38 | 0.07 | 42.19 | 7.63 | 1908.49 |

## nano's step trace: nano_q4q0 (15 sessions, one per workload)

### Session 0

Session: 15.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 59% | 10.6 | 0.5 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.36 | 41% | 32.4 | 29.0 / 34.6 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.3 / 0.6 / 56.9 | 21.0 / 8.1 / 56.5 | 4.7 / 0.3 / 10.3 | 1.0 | 33.2 / 29.3 / 55.9 | 0.6 / 0.6 / 0.8 | 70.8 / 52.8 / 145.9 |

### Session 1

Session: 30.36 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1897 | 15.01 | 96% | 7.9 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.62 | 4% | 25.9 | 22.7 / 23.0 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.6 / 0.6 / 0.7 | 1.9 / 0.8 / 5.0 | 0.1 / 0.1 / 0.1 | 1.0 | 23.1 / 23.0 / 23.3 | 0.4 / 0.4 / 0.4 | 26.1 / 25.0 / 29.1 |

### Session 2

Session: 19.71 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 534 | 4.56 | 89% | 8.5 | 0.4 / 0.5 | 0 | 3.8 |
| prompt rows 1-256 | 19 | 0.56 | 11% | 29.7 | 27.2 / 35.2 | 571 | 2.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.6 / 1.7 | 7.2 / 5.4 / 21.8 | 6.0 / 8.4 / 8.5 | 1.0 | 30.4 / 29.0 / 36.8 | 0.5 / 0.5 / 0.8 | 45.1 / 42.3 / 62.1 |

### Session 3

Session: 21.03 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 352 | 4.65 | 75% | 13.2 | 0.6 / 0.6 | 0 | 13.1 |
| prompt rows 1-256 | 45 | 1.49 | 24% | 33.0 | 32.8 / 33.6 | 1,131 | 14.4 |
| 257-896 | 1 | 0.05 | 1% | 52.5 | 34.7 / 34.7 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.1 / 0.6 / 7.5 | 14.1 / 11.0 / 24.6 | 9.3 / 13.2 / 15.2 | 1.0 | 37.0 / 33.1 / 51.6 | 1.0 / 0.9 / 1.7 | 63.5 / 60.7 / 80.3 |

### Session 4

Session: 29.61 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 581 | 11.43 | 77% | 19.7 | 0.8 / 2.1 | 0 | 52.5 |
| prompt rows 1-256 | 106 | 3.27 | 22% | 30.9 | 32.9 / 35.9 | 4,485 | 60.3 |
| 897-2,048 | 1 | 0.16 | 1% | 160.0 | 59.4 / 59.4 | 1,392 | 5.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 7.6 / 1.7 / 28.8 | 20.3 / 19.2 / 30.6 | 8.9 / 1.0 / 25.7 | 1.0 | 68.3 / 37.5 / 158.2 | 3.1 / 2.2 / 6.6 | 108.2 / 80.9 / 217.8 |

### Session 5

Session: 18.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 3.07 | 83% | 8.1 | 0.4 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.64 | 17% | 26.8 | 25.1 / 26.0 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.1 / 1.3 | 4.2 / 4.5 / 4.7 | 0.6 / 0.6 / 0.6 | 1.0 | 25.5 / 25.4 / 26.0 | 0.5 / 0.5 / 0.5 | 31.8 / 32.0 / 32.6 |
| miss | 9 | 1.0 / 1.0 / 1.3 | 3.3 / 4.3 / 4.7 | 0.1 / 0.1 / 0.1 | 1.0 | 25.9 / 25.4 / 29.6 | 0.4 / 0.4 / 0.6 | 30.8 / 31.2 / 32.5 |

### Session 6

Session: 16.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 112 | 1.51 | 72% | 13.4 | 0.5 / 0.6 | 0 | 3.6 |
| prompt rows 1-256 | 14 | 0.42 | 20% | 29.7 | 29.0 / 29.7 | 1,879 | 2.4 |
| 257-896 | 4 | 0.17 | 8% | 42.3 | 35.0 / 35.9 | 1,338 | 1.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.8 / 2.5 / 3.2 | 19.0 / 27.2 / 28.2 | 4.3 / 1.1 / 14.2 | 1.0 | 36.2 / 43.6 / 43.6 | 0.5 / 0.6 / 0.7 | 61.9 / 75.8 / 76.0 |
| miss | 20 | 1.3 / 1.0 / 2.0 | 13.1 / 9.5 / 26.3 | 7.9 / 10.0 / 13.5 | 1.0 | 37.9 / 35.2 / 58.5 | 0.6 / 0.6 / 0.8 | 60.9 / 56.0 / 82.5 |

### Session 7

Session: 19.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 90 | 2.92 | 68% | 32.5 | 0.9 / 2.2 | 0 | 13.6 |
| prompt rows 1-256 | 15 | 0.39 | 9% | 26.2 | 29.1 / 33.0 | 2,176 | 13.7 |
| 257-896 | 16 | 0.83 | 19% | 52.1 | 31.1 / 35.0 | 7,042 | 13.1 |
| 897-2,048 | 1 | 0.15 | 3% | 148.0 | 57.2 / 57.2 | 1,535 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.5 / 1.8 / 10.0 | 20.3 / 21.7 / 24.2 | 15.7 / 0.4 / 35.2 | 1.0 | 76.9 / 62.9 / 147.2 | 0.9 / 0.8 / 1.7 | 117.3 / 110.9 / 175.7 |

### Session 8

Session: 22.12 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 84 | 3.89 | 53% | 46.3 | 1.4 / 1.6 | 0 | 44.6 |
| prompt rows 1-256 | 36 | 2.22 | 30% | 61.6 | 33.5 / 39.1 | 3,420 | 57.4 |
| 257-896 | 12 | 1.14 | 16% | 95.2 | 38.6 / 40.9 | 6,118 | 56.5 |
| 897-2,048 | 1 | 0.12 | 2% | 122.3 | 57.4 / 57.4 | 1,294 | 58.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 24.1 / 22.2 / 54.6 | 26.3 / 28.4 / 43.3 | 18.6 / 17.9 / 56.4 | 1.0 | 49.4 / 57.7 / 59.4 | 4.1 / 3.0 / 5.3 | 122.5 / 142.6 / 155.5 |
| miss | 52 | 2.0 / 1.8 / 3.4 | 48.8 / 52.0 / 78.4 | 14.6 / 0.4 / 55.7 | 1.0 | 89.4 / 91.2 / 118.9 | 3.6 / 4.1 / 4.9 | 158.4 / 155.1 / 196.1 |

### Session 9

Session: 22.71 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.24 | 91% | 8.0 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.68 | 9% | 28.5 | 24.7 / 25.5 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.8 / 1.0 | 1.7 / 0.8 / 4.5 | 0.1 / 0.1 / 0.1 | 1.0 | 25.3 / 25.0 / 25.8 | 0.4 / 0.4 / 0.4 | 28.3 / 27.4 / 30.8 |

### Session 10

Session: 20.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 224 | 4.18 | 79% | 18.7 | 0.6 / 0.8 | 0 | 14.3 |
| prompt rows 1-256 | 31 | 1.00 | 19% | 32.3 | 29.7 / 32.4 | 3,263 | 13.5 |
| 257-896 | 1 | 0.00 | 0% | 4.5 | 31.9 / 31.9 | 301 | 13.0 |
| 897-2,048 | 1 | 0.12 | 2% | 123.1 | 44.1 / 44.1 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.0 / 1.4 / 8.4 | 17.8 / 15.9 / 25.7 | 8.1 / 0.5 / 19.0 | 1.0 | 57.3 / 35.7 / 122.2 | 1.1 / 0.8 / 2.0 | 87.3 / 64.1 / 153.8 |

### Session 11

Session: 27.76 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1204 | 9.68 | 76% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.05 | 0% | 24.9 | 24.4 / 24.4 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 60.6 | 26.6 / 31.6 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.75 | 22% | 114.8 | 61.7 / 63.3 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 6.7 / 6.4 / 8.9 | 1.1 / 1.2 / 1.3 | 0.7 / 0.7 / 0.8 | 1.2 | 122.1 / 106.9 / 168.9 | 0.6 / 0.6 / 0.8 | 131.4 / 116.7 / 180.0 |
| miss | 6 | 7.0 / 7.5 / 9.3 | 1.1 / 1.1 / 1.3 | 0.2 / 0.2 / 0.2 | 1.2 | 117.3 / 120.2 / 145.4 | 0.7 / 0.7 / 0.8 | 126.3 / 127.7 / 155.0 |

### Session 12

Session: 24.89 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 244 | 3.29 | 32% | 13.5 | 0.6 / 0.9 | 0 | 14.5 |
| prompt rows 1-256 | 3 | 0.07 | 1% | 23.6 | 61.0 / 71.6 | 458 | 15.0 |
| 257-896 | 3 | 0.20 | 2% | 65.9 | 82.7 / 82.9 | 1,734 | 14.7 |
| 897-2,048 | 56 | 6.61 | 65% | 118.1 | 65.8 / 75.6 | 77,974 | 12.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 13.3 / 6.1 / 36.9 | 53.9 / 55.8 / 127.9 | 127.6 / 14.1 / 500.9 | 1.4 | 187.1 / 173.3 / 283.5 | 1.0 / 0.9 / 1.5 | 382.9 / 251.4 / 908.4 |
| miss | 20 | 19.7 / 8.4 / 74.3 | 40.0 / 14.6 / 116.4 | 258.0 / 14.0 / 1373.6 | 1.8 | 222.3 / 249.5 / 264.8 | 1.1 / 0.9 / 1.9 | 541.2 / 289.8 / 1784.0 |

### Session 13

Session: 22.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.41 | 91% | 8.1 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.71 | 9% | 29.6 | 24.8 / 25.3 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.0 | 0.8 / 0.8 / 0.9 | 0.1 / 0.1 / 0.1 | 1.0 | 25.3 / 25.1 / 25.6 | 0.4 / 0.4 / 0.5 | 27.4 / 27.4 / 28.0 |

### Session 14

Session: 5.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 230 | 4.28 | 80% | 18.6 | 0.7 / 1.1 | 0 | 14.5 |
| prompt rows 1-256 | 30 | 0.97 | 18% | 32.2 | 30.5 / 34.2 | 3,614 | 13.5 |
| 897-2,048 | 1 | 0.12 | 2% | 119.3 | 57.2 / 57.2 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.5 / 1.1 / 7.3 | 16.9 / 14.0 / 25.7 | 6.8 / 0.7 / 19.1 | 1.0 | 53.9 / 33.3 / 118.2 | 1.3 / 1.0 / 2.8 | 81.4 / 63.9 / 147.2 |

## nano's step trace: nano_q4q (15 sessions, one per workload)

### Session 0

Session: 15.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 65% | 10.7 | 0.6 / 1.9 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.27 | 35% | 24.6 | 22.7 / 29.7 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 2.7 / 0.7 / 14.6 | 11.6 / 8.0 / 24.1 | 4.7 / 0.3 / 10.3 | 1.0 | 25.5 / 23.2 / 30.4 | 0.7 / 0.6 / 1.0 | 45.2 / 43.2 / 65.1 |

### Session 1

Session: 30.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1904 | 15.08 | 97% | 7.9 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.52 | 3% | 21.6 | 17.9 / 19.3 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.7 / 0.6 / 0.8 | 1.8 / 0.8 / 5.1 | 0.1 / 0.1 / 0.1 | 1.0 | 18.6 / 18.2 / 19.6 | 0.4 / 0.4 / 0.4 | 21.5 / 20.5 / 24.3 |

### Session 2

Session: 19.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 535 | 4.58 | 91% | 8.6 | 0.4 / 0.5 | 0 | 3.8 |
| prompt rows 1-256 | 18 | 0.45 | 9% | 24.9 | 22.9 / 29.9 | 571 | 2.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.8 / 0.6 / 1.1 | 7.0 / 5.6 / 16.7 | 5.7 / 8.4 / 8.5 | 1.0 | 25.5 / 23.2 / 31.6 | 0.5 / 0.5 / 0.6 | 39.5 / 38.2 / 51.5 |

### Session 3

Session: 20.54 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 360 | 4.75 | 80% | 13.2 | 0.6 / 0.6 | 0 | 13.2 |
| prompt rows 1-256 | 40 | 1.10 | 19% | 27.6 | 27.9 / 28.7 | 1,131 | 14.2 |
| 257-896 | 1 | 0.05 | 1% | 50.9 | 26.1 / 26.1 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.4 / 0.7 / 8.0 | 12.1 / 10.4 / 20.3 | 8.2 / 13.2 / 15.2 | 1.0 | 32.2 / 28.2 / 50.1 | 0.9 / 0.8 / 1.5 | 55.8 / 53.7 / 74.3 |

### Session 4

Session: 28.51 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 784 | 11.76 | 85% | 15.0 | 0.7 / 2.0 | 0 | 56.5 |
| prompt rows 1-256 | 115 | 1.91 | 14% | 16.6 | 23.8 / 28.6 | 4,261 | 60.3 |
| 257-896 | 1 | 0.05 | 0% | 53.6 | 26.4 / 26.4 | 385 | 35.0 |
| 897-2,048 | 1 | 0.10 | 1% | 97.4 | 52.8 / 52.8 | 1,231 | 11.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 7.8 / 1.4 / 29.7 | 13.0 / 11.3 / 21.0 | 1.8 / 0.4 / 1.4 | 1.0 | 62.8 / 38.5 / 150.4 | 2.1 / 1.5 / 4.2 | 87.4 / 60.2 / 201.1 |

### Session 5

Session: 18.25 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 3.06 | 86% | 8.1 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.51 | 14% | 21.2 | 19.0 / 19.6 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.0 / 1.0 / 1.2 | 4.3 / 4.5 / 4.9 | 0.5 / 0.5 / 0.6 | 1.0 | 19.7 / 19.3 / 22.4 | 0.4 / 0.4 / 0.5 | 26.0 / 25.8 / 28.6 |
| miss | 9 | 1.0 / 0.9 / 1.4 | 3.3 / 4.3 / 5.1 | 0.1 / 0.1 / 0.1 | 1.0 | 20.7 / 19.4 / 27.5 | 0.4 / 0.4 / 0.5 | 25.5 / 25.4 / 30.2 |

### Session 6

Session: 16.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 111 | 1.51 | 75% | 13.6 | 0.6 / 0.7 | 0 | 3.7 |
| prompt rows 1-256 | 14 | 0.34 | 17% | 24.2 | 22.8 / 23.5 | 1,833 | 2.4 |
| 257-896 | 4 | 0.17 | 9% | 43.5 | 30.6 / 32.8 | 1,384 | 1.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.3 / 1.6 / 1.8 | 14.5 / 19.8 / 20.6 | 4.4 / 1.1 / 14.5 | 1.0 | 33.6 / 44.3 / 44.3 | 0.7 / 0.7 / 1.0 | 54.4 / 67.9 / 68.3 |
| miss | 20 | 1.1 / 1.0 / 1.5 | 12.6 / 9.6 / 19.2 | 6.9 / 13.3 / 13.6 | 1.0 | 33.9 / 35.0 / 51.5 | 0.6 / 0.6 / 0.8 | 55.2 / 57.6 / 71.1 |

### Session 7

Session: 19.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 89 | 2.93 | 70% | 32.9 | 1.1 / 2.2 | 0 | 13.7 |
| prompt rows 1-256 | 11 | 0.28 | 7% | 25.3 | 23.1 / 24.7 | 1,657 | 13.3 |
| 257-896 | 15 | 0.86 | 20% | 57.1 | 26.9 / 31.7 | 7,562 | 12.8 |
| 897-2,048 | 1 | 0.15 | 4% | 152.1 | 57.3 / 57.3 | 1,534 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.8 / 2.2 / 10.0 | 19.1 / 19.9 / 23.1 | 20.6 / 0.6 / 35.2 | 1.0 | 76.4 / 66.2 / 151.2 | 1.1 / 1.0 / 1.6 | 121.0 / 110.2 / 176.3 |

### Session 8

Session: 22.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 106 | 4.73 | 64% | 44.6 | 1.4 / 1.6 | 0 | 45.2 |
| prompt rows 1-256 | 28 | 1.27 | 17% | 45.4 | 26.5 / 33.7 | 2,249 | 55.3 |
| 257-896 | 14 | 1.30 | 17% | 92.5 | 32.9 / 35.1 | 7,405 | 56.1 |
| 897-2,048 | 1 | 0.11 | 2% | 112.6 | 51.0 / 51.0 | 1,178 | 59.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 18.6 / 18.4 / 42.1 | 23.5 / 26.3 / 36.0 | 22.5 / 13.8 / 56.2 | 1.0 | 41.5 / 47.8 / 49.0 | 4.9 / 2.4 / 4.6 | 111.0 / 103.5 / 157.1 |
| miss | 52 | 2.0 / 1.9 / 3.2 | 43.5 / 32.9 / 77.2 | 13.3 / 0.5 / 55.0 | 1.0 | 92.9 / 96.3 / 120.6 | 3.1 / 3.6 / 4.7 | 154.8 / 157.2 / 198.4 |

### Session 9

Session: 22.42 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.23 | 93% | 8.0 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.54 | 7% | 22.7 | 19.1 / 19.3 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.8 / 1.0 | 1.7 / 0.8 / 4.6 | 0.1 / 0.1 / 0.1 | 1.0 | 19.5 / 19.4 / 19.6 | 0.4 / 0.4 / 0.5 | 22.5 / 21.6 / 25.3 |

### Session 10

Session: 19.98 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 229 | 4.24 | 82% | 18.5 | 0.6 / 0.8 | 0 | 14.0 |
| prompt rows 1-256 | 31 | 0.79 | 15% | 25.6 | 23.0 / 24.2 | 3,263 | 13.6 |
| 257-896 | 1 | 0.01 | 0% | 11.0 | 25.0 / 25.0 | 301 | 13.0 |
| 897-2,048 | 1 | 0.12 | 2% | 123.4 | 38.0 / 38.0 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.0 / 1.1 / 9.7 | 13.8 / 13.3 / 18.4 | 9.3 / 0.5 / 19.0 | 1.0 | 54.1 / 45.6 / 122.6 | 1.1 / 0.8 / 2.0 | 81.2 / 62.1 / 147.4 |

### Session 11

Session: 27.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1204 | 9.68 | 77% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.04 | 0% | 19.5 | 19.0 / 19.0 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 60.5 | 21.3 / 25.9 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.74 | 22% | 114.1 | 56.1 / 57.5 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 6.8 / 6.4 / 9.1 | 1.1 / 1.0 / 1.3 | 0.7 / 0.7 / 0.8 | 1.2 | 121.3 / 105.7 / 168.5 | 0.6 / 0.6 / 0.7 | 130.4 / 114.2 / 179.7 |
| miss | 6 | 6.5 / 6.7 / 7.5 | 1.0 / 1.0 / 1.2 | 0.2 / 0.2 / 0.3 | 1.2 | 116.5 / 119.8 / 140.6 | 0.6 / 0.7 / 0.7 | 124.8 / 127.5 / 150.0 |

### Session 12

Session: 24.87 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 243 | 3.15 | 31% | 13.0 | 0.6 / 0.8 | 0 | 14.7 |
| prompt rows 1-256 | 4 | 0.12 | 1% | 30.9 | 71.4 / 74.8 | 822 | 14.5 |
| 257-896 | 5 | 0.40 | 4% | 79.4 | 32.5 / 89.1 | 3,230 | 14.6 |
| 897-2,048 | 54 | 6.44 | 64% | 119.2 | 61.7 / 98.9 | 76,114 | 12.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 14.8 / 6.2 / 48.5 | 44.8 / 22.0 / 120.9 | 148.5 / 14.3 / 616.9 | 1.5 | 201.8 / 234.9 / 307.5 | 1.0 / 0.9 / 1.5 | 410.9 / 267.5 / 1140.1 |
| miss | 20 | 19.4 / 9.6 / 79.6 | 51.3 / 51.9 / 118.5 | 217.0 / 14.8 / 1233.8 | 1.6 | 218.3 / 240.6 / 361.0 | 0.9 / 0.8 / 1.3 | 507.0 / 288.9 / 1751.0 |

### Session 13

Session: 22.64 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.41 | 93% | 8.1 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.58 | 7% | 24.1 | 19.4 / 19.8 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.0 | 0.8 / 0.8 / 0.8 | 0.1 / 0.1 / 0.1 | 1.0 | 19.9 / 19.7 / 20.1 | 0.4 / 0.4 / 0.4 | 22.0 / 21.8 / 22.3 |

### Session 14

Session: 5.20 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 222 | 4.11 | 79% | 18.5 | 0.7 / 0.8 | 0 | 14.2 |
| prompt rows 1-256 | 29 | 0.85 | 16% | 29.3 | 28.3 / 29.2 | 2,659 | 13.8 |
| 257-896 | 3 | 0.13 | 2% | 41.8 | 28.0 / 29.0 | 923 | 11.0 |
| 897-2,048 | 1 | 0.12 | 2% | 120.7 | 53.5 / 53.5 | 1,087 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.1 / 8.2 | 15.6 / 13.8 / 23.5 | 7.9 / 0.6 / 19.1 | 1.0 | 52.1 / 31.1 / 119.6 | 1.2 / 1.1 / 2.0 | 79.5 / 64.3 / 142.3 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4q | 349.5 | - | 0.07 | 2.75 | 22.1 | 2.89 | 1898 | Q16:1062 Q10:842 |
| alpaca_c1 | nano_q4q0 | 348.7 | - | 0.06 | 2.75 | 26.6 | 2.90 | 1891 | Q16:979 Q10:918 |
| alpaca_c16 | nano_q4q | 2183.6 | - | 0.06 | 6.55 | 56.0 | 2.52 | 5012 | Q10:3 Q6:34 Q4:2472 Q3:2530 Q2:13 Q1:277 |
| alpaca_c16 | nano_q4q0 | 2055.4 | - | 0.06 | 6.96 | 63.3 | 2.50 | 5026 | Q6:17 Q4:2548 Q3:2500 Q1:201 |
| alpaca_c4 | nano_q4q | 1043.5 | - | 0.07 | 3.52 | 39.9 | 2.59 | 2007 | Q16:1 Q10:25 Q6:30 Q4:1967 Q3:1 Q1:47 |
| alpaca_c4 | nano_q4q0 | 1023.5 | - | 0.06 | 3.57 | 44.1 | 2.59 | 2010 | Q16:1 Q10:21 Q6:35 Q4:1970 Q3:1 Q1:53 |
| alpaca_c64 | nano_q4q | 3912.7 | - | 14.11 | 15.18 | 64.6 | 2.06 | 2588 | Q10:8 Q6:2 Q4:793 Q3:62 Q2:1735 Q1:48720 |
| alpaca_c64 | nano_q4q0 | 3641.6 | - | 14.11 | 16.14 | 86.9 | 1.91 | 19085 | Q10:8 Q6:13 Q4:554 Q3:3688 Q2:14898 Q1:17714 |
| alpaca_c64at16 | nano_q4q_py | 2021.3 | - | 0.07 | 7.63 | 64.7 | 2.39 | 21282 | Q16:2 Q6:210 Q4:7769 Q3:13454 Q2:1 Q1:3035 |
| gsm8k_c1 | nano_q4q | 735.8 | - | 0.05 | 1.26 | 23.1 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q4q0 | 722.2 | - | 0.05 | 1.26 | 28.9 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q4q | 2962.4 | - | 0.05 | 4.65 | 65.7 | 4.71 | 3183 | Q16:27 Q10:46 Q6:3136 Q4:15 Q2:1 Q1:420 |
| gsm8k_c16 | nano_q4q0 | 2890.6 | - | 0.05 | 4.95 | 68.0 | 4.70 | 3200 | Q16:27 Q10:46 Q6:3164 Q2:1 Q1:404 |
| gsm8k_think_c1 | nano_q4q | 768.5 | - | 0.05 | 1.21 | 23.4 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q4q0 | 756.2 | - | 0.05 | 1.22 | 28.9 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q4q | 3139.4 | - | 0.05 | 4.36 | 67.4 | 4.68 | 3508 | Q16:32 Q10:58 Q6:3344 Q4:69 Q3:25 Q2:11 Q1:54 |
| gsm8k_think_c16 | nano_q4q0 | 3045.3 | - | 0.05 | 4.58 | 67.6 | 4.66 | 3479 | Q16:26 Q10:47 Q6:3420 Q4:13 Q3:13 Q1:232 |
| humaneval_c1 | nano_q4q | 1112.3 | - | 0.05 | 0.66 | 27.3 | 11.26 | 356 | Q16:374 Q10:3 |
| humaneval_c1 | nano_q4q0 | 1069.7 | - | 0.05 | 0.66 | 33.4 | 11.26 | 356 | Q16:373 Q10:4 |
| humaneval_c16 | nano_q4q | 3117.1 | - | 0.05 | 4.07 | 119.4 | 10.92 | 1195 | Q16:1216 Q6:15 Q2:12 Q1:312 |
| humaneval_c16 | nano_q4q0 | 3064.3 | - | 0.05 | 4.16 | 115.3 | 11.06 | 1173 | Q16:1221 Q1:417 |
| humaneval_c4 | nano_q4q | 2093.6 | - | 0.05 | 1.28 | 57.7 | 10.61 | 400 | Q16:409 Q6:4 Q4:3 Q2:2 Q1:30 |
| humaneval_c4 | nano_q4q0 | 2008.4 | - | 0.05 | 1.29 | 58.0 | 10.88 | 386 | Q16:400 Q6:5 Q1:34 |
| humaneval_c64 | nano_q4q | 4513.9 | - | 0.05 | 11.95 | 158.7 | 5.48 | 5948 | Q16:63 Q10:63 Q6:5766 Q4:59 Q2:93 Q1:1143 |
| humaneval_c64 | nano_q4q0 | 4540.8 | - | 0.05 | 11.81 | 170.4 | 5.56 | 5991 | Q16:133 Q10:63 Q6:5751 Q4:118 Q2:1 Q1:482 |
| long_c1 | nano_q4q | 238.4 | - | 0.06 | 3.20 | 117.0 | 2.57 | 1180 | Q16:1204 |
| long_c1 | nano_q4q0 | 238.0 | - | 0.07 | 3.20 | 118.1 | 2.57 | 1180 | Q16:1204 |
| long_c16 | nano_q4q | 755.2 | - | 7.62 | 18.17 | 273.6 | 2.11 | 2993 | Q16:4 Q6:2 Q4:53 Q3:2932 Q2:39 Q1:1319 |
| long_c16 | nano_q4q0 | 761.1 | - | 8.71 | 17.69 | 262.6 | 2.10 | 3154 | Q16:8 Q4:86 Q3:3044 Q2:62 Q1:1118 |
| warmup | nano_q4q | 636.0 | 1.16x | 0.08 | 3.48 | 45.2 | - | - | - |
| warmup | nano_q4q0 | 549.2 | - | 0.07 | 3.73 | 53.4 | - | - | - |
| warmup | nano_q4q_py | 542.1 | 0.99x | 0.06 | 4.07 | 58.0 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4q0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4q0_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4q0_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4q0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4q0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4q0_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4q0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4q0_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4q0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q4q0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4q0_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4q0_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4q0_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4q0_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4q0_spec | 179669 | 17360 | 9.7% | 193 | 908 | 732 | 176 / 176 |
| nano_q4q_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4q_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4q_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4q_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4q_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4q_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4q_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4q_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4q_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q4q_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4q_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4q_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4q_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4q_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4q_py_alpaca_c64at16 | 5877 | 0 | 0.0% | 0 | 256 | 96 | 176 / 176 |
| nano_q4q_py_one_alpaca_c64_at16 | 6298 | 0 | 0.0% | 0 | 272 | 96 | 176 / 176 |
| nano_q4q_spec | 179669 | 17360 | 9.7% | 193 | 908 | 732 | 176 / 176 |

## What each server logged

### nano_q4q0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 6.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 100.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 47.0 s
WARNING:src.serving.nano_vllm.compile_log:nano-vLLM: Triton compiled _copy_slots_kernel after the warm-up (7 ms): _copy_slots_kernel[num_warps=4, num_ctas=1, num_stages=3, enable_fp_fusion=True, launch_cooperative_grid=False](pool_ptr: ()
```

### nano_q4q

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.0 s
WARNING:src.serving.nano_vllm.compile_log:nano-vLLM: Triton compiled _copy_slots_kernel after the warm-up (2 ms): _copy_slots_kernel[num_warps=4, num_ctas=1, num_stages=3, enable_fp_fusion=True, launch_cooperative_grid=False](pool_ptr: ()
```

### nano_q4q_py

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.0 s
WARNING:src.serving.nano_vllm.compile_log:nano-vLLM: Triton compiled _copy_slots_kernel after the warm-up (3 ms): _copy_slots_kernel[num_warps=4, num_ctas=1, num_stages=3, enable_fp_fusion=True, launch_cooperative_grid=False](pool_ptr: ()
```

