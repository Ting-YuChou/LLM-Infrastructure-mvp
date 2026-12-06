# Run q4n-20261126-030234-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 63 |
| download_w4a | 0 | 96 |
| download_bf16 | 0 | 105 |
| install_venv | 0 | 121 |
| nano_deps | 0 | 14 |
| tests | 1 | 59 |
| serve | 0 | 1683 |
| environment | 0 | 4 |

## Tests on the GPU

```text
2 failed, 66 passed in 57.18s
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4n0 | warmup | True | 503.2 | 60.82 | 174.77 | 0.05 | 52.24 | 4.15 | 221.76 |
| nano_q4n0 | fewshot_c16 | True | 1920.8 | 109.96 | 538.30 | 0.08 | 66.68 | 6.25 | 869.08 |
| nano_q4n0 | fewshot_c64 | True | 3334.2 | 214.54 | 672.81 | 0.05 | 147.05 | 16.17 | 2083.91 |
| nano_q4n0 | docqa_c16 | True | 1149.6 | 130.53 | 3846.71 | 0.05 | 130.58 | 8.07 | 2013.23 |
| nano_q4n0 | docqa_c64 | True | 2130.7 | 168.32 | 10054.38 | 0.07 | 146.94 | 18.54 | 4819.84 |
| nano_q4n0 | warmup | True | 520.8 | 61.67 | 92.58 | 0.05 | 49.35 | 4.91 | 209.75 |
| nano_q4n0 | alpaca_c16 | True | 1940.3 | 74.89 | 105.35 | 0.05 | 57.45 | 7.09 | 1705.10 |
| nano_q4n0 | alpaca_c64 | True | 3501.4 | 114.89 | 296.24 | 7.89 | 79.39 | 16.91 | 4252.77 |
| nano_q4n0 | humaneval_c16 | True | 2758.6 | 99.31 | 259.20 | 0.05 | 64.08 | 4.96 | 1086.16 |
| nano_q4n0 | humaneval_c64 | True | 4347.1 | 235.40 | 660.20 | 0.05 | 136.70 | 11.90 | 2705.99 |
| nano_q4n0 | gsm8k_c16 | True | 2824.6 | 101.47 | 173.96 | 0.05 | 61.26 | 4.98 | 1323.64 |
| nano_q4n0 | long_c16 | True | 744.1 | 259.19 | 1840.87 | 7.48 | 144.16 | 18.17 | 2498.25 |
| nano_q4n0 | gsm8k_think_c16 | True | 2872.1 | 88.34 | 180.21 | 0.05 | 59.93 | 4.86 | 1348.81 |
| nano_q4n | warmup | True | 549.6 | 56.49 | 92.82 | 0.06 | 41.11 | 4.11 | 196.16 |
| nano_q4n | fewshot_c16 | True | 2040.7 | 82.25 | 512.66 | 0.05 | 43.35 | 6.01 | 827.29 |
| nano_q4n | fewshot_c64 | True | 3395.3 | 146.82 | 660.16 | 0.05 | 95.59 | 16.41 | 1984.12 |
| nano_q4n | docqa_c16 | True | 1161.7 | 118.80 | 3837.82 | 0.05 | 128.90 | 7.88 | 1929.96 |
| nano_q4n | docqa_c64 | True | 2149.8 | 121.92 | 9987.16 | 16.78 | 140.71 | 18.67 | 4862.76 |
| nano_q4n | warmup | True | 574.7 | 60.10 | 87.67 | 0.05 | 35.98 | 4.22 | 184.95 |
| nano_q4n | alpaca_c16 | True | 2029.5 | 68.82 | 101.96 | 0.09 | 40.44 | 6.89 | 1605.15 |
| nano_q4n | alpaca_c64 | True | 3546.8 | 90.47 | 266.03 | 14.10 | 45.64 | 16.55 | 4238.56 |
| nano_q4n | humaneval_c16 | True | 2879.9 | 93.04 | 242.95 | 0.05 | 45.17 | 4.71 | 1027.56 |
| nano_q4n | humaneval_c64 | True | 4398.7 | 201.40 | 648.85 | 0.05 | 114.30 | 12.24 | 2721.54 |
| nano_q4n | gsm8k_c16 | True | 2908.8 | 77.87 | 172.01 | 0.05 | 40.48 | 4.82 | 1264.02 |
| nano_q4n | long_c16 | True | 746.5 | 240.39 | 1832.36 | 7.56 | 142.36 | 18.12 | 2481.98 |
| nano_q4n | gsm8k_think_c16 | True | 2937.4 | 78.64 | 179.43 | 0.05 | 40.61 | 4.77 | 1308.22 |
| nano_q4n0b | warmup | True | 557.6 | 57.20 | 93.17 | 0.05 | 49.36 | 4.02 | 193.87 |
| nano_q4n0b | fewshot_c16 | True | 1937.3 | 96.17 | 512.37 | 0.05 | 64.40 | 6.21 | 858.20 |
| nano_q4n0b | fewshot_c64 | True | 3364.0 | 208.04 | 655.52 | 0.05 | 152.32 | 16.29 | 2064.31 |
| nano_q4n0b | docqa_c16 | True | 1145.7 | 126.25 | 3843.51 | 0.05 | 130.31 | 8.18 | 1992.78 |
| nano_q4n0b | docqa_c64 | True | 2168.7 | 162.66 | 9765.73 | 0.06 | 141.81 | 18.19 | 4743.44 |

## nano's step trace: nano_q4n0 (13 sessions, one per workload)

### Session 0

Session: 16.36 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 53% | 10.6 | 0.5 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.45 | 47% | 40.6 | 36.1 / 46.8 | 421 | 2.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.5 / 0.8 / 57.3 | 21.0 / 7.1 / 52.4 | 6.4 / 8.7 / 10.0 | 1.0 | 41.4 / 41.8 / 53.7 | 3.3 / 2.7 / 6.2 | 83.6 / 58.4 / 169.8 |

### Session 1

Session: 20.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 112 | 2.10 | 50% | 18.8 | 1.2 / 1.4 | 0 | 12.4 |
| prompt rows 1-256 | 36 | 1.62 | 38% | 45.1 | 41.1 / 46.8 | 3,111 | 13.8 |
| 257-896 | 1 | 0.07 | 2% | 67.0 | 42.0 / 42.0 | 452 | 9.0 |
| 897-2,048 | 3 | 0.45 | 11% | 149.7 | 66.2 / 77.0 | 4,606 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 21.6 / 11.7 / 61.5 | 43.0 / 30.7 / 107.2 | 58.2 / 19.9 / 164.3 | 1.0 | 61.3 / 43.3 / 134.0 | 8.4 / 6.6 / 14.5 | 192.6 / 103.2 / 524.2 |
| miss | 1 | 9.2 / 9.2 / 9.2 | 1.1 / 1.1 / 1.1 | 0.2 / 0.2 / 0.2 | 2.0 | 306.2 / 306.2 / 306.2 | 1.0 / 1.0 / 1.0 | 317.7 / 317.7 / 317.7 |

### Session 2

Session: 25.53 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 102 | 4.15 | 42% | 40.7 | 1.6 / 2.1 | 0 | 39.9 |
| prompt rows 1-256 | 62 | 3.96 | 40% | 63.8 | 42.0 / 43.2 | 7,886 | 57.0 |
| 257-896 | 19 | 1.57 | 16% | 82.5 | 45.8 / 47.7 | 7,325 | 49.1 |
| 897-2,048 | 2 | 0.29 | 3% | 143.3 | 69.0 / 69.0 | 2,716 | 33.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 69.1 / 20.9 / 258.3 | 48.5 / 38.4 / 99.7 | 19.9 / 6.2 / 62.7 | 1.0 | 84.3 / 69.3 / 155.3 | 26.9 / 16.6 / 67.7 | 248.7 / 193.5 / 508.0 |

### Session 3

Session: 27.93 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 246 | 4.72 | 43% | 19.2 | 0.8 / 1.0 | 0 | 14.3 |
| prompt rows 1-256 | 32 | 1.37 | 12% | 42.9 | 40.5 / 41.9 | 1,640 | 14.2 |
| 257-896 | 3 | 0.26 | 2% | 86.9 | 44.9 / 50.1 | 2,045 | 14.7 |
| 897-2,048 | 36 | 4.66 | 42% | 129.3 | 72.4 / 79.8 | 54,267 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 14.3 / 11.6 / 24.6 | 33.0 / 19.6 / 109.2 | 13.4 / 18.6 / 23.3 | 1.1 | 71.5 / 41.1 / 133.3 | 7.8 / 5.4 / 7.8 | 140.0 / 102.0 / 289.4 |
| miss | 16 | 90.2 / 93.0 / 160.7 | 73.6 / 84.1 / 125.2 | 1614.6 / 1760.0 / 3187.2 | 2.9 | 376.8 / 388.9 / 480.0 | 34.3 / 3.2 / 130.0 | 2189.6 / 2431.4 / 3736.8 |

### Session 4

Session: 41.90 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 331 | 10.33 | 39% | 31.2 | 1.7 / 2.5 | 0 | 57.9 |
| prompt rows 1-256 | 115 | 6.30 | 24% | 54.7 | 42.8 / 44.2 | 5,626 | 60.7 |
| 257-896 | 1 | 0.12 | 0% | 121.4 | 46.3 / 46.3 | 838 | 63.0 |
| 897-2,048 | 76 | 10.02 | 37% | 131.8 | 72.2 / 79.8 | 114,264 | 20.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 93.7 / 22.8 / 456.3 | 41.3 / 29.9 / 84.9 | 1203.1 / 4.3 / 7991.7 | 1.1 | 72.1 / 53.3 / 141.1 | 22.2 / 14.3 / 28.8 | 1432.4 / 149.2 / 8815.9 |
| miss | 32 | 186.3 / 192.6 / 326.7 | 66.2 / 67.3 / 113.0 | 3563.0 / 3668.5 / 6645.2 | 3.0 | 409.0 / 395.4 / 485.2 | 44.7 / 4.6 / 137.1 | 4269.3 / 4440.4 / 7465.4 |

### Session 5

Session: 15.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 52 | 0.53 | 54% | 10.1 | 0.5 / 1.8 | 0 | 3.1 |
| prompt rows 1-256 | 12 | 0.45 | 46% | 37.5 | 35.9 / 42.1 | 421 | 1.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 1.1 / 1.0 / 1.8 | 15.8 / 7.6 / 39.2 | 5.4 / 7.9 / 10.0 | 1.0 | 37.8 / 36.3 / 43.5 | 2.1 / 2.5 / 3.1 | 62.2 / 59.8 / 77.2 |

### Session 6

Session: 21.60 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 355 | 4.66 | 71% | 13.1 | 0.6 / 0.8 | 0 | 12.8 |
| prompt rows 1-256 | 45 | 1.81 | 28% | 40.3 | 39.6 / 40.7 | 1,131 | 14.3 |
| 257-896 | 1 | 0.06 | 1% | 56.6 | 46.0 / 46.0 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.3 / 0.7 / 7.8 | 15.8 / 10.2 / 28.9 | 10.0 / 13.1 / 15.0 | 1.0 | 43.5 / 40.1 / 55.4 | 4.4 / 5.1 / 6.4 | 76.0 / 71.7 / 91.2 |

### Session 7

Session: 30.48 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 487 | 10.55 | 68% | 21.7 | 1.0 / 1.4 | 0 | 50.1 |
| prompt rows 1-256 | 114 | 4.74 | 31% | 41.6 | 40.0 / 41.1 | 4,415 | 60.1 |
| 897-2,048 | 1 | 0.18 | 1% | 181.5 | 68.6 / 68.6 | 1,462 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 6.9 / 1.6 / 27.0 | 26.5 / 21.7 / 55.7 | 10.9 / 1.6 / 32.7 | 1.0 | 74.0 / 40.8 / 179.1 | 13.2 / 9.7 / 17.7 | 131.6 / 108.9 / 234.4 |

### Session 8

Session: 19.98 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 141 | 2.66 | 56% | 18.8 | 0.7 / 0.9 | 0 | 13.6 |
| prompt rows 1-256 | 33 | 1.36 | 28% | 41.2 | 40.3 / 41.2 | 5,181 | 13.8 |
| 257-896 | 11 | 0.62 | 13% | 56.0 | 41.0 / 44.8 | 4,263 | 13.4 |
| 897-2,048 | 1 | 0.14 | 3% | 142.2 | 69.0 / 69.0 | 1,309 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 8.6 / 1.7 / 7.8 | 29.6 / 25.8 / 55.2 | 8.0 / 0.5 / 19.2 | 1.0 | 63.3 / 43.4 / 141.2 | 8.0 / 6.3 / 10.8 | 117.4 / 95.2 / 176.1 |

### Session 9

Session: 22.79 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 88 | 3.52 | 46% | 40.0 | 1.4 / 1.7 | 0 | 40.9 |
| prompt rows 1-256 | 34 | 1.94 | 25% | 56.9 | 36.3 / 42.0 | 1,553 | 58.6 |
| 257-896 | 16 | 1.45 | 19% | 90.5 | 46.2 / 50.8 | 6,819 | 55.4 |
| 897-2,048 | 6 | 0.80 | 10% | 132.8 | 64.3 / 73.1 | 8,012 | 34.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 82 | 15.6 / 3.8 / 45.4 | 30.9 / 25.2 / 55.7 | 100.6 / 4.7 / 366.8 | 1.0 | 93.5 / 52.9 / 165.7 | 33.8 / 21.9 / 141.0 | 274.4 / 169.2 / 606.1 |
| miss | 82 | 12.3 / 3.8 / 34.1 | 54.6 / 45.9 / 103.6 | 81.1 / 0.8 / 297.4 | 1.0 | 116.0 / 99.8 / 165.7 | 22.8 / 15.3 / 41.5 | 286.8 / 219.4 / 513.0 |

### Session 10

Session: 20.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 213 | 3.84 | 71% | 18.0 | 0.8 / 0.9 | 0 | 13.8 |
| prompt rows 1-256 | 35 | 1.43 | 26% | 40.8 | 39.8 / 41.4 | 3,239 | 13.4 |
| 257-896 | 1 | 0.04 | 1% | 43.4 | 41.2 / 41.2 | 325 | 12.0 |
| 897-2,048 | 1 | 0.13 | 2% | 126.5 | 51.0 / 51.0 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.9 / 1.3 / 8.6 | 27.4 / 21.4 / 54.0 | 7.9 / 0.6 / 18.8 | 1.0 | 60.2 / 40.5 / 125.4 | 6.6 / 5.4 / 9.8 | 105.0 / 98.5 / 159.6 |

### Session 11

Session: 25.60 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 282 | 3.28 | 31% | 11.6 | 0.7 / 1.0 | 0 | 14.5 |
| 257-896 | 6 | 0.48 | 5% | 80.6 | 47.0 / 98.3 | 4,054 | 14.8 |
| 897-2,048 | 56 | 6.67 | 64% | 119.1 | 75.3 / 82.0 | 76,144 | 12.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 42 | 15.4 / 7.3 / 47.0 | 62.8 / 77.6 / 115.5 | 163.9 / 13.9 / 669.5 | 1.3 | 173.5 / 128.1 / 291.0 | 9.6 / 3.7 / 6.4 | 425.2 / 256.0 / 1281.2 |
| miss | 22 | 19.8 / 10.1 / 72.1 | 61.7 / 72.7 / 115.4 | 247.8 / 14.2 / 1274.9 | 1.5 | 182.3 / 173.7 / 254.8 | 20.2 / 3.9 / 115.0 | 531.9 / 374.0 / 1795.3 |

### Session 12

Session: 5.69 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 226 | 4.14 | 73% | 18.3 | 0.8 / 1.4 | 0 | 14.3 |
| prompt rows 1-256 | 35 | 1.42 | 25% | 40.6 | 40.2 / 40.9 | 3,614 | 13.3 |
| 897-2,048 | 1 | 0.13 | 2% | 128.3 | 67.5 / 67.5 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.7 / 1.4 / 7.8 | 25.7 / 26.0 / 52.9 | 7.6 / 0.7 / 18.9 | 1.0 | 61.6 / 40.5 / 127.1 | 7.0 / 5.3 / 9.8 | 104.7 / 83.6 / 164.5 |

## nano's step trace: nano_q4n0b (5 sessions, one per workload)

### Session 0

Session: 16.08 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.50 | 56% | 10.4 | 0.5 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.40 | 44% | 36.0 | 34.4 / 40.8 | 421 | 2.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 2.8 / 1.1 / 14.3 | 14.2 / 7.0 / 32.4 | 6.3 / 7.9 / 10.0 | 1.0 | 36.2 / 35.6 / 40.9 | 2.3 / 2.6 / 3.0 | 61.7 / 55.8 / 86.8 |

### Session 1

Session: 20.32 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 113 | 2.10 | 50% | 18.6 | 0.7 / 0.9 | 0 | 12.2 |
| prompt rows 1-256 | 40 | 1.65 | 39% | 41.1 | 38.9 / 41.2 | 3,111 | 13.8 |
| 257-896 | 1 | 0.07 | 2% | 65.8 | 40.7 / 40.7 | 452 | 9.0 |
| 897-2,048 | 3 | 0.43 | 10% | 142.1 | 65.1 / 73.8 | 4,606 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 19.5 / 7.4 / 60.2 | 43.7 / 29.2 / 107.2 | 53.0 / 19.9 / 145.9 | 1.0 | 59.6 / 39.5 / 130.8 | 5.1 / 4.3 / 9.5 | 181.0 / 91.4 / 498.6 |
| miss | 1 | 9.6 / 9.6 / 9.6 | 1.1 / 1.1 / 1.1 | 0.1 / 0.1 / 0.1 | 2.0 | 287.2 / 287.2 / 287.2 | 0.9 / 0.9 / 0.9 | 298.9 / 298.9 / 298.9 |

### Session 2

Session: 25.39 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 101 | 4.11 | 41% | 40.7 | 1.6 / 2.5 | 0 | 40.3 |
| prompt rows 1-256 | 67 | 4.18 | 42% | 62.5 | 41.5 / 45.3 | 8,951 | 57.5 |
| 257-896 | 15 | 1.28 | 13% | 85.4 | 45.9 / 48.2 | 5,985 | 49.4 |
| 897-2,048 | 2 | 0.33 | 3% | 166.4 | 72.5 / 72.5 | 2,991 | 29.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 62.4 / 20.2 / 237.9 | 50.9 / 38.7 / 110.2 | 20.3 / 5.5 / 63.2 | 1.0 | 79.0 / 67.0 / 140.2 | 24.3 / 16.7 / 41.6 | 236.9 / 194.7 / 413.4 |

### Session 3

Session: 27.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 249 | 4.85 | 44% | 19.5 | 0.9 / 1.3 | 0 | 14.4 |
| prompt rows 1-256 | 28 | 1.18 | 11% | 42.1 | 39.8 / 40.8 | 1,184 | 14.2 |
| 257-896 | 6 | 0.54 | 5% | 89.6 | 44.5 / 49.0 | 4,302 | 14.2 |
| 897-2,048 | 35 | 4.49 | 41% | 128.3 | 64.9 / 78.5 | 52,466 | 7.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 15.0 / 11.6 / 23.1 | 26.3 / 18.8 / 63.5 | 19.1 / 18.2 / 23.5 | 1.1 | 72.7 / 40.3 / 176.4 | 16.3 / 5.3 / 47.1 | 149.3 / 104.6 / 412.5 |
| miss | 16 | 93.2 / 96.8 / 161.7 | 74.9 / 84.3 / 128.8 | 1628.2 / 1753.7 / 3184.1 | 2.9 | 375.9 / 387.2 / 435.0 | 18.5 / 2.5 / 129.3 | 2190.7 / 2299.7 / 3734.4 |

### Session 4

Session: 26.23 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 277 | 10.29 | 39% | 37.2 | 1.7 / 2.0 | 0 | 56.2 |
| prompt rows 1-256 | 110 | 6.02 | 23% | 54.8 | 42.1 / 44.8 | 5,626 | 60.4 |
| 257-896 | 1 | 0.11 | 0% | 109.2 | 47.3 / 47.3 | 534 | 63.0 |
| 897-2,048 | 76 | 9.80 | 37% | 129.0 | 74.8 / 122.6 | 114,568 | 20.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 92.0 / 22.4 / 439.2 | 36.8 / 27.4 / 75.7 | 1155.4 / 4.0 / 7881.6 | 1.1 | 74.3 / 52.3 / 147.7 | 20.4 / 13.7 / 25.5 | 1378.8 / 146.0 / 8659.4 |
| miss | 32 | 178.1 / 177.2 / 320.1 | 66.0 / 66.1 / 112.7 | 3492.6 / 3486.9 / 6481.1 | 3.0 | 435.7 / 433.8 / 503.7 | 11.3 / 3.0 / 5.5 | 4183.8 / 4240.7 / 7319.9 |

## nano's step trace: nano_q4n (13 sessions, one per workload)

### Session 0

Session: 16.40 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 56% | 10.6 | 0.6 / 1.9 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.40 | 44% | 36.2 | 34.9 / 40.1 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 2.8 / 0.7 / 14.7 | 14.1 / 7.5 / 33.4 | 4.6 / 0.3 / 10.3 | 1.0 | 38.1 / 35.4 / 40.6 | 0.7 / 0.7 / 1.1 | 60.3 / 55.2 / 87.7 |

### Session 1

Session: 19.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 114 | 2.14 | 54% | 18.8 | 0.7 / 0.9 | 0 | 12.4 |
| prompt rows 1-256 | 32 | 1.33 | 34% | 41.7 | 38.7 / 40.3 | 3,111 | 14.0 |
| 257-896 | 1 | 0.06 | 2% | 64.0 | 38.0 / 38.0 | 452 | 9.0 |
| 897-2,048 | 3 | 0.43 | 11% | 142.7 | 64.0 / 72.8 | 4,606 | 0.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 63 | 19.4 / 7.2 / 61.9 | 36.6 / 21.1 / 108.8 | 53.2 / 21.1 / 145.4 | 1.0 | 57.0 / 39.1 / 130.9 | 1.4 / 1.3 / 1.9 | 167.6 / 78.8 / 498.0 |
| miss | 1 | 9.9 / 9.9 / 9.9 | 1.3 / 1.3 / 1.3 | 0.1 / 0.1 / 0.1 | 2.0 | 289.0 / 289.0 / 289.0 | 0.9 / 0.9 / 0.9 | 301.2 / 301.2 / 301.2 |

### Session 2

Session: 25.36 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 105 | 4.13 | 42% | 39.3 | 1.5 / 1.8 | 0 | 39.7 |
| prompt rows 1-256 | 63 | 3.91 | 40% | 62.1 | 40.9 / 42.0 | 8,197 | 59.4 |
| 257-896 | 15 | 1.34 | 14% | 89.6 | 45.2 / 46.4 | 6,229 | 49.7 |
| 897-2,048 | 3 | 0.42 | 4% | 141.5 | 65.4 / 66.2 | 3,501 | 30.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 61.0 / 14.4 / 243.1 | 38.9 / 32.5 / 70.5 | 17.2 / 5.3 / 60.2 | 1.0 | 79.0 / 67.3 / 114.7 | 4.5 / 3.6 / 5.0 | 200.5 / 133.1 / 475.5 |

### Session 3

Session: 27.40 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 248 | 4.83 | 45% | 19.5 | 0.7 / 0.8 | 0 | 14.4 |
| prompt rows 1-256 | 23 | 0.94 | 9% | 40.9 | 38.5 / 39.7 | 1,149 | 14.3 |
| 257-896 | 8 | 0.73 | 7% | 90.7 | 44.1 / 44.5 | 5,751 | 14.2 |
| 897-2,048 | 34 | 4.36 | 40% | 128.2 | 65.5 / 75.3 | 51,052 | 7.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 13.5 / 11.4 / 21.2 | 22.2 / 8.7 / 76.5 | 16.2 / 18.5 / 23.3 | 1.0 | 64.5 / 39.2 / 112.3 | 1.2 / 1.0 / 1.9 | 117.6 / 81.7 / 246.7 |
| miss | 16 | 96.3 / 100.1 / 169.2 | 72.4 / 83.6 / 128.2 | 1630.4 / 1762.0 / 3175.9 | 2.9 | 375.1 / 385.2 / 476.3 | 0.9 / 1.0 / 1.1 | 2175.2 / 2304.7 / 3729.6 |

### Session 4

Session: 41.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 425 | 10.70 | 40% | 25.2 | 1.5 / 2.8 | 0 | 58.5 |
| prompt rows 1-256 | 103 | 5.71 | 21% | 55.4 | 41.8 / 43.0 | 5,540 | 60.8 |
| 257-896 | 1 | 0.09 | 0% | 87.4 | 46.6 / 46.6 | 385 | 63.0 |
| 897-2,048 | 78 | 10.16 | 38% | 130.3 | 72.4 / 124.1 | 116,787 | 22.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 85.9 / 15.6 / 395.4 | 27.5 / 23.0 / 49.4 | 1130.6 / 3.9 / 7138.3 | 1.1 | 75.2 / 52.8 / 140.9 | 3.6 / 3.4 / 5.6 | 1322.9 / 108.1 / 7777.8 |
| miss | 32 | 184.2 / 171.4 / 342.9 | 69.9 / 74.7 / 115.4 | 3590.4 / 3512.4 / 6615.7 | 2.9 | 420.8 / 398.9 / 496.0 | 1.2 / 1.0 / 1.6 | 4266.4 / 4265.7 / 7518.4 |

### Session 5

Session: 15.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 53 | 0.53 | 59% | 9.9 | 0.5 / 1.8 | 0 | 3.3 |
| prompt rows 1-256 | 10 | 0.36 | 41% | 35.8 | 35.2 / 44.0 | 421 | 1.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 1.2 / 1.0 / 1.9 | 13.0 / 7.0 / 30.4 | 4.7 / 8.2 / 10.0 | 1.0 | 38.5 / 36.0 / 44.2 | 0.8 / 0.7 / 1.1 | 58.2 / 63.4 / 69.0 |

### Session 6

Session: 21.34 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 362 | 4.71 | 76% | 13.0 | 0.6 / 0.7 | 0 | 13.0 |
| prompt rows 1-256 | 37 | 1.45 | 23% | 39.2 | 38.8 / 39.5 | 1,131 | 14.1 |
| 257-896 | 1 | 0.06 | 1% | 56.5 | 44.9 / 44.9 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.0 / 0.7 / 6.5 | 14.3 / 10.0 / 27.6 | 7.7 / 13.1 / 15.3 | 1.0 | 42.6 / 39.3 / 55.6 | 1.2 / 1.1 / 2.0 | 67.8 / 65.4 / 88.4 |

### Session 7

Session: 30.30 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 611 | 11.07 | 73% | 18.1 | 0.9 / 2.1 | 0 | 52.5 |
| prompt rows 1-256 | 100 | 3.86 | 25% | 38.6 | 39.0 / 40.7 | 3,692 | 61.0 |
| 257-896 | 3 | 0.19 | 1% | 64.7 | 43.6 / 49.6 | 1,056 | 25.7 |
| 897-2,048 | 1 | 0.14 | 1% | 136.3 | 65.4 / 65.4 | 1,129 | 15.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 9.1 / 1.7 / 33.3 | 23.6 / 22.4 / 41.7 | 7.1 / 0.7 / 25.7 | 1.0 | 61.9 / 40.3 / 134.2 | 2.9 / 2.3 / 5.7 | 104.7 / 82.0 / 213.5 |

### Session 8

Session: 19.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 148 | 2.75 | 60% | 18.6 | 0.7 / 0.8 | 0 | 13.8 |
| prompt rows 1-256 | 24 | 0.97 | 21% | 40.5 | 38.9 / 40.0 | 3,957 | 14.1 |
| 257-896 | 11 | 0.60 | 13% | 54.2 | 39.4 / 43.2 | 4,310 | 13.6 |
| 897-2,048 | 2 | 0.26 | 6% | 128.3 | 64.3 / 64.3 | 2,486 | 5.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.0 / 1.6 / 7.8 | 21.5 / 12.9 / 39.3 | 11.7 / 0.7 / 19.5 | 1.0 | 74.8 / 45.4 / 152.2 | 1.4 / 1.4 / 1.9 | 112.3 / 91.3 / 189.2 |

### Session 9

Session: 22.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 81 | 3.47 | 46% | 42.8 | 1.4 / 1.7 | 0 | 42.6 |
| prompt rows 1-256 | 36 | 2.12 | 28% | 58.8 | 36.2 / 43.2 | 2,333 | 59.3 |
| 257-896 | 13 | 1.25 | 16% | 96.0 | 44.5 / 47.1 | 5,772 | 60.4 |
| 897-2,048 | 6 | 0.79 | 10% | 131.7 | 70.1 / 81.3 | 8,407 | 31.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 74 | 14.3 / 2.9 / 44.1 | 63.0 / 36.4 / 137.5 | 58.0 / 3.2 / 200.1 | 1.0 | 87.1 / 52.9 / 188.2 | 5.1 / 3.5 / 4.6 | 227.5 / 104.2 / 551.3 |
| miss | 90 | 12.6 / 3.7 / 35.7 | 67.1 / 56.6 / 132.3 | 44.0 / 0.8 / 200.2 | 1.0 | 122.0 / 120.6 / 188.2 | 3.9 / 3.3 / 4.9 | 249.7 / 182.8 / 551.9 |

### Session 10

Session: 20.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 211 | 3.93 | 75% | 18.6 | 0.7 / 0.8 | 0 | 14.1 |
| prompt rows 1-256 | 27 | 1.07 | 20% | 39.5 | 38.8 / 39.7 | 2,643 | 13.7 |
| 257-896 | 3 | 0.13 | 3% | 44.0 | 40.2 / 40.7 | 921 | 11.7 |
| 897-2,048 | 1 | 0.13 | 2% | 126.1 | 47.6 / 47.6 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.5 / 1.3 / 6.6 | 18.8 / 14.8 / 34.5 | 8.5 / 0.6 / 19.1 | 1.0 | 59.9 / 39.8 / 125.1 | 1.4 / 1.3 / 2.0 | 91.0 / 74.4 / 157.8 |

### Session 11

Session: 25.33 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 250 | 3.24 | 31% | 12.9 | 0.7 / 0.9 | 0 | 14.3 |
| 257-896 | 3 | 0.20 | 2% | 65.7 | 42.3 / 72.1 | 1,584 | 15.0 |
| 897-2,048 | 58 | 6.86 | 67% | 118.3 | 72.2 / 74.9 | 78,614 | 12.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 42 | 15.2 / 6.4 / 48.4 | 41.1 / 6.7 / 112.0 | 174.4 / 15.2 / 750.9 | 1.4 | 174.2 / 143.9 / 253.5 | 1.2 / 1.1 / 1.6 | 406.0 / 233.5 / 1160.5 |
| miss | 22 | 19.3 / 10.5 / 63.3 | 62.6 / 63.7 / 139.3 | 219.5 / 13.7 / 1129.4 | 1.5 | 194.9 / 187.9 / 260.8 | 1.1 / 1.1 / 1.3 | 497.3 / 296.5 / 1414.2 |

### Session 12

Session: 5.56 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 221 | 4.03 | 73% | 18.3 | 0.7 / 0.9 | 0 | 14.2 |
| prompt rows 1-256 | 32 | 1.28 | 23% | 39.9 | 39.2 / 40.1 | 2,806 | 13.8 |
| 257-896 | 3 | 0.12 | 2% | 41.1 | 39.9 / 40.0 | 808 | 11.3 |
| 897-2,048 | 1 | 0.13 | 2% | 127.9 | 65.9 / 65.9 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.1 / 8.5 | 22.8 / 24.3 / 34.9 | 6.5 / 0.6 / 19.2 | 1.0 | 59.7 / 39.8 / 126.9 | 1.4 / 1.3 / 2.0 | 93.0 / 75.3 / 165.4 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c16 | nano_q4n | 2029.5 | - | 0.09 | 6.89 | 68.8 | 2.50 | 4989 | Q16:4 Q10:2 Q6:109 Q4:2234 Q3:2674 Q2:1 Q1:204 |
| alpaca_c16 | nano_q4n0 | 1940.3 | - | 0.05 | 7.09 | 74.9 | 2.53 | 4932 | Q16:7 Q10:2 Q6:119 Q4:2652 Q3:2187 Q2:1 Q1:216 |
| alpaca_c64 | nano_q4n | 3546.8 | - | 14.10 | 16.55 | 90.5 | 1.87 | 18123 | Q16:10 Q4:394 Q3:2978 Q2:14800 Q1:20115 |
| alpaca_c64 | nano_q4n0 | 3501.4 | - | 7.89 | 16.91 | 114.9 | 1.88 | 25934 | Q6:1 Q4:54 Q3:5356 Q2:20601 Q1:5257 |
| docqa_c16 | nano_q4n | 1161.7 | - | 0.05 | 7.88 | 118.8 | 3.08 | 4066 | Q16:12 Q10:32 Q6:2422 Q4:1244 Q3:274 Q2:122 Q1:177 |
| docqa_c16 | nano_q4n0 | 1149.6 | - | 0.05 | 8.07 | 130.5 | 3.05 | 4119 | Q16:3 Q10:20 Q6:2305 Q4:1434 Q3:263 Q2:130 Q1:142 |
| docqa_c16 | nano_q4n0b | 1145.7 | - | 0.05 | 8.18 | 126.2 | 3.07 | 4089 | Q16:6 Q10:20 Q6:2409 Q4:1417 Q3:169 Q2:113 Q1:208 |
| docqa_c64 | nano_q4n | 2149.8 | - | 16.78 | 18.67 | 121.9 | 2.64 | 14953 | Q16:1 Q6:86 Q4:9714 Q3:3962 Q2:1244 Q1:17957 |
| docqa_c64 | nano_q4n0 | 2130.7 | - | 0.07 | 18.54 | 168.3 | 2.57 | 18765 | Q16:1 Q6:74 Q4:9269 Q3:8379 Q2:1104 Q1:8929 |
| docqa_c64 | nano_q4n0b | 2168.7 | - | 0.06 | 18.19 | 162.7 | 2.53 | 21655 | Q16:3 Q6:64 Q4:12390 Q3:5775 Q2:3500 Q1:2124 |
| fewshot_c16 | nano_q4n | 2040.7 | - | 0.05 | 6.01 | 82.2 | 4.62 | 1752 | Q16:35 Q10:37 Q6:1538 Q4:167 Q3:12 Q2:1 Q1:77 |
| fewshot_c16 | nano_q4n0 | 1920.8 | - | 0.08 | 6.25 | 110.0 | 4.61 | 1763 | Q16:31 Q10:35 Q6:1620 Q4:85 Q3:12 Q2:21 Q1:86 |
| fewshot_c16 | nano_q4n0b | 1937.3 | - | 0.05 | 6.21 | 96.2 | 4.60 | 1770 | Q16:47 Q10:39 Q6:1603 Q4:97 Q3:12 Q2:10 Q1:128 |
| fewshot_c64 | nano_q4n | 3395.3 | - | 0.05 | 16.41 | 146.8 | 4.03 | 8235 | Q16:4 Q10:80 Q6:3768 Q4:4336 Q2:152 Q1:407 |
| fewshot_c64 | nano_q4n0 | 3334.2 | - | 0.05 | 16.17 | 214.5 | 4.14 | 7957 | Q16:1 Q10:87 Q6:4307 Q4:3585 Q2:70 Q1:551 |
| fewshot_c64 | nano_q4n0b | 3364.0 | - | 0.05 | 16.29 | 208.0 | 4.08 | 8096 | Q16:2 Q10:73 Q6:4138 Q4:3850 Q2:136 Q1:516 |
| gsm8k_c16 | nano_q4n | 2908.8 | - | 0.05 | 4.82 | 77.9 | 4.64 | 3314 | Q16:53 Q10:45 Q6:3055 Q4:151 Q3:25 Q2:24 Q1:30 |
| gsm8k_c16 | nano_q4n0 | 2824.6 | - | 0.05 | 4.98 | 101.5 | 4.66 | 3298 | Q16:26 Q10:29 Q6:3156 Q4:103 Q3:10 Q2:13 Q1:90 |
| gsm8k_think_c16 | nano_q4n | 2937.4 | - | 0.05 | 4.77 | 78.6 | 4.62 | 3546 | Q16:26 Q10:48 Q6:3307 Q4:88 Q3:104 Q2:1 Q1:51 |
| gsm8k_think_c16 | nano_q4n0 | 2872.1 | - | 0.05 | 4.86 | 88.3 | 4.60 | 3549 | Q16:37 Q10:48 Q6:3280 Q4:140 Q3:75 Q2:1 Q1:121 |
| humaneval_c16 | nano_q4n | 2879.9 | - | 0.05 | 4.71 | 93.0 | 5.37 | 2468 | Q16:16 Q10:30 Q6:2336 Q4:80 Q3:39 Q2:11 Q1:29 |
| humaneval_c16 | nano_q4n0 | 2758.6 | - | 0.05 | 4.96 | 99.3 | 5.45 | 2429 | Q16:51 Q10:79 Q6:2212 Q4:64 Q3:59 Q2:1 Q1:57 |
| humaneval_c64 | nano_q4n | 4398.7 | - | 0.05 | 12.24 | 201.4 | 5.38 | 6238 | Q16:26 Q10:64 Q6:5748 Q4:408 Q2:70 Q1:246 |
| humaneval_c64 | nano_q4n0 | 4347.1 | - | 0.05 | 11.90 | 235.4 | 5.37 | 6216 | Q16:23 Q6:5965 Q4:170 Q2:128 Q1:400 |
| long_c16 | nano_q4n | 746.5 | - | 7.56 | 18.12 | 240.4 | 2.13 | 3011 | Q16:11 Q6:106 Q4:198 Q3:2636 Q2:98 Q1:1275 |
| long_c16 | nano_q4n0 | 744.1 | - | 7.48 | 18.17 | 259.2 | 2.15 | 2582 | Q16:5 Q6:137 Q4:270 Q3:2119 Q2:85 Q1:2223 |
| warmup | nano_q4n | 549.6 | 1.09x | 0.06 | 4.11 | 56.5 | - | - | - |
| warmup | nano_q4n | 574.7 | 1.14x | 0.05 | 4.22 | 60.1 | - | - | - |
| warmup | nano_q4n0 | 503.2 | - | 0.05 | 4.15 | 60.8 | - | - | - |
| warmup | nano_q4n0 | 520.8 | 1.03x | 0.05 | 4.91 | 61.7 | - | - | - |
| warmup | nano_q4n0b | 557.6 | 1.11x | 0.05 | 4.02 | 57.2 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4n0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4n0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 256 | 176 / 176 |
| nano_q4n0_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4n0_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q4n0_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4n0_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4n0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4n0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4n0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q4n0_humaneval_c64 | 26896 | 10512 | 39.1% | 82 | 104 | 104 | 176 / 176 |
| nano_q4n0_long_c16 | 80870 | 672 | 0.8% | 42 | 130 | 130 | 176 / 176 |
| nano_q4n0_spechi | 135491 | 11184 | 8.3% | 124 | 763 | 763 | 176 / 176 |
| nano_q4n0_specpchi | 1659661 | 1454464 | 87.6% | 591 | 825 | 649 | 176 / 176 |
| nano_q4n0b_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4n0b_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q4n0b_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4n0b_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4n0b_specpchi | 1659661 | 1454464 | 87.6% | 591 | 825 | 649 | 176 / 176 |
| nano_q4n_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4n_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 256 | 176 / 176 |
| nano_q4n_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q4n_docqa_c64 | 768344 | 645632 | 84.0% | 224 | 370 | 370 | 176 / 176 |
| nano_q4n_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 176 |
| nano_q4n_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q4n_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4n_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4n_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4n_humaneval_c64 | 26896 | 10384 | 38.6% | 74 | 104 | 104 | 176 / 176 |
| nano_q4n_long_c16 | 80870 | 672 | 0.8% | 42 | 130 | 130 | 176 / 176 |
| nano_q4n_spechi | 135491 | 11056 | 8.2% | 116 | 762 | 762 | 176 / 176 |
| nano_q4n_specpchi | 1659661 | 1452480 | 87.5% | 591 | 826 | 650 | 176 / 176 |

## What each server logged

### nano_q4n0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 106.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 50.6 s
```

### nano_q4n0b

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

### nano_q4n

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.4 s
```

