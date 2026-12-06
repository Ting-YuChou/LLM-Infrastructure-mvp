# Run q4s-20261127-185135-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 54 |
| download_w4a | 0 | 104 |
| download_bf16 | 0 | 106 |
| install_venv | 0 | 118 |
| nano_deps | 0 | 14 |
| kbench | 0 | 124 |
| serve | 0 | 1420 |
| environment | 0 | 5 |

## Gated DeltaNet verify and commit (us a layer; 24 layers' launches as one CUDA graph)

Builds: value columns a program (whole: a program per key head) : warps; c: the chunk kernels (Q4e) and their tl.dot precision. Each cell verify / commit.

| sequences | block | c32:4:bf16x3 | 32:4 | whole:4 | whole:8 |
|---|---|---|---|---|---|
| 1 | 2 | 22.2 / 24.3 | 16.4 / 14.4 | 25.3 / 21.0 | 20.2 / 19.6 |
| 1 | 4 | 22.7 / 24.8 | 25.6 / 20.5 | 46.4 / 31.1 | 26.5 / 24.4 |
| 1 | 16 | 24.2 / 25.1 | 75.6 / 52.7 | 169.6 / 88.0 | 59.7 / 43.9 |
| 2 | 6 | 36.5 / 38.3 | 37.9 / 29.9 | 67.7 / 42.4 | 35.6 / 31.6 |
| 2 | 16 | 37.8 / 39.0 | 83.2 / 58.2 | 168.2 / 73.3 | 50.2 / 37.9 |
| 4 | 2 | 41.8 / 44.4 | 20.5 / 21.6 | 24.2 / 24.4 | 25.5 / 26.5 |
| 4 | 4 | 42.5 / 45.1 | 41.0 / 34.1 | 41.2 / 32.4 | 31.6 / 31.7 |
| 4 | 10 | 55.4 / 56.8 | 102.0 / 71.2 | 111.6 / 66.1 | 66.2 / 54.3 |
| 4 | 16 | 56.2 / 57.4 | 155.0 / 91.0 | 140.5 / 78.1 | 73.5 / 55.7 |
| 8 | 10 | 76.9 / 78.5 | 144.7 / 93.8 | 112.0 / 77.7 | 78.1 / 65.7 |
| 8 | 16 | 78.5 / 79.7 | 221.5 / 132.8 | 171.5 / 107.3 | 111.8 / 84.3 |
| 16 | 10 | 179.8 / 150.1 | 254.9 / 157.1 | 195.9 / 132.1 | 125.7 / 104.8 |
| 32 | 10 | 354.4 / 284.8 | 497.7 / 296.7 | 296.4 / 206.2 | 233.6 / 185.8 |
| 32 | 16 | 371.2 / 290.3 | 785.7 / 437.2 | 461.7 / 283.5 | 347.0 / 255.8 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4s0 | warmup | True | 590.9 | 45.56 | 144.29 | 0.06 | 26.95 | 3.49 | 178.69 |
| nano_q4s0 | alpaca_c1 | True | 349.1 | 22.70 | 28.99 | 0.06 | 8.48 | 2.75 | 704.65 |
| nano_q4s0 | alpaca_c4 | True | 1048.6 | 39.38 | 57.14 | 0.08 | 11.60 | 3.49 | 881.22 |
| nano_q4s0 | alpaca_c16 | True | 2148.3 | 53.88 | 84.52 | 0.06 | 27.03 | 6.54 | 1519.56 |
| nano_q4s0 | alpaca_c64 | True | 3862.4 | 82.67 | 265.77 | 14.09 | 44.60 | 15.15 | 3918.20 |
| nano_q4s0 | humaneval_c1 | True | 1111.2 | 27.38 | 31.47 | 0.05 | 8.17 | 0.66 | 129.26 |
| nano_q4s0 | humaneval_c4 | True | 2045.6 | 56.43 | 75.27 | 0.06 | 17.63 | 1.33 | 272.02 |
| nano_q4s0 | humaneval_c16 | True | 3186.3 | 112.13 | 235.69 | 0.05 | 47.60 | 3.84 | 975.70 |
| nano_q4s0 | humaneval_c64 | True | 4569.5 | 143.60 | 234.19 | 0.05 | 101.59 | 11.75 | 2612.88 |
| nano_q4s0 | gsm8k_c1 | True | 734.8 | 23.68 | 28.61 | 0.06 | 8.25 | 1.26 | 327.70 |
| nano_q4s0 | gsm8k_c16 | True | 3110.4 | 65.85 | 153.17 | 0.05 | 30.13 | 4.55 | 1184.68 |
| nano_q4s0 | long_c1 | True | 238.6 | 116.04 | 216.50 | 0.06 | 8.52 | 3.20 | 517.38 |
| nano_q4s0 | long_c16 | True | 755.2 | 238.50 | 1829.53 | 7.51 | 128.78 | 17.71 | 2499.52 |
| nano_q4s0 | gsm8k_think_c1 | True | 767.8 | 23.62 | 27.11 | 0.05 | 8.40 | 1.21 | 333.14 |
| nano_q4s0 | gsm8k_think_c16 | True | 3159.3 | 66.15 | 161.31 | 0.05 | 30.25 | 4.38 | 1197.98 |
| nano_q4s | warmup | True | 661.1 | 46.61 | 69.36 | 0.07 | 29.72 | 3.47 | 150.83 |
| nano_q4s | alpaca_c1 | True | 352.2 | 22.20 | 28.22 | 0.06 | 8.54 | 2.75 | 705.27 |
| nano_q4s | alpaca_c4 | True | 1071.9 | 38.68 | 56.63 | 0.06 | 10.98 | 3.41 | 863.72 |
| nano_q4s | alpaca_c16 | True | 2264.6 | 54.54 | 86.01 | 0.06 | 27.82 | 6.10 | 1455.81 |
| nano_q4s | alpaca_c64 | True | 3855.0 | 63.76 | 241.16 | 14.13 | 38.62 | 15.44 | 3911.65 |
| nano_q4s | humaneval_c1 | True | 1114.7 | 26.83 | 34.18 | 0.05 | 8.26 | 0.66 | 128.55 |
| nano_q4s | humaneval_c4 | True | 2062.4 | 60.44 | 77.69 | 0.05 | 17.33 | 1.30 | 293.06 |
| nano_q4s | humaneval_c16 | True | 3160.8 | 116.18 | 239.47 | 0.05 | 47.87 | 4.07 | 951.92 |
| nano_q4s | humaneval_c64 | True | 4689.7 | 169.49 | 226.50 | 0.05 | 109.11 | 11.43 | 2521.57 |
| nano_q4s | gsm8k_c1 | True | 735.9 | 23.15 | 27.54 | 0.06 | 8.15 | 1.26 | 327.16 |
| nano_q4s | gsm8k_c16 | True | 3132.7 | 62.19 | 165.29 | 0.07 | 28.15 | 4.44 | 1179.05 |
| nano_q4s | long_c1 | True | 238.9 | 117.93 | 217.93 | 0.07 | 8.48 | 3.19 | 516.21 |
| nano_q4s | long_c16 | True | 773.6 | 267.63 | 1795.79 | 11.81 | 125.12 | 17.35 | 2380.64 |
| nano_q4s | gsm8k_think_c1 | True | 768.8 | 23.90 | 25.62 | 0.06 | 8.33 | 1.21 | 332.78 |
| nano_q4s | gsm8k_think_c16 | True | 3268.4 | 62.32 | 158.35 | 0.06 | 27.44 | 4.20 | 1147.90 |

## nano's step trace: nano_q4s0 (15 sessions, one per workload)

### Session 0

Session: 15.44 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 64% | 10.7 | 0.4 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.29 | 36% | 26.4 | 22.6 / 32.9 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.3 / 0.6 / 57.2 | 17.0 / 8.9 / 35.7 | 4.6 / 0.3 / 10.3 | 1.0 | 28.8 / 23.0 / 42.3 | 1.1 / 0.5 / 3.5 | 62.9 / 44.9 / 138.8 |

### Session 1

Session: 30.19 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1904 | 15.08 | 97% | 7.9 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.53 | 3% | 22.2 | 18.9 / 19.4 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.6 / 0.6 / 0.7 | 1.8 / 0.8 / 5.0 | 0.1 / 0.1 / 0.1 | 1.0 | 19.3 / 19.2 / 19.7 | 0.4 / 0.3 / 0.4 | 22.2 / 21.1 / 25.1 |

### Session 2

Session: 19.41 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 535 | 4.58 | 92% | 8.6 | 0.4 / 0.6 | 0 | 3.8 |
| prompt rows 1-256 | 18 | 0.42 | 8% | 23.3 | 22.8 / 28.1 | 571 | 2.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.8 / 0.6 / 1.4 | 7.0 / 5.5 / 19.3 | 5.3 / 8.3 / 8.5 | 1.0 | 25.3 / 26.4 / 29.8 | 0.5 / 0.4 / 0.7 | 39.0 / 37.5 / 52.2 |

### Session 3

Session: 20.42 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 361 | 4.72 | 80% | 13.1 | 0.5 / 0.6 | 0 | 12.8 |
| prompt rows 1-256 | 43 | 1.12 | 19% | 26.0 | 25.7 / 26.5 | 1,131 | 14.3 |
| 257-896 | 1 | 0.05 | 1% | 52.8 | 30.2 / 30.2 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.0 / 0.6 / 7.2 | 11.7 / 10.7 / 21.9 | 8.2 / 13.1 / 15.1 | 1.0 | 31.7 / 26.1 / 52.1 | 0.9 / 0.7 / 1.4 | 54.4 / 51.7 / 71.5 |

### Session 4

Session: 28.52 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 670 | 11.75 | 84% | 17.5 | 0.7 / 1.9 | 0 | 55.4 |
| prompt rows 1-256 | 98 | 2.08 | 15% | 21.2 | 23.7 / 27.0 | 3,816 | 59.6 |
| 257-896 | 3 | 0.22 | 2% | 73.6 | 29.1 / 34.7 | 2,061 | 23.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 7.7 / 1.3 / 27.7 | 24.5 / 17.8 / 87.8 | 5.6 / 0.6 / 25.8 | 1.0 | 50.2 / 35.3 / 89.9 | 2.7 / 1.6 / 4.2 | 90.7 / 75.3 / 200.3 |

### Session 5

Session: 17.98 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 376 | 3.05 | 86% | 8.1 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.51 | 14% | 21.4 | 19.2 / 19.9 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.0 / 1.0 / 1.2 | 4.3 / 4.5 / 5.0 | 0.5 / 0.5 / 0.6 | 1.0 | 19.8 / 19.5 / 22.3 | 0.4 / 0.4 / 0.4 | 26.1 / 25.9 / 28.2 |
| miss | 9 | 1.0 / 1.0 / 1.2 | 3.2 / 4.3 / 5.1 | 0.1 / 0.1 / 0.1 | 1.0 | 21.0 / 20.2 / 27.5 | 0.4 / 0.4 / 0.5 | 25.7 / 25.1 / 30.3 |

### Session 6

Session: 16.48 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 113 | 1.53 | 75% | 13.6 | 0.6 / 0.9 | 0 | 3.6 |
| prompt rows 1-256 | 14 | 0.33 | 16% | 23.2 | 24.0 / 27.7 | 1,819 | 2.5 |
| 257-896 | 4 | 0.20 | 10% | 49.1 | 27.6 / 27.7 | 1,398 | 1.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.4 / 1.5 / 2.7 | 15.9 / 18.7 / 20.4 | 5.3 / 1.3 / 17.8 | 1.0 | 37.2 / 44.3 / 44.3 | 0.6 / 0.7 / 0.8 | 60.4 / 67.5 / 67.8 |
| miss | 20 | 1.3 / 1.1 / 2.7 | 10.9 / 9.2 / 21.2 | 7.9 / 13.2 / 13.4 | 1.0 | 35.3 / 31.0 / 52.5 | 0.5 / 0.5 / 0.7 | 55.9 / 53.9 / 72.8 |

### Session 7

Session: 18.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 84 | 2.71 | 65% | 32.3 | 0.9 / 1.0 | 0 | 13.4 |
| prompt rows 1-256 | 12 | 0.42 | 10% | 35.3 | 26.3 / 27.1 | 2,045 | 13.0 |
| 257-896 | 14 | 0.77 | 19% | 55.2 | 27.1 / 29.8 | 6,233 | 12.9 |
| 897-2,048 | 2 | 0.26 | 6% | 127.6 | 55.2 / 55.2 | 2,475 | 6.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.1 / 1.8 / 8.3 | 22.8 / 22.0 / 31.0 | 15.3 / 0.3 / 35.1 | 1.0 | 75.0 / 65.2 / 150.6 | 1.1 / 1.1 / 1.5 | 117.3 / 107.2 / 174.2 |

### Session 8

Session: 21.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 90 | 4.01 | 55% | 44.5 | 1.3 / 1.6 | 0 | 43.7 |
| prompt rows 1-256 | 30 | 1.60 | 22% | 53.5 | 25.8 / 29.9 | 2,097 | 54.7 |
| 257-896 | 19 | 1.74 | 24% | 91.7 | 30.4 / 33.5 | 8,735 | 58.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 18.3 / 17.2 / 43.8 | 27.3 / 32.4 / 44.0 | 16.1 / 11.0 / 56.0 | 1.0 | 42.6 / 51.9 / 56.7 | 3.8 / 2.6 / 4.5 | 108.1 / 92.5 / 152.1 |
| miss | 52 | 1.8 / 1.6 / 2.9 | 47.2 / 39.8 / 80.2 | 15.1 / 0.4 / 55.1 | 1.0 | 89.1 / 87.4 / 114.9 | 3.5 / 3.9 / 4.3 | 156.7 / 155.0 / 194.0 |

### Session 9

Session: 22.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.23 | 93% | 8.0 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.56 | 7% | 23.2 | 19.6 / 20.2 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.8 / 1.0 | 1.7 / 0.8 / 4.3 | 0.1 / 0.1 / 0.1 | 1.0 | 19.9 / 19.9 / 20.5 | 0.4 / 0.4 / 0.5 | 22.9 / 22.1 / 25.4 |

### Session 10

Session: 19.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 211 | 3.86 | 78% | 18.3 | 0.6 / 0.9 | 0 | 13.9 |
| prompt rows 1-256 | 30 | 0.87 | 18% | 29.0 | 26.3 / 28.3 | 2,962 | 13.6 |
| 257-896 | 2 | 0.08 | 2% | 40.0 | 26.2 / 26.2 | 602 | 12.0 |
| 897-2,048 | 1 | 0.12 | 2% | 119.2 | 34.4 / 34.4 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.3 / 0.9 / 7.5 | 15.4 / 13.5 / 25.4 | 7.4 / 0.4 / 19.1 | 1.0 | 50.6 / 29.7 / 118.4 | 1.1 / 1.0 / 1.7 | 76.9 / 62.3 / 139.9 |

### Session 11

Session: 27.66 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1204 | 9.67 | 77% | 8.0 | 0.5 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.04 | 0% | 20.0 | 19.5 / 19.5 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 60.3 | 21.6 / 26.4 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.74 | 22% | 114.1 | 57.6 / 58.3 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 7.0 / 6.3 / 9.3 | 1.1 / 1.1 / 1.2 | 0.7 / 0.7 / 0.8 | 1.2 | 121.1 / 105.5 / 168.0 | 0.7 / 0.7 / 0.7 | 130.6 / 114.3 / 179.9 |
| miss | 6 | 6.2 / 5.8 / 7.5 | 1.2 / 1.2 / 1.2 | 0.2 / 0.2 / 0.2 | 1.2 | 116.2 / 120.3 / 140.9 | 0.7 / 0.7 / 0.8 | 124.4 / 128.0 / 150.4 |

### Session 12

Session: 25.13 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 271 | 3.00 | 29% | 11.1 | 0.6 / 0.8 | 0 | 14.0 |
| prompt rows 1-256 | 1 | 0.04 | 0% | 41.8 | 28.2 / 28.2 | 256 | 13.0 |
| 257-896 | 7 | 0.59 | 6% | 84.3 | 31.6 / 33.9 | 4,818 | 14.7 |
| 897-2,048 | 55 | 6.67 | 65% | 121.3 | 63.5 / 66.1 | 75,092 | 12.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 14.0 / 6.9 / 43.9 | 64.5 / 91.5 / 123.1 | 148.8 / 13.3 / 756.5 | 1.4 | 171.2 / 126.2 / 253.5 | 1.3 / 1.2 / 1.9 | 399.9 / 236.4 / 1163.5 |
| miss | 20 | 18.6 / 8.4 / 71.4 | 58.3 / 76.7 / 116.3 | 243.6 / 1.4 / 1388.0 | 1.5 | 188.2 / 173.9 / 255.5 | 1.3 / 1.2 / 2.0 | 509.9 / 261.1 / 1796.9 |

### Session 13

Session: 22.86 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.41 | 93% | 8.1 | 0.4 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.59 | 7% | 24.5 | 19.6 / 20.6 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.1 | 0.8 / 0.8 / 0.9 | 0.1 / 0.1 / 0.1 | 1.0 | 20.0 / 19.8 / 20.8 | 0.4 / 0.4 / 0.4 | 22.3 / 22.0 / 23.2 |

### Session 14

Session: 5.17 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 227 | 4.19 | 81% | 18.5 | 0.7 / 0.9 | 0 | 14.6 |
| prompt rows 1-256 | 26 | 0.78 | 15% | 29.9 | 27.4 / 28.2 | 2,996 | 13.3 |
| 257-896 | 2 | 0.08 | 2% | 39.6 | 27.2 / 27.2 | 618 | 12.5 |
| 897-2,048 | 1 | 0.12 | 2% | 123.6 | 53.5 / 53.5 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.4 / 1.1 / 7.0 | 15.6 / 14.1 / 23.3 | 6.8 / 0.7 / 19.1 | 1.0 | 52.4 / 31.2 / 122.5 | 1.3 / 1.2 / 1.8 | 78.5 / 62.7 / 146.1 |

## nano's step trace: nano_q4s (15 sessions, one per workload)

### Session 0

Session: 15.51 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.48 | 64% | 10.1 | 0.5 / 1.8 | 0 | 3.3 |
| prompt rows 1-256 | 11 | 0.27 | 36% | 24.5 | 22.4 / 28.5 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.4 / 0.6 / 14.6 | 11.9 / 7.2 / 23.1 | 4.7 / 7.9 / 10.4 | 1.0 | 27.6 / 25.4 / 44.3 | 0.6 / 0.6 / 0.9 | 48.3 / 44.4 / 64.2 |

### Session 1

Session: 30.27 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1888 | 14.96 | 97% | 7.9 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.52 | 3% | 21.6 | 18.2 / 19.6 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.6 / 0.6 / 0.7 | 1.8 / 0.8 / 4.8 | 0.1 / 0.1 / 0.1 | 1.0 | 18.7 / 18.4 / 19.8 | 0.4 / 0.4 / 0.5 | 21.6 / 20.6 / 24.4 |

### Session 2

Session: 19.35 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 529 | 4.40 | 91% | 8.3 | 0.4 / 0.5 | 0 | 3.8 |
| prompt rows 1-256 | 19 | 0.45 | 9% | 23.7 | 22.0 / 28.0 | 571 | 2.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.8 / 0.6 / 1.7 | 6.8 / 5.3 / 19.0 | 6.3 / 8.1 / 8.3 | 1.0 | 23.9 / 22.7 / 29.9 | 0.5 / 0.5 / 0.7 | 38.2 / 36.8 / 51.9 |

### Session 3

Session: 20.08 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 356 | 4.52 | 81% | 12.7 | 0.5 / 0.6 | 0 | 12.9 |
| prompt rows 1-256 | 38 | 1.01 | 18% | 26.4 | 26.8 / 27.7 | 1,131 | 14.2 |
| 257-896 | 1 | 0.05 | 1% | 51.5 | 26.7 / 26.7 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 1.9 / 0.6 / 6.8 | 11.1 / 10.2 / 15.9 | 8.2 / 12.5 / 14.2 | 1.0 | 31.6 / 27.1 / 50.7 | 0.8 / 0.7 / 1.6 | 53.6 / 52.3 / 72.4 |

### Session 4

Session: 28.51 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 551 | 10.62 | 75% | 19.3 | 0.8 / 1.9 | 0 | 53.2 |
| prompt rows 1-256 | 123 | 3.31 | 23% | 26.9 | 26.8 / 28.2 | 4,391 | 61.2 |
| 257-896 | 1 | 0.08 | 1% | 82.5 | 26.9 / 26.9 | 317 | 1.0 |
| 897-2,048 | 1 | 0.09 | 1% | 85.9 | 53.1 / 53.1 | 1,169 | 13.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 7.6 / 1.0 / 31.8 | 15.7 / 16.6 / 23.7 | 6.5 / 0.5 / 25.4 | 1.0 | 55.5 / 30.5 / 139.2 | 2.1 / 1.5 / 4.4 | 87.4 / 58.2 / 190.5 |

### Session 5

Session: 17.98 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 376 | 3.05 | 86% | 8.1 | 0.4 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.50 | 14% | 20.8 | 18.6 / 19.2 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.0 / 1.0 / 1.2 | 4.5 / 4.7 / 5.1 | 0.5 / 0.5 / 0.5 | 1.0 | 19.3 / 18.9 / 22.2 | 0.3 / 0.3 / 0.4 | 25.6 / 25.4 / 28.2 |
| miss | 9 | 1.1 / 0.9 / 2.3 | 3.4 / 4.5 / 5.1 | 0.1 / 0.1 / 0.1 | 1.0 | 20.6 / 19.1 / 29.9 | 0.4 / 0.4 / 0.6 | 25.6 / 24.9 / 33.8 |

### Session 6

Session: 16.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 113 | 1.54 | 76% | 13.6 | 0.5 / 0.6 | 0 | 3.6 |
| prompt rows 1-256 | 12 | 0.30 | 15% | 24.7 | 23.2 / 27.4 | 1,461 | 2.5 |
| 257-896 | 4 | 0.20 | 10% | 50.3 | 28.8 / 28.8 | 1,756 | 1.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.1 / 1.4 / 1.5 | 15.8 / 19.3 / 20.1 | 5.0 / 0.9 / 17.2 | 1.0 | 36.7 / 44.1 / 44.1 | 0.6 / 0.6 / 0.7 | 59.2 / 66.4 / 67.0 |
| miss | 20 | 1.1 / 1.0 / 1.5 | 10.0 / 9.2 / 18.6 | 7.3 / 13.2 / 13.4 | 1.0 | 37.1 / 44.1 / 51.9 | 0.6 / 0.5 / 0.8 | 56.0 / 58.6 / 75.5 |

### Session 7

Session: 18.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 87 | 2.84 | 68% | 32.6 | 1.0 / 2.7 | 0 | 13.9 |
| prompt rows 1-256 | 17 | 0.45 | 11% | 26.2 | 24.5 / 27.7 | 2,934 | 13.6 |
| 257-896 | 14 | 0.77 | 18% | 54.7 | 27.6 / 30.7 | 6,285 | 12.9 |
| 897-2,048 | 1 | 0.15 | 4% | 152.2 | 57.0 / 57.0 | 1,534 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.9 / 1.6 / 8.2 | 19.4 / 20.5 / 23.6 | 16.6 / 0.4 / 34.2 | 1.0 | 76.0 / 63.3 / 151.3 | 0.8 / 0.7 / 1.5 | 115.7 / 109.1 / 176.7 |

### Session 8

Session: 21.56 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 83 | 3.78 | 53% | 45.5 | 1.5 / 2.4 | 0 | 44.9 |
| prompt rows 1-256 | 35 | 1.78 | 25% | 50.7 | 34.4 / 37.9 | 1,962 | 57.0 |
| 257-896 | 16 | 1.45 | 20% | 90.8 | 39.2 / 42.3 | 7,434 | 57.0 |
| 897-2,048 | 1 | 0.13 | 2% | 130.4 | 58.9 / 58.9 | 1,436 | 57.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 23.8 / 22.6 / 57.2 | 23.4 / 28.2 / 35.0 | 12.6 / 8.2 / 15.4 | 1.0 | 45.6 / 50.8 / 52.3 | 2.5 / 2.3 / 4.0 | 107.8 / 122.1 / 147.5 |
| miss | 52 | 2.1 / 1.7 / 3.1 | 52.7 / 50.7 / 90.9 | 12.8 / 0.4 / 52.8 | 1.0 | 89.4 / 83.7 / 127.5 | 3.1 / 3.7 / 4.4 | 160.1 / 167.0 / 209.6 |

### Session 9

Session: 22.20 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.23 | 93% | 8.0 | 0.4 / 0.7 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.54 | 7% | 22.7 | 19.2 / 19.6 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.8 / 0.8 / 1.0 | 1.8 / 0.8 / 4.9 | 0.1 / 0.1 / 0.1 | 1.0 | 19.6 / 19.5 / 20.0 | 0.4 / 0.4 / 0.4 | 22.6 / 21.6 / 25.5 |

### Session 10

Session: 19.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 230 | 3.94 | 80% | 17.1 | 0.6 / 1.2 | 0 | 13.9 |
| prompt rows 1-256 | 31 | 0.80 | 16% | 25.8 | 23.2 / 27.2 | 3,263 | 13.7 |
| 257-896 | 1 | 0.04 | 1% | 38.2 | 27.8 / 27.8 | 301 | 13.0 |
| 897-2,048 | 1 | 0.12 | 3% | 123.0 | 35.6 / 35.6 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.9 / 1.0 / 10.6 | 13.4 / 12.1 / 19.3 | 7.3 / 0.6 / 17.7 | 1.0 | 53.3 / 35.7 / 122.1 | 1.2 / 0.8 / 2.7 | 78.1 / 58.8 / 150.2 |

### Session 11

Session: 27.29 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1204 | 9.67 | 77% | 8.0 | 0.4 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.04 | 0% | 19.5 | 19.2 / 19.2 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 60.3 | 20.5 / 26.8 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.73 | 22% | 113.6 | 56.2 / 57.0 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 7.2 / 7.0 / 9.7 | 1.0 / 1.0 / 1.1 | 0.7 / 0.6 / 0.8 | 1.2 | 120.7 / 104.9 / 166.9 | 0.5 / 0.5 / 0.6 | 130.1 / 116.4 / 177.7 |
| miss | 6 | 6.3 / 5.8 / 7.8 | 1.0 / 1.0 / 1.1 | 0.2 / 0.2 / 0.2 | 1.2 | 115.6 / 119.5 / 140.2 | 0.5 / 0.6 / 0.6 | 123.5 / 126.9 / 149.9 |

### Session 12

Session: 24.41 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 232 | 3.10 | 31% | 13.4 | 0.6 / 0.7 | 0 | 14.4 |
| prompt rows 1-256 | 5 | 0.16 | 2% | 31.9 | 67.0 / 70.1 | 1,036 | 15.0 |
| 257-896 | 6 | 0.48 | 5% | 80.4 | 36.9 / 73.1 | 4,023 | 14.7 |
| 897-2,048 | 53 | 6.24 | 63% | 117.7 | 62.2 / 117.9 | 75,107 | 12.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 16.3 / 8.4 / 50.0 | 43.9 / 49.9 / 111.7 | 155.2 / 13.8 / 757.3 | 1.5 | 203.0 / 239.4 / 302.7 | 0.8 / 0.7 / 1.1 | 419.2 / 268.4 / 1158.1 |
| miss | 20 | 18.8 / 6.6 / 79.3 | 50.7 / 53.0 / 123.3 | 200.4 / 1.2 / 1308.4 | 1.6 | 222.7 / 229.7 / 359.5 | 0.8 / 0.8 / 1.4 | 493.3 / 266.1 / 1769.9 |

### Session 13

Session: 22.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.40 | 93% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.59 | 7% | 24.4 | 19.9 / 20.4 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.0 | 0.8 / 0.8 / 0.8 | 0.1 / 0.1 / 0.1 | 1.0 | 20.1 / 20.2 / 20.7 | 0.4 / 0.4 / 0.4 | 22.3 / 22.3 / 23.0 |

### Session 14

Session: 5.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 240 | 4.14 | 83% | 17.3 | 0.6 / 0.7 | 0 | 14.4 |
| prompt rows 1-256 | 27 | 0.66 | 13% | 24.6 | 23.0 / 24.2 | 3,031 | 13.6 |
| 257-896 | 2 | 0.07 | 1% | 36.0 | 23.9 / 23.9 | 583 | 12.5 |
| 897-2,048 | 1 | 0.12 | 2% | 121.1 | 52.2 / 52.2 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.3 / 1.0 / 6.9 | 12.1 / 11.8 / 17.7 | 7.3 / 0.6 / 17.7 | 1.0 | 52.4 / 34.3 / 120.2 | 1.0 / 0.7 / 1.9 | 75.2 / 58.6 / 144.6 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4s | 352.2 | - | 0.06 | 2.75 | 22.2 | 2.91 | 1882 | Q16:1043 Q10:845 |
| alpaca_c1 | nano_q4s0 | 349.1 | - | 0.06 | 2.75 | 22.7 | 2.89 | 1898 | Q16:1077 Q10:827 |
| alpaca_c16 | nano_q4s | 2264.6 | - | 0.06 | 6.10 | 54.5 | 2.57 | 4830 | Q10:8 Q6:84 Q4:3304 Q3:1478 Q1:255 |
| alpaca_c16 | nano_q4s0 | 2148.3 | - | 0.06 | 6.54 | 53.9 | 2.50 | 4981 | Q10:9 Q6:65 Q4:2553 Q3:2378 Q2:15 Q1:199 |
| alpaca_c4 | nano_q4s | 1071.9 | - | 0.06 | 3.41 | 38.7 | 2.59 | 1995 | Q10:29 Q6:32 Q4:1953 Q2:1 Q1:39 |
| alpaca_c4 | nano_q4s0 | 1048.6 | - | 0.08 | 3.49 | 39.4 | 2.60 | 2005 | Q16:1 Q10:27 Q6:30 Q4:1964 Q3:2 Q1:45 |
| alpaca_c64 | nano_q4s | 3855.0 | - | 14.13 | 15.44 | 63.8 | 1.91 | 19381 | Q10:5 Q6:4 Q4:594 Q3:3937 Q2:14908 Q1:17385 |
| alpaca_c64 | nano_q4s0 | 3862.4 | - | 14.09 | 15.15 | 82.7 | 2.08 | 10423 | Q10:6 Q6:7 Q4:743 Q3:4632 Q2:5088 Q1:32577 |
| gsm8k_c1 | nano_q4s | 735.9 | - | 0.06 | 1.26 | 23.1 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q4s0 | 734.8 | - | 0.06 | 1.26 | 23.7 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q4s | 3132.7 | - | 0.07 | 4.44 | 62.2 | 4.72 | 3189 | Q16:33 Q10:70 Q6:3118 Q4:12 Q2:1 Q1:410 |
| gsm8k_c16 | nano_q4s0 | 3110.4 | - | 0.05 | 4.55 | 65.8 | 4.65 | 3323 | Q16:27 Q10:48 Q6:3140 Q4:94 Q3:37 Q2:12 Q1:12 |
| gsm8k_think_c1 | nano_q4s | 768.8 | - | 0.06 | 1.21 | 23.9 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q4s0 | 767.8 | - | 0.05 | 1.21 | 23.6 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q4s | 3268.4 | - | 0.06 | 4.20 | 62.3 | 4.68 | 3432 | Q16:30 Q10:76 Q6:3353 Q2:12 Q1:380 |
| gsm8k_think_c16 | nano_q4s0 | 3159.3 | - | 0.05 | 4.38 | 66.2 | 4.62 | 3553 | Q16:43 Q10:31 Q6:3330 Q4:109 Q3:63 Q2:12 Q1:90 |
| humaneval_c1 | nano_q4s | 1114.7 | - | 0.05 | 0.66 | 26.8 | 11.28 | 355 | Q16:374 Q10:2 |
| humaneval_c1 | nano_q4s0 | 1111.2 | - | 0.05 | 0.66 | 27.4 | 11.28 | 355 | Q16:373 Q10:3 |
| humaneval_c16 | nano_q4s | 3160.8 | - | 0.05 | 4.07 | 116.2 | 11.26 | 1163 | Q16:1205 Q2:1 Q1:412 |
| humaneval_c16 | nano_q4s0 | 3186.3 | - | 0.05 | 3.84 | 112.1 | 9.47 | 1424 | Q16:1126 Q6:143 Q3:119 Q2:74 Q1:13 |
| humaneval_c4 | nano_q4s | 2062.4 | - | 0.05 | 1.30 | 60.4 | 10.58 | 400 | Q16:411 Q6:4 Q4:2 Q2:3 Q1:26 |
| humaneval_c4 | nano_q4s0 | 2045.6 | - | 0.06 | 1.33 | 56.4 | 10.73 | 394 | Q16:405 Q6:2 Q4:3 Q2:2 Q1:33 |
| humaneval_c64 | nano_q4s | 4689.7 | - | 0.05 | 11.43 | 169.5 | 5.65 | 5846 | Q16:99 Q10:461 Q6:5241 Q4:117 Q2:1 Q1:772 |
| humaneval_c64 | nano_q4s0 | 4569.5 | - | 0.05 | 11.75 | 143.6 | 5.52 | 6040 | Q16:61 Q10:54 Q6:5962 Q2:33 Q1:583 |
| long_c1 | nano_q4s | 238.9 | - | 0.07 | 3.19 | 117.9 | 2.57 | 1180 | Q16:1204 |
| long_c1 | nano_q4s0 | 238.6 | - | 0.06 | 3.20 | 116.0 | 2.57 | 1180 | Q16:1204 |
| long_c16 | nano_q4s | 773.6 | - | 11.81 | 17.35 | 267.6 | 2.13 | 3209 | Q16:1 Q6:14 Q4:88 Q3:3131 Q2:20 Q1:893 |
| long_c16 | nano_q4s0 | 755.2 | - | 7.51 | 17.71 | 238.5 | 2.13 | 2854 | Q16:9 Q6:4 Q4:77 Q3:2702 Q2:84 Q1:1717 |
| warmup | nano_q4s | 661.1 | 1.12x | 0.07 | 3.47 | 46.6 | - | - | - |
| warmup | nano_q4s0 | 590.9 | - | 0.06 | 3.49 | 45.6 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4s0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4s0_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4s0_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4s0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4s0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4s0_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4s0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4s0_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4s0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 66 | 66 | 176 / 176 |
| nano_q4s0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4s0_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4s0_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4s0_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4s0_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4s0_spec | 179669 | 17360 | 9.7% | 193 | 909 | 733 | 176 / 176 |
| nano_q4s_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4s_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4s_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4s_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4s_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4s_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4s_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4s_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4s_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 66 | 66 | 176 / 176 |
| nano_q4s_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4s_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4s_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4s_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4s_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4s_spec | 179669 | 17360 | 9.7% | 193 | 909 | 733 | 176 / 176 |

## What each server logged

### nano_q4s0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 68.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 48.0 s
```

### nano_q4s

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 3.8 s
```

