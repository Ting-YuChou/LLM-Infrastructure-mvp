# Run s16b-20261123-181342-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 11 |
| nano_deps | 0 | 13 |
| serve | 0 | 1615 |
| environment | 0 | 16 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_mp_fla | warmup | True | 573.1 | 599.14 | 1364.04 | 8.01 | 150.49 | 17.73 | 1756.93 |
| nano_w4a_mp_fla | w1_c1 | True | 158.9 | 45.82 | 58.42 | 6.12 | 6.69 | 6.12 | 1607.52 |
| nano_w4a_mp_fla | w1_c4 | True | 581.0 | 88.39 | 100.75 | 6.53 | 7.14 | 6.55 | 1753.84 |
| nano_w4a_mp_fla | w1_c16 | True | 1492.5 | 175.62 | 1179.44 | 8.04 | 49.85 | 8.26 | 2426.72 |
| nano_w4a_mp_fla | w1_c64 | True | 2117.6 | 631.87 | 4554.23 | 15.44 | 156.21 | 30.87 | 8516.69 |
| nano_w4a_mp_fla | w1u_c1 | True | 144.9 | 103.30 | 118.50 | 6.12 | 6.53 | 6.12 | 880.73 |
| nano_w4a_mp_fla | w1u_c16 | True | 908.2 | 582.64 | 1315.79 | 8.03 | 150.76 | 12.98 | 2228.15 |
| nano_w4a_mp_fla | w2b | True | 688.3 | 373.89 | 4204.23 | 9.13 | 167.32 | 14.58 | 2287.45 |
| nano_w4a_mp_fla_mbt8192 | w2b | True | 708.8 | 413.55 | 4275.69 | 9.12 | 218.65 | 14.40 | 2249.76 |
| nano_w4a_mp | warmup | True | 540.9 | 663.97 | 1443.43 | 8.02 | 165.76 | 18.69 | 1863.20 |
| nano_w4a_mp | w1_c1 | True | 159.8 | 36.55 | 48.45 | 6.12 | 6.63 | 6.13 | 1598.89 |
| nano_w4a_mp | w1_c4 | True | 589.6 | 62.27 | 74.70 | 6.53 | 7.20 | 6.54 | 1729.40 |
| nano_w4a_mp | w1_c16 | True | 1387.8 | 400.53 | 799.87 | 8.05 | 106.03 | 10.29 | 2957.50 |
| nano_w4a_mp | w1_c64 | True | 2022.6 | 683.51 | 5008.76 | 15.47 | 170.78 | 32.40 | 8946.76 |
| nano_w4a_mp | w1u_c1 | True | 143.2 | 112.15 | 133.00 | 6.12 | 6.64 | 6.12 | 889.95 |
| nano_w4a_mp | w1u_c16 | True | 858.2 | 664.58 | 1444.29 | 8.03 | 166.18 | 13.35 | 2360.02 |
| nano_w4a_mp | w2b | True | 660.3 | 355.35 | 4770.48 | 9.13 | 183.61 | 14.59 | 2338.46 |
| nano_w4a_mp_mbt8192 | w2b | True | 654.0 | 585.15 | 4903.73 | 9.11 | 236.69 | 14.32 | 2323.42 |
| vllm_w4a | warmup | True | 514.3 | 702.14 | 1526.91 | 8.48 | 136.63 | 19.48 | 1954.25 |
| vllm_w4a | w1_c1 | True | 150.1 | 59.95 | 69.55 | 6.45 | 6.83 | 6.44 | 1703.03 |
| vllm_w4a | w1_c4 | True | 524.6 | 174.84 | 211.00 | 6.94 | 7.32 | 6.93 | 1943.57 |
| vllm_w4a | w1_c16 | True | 1268.7 | 565.30 | 1351.63 | 8.52 | 115.74 | 10.00 | 2902.55 |
| vllm_w4a | w1_c64 | True | 1798.4 | 737.69 | 4119.60 | 16.43 | 151.86 | 35.12 | 9698.06 |
| vllm_w4a | w1u_c1 | True | 133.0 | 145.54 | 152.87 | 6.44 | 6.74 | 6.44 | 962.70 |
| vllm_w4a | w1u_c16 | True | 816.8 | 676.46 | 1484.98 | 8.49 | 136.41 | 14.07 | 2490.97 |
| vllm_w4a | w2b | True | 641.1 | 287.44 | 4596.55 | 9.61 | 152.83 | 15.56 | 2534.80 |

## nano's step trace: nano_w4a_mp_fla_mbt8192 (1 sessions, one per workload)

### Session 0

Session: 34.61 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1545 | 16.88 | 49% | 10.9 | 0.8 / 0.9 | 0 | 15.0 |
| prompt rows 1-256 | 62 | 1.75 | 5% | 28.2 | 55.7 / 56.9 | 15,872 | 12.5 |
| 257-896 | 16 | 0.71 | 2% | 44.7 | 58.9 / 67.9 | 9,473 | 12.1 |
| 897-2,048 | 2 | 0.34 | 1% | 169.3 | 270.2 / 270.2 | 2,048 | 9.5 |
| past 2,048 | 35 | 14.92 | 43% | 426.3 | 386.2 / 549.0 | 230,661 | 7.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 142 | 28.5 / 29.5 / 30.6 | 85.3 / 32.4 / 244.1 | 69.6 / 2.5 / 26.0 | 1.0 | 248.7 / 117.3 / 574.4 | 14.8 / 2.3 / 15.1 | 446.8 / 183.0 / 1367.9 |
| miss | 50 | 30.1 / 29.9 / 31.3 | 285.0 / 303.8 / 519.0 | 381.6 / 187.9 / 1105.6 | 1.3 | 1045.7 / 1098.6 / 1650.8 | 12.7 / 2.2 / 63.2 | 1755.1 / 1825.4 / 2755.4 |

## nano's step trace: nano_w4a_mp_fla (8 sessions, one per workload)

### Session 0

Session: 3.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.02 | 29% | 8.4 | 0.5 / 0.6 | 0 | 15.5 |
| 897-2,048 | 18 | 2.47 | 71% | 137.3 | 134.8 / 136.2 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 6.2 / 6.0 / 8.0 | 82.1 / 75.3 / 137.4 | 206.0 / 149.3 / 622.4 | 1.4 | 330.0 / 299.5 / 448.8 | 1.9 / 1.9 / 2.9 | 626.3 / 589.0 / 1106.6 |

### Session 1

Session: 16.11 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.64 | 97% | 6.1 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.45 | 3% | 45.2 | 35.5 / 38.4 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.7 / 4.6 / 5.6 | 1.0 / 1.0 / 1.1 | 2.2 / 0.9 / 14.0 | 1.0 | 36.8 / 36.8 / 39.4 | 0.5 / 0.5 / 0.6 | 45.2 / 43.9 / 57.5 |

### Session 2

Session: 7.04 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.68 | 95% | 6.6 | 0.6 / 0.7 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.35 | 5% | 43.8 | 41.6 / 46.4 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.7 / 4.8 / 5.7 | 20.3 / 24.7 / 33.7 | 1.7 / 1.9 / 2.0 | 1.0 | 54.4 / 44.8 / 86.0 | 0.6 / 0.6 / 0.7 | 81.7 / 80.4 / 94.3 |

### Session 3

Session: 10.96 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1015 | 8.31 | 76% | 8.2 | 0.7 / 0.8 | 0 | 15.9 |
| prompt rows 1-256 | 7 | 0.28 | 3% | 39.4 | 41.7 / 43.8 | 512 | 3.0 |
| 897-2,048 | 18 | 2.38 | 22% | 132.0 | 135.6 / 136.6 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 5.0 / 4.8 / 6.7 | 31.9 / 32.0 / 54.0 | 3.9 / 4.2 / 4.4 | 1.0 | 68.1 / 86.4 / 91.3 | 2.3 / 1.4 / 1.9 | 111.1 / 111.4 / 147.7 |
| miss | 32 | 6.6 / 6.6 / 8.3 | 63.7 / 47.6 / 138.8 | 198.9 / 150.2 / 566.5 | 1.4 | 330.3 / 301.1 / 450.8 | 2.1 / 2.1 / 3.0 | 601.5 / 590.5 / 1055.8 |

### Session 4

Session: 30.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1005 | 15.27 | 49% | 15.2 | 1.0 / 1.2 | 0 | 59.7 |
| prompt rows 1-256 | 4 | 0.21 | 1% | 51.4 | 42.8 / 43.0 | 512 | 13.5 |
| 257-896 | 2 | 0.13 | 0% | 63.3 | 142.1 / 142.1 | 958 | 32.5 |
| 897-2,048 | 105 | 15.31 | 50% | 145.8 | 139.5 / 140.1 | 199,186 | 49.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.1 / 4.9 / 6.8 | 254.6 / 263.7 / 317.9 | 19.6 / 9.5 / 80.3 | 1.0 | 122.5 / 103.1 / 199.9 | 42.4 / 19.8 / 71.9 | 444.2 / 449.6 / 518.4 |
| miss | 195 | 6.5 / 6.8 / 8.3 | 151.5 / 139.0 / 277.1 | 590.0 / 156.0 / 2435.1 | 1.5 | 366.8 / 310.3 / 465.8 | 17.1 / 6.7 / 7.5 | 1131.9 / 749.4 / 2986.6 |

### Session 5

Session: 8.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.79 | 88% | 6.1 | 0.6 / 0.6 | 0 | 1.0 |
| 897-2,048 | 10 | 1.04 | 12% | 103.7 | 56.0 / 60.2 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.2 / 7.6 / 8.6 | 1.2 / 1.2 / 1.3 | 0.1 / 0.1 / 0.1 | 1.0 | 93.1 / 91.3 / 109.6 | 0.7 / 0.7 / 0.8 | 102.4 / 101.3 / 118.1 |

### Session 6

Session: 9.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 493 | 4.12 | 46% | 8.4 | 0.7 / 0.8 | 0 | 15.8 |
| 897-2,048 | 36 | 4.88 | 54% | 135.5 | 135.5 / 136.8 | 65,536 | 8.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 7.0 / 6.8 / 8.5 | 79.8 / 57.5 / 139.3 | 138.5 / 63.3 / 478.0 | 1.4 | 334.8 / 301.7 / 451.7 | 2.3 / 2.1 / 3.3 | 562.5 / 575.0 / 843.3 |

### Session 7

Session: 35.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1473 | 15.83 | 44% | 10.7 | 0.9 / 1.0 | 0 | 15.1 |
| prompt rows 1-256 | 51 | 1.76 | 5% | 34.5 | 57.8 / 60.2 | 12,991 | 12.5 |
| 257-896 | 23 | 0.77 | 2% | 33.5 | 60.5 / 158.7 | 14,589 | 12.9 |
| 897-2,048 | 113 | 17.30 | 49% | 153.1 | 156.0 / 172.7 | 226,378 | 10.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 28.3 / 28.6 / 29.5 | 48.0 / 34.5 / 122.8 | 107.9 / 3.7 / 181.1 | 1.0 | 154.9 / 120.7 / 314.8 | 7.3 / 2.4 / 8.4 | 346.5 / 183.3 / 797.6 |
| miss | 49 | 28.8 / 28.9 / 29.9 | 77.0 / 83.1 / 129.7 | 584.3 / 325.9 / 2205.1 | 3.1 | 602.2 / 634.4 / 646.1 | 3.2 / 2.3 / 4.8 | 1295.5 / 1094.3 / 2949.7 |

## nano's step trace: nano_w4a_mp_mbt8192 (1 sessions, one per workload)

### Session 0

Session: 37.51 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1636 | 16.93 | 45% | 10.4 | 0.8 / 0.9 | 0 | 14.1 |
| prompt rows 1-256 | 68 | 1.12 | 3% | 16.5 | 38.1 / 38.7 | 17,408 | 13.2 |
| 257-896 | 9 | 0.29 | 1% | 31.7 | 41.2 / 44.3 | 4,865 | 11.2 |
| 897-2,048 | 2 | 0.16 | 0% | 79.1 | 46.5 / 46.5 | 2,304 | 9.0 |
| past 2,048 | 36 | 19.01 | 51% | 528.1 | 540.2 / 630.9 | 237,573 | 7.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 141 | 29.0 / 29.8 / 30.9 | 94.9 / 13.7 / 333.5 | 69.9 / 1.7 / 7.4 | 1.0 | 277.1 / 78.7 / 698.7 | 22.2 / 2.7 / 61.7 | 493.1 / 153.3 / 955.0 |
| miss | 51 | 28.8 / 28.8 / 30.1 | 322.9 / 316.5 / 563.8 | 452.6 / 55.7 / 1231.6 | 1.4 | 1208.5 / 1253.4 / 1915.9 | 14.9 / 2.5 / 57.8 | 2027.8 / 1933.4 / 3464.4 |

## nano's step trace: nano_w4a_mp (8 sessions, one per workload)

### Session 0

Session: 3.75 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.00 | 27% | 8.2 | 0.7 / 0.8 | 0 | 15.5 |
| 897-2,048 | 18 | 2.75 | 73% | 152.7 | 104.1 / 104.9 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 7.0 / 7.1 / 8.6 | 84.2 / 78.9 / 154.0 | 224.0 / 165.5 / 674.5 | 1.4 | 366.6 / 330.7 / 495.9 | 2.3 / 2.4 / 3.4 | 684.1 / 654.0 / 1196.2 |

### Session 1

Session: 16.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.64 | 98% | 6.1 | 0.6 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.36 | 2% | 35.8 | 25.3 / 26.8 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 5.0 / 4.9 / 5.9 | 1.2 / 1.2 / 1.2 | 2.2 / 0.9 / 13.8 | 1.0 | 26.6 / 26.3 / 27.7 | 0.4 / 0.4 / 0.5 | 35.4 / 34.5 / 47.6 |

### Session 2

Session: 6.93 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.68 | 96% | 6.5 | 0.6 / 0.7 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.26 | 4% | 32.0 | 31.3 / 32.8 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.7 / 4.7 / 5.7 | 11.8 / 13.4 / 20.6 | 1.7 / 1.8 / 2.0 | 1.0 | 39.7 / 32.6 / 60.0 | 0.5 / 0.6 / 0.7 | 58.4 / 59.3 / 68.2 |

### Session 3

Session: 11.79 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1015 | 8.68 | 74% | 8.6 | 0.8 / 0.8 | 0 | 15.8 |
| prompt rows 1-256 | 10 | 0.49 | 4% | 49.5 | 78.9 / 337.2 | 621 | 5.2 |
| 897-2,048 | 19 | 2.61 | 22% | 137.3 | 67.7 / 104.7 | 32,659 | 10.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 5.5 / 5.1 / 8.2 | 99.9 / 44.1 / 267.0 | 4.5 / 5.4 / 6.5 | 1.0 | 174.8 / 69.2 / 338.6 | 7.3 / 2.3 / 21.2 | 292.0 / 322.5 / 399.0 |
| miss | 32 | 7.1 / 7.0 / 8.8 | 67.7 / 65.7 / 145.7 | 52.4 / 0.2 / 171.9 | 1.4 | 320.3 / 331.7 / 496.4 | 4.8 / 2.3 / 7.3 | 452.2 / 446.3 / 640.8 |

### Session 4

Session: 32.35 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1014 | 15.23 | 47% | 15.0 | 1.2 / 1.3 | 0 | 59.2 |
| prompt rows 1-256 | 5 | 0.19 | 1% | 37.5 | 33.6 / 51.8 | 558 | 16.6 |
| 257-896 | 1 | 0.08 | 0% | 84.9 | 111.4 / 111.4 | 713 | 63.0 |
| 897-2,048 | 104 | 16.85 | 52% | 162.1 | 104.5 / 106.3 | 199,385 | 48.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.7 / 5.6 / 7.6 | 273.6 / 285.4 / 364.0 | 9.2 / 8.3 / 10.3 | 1.0 | 166.2 / 93.3 / 324.1 | 41.0 / 12.8 / 68.7 | 495.6 / 502.2 / 554.0 |
| miss | 195 | 6.9 / 7.1 / 8.5 | 217.7 / 154.1 / 492.9 | 578.7 / 106.6 / 2496.1 | 1.5 | 399.8 / 339.3 / 507.4 | 22.4 / 6.7 / 7.6 | 1225.4 / 672.2 / 3395.1 |

### Session 5

Session: 8.93 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.79 | 87% | 6.1 | 0.5 / 0.6 | 0 | 1.0 |
| 897-2,048 | 10 | 1.14 | 13% | 113.6 | 35.7 / 41.2 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.0 / 7.2 / 8.6 | 1.0 / 1.0 / 1.2 | 0.1 / 0.1 / 0.1 | 1.0 | 103.8 / 101.4 / 125.0 | 0.6 / 0.6 / 0.6 | 112.5 / 110.3 / 133.2 |

### Session 6

Session: 9.52 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 493 | 4.06 | 43% | 8.2 | 0.6 / 0.7 | 0 | 15.8 |
| 897-2,048 | 36 | 5.47 | 57% | 151.9 | 103.9 / 104.6 | 65,536 | 8.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 6.7 / 6.7 / 8.5 | 90.9 / 80.6 / 156.4 | 151.5 / 72.4 / 527.5 | 1.4 | 374.1 / 331.9 / 498.1 | 2.2 / 2.1 / 3.0 | 625.5 / 652.6 / 930.8 |

### Session 7

Session: 37.17 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1482 | 15.19 | 41% | 10.3 | 0.9 / 1.0 | 0 | 14.9 |
| prompt rows 1-256 | 69 | 1.51 | 4% | 21.9 | 38.7 / 40.1 | 17,597 | 13.4 |
| 257-896 | 15 | 0.72 | 2% | 47.9 | 43.7 / 147.2 | 7,998 | 12.4 |
| 897-2,048 | 113 | 19.75 | 53% | 174.8 | 133.7 / 147.8 | 225,291 | 10.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 28.9 / 29.0 / 29.9 | 47.3 / 18.5 / 142.5 | 122.4 / 2.8 / 357.5 | 1.0 | 158.0 / 83.0 / 357.9 | 13.0 / 2.3 / 46.7 | 369.5 / 164.7 / 801.1 |
| miss | 49 | 27.3 / 27.3 / 28.8 | 109.3 / 129.0 / 152.0 | 614.3 / 181.8 / 2501.9 | 3.1 | 683.7 / 717.2 / 731.8 | 3.6 / 2.1 / 4.9 | 1438.2 / 1083.9 / 3337.9 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_mp_fla_mbt8192_w2b | 835590 | 577536 | 69.1% | 142 | 390 | 158 | 232 / 232 |
| nano_w4a_mp_fla_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_mp_fla_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_mp_fla_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 392 | 241 / 241 |
| nano_w4a_mp_mbt8192_w2b | 835590 | 573440 | 68.6% | 141 | 390 | 156 | 234 / 234 |
| nano_w4a_mp_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_mp_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_mp_w2b | 835590 | 584704 | 70.0% | 143 | 391 | 391 | 241 / 241 |

## What each server logged

### nano_w4a_mp

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mp_fla

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23747 blocks (379952 tokens, 11.60 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.6 s
```

### nano_w4a_mp_fla_mbt8192

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 232 state checkpoints, 11.13 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22967 blocks (367472 tokens, 11.21 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.16 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mp_mbt8192

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 234 state checkpoints, 11.23 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23056 blocks (368896 tokens, 11.26 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.03 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=10282) INFO 11-24 02:32:58 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=10282) INFO 11-24 02:33:24 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=10282) INFO 11-24 02:33:25 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=10282) INFO 11-24 02:33:25 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=10586) INFO 11-24 02:33:42 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=10586) INFO 11-24 02:33:47 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=10586) INFO 11-24 02:33:47 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=10586) INFO 11-24 02:33:47 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=10586) INFO 11-24 02:33:47 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=10586) INFO 11-24 02:33:47 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=10586) INFO 11-24 02:33:51 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=10586) INFO 11-24 02:33:51 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=10586) INFO 11-24 02:33:51 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=10586) INFO 11-24 02:35:52 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=10586) INFO 11-24 02:35:52 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=10586) INFO 11-24 02:35:52 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=10586) INFO 11-24 02:36:15 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:08,  5.56it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.27it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:09,  5.18it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:09, 

Capturing CUDA graphs (FULL):   0%|        
```

