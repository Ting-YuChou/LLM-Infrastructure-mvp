# Run s16c-20261123-194928-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 83 |
| download_bf16 | 0 | 87 |
| install_venv | 0 | 314 |
| nano_deps | 0 | 13 |
| serve | 0 | 879 |
| environment | 0 | 4 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_mp_fla1024 | warmup | True | 489.6 | 734.96 | 1959.90 | 8.04 | 151.56 | 17.76 | 2061.19 |
| nano_w4a_mp_fla1024 | w1_c1 | True | 159.6 | 33.72 | 46.00 | 6.14 | 6.71 | 6.14 | 1600.02 |
| nano_w4a_mp_fla1024 | w1_c4 | True | 589.3 | 60.38 | 70.46 | 6.55 | 7.10 | 6.56 | 1733.05 |
| nano_w4a_mp_fla1024 | w1_c16 | True | 1419.8 | 424.42 | 1194.67 | 8.07 | 50.92 | 8.34 | 2568.57 |
| nano_w4a_mp_fla1024 | w2b | True | 685.9 | 219.55 | 4238.95 | 9.17 | 166.65 | 14.26 | 2180.37 |
| nano_w4a_mp_fla | warmup | True | 576.4 | 605.37 | 1327.99 | 8.04 | 152.14 | 17.79 | 1746.51 |
| nano_w4a_mp_fla | w1_c1 | True | 158.8 | 42.13 | 54.57 | 6.14 | 6.51 | 6.14 | 1608.87 |
| nano_w4a_mp_fla | w1_c4 | True | 583.4 | 76.33 | 87.78 | 6.56 | 7.12 | 6.56 | 1749.37 |
| nano_w4a_mp_fla | w1_c16 | True | 1490.2 | 165.18 | 1192.10 | 8.07 | 49.44 | 8.29 | 2429.02 |
| nano_w4a_mp_fla | w2b | True | 695.8 | 324.16 | 4217.48 | 9.16 | 165.06 | 14.47 | 2225.88 |
| nano_w4a_mp_fla_nsys | w2b | True | 579.8 | 312.70 | 3949.56 | 9.20 | 167.83 | 15.13 | 2375.13 |
| nano_w4a_mp_nsys | w2b | True | 562.1 | 305.82 | 4463.26 | 9.19 | 184.63 | 15.01 | 2380.80 |

## nano's step trace: nano_w4a_mp_fla1024 (5 sessions, one per workload)

### Session 0

Session: 4.11 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.02 | 25% | 8.4 | 0.5 / 0.5 | 0 | 15.5 |
| 897-2,048 | 18 | 3.09 | 75% | 171.6 | 136.6 / 137.8 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 5.8 / 5.9 / 7.0 | 141.0 / 93.0 / 145.4 | 391.8 / 151.1 / 1073.1 | 1.4 | 388.7 / 345.2 / 454.2 | 1.4 / 1.5 / 2.1 | 928.7 / 852.2 / 1679.7 |

### Session 1

Session: 16.03 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.68 | 98% | 6.1 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.33 | 2% | 33.5 | 24.5 / 25.0 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.6 / 4.5 / 5.4 | 0.9 / 0.9 / 1.0 | 2.0 / 0.7 / 13.1 | 1.0 | 25.6 / 25.6 / 26.1 | 0.3 / 0.3 / 0.3 | 33.3 / 32.1 / 45.5 |

### Session 2

Session: 6.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.69 | 96% | 6.6 | 0.4 / 0.5 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.25 | 4% | 30.6 | 30.2 / 31.5 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.2 / 4.3 / 5.1 | 11.9 / 14.2 / 20.4 | 1.5 / 1.7 / 1.8 | 1.0 | 38.5 / 32.4 / 58.5 | 0.4 / 0.4 / 0.6 | 56.6 / 56.9 / 64.8 |

### Session 3

Session: 11.52 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1015 | 8.32 | 72% | 8.2 | 0.5 / 0.5 | 0 | 15.9 |
| prompt rows 1-256 | 7 | 0.80 | 7% | 114.2 | 31.0 / 355.2 | 512 | 2.4 |
| 897-2,048 | 18 | 2.40 | 21% | 133.5 | 136.8 / 138.1 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 4.6 / 4.4 / 6.0 | 104.0 / 37.2 / 290.2 | 4.2 / 5.3 / 5.5 | 1.0 | 238.8 / 338.0 / 392.8 | 2.3 / 1.3 / 1.8 | 353.8 / 362.9 / 433.6 |
| miss | 32 | 5.6 / 5.5 / 7.0 | 66.3 / 47.4 / 141.0 | 199.6 / 151.4 / 581.8 | 1.4 | 334.3 / 303.8 / 454.9 | 1.7 / 1.6 / 2.5 | 607.5 / 598.2 / 1066.6 |

### Session 4

Session: 35.78 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1423 | 14.35 | 40% | 10.1 | 0.6 / 0.6 | 0 | 15.6 |
| prompt rows 1-256 | 60 | 1.96 | 5% | 32.7 | 36.0 / 36.8 | 15,289 | 12.0 |
| 257-896 | 27 | 1.28 | 4% | 47.5 | 39.1 / 123.8 | 15,411 | 11.7 |
| 897-2,048 | 111 | 18.18 | 51% | 163.8 | 157.7 / 174.9 | 223,258 | 10.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 24.1 / 24.0 / 25.2 | 38.7 / 22.1 / 115.5 | 98.0 / 2.3 / 180.2 | 1.0 | 145.8 / 82.5 / 318.0 | 12.4 / 2.7 / 39.1 | 319.0 / 153.3 / 549.7 |
| miss | 49 | 24.6 / 24.2 / 26.3 | 103.5 / 90.8 / 133.4 | 564.7 / 162.5 / 2223.6 | 3.1 | 622.0 / 639.0 / 647.0 | 2.5 / 1.5 / 3.1 | 1317.2 / 961.1 / 2975.1 |

## nano's step trace: nano_w4a_mp_fla_nsys (1 sessions, one per workload)

### Session 0

Session: 42.33 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1455 | 22.17 | 52% | 15.2 | 0.8 / 1.1 | 0 | 15.4 |
| prompt rows 1-256 | 39 | 1.95 | 5% | 50.0 | 63.5 / 67.5 | 9,921 | 11.1 |
| 257-896 | 25 | 1.05 | 2% | 42.1 | 70.9 / 147.9 | 15,083 | 12.2 |
| 897-2,048 | 114 | 17.15 | 41% | 150.5 | 157.3 / 176.3 | 225,882 | 10.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 144 | 24.5 / 24.9 / 26.9 | 55.9 / 48.2 / 120.5 | 107.9 / 3.7 / 433.0 | 1.0 | 159.3 / 135.9 / 317.5 | 7.7 / 2.2 / 6.9 | 355.2 / 217.5 / 886.5 |
| miss | 48 | 25.8 / 25.5 / 27.7 | 86.7 / 100.9 / 134.9 | 589.9 / 326.3 / 2222.6 | 3.1 | 609.4 / 638.6 / 647.8 | 2.5 / 1.6 / 4.0 | 1314.4 / 1128.7 / 2922.3 |

## nano's step trace: nano_w4a_mp_fla (5 sessions, one per workload)

### Session 0

Session: 3.52 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.02 | 29% | 8.4 | 0.5 / 0.7 | 0 | 15.5 |
| 897-2,048 | 18 | 2.50 | 71% | 138.8 | 136.4 / 137.7 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 6.6 / 6.2 / 8.5 | 80.0 / 75.1 / 136.7 | 210.2 / 150.8 / 633.8 | 1.4 | 334.4 / 303.1 / 453.1 | 1.5 / 1.4 / 2.7 | 632.7 / 592.3 / 1123.5 |

### Session 1

Session: 16.11 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.67 | 97% | 6.1 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.43 | 3% | 42.7 | 33.3 / 34.1 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.9 / 4.5 / 6.9 | 0.9 / 0.9 / 1.1 | 2.0 / 0.7 / 13.0 | 1.0 | 34.4 / 34.5 / 35.1 | 0.2 / 0.3 / 0.3 | 42.5 / 40.6 / 53.9 |

### Session 2

Session: 7.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.70 | 96% | 6.6 | 0.4 / 0.4 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.31 | 4% | 38.9 | 38.9 / 40.2 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.3 / 4.4 / 5.2 | 18.0 / 22.5 / 28.0 | 1.4 / 1.6 / 1.7 | 1.0 | 49.0 / 40.2 / 74.3 | 0.4 / 0.5 / 0.6 | 73.2 / 74.1 / 81.7 |

### Session 3

Session: 10.98 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1015 | 8.32 | 76% | 8.2 | 0.5 / 0.5 | 0 | 15.9 |
| prompt rows 1-256 | 7 | 0.26 | 2% | 36.6 | 39.1 / 41.3 | 512 | 3.0 |
| 897-2,048 | 18 | 2.40 | 22% | 133.5 | 136.9 / 138.0 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 4.8 / 4.6 / 6.5 | 28.1 / 27.9 / 50.3 | 3.5 / 3.7 / 4.0 | 1.0 | 63.7 / 78.2 / 85.7 | 2.0 / 1.1 / 1.8 | 102.1 / 101.8 / 137.7 |
| miss | 32 | 5.6 / 5.7 / 6.9 | 64.9 / 44.7 / 140.3 | 203.6 / 151.1 / 583.6 | 1.4 | 334.3 / 303.4 / 453.6 | 1.3 / 1.3 / 2.1 | 609.8 / 596.4 / 1072.6 |

### Session 4

Session: 35.28 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1454 | 15.00 | 43% | 10.3 | 0.6 / 0.6 | 0 | 15.4 |
| prompt rows 1-256 | 47 | 1.93 | 5% | 41.0 | 53.5 / 54.6 | 11,967 | 11.7 |
| 257-896 | 24 | 0.95 | 3% | 39.7 | 56.1 / 148.7 | 15,608 | 12.2 |
| 897-2,048 | 113 | 17.39 | 49% | 153.9 | 157.5 / 174.7 | 226,383 | 10.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 24.3 / 24.0 / 25.4 | 45.6 / 34.2 / 116.4 | 113.3 / 3.4 / 199.5 | 1.0 | 157.1 / 112.3 / 315.5 | 10.6 / 1.8 / 6.9 | 350.9 / 174.4 / 799.3 |
| miss | 49 | 24.5 / 24.2 / 26.1 | 87.2 / 104.9 / 137.6 | 584.2 / 327.9 / 2219.5 | 3.1 | 607.9 / 637.6 / 647.7 | 2.3 / 1.5 / 2.9 | 1306.1 / 1106.8 / 2977.5 |

## nano's step trace: nano_w4a_mp_nsys (1 sessions, one per workload)

### Session 0

Session: 43.66 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1452 | 21.26 | 49% | 14.6 | 0.8 / 1.1 | 0 | 15.3 |
| prompt rows 1-256 | 57 | 1.66 | 4% | 29.1 | 42.4 / 46.1 | 14,301 | 12.3 |
| 257-896 | 22 | 0.97 | 2% | 44.1 | 49.0 / 137.9 | 13,074 | 13.0 |
| 897-2,048 | 112 | 19.77 | 45% | 176.5 | 135.0 / 150.3 | 224,535 | 10.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 144 | 24.1 / 24.4 / 26.6 | 47.5 / 24.5 / 148.4 | 110.4 / 2.6 / 366.9 | 1.0 | 165.4 / 91.2 / 363.7 | 12.8 / 1.9 / 33.4 | 360.2 / 160.5 / 889.6 |
| miss | 48 | 25.7 / 25.0 / 27.3 | 107.4 / 134.8 / 156.2 | 650.8 / 364.1 / 2510.2 | 3.1 | 692.2 / 722.2 / 732.3 | 3.0 / 1.6 / 3.4 | 1479.0 / 1264.3 / 3325.5 |

## nsys: GPU idle and host launches: nano_w4a_mp_fla_nsys.sqlite 
Window: steps 314-893 (580), 10752.2 ms; GPU busy 10214.3 ms (95.0%), idle 537.9 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 102545 | 86.7 |
| 20-100 us | 5333 | 315.0 |
| 0.1-1 ms | 765 | 121.0 |
| 1-10 ms | 7 | 15.1 |
| >= 10 ms | 0 | 0.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| prompt rows 1-256 | forward | 5022 | 341.1 |
| - | gaps < 10 us (kernel to kernel) | 101797 | 77.2 |
| 257-896 | forward | 1078 | 65.8 |
| 897-2,048 | prepare | 21 | 8.9 |
| 257-896 | prepare | 35 | 8.2 |
| 257-896 | schedule | 19 | 6.1 |
| decode only | collect | 497 | 5.8 |
| 897-2,048 | forward | 109 | 5.7 |
| prompt rows 1-256 | prepare | 28 | 5.1 |
| decode only | postprocess | 2 | 3.9 |
| 897-2,048 | between steps | 1 | 3.0 |
| 897-2,048 | schedule | 7 | 2.9 |
| prompt rows 1-256 | schedule | 9 | 1.5 |
| decode only | replay | 4 | 0.8 |
| 257-896 | in a step, no phase | 5 | 0.8 |
| 897-2,048 | in a step, no phase | 3 | 0.5 |
| prompt rows 1-256 | in a step, no phase | 4 | 0.5 |
| 257-896 | collect | 3 | 0.0 |
| 897-2,048 | collect | 2 | 0.0 |
| decode only | forward | 2 | 0.0 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 529 | 9.2 / 9.3 | 1.2 / 1.3 | 0.4 / 0.4 | 2 / 2 | 342 / 369 | 1 / 1 | 7.80 / 7.90 | 9.2 / 9.3 | 0.0 / 0.0 (3) |
| prompt rows 1-256 | 13 | 69.3 / 71.0 | 68.8 / 69.3 | 7.6 / 7.7 | 828 / 828 | 36 / 58 | 11 / 13 | 0.01 / 0.01 | 35.3 / 35.5 | 27.7 / 34.1 (357) |
| 257-896 | 11 | 75.5 / 158.3 | 75.3 / 158.1 | 8.6 / 79.7 | 974 / 1126 | 47 / 1534 | 14 / 169 | 0.01 / 4.91 | 58.6 / 84.5 | 2.3 / 17.8 (94) |
| 897-2,048 | 27 | 142.6 / 177.7 | 142.3 / 177.4 | 51.9 / 83.4 | 1036 / 1224 | 1047 / 1530 | 125 / 188 | 0.01 / 0.01 | 158.6 / 162.6 | 1.5 / 4.8 (50) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 8.42 | | collect: cudaEventSynchronize | 8.386 | | gemm_w4g32_kernel | 4.386 |
| replay | 0.79 | |  |  | | _paged_decode_split_kernel | 1.640 |
| sample | 0.25 | |  |  | | _gemv_kernel | 1.419 |
| postprocess | 0.14 | |  |  | | _gdn_decode_kernel | 1.186 |
| schedule | 0.07 | |  |  | | _add_scaled_rms_norm_kernel | 0.211 |
|  |  | |  |  | | _dense_gemm_kernel | 0.144 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.081 |
|  |  | |  |  | | _paged_decode_reduce_kernel | 0.030 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 65.55 | | collect: cudaEventSynchronize | 0.011 | | gemm_w4g32_kernel | 22.750 |
| schedule | 1.37 | |  |  | | _paged_prefill_kernel | 3.150 |
| prepare | 1.29 | |  |  | | _gemv_kernel | 1.420 |
| postprocess | 0.70 | |  |  | | _paged_decode_split_kernel | 1.294 |
| sample | 0.30 | |  |  | | _gdn_decode_kernel | 0.895 |
| collect | 0.05 | |  |  | | _fla_solve_tril_kernel | 0.697 |
|  |  | |  |  | | _fla_states_kernel | 0.650 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.602 |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 98.59 | | collect: cudaEventSynchronize | 1.204 | | gemm_w4g32_kernel | 45.248 |
| schedule | 2.54 | | launch: cudaHostAlloc | 0.006 | | _paged_prefill_kernel | 5.608 |
| prepare | 1.71 | |  |  | | _gemv_kernel | 1.426 |
| collect | 1.24 | |  |  | | _paged_decode_split_kernel | 1.411 |
| postprocess | 0.32 | |  |  | | _gdn_prefill_inputs_kernel | 1.096 |
| sample | 0.32 | |  |  | | _fla_states_kernel | 1.085 |
|  |  | |  |  | | _gdn_decode_kernel | 0.988 |
|  |  | |  |  | | _fla_solve_tril_kernel | 0.890 |

**897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 120.33 | | collect: cudaEventSynchronize | 0.010 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 84.774 |
| prepare | 2.97 | | launch: cudaHostAlloc | 0.003 | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 21.287 |
| schedule | 1.31 | |  |  | | dequantize_w4g32_kernel | 14.357 |
| postprocess | 0.74 | |  |  | | _paged_prefill_kernel | 8.950 |
| sample | 0.30 | |  |  | | _gdn_prefill_inputs_kernel | 3.420 |
| collect | 0.05 | |  |  | | _silu_and_mul_kernel | 3.256 |
|  |  | |  |  | | _fla_states_kernel | 2.735 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 2.451 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 580 | 4450.0 | 127.93 |
| cuLaunchKernelEx | 28638 | 834.6 | 1.53 |
| cudaLaunchKernel | 20457 | 723.0 | 1.59 |
| cudaGraphLaunch | 529 | 184.2 | 0.76 |
| cudaMemcpyAsync | 4398 | 175.9 | 1.51 |
| cudaMemsetAsync | 832 | 141.1 | 1.54 |
| cudaLaunchKernelExC | 576 | 11.0 | 1.38 |
| cuLaunchKernel | 504 | 9.7 | 1.59 |
| cuKernelGetName | 20457 | 4.9 | 0.04 |
| cudaStreamIsCapturing | 3414 | 3.9 | 0.02 |
| cudaEventRecordWithFlags | 888 | 3.0 | 0.02 |
| cudaEventQuery | 499 | 2.6 | 0.02 |
| cuKernelGetFunction | 504 | 0.6 | 0.05 |
| cudaHostAlloc | 4 | 0.1 | 0.04 |
| cudaEventCreateWithFlags | 3 | 0.0 | 0.02 |

## nsys: GPU idle and host launches: nano_w4a_mp_nsys.sqlite 
Window: steps 314-893 (580), 11031.4 ms; GPU busy 10844.5 ms (98.3%), idle 186.9 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 94534 | 76.0 |
| 20-100 us | 1408 | 72.5 |
| 0.1-1 ms | 140 | 26.9 |
| 1-10 ms | 5 | 11.4 |
| >= 10 ms | 0 | 0.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| prompt rows 1-256 | forward | 1549 | 79.7 |
| - | gaps < 10 us (kernel to kernel) | 93793 | 66.9 |
| 897-2,048 | forward | 35 | 7.0 |
| 897-2,048 | prepare | 15 | 6.8 |
| prompt rows 1-256 | prepare | 35 | 6.2 |
| decode only | collect | 536 | 6.2 |
| 257-896 | forward | 44 | 2.8 |
| 257-896 | schedule | 8 | 2.8 |
| 897-2,048 | schedule | 6 | 2.7 |
| 257-896 | prepare | 15 | 2.7 |
| prompt rows 1-256 | schedule | 11 | 1.7 |
| prompt rows 1-256 | in a step, no phase | 4 | 0.5 |
| 897-2,048 | in a step, no phase | 6 | 0.4 |
| 257-896 | in a step, no phase | 3 | 0.2 |
| 897-2,048 | collect | 11 | 0.1 |
| 257-896 | collect | 4 | 0.0 |
| decode only | sample | 2 | 0.0 |
| 257-896 | postprocess | 2 | 0.0 |
| decode only | forward | 2 | 0.0 |
| prompt rows 1-256 | collect | 1 | 0.0 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 530 | 9.2 / 9.3 | 1.2 / 1.2 | 0.3 / 0.4 | 2 / 2 | 331 / 367 | 1 / 1 | 7.82 / 7.90 | 9.2 / 9.3 | 0.0 / 0.0 (1) |
| prompt rows 1-256 | 14 | 47.7 / 48.8 | 47.4 / 48.7 | 5.8 / 5.9 | 636 / 636 | 36 / 47 | 8 / 11 | 0.01 / 0.01 | 37.1 / 37.3 | 8.6 / 10.8 (98) |
| 257-896 | 9 | 121.9 / 188.8 | 87.5 / 146.3 | 40.0 / 94.6 | 800 / 838 | 1031 / 1562 | 114 / 224 | 32.96 / 70.25 | 81.8 / 104.3 | 0.8 / 6.3 (15) |
| 897-2,048 | 27 | 175.8 / 186.6 | 131.7 / 154.8 | 77.4 / 94.9 | 748 / 840 | 1520 / 1535 | 159 / 221 | 42.73 / 48.86 | 180.1 / 185.0 | 0.8 / 0.9 (34) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 8.61 | | collect: cudaEventSynchronize | 8.572 | | gemm_w4g32_kernel | 4.379 |
| replay | 0.78 | |  |  | | _paged_decode_split_kernel | 1.642 |
| sample | 0.25 | |  |  | | _gemv_kernel | 1.419 |
| postprocess | 0.16 | |  |  | | _gdn_decode_kernel | 1.192 |
| schedule | 0.07 | |  |  | | _add_scaled_rms_norm_kernel | 0.206 |
|  |  | |  |  | | _dense_gemm_kernel | 0.144 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.081 |
|  |  | |  |  | | _paged_decode_reduce_kernel | 0.030 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 43.97 | | collect: cudaEventSynchronize | 0.009 | | gemm_w4g32_kernel | 22.715 |
| schedule | 1.44 | |  |  | | gdn_rule_kernel | 4.420 |
| prepare | 1.32 | |  |  | | _paged_prefill_kernel | 3.141 |
| postprocess | 0.35 | |  |  | | _gemv_kernel | 1.419 |
| sample | 0.28 | |  |  | | _paged_decode_split_kernel | 1.314 |
| collect | 0.04 | |  |  | | _gdn_decode_kernel | 0.893 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.611 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.412 |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 89.20 | | collect: cudaEventSynchronize | 25.485 | | gemm_w4g32_kernel | 43.143 |
| collect | 25.53 | | launch: cudaHostAlloc | 0.013 | | gdn_rule_kernel | 7.541 |
| schedule | 2.47 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 6.194 |
| prepare | 1.85 | |  |  | | _paged_prefill_kernel | 5.751 |
| sample | 0.40 | |  |  | | dequantize_w4g32_kernel | 1.589 |
| postprocess | 0.25 | |  |  | | _gemv_kernel | 1.428 |
|  |  | |  |  | | _paged_decode_split_kernel | 1.424 |
|  |  | |  |  | | _gdn_prefill_rule_kernel | 1.369 |

**897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 105.53 | | collect: cudaEventSynchronize | 32.755 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 83.270 |
| collect | 32.80 | | launch: cudaHostAlloc | 0.005 | | gdn_rule_kernel | 28.899 |
| prepare | 3.07 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 21.991 |
| schedule | 1.13 | |  |  | | dequantize_w4g32_kernel | 14.339 |
| postprocess | 0.68 | |  |  | | _paged_prefill_kernel | 9.027 |
| sample | 0.38 | |  |  | | _gdn_prefill_inputs_kernel | 3.455 |
|  |  | |  |  | | _silu_and_mul_kernel | 3.274 |
|  |  | |  |  | | _gdn_prefill_rule_kernel | 2.864 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 580 | 5657.3 | 119.02 |
| cudaLaunchKernel | 22648 | 1399.5 | 1.76 |
| cuLaunchKernelEx | 13164 | 643.0 | 1.69 |
| cudaGraphLaunch | 530 | 181.0 | 0.74 |
| cudaMemcpyAsync | 4395 | 124.7 | 1.52 |
| cudaMemsetAsync | 864 | 71.9 | 1.51 |
| cudaLaunchKernelExC | 528 | 10.8 | 1.53 |
| cuLaunchKernel | 432 | 10.5 | 1.47 |
| cuKernelGetName | 22648 | 5.0 | 0.03 |
| cudaStreamIsCapturing | 3406 | 4.0 | 0.02 |
| cudaEventRecordWithFlags | 883 | 2.9 | 0.03 |
| cudaEventQuery | 507 | 2.7 | 0.04 |
| cuKernelGetFunction | 432 | 0.5 | 0.03 |
| cudaHostAlloc | 7 | 0.2 | 0.06 |
| cudaEventCreateWithFlags | 5 | 0.0 | 0.00 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_mp_fla1024_w1 | 124928 | 58464 | 46.8% | 58 | 64 | 0 | 64 / 241 |
| nano_w4a_mp_fla1024_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 215 | 241 / 241 |
| nano_w4a_mp_fla_nsys_w2b | 835590 | 584704 | 70.0% | 144 | 389 | 148 | 241 / 241 |
| nano_w4a_mp_fla_w1 | 124928 | 58464 | 46.8% | 58 | 64 | 0 | 64 / 241 |
| nano_w4a_mp_fla_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 215 | 241 / 241 |
| nano_w4a_mp_nsys_w2b | 835590 | 583680 | 69.9% | 144 | 390 | 149 | 241 / 241 |

## What each server logged

### nano_w4a_mp_fla1024

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23747 blocks (379952 tokens, 11.60 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mp_fla

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23747 blocks (379952 tokens, 11.60 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_w4a_mp_fla_nsys

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23723 blocks (379568 tokens, 11.58 GiB); 8.40 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mp_nsys

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23731 blocks (379696 tokens, 11.59 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

