# Run q4p-20261127-100442-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 48 |
| download_w4a | 0 | 95 |
| download_bf16 | 0 | 102 |
| install_venv | 0 | 134 |
| nano_deps | 0 | 13 |
| kbench | 0 | 104 |
| ncu | 0 | 56 |
| serve | 0 | 1407 |
| environment | 0 | 4 |

## W4A16 products alone (us a call, replayed as a CUDA graph)

nano: the kernel as the model launches it; best tile: the fastest of the tiles built for the rows, at one or two blocks per SM; Marlin: vLLM's on the same codes and scales.

| projection | rows | nano | its tile | best tile | (us) | Marlin | nano / Marlin | dequantize + cuBLAS | cuBLAS on bf16 | nano GB/s | of 1555 | against Marlin: max diff / rms | same bits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gdn in_proj (12288+64 x 4096) | 1 | 39.0 | 256x128 | 256x128 x1 | 38.5 | 36.7 | 1.062 | 205.3 | 92.4 | 741 | 48% | 0.0003 | 99.9% |
| gdn in_proj (12288+64 x 4096) | 16 | 42.2 | 256x128 | 256x128 x1 | 42.1 | 42.0 | 1.003 | 195.5 | 86.9 | 696 | 45% | 0.0109 | 100.0% |
| gdn out_proj (4096 x 4096) | 1 | 12.7 | 256x128 | 256x128 x1 | 12.8 | 14.7 | 0.866 | 54.9 | 24.4 | 743 | 48% | 0.0000 | 100.0% |
| gdn out_proj (4096 x 4096) | 16 | 13.4 | 256x128 | 256x128 x1 | 13.3 | 16.5 | 0.809 | 56.1 | 25.9 | 726 | 47% | 0.0014 | 100.0% |
| attention in_proj (10240 x 4096) | 1 | 19.5 | 256x128 | 256x128 x1 | 19.5 | 19.5 | 0.997 | 160.4 | 72.3 | 1213 | 78% | 0.0107 | 100.0% |
| attention in_proj (10240 x 4096) | 16 | 20.2 | 256x128 | 256x128 x1 | 19.9 | 22.6 | 0.893 | 160.8 | 70.8 | 1191 | 77% | 0.0109 | 100.0% |
| attention o_proj (4096 x 4096) | 1 | 13.5 | 256x128 | 256x128 x1 | 13.0 | 14.8 | 0.914 | 55.1 | 24.5 | 700 | 45% | 0.0000 | 100.0% |
| attention o_proj (4096 x 4096) | 16 | 13.8 | 256x128 | 256x128 x1 | 13.3 | 16.9 | 0.820 | 56.3 | 26.4 | 702 | 45% | 0.0014 | 100.0% |
| gate_up (24576 x 4096) | 1 | 55.0 | 256x128 | 64x256 x1 | 54.6 | 58.9 | 0.933 | 394.4 | 172.1 | 1030 | 66% | 0.0013 | 100.0% |
| gate_up (24576 x 4096) | 16 | 56.3 | 256x128 | 128x128 x1 | 54.7 | 57.7 | 0.976 | 385.8 | 167.9 | 1022 | 66% | 0.0219 | 100.0% |
| down (4096 x 12288) | 1 | 23.1 | 256x128 | 256x128 x1 | 23.2 | 24.7 | 0.937 | 193.3 | 89.3 | 1225 | 79% | 0.0000 | 100.0% |
| down (4096 x 12288) | 16 | 24.4 | 256x128 | 256x128 x1 | 24.1 | 28.2 | 0.862 | 193.8 | 87.6 | 1184 | 76% | 0.0027 | 99.9% |
| gdn in_proj 4-bit rows alone (12288 x 4096) | 1 | 23.3 | 256x128 | 256x128 x1 | 23.2 | 23.3 | 0.999 | 196.5 | 90.2 | 1219 | 78% | 0.0000 | 100.0% |
| gdn in_proj 4-bit rows alone (12288 x 4096) | 16 | 24.0 | 256x128 | 256x128 x1 | 24.0 | 26.6 | 0.905 | 191.3 | 84.4 | 1200 | 77% | 0.0109 | 100.0% |
| gdn in_proj (12288+64 x 4096) | 1 | 39.0 | 256x128 | 256x128 x1 | - | 36.7 | 1.062 | 205.3 | 92.4 | 741 | 48% | 0.0003 | 99.9% |
| gdn in_proj (12288+64 x 4096) | 16 | 42.2 | 256x128 | 256x128 x1 | - | 42.0 | 1.003 | 195.5 | 86.9 | 696 | 45% | 0.0109 | 100.0% |
| gdn out_proj (4096 x 4096) | 1 | 12.7 | 256x128 | 256x128 x1 | - | 14.7 | 0.866 | 54.9 | 24.4 | 743 | 48% | 0.0000 | 100.0% |
| gdn out_proj (4096 x 4096) | 16 | 13.4 | 256x128 | 256x128 x1 | - | 16.5 | 0.809 | 56.1 | 25.9 | 726 | 47% | 0.0014 | 100.0% |
| attention in_proj (10240 x 4096) | 1 | 19.5 | 256x128 | 256x128 x1 | - | 19.5 | 0.997 | 160.4 | 72.3 | 1213 | 78% | 0.0107 | 100.0% |
| attention in_proj (10240 x 4096) | 16 | 20.2 | 256x128 | 256x128 x1 | - | 22.6 | 0.893 | 160.8 | 70.8 | 1191 | 77% | 0.0109 | 100.0% |
| attention o_proj (4096 x 4096) | 1 | 13.5 | 256x128 | 256x128 x1 | - | 14.8 | 0.914 | 55.1 | 24.5 | 700 | 45% | 0.0000 | 100.0% |
| attention o_proj (4096 x 4096) | 16 | 13.8 | 256x128 | 256x128 x1 | - | 16.9 | 0.820 | 56.3 | 26.4 | 702 | 45% | 0.0014 | 100.0% |
| gate_up (24576 x 4096) | 1 | 55.0 | 256x128 | 64x256 x1 | - | 58.9 | 0.933 | 394.4 | 172.1 | 1030 | 66% | 0.0013 | 100.0% |
| gate_up (24576 x 4096) | 16 | 56.3 | 256x128 | 128x128 x1 | - | 57.7 | 0.976 | 385.8 | 167.9 | 1022 | 66% | 0.0219 | 100.0% |
| down (4096 x 12288) | 1 | 23.1 | 256x128 | 256x128 x1 | - | 24.7 | 0.937 | 193.3 | 89.3 | 1225 | 79% | 0.0000 | 100.0% |
| down (4096 x 12288) | 16 | 24.4 | 256x128 | 256x128 x1 | - | 28.2 | 0.862 | 193.8 | 87.6 | 1184 | 76% | 0.0027 | 99.9% |
| gdn in_proj 4-bit rows alone (12288 x 4096) | 1 | 23.3 | 256x128 | 256x128 x1 | - | 23.3 | 0.999 | 196.5 | 90.2 | 1219 | 78% | 0.0000 | 100.0% |
| gdn in_proj 4-bit rows alone (12288 x 4096) | 16 | 24.0 | 256x128 | 256x128 x1 | - | 26.6 | 0.905 | 191.3 | 84.4 | 1200 | 77% | 0.0109 | 100.0% |

A step's 128 products (ms):

| rows | nano | best tiles | Marlin | nano / Marlin | dequantize + cuBLAS | cuBLAS on bf16 | large | best large | large / dequantize + cuBLAS | large / Marlin |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.006 | 3.977 | 4.185 | 0.957 | 26.776 | 11.944 | - | - | - | - |
| 16 | 4.186 | 4.120 | 4.472 | 0.936 | 26.321 | 11.659 | - | - | - | - |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4p_a16 | warmup | True | 507.0 | 60.63 | 165.35 | 0.06 | 41.25 | 4.09 | 217.78 |
| nano_q4p_a16 | alpaca_c64at16 | True | 1558.9 | 76.58 | 105.92 | 0.07 | 50.93 | 8.00 | 1997.11 |
| nano_q4p_h16 | warmup | True | 551.4 | 57.75 | 95.82 | 0.06 | 41.42 | 4.01 | 196.59 |
| nano_q4p_h16 | humaneval_c64at16 | True | 1911.4 | 91.12 | 252.51 | 0.05 | 53.15 | 5.14 | 1253.41 |
| nano_q4p_a64 | warmup | True | 547.5 | 58.50 | 92.83 | 0.06 | 42.02 | 4.10 | 195.46 |
| nano_q4p_a64 | alpaca_c64 | True | 2490.4 | 103.99 | 2631.68 | 14.35 | 87.20 | 18.60 | 4687.76 |
| nano_q4p_py | warmup | True | 479.0 | 70.01 | 118.25 | 0.05 | 56.64 | 4.52 | 220.15 |
| nano_q4p_py | alpaca_c64at16 | True | 1847.4 | 77.53 | 131.07 | 0.06 | 53.52 | 8.23 | 2066.83 |
| nano_q4p_h64 | warmup | True | 550.8 | 57.23 | 93.76 | 0.07 | 41.25 | 4.10 | 194.12 |
| nano_q4p_h64 | humaneval_c64 | True | 2419.2 | 200.60 | 4682.37 | 0.06 | 125.26 | 19.45 | 4242.23 |
| nano_q4p_l16 | warmup | True | 552.8 | 57.20 | 92.34 | 0.06 | 41.12 | 4.05 | 194.21 |
| nano_q4p_l16 | long_c16 | True | 727.8 | 255.97 | 1811.84 | 6.27 | 136.13 | 18.72 | 2579.87 |

## nano's step trace: nano_q4p_a16 (2 sessions, one per workload)

### Session 0

Session: 15.75 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.52 | 55% | 10.8 | 0.4 / 1.7 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.43 | 45% | 39.1 | 35.5 / 46.1 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.2 / 0.6 / 56.1 | 20.3 / 9.5 / 48.8 | 4.6 / 0.3 / 10.3 | 1.0 | 42.0 / 36.7 / 52.3 | 1.0 / 0.5 / 2.6 | 79.1 / 59.1 / 159.8 |

### Session 1

Session: 34.71 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1306 | 18.59 | 54% | 14.2 | 0.8 / 1.7 | 0 | 15.4 |
| prompt rows 1-256 | 198 | 16.06 | 46% | 81.1 | 47.3 / 50.9 | 5,495 | 14.5 |
| 257-896 | 1 | 0.06 | 0% | 58.0 | 47.6 / 47.6 | 382 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 1.1 / 0.6 / 1.3 | 15.8 / 10.1 / 43.8 | 9.8 / 13.2 / 15.2 | 1.0 | 73.8 / 47.8 / 52.0 | 1.0 / 0.9 / 1.2 | 101.5 / 73.9 / 92.9 |

## nano's step trace: nano_q4p_a64 (3 sessions, one per workload)

### Session 0

Session: 15.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.50 | 55% | 10.5 | 0.5 / 1.9 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.41 | 45% | 37.1 | 36.4 / 40.7 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 2.7 / 0.8 / 14.1 | 14.3 / 8.3 / 33.3 | 4.6 / 0.2 / 10.3 | 1.0 | 39.1 / 37.6 / 43.3 | 0.6 / 0.5 / 0.8 | 61.4 / 58.9 / 87.6 |

### Session 1

Session: 10.63 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 246 | 6.63 | 62% | 26.9 | 1.6 / 2.3 | 0 | 63.3 |
| prompt rows 1-256 | 83 | 3.84 | 36% | 46.3 | 44.7 / 48.9 | 3,511 | 60.0 |
| 897-2,048 | 1 | 0.16 | 2% | 164.4 | 64.2 / 64.2 | 1,302 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 209 | 9.4 / 1.5 / 32.1 | 30.4 / 25.3 / 46.0 | 7.8 / 1.0 / 25.8 | 1.0 | 91.7 / 51.8 / 162.6 | 2.9 / 2.0 / 6.2 | 142.2 / 96.4 / 238.8 |

### Session 2

Session: 5.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 242 | 4.53 | 79% | 18.7 | 0.9 / 1.4 | 0 | 39.9 |
| prompt rows 1-256 | 27 | 1.20 | 21% | 44.6 | 45.5 / 47.0 | 1,064 | 61.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 47 | 1.1 / 0.7 / 1.8 | 368.1 / 22.0 / 37.1 | 13.7 / 0.5 / 33.2 | 1.0 | 50.3 / 45.8 / 85.2 | 2.2 / 1.6 / 5.3 | 435.3 / 91.5 / 138.3 |

## nano's step trace: nano_q4p_h16 (3 sessions, one per workload)

### Session 0

Session: 15.44 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.50 | 56% | 10.5 | 0.5 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.40 | 44% | 36.4 | 35.5 / 40.8 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.9 / 0.6 / 16.9 | 14.6 / 7.8 / 33.5 | 4.5 / 0.2 / 10.2 | 1.0 | 38.4 / 36.4 / 41.0 | 0.6 / 0.5 / 0.8 | 62.0 / 55.7 / 89.4 |

### Session 1

Session: 7.78 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 199 | 4.22 | 54% | 21.2 | 2.0 / 2.5 | 0 | 15.6 |
| prompt rows 1-256 | 36 | 1.78 | 23% | 49.4 | 50.4 / 51.7 | 5,564 | 14.0 |
| 257-896 | 30 | 1.63 | 21% | 54.4 | 49.7 / 56.6 | 10,846 | 13.6 |
| 897-2,048 | 1 | 0.16 | 2% | 155.5 | 78.0 / 78.0 | 1,534 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 2.9 / 1.7 / 14.7 | 16.0 / 11.0 / 38.5 | 25.8 / 19.3 / 156.3 | 1.0 | 44.1 / 45.1 / 48.7 | 1.1 / 1.1 / 1.5 | 89.9 / 77.0 / 238.3 |
| miss | 107 | 2.5 / 1.5 / 6.4 | 21.0 / 12.7 / 45.1 | 13.0 / 18.8 / 19.5 | 1.0 | 65.2 / 51.2 / 154.5 | 1.2 / 1.2 / 1.6 | 102.9 / 87.1 / 193.6 |

### Session 2

Session: 4.47 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 144 | 2.68 | 60% | 18.6 | 0.8 / 1.0 | 0 | 13.3 |
| prompt rows 1-256 | 25 | 1.20 | 27% | 47.9 | 46.7 / 49.1 | 4,451 | 14.5 |
| 257-896 | 10 | 0.59 | 13% | 59.1 | 48.5 / 51.8 | 4,341 | 13.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 47 | 1.5 / 1.4 / 2.5 | 133.8 / 12.6 / 44.9 | 11.5 / 18.6 / 19.4 | 1.0 | 52.8 / 48.7 / 67.9 | 1.2 / 1.2 / 1.5 | 200.8 / 87.3 / 107.3 |

## nano's step trace: nano_q4p_h64 (2 sessions, one per workload)

### Session 0

Session: 15.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 56% | 10.5 | 0.5 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.40 | 44% | 36.6 | 35.6 / 40.2 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.4 / 0.7 / 14.4 | 14.3 / 8.5 / 33.3 | 4.6 / 0.2 / 10.3 | 1.0 | 38.7 / 36.5 / 40.6 | 0.6 / 0.6 / 0.9 | 61.7 / 56.2 / 87.2 |

### Session 1

Session: 13.92 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 174 | 9.32 | 67% | 53.5 | 1.2 / 2.2 | 0 | 50.5 |
| prompt rows 1-256 | 15 | 0.99 | 7% | 66.2 | 48.9 / 52.0 | 2,690 | 57.8 |
| 257-896 | 33 | 2.84 | 20% | 86.0 | 54.0 / 56.8 | 15,659 | 60.3 |
| 897-2,048 | 6 | 0.78 | 6% | 129.3 | 62.2 / 76.8 | 8,339 | 27.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 13 | 26.7 / 24.6 / 29.3 | 117.0 / 119.3 / 126.1 | 72.7 / 4.0 / 131.6 | 1.0 | 134.3 / 125.6 / 128.0 | 1.9 / 1.9 / 2.3 | 352.6 / 278.8 / 404.2 |
| miss | 151 | 12.4 / 2.3 / 39.2 | 145.9 / 57.0 / 109.6 | 76.7 / 9.3 / 319.9 | 1.0 | 113.7 / 94.4 / 191.7 | 5.3 / 2.8 / 3.6 | 353.9 / 156.4 / 650.1 |

## nano's step trace: nano_q4p_l16 (2 sessions, one per workload)

### Session 0

Session: 15.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.51 | 56% | 10.5 | 0.4 / 1.8 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.40 | 44% | 36.2 | 35.0 / 40.0 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.3 / 0.6 / 13.7 | 14.4 / 8.8 / 33.2 | 4.6 / 0.3 / 10.3 | 1.0 | 38.2 / 35.8 / 41.1 | 0.6 / 0.6 / 0.9 | 61.1 / 56.8 / 87.2 |

### Session 1

Session: 10.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 221 | 3.10 | 29% | 14.0 | 1.4 / 1.7 | 0 | 14.2 |
| prompt rows 1-256 | 3 | 0.16 | 1% | 53.0 | 50.9 / 54.1 | 108 | 14.0 |
| 257-896 | 6 | 0.46 | 4% | 76.9 | 55.8 / 84.8 | 3,992 | 15.0 |
| 897-2,048 | 55 | 6.93 | 65% | 126.1 | 85.6 / 90.4 | 76,098 | 12.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 42 | 14.3 / 6.2 / 44.1 | 51.7 / 38.3 / 112.4 | 162.1 / 14.2 / 749.3 | 1.5 | 188.2 / 175.6 / 264.5 | 1.0 / 0.9 / 1.4 | 417.3 / 225.6 / 1153.5 |
| miss | 22 | 16.6 / 6.8 / 59.6 | 68.6 / 91.5 / 137.2 | 212.1 / 14.0 / 1062.8 | 1.5 | 186.5 / 184.2 / 253.7 | 1.0 / 0.9 / 1.3 | 484.9 / 336.7 / 1401.0 |

## nsys: GPU idle and host launches: nano_q4p_a16.sqlite 
Window: steps 241-520 (280), 5696.6 ms; GPU busy 4162.8 ms (73.1%), idle 1533.8 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 68355 | 62.2 |
| 20-100 us | 18171 | 918.6 |
| 0.1-1 ms | 2935 | 455.0 |
| 1-10 ms | 78 | 86.9 |
| >= 10 ms | 1 | 11.1 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| spec prompt rows 1-256 | forward | 20594 | 1204.0 |
| prompt rows 1-256 | forward | 1757 | 104.1 |
| spec decode only | spec_replay | 138 | 43.8 |
| spec prompt rows 1-256 | in a step, no phase | 67 | 35.2 |
| spec decode only | between steps | 30 | 33.3 |
| - | gaps < 10 us (kernel to kernel) | 66320 | 29.9 |
| spec prompt rows 1-256 | draft | 156 | 23.5 |
| spec prompt rows 1-256 | postprocess | 1 | 11.1 |
| spec prompt rows 1-256 | schedule | 10 | 9.3 |
| spec prompt rows 1-256 | commit | 121 | 8.0 |
| spec prompt rows 1-256 | prepare | 39 | 7.3 |
| spec prompt rows 1-256 | sample | 150 | 6.9 |
| spec prompt rows 1-256 | between steps | 5 | 5.8 |
| spec decode only | in a step, no phase | 3 | 2.5 |
| spec decode only | flush_context | 30 | 2.4 |
| prompt rows 1-256 | in a step, no phase | 4 | 2.1 |
| prompt rows 1-256 | prepare | 6 | 1.4 |
| spec decode only | collect | 107 | 1.2 |
| prompt rows 1-256 | between steps | 1 | 1.0 |
| spec decode only | schedule | 1 | 0.9 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step; "spec ": the step drafted, a speculative cycle; own GPU: the work its calls issued, so a graph that chains several cycles counts in the step that launched it):

| step | count | decode rows | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spec decode only | 238 | 16 / 16 | 14.9 / 15.2 | 1.9 / 2.1 | 0.9 / 1.1 | 1 / 1 | 946 / 1111 | 1 / 1 | 11.31 / 13.01 | 15.1 / 15.2 | 0.0 / 1.7 (58) |
| prompt rows 1-256 | 3 | 15 / 15 | 59.9 / 61.7 | 0.1 / 45.5 | 0.0 / 6.0 | 0 / 619 | 0 / 33 | 0 / 8 | 14.36 / 14.49 | 10.1 / 10.2 | 0.0 / 35.4 (35) |
| spec prompt rows 1-256 | 39 | 15 / 15 | 65.4 / 68.3 | 0.1 / 50.7 | 0.0 / 6.8 | 0 / 662 | 0 / 258 | 0 / 12 | 12.77 / 14.60 | 18.0 / 18.7 | 0.0 / 33.0 (202) |

GPU time by kernel family, ms a step of each kind (all of the kind's GPU time over its steps), and the family's share of it:

| step | GPU ms a step | GDN verify / commit | GDN decode | GDN prefill | target 4-bit products | drafter 4-bit products | two-stage head | bf16 GEMV | cuBLAS | attention | norms, SiLU | sampler | copies, memsets | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spec decode only | 14.43 | 3.72 (26%) | - | - | 5.96 (41%) | 1.92 (13%) | - | - | 1.57 (11%) | 0.41 (3%) | 0.39 (3%) | 0.09 (1%) | 0.04 (0%) | 0.34 (2%) |
| prompt rows 1-256 | 9.92 | - | 1.20 (12%) | 1.15 (12%) | 5.35 (54%) | - | 0.79 (8%) | - | 0.05 (1%) | 0.28 (3%) | 0.34 (3%) | 0.01 (0%) | 0.08 (1%) | 0.68 (7%) |
| spec prompt rows 1-256 | 17.79 | 3.31 (19%) | - | 1.27 (7%) | 7.89 (44%) | 1.81 (10%) | - | - | 1.57 (9%) | 0.48 (3%) | 0.43 (2%) | 0.07 (0%) | 0.10 (1%) | 0.87 (5%) |

**spec decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 10.38 | | collect: cudaEventSynchronize | 10.325 | | gemm_w4g32_kernel | 5.958 |
| spec_replay | 1.65 | |  |  | | _gdn_verify_kernel | 1.947 |
| postprocess | 0.24 | |  |  | | gemm_w4a16_tiled_kernel | 1.921 |
| schedule | 0.08 | |  |  | | _gdn_commit_kernel | 1.778 |
| flush_context | 0.01 | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 1.488 |
|  |  | |  |  | | _paged_block_split_kernel | 0.284 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.220 |
|  |  | |  |  | | Kernel2 | 0.154 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.128 |
|  |  | |  |  | | elementwise_kernel | 0.083 |
|  |  | |  |  | | splitKreduce_kernel | 0.066 |
|  |  | |  |  | | sample_stats_kernel | 0.064 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 44.35 | | collect: cudaEventSynchronize | 9.615 | | gemm_w4g32_kernel | 5.267 |
| collect | 9.67 | |  |  | | _gdn_decode_kernel | 1.198 |
| prepare | 0.50 | |  |  | | _coarse_kernel | 0.757 |
| sample | 0.16 | |  |  | | gdn_rule_kernel | 0.693 |
| schedule | 0.10 | |  |  | | indexSelectSmallIndex | 0.267 |
| postprocess | 0.10 | |  |  | | index_elementwise_kernel | 0.234 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.229 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.197 |
|  |  | |  |  | | _gdn_prefill_conv_state_kernel | 0.184 |
|  |  | |  |  | | _paged_decode_split_kernel | 0.144 |
|  |  | |  |  | | Kernel2 | 0.110 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.103 |

**spec prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 45.65 | | collect: cudaEventSynchronize | 11.062 | | gemm_w4g32_kernel | 7.888 |
| collect | 11.17 | | collect: cudaMalloc | 0.030 | | gemm_w4a16_tiled_kernel | 1.809 |
| commit | 1.76 | | collect: cudaHostAlloc | 0.001 | | _gdn_verify_kernel | 1.676 |
| observe | 1.48 | |  |  | | _gdn_commit_kernel | 1.629 |
| draft | 0.67 | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 1.490 |
| postprocess | 0.62 | |  |  | | gdn_rule_kernel | 0.806 |
| prepare | 0.56 | |  |  | | _paged_block_split_kernel | 0.284 |
| sample | 0.37 | |  |  | | indexSelectSmallIndex | 0.275 |
|  |  | |  |  | | index_elementwise_kernel | 0.251 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.244 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.199 |
|  |  | |  |  | | _gdn_prefill_conv_state_kernel | 0.183 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 280 | 2917.6 | 16.67 |
| cudaGraphLaunch | 277 | 241.8 | 3.38 |
| cudaLaunchKernel | 13598 | 136.2 | 0.05 |
| cuLaunchKernelEx | 12056 | 119.1 | 0.05 |
| cudaMemcpyAsync | 2887 | 43.6 | 0.52 |
| cuLaunchKernel | 984 | 10.4 | 0.04 |
| cudaLaunchKernelExC | 984 | 8.7 | 0.03 |
| cuKernelGetName | 13598 | 3.3 | 0.02 |
| cudaStreamIsCapturing | 2290 | 2.5 | 0.01 |
| cudaEventRecordWithFlags | 448 | 1.9 | 0.02 |
| cudaEventQuery | 208 | 1.4 | 0.02 |
| cuKernelGetFunction | 984 | 1.3 | 0.02 |
| cudaMalloc | 6 | 1.2 | 0.27 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |

## nsys: GPU idle and host launches: nano_q4p_a64.sqlite 
Window: steps 232-391 (160), 5137.2 ms; GPU busy 4109.6 ms (80.0%), idle 1027.6 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 39963 | 63.8 |
| 20-100 us | 12165 | 639.4 |
| 0.1-1 ms | 1660 | 259.1 |
| 1-10 ms | 38 | 65.3 |
| >= 10 ms | 0 | 0.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| prompt rows 1-256 | forward | 9926 | 549.6 |
| spec prompt rows 1-256 | forward | 5743 | 304.2 |
| - | gaps < 10 us (kernel to kernel) | 37568 | 24.9 |
| prompt rows 1-256 | in a step, no phase | 29 | 24.1 |
| spec prompt rows 1-256 | in a step, no phase | 23 | 23.7 |
| spec decode only | spec_replay | 71 | 22.5 |
| prompt rows 1-256 | prepare | 81 | 17.6 |
| spec decode only | in a step, no phase | 15 | 15.0 |
| spec decode only | flush_context | 170 | 10.3 |
| spec prompt rows 1-256 | draft | 54 | 9.9 |
| spec prompt rows 1-256 | schedule | 3 | 6.0 |
| prompt rows 1-256 | collect | 1 | 4.9 |
| spec prompt rows 1-256 | prepare | 14 | 4.5 |
| decode only | replay | 10 | 3.4 |
| decode only | in a step, no phase | 4 | 2.4 |
| prompt rows 1-256 | flush_context | 28 | 1.9 |
| spec prompt rows 1-256 | flush_context | 16 | 1.1 |
| decode only | flush_context | 13 | 0.8 |
| spec decode only | collect | 43 | 0.5 |
| spec prompt rows 1-256 | commit | 9 | 0.1 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step; "spec ": the step drafted, a speculative cycle; own GPU: the work its calls issued, so a graph that chains several cycles counts in the step that launched it):

| step | count | decode rows | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 7 | 63 / 64 | 13.6 / 28.5 | 1.9 / 3.6 | 0.6 / 0.9 | 2 / 25 | 558 / 647 | 1 / 1 | 11.55 / 25.31 | 14.2 / 14.5 | 0.0 / 2.4 (4) |
| spec decode only | 111 | 64 / 64 | 25.4 / 32.7 | 2.2 / 2.6 | 0.8 / 0.9 | 1 / 1 | 763 / 907 | 1 / 1 | 22.37 / 29.42 | 25.6 / 32.9 | 0.0 / 0.0 (1) |
| prompt rows 1-256 | 24 | 62 / 63 | 69.1 / 72.3 | 0.2 / 46.1 | 0.0 / 5.9 | 0 / 642 | 0 / 39 | 0 / 12 | 23.74 / 24.36 | 20.0 / 25.2 | 0.0 / 26.9 (262) |
| spec prompt rows 1-256 | 18 | 63 / 63 | 74.6 / 75.2 | 0.1 / 48.0 | 0.0 / 6.2 | 0 / 660 | 0 / 228 | 0 / 11 | 24.10 / 24.55 | 31.8 / 36.3 | 0.0 / 17.6 (88) |

GPU time by kernel family, ms a step of each kind (all of the kind's GPU time over its steps), and the family's share of it:

| step | GPU ms a step | GDN verify / commit | GDN decode | GDN prefill | target 4-bit products | drafter 4-bit products | two-stage head | bf16 GEMV | cuBLAS | attention | norms, SiLU | sampler | copies, memsets | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 14.17 | - | 4.89 (34%) | - | 6.51 (46%) | - | - | - | 1.64 (12%) | 0.47 (3%) | 0.35 (2%) | 0.04 (0%) | 0.02 (0%) | 0.26 (2%) |
| spec decode only | 26.37 | 9.01 (34%) | - | - | 10.72 (41%) | 2.63 (10%) | - | - | 2.17 (8%) | 0.81 (3%) | 0.52 (2%) | 0.15 (1%) | 0.04 (0%) | 0.31 (1%) |
| prompt rows 1-256 | 19.94 | - | 4.73 (24%) | 1.58 (8%) | 9.95 (50%) | - | - | - | 1.68 (8%) | 0.51 (3%) | 0.45 (2%) | 0.04 (0%) | 0.11 (1%) | 0.89 (4%) |
| spec prompt rows 1-256 | 32.51 | 8.84 (27%) | - | 1.40 (4%) | 14.75 (45%) | 2.46 (8%) | - | - | 2.33 (7%) | 0.89 (3%) | 0.64 (2%) | 0.12 (0%) | 0.14 (0%) | 0.95 (3%) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 10.28 | | collect: cudaEventSynchronize | 10.235 | | gemm_w4g32_kernel | 6.506 |
| replay | 1.22 | |  |  | | _gdn_decode_kernel | 4.885 |
| postprocess | 0.29 | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 1.505 |
| schedule | 0.26 | |  |  | | _paged_decode_split_kernel | 0.374 |
| flush_context | 0.21 | |  |  | | _add_scaled_rms_norm_kernel | 0.231 |
| sample | 0.16 | |  |  | | Kernel2 | 0.154 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.113 |
|  |  | |  |  | | elementwise_kernel | 0.072 |
|  |  | |  |  | | splitKreduce_kernel | 0.070 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 0.043 |
|  |  | |  |  | | sample_stats_kernel | 0.041 |
|  |  | |  |  | | _qk_norm_rope_kernel | 0.037 |

**spec decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 18.48 | | collect: cudaEventSynchronize | 18.415 | | gemm_w4g32_kernel | 10.722 |
| spec_replay | 1.81 | |  |  | | _gdn_commit_kernel | 5.336 |
| postprocess | 0.35 | |  |  | | _gdn_verify_kernel | 3.675 |
| schedule | 0.26 | |  |  | | gemm_w4a16_tiled_kernel | 2.635 |
| flush_context | 0.17 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 1.510 |
|  |  | |  |  | | _paged_block_split_kernel | 0.629 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 0.425 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.281 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.191 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_sta | 0.145 |
|  |  | |  |  | | sample_stats_kernel | 0.115 |
|  |  | |  |  | | Kernel2 | 0.113 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 42.69 | | collect: cudaEventSynchronize | 12.628 | | gemm_w4g32_kernel | 9.947 |
| collect | 12.79 | |  |  | | _gdn_decode_kernel | 4.729 |
| prepare | 0.92 | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 1.507 |
| postprocess | 0.38 | |  |  | | gdn_rule_kernel | 0.806 |
| schedule | 0.33 | |  |  | | indexSelectSmallIndex | 0.341 |
| flush_context | 0.24 | |  |  | | _paged_decode_split_kernel | 0.327 |
| sample | 0.16 | |  |  | | index_elementwise_kernel | 0.301 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.285 |
|  |  | |  |  | | _gdn_prefill_rule_kernel | 0.265 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.230 |
|  |  | |  |  | | _gdn_prefill_conv_state_kernel | 0.188 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.160 |

**spec prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 42.39 | | collect: cudaEventSynchronize | 16.571 | | gemm_w4g32_kernel | 14.746 |
| collect | 16.70 | | launch: cudaHostAlloc | 0.002 | | _gdn_commit_kernel | 5.254 |
| commit | 1.70 | |  |  | | _gdn_verify_kernel | 3.583 |
| observe | 1.34 | |  |  | | gemm_w4a16_tiled_kernel | 2.456 |
| prepare | 0.94 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 1.838 |
| draft | 0.80 | |  |  | | gdn_rule_kernel | 0.921 |
| postprocess | 0.70 | |  |  | | _paged_block_split_kernel | 0.671 |
| sample | 0.35 | |  |  | | _add_scaled_rms_norm_kernel | 0.339 |
|  |  | |  |  | | indexSelectSmallIndex | 0.305 |
|  |  | |  |  | | index_elementwise_kernel | 0.277 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.249 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.207 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 160 | 2717.1 | 31.69 |
| cudaLaunchKernel | 13383 | 125.8 | 0.06 |
| cuLaunchKernelEx | 11485 | 105.8 | 0.04 |
| cudaGraphLaunch | 136 | 97.7 | 1.43 |
| cudaMemcpyAsync | 2137 | 33.5 | 0.50 |
| cuLaunchKernel | 1008 | 10.1 | 0.03 |
| cudaLaunchKernelExC | 1188 | 9.0 | 0.03 |
| cuKernelGetName | 13383 | 3.4 | 0.02 |
| cudaStreamIsCapturing | 1366 | 1.5 | 0.02 |
| cudaEventQuery | 211 | 1.5 | 0.03 |
| cudaEventRecordWithFlags | 338 | 1.3 | 0.01 |
| cuKernelGetFunction | 1008 | 1.2 | 0.02 |
| cudaMemsetAsync | 37 | 0.7 | 0.03 |
| cudaHostAlloc | 1 | 0.0 | 0.03 |

## nsys: GPU idle and host launches: nano_q4p_h16.sqlite 
Window: steps 148-327 (180), 5070.7 ms; GPU busy 4481.2 ms (88.4%), idle 589.5 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 58119 | 41.9 |
| 20-100 us | 6180 | 313.5 |
| 0.1-1 ms | 663 | 151.8 |
| 1-10 ms | 57 | 82.3 |
| >= 10 ms | 0 | 0.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| spec prompt rows 1-256 | forward | 4695 | 245.2 |
| prompt rows 1-256 | forward | 1333 | 81.3 |
| spec decode only | spec_replay | 122 | 47.2 |
| - | gaps < 10 us (kernel to kernel) | 57623 | 34.6 |
| 257-896 | forward | 446 | 25.3 |
| spec prompt rows 1-256 | in a step, no phase | 31 | 23.5 |
| spec 257-896 | in a step, no phase | 23 | 19.2 |
| spec prompt rows 1-256 | draft | 80 | 18.0 |
| spec 257-896 | draft | 64 | 13.7 |
| spec 257-896 | forward | 335 | 13.5 |
| spec 257-896 | schedule | 6 | 9.5 |
| spec 257-896 | prepare | 18 | 9.4 |
| spec prompt rows 1-256 | schedule | 7 | 8.9 |
| spec prompt rows 1-256 | prepare | 22 | 6.9 |
| spec decode only | in a step, no phase | 9 | 5.9 |
| spec decode only | flush_context | 55 | 5.6 |
| prompt rows 1-256 | in a step, no phase | 7 | 4.5 |
| prompt rows 1-256 | prepare | 8 | 3.6 |
| 257-896 | prepare | 11 | 3.3 |
| 257-896 | in a step, no phase | 5 | 3.0 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step; "spec ": the step drafted, a speculative cycle; own GPU: the work its calls issued, so a graph that chains several cycles counts in the step that launched it):

| step | count | decode rows | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spec decode only | 137 | 16 / 16 | 19.3 / 19.6 | 2.3 / 2.7 | 1.1 / 1.4 | 1 / 1 | 1096 / 1367 | 1 / 1 | 16.37 / 17.26 | 19.3 / 19.6 | 0.0 / 1.5 (41) |
| prompt rows 1-256 | 4 | 15 / 15 | 65.8 / 66.3 | 0.1 / 45.5 | 0.0 / 6.0 | 0 / 619 | 0 / 45 | 0 / 23 | 18.09 / 18.50 | 26.7 / 27.0 | 0.0 / 19.0 (19) |
| spec prompt rows 1-256 | 20 | 15 / 15 | 70.3 / 71.9 | 0.1 / 50.6 | 0.0 / 6.7 | 0 / 668 | 0 / 316 | 0 / 15 | 18.29 / 18.62 | 39.1 / 40.6 | 0.0 / 17.3 (77) |
| 257-896 | 3 | 13 / 14 | 48.7 / 70.5 | 45.2 / 48.7 | 5.8 / 6.3 | 635 / 639 | 28 / 39 | 9 / 21 | 0.01 / 18.23 | 36.5 / 43.6 | 3.7 / 12.2 (16) |
| spec 257-896 | 16 | 14 / 15 | 76.1 / 96.6 | 0.1 / 0.2 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 24.20 / 36.93 | 54.5 / 74.4 | 0.0 / 0.0 (2) |

GPU time by kernel family, ms a step of each kind (all of the kind's GPU time over its steps), and the family's share of it:

| step | GPU ms a step | GDN verify / commit | GDN decode | GDN prefill | target 4-bit products | drafter 4-bit products | two-stage head | bf16 GEMV | cuBLAS | attention | norms, SiLU | sampler | copies, memsets | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spec decode only | 19.39 | 5.09 (26%) | - | - | 8.19 (42%) | 2.84 (15%) | - | - | 1.72 (9%) | 0.63 (3%) | 0.45 (2%) | 0.14 (1%) | 0.03 (0%) | 0.30 (2%) |
| prompt rows 1-256 | 24.23 | - | 1.25 (5%) | 3.78 (16%) | 16.25 (67%) | - | 0.81 (3%) | - | 0.08 (0%) | 0.47 (2%) | 0.64 (3%) | 0.02 (0%) | 0.09 (0%) | 0.85 (4%) |
| spec prompt rows 1-256 | 36.22 | 4.77 (13%) | - | 3.74 (10%) | 20.06 (55%) | 2.61 (7%) | - | - | 2.23 (6%) | 0.84 (2%) | 0.83 (2%) | 0.11 (0%) | 0.11 (0%) | 0.92 (3%) |
| 257-896 | 37.67 | - | 1.04 (3%) | 5.80 (15%) | 26.58 (71%) | - | 0.81 (2%) | - | 0.78 (2%) | 0.59 (2%) | 0.98 (3%) | 0.01 (0%) | 0.07 (0%) | 1.01 (3%) |
| spec 257-896 | 55.96 | 4.56 (8%) | - | 7.03 (13%) | 35.65 (64%) | 2.47 (4%) | - | - | 2.49 (4%) | 1.06 (2%) | 1.42 (3%) | 0.11 (0%) | 0.11 (0%) | 1.06 (2%) |

**spec decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 12.46 | | collect: cudaEventSynchronize | 12.407 | | gemm_w4g32_kernel | 8.185 |
| spec_replay | 1.98 | |  |  | | gemm_w4a16_tiled_kernel | 2.842 |
| postprocess | 0.22 | |  |  | | _gdn_verify_kernel | 2.782 |
| schedule | 0.09 | |  |  | | _gdn_commit_kernel | 2.207 |
| flush_context | 0.06 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 1.551 |
|  |  | |  |  | | _paged_block_split_kernel | 0.482 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.243 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.158 |
|  |  | |  |  | | Kernel2 | 0.111 |
|  |  | |  |  | | sample_stats_kernel | 0.101 |
|  |  | |  |  | | elementwise_kernel | 0.086 |
|  |  | |  |  | | splitKreduce_kernel | 0.076 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 44.48 | | collect: cudaEventSynchronize | 13.661 | | gemm_w4g32_kernel | 16.254 |
| collect | 13.73 | |  |  | | gdn_rule_kernel | 2.947 |
| prepare | 0.98 | |  |  | | _gdn_decode_kernel | 1.247 |
| sample | 0.16 | |  |  | | _coarse_kernel | 0.764 |
| postprocess | 0.15 | |  |  | | _gdn_prefill_inputs_kernel | 0.466 |
| schedule | 0.12 | |  |  | | _add_scaled_rms_norm_kernel | 0.373 |
|  |  | |  |  | | indexSelectSmallIndex | 0.303 |
|  |  | |  |  | | index_elementwise_kernel | 0.275 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.259 |
|  |  | |  |  | | _gdn_prefill_conv_state_kernel | 0.188 |
|  |  | |  |  | | _paged_decode_split_kernel | 0.185 |
|  |  | |  |  | | _gdn_prefill_norm_kernel | 0.174 |

**spec prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 44.58 | | collect: cudaEventSynchronize | 13.764 | | gemm_w4g32_kernel | 20.063 |
| collect | 13.87 | |  |  | | gdn_rule_kernel | 2.975 |
| commit | 1.71 | |  |  | | _gdn_verify_kernel | 2.707 |
| observe | 1.47 | |  |  | | gemm_w4a16_tiled_kernel | 2.610 |
| draft | 0.97 | |  |  | | _gdn_commit_kernel | 2.065 |
| prepare | 0.85 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 1.923 |
| postprocess | 0.44 | |  |  | | _paged_block_split_kernel | 0.462 |
| sample | 0.37 | |  |  | | _add_scaled_rms_norm_kernel | 0.419 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.415 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.362 |
|  |  | |  |  | | indexSelectSmallIndex | 0.292 |
|  |  | |  |  | | index_elementwise_kernel | 0.267 |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 44.71 | | collect: cudaEventSynchronize | 6.080 | | gemm_w4g32_kernel | 26.576 |
| collect | 6.18 | |  |  | | gdn_rule_kernel | 4.637 |
| observe | 1.54 | |  |  | | _gdn_decode_kernel | 1.037 |
| prepare | 1.16 | |  |  | | _coarse_kernel | 0.764 |
| sample | 0.18 | |  |  | | _gdn_prefill_inputs_kernel | 0.710 |
| postprocess | 0.14 | |  |  | | _add_scaled_rms_norm_kernel | 0.493 |
| schedule | 0.13 | |  |  | | _silu_and_mul_kernel | 0.477 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 0.461 |
|  |  | |  |  | | indexSelectSmallIndex | 0.363 |
|  |  | |  |  | | index_elementwise_kernel | 0.330 |
|  |  | |  |  | | _gdn_prefill_norm_kernel | 0.260 |
|  |  | |  |  | | _paged_prefill_kernel | 0.197 |

**spec 257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 45.47 | | collect: cudaEventSynchronize | 24.279 | | gemm_w4g32_kernel | 35.652 |
| collect | 24.40 | | collect: cudaHostAlloc | 0.003 | | gdn_rule_kernel | 5.738 |
| commit | 1.70 | |  |  | | _gdn_verify_kernel | 2.567 |
| observe | 1.45 | |  |  | | gemm_w4a16_tiled_kernel | 2.471 |
| prepare | 1.19 | |  |  | | _gdn_commit_kernel | 1.990 |
| draft | 0.93 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 1.926 |
| postprocess | 0.54 | |  |  | | _gdn_prefill_inputs_kernel | 0.811 |
| sample | 0.37 | |  |  | | _silu_and_mul_kernel | 0.727 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.642 |
|  |  | |  |  | | _paged_block_split_kernel | 0.465 |
|  |  | |  |  | | indexSelectSmallIndex | 0.328 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_sta | 0.309 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 179 | 2436.4 | 29.06 |
| cudaGraphLaunch | 173 | 159.2 | 3.81 |
| cudaLaunchKernel | 14690 | 143.7 | 0.50 |
| cuLaunchKernelEx | 12251 | 114.9 | 0.09 |
| cudaMemcpyAsync | 2296 | 39.7 | 0.09 |
| cuLaunchKernel | 936 | 9.8 | 0.05 |
| cudaLaunchKernelExC | 1116 | 8.5 | 0.03 |
| cuKernelGetName | 14690 | 3.3 | 0.01 |
| cudaStreamIsCapturing | 1578 | 2.5 | 0.01 |
| cudaEventQuery | 210 | 1.9 | 0.03 |
| cudaEventRecordWithFlags | 353 | 1.6 | 0.02 |
| cudaMemsetAsync | 73 | 1.2 | 0.05 |
| cuKernelGetFunction | 936 | 1.2 | 0.02 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |

## nsys: GPU idle and host launches: nano_q4p_h64.sqlite 
Window: steps 146-195 (50), 2957.3 ms; GPU busy 2870.7 ms (97.1%), idle 86.6 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 24606 | 24.5 |
| 20-100 us | 57 | 3.3 |
| 0.1-1 ms | 55 | 20.3 |
| 1-10 ms | 14 | 38.5 |
| >= 10 ms | 0 | 0.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| spec 257-896 | in a step, no phase | 12 | 24.4 |
| - | gaps < 10 us (kernel to kernel) | 24563 | 24.0 |
| spec 257-896 | draft | 27 | 5.1 |
| spec 897-2,048 | schedule | 1 | 4.1 |
| spec prompt rows 1-256 | in a step, no phase | 4 | 4.0 |
| spec 257-896 | prepare | 7 | 3.8 |
| 257-896 | in a step, no phase | 2 | 2.9 |
| spec prompt rows 1-256 | draft | 12 | 2.5 |
| decode only | in a step, no phase | 1 | 2.5 |
| spec prompt rows 1-256 | schedule | 1 | 1.9 |
| 257-896 | forward | 20 | 1.6 |
| 257-896 | prepare | 2 | 1.4 |
| spec decode only | spec_replay | 8 | 1.2 |
| decode only | replay | 3 | 1.1 |
| spec decode only | flush_context | 16 | 1.1 |
| spec decode only | in a step, no phase | 1 | 1.1 |
| spec 257-896 | flush_context | 14 | 0.9 |
| spec prompt rows 1-256 | prepare | 2 | 0.8 |
| spec 897-2,048 | draft | 4 | 0.8 |
| spec 897-2,048 | in a step, no phase | 1 | 0.6 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step; "spec ": the step drafted, a speculative cycle; own GPU: the work its calls issued, so a graph that chains several cycles counts in the step that launched it):

| step | count | decode rows | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 4 | 62 / 64 | 14.5 / 42.6 | 1.9 / 2.1 | 0.6 / 0.7 | 2 / 2 | 553 / 649 | 2 / 2 | 12.05 / 38.57 | 14.3 / 14.3 | 0.0 / 0.0 (0) |
| spec decode only | 23 | 63 / 64 | 40.1 / 42.6 | 2.5 / 2.8 | 0.8 / 1.0 | 1 / 1 | 831 / 957 | 1 / 1 | 35.80 / 38.82 | 40.0 / 40.2 | 0.0 / 0.0 (1) |
| spec prompt rows 1-256 | 6 | 63 / 63 | 58.5 / 97.2 | 50.2 / 52.6 | 6.4 / 6.7 | 654 / 654 | 282 / 302 | 10 / 18 | 7.65 / 43.58 | 58.2 / 58.5 | 0.8 / 1.8 (4) |
| 257-896 | 1 | 60 / 60 | 92.5 / 92.5 | 0.1 / 0.1 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 37.61 / 37.61 | 75.7 / 75.7 | 0.0 / 0.0 (0) |
| spec 257-896 | 15 | 61 / 62 | 90.6 / 138.8 | 54.2 / 56.4 | 7.2 / 7.4 | 782 / 782 | 263 / 308 | 8 / 11 | 32.78 / 76.61 | 83.5 / 112.0 | 0.6 / 0.7 (6) |
| spec 897-2,048 | 1 | 57 / 57 | 175.4 / 175.4 | 0.2 / 0.2 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 94.44 / 94.44 | 135.1 / 135.1 | 0.0 / 0.0 (0) |

GPU time by kernel family, ms a step of each kind (all of the kind's GPU time over its steps), and the family's share of it:

| step | GPU ms a step | GDN verify / commit | GDN decode | GDN prefill | target 4-bit products | drafter 4-bit products | two-stage head | bf16 GEMV | cuBLAS | attention | norms, SiLU | sampler | copies, memsets | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 14.34 | - | 4.84 (34%) | - | 6.54 (46%) | - | - | - | 1.57 (11%) | 0.71 (5%) | 0.35 (2%) | 0.04 (0%) | 0.02 (0%) | 0.26 (2%) |
| spec decode only | 39.99 | 11.59 (29%) | - | - | 18.25 (46%) | 0.01 (0%) | - | - | 7.27 (18%) | 1.39 (3%) | 0.78 (2%) | 0.29 (1%) | 0.05 (0%) | 0.35 (1%) |
| spec prompt rows 1-256 | 58.00 | 11.40 (20%) | - | 3.80 (7%) | 30.95 (53%) | - | - | - | 7.64 (13%) | 1.54 (3%) | 1.31 (2%) | 0.25 (0%) | 0.16 (0%) | 0.96 (2%) |
| 257-896 | 75.71 | - | 4.67 (6%) | 10.87 (14%) | 52.50 (69%) | - | - | - | 2.72 (4%) | 1.43 (2%) | 2.16 (3%) | 0.04 (0%) | 0.10 (0%) | 1.23 (2%) |
| spec 257-896 | 86.53 | 11.03 (13%) | - | 8.17 (9%) | 46.10 (53%) | - | - | - | 15.77 (18%) | 1.77 (2%) | 2.08 (2%) | 0.25 (0%) | 0.18 (0%) | 1.17 (1%) |
| spec 897-2,048 | 135.08 | 10.98 (8%) | - | 10.44 (8%) | 14.42 (11%) | - | - | - | 90.13 (67%) | 2.65 (2%) | 4.37 (3%) | 0.25 (0%) | 0.24 (0%) | 1.58 (1%) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 15.65 | | collect: cudaEventSynchronize | 15.601 | | gemm_w4g32_kernel | 6.543 |
| replay | 1.04 | |  |  | | _gdn_decode_kernel | 4.842 |
| postprocess | 0.38 | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 1.509 |
| schedule | 0.27 | |  |  | | _paged_decode_split_kernel | 0.617 |
| sample | 0.16 | |  |  | | _add_scaled_rms_norm_kernel | 0.232 |
|  |  | |  |  | | Kernel2 | 0.155 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.114 |
|  |  | |  |  | | elementwise_kernel | 0.072 |
|  |  | |  |  | | splitKreduce_kernel | 0.065 |
|  |  | |  |  | | sample_stats_kernel | 0.041 |
|  |  | |  |  | | _qk_norm_rope_kernel | 0.038 |
|  |  | |  |  | | _paged_decode_reduce_kernel | 0.031 |

**spec decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 24.97 | | collect: cudaEventSynchronize | 24.919 | | gemm_w4g32_kernel | 18.253 |
| spec_replay | 2.05 | |  |  | | _gdn_commit_kernel | 5.870 |
| postprocess | 0.49 | |  |  | | _gdn_verify_kernel | 5.723 |
| schedule | 0.27 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 3.873 |
| flush_context | 0.07 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 2.310 |
|  |  | |  |  | | _paged_block_split_kernel | 1.135 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_sta | 0.951 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.373 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.355 |
|  |  | |  |  | | sample_stats_kernel | 0.226 |
|  |  | |  |  | | splitKreduce_kernel | 0.135 |
|  |  | |  |  | | Kernel2 | 0.130 |

**spec prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 43.48 | | collect: cudaEventSynchronize | 16.731 | | gemm_w4g32_kernel | 30.946 |
| collect | 16.84 | |  |  | | _gdn_commit_kernel | 5.760 |
| commit | 1.75 | |  |  | | _gdn_verify_kernel | 5.644 |
| observe | 1.53 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 3.867 |
| prepare | 1.17 | |  |  | | gdn_rule_kernel | 3.045 |
| draft | 1.01 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 2.535 |
| postprocess | 0.85 | |  |  | | ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_sta | 1.131 |
| sample | 0.35 | |  |  | | _paged_block_split_kernel | 1.106 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.674 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.579 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.404 |
|  |  | |  |  | | indexSelectSmallIndex | 0.265 |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 48.76 | | collect: cudaEventSynchronize | 37.606 | | gemm_w4g32_kernel | 52.504 |
| collect | 37.70 | |  |  | | gdn_rule_kernel | 8.844 |
| observe | 1.51 | |  |  | | _gdn_decode_kernel | 4.671 |
| prepare | 1.43 | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 1.511 |
| postprocess | 0.90 | |  |  | | _gdn_prefill_inputs_kernel | 1.331 |
| schedule | 0.31 | |  |  | | _silu_and_mul_kernel | 1.183 |
| sample | 0.16 | |  |  | | _add_scaled_rms_norm_kernel | 0.961 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 0.796 |
|  |  | |  |  | | _paged_decode_split_kernel | 0.605 |
|  |  | |  |  | | _gdn_prefill_norm_kernel | 0.486 |
|  |  | |  |  | | indexSelectSmallIndex | 0.463 |
|  |  | |  |  | | _paged_prefill_kernel | 0.418 |

**spec 257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 48.43 | | collect: cudaEventSynchronize | 43.405 | | gemm_w4g32_kernel | 44.183 |
| collect | 43.68 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 10.512 |
| commit | 1.71 | |  |  | | _gdn_verify_kernel | 5.610 |
| observe | 1.54 | |  |  | | gdn_rule_kernel | 5.597 |
| prepare | 1.43 | |  |  | | _gdn_commit_kernel | 5.416 |
| postprocess | 1.09 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 4.072 |
| draft | 1.00 | |  |  | | dequantize_w4g32_kernel | 1.919 |
| sample | 0.38 | |  |  | | _silu_and_mul_kernel | 1.132 |
|  |  | |  |  | | _gdn_prefill_rule_kernel | 1.127 |
|  |  | |  |  | | _paged_block_split_kernel | 1.089 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_sta | 1.036 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.919 |

**spec 897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 94.69 | | collect: cudaEventSynchronize | 94.442 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 78.687 |
| forward | 69.42 | |  |  | | dequantize_w4g32_kernel | 14.422 |
| prepare | 2.30 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 10.601 |
| commit | 1.67 | |  |  | | _gdn_commit_kernel | 5.538 |
| postprocess | 1.63 | |  |  | | _gdn_verify_kernel | 5.443 |
| observe | 1.28 | |  |  | | _silu_and_mul_kernel | 2.465 |
| draft | 1.02 | |  |  | | _gdn_prefill_inputs_kernel | 2.321 |
| schedule | 0.38 | |  |  | | _fla_states_kernel | 2.277 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 1.829 |
|  |  | |  |  | | _fla_output_kernel | 1.709 |
|  |  | |  |  | | _fla_solve_tril_kernel | 1.367 |
|  |  | |  |  | | _paged_block_split_kernel | 1.096 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 51 | 1519.1 | 57.39 |
| cudaLaunchKernel | 9623 | 86.9 | 0.05 |
| cuLaunchKernelEx | 6750 | 62.8 | 0.45 |
| cudaGraphLaunch | 49 | 28.5 | 0.99 |
| cudaMemcpyAsync | 1019 | 16.7 | 0.06 |
| cuLaunchKernel | 408 | 4.0 | 0.04 |
| cudaLaunchKernelExC | 486 | 3.8 | 0.03 |
| cuKernelGetName | 9623 | 2.2 | 0.02 |
| cudaMemsetAsync | 118 | 1.3 | 0.03 |
| cudaEventQuery | 136 | 0.9 | 0.03 |
| cudaStreamIsCapturing | 522 | 0.6 | 0.01 |
| cudaEventRecordWithFlags | 142 | 0.5 | 0.02 |
| cuKernelGetFunction | 408 | 0.5 | 0.02 |

## nsys: GPU idle and host launches: nano_q4p_l16.sqlite 
Window: steps 154-345 (192), 6664.8 ms; GPU busy 1522.1 ms (22.8%), idle 5142.6 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 18056 | 12.9 |
| 20-100 us | 132 | 6.7 |
| 0.1-1 ms | 71 | 23.0 |
| 1-10 ms | 12 | 17.6 |
| >= 10 ms | 1 | 5082.5 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | forward | 1 | 5082.5 |
| - | gaps < 10 us (kernel to kernel) | 18015 | 12.3 |
| spec 897-2,048 | prepare | 12 | 10.7 |
| 897-2,048 | forward | 79 | 5.4 |
| spec decode only | spec_replay | 12 | 4.7 |
| spec 897-2,048 | postprocess | 2 | 4.0 |
| spec 897-2,048 | draft | 24 | 3.5 |
| spec 897-2,048 | in a step, no phase | 8 | 3.4 |
| 897-2,048 | prepare | 4 | 3.4 |
| spec 897-2,048 | forward | 50 | 2.7 |
| 897-2,048 | in a step, no phase | 5 | 1.7 |
| spec 257-896 | in a step, no phase | 2 | 1.6 |
| spec decode only | flush_context | 16 | 1.2 |
| spec decode only | schedule | 1 | 1.1 |
| decode only | replay | 3 | 1.0 |
| decode only | in a step, no phase | 1 | 0.8 |
| spec 897-2,048 | schedule | 5 | 0.7 |
| spec 257-896 | draft | 4 | 0.7 |
| spec decode only | in a step, no phase | 3 | 0.6 |
| spec 257-896 | prepare | 1 | 0.3 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step; "spec ": the step drafted, a speculative cycle; own GPU: the work its calls issued, so a graph that chains several cycles counts in the step that launched it):

| step | count | decode rows | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 8 | 16 / 16 | 7.5 / 15.9 | 1.2 / 1.5 | 0.0 / 0.6 | 0 / 2 | 0 / 539 | 0 / 2 | 5.79 / 13.79 | 7.6 / 7.6 | 0.0 / 1.2 (4) |
| spec decode only | 151 | 16 / 16 | 14.1 / 14.7 | 1.6 / 1.8 | 0.0 / 0.7 | 0 / 1 | 0 / 711 | 0 / 1 | 0.00 / 12.27 | 0.0 / 14.3 | 1.5 / 1.7 (182) |
| spec prompt rows 1-256 | 2 | 15 / 15 | 51.8 / 51.8 | 51.1 / 51.1 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 0.00 | 0.0 / 0.0 | 51.1 / 51.1 (99) |
| 257-896 | 1 | 15 / 15 | 54.3 / 54.3 | 54.0 / 54.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 0.00 | 0.0 / 0.0 | 54.0 / 54.0 (54) |
| spec 257-896 | 3 | 15 / 15 | 149.4 / 177.4 | 0.1 / 0.1 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 43.36 | 0.0 / 52.2 | 0.1 / 0.1 (0) |
| 897-2,048 | 11 | 14 / 15 | 100.6 / 103.1 | 0.1 / 86.5 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 0.00 | 0.0 / 101.9 | 0.1 / 85.2 (179) |
| spec 897-2,048 | 16 | 15 / 15 | 132.4 / 144.2 | 0.1 / 90.7 | 0.0 / 9.7 | 0 / 1052 | 0 / 248 | 0 / 12 | 0.00 / 50.19 | 0.0 / 124.7 | 0.1 / 90.7 (281) |

GPU time by kernel family, ms a step of each kind (all of the kind's GPU time over its steps), and the family's share of it:

| step | GPU ms a step | GDN verify / commit | GDN decode | GDN prefill | target 4-bit products | drafter 4-bit products | two-stage head | bf16 GEMV | cuBLAS | attention | norms, SiLU | sampler | copies, memsets | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 3.80 | - | 0.61 (16%) | - | 2.27 (60%) | - | 0.40 (11%) | - | - | 0.35 (9%) | 0.15 (4%) | 0.01 (0%) | 0.01 (0%) | 0.01 (0%) |
| spec decode only | 3.13 | 0.75 (24%) | - | - | 1.16 (37%) | 0.38 (12%) | - | - | 0.34 (11%) | 0.32 (10%) | 0.08 (3%) | 0.02 (1%) | 0.01 (0%) | 0.07 (2%) |
| spec 257-896 | 17.40 | 1.16 (7%) | - | 2.73 (16%) | 10.43 (60%) | 0.51 (3%) | - | - | 0.82 (5%) | 0.83 (5%) | 0.45 (3%) | 0.02 (0%) | 0.03 (0%) | 0.41 (2%) |
| 897-2,048 | 20.25 | - | 0.21 (1%) | 1.91 (9%) | 2.61 (13%) | - | 0.15 (1%) | - | 13.83 (68%) | 0.59 (3%) | 0.67 (3%) | 0.00 (0%) | 0.04 (0%) | 0.23 (1%) |
| spec 897-2,048 | 45.76 | 0.99 (2%) | - | 4.17 (9%) | 5.39 (12%) | 0.53 (1%) | - | - | 31.01 (68%) | 1.50 (3%) | 1.54 (3%) | 0.02 (0%) | 0.07 (0%) | 0.52 (1%) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 6.78 | | collect: cudaEventSynchronize | 3.946 | | gemm_w4g32_kernel | 2.196 |
| replay | 0.80 | |  |  | | _gdn_decode_kernel | 0.606 |
| sample | 0.15 | |  |  | | _coarse_kernel | 0.379 |
| schedule | 0.06 | |  |  | | _paged_decode_split_kernel | 0.314 |
| postprocess | 0.05 | |  |  | | _add_scaled_rms_norm_kernel | 0.103 |
|  |  | |  |  | | _dense_gemm_kernel | 0.072 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.041 |
|  |  | |  |  | | _qk_norm_rope_kernel | 0.014 |
|  |  | |  |  | | _paged_decode_reduce_kernel | 0.014 |
|  |  | |  |  | | memcpy HtoD | 0.011 |
|  |  | |  |  | | _sigmoid_gate_kernel | 0.009 |
|  |  | |  |  | | _exact_kernel | 0.008 |

**spec decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 11.34 | | collect: cudaEventSynchronize | 2.451 | | gemm_w4g32_kernel | 1.163 |
| postprocess | 5.74 | |  |  | | gemm_w4a16_tiled_kernel | 0.378 |
| spec_replay | 1.40 | |  |  | | _gdn_commit_kernel | 0.376 |
| schedule | 0.06 | |  |  | | _gdn_verify_kernel | 0.371 |
| flush_context | 0.02 | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 0.326 |
|  |  | |  |  | | _paged_block_split_kernel | 0.289 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.047 |
|  |  | |  |  | | Kernel2 | 0.034 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.026 |
|  |  | |  |  | | elementwise_kernel | 0.019 |
|  |  | |  |  | | splitKreduce_kernel | 0.015 |
|  |  | |  |  | | sample_stats_kernel | 0.012 |

**spec prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 44.09 | |  |  | |  |  |
| commit | 1.73 | |  |  | |  |  |
| observe | 1.41 | |  |  | |  |  |
| prepare | 0.72 | |  |  | |  |  |
| draft | 0.69 | |  |  | |  |  |
| sample | 0.37 | |  |  | |  |  |
| postprocess | 0.31 | |  |  | |  |  |
| schedule | 0.09 | |  |  | |  |  |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 49.87 | |  |  | |  |  |
| prepare | 1.70 | |  |  | |  |  |
| observe | 1.60 | |  |  | |  |  |
| sample | 0.17 | |  |  | |  |  |
| postprocess | 0.15 | |  |  | |  |  |
| schedule | 0.09 | |  |  | |  |  |
| collect | 0.05 | |  |  | |  |  |

**spec 257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| collect | 84.64 | | collect: cudaEventSynchronize | 14.453 | | gemm_w4g32_kernel | 10.435 |
| forward | 48.64 | |  |  | | gdn_rule_kernel | 2.295 |
| commit | 1.73 | |  |  | | _gdn_verify_kernel | 0.610 |
| observe | 1.52 | |  |  | | _gdn_commit_kernel | 0.555 |
| prepare | 1.32 | |  |  | | gemm_w4a16_tiled_kernel | 0.508 |
| draft | 0.73 | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 0.502 |
| postprocess | 0.59 | |  |  | | _paged_block_split_kernel | 0.435 |
| sample | 0.37 | |  |  | | _paged_prefill_kernel | 0.295 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.276 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.228 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.203 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 0.181 |

**897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 83.66 | | collect: cudaEventSynchronize | 1.188 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 13.107 |
| collect | 9.60 | |  |  | | dequantize_w4g32_kernel | 2.614 |
| prepare | 1.81 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 0.723 |
| observe | 1.41 | |  |  | | _gdn_prefill_inputs_kernel | 0.429 |
| schedule | 0.59 | |  |  | | _silu_and_mul_kernel | 0.382 |
| postprocess | 0.24 | |  |  | | _fla_states_kernel | 0.353 |
| sample | 0.18 | |  |  | | _paged_prefill_kernel | 0.351 |
|  |  | |  |  | | _fla_solve_tril_kernel | 0.305 |
|  |  | |  |  | | _fla_output_kernel | 0.296 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.288 |
|  |  | |  |  | | _gdn_decode_kernel | 0.214 |
|  |  | |  |  | | _fla_w_u_kernel | 0.200 |

**spec 897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |
|---|---|---|---|---|---|---|---|
| forward | 82.16 | | collect: cudaEventSynchronize | 14.196 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 28.768 |
| collect | 39.05 | |  |  | | dequantize_w4g32_kernel | 5.390 |
| prepare | 1.74 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 1.680 |
| commit | 1.74 | |  |  | | _gdn_prefill_inputs_kernel | 0.947 |
| observe | 1.43 | |  |  | | _silu_and_mul_kernel | 0.873 |
| postprocess | 0.71 | |  |  | | _fla_states_kernel | 0.777 |
| draft | 0.66 | |  |  | | _paged_prefill_kernel | 0.768 |
| schedule | 0.57 | |  |  | | _fla_solve_tril_kernel | 0.655 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.648 |
|  |  | |  |  | | _fla_output_kernel | 0.644 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stag | 0.561 |
|  |  | |  |  | | _gdn_verify_kernel | 0.535 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 46 | 685.2 | 40.71 |
| cuLaunchKernelEx | 5417 | 48.0 | 0.04 |
| cudaLaunchKernel | 3969 | 37.0 | 0.05 |
| cudaGraphLaunch | 44 | 28.6 | 1.01 |
| cudaMemcpyAsync | 716 | 10.6 | 0.06 |
| cuKernelGetName | 3970 | 0.9 | 0.02 |
| cudaMemsetAsync | 41 | 0.5 | 0.03 |
| cudaStreamIsCapturing | 390 | 0.4 | 0.01 |
| cudaEventQuery | 50 | 0.4 | 0.02 |
| cudaEventRecordWithFlags | 88 | 0.4 | 0.01 |
| cuLaunchKernel | 24 | 0.2 | 0.02 |
| cudaLaunchKernelExC | 24 | 0.2 | 0.03 |
| cuKernelGetFunction | 24 | 0.0 | 0.00 |

## The Gated DeltaNet verify and commit kernels under ncu 
One layer's call of each, at the step shapes below (sequences x block), with the kernels the model picks there; every token of a block committed. State MB: what the call has to move (verify reads each sequence's 2 MiB fp32 state, commit reads and writes it). 
| # | step | call | build | kernel | us | state MB | state GB/s | of 1,555 | DRAM read + write MB | DRAM % | occupancy: theoretical / achieved % | limited by | registers | local ld / st | grid | waves | issue % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 16x4 | verify | whole heads, 4 warps | _gdn_verify_kernel | 93.6 | 33.6 | 358 | 23% | 38.9 | 26.7 | 12.5 / 10.9 | registers (2) | 255 | 0 / 0 | 256 | 1.19 | 23.4 |
| 1 | 16x4 | commit | whole heads, 4 warps | _gdn_commit_kernel | 80.7 | 67.1 | 831 | 53% | 53.3 | 42.5 | 12.5 / 11.0 | registers (2) | 255 | 3,072 / 3,072 | 256 | 1.19 | 19.8 |
| 2 | 16x6 | verify | whole heads, 4 warps | _gdn_verify_kernel | 127.6 | 33.6 | 263 | 17% | 40.0 | 20.2 | 12.5 / 10.9 | registers (2) | 255 | 0 / 0 | 256 | 1.19 | 25.5 |
| 3 | 16x6 | commit | whole heads, 4 warps | _gdn_commit_kernel | 90.2 | 67.1 | 744 | 48% | 53.8 | 38.4 | 12.5 / 11.1 | registers (2) | 255 | 3,072 / 3,072 | 256 | 1.19 | 24.2 |
| 4 | 64x2 | verify | whole heads, 4 warps | _gdn_verify_kernel | 147.3 | 134.2 | 911 | 59% | 145.5 | 63.5 | 12.5 / 11.8 | registers (2) | 255 | 0 / 0 | 1,024 | 4.74 | 22.7 |
| 5 | 64x2 | commit | whole heads, 4 warps | _gdn_commit_kernel | 211.3 | 268.4 | 1,270 | 82% | 260.2 | 79.2 | 12.5 / 12.0 | registers (2) | 255 | 0 / 0 | 1,024 | 4.74 | 11.1 |
| 6 | 64x6 | verify | whole heads, 4 warps | _gdn_verify_kernel | 335.7 | 134.2 | 400 | 26% | 157.2 | 30.1 | 12.5 / 11.9 | registers (2) | 255 | 0 / 0 | 1,024 | 4.74 | 29.9 |
| 7 | 64x6 | commit | whole heads, 4 warps | _gdn_commit_kernel | 265.9 | 268.4 | 1,009 | 65% | 267.6 | 64.7 | 12.5 / 11.9 | registers (2) | 255 | 12,288 / 12,288 | 1,024 | 4.74 | 26.1 |

Warp stalls: cycles a warp waits per instruction issued, the six largest (WarpStateStats); then the share of sampled program counters by stall reason, the six largest (SourceCounters).

| # | step | call | kernel | per issued instruction | sampled |
|---|---|---|---|---|---|
| 0 | 16x4 | verify | _gdn_verify_kernel | long_scoreboard 3.54, wait 1.21, selected 1.00, short_scoreboard 0.69, barrier 0.51, not_selected 0.24 | long_scoreboard 25%, long_scoreboard_not_issued 24%, wait 10%, wait_not_issued 9%, selected 8%, short_scoreboard 6% |
| 1 | 16x4 | commit | _gdn_commit_kernel | long_scoreboard 3.84, wait 1.15, selected 1.00, lg_throttle 0.97, short_scoreboard 0.56, barrier 0.49 | long_scoreboard 24%, long_scoreboard_not_issued 22%, wait 7%, wait_not_issued 6%, selected 6%, lg_throttle 6% |
| 2 | 16x6 | verify | _gdn_verify_kernel | long_scoreboard 2.96, wait 1.22, selected 1.00, short_scoreboard 0.70, barrier 0.51, not_selected 0.23 | long_scoreboard 22%, long_scoreboard_not_issued 21%, wait 10%, selected 9%, wait_not_issued 9%, short_scoreboard 6% |
| 3 | 16x6 | commit | _gdn_commit_kernel | long_scoreboard 2.82, wait 1.12, selected 1.00, lg_throttle 0.66, short_scoreboard 0.51, barrier 0.45 | long_scoreboard 23%, long_scoreboard_not_issued 20%, wait 9%, selected 8%, wait_not_issued 8%, lg_throttle 5% |
| 4 | 64x2 | verify | _gdn_verify_kernel | long_scoreboard 4.25, wait 1.28, selected 1.00, short_scoreboard 0.63, barrier 0.54, not_selected 0.22 | long_scoreboard 29%, long_scoreboard_not_issued 26%, wait 9%, wait_not_issued 8%, selected 7%, short_scoreboard 4% |
| 5 | 64x2 | commit | _gdn_commit_kernel | long_scoreboard 9.90, lg_throttle 2.31, wait 1.25, selected 1.00, barrier 0.90, short_scoreboard 0.82 | long_scoreboard 30%, long_scoreboard_not_issued 29%, lg_throttle 7%, lg_throttle_not_issued 7%, wait 4%, wait_not_issued 4% |
| 6 | 64x6 | verify | _gdn_verify_kernel | long_scoreboard 2.42, wait 1.22, selected 1.00, short_scoreboard 0.71, barrier 0.51, not_selected 0.24 | long_scoreboard 22%, long_scoreboard_not_issued 19%, wait 12%, wait_not_issued 10%, selected 9%, short_scoreboard 7% |
| 7 | 64x6 | commit | _gdn_commit_kernel | long_scoreboard 2.95, wait 1.12, selected 1.00, short_scoreboard 0.50, lg_throttle 0.50, barrier 0.48 | long_scoreboard 23%, long_scoreboard_not_issued 21%, wait 9%, selected 8%, wait_not_issued 8%, lg_throttle 4% |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c64 | nano_q4p_a64 | 2490.4 | - | 14.35 | 18.60 | 104.0 | 1.92 | 24328 | Q16:4 Q6:41 Q4:841 Q3:5293 Q2:18230 Q1:7525 |
| alpaca_c64at16 | nano_q4p_a16 | 1558.9 | - | 0.07 | 8.00 | 76.6 | 2.40 | 22394 | Q16:4 Q6:277 Q4:8352 Q3:13866 Q2:38 Q1:398 |
| alpaca_c64at16 | nano_q4p_py | 1847.4 | - | 0.06 | 8.23 | 77.5 | 2.40 | 21372 | Q16:3 Q6:277 Q4:7933 Q3:13282 Q2:25 Q1:3007 |
| humaneval_c64 | nano_q4p_h64 | 2419.2 | - | 0.06 | 19.45 | 200.6 | 3.80 | 7889 | Q16:12 Q10:8 Q6:80 Q4:7784 Q2:86 Q1:3835 |
| humaneval_c64at16 | nano_q4p_h16 | 1911.4 | - | 0.05 | 5.14 | 91.1 | 5.45 | 6158 | Q16:19 Q10:97 Q6:5993 Q4:45 Q3:88 Q2:13 Q1:192 |
| long_c16 | nano_q4p_l16 | 727.8 | - | 6.27 | 18.72 | 256.0 | 2.12 | 3455 | Q16:4 Q6:22 Q4:424 Q3:2959 Q2:86 Q1:445 |
| warmup | nano_q4p_a16 | 507.0 | - | 0.06 | 4.09 | 60.6 | - | - | - |
| warmup | nano_q4p_a64 | 547.5 | 1.08x | 0.06 | 4.10 | 58.5 | - | - | - |
| warmup | nano_q4p_h16 | 551.4 | 1.09x | 0.06 | 4.01 | 57.8 | - | - | - |
| warmup | nano_q4p_h64 | 550.8 | 1.09x | 0.07 | 4.10 | 57.2 | - | - | - |
| warmup | nano_q4p_l16 | 552.8 | 1.09x | 0.06 | 4.05 | 57.2 | - | - | - |
| warmup | nano_q4p_py | 479.0 | 0.94x | 0.05 | 4.52 | 70.0 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4p_a16_alpaca_c64at16 | 5877 | 0 | 0.0% | 0 | 256 | 96 | 176 / 176 |
| nano_q4p_a16_one_alpaca_c64_at16 | 6298 | 0 | 0.0% | 0 | 272 | 96 | 176 / 176 |
| nano_q4p_a64_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 96 | 176 / 176 |
| nano_q4p_a64_one_alpaca_c64 | 6298 | 0 | 0.0% | 0 | 272 | 96 | 176 / 176 |
| nano_q4p_h16_humaneval_c64at16 | 26896 | 160 | 0.6% | 10 | 169 | 9 | 176 / 176 |
| nano_q4p_h16_one_humaneval_c64_at16 | 27317 | 160 | 0.6% | 10 | 185 | 9 | 176 / 176 |
| nano_q4p_h64_humaneval_c64 | 26896 | 208 | 0.8% | 13 | 168 | 8 | 176 / 176 |
| nano_q4p_h64_one_humaneval_c64 | 27317 | 208 | 0.8% | 13 | 184 | 8 | 176 / 176 |
| nano_q4p_l16_long_c16 | 80870 | 672 | 0.8% | 42 | 130 | 0 | 146 / 176 |
| nano_q4p_l16_one_long_c16 | 81291 | 672 | 0.8% | 42 | 146 | 0 | 146 / 176 |
| nano_q4p_py_alpaca_c64at16 | 5877 | 0 | 0.0% | 0 | 256 | 96 | 176 / 176 |
| nano_q4p_py_one_alpaca_c64_at16 | 6298 | 0 | 0.0% | 0 | 272 | 96 | 176 / 176 |

## What each server logged

### nano_q4p_a16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9940 blocks (159040 tokens, 8.49 GiB); 12.62 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 8.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 91.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 50.4 s
```

### nano_q4p_a64

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9940 blocks (159040 tokens, 8.49 GiB); 12.62 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.5 s
```

### nano_q4p_h16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9940 blocks (159040 tokens, 8.49 GiB); 12.62 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.5 s
```

### nano_q4p_h64

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9940 blocks (159040 tokens, 8.49 GiB); 12.62 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.5 s
```

### nano_q4p_l16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9940 blocks (159040 tokens, 8.49 GiB); 12.62 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.5 s
```

### nano_q4p_py

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.2 s
```

