# Run q4e-20261124-203408-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 68 |
| install_venv | 0 | 98 |
| download_w4a | 0 | 107 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 14 |
| tests | 0 | 589 |
| kbench | 0 | 407 |
| serve | 0 | 1725 |
| environment | 0 | 5 |

## Tests on the GPU

```text
67 passed in 587.11s (0:09:47)
```

## Gated DeltaNet verify and commit (us a layer; 24 layers' launches as one CUDA graph)

Builds: value columns a program (whole: a program per key head) : warps; c: the chunk kernels (Q4e) and their tl.dot precision. Each cell verify / commit.

| sequences | block | whole:4 | 32:4 | c16:4:bf16x3 | c32:4:bf16x3 | c32:8:bf16x3 | c64:4:bf16x3 | c64:8:bf16x3 | c128:8:bf16x3 | c32:4:tf32 | c32:8:tf32x3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 25.3 / 20.9 | 16.4 / 14.4 | 38.8 / 30.0 | 22.2 / 24.3 | 41.0 / 40.6 | 23.1 / 37.8 | 24.6 / 102.6 | 30.2 / 63.7 | 19.6 / 21.3 | 53.0 / 62.0 |
| 1 | 6 | 66.8 / 40.4 | 33.8 / 25.7 | 39.7 / 29.5 | 23.1 / 24.9 | 41.7 / 41.9 | 23.8 / 39.1 | 25.5 / 102.2 | 31.0 / 64.2 | 20.6 / 22.0 | 54.4 / 63.3 |
| 1 | 16 | 169.3 / 88.3 | 75.9 / 52.7 | 41.7 / 30.4 | 24.2 / 25.0 | 42.4 / 41.8 | 24.4 / 38.9 | 26.1 / 103.5 | 32.0 / 63.6 | 22.0 / 22.8 | 55.4 / 64.5 |
| 2 | 16 | 170.1 / 89.5 | 82.8 / 53.1 | 48.7 / 35.2 | 30.3 / 31.4 | 48.9 / 47.6 | 23.7 / 56.3 | 36.3 / 192.2 | 27.8 / 72.5 | 22.8 / 27.5 | 64.3 / 76.3 |
| 4 | 16 | 140.4 / 78.3 | 125.2 / 84.9 | 84.9 / 60.6 | 45.5 / 46.4 | 79.9 / 76.5 | 39.3 / 109.2 | 55.0 / 384.2 | 50.7 / 148.8 | 37.4 / 40.2 | 106.3 / 126.5 |
| 8 | 16 | 171.5 / 107.0 | 221.1 / 132.5 | 160.6 / 109.3 | 78.3 / 79.6 | 152.9 / 146.2 | 61.0 / 197.2 | 90.1 / 721.5 | 76.5 / 239.1 | 63.3 / 67.4 | 207.1 / 245.6 |
| 16 | 4 | 109.1 / 94.4 | 145.0 / 107.4 | 355.1 / 257.2 | 170.2 / 178.7 | 317.6 / 347.3 | 117.2 / 423.7 | 202.7 / 1425.7 | 142.8 / 504.3 | 123.9 / 148.2 | 470.0 / 520.5 |
| 16 | 16 | 338.3 / 182.7 | 395.3 / 223.9 | 320.6 / 213.9 | 148.4 / 147.3 | 288.3 / 279.1 | 106.0 / 379.2 | 171.4 / 1437.1 | 126.5 / 433.2 | 114.3 / 126.8 | 400.0 / 471.7 |
| 32 | 4 | 165.8 / 141.4 | 229.0 / 172.9 | 609.5 / 407.1 | 265.9 / 279.5 | 545.1 / 546.7 | 179.9 / 781.1 | 305.4 / 2814.0 | 215.6 / 890.2 | 187.8 / 232.4 | 761.6 / 908.1 |
| 64 | 3 | 226.6 / 244.2 | 295.3 / 261.4 | 1290.3 / 906.3 | 619.2 / 626.0 | 1103.0 / 1155.2 | 388.8 / 1553.0 | 621.7 / 5596.1 | 449.0 / 1756.0 | 418.1 / 515.5 | 1520.8 / 1822.0 |
| 64 | 6 | 410.8 / 277.0 | 636.8 / 389.0 | 1248.2 / 842.2 | 551.3 / 555.9 | 1116.4 / 1097.2 | 353.2 / 1539.5 | 613.1 / 5600.1 | 414.6 / 1736.3 | 385.7 / 469.3 | 1543.2 / 1820.7 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4e0 | warmup | True | 474.4 | 62.70 | 168.79 | 0.05 | 54.00 | 4.60 | 226.22 |
| nano_q4e0 | alpaca_c1 | True | 318.5 | 34.46 | 38.93 | 0.06 | 9.19 | 3.01 | 780.14 |
| nano_q4e0 | alpaca_c4 | True | 922.2 | 59.31 | 91.06 | 0.09 | 12.84 | 3.94 | 1009.60 |
| nano_q4e0 | alpaca_c16 | True | 1977.8 | 73.08 | 109.88 | 0.06 | 55.30 | 7.03 | 1649.64 |
| nano_q4e0 | alpaca_c64 | True | 3535.5 | 110.02 | 279.95 | 8.34 | 79.24 | 16.60 | 4205.40 |
| nano_q4e0 | humaneval_c1 | True | 875.0 | 40.86 | 41.85 | 0.05 | 9.86 | 0.82 | 165.85 |
| nano_q4e0 | humaneval_c4 | True | 1718.5 | 75.26 | 107.13 | 0.05 | 51.90 | 1.60 | 353.03 |
| nano_q4e0 | humaneval_c16 | True | 2922.1 | 166.11 | 304.61 | 0.05 | 98.18 | 4.03 | 1016.46 |
| nano_q4e0 | humaneval_c64 | True | 4586.9 | 215.49 | 293.49 | 0.05 | 141.86 | 11.32 | 2669.85 |
| nano_q4e0 | gsm8k_c1 | True | 610.7 | 36.36 | 42.80 | 0.05 | 9.98 | 1.48 | 401.69 |
| nano_q4e0 | gsm8k_c16 | True | 2841.2 | 86.40 | 177.07 | 0.05 | 61.65 | 4.89 | 1294.92 |
| nano_q4e0 | long_c1 | True | 222.5 | 117.33 | 218.39 | 0.05 | 9.71 | 3.48 | 557.43 |
| nano_q4e0 | long_c16 | True | 748.5 | 287.91 | 1864.15 | 0.08 | 141.99 | 17.75 | 2487.37 |
| nano_q4e0 | gsm8k_think_c1 | True | 636.5 | 35.59 | 38.10 | 0.05 | 9.92 | 1.44 | 401.85 |
| nano_q4e0 | gsm8k_think_c16 | True | 2952.3 | 85.46 | 177.11 | 0.06 | 60.66 | 4.67 | 1292.75 |
| nano_q4ec | warmup | True | 493.8 | 64.03 | 97.92 | 0.05 | 52.16 | 4.27 | 195.18 |
| nano_q4ec | alpaca_c1 | True | 318.4 | 32.82 | 38.12 | 0.05 | 8.89 | 2.98 | 767.43 |
| nano_q4ec | alpaca_c4 | True | 895.7 | 60.82 | 80.69 | 0.06 | 13.91 | 4.09 | 1017.93 |
| nano_q4ec | alpaca_c16 | True | 1677.5 | 86.47 | 114.16 | 0.06 | 61.27 | 8.10 | 1882.78 |
| nano_q4ec | alpaca_c64 | True | 3487.3 | 110.89 | 281.59 | 14.03 | 70.36 | 16.49 | 4214.29 |
| nano_q4ec | humaneval_c1 | True | 975.2 | 39.82 | 42.92 | 0.05 | 8.80 | 0.71 | 149.58 |
| nano_q4ec | humaneval_c4 | True | 1862.5 | 71.81 | 112.47 | 0.05 | 44.44 | 1.44 | 330.56 |
| nano_q4ec | humaneval_c16 | True | 3112.0 | 154.05 | 250.69 | 0.05 | 87.25 | 3.86 | 975.53 |
| nano_q4ec | humaneval_c64 | True | 4122.1 | 243.35 | 506.48 | 0.05 | 169.32 | 12.00 | 2961.24 |
| nano_q4ec | gsm8k_c1 | True | 662.9 | 35.61 | 44.06 | 0.05 | 8.69 | 1.35 | 365.52 |
| nano_q4ec | gsm8k_c16 | True | 2675.0 | 91.60 | 169.22 | 0.05 | 65.04 | 5.15 | 1370.03 |
| nano_q4ec | long_c1 | True | 224.6 | 116.94 | 217.43 | 0.07 | 9.20 | 3.45 | 548.36 |
| nano_q4ec | long_c16 | True | 701.9 | 233.74 | 1865.44 | 8.14 | 141.72 | 19.81 | 2658.25 |
| nano_q4ec | gsm8k_think_c1 | True | 694.8 | 35.66 | 38.93 | 0.05 | 8.80 | 1.31 | 368.41 |
| nano_q4ec | gsm8k_think_c16 | True | 2796.1 | 92.42 | 177.17 | 0.05 | 64.13 | 4.95 | 1372.91 |
| nano_q4ec8 | warmup | True | 461.4 | 66.90 | 102.68 | 0.06 | 53.86 | 4.66 | 211.71 |
| nano_q4ec8 | alpaca_c1 | True | 295.3 | 33.16 | 39.23 | 0.06 | 9.65 | 3.21 | 825.88 |
| nano_q4ec8 | alpaca_c4 | True | 806.4 | 65.58 | 91.74 | 0.05 | 42.67 | 4.59 | 1118.97 |
| nano_q4ec8 | alpaca_c16 | True | 1448.9 | 100.27 | 123.88 | 7.56 | 70.01 | 8.95 | 2268.23 |
| nano_q4ec8 | alpaca_c64 | True | 3477.8 | 119.32 | 282.47 | 14.02 | 75.65 | 16.86 | 4355.17 |
| nano_q4ec8 | humaneval_c1 | True | 918.3 | 40.81 | 45.82 | 0.05 | 9.33 | 0.76 | 158.31 |
| nano_q4ec8 | humaneval_c4 | True | 1740.7 | 74.61 | 99.08 | 0.05 | 54.02 | 1.58 | 353.26 |
| nano_q4ec8 | humaneval_c16 | True | 2756.3 | 160.71 | 305.29 | 0.05 | 96.99 | 4.48 | 1069.65 |
| nano_q4ec8 | humaneval_c64 | True | 3555.0 | 312.70 | 795.41 | 0.05 | 194.80 | 14.32 | 3354.59 |
| nano_q4ec8 | gsm8k_c1 | True | 620.5 | 35.95 | 41.22 | 0.05 | 9.36 | 1.46 | 388.23 |
| nano_q4ec8 | gsm8k_c16 | True | 2219.8 | 141.70 | 177.35 | 0.05 | 87.24 | 6.19 | 1634.41 |
| nano_q4ec8 | long_c1 | True | 212.1 | 117.25 | 216.95 | 0.06 | 9.78 | 3.72 | 580.20 |
| nano_q4ec8 | long_c16 | True | 639.4 | 228.44 | 1913.03 | 7.77 | 157.41 | 21.44 | 2873.69 |
| nano_q4ec8 | gsm8k_think_c1 | True | 651.8 | 35.25 | 36.06 | 0.05 | 9.39 | 1.40 | 393.36 |
| nano_q4ec8 | gsm8k_think_c16 | True | 2273.5 | 139.15 | 177.87 | 0.05 | 87.46 | 5.82 | 1611.42 |
| nano_q4en | warmup | True | 452.0 | 69.06 | 96.40 | 0.06 | 55.36 | 4.82 | 226.30 |
| nano_q4en | humaneval_c1 | True | 887.8 | 46.77 | 52.74 | 0.05 | 8.90 | 0.72 | 167.66 |

## nano's step trace: nano_q4en (2 sessions, one per workload)

### Session 0

Session: 1.11 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 45 | 0.57 | 52% | 12.8 | 0.5 / 0.6 | 0 | 3.0 |
| prompt rows 1-256 | 13 | 0.54 | 48% | 41.3 | 41.1 / 43.3 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 2.6 / 0.7 / 13.8 | 21.3 / 11.1 / 49.0 | 6.7 / 10.0 / 13.3 | 1.0 | 41.5 / 41.5 / 43.4 | 1.4 / 1.2 / 1.8 | 73.5 / 67.0 / 92.1 |

### Session 1

Session: 4.46 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 3.55 | 80% | 9.4 | 1.1 / 1.2 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.91 | 20% | 38.0 | 38.4 / 39.3 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.0 / 1.0 / 1.2 | 4.9 / 5.3 / 5.6 | 0.6 / 0.6 / 0.8 | 1.0 | 36.9 / 38.5 / 41.1 | 0.3 / 0.3 / 0.4 | 43.8 / 45.4 / 46.3 |
| miss | 9 | 1.0 / 1.0 / 1.5 | 3.7 / 4.8 / 5.6 | 0.1 / 0.1 / 0.1 | 1.0 | 36.8 / 38.5 / 39.4 | 0.3 / 0.3 / 0.4 | 42.0 / 44.6 / 46.0 |

## nsys: GPU idle and host launches: nano_q4en.sqlite 
Window: steps 221-484 (264), 3674.7 ms; GPU busy 657.6 ms (17.9%), idle 3017.1 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 24398 | 6.6 |
| 20-100 us | 923 | 46.7 |
| 0.1-1 ms | 134 | 21.3 |
| 1-10 ms | 0 | 0.0 |
| >= 10 ms | 1 | 2942.6 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | spec_replay | 1 | 2942.6 |
| prompt rows 1-256 | forward | 1101 | 61.1 |
| - | gaps < 10 us (kernel to kernel) | 24280 | 4.9 |
| decode only | spec_replay | 12 | 2.6 |
| prompt rows 1-256 | in a step, no phase | 6 | 2.4 |
| decode only | between steps | 3 | 1.8 |
| prompt rows 1-256 | prepare | 5 | 0.8 |
| prompt rows 1-256 | schedule | 2 | 0.3 |
| decode only | collect | 22 | 0.2 |
| decode only | in a step, no phase | 20 | 0.2 |
| prompt rows 1-256 | sample | 4 | 0.2 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 233 | 8.7 / 8.7 | 1.2 / 1.4 | 0.0 / 0.6 | 0 / 1 | 0 / 621 | 0 / 1 | 0.00 / 7.33 | 0.0 / 8.7 | 1.2 / 1.4 (206) |
| prompt rows 1-256 | 15 | 39.2 / 41.9 | 39.1 / 41.8 | 0.0 / 5.3 | 0 / 609 | 0 / 32 | 0 / 7 | 0.00 / 0.01 | 0.0 / 16.4 | 38.8 / 41.8 (543) |
| no launch | 16 | 8.7 / 8.8 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 8.38 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 6.86 | | collect: cudaEventSynchronize | 2.038 | | gemm_w4g32_kernel | 1.174 |
| spec_replay | 1.13 | |  |  | | _gemv_kernel | 0.415 |
| postprocess | 0.04 | |  |  | | gemm_w4a16_tiled_kernel | 0.378 |
| schedule | 0.02 | |  |  | | _gdn_commit_chunk_kernel | 0.116 |
|  |  | |  |  | | _gdn_verify_chunk_kernel | 0.113 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.059 |
|  |  | |  |  | | _paged_block_split_kernel | 0.054 |
|  |  | |  |  | | _dense_gemm_kernel | 0.042 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 36.86 | | launch: cudaHostAlloc | 0.003 | | gemm_w4g32_kernel | 2.181 |
| observe | 1.46 | | collect: cudaEventSynchronize | 0.002 | | gdn_rule_kernel | 0.463 |
| prepare | 0.42 | |  |  | | _gemv_kernel | 0.275 |
| schedule | 0.39 | |  |  | | index_elementwise_kernel | 0.064 |
| sample | 0.28 | |  |  | | _gdn_prefill_inputs_kernel | 0.064 |
| collect | 0.04 | |  |  | | _add_scaled_rms_norm_kernel | 0.059 |
| postprocess | 0.03 | |  |  | | indexSelectSmallIndex | 0.053 |
|  |  | |  |  | | gemm_w4a16_tiled_kernel | 0.043 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| postprocess | 62.65 | | collect: cudaEventSynchronize | 1.574 | |  |  |
| collect | 8.38 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 71 | 500.1 | 8.42 |
| cudaGraphLaunch | 68 | 42.3 | 0.81 |
| cudaLaunchKernel | 990 | 8.9 | 0.03 |
| cuLaunchKernelEx | 675 | 5.9 | 0.03 |
| cudaMemcpyAsync | 432 | 4.1 | 0.03 |
| cuLaunchKernel | 72 | 0.7 | 0.01 |
| cudaLaunchKernelExC | 78 | 0.6 | 0.02 |
| cudaStreamIsCapturing | 517 | 0.5 | 0.01 |
| cudaEventRecordWithFlags | 85 | 0.3 | 0.00 |
| cuKernelGetName | 990 | 0.2 | 0.00 |
| cudaEventQuery | 14 | 0.1 | 0.01 |
| cuKernelGetFunction | 72 | 0.1 | 0.00 |
| cudaHostAlloc | 1 | 0.0 | 0.05 |
| cudaMemsetAsync | 1 | 0.0 | 0.04 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4e0 | 318.5 | - | 0.06 | 3.01 | 34.5 | 2.93 | 1868 | Q16:29 Q10:1770 Q6:74 |
| alpaca_c1 | nano_q4ec | 318.4 | - | 0.05 | 2.98 | 32.8 | 2.87 | 1905 | Q16:1341 Q10:569 |
| alpaca_c1 | nano_q4ec8 | 295.3 | - | 0.06 | 3.21 | 33.2 | 2.87 | 1908 | Q16:1657 Q10:256 |
| alpaca_c16 | nano_q4e0 | 1977.8 | - | 0.06 | 7.03 | 73.1 | 2.49 | 5040 | Q6:39 Q4:2439 Q3:2599 Q1:213 |
| alpaca_c16 | nano_q4ec | 1677.5 | - | 0.06 | 8.10 | 86.5 | 2.72 | 4277 | Q10:25 Q6:1090 Q4:3189 Q2:16 Q1:1090 |
| alpaca_c16 | nano_q4ec8 | 1448.9 | - | 7.56 | 8.95 | 100.3 | 2.84 | 2599 | Q16:12 Q10:15 Q6:2138 Q4:396 Q2:58 Q1:5335 |
| alpaca_c4 | nano_q4e0 | 922.2 | - | 0.09 | 3.94 | 59.3 | 2.80 | 1878 | Q10:17 Q6:1384 Q4:495 Q1:23 |
| alpaca_c4 | nano_q4ec | 895.7 | - | 0.06 | 4.09 | 60.8 | 2.85 | 1832 | Q10:69 Q6:1764 Q4:16 Q1:20 |
| alpaca_c4 | nano_q4ec8 | 806.4 | - | 0.05 | 4.59 | 65.6 | 2.89 | 1798 | Q16:18 Q10:159 Q6:1638 Q1:38 |
| alpaca_c64 | nano_q4e0 | 3535.5 | - | 8.34 | 16.60 | 110.0 | 1.90 | 25014 | Q6:6 Q4:32 Q3:5873 Q2:19171 Q1:6664 |
| alpaca_c64 | nano_q4ec | 3487.3 | - | 14.03 | 16.49 | 110.9 | 2.49 | 3748 | Q16:5 Q10:2 Q6:32 Q4:2833 Q3:189 Q2:706 Q1:44716 |
| alpaca_c64 | nano_q4ec8 | 3477.8 | - | 14.02 | 16.86 | 119.3 | 2.18 | 1390 | Q16:4 Q10:3 Q6:90 Q4:188 Q3:313 Q2:796 Q1:51028 |
| gsm8k_c1 | nano_q4e0 | 610.7 | - | 0.05 | 1.48 | 36.4 | 6.52 | 883 | Q16:891 |
| gsm8k_c1 | nano_q4ec | 662.9 | - | 0.05 | 1.35 | 35.6 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q4ec8 | 620.5 | - | 0.05 | 1.46 | 36.0 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q4e0 | 2841.2 | - | 0.05 | 4.89 | 86.4 | 4.72 | 3258 | Q16:31 Q10:75 Q6:3180 Q1:30 |
| gsm8k_c16 | nano_q4ec | 2675.0 | - | 0.05 | 5.15 | 91.6 | 4.74 | 3266 | Q16:91 Q10:42 Q6:3164 Q1:25 |
| gsm8k_c16 | nano_q4ec8 | 2219.8 | - | 0.05 | 6.19 | 141.7 | 6.58 | 2336 | Q16:1864 Q6:506 Q1:152 |
| gsm8k_think_c1 | nano_q4e0 | 636.5 | - | 0.05 | 1.44 | 35.6 | 6.76 | 922 | Q16:900 Q10:19 Q6:3 |
| gsm8k_think_c1 | nano_q4ec | 694.8 | - | 0.05 | 1.31 | 35.7 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q4ec8 | 651.8 | - | 0.05 | 1.40 | 35.2 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q4e0 | 2952.3 | - | 0.06 | 4.67 | 85.5 | 4.71 | 3489 | Q16:33 Q10:69 Q6:3412 Q1:28 |
| gsm8k_think_c16 | nano_q4ec | 2796.1 | - | 0.05 | 4.95 | 92.4 | 4.78 | 3441 | Q16:128 Q10:47 Q6:3300 Q1:23 |
| gsm8k_think_c16 | nano_q4ec8 | 2273.5 | - | 0.05 | 5.82 | 139.2 | 7.24 | 2300 | Q16:2340 Q1:27 |
| humaneval_c1 | nano_q4e0 | 875.0 | - | 0.05 | 0.82 | 40.9 | 10.99 | 365 | Q16:319 Q10:67 |
| humaneval_c1 | nano_q4ec | 975.2 | - | 0.05 | 0.71 | 39.8 | 11.31 | 354 | Q16:375 |
| humaneval_c1 | nano_q4ec8 | 918.3 | - | 0.05 | 0.76 | 40.8 | 11.31 | 354 | Q16:375 |
| humaneval_c1 | nano_q4en | 887.8 | - | 0.05 | 0.72 | 46.8 | 11.24 | 356 | Q16:377 |
| humaneval_c16 | nano_q4e0 | 2922.1 | - | 0.05 | 4.03 | 166.1 | 11.10 | 1215 | Q16:1242 Q1:29 |
| humaneval_c16 | nano_q4ec | 3112.0 | - | 0.05 | 3.86 | 154.1 | 11.12 | 1208 | Q16:1233 Q1:40 |
| humaneval_c16 | nano_q4ec8 | 2756.3 | - | 0.05 | 4.48 | 160.7 | 11.08 | 1193 | Q16:1223 Q1:39 |
| humaneval_c4 | nano_q4e0 | 1718.5 | - | 0.05 | 1.60 | 75.3 | 10.80 | 394 | Q16:410 Q1:6 |
| humaneval_c4 | nano_q4ec | 1862.5 | - | 0.05 | 1.44 | 71.8 | 10.88 | 391 | Q16:408 Q1:4 |
| humaneval_c4 | nano_q4ec8 | 1740.7 | - | 0.05 | 1.58 | 74.6 | 10.70 | 398 | Q16:413 Q1:3 |
| humaneval_c64 | nano_q4e0 | 4586.9 | - | 0.05 | 11.32 | 215.5 | 5.68 | 5945 | Q16:85 Q10:444 Q6:5485 Q1:180 |
| humaneval_c64 | nano_q4ec | 4122.1 | - | 0.05 | 12.00 | 243.3 | 10.17 | 3255 | Q16:2201 Q10:1043 Q2:64 Q1:838 |
| humaneval_c64 | nano_q4ec8 | 3555.0 | - | 0.05 | 14.32 | 312.7 | 10.82 | 2613 | Q16:2542 Q2:114 Q1:5778 |
| long_c1 | nano_q4e0 | 222.5 | - | 0.05 | 3.48 | 117.3 | 2.64 | 1136 | Q16:419 Q10:628 Q6:113 |
| long_c1 | nano_q4ec | 224.6 | - | 0.07 | 3.45 | 116.9 | 2.57 | 1180 | Q16:1204 |
| long_c1 | nano_q4ec8 | 212.1 | - | 0.06 | 3.72 | 117.2 | 2.57 | 1179 | Q16:1203 Q1:4 |
| long_c16 | nano_q4e0 | 748.5 | - | 0.08 | 17.75 | 287.9 | 2.12 | 3577 | Q10:2 Q6:18 Q4:181 Q3:3414 Q1:146 |
| long_c16 | nano_q4ec | 701.9 | - | 8.14 | 19.81 | 233.7 | 2.33 | 1104 | Q16:10 Q6:5 Q4:1020 Q2:78 Q1:5194 |
| long_c16 | nano_q4ec8 | 639.4 | - | 7.77 | 21.44 | 228.4 | 2.33 | 2520 | Q16:7 Q6:79 Q4:2432 Q2:31 Q1:1860 |
| warmup | nano_q4e0 | 474.4 | - | 0.05 | 4.60 | 62.7 | - | - | - |
| warmup | nano_q4ec | 493.8 | 1.04x | 0.05 | 4.27 | 64.0 | - | - | - |
| warmup | nano_q4ec8 | 461.4 | 0.97x | 0.06 | 4.66 | 66.9 | - | - | - |
| warmup | nano_q4en | 452.0 | 0.95x | 0.06 | 4.82 | 69.1 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4e0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4e0_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4e0_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4e0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4e0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4e0_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4e0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4e0_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4e0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4e0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4e0_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4e0_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4e0_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4e0_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4e0_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |
| nano_q4ec8_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4ec8_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4ec8_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4ec8_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4ec8_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4ec8_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4ec8_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4ec8_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4ec8_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4ec8_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4ec8_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4ec8_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4ec8_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4ec8_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4ec8_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |
| nano_q4ec_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4ec_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4ec_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4ec_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4ec_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4ec_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4ec_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4ec_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4ec_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4ec_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4ec_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4ec_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4ec_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4ec_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4ec_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |
| nano_q4en_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 41 / 186 |
| nano_q4en_spec1hum | 3433 | 240 | 7.0% | 15 | 41 | 0 | 41 / 186 |

## What each server logged

### nano_q4e0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 8.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 70.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 48.9 s
```

### nano_q4ec8

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 27.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.9 s
```

### nano_q4ec

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 24.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.4 s
```

### nano_q4en

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10508 blocks (168128 tokens, 8.98 GiB); 11.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [16] tokens in 4.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [16] tokens, in 1.1 s
```

