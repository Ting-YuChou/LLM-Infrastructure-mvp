# Run q4g-20261125-015803-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 41 |
| download_w4a | 0 | 89 |
| download_bf16 | 0 | 93 |
| install_venv | 0 | 264 |
| nano_deps | 0 | 13 |
| tests | 0 | 875 |
| head2 | 0 | 564 |
| serve | 0 | 1178 |
| environment | 0 | 4 |

## Tests on the GPU

```text
214 passed, 1 warning in 872.59s (0:14:32)
```

## Two-stage lm_head against the bf16 head (K5's gate, kernels/two_stage_head.py)

| split | positions | load check | argmax differs | candidate bits differ | candidates p50 | p90 | p99 | p99.9 | max | past capacity | GB more |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 1048576 | ok | 0 | 0 | 4 | 16 | 42 | 103 | 392 | 24 (capacity 256) | 1.035 |

The heads alone on real inputs (ms, a CUDA graph replay; sampled: one row samples, the full head):

| rows | bf16 | two-stage | two-stage, a row sampled |
|---|---|---|---|
| 1 | 1.487 | 1.165 | 1.383 |
| 16 | 1.425 | 1.140 | 1.440 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4g0 | warmup | True | 465.1 | 63.59 | 164.43 | 0.06 | 53.13 | 4.95 | 237.43 |
| nano_q4g0 | alpaca_c1 | True | 323.5 | 33.37 | 39.00 | 0.06 | 8.87 | 2.97 | 766.20 |
| nano_q4g0 | alpaca_c4 | True | 927.8 | 60.86 | 76.49 | 0.05 | 41.84 | 3.99 | 979.32 |
| nano_q4g0 | alpaca_c16 | True | 2003.0 | 73.94 | 104.80 | 0.06 | 55.86 | 7.09 | 1614.85 |
| nano_q4g0 | alpaca_c64 | True | 3534.5 | 102.42 | 289.86 | 11.98 | 77.26 | 16.78 | 4177.47 |
| nano_q4g0 | humaneval_c1 | True | 975.8 | 39.91 | 40.79 | 0.05 | 8.90 | 0.71 | 149.04 |
| nano_q4g0 | humaneval_c4 | True | 1846.3 | 72.61 | 108.71 | 0.05 | 43.25 | 1.48 | 334.88 |
| nano_q4g0 | humaneval_c16 | True | 3115.8 | 161.87 | 296.46 | 0.05 | 92.39 | 3.91 | 964.00 |
| nano_q4g0 | humaneval_c64 | True | 4618.2 | 227.26 | 273.29 | 0.05 | 145.68 | 11.17 | 2611.91 |
| nano_q4g0 | gsm8k_c1 | True | 664.1 | 36.22 | 40.49 | 0.06 | 8.76 | 1.35 | 363.77 |
| nano_q4g0 | gsm8k_c16 | True | 2895.7 | 91.91 | 169.17 | 0.05 | 61.40 | 4.84 | 1293.19 |
| nano_q4g0 | long_c1 | True | 225.4 | 116.91 | 217.70 | 0.07 | 9.04 | 3.43 | 546.98 |
| nano_q4g0 | long_c16 | True | 753.0 | 234.24 | 1838.37 | 0.08 | 136.64 | 18.27 | 2463.76 |
| nano_q4g0 | gsm8k_think_c1 | True | 697.3 | 35.83 | 36.86 | 0.05 | 8.77 | 1.30 | 368.16 |
| nano_q4g0 | gsm8k_think_c16 | True | 2942.1 | 86.80 | 184.36 | 0.05 | 60.50 | 4.68 | 1299.32 |
| nano_q4g | warmup | True | 510.7 | 60.52 | 97.84 | 0.05 | 51.76 | 4.58 | 200.34 |
| nano_q4g | alpaca_c1 | True | 327.9 | 32.59 | 37.40 | 0.06 | 8.71 | 2.87 | 739.99 |
| nano_q4g | alpaca_c4 | True | 963.7 | 57.95 | 87.87 | 0.06 | 40.63 | 3.72 | 948.55 |
| nano_q4g | alpaca_c16 | True | 1944.3 | 73.67 | 98.67 | 0.05 | 55.22 | 7.17 | 1661.69 |
| nano_q4g | alpaca_c64 | True | 3546.2 | 100.89 | 298.07 | 13.39 | 72.77 | 16.69 | 4243.43 |
| nano_q4g | humaneval_c1 | True | 1003.2 | 39.19 | 43.10 | 0.04 | 8.81 | 0.68 | 146.43 |
| nano_q4g | humaneval_c4 | True | 1894.4 | 72.24 | 108.21 | 0.05 | 43.47 | 1.40 | 327.65 |
| nano_q4g | humaneval_c16 | True | 3084.3 | 178.44 | 284.45 | 0.05 | 90.78 | 3.68 | 965.81 |
| nano_q4g | humaneval_c64 | True | 4580.6 | 252.02 | 308.54 | 0.05 | 143.84 | 11.29 | 2638.37 |
| nano_q4g | gsm8k_c1 | True | 685.4 | 34.83 | 39.50 | 0.05 | 8.51 | 1.30 | 350.52 |
| nano_q4g | gsm8k_c16 | True | 2904.4 | 83.95 | 174.64 | 0.05 | 59.76 | 4.80 | 1273.41 |
| nano_q4g | long_c1 | True | 231.1 | 116.74 | 216.89 | 0.06 | 8.86 | 3.33 | 532.88 |
| nano_q4g | long_c16 | True | 749.5 | 251.35 | 1846.03 | 0.07 | 140.11 | 17.84 | 2459.77 |
| nano_q4g | gsm8k_think_c1 | True | 719.9 | 35.07 | 39.71 | 0.05 | 8.44 | 1.26 | 355.40 |
| nano_q4g | gsm8k_think_c16 | True | 2938.8 | 88.46 | 175.31 | 0.06 | 59.62 | 4.64 | 1293.28 |
| nano_q4gn0 | warmup | True | 438.6 | 70.66 | 108.46 | 0.06 | 56.56 | 4.95 | 228.08 |
| nano_q4gn0 | humaneval_c1 | True | 890.0 | 47.16 | 48.91 | 0.06 | 9.02 | 0.72 | 164.31 |
| nano_q4gn | warmup | True | 451.0 | 68.51 | 101.78 | 0.06 | 53.86 | 4.82 | 225.39 |
| nano_q4gn | humaneval_c1 | True | 911.2 | 47.75 | 49.77 | 0.06 | 8.50 | 0.70 | 161.57 |

## nano's step trace: nano_q4gn0 (2 sessions, one per workload)

### Session 0

Session: 1.14 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 45 | 0.58 | 51% | 12.9 | 0.7 / 0.9 | 0 | 3.0 |
| prompt rows 1-256 | 13 | 0.56 | 49% | 42.7 | 42.5 / 45.1 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 4.6 / 0.7 / 20.4 | 22.4 / 12.3 / 51.9 | 6.8 / 10.0 / 13.4 | 1.0 | 42.9 / 43.6 / 45.3 | 1.5 / 1.6 / 1.8 | 78.3 / 68.4 / 101.2 |

### Session 1

Session: 4.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 3.54 | 79% | 9.4 | 1.1 / 1.3 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.91 | 21% | 38.1 | 39.0 / 39.5 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.1 / 1.3 | 4.5 / 4.7 / 5.7 | 0.6 / 0.6 / 0.7 | 1.0 | 36.6 / 39.1 / 39.5 | 0.4 / 0.4 / 0.5 | 43.2 / 45.8 / 46.9 |
| miss | 9 | 1.1 / 1.0 / 1.6 | 3.7 / 5.0 / 5.8 | 0.1 / 0.1 / 0.1 | 1.0 | 37.4 / 39.0 / 39.9 | 0.4 / 0.4 / 0.6 | 42.7 / 45.4 / 46.7 |

## nano's step trace: nano_q4gn (2 sessions, one per workload)

### Session 0

Session: 1.11 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 45 | 0.58 | 52% | 12.9 | 0.5 / 0.6 | 0 | 3.0 |
| prompt rows 1-256 | 13 | 0.53 | 48% | 41.0 | 41.0 / 42.0 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.5 / 0.7 / 15.3 | 22.3 / 13.0 / 50.7 | 6.8 / 10.0 / 13.3 | 1.0 | 41.4 / 41.3 / 45.3 | 1.3 / 1.3 / 1.7 | 75.4 / 66.4 / 96.6 |

### Session 1

Session: 4.35 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 3.42 | 79% | 9.1 | 1.1 / 1.3 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.93 | 21% | 38.8 | 39.7 / 40.4 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.2 / 1.1 / 1.5 | 4.4 / 4.7 / 5.1 | 0.6 / 0.6 / 0.7 | 1.0 | 37.4 / 39.5 / 40.4 | 0.4 / 0.3 / 0.4 | 43.9 / 46.2 / 47.2 |
| miss | 9 | 1.0 / 1.0 / 1.3 | 3.4 / 4.6 / 5.0 | 0.1 / 0.1 / 0.1 | 1.0 | 37.8 / 39.9 / 40.6 | 0.4 / 0.4 / 0.5 | 42.7 / 46.1 / 46.8 |

## nsys: GPU idle and host launches: nano_q4gn0.sqlite 
Window: steps 221-484 (264), 3515.1 ms; GPU busy 655.5 ms (18.6%), idle 2859.6 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 24104 | 6.5 |
| 20-100 us | 911 | 46.6 |
| 0.1-1 ms | 152 | 23.8 |
| 1-10 ms | 0 | 0.0 |
| >= 10 ms | 1 | 2782.7 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | collect | 1 | 2782.7 |
| prompt rows 1-256 | forward | 1102 | 62.7 |
| - | gaps < 10 us (kernel to kernel) | 23983 | 4.8 |
| decode only | spec_replay | 12 | 2.9 |
| decode only | between steps | 3 | 2.1 |
| prompt rows 1-256 | schedule | 4 | 1.6 |
| prompt rows 1-256 | in a step, no phase | 4 | 1.0 |
| prompt rows 1-256 | prepare | 5 | 0.8 |
| prompt rows 1-256 | sample | 8 | 0.5 |
| decode only | in a step, no phase | 23 | 0.3 |
| decode only | collect | 23 | 0.3 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 233 | 8.6 / 8.7 | 1.2 / 1.4 | 0.0 / 0.7 | 0 / 1 | 0 / 676 | 0 / 1 | 0.00 / 7.23 | 0.0 / 8.6 | 1.2 / 1.3 (206) |
| prompt rows 1-256 | 15 | 39.9 / 40.3 | 39.8 / 40.2 | 0.0 / 5.4 | 0 / 609 | 0 / 30 | 0 / 12 | 0.00 / 0.01 | 0.0 / 16.4 | 39.3 / 40.2 (542) |
| no launch | 16 | 8.7 / 8.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 8.35 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 6.80 | | collect: cudaEventSynchronize | 1.999 | | gemm_w4g32_kernel | 1.167 |
| spec_replay | 1.16 | |  |  | | _gemv_kernel | 0.415 |
| postprocess | 0.05 | |  |  | | gemm_w4a16_tiled_kernel | 0.376 |
| schedule | 0.02 | |  |  | | _gdn_commit_chunk_kernel | 0.117 |
|  |  | |  |  | | _gdn_verify_chunk_kernel | 0.113 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.059 |
|  |  | |  |  | | _paged_block_split_kernel | 0.054 |
|  |  | |  |  | | _dense_gemm_kernel | 0.042 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 36.74 | | launch: cudaHostAlloc | 0.003 | | gemm_w4g32_kernel | 2.187 |
| observe | 1.49 | | collect: cudaEventSynchronize | 0.003 | | gdn_rule_kernel | 0.466 |
| prepare | 0.42 | |  |  | | _gemv_kernel | 0.275 |
| schedule | 0.39 | |  |  | | index_elementwise_kernel | 0.064 |
| sample | 0.32 | |  |  | | _gdn_prefill_inputs_kernel | 0.064 |
| collect | 0.05 | |  |  | | _add_scaled_rms_norm_kernel | 0.060 |
| postprocess | 0.04 | |  |  | | indexSelectSmallIndex | 0.053 |
|  |  | |  |  | | gemm_w4a16_tiled_kernel | 0.043 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| postprocess | 53.11 | | collect: cudaEventSynchronize | 1.566 | |  |  |
| collect | 8.32 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 71 | 491.0 | 8.36 |
| cudaGraphLaunch | 68 | 45.7 | 0.88 |
| cudaLaunchKernel | 990 | 9.0 | 0.03 |
| cuLaunchKernelEx | 675 | 5.9 | 0.03 |
| cudaMemcpyAsync | 432 | 4.3 | 0.03 |
| cuLaunchKernel | 72 | 0.7 | 0.03 |
| cudaLaunchKernelExC | 78 | 0.6 | 0.03 |
| cudaStreamIsCapturing | 517 | 0.5 | 0.00 |
| cudaEventRecordWithFlags | 85 | 0.3 | 0.02 |
| cuKernelGetName | 990 | 0.2 | 0.00 |
| cudaEventQuery | 14 | 0.1 | 0.01 |
| cuKernelGetFunction | 72 | 0.1 | 0.00 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |
| cudaMemsetAsync | 1 | 0.0 | 0.02 |

## nsys: GPU idle and host launches: nano_q4gn.sqlite 
Window: steps 221-484 (264), 3403.4 ms; GPU busy 630.8 ms (18.5%), idle 2772.5 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 25421 | 6.1 |
| 20-100 us | 951 | 50.0 |
| 0.1-1 ms | 140 | 22.6 |
| 1-10 ms | 0 | 0.0 |
| >= 10 ms | 1 | 2693.9 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | collect | 1 | 2693.9 |
| prompt rows 1-256 | forward | 1107 | 63.5 |
| - | gaps < 10 us (kernel to kernel) | 25312 | 4.6 |
| decode only | spec_replay | 12 | 2.8 |
| decode only | between steps | 3 | 2.0 |
| prompt rows 1-256 | in a step, no phase | 8 | 1.5 |
| prompt rows 1-256 | schedule | 4 | 1.4 |
| prompt rows 1-256 | prepare | 6 | 1.2 |
| prompt rows 1-256 | observe | 15 | 0.9 |
| decode only | collect | 29 | 0.3 |
| prompt rows 1-256 | sample | 4 | 0.3 |
| decode only | in a step, no phase | 12 | 0.1 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 233 | 8.3 / 8.4 | 1.3 / 1.5 | 0.0 / 0.6 | 0 / 1 | 0 / 645 | 0 / 1 | 0.00 / 6.97 | 0.0 / 8.4 | 1.2 / 1.4 (213) |
| prompt rows 1-256 | 15 | 40.6 / 41.1 | 40.4 / 41.0 | 0.0 / 5.5 | 0 / 612 | 0 / 36 | 0 / 9 | 0.00 / 0.01 | 0.0 / 16.2 | 40.4 / 41.0 (556) |
| no launch | 16 | 8.4 / 8.5 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 8.07 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 6.51 | | collect: cudaEventSynchronize | 1.931 | | gemm_w4g32_kernel | 1.169 |
| spec_replay | 1.18 | |  |  | | gemm_w4a16_tiled_kernel | 0.378 |
| postprocess | 0.05 | |  |  | | _coarse_kernel | 0.320 |
| schedule | 0.02 | |  |  | | _gdn_commit_chunk_kernel | 0.117 |
|  |  | |  |  | | _gdn_verify_chunk_kernel | 0.113 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.059 |
|  |  | |  |  | | _paged_block_split_kernel | 0.054 |
|  |  | |  |  | | _dense_gemm_kernel | 0.042 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 37.57 | | collect: cudaEventSynchronize | 0.002 | | gemm_w4g32_kernel | 2.187 |
| observe | 1.55 | | launch: cudaHostAlloc | 0.002 | | gdn_rule_kernel | 0.466 |
| prepare | 0.41 | |  |  | | _coarse_kernel | 0.227 |
| schedule | 0.40 | |  |  | | _gdn_prefill_inputs_kernel | 0.064 |
| sample | 0.17 | |  |  | | index_elementwise_kernel | 0.064 |
| collect | 0.05 | |  |  | | _add_scaled_rms_norm_kernel | 0.060 |
| postprocess | 0.03 | |  |  | | indexSelectSmallIndex | 0.053 |
|  |  | |  |  | | gemm_w4a16_tiled_kernel | 0.043 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 8.04 | | collect: cudaEventSynchronize | 1.512 | |  |  |
| postprocess | 0.15 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 71 | 474.3 | 8.10 |
| cudaGraphLaunch | 68 | 44.5 | 0.99 |
| cudaLaunchKernel | 990 | 9.2 | 0.05 |
| cuLaunchKernelEx | 684 | 6.2 | 0.03 |
| cudaMemcpyAsync | 432 | 4.3 | 0.04 |
| cuLaunchKernel | 72 | 0.7 | 0.03 |
| cudaLaunchKernelExC | 78 | 0.6 | 0.02 |
| cudaStreamIsCapturing | 517 | 0.5 | 0.01 |
| cudaEventRecordWithFlags | 85 | 0.3 | 0.01 |
| cuKernelGetName | 990 | 0.3 | 0.01 |
| cudaEventQuery | 14 | 0.1 | 0.01 |
| cuKernelGetFunction | 72 | 0.1 | 0.00 |
| cudaHostAlloc | 1 | 0.0 | 0.03 |
| cudaMemsetAsync | 1 | 0.0 | 0.02 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4g | 327.9 | - | 0.06 | 2.87 | 32.6 | 2.87 | 1909 | Q16:1670 Q10:244 |
| alpaca_c1 | nano_q4g0 | 323.5 | - | 0.06 | 2.97 | 33.4 | 2.91 | 1883 | Q16:1046 Q10:843 |
| alpaca_c16 | nano_q4g | 1944.3 | - | 0.05 | 7.17 | 73.7 | 2.47 | 5038 | Q16:5 Q10:2 Q6:58 Q4:2202 Q3:2805 Q1:216 |
| alpaca_c16 | nano_q4g0 | 2003.0 | - | 0.06 | 7.09 | 73.9 | 2.51 | 4988 | Q10:6 Q6:82 Q4:2258 Q3:2682 Q1:214 |
| alpaca_c4 | nano_q4g | 963.7 | - | 0.06 | 3.72 | 58.0 | 2.66 | 1966 | Q16:17 Q10:4 Q6:366 Q4:1598 Q1:22 |
| alpaca_c4 | nano_q4g0 | 927.8 | - | 0.05 | 3.99 | 60.9 | 2.83 | 1828 | Q16:1 Q10:46 Q6:1369 Q4:425 Q1:39 |
| alpaca_c64 | nano_q4g | 3546.2 | - | 13.39 | 16.69 | 100.9 | 1.89 | 18857 | Q16:2 Q6:2 Q4:29 Q3:3903 Q2:14951 Q1:18566 |
| alpaca_c64 | nano_q4g0 | 3534.5 | - | 11.98 | 16.78 | 102.4 | 2.00 | 19410 | Q16:5 Q10:2 Q6:22 Q4:638 Q3:7647 Q2:11144 Q1:15235 |
| gsm8k_c1 | nano_q4g | 685.4 | - | 0.05 | 1.30 | 34.8 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q4g0 | 664.1 | - | 0.06 | 1.35 | 36.2 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q4g | 2904.4 | - | 0.05 | 4.80 | 84.0 | 4.72 | 3274 | Q16:31 Q10:47 Q6:3234 Q1:28 |
| gsm8k_c16 | nano_q4g0 | 2895.7 | - | 0.05 | 4.84 | 91.9 | 4.70 | 3292 | Q16:30 Q10:47 Q6:3244 Q1:25 |
| gsm8k_think_c1 | nano_q4g | 719.9 | - | 0.05 | 1.26 | 35.1 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q4g0 | 697.3 | - | 0.05 | 1.30 | 35.8 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q4g | 2938.8 | - | 0.06 | 4.64 | 88.5 | 4.73 | 3477 | Q16:58 Q10:57 Q6:3397 Q1:30 |
| gsm8k_think_c16 | nano_q4g0 | 2942.1 | - | 0.05 | 4.68 | 86.8 | 4.68 | 3511 | Q16:29 Q10:53 Q6:3465 Q1:27 |
| humaneval_c1 | nano_q4g | 1003.2 | - | 0.04 | 0.68 | 39.2 | 11.31 | 354 | Q16:375 |
| humaneval_c1 | nano_q4g0 | 975.8 | - | 0.05 | 0.71 | 39.9 | 11.31 | 354 | Q16:375 |
| humaneval_c1 | nano_q4gn | 911.2 | - | 0.06 | 0.70 | 47.8 | 11.24 | 356 | Q16:377 |
| humaneval_c1 | nano_q4gn0 | 890.0 | - | 0.06 | 0.72 | 47.2 | 11.24 | 356 | Q16:377 |
| humaneval_c16 | nano_q4g | 3084.3 | - | 0.05 | 3.68 | 178.4 | 11.15 | 1207 | Q16:1236 Q1:21 |
| humaneval_c16 | nano_q4g0 | 3115.8 | - | 0.05 | 3.91 | 161.9 | 11.10 | 1213 | Q16:1241 Q1:27 |
| humaneval_c4 | nano_q4g | 1894.4 | - | 0.05 | 1.40 | 72.2 | 10.87 | 390 | Q16:406 Q1:5 |
| humaneval_c4 | nano_q4g0 | 1846.3 | - | 0.05 | 1.48 | 72.6 | 10.86 | 392 | Q16:411 Q1:5 |
| humaneval_c64 | nano_q4g | 4580.6 | - | 0.05 | 11.29 | 252.0 | 5.50 | 6106 | Q16:51 Q10:27 Q6:6103 Q1:185 |
| humaneval_c64 | nano_q4g0 | 4618.2 | - | 0.05 | 11.17 | 227.3 | 5.52 | 6112 | Q16:63 Q10:31 Q6:6082 Q1:183 |
| long_c1 | nano_q4g | 231.1 | - | 0.06 | 3.33 | 116.7 | 2.57 | 1180 | Q16:1204 |
| long_c1 | nano_q4g0 | 225.4 | - | 0.07 | 3.43 | 116.9 | 2.57 | 1180 | Q16:1204 |
| long_c16 | nano_q4g | 749.5 | - | 0.07 | 17.84 | 251.3 | 2.11 | 3484 | Q16:7 Q6:16 Q4:87 Q3:3392 Q2:16 Q1:395 |
| long_c16 | nano_q4g0 | 753.0 | - | 0.08 | 18.27 | 234.2 | 2.12 | 3565 | Q16:5 Q10:2 Q6:14 Q4:120 Q3:3468 Q1:206 |
| warmup | nano_q4g | 510.7 | 1.10x | 0.05 | 4.58 | 60.5 | - | - | - |
| warmup | nano_q4g0 | 465.1 | - | 0.06 | 4.95 | 63.6 | - | - | - |
| warmup | nano_q4gn | 451.0 | 0.97x | 0.06 | 4.82 | 68.5 | - | - | - |
| warmup | nano_q4gn0 | 438.6 | 0.94x | 0.06 | 4.95 | 70.7 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4g0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4g0_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4g0_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4g0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4g0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4g0_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4g0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4g0_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4g0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4g0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4g0_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4g0_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4g0_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4g0_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4g0_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |
| nano_q4g_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4g_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4g_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4g_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4g_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4g_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4g_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4g_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4g_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q4g_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4g_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4g_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4g_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4g_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4g_spec | 179669 | 17360 | 9.7% | 193 | 908 | 732 | 176 / 176 |
| nano_q4gn0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 41 / 186 |
| nano_q4gn0_spec1hum | 3433 | 240 | 7.0% | 15 | 41 | 0 | 41 / 186 |
| nano_q4gn_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 41 / 176 |
| nano_q4gn_spec1hum | 3433 | 240 | 7.0% | 15 | 41 | 0 | 41 / 176 |

## What each server logged

### nano_q4g0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 101.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 47.2 s
```

### nano_q4g

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.2 s
```

### nano_q4gn0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10508 blocks (168128 tokens, 8.98 GiB); 11.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [16] tokens in 4.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [16] tokens, in 1.1 s
```

### nano_q4gn

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9940 blocks (159040 tokens, 8.49 GiB); 12.62 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [16] tokens in 4.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [16] tokens, in 1.1 s
```

