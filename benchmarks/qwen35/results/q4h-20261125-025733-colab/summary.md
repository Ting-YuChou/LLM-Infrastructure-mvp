# Run q4h-20261125-025733-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 75 |
| install_venv | 0 | 99 |
| download_w4a | 0 | 111 |
| download_bf16 | 0 | 112 |
| nano_deps | 0 | 14 |
| tests | 0 | 317 |
| head2 | 0 | 545 |
| serve | 0 | 946 |
| environment | 0 | 4 |

## Tests on the GPU

```text
20 passed in 314.70s (0:05:14)
```

## Two-stage lm_head against the bf16 head (K5's gate, kernels/two_stage_head.py)

| split | positions | load check | argmax differs | candidate bits differ | candidates p50 | p90 | p99 | p99.9 | max | past capacity | GB more |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 1048576 | ok | 0 | 0 | 4 | 16 | 42 | 103 | 392 | 24 (capacity 256) | 1.035 |

The heads alone on real inputs (ms, a CUDA graph replay; sampled: one row samples, the full head):

| rows | bf16 | two-stage | two-stage, a row sampled |
|---|---|---|---|
| 1 | 1.487 | 0.785 | 1.384 |
| 16 | 1.424 | 0.810 | 1.442 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4h0 | warmup | True | 459.0 | 62.70 | 175.04 | 0.05 | 53.66 | 4.80 | 227.21 |
| nano_q4h0 | alpaca_c1 | True | 321.3 | 34.37 | 39.29 | 0.06 | 8.88 | 2.95 | 766.29 |
| nano_q4h0 | humaneval_c1 | True | 969.6 | 40.24 | 43.04 | 0.06 | 8.71 | 0.71 | 149.59 |
| nano_q4h0 | gsm8k_c1 | True | 664.2 | 36.06 | 42.89 | 0.05 | 8.67 | 1.35 | 362.53 |
| nano_q4h0 | long_c1 | True | 225.2 | 117.58 | 218.70 | 0.06 | 9.01 | 3.44 | 548.18 |
| nano_q4h0 | gsm8k_think_c1 | True | 695.8 | 36.15 | 39.25 | 0.06 | 8.73 | 1.30 | 367.76 |
| nano_q4h | warmup | True | 507.0 | 61.18 | 110.67 | 0.10 | 49.50 | 4.40 | 205.27 |
| nano_q4h | alpaca_c1 | True | 347.2 | 32.47 | 37.00 | 0.07 | 8.16 | 2.74 | 712.96 |
| nano_q4h | humaneval_c1 | True | 1035.2 | 39.12 | 40.14 | 0.05 | 8.32 | 0.66 | 141.06 |
| nano_q4h | gsm8k_c1 | True | 713.7 | 34.47 | 38.79 | 0.05 | 8.12 | 1.25 | 337.37 |
| nano_q4h | long_c1 | True | 238.6 | 116.24 | 216.18 | 0.07 | 8.43 | 3.19 | 516.63 |
| nano_q4h | gsm8k_think_c1 | True | 748.5 | 34.25 | 35.67 | 0.05 | 8.16 | 1.21 | 342.15 |
| nano_q4hn0 | warmup | True | 449.0 | 69.87 | 98.77 | 0.06 | 54.24 | 4.89 | 225.22 |
| nano_q4hn0 | humaneval_c1 | True | 895.1 | 46.42 | 47.66 | 0.06 | 8.99 | 0.72 | 164.11 |
| nano_q4hn | warmup | True | 449.1 | 69.20 | 100.06 | 0.06 | 55.24 | 4.89 | 228.72 |
| nano_q4hn | humaneval_c1 | True | 933.3 | 47.25 | 53.12 | 0.05 | 8.48 | 0.67 | 157.49 |

## nano's step trace: nano_q4hn0 (2 sessions, one per workload)

### Session 0

Session: 1.12 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 45 | 0.59 | 52% | 13.0 | 0.5 / 0.6 | 0 | 3.0 |
| prompt rows 1-256 | 13 | 0.53 | 48% | 41.0 | 40.5 / 43.7 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.4 / 0.6 / 14.7 | 22.4 / 13.7 / 50.0 | 6.9 / 10.0 / 13.4 | 1.0 | 41.5 / 41.1 / 46.0 | 1.4 / 1.4 / 2.3 | 75.5 / 68.2 / 94.0 |

### Session 1

Session: 4.43 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 3.52 | 80% | 9.3 | 1.1 / 1.1 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.90 | 20% | 37.6 | 38.2 / 39.0 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.0 / 1.0 / 1.2 | 4.9 / 5.4 / 5.9 | 0.6 / 0.6 / 0.7 | 1.0 | 36.4 / 38.3 / 39.1 | 0.3 / 0.3 / 0.3 | 43.2 / 45.0 / 46.1 |
| miss | 9 | 1.0 / 1.0 / 1.2 | 3.7 / 4.9 / 6.0 | 0.1 / 0.1 / 0.1 | 1.0 | 36.7 / 38.3 / 39.2 | 0.3 / 0.3 / 0.4 | 41.8 / 44.0 / 45.8 |

## nano's step trace: nano_q4hn (2 sessions, one per workload)

### Session 0

Session: 1.12 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 45 | 0.57 | 51% | 12.7 | 0.5 / 0.6 | 0 | 3.0 |
| prompt rows 1-256 | 13 | 0.55 | 49% | 42.0 | 41.6 / 44.7 | 421 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.3 / 0.6 / 14.1 | 22.2 / 11.2 / 49.7 | 6.7 / 10.0 / 13.3 | 1.0 | 42.4 / 41.9 / 45.6 | 1.1 / 1.1 / 1.5 | 75.7 / 67.7 / 95.7 |

### Session 1

Session: 4.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 377 | 3.30 | 78% | 8.7 | 1.1 / 1.2 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.95 | 22% | 39.5 | 39.8 / 40.7 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.0 / 1.0 / 1.3 | 4.3 / 4.6 / 5.2 | 0.6 / 0.6 / 0.7 | 1.0 | 38.2 / 40.3 / 40.8 | 0.3 / 0.3 / 0.4 | 44.4 / 46.0 / 47.5 |
| miss | 9 | 1.1 / 1.0 / 1.6 | 3.5 / 4.8 / 5.2 | 0.1 / 0.1 / 0.1 | 1.0 | 38.6 / 39.6 / 41.9 | 0.3 / 0.3 / 0.5 | 43.5 / 45.6 / 47.1 |

## nsys: GPU idle and host launches: nano_q4hn0.sqlite 
Window: steps 221-484 (264), 3600.8 ms; GPU busy 655.5 ms (18.2%), idle 2945.2 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 24108 | 6.2 |
| 20-100 us | 946 | 47.7 |
| 0.1-1 ms | 125 | 19.4 |
| 1-10 ms | 0 | 0.0 |
| >= 10 ms | 1 | 2872.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | collect | 2 | 2872.0 |
| prompt rows 1-256 | forward | 1109 | 61.0 |
| - | gaps < 10 us (kernel to kernel) | 24001 | 4.8 |
| decode only | spec_replay | 12 | 2.2 |
| decode only | between steps | 3 | 1.6 |
| prompt rows 1-256 | schedule | 4 | 1.5 |
| prompt rows 1-256 | prepare | 5 | 0.7 |
| prompt rows 1-256 | postprocess | 1 | 0.5 |
| prompt rows 1-256 | in a step, no phase | 3 | 0.4 |
| decode only | in a step, no phase | 26 | 0.3 |
| decode only | collect | 10 | 0.1 |
| prompt rows 1-256 | sample | 4 | 0.1 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 233 | 8.6 / 8.7 | 1.2 / 1.2 | 0.0 / 0.6 | 0 / 1 | 0 / 596 | 0 / 1 | 0.00 / 7.33 | 0.0 / 8.6 | 1.2 / 1.2 (193) |
| prompt rows 1-256 | 15 | 39.1 / 39.9 | 38.9 / 39.7 | 0.0 / 5.4 | 0 / 609 | 0 / 28 | 0 / 6 | 0.00 / 0.01 | 0.0 / 16.4 | 38.8 / 39.7 (534) |
| no launch | 16 | 8.7 / 8.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 8.35 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 6.88 | | collect: cudaEventSynchronize | 2.040 | | gemm_w4g32_kernel | 1.168 |
| spec_replay | 1.07 | |  |  | | _gemv_kernel | 0.415 |
| postprocess | 0.04 | |  |  | | gemm_w4a16_tiled_kernel | 0.376 |
| schedule | 0.02 | |  |  | | _gdn_commit_chunk_kernel | 0.117 |
|  |  | |  |  | | _gdn_verify_chunk_kernel | 0.113 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.059 |
|  |  | |  |  | | _paged_block_split_kernel | 0.054 |
|  |  | |  |  | | _dense_gemm_kernel | 0.042 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 36.39 | | launch: cudaHostAlloc | 0.003 | | gemm_w4g32_kernel | 2.181 |
| observe | 1.43 | | collect: cudaEventSynchronize | 0.002 | | gdn_rule_kernel | 0.465 |
| prepare | 0.40 | |  |  | | _gemv_kernel | 0.275 |
| schedule | 0.36 | |  |  | | index_elementwise_kernel | 0.064 |
| sample | 0.26 | |  |  | | _gdn_prefill_inputs_kernel | 0.064 |
| collect | 0.04 | |  |  | | _add_scaled_rms_norm_kernel | 0.060 |
| postprocess | 0.03 | |  |  | | indexSelectSmallIndex | 0.053 |
|  |  | |  |  | | gemm_w4a16_tiled_kernel | 0.043 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| postprocess | 59.22 | | collect: cudaEventSynchronize | 1.568 | |  |  |
| collect | 8.33 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 71 | 500.4 | 8.38 |
| cudaGraphLaunch | 68 | 40.2 | 0.68 |
| cudaLaunchKernel | 990 | 8.9 | 0.03 |
| cuLaunchKernelEx | 675 | 5.8 | 0.03 |
| cudaMemcpyAsync | 432 | 4.1 | 0.04 |
| cuLaunchKernel | 72 | 0.7 | 0.03 |
| cudaLaunchKernelExC | 78 | 0.6 | 0.03 |
| cudaStreamIsCapturing | 517 | 0.5 | 0.00 |
| cudaEventRecordWithFlags | 85 | 0.3 | 0.00 |
| cuKernelGetName | 990 | 0.2 | 0.00 |
| cudaEventQuery | 14 | 0.1 | 0.01 |
| cuKernelGetFunction | 72 | 0.1 | 0.00 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |
| cudaMemsetAsync | 1 | 0.0 | 0.02 |

## nsys: GPU idle and host launches: nano_q4hn.sqlite 
Window: steps 221-478 (258), 3375.7 ms; GPU busy 604.4 ms (17.9%), idle 2771.3 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 25180 | 6.6 |
| 20-100 us | 935 | 48.9 |
| 0.1-1 ms | 181 | 26.3 |
| 1-10 ms | 0 | 0.0 |
| >= 10 ms | 1 | 2689.5 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | collect | 1 | 2689.5 |
| prompt rows 1-256 | forward | 1115 | 65.8 |
| - | gaps < 10 us (kernel to kernel) | 25074 | 5.2 |
| decode only | spec_replay | 12 | 2.5 |
| prompt rows 1-256 | observe | 27 | 1.9 |
| decode only | between steps | 3 | 1.8 |
| prompt rows 1-256 | in a step, no phase | 7 | 1.8 |
| prompt rows 1-256 | prepare | 6 | 1.2 |
| prompt rows 1-256 | between steps | 1 | 0.5 |
| prompt rows 1-256 | sample | 6 | 0.4 |
| decode only | in a step, no phase | 31 | 0.4 |
| prompt rows 1-256 | schedule | 2 | 0.3 |
| decode only | collect | 11 | 0.1 |
| nothing (window end) | in a step, no phase | 1 | 0.0 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 228 | 8.0 / 8.1 | 1.2 / 1.3 | 0.0 / 0.6 | 0 / 1 | 0 / 625 | 0 / 1 | 0.00 / 6.68 | 0.0 / 8.0 | 1.2 / 1.3 (195) |
| prompt rows 1-256 | 15 | 41.1 / 46.8 | 41.0 / 46.6 | 0.0 / 5.7 | 0 / 613 | 0 / 29 | 0 / 8 | 0.00 / 0.01 | 0.0 / 15.7 | 40.3 / 46.6 (1438) |
| no launch | 15 | 8.0 / 8.1 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 7.74 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 6.29 | | collect: cudaEventSynchronize | 1.898 | | gemm_w4g32_kernel | 1.194 |
| spec_replay | 1.12 | |  |  | | gemm_w4a16_tiled_kernel | 0.387 |
| postprocess | 0.04 | |  |  | | _coarse_kernel | 0.226 |
| schedule | 0.02 | |  |  | | _gdn_commit_chunk_kernel | 0.119 |
|  |  | |  |  | | _gdn_verify_chunk_kernel | 0.115 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.061 |
|  |  | |  |  | | _paged_block_split_kernel | 0.055 |
|  |  | |  |  | | _dense_gemm_kernel | 0.043 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| observe | 59.65 | | launch: cudaHostAlloc | 0.003 | | gemm_w4g32_kernel | 2.182 |
| forward | 38.25 | | collect: cudaEventSynchronize | 0.002 | | gdn_rule_kernel | 0.465 |
| prepare | 0.41 | |  |  | | _coarse_kernel | 0.144 |
| schedule | 0.37 | |  |  | | _gdn_prefill_inputs_kernel | 0.064 |
| sample | 0.15 | |  |  | | index_elementwise_kernel | 0.064 |
| collect | 0.04 | |  |  | | _add_scaled_rms_norm_kernel | 0.060 |
| postprocess | 0.03 | |  |  | | indexSelectSmallIndex | 0.053 |
|  |  | |  |  | | gemm_w4a16_tiled_kernel | 0.043 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 7.71 | | collect: cudaEventSynchronize | 1.549 | |  |  |
| postprocess | 0.15 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 71 | 455.9 | 7.77 |
| cudaGraphLaunch | 68 | 42.2 | 0.78 |
| cudaLaunchKernel | 990 | 9.4 | 0.03 |
| cuLaunchKernelEx | 687 | 6.3 | 0.03 |
| cudaMemcpyAsync | 432 | 4.4 | 0.04 |
| cuLaunchKernel | 72 | 0.7 | 0.02 |
| cudaLaunchKernelExC | 78 | 0.6 | 0.02 |
| cudaStreamIsCapturing | 517 | 0.6 | 0.01 |
| cudaEventRecordWithFlags | 85 | 0.3 | 0.01 |
| cuKernelGetName | 990 | 0.2 | 0.02 |
| cudaEventQuery | 14 | 0.1 | 0.01 |
| cuKernelGetFunction | 72 | 0.1 | 0.00 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |
| cudaMemsetAsync | 1 | 0.0 | 0.02 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4h | 347.2 | - | 0.07 | 2.74 | 32.5 | 2.90 | 1892 | Q16:983 Q10:915 |
| alpaca_c1 | nano_q4h0 | 321.3 | - | 0.06 | 2.95 | 34.4 | 2.90 | 1893 | Q16:1063 Q10:836 |
| gsm8k_c1 | nano_q4h | 713.7 | - | 0.05 | 1.25 | 34.5 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q4h0 | 664.2 | - | 0.05 | 1.35 | 36.1 | 6.49 | 893 | Q16:900 |
| gsm8k_think_c1 | nano_q4h | 748.5 | - | 0.05 | 1.21 | 34.2 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q4h0 | 695.8 | - | 0.06 | 1.30 | 36.1 | 6.79 | 920 | Q16:920 |
| humaneval_c1 | nano_q4h | 1035.2 | - | 0.05 | 0.66 | 39.1 | 11.28 | 355 | Q16:373 Q10:3 |
| humaneval_c1 | nano_q4h0 | 969.6 | - | 0.06 | 0.71 | 40.2 | 11.28 | 355 | Q16:373 Q10:3 |
| humaneval_c1 | nano_q4hn | 933.3 | - | 0.05 | 0.67 | 47.2 | 11.24 | 356 | Q16:377 |
| humaneval_c1 | nano_q4hn0 | 895.1 | - | 0.06 | 0.72 | 46.4 | 11.24 | 356 | Q16:377 |
| long_c1 | nano_q4h | 238.6 | - | 0.07 | 3.19 | 116.2 | 2.58 | 1177 | Q16:1201 Q1:4 |
| long_c1 | nano_q4h0 | 225.2 | - | 0.06 | 3.44 | 117.6 | 2.57 | 1180 | Q16:1204 |
| warmup | nano_q4h | 507.0 | 1.10x | 0.10 | 4.40 | 61.2 | - | - | - |
| warmup | nano_q4h0 | 459.0 | - | 0.05 | 4.80 | 62.7 | - | - | - |
| warmup | nano_q4hn | 449.1 | 0.98x | 0.06 | 4.89 | 69.2 | - | - | - |
| warmup | nano_q4hn0 | 449.0 | 0.98x | 0.06 | 4.89 | 69.9 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4h0_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4h0_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 0 | 89 / 186 |
| nano_q4h0_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 0 | 163 / 186 |
| nano_q4h0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 65 / 186 |
| nano_q4h0_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 0 | 139 / 186 |
| nano_q4h0_spec1 | 40747 | 528 | 1.3% | 33 | 163 | 0 | 163 / 186 |
| nano_q4h_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4h_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 0 | 89 / 176 |
| nano_q4h_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 0 | 163 / 176 |
| nano_q4h_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 65 / 176 |
| nano_q4h_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 0 | 139 / 176 |
| nano_q4h_spec1 | 40747 | 528 | 1.3% | 33 | 163 | 0 | 163 / 176 |
| nano_q4hn0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 41 / 186 |
| nano_q4hn0_spec1hum | 3433 | 240 | 7.0% | 15 | 41 | 0 | 41 / 186 |
| nano_q4hn_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 41 / 176 |
| nano_q4hn_spec1hum | 3433 | 240 | 7.0% | 15 | 41 | 0 | 41 / 176 |

## What each server logged

### nano_q4h0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 101.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 47.1 s
```

### nano_q4h

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.2 s
```

### nano_q4hn0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10508 blocks (168128 tokens, 8.98 GiB); 11.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [16] tokens in 4.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [16] tokens, in 1.1 s
```

### nano_q4hn

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9940 blocks (159040 tokens, 8.49 GiB); 12.62 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [16] tokens in 4.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [16] tokens, in 1.1 s
```

