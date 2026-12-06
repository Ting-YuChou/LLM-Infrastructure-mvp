## GPU idle and host launches: nano_q4p_h16.sqlite 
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
