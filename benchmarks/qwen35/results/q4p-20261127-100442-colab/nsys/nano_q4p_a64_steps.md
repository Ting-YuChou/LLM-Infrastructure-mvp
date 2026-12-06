## GPU idle and host launches: nano_q4p_a64.sqlite 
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
