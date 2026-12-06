## GPU idle and host launches: nano_q4p_h64.sqlite 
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
