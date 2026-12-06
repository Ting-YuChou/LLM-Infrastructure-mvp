## GPU idle and host launches: nano_q4p_l16.sqlite 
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
