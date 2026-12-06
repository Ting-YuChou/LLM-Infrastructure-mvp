## GPU idle and host launches: nano_q4p_a16.sqlite 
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
