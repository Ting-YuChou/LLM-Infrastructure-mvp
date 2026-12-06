## GPU idle and host launches: nano_q4gn.sqlite 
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
