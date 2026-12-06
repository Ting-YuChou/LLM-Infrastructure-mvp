## GPU idle and host launches: nano_q4en.sqlite 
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
