## GPU idle and host launches: nano_q4gn0.sqlite 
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
