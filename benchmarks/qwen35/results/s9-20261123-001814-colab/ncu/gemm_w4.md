## The 4-bit products under ncu 
2048 rows; one launch of each path (gemm_w4g32: as many as the rows take). 
| # | path | kernel | us | tensor pipe % | issue % | IPC | LSU pipe % | L1/shared % | DRAM % | achieved occupancy % | registers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | gate_up: gemm_w4g32 | gemm_w4g32 | 503.7 | 69.2 | 41.0 | 1.64 | 12.8 | 30.1 | 12.0 | 12.5 | 239 |
| 1 | gate_up: gemm_w4g32 | gemm_w4g32 | 503.1 | 69.3 | 41.1 | 1.64 | 12.8 | 30.1 | 12.0 | 12.5 | 239 |
| 2 | gate_up: gemm_w4g32 | gemm_w4g32 | 504.6 | 69.3 | 41.0 | 1.64 | 12.8 | 30.1 | 12.0 | 12.5 | 239 |
| 3 | gate_up: gemm_w4g32 | gemm_w4g32 | 504.7 | 69.3 | 41.0 | 1.64 | 12.8 | 30.1 | 12.0 | 12.5 | 239 |
| 4 | gate_up: large, 2 ahead | large | 1,824.7 | 75.9 | 30.8 | 1.23 | 18.4 | 50.1 | 8.7 | 12.5 | 254 |
| 5 | gate_up: large, 1 ahead | large | 1,802.7 | 76.7 | 31.1 | 1.24 | 18.6 | 50.6 | 8.8 | 12.5 | 254 |
| 6 | gate_up: dequantize | dequantize | 201.9 | 0.0 | 23.8 | 0.94 | 8.9 | 21.9 | 76.6 | 92.9 | 32 |
| 7 | gate_up: cublas | other | 1,515.4 | 92.3 | 20.9 | 0.83 | 17.6 | 49.2 | 24.2 | 12.5 | 238 |
| 8 | down: gemm_w4g32 | gemm_w4g32 | 256.2 | 69.1 | 40.3 | 1.61 | 11.7 | 27.8 | 15.5 | 12.5 | 239 |
| 9 | down: gemm_w4g32 | gemm_w4g32 | 256.1 | 69.0 | 40.3 | 1.61 | 11.7 | 27.8 | 15.4 | 12.5 | 239 |
| 10 | down: gemm_w4g32 | gemm_w4g32 | 256.0 | 69.0 | 40.3 | 1.61 | 11.7 | 27.8 | 15.6 | 12.5 | 239 |
| 11 | down: gemm_w4g32 | gemm_w4g32 | 255.9 | 69.0 | 40.3 | 1.61 | 11.7 | 27.8 | 15.5 | 12.5 | 239 |
| 12 | down: large, 2 ahead | large | 245.8 | 72.1 | 29.9 | 1.20 | 17.7 | 48.7 | 15.3 | 12.5 | 254 |
| 13 | down: large, 2 ahead | large | 245.9 | 72.2 | 30.0 | 1.20 | 17.7 | 48.7 | 15.3 | 12.5 | 254 |
| 14 | down: large, 2 ahead | large | 245.8 | 72.1 | 30.0 | 1.20 | 17.7 | 48.7 | 15.5 | 12.5 | 254 |
| 15 | down: large, 2 ahead | large | 245.9 | 72.1 | 29.9 | 1.20 | 17.7 | 48.7 | 15.3 | 12.5 | 254 |
| 16 | down: large, 1 ahead | large | 245.5 | 72.2 | 30.0 | 1.20 | 17.7 | 48.6 | 15.7 | 12.4 | 254 |
| 17 | down: large, 1 ahead | large | 244.7 | 72.0 | 30.0 | 1.19 | 17.7 | 48.5 | 15.7 | 12.4 | 254 |
| 18 | down: large, 1 ahead | large | 244.5 | 72.4 | 30.0 | 1.20 | 17.7 | 48.7 | 15.8 | 12.5 | 254 |
| 19 | down: large, 1 ahead | large | 243.8 | 72.3 | 30.1 | 1.20 | 17.7 | 48.6 | 15.7 | 12.5 | 254 |
| 20 | down: large, x unlimited | large | 1,073.8 | 65.8 | 26.7 | 1.07 | 15.9 | 42.6 | 78.6 | 12.4 | 254 |
| 21 | down: dequantize | dequantize | 94.0 | 0.0 | 26.3 | 1.04 | 9.8 | 24.2 | 76.4 | 90.2 | 32 |
| 22 | down: cublas | other | 764.7 | 92.1 | 20.5 | 0.82 | 17.2 | 48.4 | 25.4 | 12.5 | 238 |

Shared memory: wavefronts per request (1.00: no bank conflict; ldmatrix x4 takes 4) and the conflicts ncu counts.

| # | path | ld requests | ld wavefronts | per request | ld conflicts | st requests | st wavefronts | per request | st conflicts | ldmatrix requests |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | gate_up: gemm_w4g32 | - | 17,981,702 | - | 559,893 | - | 886,028 | - | 315 | 3,149,056 |
| 1 | gate_up: gemm_w4g32 | - | 17,980,568 | - | 559,461 | - | 885,987 | - | 234 | 3,149,056 |
| 2 | gate_up: gemm_w4g32 | - | 17,981,394 | - | 559,632 | - | 886,076 | - | 305 | 3,149,056 |
| 3 | gate_up: gemm_w4g32 | - | 17,980,527 | - | 560,195 | - | 886,066 | - | 376 | 3,149,056 |
| 4 | gate_up: large, 2 ahead | - | 107,136,328 | - | 143,243 | - | 12,832,310 | - | 284,213 | 12,586,240 |
| 5 | gate_up: large, 1 ahead | - | 107,054,248 | - | 64,102 | - | 12,635,095 | - | 39,218 | 12,586,240 |
| 6 | gate_up: dequantize | - | 1,748,983 | - | 156,196 | - | 1,611,657 | - | 37,157 | 0 |
| 8 | down: gemm_w4g32 | - | 8,611,350 | - | 103,782 | - | 229,787 | - | 95 | 1,576,192 |
| 9 | down: gemm_w4g32 | - | 8,611,253 | - | 104,175 | - | 229,813 | - | 90 | 1,576,192 |
| 10 | down: gemm_w4g32 | - | 8,611,520 | - | 103,934 | - | 229,787 | - | 86 | 1,576,192 |
| 11 | down: gemm_w4g32 | - | 8,611,597 | - | 104,053 | - | 229,772 | - | 105 | 1,576,192 |
| 12 | down: large, 2 ahead | - | 13,406,080 | - | 0 | - | 1,702,723 | - | 116,663 | 1,576,320 |
| 13 | down: large, 2 ahead | - | 13,406,104 | - | 0 | - | 1,702,745 | - | 118,796 | 1,576,320 |
| 14 | down: large, 2 ahead | - | 13,406,096 | - | 0 | - | 1,709,979 | - | 122,526 | 1,576,320 |
| 15 | down: large, 2 ahead | - | 13,406,088 | - | 0 | - | 1,709,875 | - | 132,030 | 1,576,320 |
| 16 | down: large, 1 ahead | - | 13,406,136 | - | 0 | - | 1,607,682 | - | 20,127 | 1,576,320 |
| 17 | down: large, 1 ahead | - | 13,406,104 | - | 0 | - | 1,609,380 | - | 22,755 | 1,576,320 |
| 18 | down: large, 1 ahead | - | 13,406,128 | - | 0 | - | 1,609,119 | - | 24,017 | 1,576,320 |
| 19 | down: large, 1 ahead | - | 13,406,112 | - | 0 | - | 1,609,540 | - | 23,917 | 1,576,320 |
| 20 | down: large, x unlimited | - | 53,527,165 | - | 16,397 | - | 6,902,984 | - | 544,608 | 6,294,784 |
| 21 | down: dequantize | - | 873,581 | - | 77,508 | - | 806,470 | - | 19,311 | 0 |

Warp stalls: cycles a warp waits per instruction issued, the six largest (WarpStateStats); then the share of sampled program counters by stall reason, the six largest (SourceCounters).

| # | path | per issued instruction | sampled |
|---|---|---|---|
| 0 | gate_up: gemm_w4g32 | wait 1.58, math_pipe_throttle 1.26, selected 1.00, not_selected 0.40, barrier 0.22, dispatch_stall 0.17 | wait 21%, math_pipe_throttle 17%, wait_not_issued 17%, math_pipe_throttle_not_issued 14%, selected 13%, not_selected 5% |
| 1 | gate_up: gemm_w4g32 | wait 1.57, math_pipe_throttle 1.26, selected 1.00, not_selected 0.40, barrier 0.22, dispatch_stall 0.17 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, selected 13%, math_pipe_throttle_not_issued 13%, not_selected 5% |
| 2 | gate_up: gemm_w4g32 | wait 1.58, math_pipe_throttle 1.26, selected 1.00, not_selected 0.40, barrier 0.22, dispatch_stall 0.17 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, math_pipe_throttle_not_issued 13%, selected 13%, not_selected 5% |
| 3 | gate_up: gemm_w4g32 | wait 1.58, math_pipe_throttle 1.26, selected 1.00, not_selected 0.40, barrier 0.22, dispatch_stall 0.17 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, selected 14%, math_pipe_throttle_not_issued 13%, not_selected 5% |
| 4 | gate_up: large, 2 ahead | wait 1.95, math_pipe_throttle 1.90, selected 1.00, barrier 0.47, not_selected 0.40, lg_throttle 0.33 | wait 18%, math_pipe_throttle 17%, wait_not_issued 17%, math_pipe_throttle_not_issued 14%, selected 9%, barrier 4% |
| 5 | gate_up: large, 1 ahead | wait 1.95, math_pipe_throttle 1.87, selected 1.00, barrier 0.49, not_selected 0.38, lg_throttle 0.32 | wait 18%, wait_not_issued 17%, math_pipe_throttle 17%, math_pipe_throttle_not_issued 14%, selected 9%, barrier 5% |
| 6 | gate_up: dequantize | mio_throttle 28.11, long_scoreboard 13.55, barrier 6.00, not_selected 3.77, drain 3.62, math_pipe_throttle 2.08 | mio_throttle 25%, mio_throttle_not_issued 22%, long_scoreboard 11%, long_scoreboard_not_issued 9%, barrier 6%, barrier_not_issued 5% |
| 7 | gate_up: cublas | wait 3.76, math_pipe_throttle 3.47, selected 1.00, barrier 0.60, not_selected 0.50, long_scoreboard 0.06 | wait 22%, wait_not_issued 22%, math_pipe_throttle 20%, math_pipe_throttle_not_issued 19%, selected 6%, barrier 4% |
| 8 | down: gemm_w4g32 | wait 1.59, math_pipe_throttle 1.31, selected 1.00, not_selected 0.41, barrier 0.25, dispatch_stall 0.16 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, math_pipe_throttle_not_issued 13%, selected 13%, not_selected 5% |
| 9 | down: gemm_w4g32 | wait 1.59, math_pipe_throttle 1.32, selected 1.00, not_selected 0.41, barrier 0.25, dispatch_stall 0.16 | wait 21%, math_pipe_throttle 17%, wait_not_issued 17%, math_pipe_throttle_not_issued 13%, selected 13%, not_selected 5% |
| 10 | down: gemm_w4g32 | wait 1.59, math_pipe_throttle 1.32, selected 1.00, not_selected 0.41, barrier 0.25, dispatch_stall 0.16 | wait 20%, wait_not_issued 17%, math_pipe_throttle 17%, math_pipe_throttle_not_issued 13%, selected 13%, not_selected 5% |
| 11 | down: gemm_w4g32 | wait 1.59, math_pipe_throttle 1.31, selected 1.00, not_selected 0.41, barrier 0.25, dispatch_stall 0.16 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, math_pipe_throttle_not_issued 13%, selected 13%, not_selected 5% |
| 12 | down: large, 2 ahead | wait 1.93, math_pipe_throttle 1.86, selected 1.00, barrier 0.55, long_scoreboard 0.46, not_selected 0.39 | wait 17%, math_pipe_throttle 17%, wait_not_issued 16%, math_pipe_throttle_not_issued 13%, selected 9%, barrier 5% |
| 13 | down: large, 2 ahead | wait 1.93, math_pipe_throttle 1.86, selected 1.00, barrier 0.54, long_scoreboard 0.46, not_selected 0.39 | wait 17%, wait_not_issued 16%, math_pipe_throttle 16%, math_pipe_throttle_not_issued 13%, selected 9%, barrier 5% |
| 14 | down: large, 2 ahead | wait 1.93, math_pipe_throttle 1.86, selected 1.00, barrier 0.54, long_scoreboard 0.46, not_selected 0.39 | wait 17%, math_pipe_throttle 17%, wait_not_issued 17%, math_pipe_throttle_not_issued 13%, selected 8%, barrier 5% |
| 15 | down: large, 2 ahead | wait 1.93, math_pipe_throttle 1.86, selected 1.00, barrier 0.54, long_scoreboard 0.46, not_selected 0.39 | wait 17%, wait_not_issued 17%, math_pipe_throttle 16%, math_pipe_throttle_not_issued 13%, selected 9%, barrier 5% |
| 16 | down: large, 1 ahead | wait 1.94, math_pipe_throttle 1.83, selected 1.00, barrier 0.56, long_scoreboard 0.49, not_selected 0.38 | wait 17%, wait_not_issued 17%, math_pipe_throttle 16%, math_pipe_throttle_not_issued 13%, selected 9%, barrier 5% |
| 17 | down: large, 1 ahead | wait 1.94, math_pipe_throttle 1.83, selected 1.00, barrier 0.55, long_scoreboard 0.51, not_selected 0.38 | wait 17%, wait_not_issued 17%, math_pipe_throttle 16%, math_pipe_throttle_not_issued 13%, selected 9%, barrier 5% |
| 18 | down: large, 1 ahead | wait 1.94, math_pipe_throttle 1.83, selected 1.00, barrier 0.56, long_scoreboard 0.49, not_selected 0.38 | wait 17%, wait_not_issued 17%, math_pipe_throttle 16%, math_pipe_throttle_not_issued 13%, selected 9%, barrier 5% |
| 19 | down: large, 1 ahead | wait 1.94, math_pipe_throttle 1.83, selected 1.00, barrier 0.56, long_scoreboard 0.52, not_selected 0.38 | wait 17%, math_pipe_throttle 16%, wait_not_issued 16%, math_pipe_throttle_not_issued 13%, selected 9%, barrier 5% |
| 20 | down: large, x unlimited | wait 1.95, math_pipe_throttle 1.89, long_scoreboard 1.30, selected 1.00, not_selected 0.39, barrier 0.37 | wait 15%, math_pipe_throttle 15%, wait_not_issued 14%, math_pipe_throttle_not_issued 12%, long_scoreboard 11%, long_scoreboard_not_issued 10% |
| 21 | down: dequantize | mio_throttle 23.29, long_scoreboard 11.93, barrier 5.05, not_selected 3.79, drain 3.08, math_pipe_throttle 2.22 | mio_throttle 24%, mio_throttle_not_issued 21%, long_scoreboard 11%, long_scoreboard_not_issued 9%, barrier 5%, drain 5% |
| 22 | down: cublas | wait 3.79, math_pipe_throttle 3.52, selected 1.00, barrier 0.64, not_selected 0.50, long_scoreboard 0.09 | wait 22%, wait_not_issued 21%, math_pipe_throttle 20%, math_pipe_throttle_not_issued 18%, selected 6%, barrier 4% |
