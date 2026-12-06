# Q7h tables: q7h-20261130-201409-colab

## speculative_block_launch on (blk) against off, same VM

| workload | tok/s off | tok/s on | on / off | TTFT p50 off | TTFT p50 on | on / off | TTFT p99 off | TTFT p99 on | on / off | TPOT p50 off | TPOT p50 on | on / off | ITL p99 off | ITL p99 on | on / off | E2EL mean off | E2EL mean on | on / off | accept off / on | output tokens off / on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| math_think_c1 | 986.52 | 985.42 | 0.999 | 27.31 | 27.23 | 0.997 | 30.64 | 30.79 | 1.005 | 0.99 | 0.99 | 1.001 | 9.51 | 9.50 | 0.999 | 12,126 | 12,139 | 1.001 | 8.38 / 8.38 | 47851 / 47851 |
| math_think_c16 | 2,986 | 3,058 | 1.024 | 182.09 | 182.90 | 1.004 | 205.06 | 191.23 | 0.933 | 4.49 | 4.36 | 0.971 | 49.72 | 46.68 | 0.939 | 58,374 | 59,661 | 1.022 | 7.51 / 7.29 | 415155 / 440838 |
| alpaca_c1 | 359.02 | 358.10 | 0.997 | 22.42 | 22.92 | 1.022 | 26.60 | 27.11 | 1.019 | 2.67 | 2.68 | 1.003 | 8.58 | 8.57 | 0.998 | 633.51 | 635.14 | 1.003 | 3.00 / 3.00 | 5462 / 5462 |
| alpaca_c4 | 1,062 | 1,047 | 0.985 | 39.50 | 39.63 | 1.003 | 61.21 | 50.91 | 0.832 | 3.39 | 3.50 | 1.033 | 11.34 | 22.66 | 1.999 | 774.56 | 788.61 | 1.018 | 2.64 / 2.61 | 5183 / 5206 |
| alpaca_c16 | 2,235 | 2,234 | 0.999 | 54.92 | 54.89 | 0.999 | 96.94 | 103.33 | 1.066 | 6.30 | 6.29 | 0.998 | 28.02 | 28.80 | 1.028 | 1,285 | 1,278 | 0.995 | 2.60 / 2.50 | 12825 / 12696 |
| alpaca_c64 | 3,845 | 3,799 | 0.988 | 81.24 | 81.83 | 1.007 | 272.55 | 282.75 | 1.037 | 15.28 | 15.38 | 1.007 | 34.55 | 37.02 | 1.071 | 3,269 | 3,286 | 1.005 | 1.86 / 1.80 | 54290 / 54174 |
| humaneval_c1 | 1,153 | 1,147 | 0.995 | 27.69 | 28.08 | 1.014 | 32.10 | 31.80 | 0.991 | 0.64 | 0.65 | 1.007 | 8.19 | 8.16 | 0.996 | 143.59 | 144.33 | 1.005 | 11.83 / 11.83 | 3983 / 3983 |
| humaneval_c4 | 2,118 | 2,040 | 0.963 | 54.65 | 54.09 | 0.990 | 78.15 | 79.47 | 1.017 | 1.32 | 1.35 | 1.025 | 16.93 | 18.16 | 1.073 | 318.37 | 329.25 | 1.034 | 10.93 / 11.09 | 4216 / 4216 |
| humaneval_c16 | 3,186 | 3,196 | 1.003 | 118.53 | 132.09 | 1.114 | 236.40 | 236.58 | 1.001 | 3.93 | 3.94 | 1.001 | 47.26 | 48.03 | 1.016 | 982.63 | 974.04 | 0.991 | 11.28 / 10.16 | 13304 / 13279 |
| humaneval_c64 | 4,607 | 4,603 | 0.999 | 151.76 | 186.48 | 1.229 | 221.44 | 231.59 | 1.046 | 11.51 | 11.62 | 1.010 | 96.67 | 103.97 | 1.075 | 2,580 | 2,591 | 1.004 | 5.63 / 5.58 | 33725 / 33693 |
| gsm8k_c1 | 752.60 | 749.65 | 0.996 | 23.56 | 23.91 | 1.015 | 27.88 | 28.21 | 1.012 | 1.24 | 1.25 | 1.003 | 8.07 | 8.11 | 1.005 | 316.72 | 317.96 | 1.004 | 6.66 / 6.66 | 5728 / 5728 |
| gsm8k_c16 | 3,161 | 3,246 | 1.027 | 68.10 | 64.67 | 0.950 | 165.37 | 164.14 | 0.993 | 4.45 | 4.26 | 0.957 | 27.55 | 30.35 | 1.102 | 1,142 | 1,111 | 0.973 | 4.74 / 4.67 | 15315 / 15346 |
| long_c1 | 245.41 | 244.84 | 0.998 | 117.52 | 117.69 | 1.001 | 218.77 | 218.61 | 0.999 | 3.10 | 3.11 | 1.002 | 8.48 | 8.74 | 1.031 | 511.28 | 512.49 | 1.002 | 2.69 / 2.69 | 3014 / 3014 |
| long_c16 | 760.55 | 759.67 | 0.999 | 254.20 | 278.65 | 1.096 | 1,806 | 1,869 | 1.035 | 17.93 | 17.49 | 0.975 | 130.62 | 131.67 | 1.008 | 2,504 | 2,486 | 0.993 | 2.10 / 2.09 | 7790 / 7735 |
| gsm8k_think_c1 | 803.97 | 801.66 | 0.997 | 23.20 | 23.67 | 1.020 | 24.26 | 24.37 | 1.005 | 1.11 | 1.11 | 1.004 | 8.24 | 8.23 | 0.999 | 318.03 | 318.95 | 1.003 | 7.11 / 7.11 | 6144 / 6144 |
| gsm8k_think_c16 | 3,221 | 3,207 | 0.996 | 59.38 | 68.94 | 1.161 | 163.54 | 168.49 | 1.030 | 4.28 | 4.35 | 1.017 | 27.73 | 31.15 | 1.123 | 1,201 | 1,219 | 1.016 | 4.70 / 4.74 | 16384 / 16384 |

tok/s on / off: spec workloads' geometric mean 0.996; lowest row humaneval_c4 0.963; math_think_c1 0.999, math_think_c16 1.024

## Long reasoning c16: steps rebuilt from the token times (every running request got tokens)

| running | kind | off: steps | off: ms p50 | on: steps | on: ms p50 | on − off ms | Q7c ms p50 |
|---|---|---|---|---|---|---|---|
| 16 | verify 16 | 1425 | 45.63 | 957 | 42.57 | -3.06 | 45.30 |
| 16 | 7-10 tokens | 19 | 30.98 | 21 | 31.85 | 0.87 | — |
| 16 | at most 6 | 1083 | 20.17 | 1405 | 20.12 | -0.05 | 20.00 |
| 12 | verify 16 | 70 | 42.87 | 36 | 39.94 | -2.93 | — |
| 12 | at most 6 | 16 | 22.30 | 126 | 21.75 | -0.55 | — |
| 8 | verify 16 | 515 | 27.95 | 210 | 26.12 | -1.83 | 27.70 |
| 4 | verify 16 | 339 | 16.95 | 62 | 17.42 | 0.47 | 17.20 |
| 4 | 7-10 tokens | 0 | — | 20 | 16.87 | — | — |
| 4 | at most 6 | 0 | — | 13 | 14.09 | — | — |
| 1 | verify 16 | 5 | 11.81 | 44 | 11.40 | -0.41 | 9.07 |
| 1 | 7-10 tokens | 2 | — | 67 | 10.25 | — | — |
| 1 | at most 6 | 9 | 7.69 | 203 | 8.77 | 1.08 | 8.49 |

| server | steps with 12+ running | verify 16 | ms p50 | ms p99 | tokens a row |
|---|---|---|---|---|---|
| nano_q7h_off | 2659 | 58% | 40.82 | 56.1 | 7.36 |
| nano_q7h_blk | 2573 | 40% | 22.07 | 52.1 | 6.54 |

## Long reasoning: tokens a cycle and ms a cycle by output position (cycles_by_position.py)

**math_think_c1**

| from | tokens a cycle off | on | ms a cycle off | on | ms a token off | on |
|---|---|---|---|---|---|---|
| 0 | 7.67 | 7.67 | 7.65 | 7.64 | 0.999 | 0.997 |
| 2048 | 8.46 | 8.46 | 7.76 | 7.76 | 0.917 | 0.917 |
| 4096 | 8.28 | 8.28 | 7.95 | 7.92 | 0.961 | 0.957 |
| 6144 | 8.88 | 8.85 | 8.08 | 8.02 | 0.911 | 0.906 |
| 8192 | 8.36 | 8.36 | 8.23 | 8.26 | 0.985 | 0.988 |
| 10240 | 8.52 | 8.50 | 8.36 | 8.35 | 0.982 | 0.982 |
| 12288 | 8.39 | 8.39 | 8.55 | 8.52 | 1.020 | 1.016 |
| 14336 | 9.27 | 9.27 | 8.62 | 8.67 | 0.931 | 0.935 |

**math_think_c16**

| from | tokens a cycle off | on | ms a cycle off | on | ms a token off | on |
|---|---|---|---|---|---|---|
| 0 | 6.11 | 5.79 | 29.25 | 26.99 | 4.787 | 4.658 |
| 2048 | 5.88 | 5.77 | 29.35 | 26.99 | 4.988 | 4.680 |
| 4096 | 5.96 | 5.78 | 31.64 | 27.63 | 5.311 | 4.781 |
| 6144 | 8.15 | 7.47 | 39.32 | 36.66 | 4.827 | 4.907 |
| 8192 | 9.26 | 9.15 | 38.81 | 37.82 | 4.193 | 4.135 |
| 10240 | 9.62 | 9.60 | 36.97 | 37.80 | 3.842 | 3.936 |
| 12288 | 10.48 | 10.09 | 36.10 | 33.27 | 3.443 | 3.297 |
| 14336 | 11.39 | 10.39 | 33.90 | 31.48 | 2.976 | 3.030 |

## The block attention of a speculative step under ncu 
One layer's call at each shape (sequences x block @ context) and launch (config/order: batch is the grid as it has always launched, rows is rows_first). KV MB: what the call has to read once. DRAM / KV above 1: KV read from memory again. L2 / KV: what the SMs read from the L2, about the row tiles. 
| part | layer | shape | launch | splits x row tiles | programs | KV MB | DRAM read MB | DRAM / KV | L2 to SM MB | L2 / KV | L2 hit % | split us | reduce us | KV GB/s | occupancy: theoretical / achieved % | limited by | waves | registers | local ld / st |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | verify | 16x16@7168s | model/batch | 2 x 4 | 512 | 469.8 | 1,317.7 | 2.80 | 1,883.7 | 4.01 | 38.5 | 1,117.9 | 12.2 | 416 | 12.5 / 11.9 | shared mem (2) | 2.37 | 157 | 0 / 0 |
| target | verify | 16x16@7168s | model/rows | 2 x 4 | 512 | 469.8 | 472.7 | 1.01 | 1,883.5 | 4.01 | 67.9 | 825.1 | 12.8 | 561 | 12.5 / 12.2 | shared mem (2) | 2.37 | 156 | 0 / 0 |
| target | verify | 16x16@7168s | 16:64:4:1/batch | 4 x 4 | 1024 | 469.8 | 1,580.5 | 3.36 | 1,887.9 | 4.02 | 31.8 | 1,250.1 | 18.7 | 370 | 12.5 / 12.2 | shared mem (2) | 4.74 | 157 | 0 / 0 |
| target | verify | 16x16@7168s | 16:64:4:1/rows | 4 x 4 | 1024 | 469.8 | 472.1 | 1.01 | 1,887.6 | 4.02 | 67.2 | 687.2 | 18.0 | 666 | 12.5 / 12.3 | shared mem (2) | 4.74 | 156 | 0 / 0 |
| target | verify | 16x16@8192 | model/batch | 2 x 4 | 512 | 536.9 | 998.1 | 1.86 | 2,152.2 | 4.01 | 51.1 | 912.4 | 11.8 | 581 | 12.5 / 12.0 | shared mem (2) | 2.37 | 157 | 0 / 0 |
| target | verify | 16x16@8192 | model/rows | 2 x 4 | 512 | 536.9 | 540.0 | 1.01 | 2,152.0 | 4.01 | 67.2 | 882.1 | 11.8 | 601 | 12.5 / 12.3 | shared mem (2) | 2.37 | 156 | 0 / 0 |
| target | verify | 16x16@8192 | 16:64:4:1/batch | 4 x 4 | 1024 | 536.9 | 1,054.1 | 1.96 | 2,156.4 | 4.02 | 50.7 | 859.8 | 18.0 | 612 | 12.5 / 12.2 | shared mem (2) | 4.74 | 157 | 0 / 0 |
| target | verify | 16x16@8192 | 16:64:4:1/rows | 4 x 4 | 1024 | 536.9 | 539.3 | 1.00 | 2,156.0 | 4.02 | 67.3 | 735.2 | 18.1 | 713 | 12.5 / 12.4 | shared mem (2) | 4.74 | 156 | 0 / 0 |
| target | verify | 16x6@2880s | model/batch | 2 x 2 | 256 | 188.7 | 248.2 | 1.31 | 379.2 | 2.01 | 41.0 | 248.7 | 7.0 | 738 | 12.5 / 10.8 | shared mem (2) | 1.19 | 153 | 0 / 0 |
| target | verify | 16x6@2880s | model/rows | 2 x 2 | 256 | 188.7 | 189.6 | 1.00 | 379.1 | 2.01 | 49.2 | 254.6 | 7.0 | 722 | 12.5 / 11.1 | shared mem (2) | 1.19 | 156 | 0 / 0 |
| target | verify | 16x6@2880s | 16:64:4:1/batch | 4 x 2 | 512 | 188.7 | 289.0 | 1.53 | 380.7 | 2.02 | 36.7 | 255.9 | 9.4 | 711 | 12.5 / 11.8 | shared mem (2) | 2.37 | 153 | 0 / 0 |
| target | verify | 16x6@2880s | 16:64:4:1/rows | 4 x 2 | 512 | 188.7 | 189.6 | 1.00 | 380.7 | 2.02 | 50.2 | 210.0 | 9.3 | 861 | 12.5 / 12.2 | shared mem (2) | 2.37 | 156 | 0 / 0 |
| drafter | sliding | 16x16@7168s | model/batch | 1 x 4 | 512 | 267.1 | 474.1 | 1.78 | 1,078.4 | 4.04 | 52.8 | 443.6 | - | 602 | 25.0 / 20.4 | registers (4) | 1.19 | 106 | 0 / 0 |
| drafter | sliding | 16x16@7168s | model/rows | 1 x 4 | 512 | 267.1 | 271.1 | 1.02 | 1,078.3 | 4.04 | 67.1 | 396.9 | - | 673 | 25.0 / 21.9 | registers (4) | 1.19 | 106 | 0 / 0 |
| drafter | sliding | 16x16@7168s | 64:64:4/batch | 1 x 1 | 128 | 267.1 | 271.1 | 1.02 | 271.2 | 1.02 | 23.9 | 306.7 | - | 871 | 12.5 / 7.5 | registers (2) | 0.59 | 255 | 0 / 0 |
| drafter | sliding | 16x16@7168s | 64:64:4/rows | 1 x 1 | 128 | 267.1 | 271.1 | 1.02 | 271.2 | 1.02 | 24.0 | 305.9 | - | 873 | 12.5 / 7.4 | registers (2) | 0.59 | 255 | 1,024 / 1,024 |
| drafter | full | 16x16@7168s | model/batch | 1 x 4 | 512 | 469.8 | 886.4 | 1.89 | 1,882.0 | 4.01 | 52.1 | 847.2 | - | 555 | 25.0 / 20.1 | registers (4) | 1.19 | 108 | 0 / 0 |
| drafter | full | 16x16@7168s | model/rows | 1 x 4 | 512 | 469.8 | 472.8 | 1.01 | 1,881.8 | 4.01 | 67.0 | 755.8 | - | 622 | 25.0 / 20.1 | registers (4) | 1.19 | 108 | 0 / 0 |
| drafter | full | 16x16@7168s | 64:64:4/batch | 1 x 1 | 128 | 469.8 | 471.9 | 1.00 | 472.1 | 1.00 | 24.3 | 652.6 | - | 720 | 12.5 / 7.2 | registers (2) | 0.59 | 255 | 0 / 0 |
| drafter | full | 16x16@7168s | 64:64:4/rows | 1 x 1 | 128 | 469.8 | 471.9 | 1.00 | 472.1 | 1.00 | 24.4 | 673.4 | - | 698 | 12.5 / 6.9 | registers (2) | 0.59 | 180 | 0 / 0 |

Warp stalls of the split kernel: cycles a warp waits per instruction issued, the six largest.

| part | layer | shape | launch | stalls |
|---|---|---|---|---|
| target | verify | 16x16@7168s | model/batch | long_scoreboard 5.20, wait 2.11, selected 1.00, short_scoreboard 0.60, barrier 0.23, dispatch_stall 0.18 |
| target | verify | 16x16@7168s | model/rows | wait 2.14, long_scoreboard 1.69, selected 1.00, short_scoreboard 0.83, barrier 0.24, math_pipe_throttle 0.19 |
| target | verify | 16x16@7168s | 16:64:4:1/batch | long_scoreboard 7.58, wait 2.09, selected 1.00, short_scoreboard 0.57, barrier 0.23, dispatch_stall 0.18 |
| target | verify | 16x16@7168s | 16:64:4:1/rows | wait 2.13, long_scoreboard 1.61, selected 1.00, short_scoreboard 0.76, barrier 0.24, dispatch_stall 0.19 |
| target | verify | 16x16@8192 | model/batch | long_scoreboard 2.25, wait 2.13, selected 1.00, short_scoreboard 0.67, barrier 0.23, dispatch_stall 0.18 |
| target | verify | 16x16@8192 | model/rows | wait 2.14, long_scoreboard 1.69, selected 1.00, short_scoreboard 0.81, barrier 0.24, math_pipe_throttle 0.18 |
| target | verify | 16x16@8192 | 16:64:4:1/batch | long_scoreboard 2.96, wait 2.11, selected 1.00, short_scoreboard 0.67, barrier 0.23, dispatch_stall 0.18 |
| target | verify | 16x16@8192 | 16:64:4:1/rows | wait 2.13, long_scoreboard 1.64, selected 1.00, short_scoreboard 0.76, barrier 0.24, dispatch_stall 0.18 |
| target | verify | 16x6@2880s | model/batch | long_scoreboard 3.88, wait 2.10, selected 1.00, short_scoreboard 0.50, barrier 0.20, dispatch_stall 0.18 |
| target | verify | 16x6@2880s | model/rows | long_scoreboard 2.71, wait 2.09, selected 1.00, short_scoreboard 0.61, barrier 0.23, dispatch_stall 0.19 |
| target | verify | 16x6@2880s | 16:64:4:1/batch | long_scoreboard 5.94, wait 2.08, selected 1.00, short_scoreboard 0.49, barrier 0.21, dispatch_stall 0.19 |
| target | verify | 16x6@2880s | 16:64:4:1/rows | long_scoreboard 2.85, wait 2.08, selected 1.00, short_scoreboard 0.80, barrier 0.25, dispatch_stall 0.19 |
| drafter | sliding | 16x16@7168s | model/batch | long_scoreboard 3.44, wait 1.90, selected 1.00, short_scoreboard 0.97, barrier 0.51, not_selected 0.47 |
| drafter | sliding | 16x16@7168s | model/rows | long_scoreboard 2.21, wait 1.87, short_scoreboard 1.01, selected 1.00, not_selected 0.56, math_pipe_throttle 0.49 |
| drafter | sliding | 16x16@7168s | 64:64:4/batch | wait 1.54, long_scoreboard 1.29, selected 1.00, short_scoreboard 0.40, barrier 0.25, dispatch_stall 0.12 |
| drafter | sliding | 16x16@7168s | 64:64:4/rows | wait 1.56, long_scoreboard 1.32, selected 1.00, short_scoreboard 0.29, barrier 0.25, dispatch_stall 0.10 |
| drafter | full | 16x16@7168s | model/batch | long_scoreboard 4.50, wait 2.04, selected 1.00, short_scoreboard 1.00, barrier 0.55, not_selected 0.39 |
| drafter | full | 16x16@7168s | model/rows | long_scoreboard 2.60, wait 2.11, short_scoreboard 1.04, selected 1.00, barrier 0.50, not_selected 0.46 |
| drafter | full | 16x16@7168s | 64:64:4/batch | wait 1.58, long_scoreboard 1.16, selected 1.00, short_scoreboard 0.35, barrier 0.27, dispatch_stall 0.12 |
| drafter | full | 16x16@7168s | 64:64:4/rows | wait 1.74, long_scoreboard 1.18, selected 1.00, short_scoreboard 0.85, barrier 0.26, dispatch_stall 0.10 |

