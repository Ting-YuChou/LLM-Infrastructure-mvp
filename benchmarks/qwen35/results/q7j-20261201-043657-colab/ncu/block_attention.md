## The block attention of a speculative step under ncu 
One layer's call at each shape (sequences x block @ context) and launch (config/order: batch is the grid as it has always launched, rows is rows_first). KV MB: what the call has to read once. DRAM / KV above 1: KV read from memory again. L2 / KV: what the SMs read from the L2, about the row tiles. 
| part | layer | shape | launch | splits x row tiles | programs | KV MB | DRAM read MB | DRAM / KV | L2 to SM MB | L2 / KV | L2 hit % | split us | reduce us | KV GB/s | occupancy: theoretical / achieved % | limited by | waves | registers | local ld / st |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | verify | 16x16@7168s | tuned/batch | 4 x 4 | 1024 | 469.8 | 1,581.6 | 3.37 | 1,887.9 | 4.02 | 31.8 | 1,248.4 | 17.7 | 371 | 12.5 / 12.2 | shared mem (2) | 4.74 | 158 | 0 / 0 |
| target | verify | 16x16@7168s | tuned/rows | 4 x 4 | 1024 | 469.8 | 472.2 | 1.01 | 1,887.6 | 4.02 | 68.4 | 698.4 | 17.5 | 656 | 12.5 / 12.4 | shared mem (2) | 4.74 | 154 | 0 / 0 |
| target | verify | 16x16@7168s | 16:32:4:1+e/batch | 4 x 4 | 1024 | 469.8 | 1,474.7 | 3.14 | 1,887.9 | 4.02 | 34.6 | 1,164.4 | 17.4 | 397 | 18.8 / 17.9 | registers (3) | 3.16 | 140 | 0 / 0 |
| target | verify | 16x16@7168s | 16:32:4:1+e/rows | 4 x 4 | 1024 | 469.8 | 472.7 | 1.01 | 1,887.7 | 4.02 | 67.2 | 647.5 | 17.3 | 707 | 18.8 / 17.3 | registers (3) | 3.16 | 140 | 0 / 0 |
| target | verify | 16x16@7168s | 32:32:4:1+e/batch | 4 x 2 | 512 | 469.8 | 776.3 | 1.65 | 948.2 | 2.02 | 34.0 | 714.2 | 17.4 | 642 | 12.5 / 11.9 | registers (2) | 2.37 | 180 | 0 / 0 |
| target | verify | 16x16@7168s | 32:32:4:1+e/rows | 4 x 2 | 512 | 469.8 | 472.2 | 1.01 | 947.6 | 2.02 | 49.9 | 631.0 | 17.2 | 725 | 12.5 / 12.3 | registers (2) | 2.37 | 180 | 0 / 0 |
| drafter | sliding | 16x16@7168s | tuned/batch | 1 x 1 | 128 | 267.1 | 271.1 | 1.02 | 271.2 | 1.02 | 23.9 | 305.7 | - | 874 | 12.5 / 7.6 | registers (2) | 0.59 | 255 | 0 / 0 |
| drafter | sliding | 16x16@7168s | tuned/rows | 1 x 1 | 128 | 267.1 | 271.1 | 1.02 | 271.2 | 1.02 | 24.0 | 305.8 | - | 873 | 12.5 / 7.5 | registers (2) | 0.59 | 255 | 1,024 / 1,024 |
| drafter | sliding | 16x16@7168s | 64:64:4:1+e/batch | 2 x 1 | 256 | 267.1 | 271.8 | 1.02 | 273.3 | 1.02 | 25.9 | 312.6 | 10.4 | 827 | 12.5 / 11.4 | registers (2) | 1.19 | 255 | 0 / 0 |
| drafter | sliding | 16x16@7168s | 64:64:4:1+e/rows | 2 x 1 | 256 | 267.1 | 271.2 | 1.02 | 273.1 | 1.02 | 26.1 | 310.5 | 10.5 | 832 | 12.5 / 11.6 | registers (2) | 1.19 | 255 | 1,024 / 1,024 |
| drafter | sliding | 16x16@7168s | 64:64:4:0+e/batch | 4 x 1 | 512 | 267.1 | 274.8 | 1.03 | 277.5 | 1.04 | 28.4 | 258.8 | 17.7 | 966 | 12.5 / 11.6 | registers (2) | 2.37 | 255 | 0 / 0 |
| drafter | sliding | 16x16@7168s | 64:64:4:0+e/rows | 4 x 1 | 512 | 267.1 | 271.3 | 1.02 | 275.9 | 1.03 | 28.8 | 268.7 | 17.7 | 932 | 12.5 / 11.6 | registers (2) | 2.37 | 255 | 2,048 / 2,048 |
| drafter | full | 16x16@7168s | tuned/batch | 1 x 1 | 128 | 469.8 | 471.9 | 1.00 | 472.1 | 1.00 | 24.3 | 654.2 | - | 718 | 12.5 / 7.2 | registers (2) | 0.59 | 255 | 0 / 0 |
| drafter | full | 16x16@7168s | tuned/rows | 1 x 1 | 128 | 469.8 | 471.9 | 1.00 | 472.1 | 1.00 | 24.4 | 674.2 | - | 697 | 12.5 / 6.9 | registers (2) | 0.59 | 180 | 0 / 0 |
| drafter | full | 16x16@7168s | 64:64:4:1+e/batch | 2 x 1 | 256 | 469.8 | 472.6 | 1.01 | 474.2 | 1.01 | 25.4 | 525.4 | 10.2 | 877 | 12.5 / 10.8 | registers (2) | 1.19 | 180 | 0 / 0 |
| drafter | full | 16x16@7168s | 64:64:4:1+e/rows | 2 x 1 | 256 | 469.8 | 471.9 | 1.00 | 473.9 | 1.01 | 25.6 | 558.6 | 10.9 | 825 | 12.5 / 11.1 | registers (2) | 1.19 | 182 | 0 / 0 |
| drafter | full | 16x16@7168s | 64:64:4:0+e/batch | 4 x 1 | 512 | 469.8 | 477.1 | 1.02 | 478.4 | 1.02 | 26.7 | 451.8 | 17.6 | 1,001 | 12.5 / 11.8 | registers (2) | 2.37 | 180 | 0 / 0 |
| drafter | full | 16x16@7168s | 64:64:4:0+e/rows | 4 x 1 | 512 | 469.8 | 471.9 | 1.00 | 476.6 | 1.01 | 27.1 | 458.7 | 17.9 | 986 | 12.5 / 12.0 | registers (2) | 2.37 | 182 | 0 / 0 |

Warp stalls of the split kernel: cycles a warp waits per instruction issued, the six largest.

| part | layer | shape | launch | stalls |
|---|---|---|---|---|
| target | verify | 16x16@7168s | tuned/batch | long_scoreboard 7.77, wait 1.99, selected 1.00, short_scoreboard 0.57, barrier 0.22, dispatch_stall 0.18 |
| target | verify | 16x16@7168s | tuned/rows | wait 1.98, long_scoreboard 1.78, selected 1.00, short_scoreboard 0.80, barrier 0.23, dispatch_stall 0.19 |
| target | verify | 16x16@7168s | 16:32:4:1+e/batch | long_scoreboard 9.50, wait 1.92, selected 1.00, short_scoreboard 0.89, barrier 0.40, not_selected 0.25 |
| target | verify | 16x16@7168s | 16:32:4:1+e/rows | wait 2.02, long_scoreboard 1.73, short_scoreboard 1.01, selected 1.00, barrier 0.41, not_selected 0.36 |
| target | verify | 16x16@7168s | 32:32:4:1+e/batch | long_scoreboard 3.50, wait 1.90, short_scoreboard 1.10, selected 1.00, barrier 0.34, dispatch_stall 0.19 |
| target | verify | 16x16@7168s | 32:32:4:1+e/rows | wait 1.93, long_scoreboard 1.52, short_scoreboard 1.43, selected 1.00, barrier 0.34, math_pipe_throttle 0.22 |
| drafter | sliding | 16x16@7168s | tuned/batch | wait 1.54, long_scoreboard 1.27, selected 1.00, short_scoreboard 0.40, barrier 0.25, dispatch_stall 0.12 |
| drafter | sliding | 16x16@7168s | tuned/rows | wait 1.57, long_scoreboard 1.36, selected 1.00, short_scoreboard 0.30, barrier 0.24, dispatch_stall 0.10 |
| drafter | sliding | 16x16@7168s | 64:64:4:1+e/batch | long_scoreboard 2.13, wait 1.61, selected 1.00, barrier 0.27, short_scoreboard 0.25, math_pipe_throttle 0.23 |
| drafter | sliding | 16x16@7168s | 64:64:4:1+e/rows | long_scoreboard 2.18, wait 1.63, selected 1.00, barrier 0.27, short_scoreboard 0.26, mio_throttle 0.23 |
| drafter | sliding | 16x16@7168s | 64:64:4:0+e/batch | long_scoreboard 2.42, wait 1.60, selected 1.00, barrier 0.28, short_scoreboard 0.26, mio_throttle 0.22 |
| drafter | sliding | 16x16@7168s | 64:64:4:0+e/rows | long_scoreboard 2.54, wait 1.61, selected 1.00, barrier 0.28, short_scoreboard 0.27, mio_throttle 0.23 |
| drafter | full | 16x16@7168s | tuned/batch | wait 1.58, long_scoreboard 1.16, selected 1.00, short_scoreboard 0.35, barrier 0.27, dispatch_stall 0.12 |
| drafter | full | 16x16@7168s | tuned/rows | wait 1.75, long_scoreboard 1.18, selected 1.00, short_scoreboard 0.85, barrier 0.25, dispatch_stall 0.10 |
| drafter | full | 16x16@7168s | 64:64:4:1+e/batch | long_scoreboard 2.42, wait 1.70, selected 1.00, short_scoreboard 0.53, barrier 0.31, math_pipe_throttle 0.18 |
| drafter | full | 16x16@7168s | 64:64:4:1+e/rows | long_scoreboard 2.36, wait 1.72, selected 1.00, short_scoreboard 0.53, barrier 0.29, math_pipe_throttle 0.20 |
| drafter | full | 16x16@7168s | 64:64:4:0+e/batch | long_scoreboard 2.83, wait 1.70, selected 1.00, short_scoreboard 0.54, barrier 0.33, math_pipe_throttle 0.20 |
| drafter | full | 16x16@7168s | 64:64:4:0+e/rows | long_scoreboard 2.69, wait 1.72, selected 1.00, short_scoreboard 0.55, barrier 0.31, math_pipe_throttle 0.22 |
