# Q5c tables: q5c-20261205-023322-colab

## Memory and startup (each server's log)

**nano_q5c** (startup 366 s)
- Triton compiles after the warm-up: 0
- state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 43852 blocks (701632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)

**nano_q5c_int8** (startup 46 s)
- Triton compiles after the warm-up: 0
- state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 86352 blocks (1381632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)

**nano_q5c_df_int8** (startup 411 s)
- Triton compiles after the warm-up: 0
- state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 26233 blocks (419728 tokens, 16.11 GiB); 12.64 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)

**nano_q5c_df** (startup 120 s)
- Triton compiles after the warm-up: 0
- state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 18855 blocks (301680 tokens, 16.11 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)

**vllm_q5c_int8pth** (startup 215 s)
- Using TRITON_ATTN attention backend out of potential backends: ['TRITON_ATTN'].
- Available KV cache memory: 29.01 GiB
- GPU KV cache size: 1,254,195 tokens, Maximum concurrency for 20,480 tokens per request: 61.24x

## W4 without a drafter: bf16 KV against int8 (1,024-token prompts, --ignore-eos, greedy)

**w4_c16** (time model: tok/s +13-17%)

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | output tokens | preemptions |
|---|---|---|---|---|---|---|---|---|
| nano_q5c | 1,533 | 806.79 | 1,356 | 10.39 | 13.32 | 170,989 | 262144 | 0 |
| nano_q5c_int8 | 1,804 | 779.83 | 1,328 | 8.82 | 10.39 | 145,258 | 262144 | 0 |
| int8 / bf16 | 1.177 | 0.967 | 0.979 | 0.849 | 0.780 | 0.850 | | |

**w4_c64** (time model: tok/s +19-20%)

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | output tokens | preemptions |
|---|---|---|---|---|---|---|---|---|
| nano_q5c | 2,939 | 2,707 | 5,335 | 21.42 | 27.26 | 178,087 | 524288 | 0 |
| nano_q5c_int8 | 3,491 | 2,718 | 5,328 | 17.98 | 21.30 | 149,954 | 524288 | 0 |
| int8 / bf16 | 1.188 | 1.004 | 0.999 | 0.839 | 0.782 | 0.842 | | |

## W4: ms a token by output position (long_positions.py)

**w4_c16**

| server | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|
| nano_q5c | 8.017 | 8.512 | 9.622 | 11.831 |
| nano_q5c_int8 | 7.677 | 7.830 | 8.406 | 9.557 |
| int8 / bf16 | 0.958 | 0.920 | 0.874 | 0.808 |

**w4_c64**

| server | 0-2048 | 2048-4096 | 4096-8192 |
|---|---|---|---|
| nano_q5c | 17.854 | 19.686 | 24.040 |
| nano_q5c_int8 | 16.459 | 16.918 | 19.250 |
| int8 / bf16 | 0.922 | 0.859 | 0.801 |

## W2b (48 prefixes of 4,096 + 256 own, 128 out, c16)

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | output tokens | preemptions |
|---|---|---|---|---|---|---|---|---|
| nano_q5c | 714.39 | 282.42 | 4,432 | 13.70 | 130.61 | 2,861 | 24576 | 0 |
| nano_q5c_int8 | 737.24 | 234.44 | 4,682 | 13.26 | 129.33 | 2,772 | 24576 | 0 |
| int8 / bf16 | 1.032 | 0.830 | 1.056 | 0.968 | 0.990 | 0.969 | | |

| server | preemptions | prefix hit tokens | tokens recomputed (queried) | checkpoints written | checkpoint hits | checkpoints evicted | checkpoint blocks after | checkpoints after (most) |
|---|---|---|---|---|---|---|---|---|
| nano_q5c | 0 | 582656 | 0 | 392 | 143 | 212 | 24156 | 244 (442) |
| nano_q5c_int8 | 0 | 581632 | 0 | 392 | 143 | 290 | 48068 | 244 (438) |

## Long reasoning at c16 with the drafter (math_think_c16: MATH-500 level 5, thinking on, greedy, up to 16,384 tokens)

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | output tokens | preemptions |
|---|---|---|---|---|---|---|---|---|
| nano_q5c_df | 3,067 | 157.56 | 194.50 | 4.40 | 44.97 | 56,693 | 426689 | — |
| nano_q5c_df_int8 | 3,493 | 163.41 | 195.30 | 3.94 | 42.64 | 48,491 | 398077 | — |
| int8 / bf16 | 1.139 | 1.037 | 1.004 | 0.896 | 0.948 | 0.855 | | |

accept length: bf16 7.12, int8 6.71

## Long reasoning: tokens a cycle and ms a cycle by output position (cycles_by_position.py)

**math_think_c16**

| from | tokens a cycle bf16 | int8 | ms a cycle bf16 | int8 | ms a token bf16 | int8 |
|---|---|---|---|---|---|---|
| 0 | 5.64 | 5.48 | 25.59 | 23.01 | 4.533 | 4.196 |
| 2048 | 5.69 | 5.38 | 26.88 | 23.19 | 4.727 | 4.308 |
| 4096 | 5.73 | 5.73 | 27.16 | 24.51 | 4.737 | 4.277 |
| 6144 | 6.83 | 6.10 | 32.61 | 25.05 | 4.775 | 4.104 |
| 8192 | 9.18 | 7.08 | 36.49 | 26.32 | 3.975 | 3.718 |
| 10240 | 9.82 | 9.62 | 35.80 | 32.48 | 3.645 | 3.375 |
| 12288 | 10.24 | 10.59 | 33.69 | 33.30 | 3.289 | 3.145 |
| 14336 | 10.53 | 11.79 | 31.36 | 31.38 | 2.980 | 2.662 |

## T2 against vLLM: W4 c64

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | preemptions |
|---|---|---|---|---|---|---|---|
| nano bf16 (this VM) | 2,939 | 2,707 | 5,335 | 21.42 | 27.26 | 178,087 | 0 |
| nano int8 (this VM) | 3,491 | 2,718 | 5,328 | 17.98 | 21.30 | 149,954 | 0 |
| vLLM int8_per_token_head (this VM) | 2,200 | 3,200 | 6,320 | 28.64 | 39.27 | 237,723 | 0 |
| nano bf16 (Q7f's VM) | 2,937 | 2,706 | 5,289 | 21.43 | 27.70 | 178,232 | 0 |
| vLLM bf16 (Q7f's VM) | 2,749 | 3,086 | 5,932 | 22.88 | 29.08 | 190,429 | 0 |

- VM anchor: nano bf16 here / on Q7f's VM = 1.001.
- vLLM int8 / vLLM bf16 (Q7f's VM): 0.800; scaled by the anchor: 0.800
- nano int8 / vLLM int8 (this VM): 1.586
- nano int8 / nano bf16 (this VM): 1.188

## Checks (positive: int8 better)

- w4_c16: tok/s +17.7%, TTFT p50 +3.5%, TTFT p99 +2.1%, TPOT p50 +17.8%, ITL p99 +28.2%, E2EL mean +17.7%
- w4_c64: tok/s +18.8%, TTFT p50 -0.4%, TTFT p99 +0.1%, TPOT p50 +19.1%, ITL p99 +27.9%, E2EL mean +18.8%
- w2b: tok/s +3.2%, TTFT p50 +20.5%, TTFT p99 -5.3%, TPOT p50 +3.3%, ITL p99 +1.0%, E2EL mean +3.2%
- math_think_c16: tok/s +13.9%, TTFT p50 -3.6%, TTFT p99 -0.4%, TPOT p50 +11.6%, ITL p99 +5.5%, E2EL mean +16.9%
- W4 c64, nano int8 against vLLM int8 (positive: nano better): tok/s +58.6%, TTFT p50 +17.8%, TTFT p99 +18.6%, TPOT p50 +59.3%, ITL p99 +84.3%, E2EL mean +58.5%

