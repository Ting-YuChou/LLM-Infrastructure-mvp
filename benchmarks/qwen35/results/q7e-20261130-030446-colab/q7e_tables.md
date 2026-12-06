# Q7e tables: q7e-20261130-030446-colab

## Memory at startup (each server's log)

**nano_q7e_slots**
- state pool: 64 slots, 3.12 GiB; 231 state checkpoints, 11.08 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 22827 blocks (365232 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)

**nano_q7e_kv**
- state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 43852 blocks (701632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)

## W4 c64 (64 prompts of 1,024 random tokens, 8,192 out)

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | output tokens |
|---|---|---|---|---|---|---|---|
| nano_q7e_slots | 2,401 | 2,716 | 5,304 | 20.43 | 55.59 | 183,068 | 524288 |
| nano_q7e_kv | 2,939 | 2,707 | 5,305 | 21.42 | 27.52 | 178,100 | 524288 |
| kv / slots | 1.224 | 0.997 | 1.000 | 1.049 | 0.495 | 0.973 | |
| nano ckpt16 (Q7a) | 2,934 | 2,687 | 5,257 | 21.46 | 27.68 | 178,400 | |
| vLLM (Q7a) | 2,745 | 3,107 | 5,976 | 22.91 | 29.03 | 190,700 | |

| server | preemptions | prefix hit tokens | tokens recomputed (queried) | checkpoints written | checkpoint hits | checkpoints evicted | checkpoint blocks after | checkpoints after (most) |
|---|---|---|---|---|---|---|---|---|
| nano_q7e_slots | 25 | 0 | 347863 | 250 | 0 | 83 | 0 | 231 (231) |
| nano_q7e_kv | 0 | 0 | 0 | 64 | 0 | 64 | 6336 | 64 (442) |

## W4 c64: ms a token by output position (long_positions.py)

| server | 0-2048 | 2048-4096 | 4096-8192 |
|---|---|---|---|
| nano_q7e_slots | 17.845 | 19.718 | 25.243 |
| nano_q7e_kv | 17.843 | 19.692 | 24.046 |

## W2b (48 prefixes of 4,096 + 256 own, 128 out, c16)

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | output tokens |
|---|---|---|---|---|---|---|---|
| nano_q7e_slots | 714.19 | 256.08 | 4,271 | 13.93 | 130.47 | 2,861 | 24576 |
| nano_q7e_kv | 714.88 | 215.91 | 4,391 | 13.99 | 130.66 | 2,854 | 24576 |
| kv / slots | 1.001 | 0.843 | 1.028 | 1.004 | 1.001 | 0.998 | |

| server | preemptions | prefix hit tokens | tokens recomputed (queried) | checkpoints written | checkpoint hits | checkpoints evicted | checkpoint blocks after | checkpoints after (most) |
|---|---|---|---|---|---|---|---|---|
| nano_q7e_slots | 0 | 580608 | 0 | 393 | 143 | 393 | 0 | 231 (231) |
| nano_q7e_kv | 0 | 582656 | 0 | 392 | 143 | 212 | 24156 | 244 (442) |

## GPU tests (tests/gpu/test_nano_vllm_qwen35_prefix_gpu.py)

`20 passed, 1 warning in 276.65s (0:04:36)`

## checks

- W4 c64, kv preemptions: 0 (wanted 0); slots: 25
- W4 c64, kv tok/s 2,939 and ITL p99 27.52 against Q7a's ckpt16 2,934 and 27.68 (another VM)
- W2b tok/s: slots 714.19, kv 714.88 (+0.1% for kv)
- W2b TTFT p50: slots 256.08, kv 215.91 (+18.6% for kv)
- W2b TTFT p99: slots 4,271, kv 4,391 (-2.7% for kv)
- W2b TPOT p50: slots 13.93, kv 13.99 (-0.4% for kv)
- W2b ITL p99: slots 130.47, kv 130.66 (-0.1% for kv)
- W2b E2EL mean: slots 2,861, kv 2,854 (+0.2% for kv)
- W2b checkpoint hits: slots 143, kv 143

