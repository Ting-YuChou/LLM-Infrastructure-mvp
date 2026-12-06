# Q7f tables: q7f-20261130-163026-colab

## Memory and startup (each server's log)

**nano_q7f** (startup 376 s)
- state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 43852 blocks (701632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)

**vllm_q7f** (startup 211 s)
- Available KV cache memory: 29.01 GiB
- GPU KV cache size: 716,312 tokens, Maximum concurrency for 20,480 tokens per request: 34.98x

## W4 c64 on one VM

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | preemptions |
|---|---|---|---|---|---|---|---|
| nano_q7f | 2,937 | 2,706 | 5,289 | 21.43 | 27.70 | 178,232 | 0 |
| vllm_q7f | 2,749 | 3,086 | 5,932 | 22.88 | 29.08 | 190,429 | 0 |
| nano ÷ vLLM | 1.068 | 0.877 | 0.892 | 0.937 | 0.953 | 0.936 | |

The same workload on other VMs, for scale:

| server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | preemptions |
|---|---|---|---|---|---|---|---|
| nano ckpt16 (Q7a) | 2,933 | 2,687 | 5,257 | 21.46 | 27.68 | 178,437 | 0 |
| vLLM (Q7a) | 2,745 | 3,107 | 5,976 | 22.91 | 29.03 | 190,690 | 0 |
| nano kv (Q7e) | 2,939 | 2,707 | 5,305 | 21.42 | 27.52 | 178,100 | 0 |

## ms a token by output position (long_positions.py)

| server | positions | 0-2048 | 2048-4096 | 4096-8192 |
|---|---|---|---|---|
| nano_q7f | exact | 17.857 | 19.710 | 24.063 |
| vllm_q7f | exact | 19.009 | 20.962 | 25.750 |
| nano ÷ vLLM | | 0.939 | 0.940 | 0.934 |

## nano's counters around W4 c64 (/stats)

| counter | during W4 c64 |
|---|---|
| checkpoints written | 64 |
| checkpoint hits | 0 |
| checkpoints evicted | 64 |
| skipped: no staging slot | 0 |
| skipped: no room | 0 |
| tokens recomputed (queried) | 0 |
| state_checkpoints_used after | 64 |
| state_checkpoints after | 442 |
| state_checkpoint_blocks after | 6336 |

## checks (nano against vLLM on the same VM; positive: nano better)

- tok/s: nano 2,937, vLLM 2,749 (+6.8%)
- TTFT p50: nano 2,706, vLLM 3,086 (+14.1%)
- TTFT p99: nano 5,289, vLLM 5,932 (+12.2%)
- TPOT p50: nano 21.43, vLLM 22.88 (+6.7%)
- ITL p99: nano 27.70, vLLM 29.08 (+5.0%)
- E2EL mean: nano 178,232, vLLM 190,429 (+6.8%)

- nano wins every metric
- preemptions: nano 0, vLLM 0

