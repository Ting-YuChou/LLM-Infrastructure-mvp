# Run q7e-20261130-030446-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 94 |
| download_bf16 | 0 | 98 |
| install_venv | 0 | 116 |
| nano_deps | 0 | 13 |
| tests | 0 | 279 |
| serve | 0 | 832 |
| environment | 0 | 6 |

## Tests on the GPU

```text
20 passed, 1 warning in 276.65s (0:04:36)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7e_slots | warmup | True | 363.1 | 2769.74 | 5339.49 | 118.44 | 122.86 | 86.64 | 5455.68 |
| nano_q7e_slots | w4_c64 | True | 2400.8 | 2715.69 | 5303.76 | 19.76 | 55.59 | 20.43 | 170020.01 |
| nano_q7e_slots | w2b | True | 714.2 | 256.08 | 4270.87 | 8.57 | 130.47 | 13.93 | 2187.01 |
| nano_q7e_kv | warmup | True | 366.5 | 2704.27 | 5285.78 | 119.14 | 124.17 | 87.06 | 5403.39 |
| nano_q7e_kv | w4_c64 | True | 2939.0 | 2706.85 | 5304.87 | 21.14 | 27.52 | 21.42 | 178134.74 |
| nano_q7e_kv | w2b | True | 714.9 | 215.91 | 4390.63 | 8.56 | 130.66 | 13.99 | 2189.37 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 |
|---|---|---|---|---|---|---|---|
| nano_q7e_slots_w4_c64 | 64 | 524288 | 1.00 | exact | 17.845 | 19.718 | 25.243 |
| nano_q7e_kv_w4_c64 | 64 | 524288 | 1.00 | exact | 17.843 | 19.692 | 24.046 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7e_kv_w2b | 835590 | 582656 | 69.7% | 143 | 392 | 212 | 244 / 442 |
| nano_q7e_kv_w4_c64 | 65536 | 0 | 0.0% | 0 | 64 | 64 | 64 / 442 |
| nano_q7e_kv_w4c64 | 131072 | 0 | 0.0% | 0 | 128 | 64 | 64 / 442 |
| nano_q7e_slots_w2b | 835590 | 580608 | 69.5% | 143 | 393 | 393 | 231 / 231 |
| nano_q7e_slots_w4_c64 | 65536 | 0 | 0.0% | 0 | 250 | 83 | 231 / 231 |
| nano_q7e_slots_w4c64 | 131072 | 0 | 0.0% | 0 | 314 | 83 | 231 / 231 |

## What each server logged

### nano_q7e_kv

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 43852 blocks (701632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.3 s
```

### nano_q7e_slots

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 231 state checkpoints, 11.08 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22827 blocks (365232 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

