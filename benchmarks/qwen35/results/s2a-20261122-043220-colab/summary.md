# Run s2a-20261122-043220-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 87 |
| download_bf16 | 0 | 94 |
| install_venv | 0 | 125 |
| nano_deps | 0 | 13 |
| tests | 1 | 263 |
| smoke | 1 | 301 |
| environment | 0 | 4 |

## Tests on the GPU

```text
2 failed, 219 passed in 261.33s (0:04:21)
```

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| smoke_vllm_bf16 | Qwen3.5-9B | 1 | 64/32 | 13.70 | 13.75 | 73 | engine_step |
| smoke_vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 64/32 | 6.36 | 6.39 | 157 | engine_step |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| smoke_nano | smoke | True | 129.0 | 40.68 | 96.99 | 6.12 | 6.76 | 6.11 | 230.20 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| smoke_nano_smoke | 512 | 0 | 0.0% | 0 | 4 | 0 | 4 / 238 |

## What each server logged

### smoke_nano

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 238 state checkpoints, 11.42 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23474 blocks (375584 tokens, 11.46 GiB); 8.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

