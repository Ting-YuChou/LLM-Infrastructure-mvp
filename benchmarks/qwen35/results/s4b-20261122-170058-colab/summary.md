# Run s4b-20261122-170058-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| tests | 1 | 245 |
| prefill | 0 | 113 |
| serve | 0 | 789 |
| environment | 0 | 4 |

## Tests on the GPU

```text
1 failed, 238 passed in 242.89s (0:04:02)
```

## Prefill (engine steps, one output token a prompt)

| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |
|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 0.105 | 9749 | 1 | 53733 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 0.105 | 9746 | 1 | 52549 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | kernel 8:1 | 0.414 | 10514 | 3 | 53733 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | kernel 8:1 | 0.388 | 11215 | 1 | 52549 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | kernel 8:1 | 1.664 | 10463 | 9 | 53398 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | kernel 8:1 | 1.475 | 11801 | 3 | 52015 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1.418 | 11553 | 8 | 52217 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 1.193 | 13734 | 2 | 50833 |

The same rows' timed pass (every stage between synchronizes), exclusive ms:

| label | prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass | of the GEMMs: dequantizing | of the attention: its kernel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 88 | 5 | 24 | 4 | 4 | 8 | 5 | 4 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 88 | 4 | 24 | 4 | 4 | 8 | 5 | 4 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | kernel 8:1 | 303 | 16 | 99 | 11 | 28 | 25 | 18 | 13 | 39 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | kernel 8:1 | 259 | 10 | 96 | 4 | 21 | 13 | 11 | 8 | 19 | 18 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | kernel 8:1 | 1187 | 54 | 402 | 34 | 105 | 79 | 60 | 47 | 173 | 82 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | kernel 8:1 | 976 | 38 | 357 | 12 | 82 | 45 | 40 | 28 | 58 | 69 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1102 | 49 | 277 | 30 | 45 | 71 | 55 | 43 | 153 | 25 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 905 | 35 | 185 | 8 | 29 | 37 | 36 | 25 | 39 | 18 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | warmup | True | 502.9 | 691.76 | 1574.84 | 8.04 | 183.43 | 21.43 | 2002.83 |
| nano_w4a | w1_c1 | True | 159.3 | 33.58 | 47.11 | 6.15 | 6.71 | 6.16 | 1603.01 |
| nano_w4a | w1_c4 | True | 584.4 | 71.44 | 83.97 | 6.55 | 7.29 | 6.57 | 1744.91 |
| nano_w4a | w1_c16 | True | 1384.0 | 465.11 | 1426.55 | 8.07 | 45.96 | 8.36 | 2600.85 |
| nano_w4a | w1_c64 | True | 1909.4 | 750.37 | 5749.76 | 15.49 | 189.15 | 34.87 | 9617.63 |
| nano_w4a | w1u_c1 | True | 142.1 | 116.15 | 138.81 | 6.15 | 6.45 | 6.15 | 897.92 |
| nano_w4a | w1u_c16 | True | 805.3 | 552.22 | 1567.64 | 8.05 | 183.10 | 15.00 | 2521.64 |
| nano_w4a | w2b | True | 578.2 | 173.78 | 5261.41 | 9.19 | 200.55 | 19.90 | 2779.33 |
| nano_w4a_mbt4096 | w1_c64 | True | 1782.3 | 987.43 | 5629.02 | 15.48 | 327.25 | 31.40 | 9054.20 |
| nano_w4a_mbt4096 | w1u_c1 | True | 142.1 | 115.98 | 137.12 | 6.15 | 6.49 | 6.15 | 897.24 |
| nano_w4a_mbt4096 | w1u_c16 | True | 861.2 | 817.72 | 1373.22 | 8.05 | 250.33 | 12.42 | 2375.43 |
| nano_w4a_mbt4096 | w2b | True | 600.2 | 360.53 | 4895.40 | 9.18 | 368.83 | 18.54 | 2660.52 |
| nano_w4a_mbt8192 | w1_c64 | True | 1854.6 | 1813.35 | 4944.92 | 15.49 | 599.51 | 27.30 | 8789.91 |
| nano_w4a_mbt8192 | w1u_c1 | True | 142.1 | 116.20 | 139.57 | 6.15 | 6.53 | 6.15 | 897.56 |
| nano_w4a_mbt8192 | w1u_c16 | True | 884.9 | 970.12 | 1276.81 | 8.05 | 56.25 | 10.58 | 2329.61 |
| nano_w4a_mbt8192 | w2b | True | 606.6 | 584.52 | 5258.54 | 9.18 | 428.55 | 15.83 | 2855.98 |
| vllm_w4a | w1u_c1 | True | 134.0 | 131.12 | 146.48 | 6.47 | 6.68 | 6.46 | 951.97 |
| vllm_w4a | w1u_c16 | True | 807.8 | 675.19 | 1519.85 | 8.50 | 139.14 | 14.47 | 2514.60 |
| vllm_w4a | w2b | True | 639.4 | 267.83 | 4895.41 | 9.63 | 156.29 | 15.56 | 2516.47 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_mbt4096_w1c64 | 262144 | 0 | 0.0% | 0 | 256 | 17 | 239 / 239 |
| nano_w4a_mbt4096_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 239 / 239 |
| nano_w4a_mbt4096_w2b | 835590 | 563184 | 67.4% | 138 | 409 | 409 | 239 / 239 |
| nano_w4a_mbt8192_w1c64 | 262144 | 0 | 0.0% | 0 | 256 | 22 | 234 / 234 |
| nano_w4a_mbt8192_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 234 / 234 |
| nano_w4a_mbt8192_w2b | 835590 | 554992 | 66.4% | 136 | 413 | 413 | 234 / 234 |
| nano_w4a_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_w2b | 835590 | 567280 | 67.9% | 139 | 409 | 409 | 241 / 241 |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mbt4096

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 239 state checkpoints, 11.47 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23515 blocks (376240 tokens, 11.48 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.56 GiB for 4096 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mbt8192

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 234 state checkpoints, 11.23 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23056 blocks (368896 tokens, 11.26 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.03 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=11310) INFO 11-23 01:17:43 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=11310) INFO 11-23 01:17:46 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=11310) INFO 11-23 01:17:47 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=11310) INFO 11-23 01:17:47 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=11458) INFO 11-23 01:18:03 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=11458) INFO 11-23 01:18:06 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=11458) INFO 11-23 01:18:06 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=11458) INFO 11-23 01:18:06 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=11458) INFO 11-23 01:18:06 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=11458) INFO 11-23 01:18:06 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=11458) INFO 11-23 01:18:10 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=11458) INFO 11-23 01:18:10 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=11458) INFO 11-23 01:18:10 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=11458) INFO 11-23 01:18:14 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=11458) INFO 11-23 01:18:14 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=11458) INFO 11-23 01:18:14 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=11458) INFO 11-23 01:18:17 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.53it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.35it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.64it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|        
```

