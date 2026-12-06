# Run s7-20261122-225300-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 93 |
| download_w4a | 0 | 100 |
| download_bf16 | 0 | 101 |
| nano_deps | 0 | 13 |
| tests | 0 | 232 |
| kbench | 0 | 83 |
| serve | 0 | 1060 |
| environment | 0 | 5 |

## Tests on the GPU

```text
126 passed in 230.03s (0:03:50)
```

## Tensor cores alone (an mma-only loop, TFLOPS of the device; bf16 peak 312)

Rows: accumulators a thread (registers: 155-159 / 91-95 / 59-64 at 32 / 16 / 8, so an SM holds 12 / 20 / 32 warps) and integer instructions after each mma. Columns: warps an SM is given; past what it holds, blocks wait.

| accumulators | instructions after an mma | 4 | 8 | 12 | 16 | 20 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 12 | 298 | 301 | 301 | 301 | 302 | 302 | 302 | 302 | 302 |
| 32 | 4 | 298 | 301 | 301 | 301 | 301 | 302 | 302 | 302 | 302 |
| 32 | 0 | 260 | 308 | 309 | 309 | 309 | 309 | 309 | 309 | 309 |
| 16 | 12 | 288 | 293 | 293 | 293 | 294 | 294 | 294 | 294 | 294 |
| 16 | 4 | 287 | 293 | 293 | 293 | 294 | 294 | 294 | 294 | 294 |
| 16 | 0 | 306 | 308 | 308 | 308 | 308 | 308 | 308 | 308 | 308 |
| 8 | 12 | 268 | 278 | 278 | 279 | 279 | 279 | 280 | 280 | 280 |
| 8 | 4 | 300 | 302 | 302 | 302 | 302 | 303 | 303 | 303 | 303 |
| 8 | 0 | 303 | 305 | 305 | 306 | 306 | 306 | 306 | 306 | 306 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | warmup | True | 524.3 | 645.43 | 1524.99 | 8.01 | 167.80 | 20.38 | 1919.96 |
| nano_w4a | w1_c1 | True | 160.1 | 33.99 | 45.76 | 6.12 | 6.65 | 6.12 | 1595.69 |
| nano_w4a | w1_c4 | True | 586.4 | 75.82 | 85.43 | 6.53 | 7.24 | 6.54 | 1741.93 |
| nano_w4a | w1_c16 | True | 1410.6 | 487.17 | 1303.88 | 8.04 | 46.78 | 8.36 | 2620.27 |
| nano_w4a | w1_c64 | True | 2002.5 | 690.72 | 5479.65 | 15.49 | 171.58 | 32.96 | 9052.72 |
| nano_w4a | w1u_c1 | True | 143.3 | 112.59 | 132.48 | 6.12 | 6.64 | 6.12 | 890.17 |
| nano_w4a | w1u_c16 | True | 848.2 | 504.42 | 1415.94 | 8.03 | 166.77 | 14.46 | 2397.31 |
| nano_w4a | w2b | True | 609.6 | 179.23 | 4928.27 | 9.16 | 188.47 | 17.62 | 2610.65 |
| nano_w4a_lru | warmup | True | 530.7 | 635.77 | 1481.87 | 8.01 | 167.02 | 20.33 | 1896.08 |
| nano_w4a_lru | w1_c1 | True | 160.0 | 33.91 | 46.19 | 6.12 | 6.69 | 6.13 | 1595.76 |
| nano_w4a_lru | w1_c4 | True | 588.0 | 68.35 | 78.18 | 6.52 | 7.13 | 6.54 | 1734.31 |
| nano_w4a_lru | w1_c16 | True | 1451.0 | 171.75 | 1312.39 | 8.05 | 45.53 | 8.42 | 2423.51 |
| nano_w4a_lru | w1_c64 | True | 2010.1 | 694.27 | 5233.21 | 15.48 | 171.86 | 32.97 | 9052.95 |
| nano_w4a_lru | w2b | True | 596.3 | 174.95 | 4899.77 | 9.17 | 188.93 | 19.48 | 2724.37 |
| vllm_w4a | warmup | True | 513.4 | 661.59 | 1510.15 | 8.46 | 136.92 | 20.49 | 1957.42 |
| vllm_w4a | w1_c1 | True | 150.5 | 57.29 | 66.54 | 6.45 | 6.67 | 6.44 | 1699.92 |
| vllm_w4a | w1_c4 | True | 523.0 | 177.41 | 227.20 | 6.94 | 7.24 | 6.93 | 1946.55 |
| vllm_w4a | w1_c16 | True | 1276.2 | 505.07 | 1274.29 | 8.50 | 127.99 | 10.03 | 2931.08 |
| vllm_w4a | w1_c64 | True | 1804.0 | 592.28 | 3996.73 | 16.43 | 150.65 | 35.52 | 9663.58 |
| vllm_w4a | w1u_c1 | True | 134.5 | 131.60 | 141.78 | 6.45 | 7.10 | 6.43 | 948.86 |
| vllm_w4a | w1u_c16 | True | 815.6 | 638.91 | 1483.42 | 8.48 | 137.72 | 14.56 | 2488.11 |
| vllm_w4a | w2b | True | 644.9 | 272.25 | 4605.45 | 9.61 | 153.39 | 15.56 | 2508.41 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_lru_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_lru_w2b | 835590 | 564208 | 67.5% | 139 | 410 | 410 | 241 / 241 |
| nano_w4a_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 392 | 241 / 241 |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_lru

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=6736) INFO 11-23 07:12:19 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=6736) INFO 11-23 07:12:42 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=6736) INFO 11-23 07:12:43 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=6736) INFO 11-23 07:12:43 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=7025) INFO 11-23 07:12:59 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=7025) INFO 11-23 07:13:03 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=7025) INFO 11-23 07:13:03 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=7025) INFO 11-23 07:13:03 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=7025) INFO 11-23 07:13:03 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=7025) INFO 11-23 07:13:03 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=7025) INFO 11-23 07:13:08 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=7025) INFO 11-23 07:13:08 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=7025) INFO 11-23 07:13:08 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=7025) INFO 11-23 07:14:55 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=7025) INFO 11-23 07:14:55 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=7025) INFO 11-23 07:14:55 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=7025) INFO 11-23 07:15:14 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.45it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.42it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.60it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|          | 0/35 [00:00<
```

