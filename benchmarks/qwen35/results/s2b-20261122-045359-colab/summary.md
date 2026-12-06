# Run s2b-20261122-045359-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 6 |
| tests | 1 | 87 |
| serve | 0 | 1148 |
| environment | 0 | 4 |

## Tests on the GPU

```text
1 failed, 9 passed in 85.20s (0:01:25)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | warmup | True | 487.9 | 717.33 | 1642.47 | 8.01 | 190.40 | 22.03 | 2065.60 |
| nano_w4a | w1_c1 | True | 160.3 | 32.30 | 45.27 | 6.12 | 6.42 | 6.12 | 1593.69 |
| nano_w4a | w1_c4 | True | 589.8 | 65.57 | 74.87 | 6.53 | 7.05 | 6.53 | 1732.41 |
| nano_w4a | w1_c16 | True | 1411.9 | 161.62 | 1491.23 | 8.04 | 48.31 | 8.29 | 2437.56 |
| nano_w4a | w1_c64 | True | 1875.7 | 780.74 | 5947.87 | 15.43 | 195.49 | 35.55 | 9807.59 |
| nano_w4a | w1u_c1 | True | 141.6 | 124.54 | 145.49 | 6.12 | 6.30 | 6.12 | 901.87 |
| nano_w4a | w1u_c16 | True | 787.1 | 572.96 | 1622.61 | 8.02 | 189.67 | 15.35 | 2582.99 |
| nano_w4a | w1s_c1 | True | 151.2 | 122.16 | 146.16 | 6.14 | 6.44 | 6.14 | 1688.92 |
| nano_w4a | w1s_c16 | True | 1196.3 | 569.92 | 1317.70 | 8.09 | 181.72 | 11.55 | 3543.73 |
| nano_w4a | w1s_c64 | True | 1870.1 | 776.38 | 5958.90 | 15.55 | 195.35 | 35.71 | 9841.11 |
| nano_w4a | w2b | True | 522.5 | 207.21 | 6060.44 | 9.19 | 236.58 | 21.98 | 3057.73 |
| nano_w4a_nopc | warmup | True | 492.0 | 712.60 | 1621.16 | 8.01 | 189.47 | 21.89 | 2048.04 |
| nano_w4a_nopc | w1_c1 | True | 151.9 | 120.54 | 142.91 | 6.12 | 6.44 | 6.12 | 1681.14 |
| nano_w4a_nopc | w1_c4 | True | 483.2 | 321.40 | 445.06 | 6.53 | 7.29 | 7.10 | 2129.58 |
| nano_w4a_nopc | w1_c16 | True | 1133.1 | 566.94 | 1592.76 | 8.04 | 186.63 | 11.65 | 3602.87 |
| nano_w4a_nopc | w1_c64 | True | 1641.7 | 771.17 | 6322.95 | 15.43 | 195.18 | 36.00 | 9959.53 |
| nano_w4a_nopc | w1u_c1 | True | 141.7 | 123.48 | 144.93 | 6.12 | 6.30 | 6.12 | 900.64 |
| nano_w4a_nopc | w1u_c16 | True | 793.6 | 568.26 | 1584.06 | 8.02 | 188.51 | 15.28 | 2570.00 |
| nano_w4a_nopc | w2b | True | 237.6 | 1112.83 | 6795.79 | 9.27 | 241.69 | 58.95 | 8600.64 |
| vllm_w4a | warmup | True | 513.9 | 666.55 | 1499.95 | 8.46 | 138.09 | 20.49 | 1954.96 |
| vllm_w4a | w1_c1 | True | 150.8 | 56.86 | 66.80 | 6.43 | 6.73 | 6.42 | 1695.05 |
| vllm_w4a | w1_c4 | True | 526.1 | 170.22 | 217.87 | 6.92 | 7.28 | 6.91 | 1933.18 |
| vllm_w4a | w1_c16 | True | 1275.6 | 508.91 | 1280.99 | 8.49 | 128.90 | 10.04 | 2925.30 |
| vllm_w4a | w1_c64 | True | 1794.9 | 743.65 | 4153.09 | 16.45 | 153.20 | 35.20 | 9727.45 |
| vllm_w4a | w1u_c1 | True | 134.9 | 130.80 | 140.03 | 6.43 | 6.66 | 6.42 | 945.65 |
| vllm_w4a | w1u_c16 | True | 815.5 | 669.86 | 1483.36 | 8.47 | 137.79 | 14.32 | 2495.88 |
| vllm_w4a | w2b | True | 644.7 | 268.38 | 4597.87 | 9.60 | 154.34 | 15.44 | 2493.92 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 24 | 238 / 238 |
| nano_w4a_w1s | 337920 | 71568 | 21.2% | 71 | 262 | 262 | 238 / 238 |
| nano_w4a_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 238 / 238 |
| nano_w4a_w2b | 835590 | 571376 | 68.4% | 140 | 405 | 405 | 238 / 238 |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 238 state checkpoints, 11.42 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23474 blocks (375584 tokens, 11.46 GiB); 8.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_nopc

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 0 state checkpoints, 0.00 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 46857 blocks (749712 tokens, 22.88 GiB); 8.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=10310) INFO 11-22 13:09:32 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=10310) INFO 11-22 13:09:35 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=10310) INFO 11-22 13:09:36 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=10310) INFO 11-22 13:09:36 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=10461) INFO 11-22 13:09:52 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=10461) INFO 11-22 13:09:56 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=10461) INFO 11-22 13:09:56 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=10461) INFO 11-22 13:09:56 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=10461) INFO 11-22 13:09:56 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=10461) INFO 11-22 13:09:56 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=10461) INFO 11-22 13:10:00 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=10461) INFO 11-22 13:10:00 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=10461) INFO 11-22 13:10:00 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=10461) INFO 11-22 13:10:04 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=10461) INFO 11-22 13:10:04 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=10461) INFO 11-22 13:10:04 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=10461) INFO 11-22 13:10:06 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.39it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.37it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.63it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|        
```

