# Run s5b-20261122-193438-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| tests | 0 | 219 |
| prefill | 0 | 240 |
| serve | 0 | 600 |
| environment | 0 | 4 |

## Tests on the GPU

```text
149 passed in 217.53s (0:03:37)
```

## Prefill (engine steps, one output token a prompt)

| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |
|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 0.106 | 9674 | 1 | 53733 |
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.100 | 10242 | 1 | 53733 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 0.105 | 9715 | 1 | 52549 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.100 | 10230 | 1 | 52549 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | kernel 8:1 | 0.412 | 10552 | 3 | 53733 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.392 | 11094 | 3 | 53733 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | kernel 8:1 | 0.385 | 11300 | 1 | 52549 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.363 | 11979 | 1 | 52549 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | kernel 8:1 | 1.651 | 10544 | 9 | 53398 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.554 | 11202 | 9 | 53398 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | kernel 8:1 | 1.455 | 11963 | 3 | 52015 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.354 | 12859 | 3 | 52015 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1.405 | 11663 | 8 | 52217 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.356 | 12079 | 8 | 52217 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 1.179 | 13894 | 2 | 50833 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.179 | 13896 | 2 | 50833 |

The same rows' timed pass (every stage between synchronizes), exclusive ms:

| label | prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass | of the GEMMs: dequantizing | of the attention: its kernel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 89 | 6 | 24 | 4 | 5 | 8 | 6 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 5 | 18 | 4 | 5 | 8 | 5 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 88 | 5 | 24 | 4 | 4 | 8 | 5 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 5 | 18 | 4 | 4 | 8 | 5 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | kernel 8:1 | 304 | 17 | 99 | 12 | 29 | 25 | 18 | 15 | 39 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 307 | 18 | 76 | 13 | 30 | 27 | 19 | 15 | 39 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | kernel 8:1 | 257 | 10 | 96 | 4 | 22 | 13 | 11 | 9 | 19 | 18 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 258 | 11 | 73 | 5 | 22 | 13 | 12 | 9 | 19 | 18 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | kernel 8:1 | 1197 | 57 | 405 | 39 | 109 | 85 | 64 | 52 | 175 | 84 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1191 | 57 | 294 | 38 | 108 | 83 | 63 | 51 | 173 | 84 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | kernel 8:1 | 968 | 39 | 354 | 13 | 82 | 47 | 42 | 30 | 59 | 69 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 980 | 40 | 234 | 15 | 84 | 49 | 44 | 31 | 60 | 69 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1103 | 52 | 278 | 33 | 48 | 74 | 57 | 46 | 154 | 26 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1107 | 53 | 227 | 36 | 49 | 76 | 59 | 47 | 156 | 26 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 894 | 35 | 183 | 10 | 29 | 39 | 37 | 26 | 40 | 18 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 897 | 36 | 183 | 10 | 30 | 40 | 37 | 26 | 40 | 18 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | warmup | True | 529.3 | 636.66 | 1481.44 | 8.01 | 169.96 | 20.41 | 1901.38 |
| nano_w4a | w1_c1 | True | 160.1 | 35.31 | 46.15 | 6.12 | 6.49 | 6.13 | 1597.05 |
| nano_w4a | w1_c4 | True | 588.4 | 71.84 | 79.29 | 6.52 | 7.15 | 6.53 | 1736.39 |
| nano_w4a | w1_c16 | True | 1450.4 | 170.88 | 1313.06 | 8.04 | 45.84 | 8.33 | 2418.24 |
| nano_w4a | w1_c64 | True | 2000.1 | 694.90 | 5261.07 | 15.47 | 172.63 | 33.05 | 9080.09 |
| nano_w4a | w1u_c1 | True | 143.4 | 111.52 | 133.64 | 6.12 | 6.47 | 6.12 | 889.06 |
| nano_w4a | w1u_c16 | True | 843.6 | 509.78 | 1452.11 | 8.03 | 167.98 | 14.48 | 2403.85 |
| nano_w4a | w2b | True | 585.9 | 173.02 | 4953.11 | 9.17 | 188.30 | 19.74 | 2725.90 |
| vllm_w4a | w1u_c1 | True | 134.3 | 133.68 | 148.20 | 6.44 | 6.90 | 6.44 | 951.06 |
| vllm_w4a | w1u_c16 | True | 812.1 | 637.85 | 1512.75 | 8.47 | 137.30 | 14.63 | 2494.95 |
| vllm_w4a | w2b | True | 643.5 | 275.64 | 4591.50 | 9.61 | 154.57 | 15.53 | 2508.60 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_w2b | 835590 | 561136 | 67.2% | 139 | 411 | 411 | 241 / 241 |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=16183) INFO 11-23 03:47:16 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=16183) INFO 11-23 03:47:40 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=16183) INFO 11-23 03:47:41 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=16183) INFO 11-23 03:47:41 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=16480) INFO 11-23 03:47:58 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=16480) INFO 11-23 03:48:02 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=16480) INFO 11-23 03:48:02 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=16480) INFO 11-23 03:48:02 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=16480) INFO 11-23 03:48:02 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=16480) INFO 11-23 03:48:02 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=16480) INFO 11-23 03:48:07 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=16480) INFO 11-23 03:48:07 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=16480) INFO 11-23 03:48:07 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=16480) INFO 11-23 03:50:00 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=16480) INFO 11-23 03:50:00 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=16480) INFO 11-23 03:50:00 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=16480) INFO 11-23 03:50:20 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.35it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.38it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.54it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|        
```

