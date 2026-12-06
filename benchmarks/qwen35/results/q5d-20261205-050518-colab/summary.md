# Run q5d-20261205-050518-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 89 |
| download_bf16 | 0 | 97 |
| install_venv | 0 | 142 |
| nano_deps | 0 | 13 |
| serve | 0 | 1217 |
| environment | 0 | 6 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q5d | warmup | True | 1884.7 | 419.81 | 656.26 | 13.92 | 126.49 | 20.74 | 1063.00 |
| nano_q5d | gsm8k_eval_c64 | True | 3889.6 | 54.57 | 468.33 | 14.53 | 27.49 | 16.01 | 5826.69 |
| nano_q5d_int8 | warmup | True | 2008.7 | 363.93 | 594.20 | 13.83 | 125.19 | 20.36 | 995.49 |
| nano_q5d_int8 | gsm8k_eval_c64 | True | 3912.5 | 54.01 | 497.09 | 14.20 | 26.03 | 15.67 | 5710.08 |
| vllm_q5d | warmup | True | 1805.9 | 548.03 | 681.64 | 14.77 | 169.05 | 18.28 | 1114.51 |
| vllm_q5d | gsm8k_eval_c64 | True | 3169.9 | 75.10 | 633.53 | 15.48 | 52.17 | 18.99 | 6902.40 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 |
|---|---|---|---|---|---|
| nano_q5d_gsm8k_eval_c64 | 1319 | 566226 | 1.00 | exact | 15.886 |
| nano_q5d_int8_gsm8k_eval_c64 | 1319 | 557932 | 1.00 | exact | 15.556 |
| vllm_q5d_gsm8k_eval_c64 | 1319 | 557921 | 1.00 | exact | 18.781 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q5d_gsm8k_eval_c64 | 117684 | 0 | 0.0% | 0 | 1316 | 1066 | 313 / 442 |
| nano_q5d_gsm8keval | 123566 | 0 | 0.0% | 0 | 1379 | 1066 | 313 / 442 |
| nano_q5d_int8_gsm8k_eval_c64 | 117684 | 0 | 0.0% | 0 | 1316 | 1013 | 366 / 438 |
| nano_q5d_int8_gsm8keval | 123566 | 0 | 0.0% | 0 | 1379 | 1013 | 366 / 438 |

## vLLM's prefix cache over each workload (/metrics before and after)

| server and workload | prompt tokens | from the cache | share |
|---|---|---|---|
| vllm_q5d_gsm8k_eval_c64 | 117684 | 0 | 0.0% |
| vllm_q5d_gsm8keval | 123566 | 0 | 0.0% |

## What each server logged

### nano_q5d

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 43852 blocks (701632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 6.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_q5d_int8

```text
INFO:src.serving.nano_vllm.qwen35:nano-vLLM: the int8 KV cache's kernels checked against their references
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 86352 blocks (1381632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 6.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### vllm_q5d

```text
(APIServer pid=5756) INFO 12-05 13:31:12 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=5756) INFO 12-05 13:31:35 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=5756) INFO 12-05 13:31:36 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=5756) INFO 12-05 13:31:36 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=6037) INFO 12-05 13:31:51 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=6037) INFO 12-05 13:31:55 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=6037) INFO 12-05 13:31:55 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=6037) INFO 12-05 13:31:55 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=6037) INFO 12-05 13:31:55 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=6037) INFO 12-05 13:31:55 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=6037) INFO 12-05 13:32:00 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=6037) INFO 12-05 13:32:00 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=6037) INFO 12-05 13:32:00 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=6037) INFO 12-05 13:33:47 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=6037) INFO 12-05 13:33:47 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=6037) INFO 12-05 13:33:47 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=6037) INFO 12-05 13:33:47 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=6037) INFO 12-05 13:33:47 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=6037) INFO 12-05 13:34:07 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.51it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:08,  5.46it/s]
Capturing CUDA grap
```

