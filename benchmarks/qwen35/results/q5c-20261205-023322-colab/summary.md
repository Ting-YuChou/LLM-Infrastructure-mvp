# Run q5c-20261205-023322-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 69 |
| install_venv | 0 | 98 |
| download_w4a | 0 | 107 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 14 |
| serve | 0 | 2658 |
| environment | 0 | 6 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q5c | warmup | True | 361.6 | 2771.80 | 5361.52 | 119.50 | 123.71 | 87.36 | 5479.87 |
| nano_q5c | w4_c16 | True | 1532.7 | 806.79 | 1355.87 | 10.36 | 13.32 | 10.39 | 170990.16 |
| nano_q5c | w4_c64 | True | 2939.3 | 2706.77 | 5335.06 | 21.16 | 27.26 | 21.42 | 178121.75 |
| nano_q5c | w2b | True | 714.4 | 282.42 | 4432.37 | 8.57 | 130.61 | 13.70 | 2145.01 |
| nano_q5c_int8 | warmup | True | 364.1 | 2743.95 | 5329.10 | 119.50 | 124.01 | 87.12 | 5444.75 |
| nano_q5c_int8 | w4_c16 | True | 1804.1 | 779.83 | 1327.58 | 8.78 | 10.39 | 8.82 | 145257.25 |
| nano_q5c_int8 | w4_c64 | True | 3490.7 | 2717.66 | 5327.79 | 17.70 | 21.30 | 17.98 | 149977.49 |
| nano_q5c_int8 | w2b | True | 737.2 | 234.44 | 4681.61 | 7.85 | 129.33 | 13.26 | 2073.43 |
| nano_q5c_df_int8 | warmup | True | 653.4 | 63.60 | 145.25 | 0.06 | 49.54 | 3.47 | 205.95 |
| nano_q5c_df_int8 | math_think_c16 | True | 3493.3 | 163.41 | 195.30 | 0.06 | 42.64 | 3.94 | 52948.87 |
| nano_q5c_df | warmup | True | 678.4 | 57.31 | 128.62 | 0.06 | 38.95 | 2.79 | 180.90 |
| nano_q5c_df | math_think_c16 | True | 3067.1 | 157.56 | 194.50 | 0.06 | 44.97 | 4.40 | 58592.47 |
| vllm_q5c_int8pth | warmup | True | 263.8 | 4400.61 | 7414.63 | 97.07 | 101.52 | 94.83 | 7431.93 |
| vllm_q5c_int8pth | w4_c64 | True | 2200.4 | 3200.19 | 6320.17 | 28.35 | 39.27 | 28.64 | 237799.03 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|---|---|
| nano_q5c_w4_c16 | 16 | 262144 | 1.00 | exact | 8.017 | 8.512 | 9.622 | 11.831 |
| nano_q5c_w4_c64 | 64 | 524288 | 1.00 | exact | 17.854 | 19.686 | 24.040 | - |
| nano_q5c_int8_w4_c16 | 16 | 262144 | 1.00 | exact | 7.677 | 7.830 | 8.406 | 9.557 |
| nano_q5c_int8_w4_c64 | 64 | 524288 | 1.00 | exact | 16.459 | 16.918 | 19.250 | - |
| nano_q5c_df_int8_math_think_c16 | 32 | 398077 | 1.00 | exact | 4.250 | 4.354 | 4.245 | 3.313 |
| nano_q5c_df_math_think_c16 | 32 | 426689 | 1.00 | exact | 4.589 | 4.774 | 4.806 | 3.540 |
| vllm_q5c_int8pth_w4_c64 | 64 | 524288 | 1.00 | exact | 21.338 | 25.585 | 33.792 | - |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| math_think_c16 | nano_q5c_df | 3067.1 | - | 0.06 | 4.40 | 157.6 | 7.12 | 59953 | Q16:31786 Q10:1375 Q6:26823 Q1:75 |
| math_think_c16 | nano_q5c_df_int8 | 3493.3 | - | 0.06 | 3.94 | 163.4 | 6.71 | 59281 | Q16:21930 Q10:914 Q6:36467 Q2:1 Q1:165 |
| w2b | nano_q5c | 714.4 | - | 8.57 | 13.70 | 282.4 | - | - | - |
| w2b | nano_q5c_int8 | 737.2 | 1.03x | 7.85 | 13.26 | 234.4 | - | - | - |
| w4_c16 | nano_q5c | 1532.7 | - | 10.36 | 10.39 | 806.8 | - | - | - |
| w4_c16 | nano_q5c_int8 | 1804.1 | 1.18x | 8.78 | 8.82 | 779.8 | - | - | - |
| w4_c64 | nano_q5c | 2939.3 | - | 21.16 | 21.42 | 2706.8 | - | - | - |
| w4_c64 | nano_q5c_int8 | 3490.7 | 1.19x | 17.70 | 17.98 | 2717.7 | - | - | - |
| w4_c64 | vllm_q5c_int8pth | 2200.4 | - | 28.35 | 28.64 | 3200.2 | - | - | - |
| warmup | nano_q5c | 361.6 | - | 119.50 | 87.36 | 2771.8 | - | - | - |
| warmup | nano_q5c_df | 678.4 | 1.88x | 0.06 | 2.79 | 57.3 | - | - | - |
| warmup | nano_q5c_df_int8 | 653.4 | 1.81x | 0.06 | 3.47 | 63.6 | - | - | - |
| warmup | nano_q5c_int8 | 364.1 | 1.01x | 119.50 | 87.12 | 2743.9 | - | - | - |
| warmup | vllm_q5c_int8pth | 263.8 | - | 97.07 | 94.83 | 4400.6 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q5c_df_int8_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 32 | 16 / 332 |
| nano_q5c_df_int8_think16 | 6998 | 0 | 0.0% | 0 | 48 | 32 | 16 / 332 |
| nano_q5c_df_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 42 | 6 / 330 |
| nano_q5c_df_think16 | 6998 | 0 | 0.0% | 0 | 48 | 42 | 6 / 330 |
| nano_q5c_int8_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 290 | 244 / 438 |
| nano_q5c_int8_w4 | 147456 | 0 | 0.0% | 0 | 144 | 2 | 142 / 438 |
| nano_q5c_int8_w4_c16 | 16384 | 0 | 0.0% | 0 | 16 | 0 | 80 / 438 |
| nano_q5c_int8_w4_c64 | 65536 | 0 | 0.0% | 0 | 64 | 2 | 142 / 438 |
| nano_q5c_w2b | 835590 | 582656 | 69.7% | 143 | 392 | 212 | 244 / 442 |
| nano_q5c_w4 | 147456 | 0 | 0.0% | 0 | 144 | 80 | 64 / 442 |
| nano_q5c_w4_c16 | 16384 | 0 | 0.0% | 0 | 16 | 0 | 80 / 442 |
| nano_q5c_w4_c64 | 65536 | 0 | 0.0% | 0 | 64 | 80 | 64 / 442 |

## vLLM's prefix cache over each workload (/metrics before and after)

| server and workload | prompt tokens | from the cache | share |
|---|---|---|---|
| vllm_q5c_int8pth_w4_c64 | 65536 | 0 | 0.0% |
| vllm_q5c_int8pth_w4c64 | 131072 | 0 | 0.0% |

## What each server logged

### nano_q5c_df

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18855 blocks (301680 tokens, 16.11 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 37.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 23.4 s
```

### nano_q5c_df_int8

```text
INFO:src.serving.nano_vllm.qwen35:nano-vLLM: the int8 KV cache's kernels checked against their references
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 26233 blocks (419728 tokens, 16.11 GiB); 12.64 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 121.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 6.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 77.4 s
```

### nano_q5c

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 43852 blocks (701632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 6.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_q5c_int8

```text
INFO:src.serving.nano_vllm.qwen35:nano-vLLM: the int8 KV cache's kernels checked against their references
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 86352 blocks (1381632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 6.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### vllm_q5c_int8pth

```text
(APIServer pid=12560) INFO 12-05 11:20:01 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=12560) INFO 12-05 11:20:25 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=12560) INFO 12-05 11:20:26 [cache.py:512] Using int8_per_token_head data type to store kv cache. It reduces the GPU memory footprint and boosts the performance. Dynamic per-token-head scales will be computed at runtime.
(APIServer pid=12560) INFO 12-05 11:20:26 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=12560) INFO 12-05 11:20:26 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=12845) INFO 12-05 11:20:41 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=20480, down
(EngineCore pid=12845) INFO 12-05 11:20:44 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=12845) INFO 12-05 11:20:44 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=12845) INFO 12-05 11:20:44 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=12845) INFO 12-05 11:20:45 [cuda.py:549] Using TRITON_ATTN attention backend out of potential backends: ['TRITON_ATTN'].
(EngineCore pid=12845) INFO 12-05 11:20:49 [interface.py:1120] Setting attention block size to 1088 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=12845) INFO 12-05 11:20:49 [interface.py:1144] Padding mamba page size by 5.44% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=12845) INFO 12-05 11:20:49 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=12845) INFO 12-05 11:22:39 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=12845) INFO 12-05 11:22:39 [kv_cache_utils.py:861] kv cache group sizes (1088, 1088, 1088, 1088)
(EngineCore pid=12845) INFO 12-05 11:22:39 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=12845) INFO 12-05 11:22:39 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=12845) INFO 12-05 11:22:39 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=12845) INFO 12-05 11:23:05 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<0
```

