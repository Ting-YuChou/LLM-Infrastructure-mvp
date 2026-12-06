# Run q7b-20261129-162119-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 73 |
| install_venv | 0 | 97 |
| download_w4a | 0 | 108 |
| download_bf16 | 0 | 109 |
| nano_deps | 0 | 14 |
| serve | 0 | 4483 |
| environment | 0 | 7 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7ts | warmup | True | 582.4 | 117.54 | 187.22 | 0.09 | 29.36 | 3.10 | 214.89 |
| nano_q7ts | math_think_c1 | True | 619.4 | 27.44 | 31.23 | 0.07 | 8.94 | 1.43 | 18006.48 |
| nano_q7ts | math_think_c16 | True | 1875.9 | 200.39 | 12537.93 | 0.06 | 37.35 | 6.47 | 107094.46 |
| vllm_q7t_df15 | warmup | True | 381.1 | 153.78 | 312.81 | 16.85 | 107.02 | 5.54 | 334.86 |
| vllm_q7t_df15 | math_think_c1 | True | 530.7 | 76.82 | 77.74 | 15.64 | 19.68 | 1.85 | 22414.84 |
| vllm_q7t_df15 | math_think_c16 | True | 2367.0 | 201.39 | 267.79 | 51.86 | 60.15 | 5.84 | 83202.01 |
| vllm_q7t_df7 | warmup | True | 406.6 | 162.43 | 263.45 | 13.30 | 110.41 | 4.24 | 330.88 |
| vllm_q7t_df7 | math_think_c1 | True | 427.6 | 74.34 | 76.47 | 14.57 | 18.10 | 2.30 | 36049.56 |
| vllm_q7t_df7 | math_think_c16 | True | 2383.4 | 172.25 | 274.78 | 36.45 | 42.43 | 5.72 | 83612.05 |
| vllm_q7t_mtp2 | warmup | True | 412.9 | 145.72 | 224.52 | 11.15 | 61.23 | 4.48 | 299.37 |
| vllm_q7t_mtp2 | math_think_c1 | True | 223.8 | 66.45 | 69.91 | 12.38 | 16.71 | 4.38 | 53486.86 |
| vllm_q7t_mtp2 | math_think_c16 | True | 1591.6 | 141.22 | 254.87 | 22.97 | 31.57 | 7.99 | 115459.71 |
| nano_q7t | warmup | True | 468.5 | 90.66 | 112.66 | 5.85 | 7.06 | 5.89 | 281.27 |
| nano_q7t | math_think_c1 | True | 177.2 | 27.15 | 29.77 | 5.61 | 5.97 | 5.62 | 64612.34 |
| nano_q7t | math_think_c16 | True | 1387.6 | 131.33 | 183.75 | 9.44 | 12.51 | 9.52 | 143847.84 |
| vllm_q7t | warmup | True | 356.1 | 134.31 | 176.89 | 6.80 | 9.39 | 6.89 | 362.22 |
| vllm_q7t | math_think_c1 | True | 150.5 | 50.12 | 51.43 | 6.64 | 6.99 | 6.65 | 109046.83 |
| vllm_q7t | math_think_c16 | True | 1323.3 | 218.21 | 242.51 | 10.28 | 13.67 | 10.54 | 171477.90 |
| nano_q7ts_ck16 | warmup | True | 680.4 | 97.61 | 137.09 | 0.05 | 27.60 | 2.76 | 184.35 |
| nano_q7ts_ck16 | math_think_c16 | True | 2232.6 | 125.11 | 201.49 | 0.06 | 30.27 | 5.90 | 89302.93 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|---|---|
| nano_q7ts_math_think_c1 | 4 | 46303 | 1.00 | exact | 1.070 | 0.847 | 1.234 | 2.578 |
| nano_q7ts_math_think_c16 | 32 | 434661 | 1.00 | exact | 5.217 | 5.102 | 6.652 | 9.071 |
| vllm_q7t_df15_math_think_c1 | 4 | 46272 | 8.58 | estimated | 1.567 | 1.679 | 1.866 | 2.144 |
| vllm_q7t_df15_math_think_c16 | 32 | 428005 | 8.61 | estimated | 5.912 | 6.045 | 6.031 | 5.573 |
| vllm_q7t_df7_math_think_c1 | 4 | 60678 | 6.27 | estimated | 1.891 | 2.047 | 2.252 | 2.596 |
| vllm_q7t_df7_math_think_c16 | 32 | 429055 | 6.11 | estimated | 5.314 | 5.652 | 5.918 | 5.697 |
| vllm_q7t_mtp2_math_think_c1 | 4 | 46205 | 2.86 | estimated | 3.651 | 3.943 | 4.341 | 5.227 |
| vllm_q7t_mtp2_math_think_c16 | 32 | 397180 | 2.82 | estimated | 7.035 | 7.625 | 8.409 | 8.290 |
| nano_q7t_math_think_c1 | 4 | 45276 | 1.00 | exact | 5.504 | 5.539 | 5.614 | 5.790 |
| nano_q7t_math_think_c16 | 32 | 411295 | 1.00 | exact | 8.313 | 8.927 | 9.671 | 9.934 |
| vllm_q7t_math_think_c1 | 4 | 58389 | 1.00 | exact | 6.454 | 6.519 | 6.607 | 6.759 |
| vllm_q7t_math_think_c16 | 32 | 453866 | 1.00 | exact | 9.086 | 9.676 | 10.470 | 11.315 |
| nano_q7ts_ck16_math_think_c16 | 32 | 435118 | 1.00 | exact | 4.811 | 5.021 | 5.464 | 7.046 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| math_think_c1 | nano_q7t | 177.2 | - | 5.61 | 5.62 | 27.1 | - | - | - |
| math_think_c1 | nano_q7ts | 619.4 | 3.50x | 0.07 | 1.43 | 27.4 | 5.20 | 8909 | Q16:4109 Q10:980 Q6:3149 Q4:673 |
| math_think_c1 | vllm_q7t | 150.5 | - | 6.64 | 6.65 | 50.1 | - | - | - |
| math_think_c1 | vllm_q7t_df15 | 530.7 | 3.53x | 15.64 | 1.85 | 76.8 | 8.48 | 5460 | 0.92 0.81 0.72 0.65 0.59 0.54 0.49 0.45 |
| math_think_c1 | vllm_q7t_df7 | 427.6 | 2.84x | 14.57 | 2.30 | 74.3 | 6.27 | 9683 | 0.94 0.86 0.80 0.74 0.69 0.64 0.60 |
| math_think_c1 | vllm_q7t_mtp2 | 223.8 | 1.49x | 12.38 | 4.38 | 66.5 | 2.87 | 16107 | 0.96 0.91 |
| math_think_c16 | nano_q7t | 1387.6 | - | 9.44 | 9.52 | 131.3 | - | - | - |
| math_think_c16 | nano_q7ts | 1875.9 | 1.35x | 0.06 | 6.47 | 200.4 | 3.88 | 100320 | Q16:1456 Q10:1263 Q6:71166 Q4:25332 Q3:1122 Q2:1 Q1:45153 |
| math_think_c16 | nano_q7ts_ck16 | 2232.6 | 1.61x | 0.06 | 5.90 | 125.1 | 3.94 | 110432 | Q10:1452 Q6:91584 Q4:17422 Q2:1 Q1:300 |
| math_think_c16 | vllm_q7t | 1323.3 | - | 10.28 | 10.54 | 218.2 | - | - | - |
| math_think_c16 | vllm_q7t_df15 | 2367.0 | 1.79x | 51.86 | 5.84 | 201.4 | 8.58 | 49926 | 0.92 0.81 0.72 0.65 0.59 0.54 0.49 0.45 |
| math_think_c16 | vllm_q7t_df7 | 2383.4 | 1.80x | 36.45 | 5.72 | 172.2 | 6.13 | 69985 | 0.94 0.85 0.78 0.72 0.66 0.62 0.57 |
| math_think_c16 | vllm_q7t_mtp2 | 1591.6 | 1.20x | 22.97 | 7.99 | 141.2 | 2.83 | 140198 | 0.95 0.88 |
| warmup | nano_q7t | 468.5 | 0.80x | 5.85 | 5.89 | 90.7 | - | - | - |
| warmup | nano_q7ts | 582.4 | - | 0.09 | 3.10 | 117.5 | - | - | - |
| warmup | nano_q7ts_ck16 | 680.4 | 1.17x | 0.05 | 2.76 | 97.6 | - | - | - |
| warmup | vllm_q7t | 356.1 | 0.93x | 6.80 | 6.89 | 134.3 | - | - | - |
| warmup | vllm_q7t_df15 | 381.1 | - | 16.85 | 5.54 | 153.8 | - | - | - |
| warmup | vllm_q7t_df7 | 406.6 | 1.07x | 13.30 | 4.24 | 162.4 | - | - | - |
| warmup | vllm_q7t_mtp2 | 412.9 | 1.08x | 11.15 | 4.48 | 145.7 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7t_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 0 | 52 / 231 |
| nano_q7t_math_think_c1 | 495 | 0 | 0.0% | 0 | 4 | 0 | 20 / 231 |
| nano_q7t_think | 7493 | 0 | 0.0% | 0 | 52 | 0 | 52 / 231 |
| nano_q7ts_ck16_math_think_c16 | 4157 | 0 | 0.0% | 0 | 32 | 32 | 16 / 16 |
| nano_q7ts_ck16_think16 | 6998 | 0 | 0.0% | 0 | 48 | 32 | 16 / 16 |
| nano_q7ts_math_think_c16 | 4157 | 0 | 0.0% | 2 | 90 | 0 | 110 / 176 |
| nano_q7ts_math_think_c1 | 495 | 0 | 0.0% | 0 | 4 | 0 | 20 / 176 |
| nano_q7ts_think | 7493 | 0 | 0.0% | 2 | 110 | 0 | 110 / 176 |

## vLLM's prefix cache over each workload (/metrics before and after)

| server and workload | prompt tokens | from the cache | share |
|---|---|---|---|
| vllm_q7t_df15_math_think_c16 | 4157 | 0 | 0.0% |
| vllm_q7t_df15_math_think_c1 | 495 | 0 | 0.0% |
| vllm_q7t_df15_think | 7493 | 0 | 0.0% |
| vllm_q7t_df7_math_think_c16 | 4157 | 0 | 0.0% |
| vllm_q7t_df7_math_think_c1 | 495 | 0 | 0.0% |
| vllm_q7t_df7_think | 7493 | 0 | 0.0% |
| vllm_q7t_math_think_c16 | 4157 | 0 | 0.0% |
| vllm_q7t_math_think_c1 | 495 | 0 | 0.0% |
| vllm_q7t_mtp2_math_think_c16 | 4157 | 0 | 0.0% |
| vllm_q7t_mtp2_math_think_c1 | 495 | 0 | 0.0% |
| vllm_q7t_mtp2_think | 7493 | 0 | 0.0% |
| vllm_q7t_think | 7493 | 0 | 0.0% |

## What each server logged

### nano_q7t

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 231 state checkpoints, 11.08 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22827 blocks (365232 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_q7ts_ck16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 16 state checkpoints, 0.77 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18912 blocks (302592 tokens, 16.16 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 3.9 s
```

### nano_q7ts

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9929 blocks (158864 tokens, 8.48 GiB); 12.63 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.10, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.03 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 103.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 59.0 s
```

### vllm_q7t_df15

```text
(APIServer pid=7163) INFO 11-30 00:42:54 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=7163) INFO 11-30 00:42:54 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 20480, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mod
(APIServer pid=7163) INFO 11-30 00:43:19 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=7163) INFO 11-30 00:43:32 [speculative.py:1478] Overriding draft model max model len from 262144 to 20480
(APIServer pid=7163) INFO 11-30 00:43:32 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=7163) INFO 11-30 00:43:32 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=7163) WARNING 11-30 00:43:32 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(APIServer pid=7163) WARNING 11-30 00:43:32 [vllm.py:2310] The dflash draft pass fits at most 128 requests within max_num_batched_tokens=2048. Overriding max_num_active_seqs from 256 to 128.
(EngineCore pid=7556) INFO 11-30 00:43:49 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=15), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=No
(EngineCore pid=7556) INFO 11-30 00:43:53 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=7556) INFO 11-30 00:43:53 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=7556) INFO 11-30 00:43:53 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=7556) INFO 11-30 00:43:53 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=7556) INFO 11-30 00:43:53 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=7556) INFO 11-30 00:43:53 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=7556) INFO 11-30 00:43:57 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=7556) WARNING 11-30 0
```

### vllm_q7t_df7

```text
(APIServer pid=10205) INFO 11-30 00:52:12 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=10205) INFO 11-30 00:52:12 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 20480, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mo
(APIServer pid=10205) INFO 11-30 00:52:15 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=10205) INFO 11-30 00:52:16 [speculative.py:1478] Overriding draft model max model len from 262144 to 20480
(APIServer pid=10205) INFO 11-30 00:52:16 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=10205) INFO 11-30 00:52:16 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=10205) WARNING 11-30 00:52:16 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=10353) INFO 11-30 00:52:32 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=7), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=No
(EngineCore pid=10353) INFO 11-30 00:52:36 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=10353) INFO 11-30 00:52:36 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=10353) INFO 11-30 00:52:36 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=10353) INFO 11-30 00:52:36 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=10353) INFO 11-30 00:52:36 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=10353) INFO 11-30 00:52:36 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=10353) INFO 11-30 00:52:40 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=10353) WARNING 11-30 00:52:40 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_b
```

### vllm_q7t

```text
(APIServer pid=18127) INFO 11-30 01:20:00 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=18127) INFO 11-30 01:20:04 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=18127) INFO 11-30 01:20:04 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=18127) INFO 11-30 01:20:04 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=18276) INFO 11-30 01:20:21 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=20480, down
(EngineCore pid=18276) INFO 11-30 01:20:25 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=18276) INFO 11-30 01:20:25 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=18276) INFO 11-30 01:20:25 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=18276) INFO 11-30 01:20:25 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=18276) INFO 11-30 01:20:25 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=18276) INFO 11-30 01:20:29 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=18276) INFO 11-30 01:20:29 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=18276) INFO 11-30 01:20:29 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=18276) INFO 11-30 01:20:34 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=18276) INFO 11-30 01:20:34 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=18276) INFO 11-30 01:20:34 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=18276) INFO 11-30 01:20:34 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=18276) INFO 11-30 01:20:34 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=18276) INFO 11-30 01:20:37 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.37it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.40it/s]
C
```

### vllm_q7t_mtp2

```text
(APIServer pid=12405) INFO 11-30 00:59:33 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=12405) INFO 11-30 00:59:33 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 20480, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_s
(APIServer pid=12405) INFO 11-30 00:59:37 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=12405) WARNING 11-30 00:59:51 [config.py:94] Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer,which may result in lower acceptance rate
(APIServer pid=12405) INFO 11-30 00:59:51 [speculative.py:1478] Overriding draft model max model len from 262144 to 20480
(APIServer pid=12405) INFO 11-30 00:59:51 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=12405) INFO 11-30 00:59:51 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=12405) WARNING 11-30 00:59:51 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=12663) INFO 11-30 01:00:07 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=2), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=Non
(EngineCore pid=12663) INFO 11-30 01:00:12 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=12663) INFO 11-30 01:00:12 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=12663) INFO 11-30 01:00:12 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=12663) INFO 11-30 01:00:12 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=12663) INFO 11-30 01:00:12 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=12663) INFO 11-30 01:00:12 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=12663) INFO 11-30 01:00:18 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCor
```

