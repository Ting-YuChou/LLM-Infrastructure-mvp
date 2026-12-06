# Run q7e2-20261130-150313-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 40 |
| download_w4a | 0 | 87 |
| download_bf16 | 0 | 92 |
| install_venv | 0 | 278 |
| nano_deps | 0 | 12 |
| tests | 0 | 786 |
| serve | 0 | 758 |
| environment | 0 | 6 |

## Tests on the GPU

```text
114 passed in 783.27s (0:13:03)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7e2_dslots | warmup | True | 620.8 | 45.26 | 130.64 | 0.07 | 27.16 | 3.85 | 168.25 |
| nano_q7e2_dslots | fewshot_c16 | True | 2298.4 | 68.39 | 530.72 | 0.05 | 35.99 | 5.19 | 735.12 |
| nano_q7e2_dslots | fewshot_c64 | True | 3451.7 | 149.95 | 672.18 | 0.05 | 90.85 | 16.22 | 1992.81 |
| nano_q7e2_dslots | docqa_c16 | True | 1234.2 | 88.17 | 3767.39 | 0.06 | 125.41 | 7.13 | 1718.92 |
| nano_q7e2_dslots | docqa_c64 | True | 2194.7 | 122.22 | 9782.21 | 0.06 | 132.49 | 18.00 | 4680.85 |
| nano_q7e2_dkv | warmup | True | 690.9 | 44.30 | 65.87 | 0.05 | 26.45 | 3.43 | 150.74 |
| nano_q7e2_dkv | fewshot_c16 | True | 2315.1 | 69.25 | 501.11 | 0.05 | 33.73 | 5.12 | 729.04 |
| nano_q7e2_dkv | fewshot_c64 | True | 3436.7 | 137.40 | 693.94 | 0.07 | 90.83 | 16.20 | 1970.36 |
| nano_q7e2_dkv | docqa_c16 | True | 1231.3 | 100.59 | 3807.85 | 0.06 | 128.11 | 7.10 | 1725.43 |
| nano_q7e2_dkv | docqa_c64 | True | 2169.6 | 123.92 | 9838.05 | 14.70 | 133.58 | 18.36 | 4741.64 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| docqa_c16 | nano_q7e2_dkv | 1231.3 | - | 0.06 | 7.10 | 100.6 | 3.06 | 4050 | Q16:16 Q10:21 Q6:2134 Q4:1783 Q3:82 Q2:51 Q1:300 |
| docqa_c16 | nano_q7e2_dslots | 1234.2 | - | 0.06 | 7.13 | 88.2 | 3.09 | 4007 | Q16:4 Q10:38 Q6:2404 Q4:1425 Q3:132 Q2:50 Q1:298 |
| docqa_c64 | nano_q7e2_dkv | 2169.6 | - | 14.70 | 18.36 | 123.9 | 2.73 | 15943 | Q6:155 Q4:12993 Q3:1993 Q2:872 Q1:13392 |
| docqa_c64 | nano_q7e2_dslots | 2194.7 | - | 0.06 | 18.00 | 122.2 | 2.65 | 19732 | Q6:85 Q4:12558 Q3:6697 Q2:479 Q1:4805 |
| fewshot_c16 | nano_q7e2_dkv | 2315.1 | - | 0.05 | 5.12 | 69.2 | 4.73 | 1704 | Q16:35 Q10:39 Q6:1603 Q4:72 Q2:1 Q1:199 |
| fewshot_c16 | nano_q7e2_dslots | 2298.4 | - | 0.05 | 5.19 | 68.4 | 4.67 | 1749 | Q16:30 Q10:36 Q6:1568 Q4:149 Q1:80 |
| fewshot_c64 | nano_q7e2_dkv | 3436.7 | - | 0.07 | 16.20 | 137.4 | 4.08 | 7845 | Q16:6 Q10:132 Q6:3595 Q4:4166 Q2:58 Q1:1199 |
| fewshot_c64 | nano_q7e2_dslots | 3451.7 | - | 0.05 | 16.22 | 149.9 | 4.27 | 7497 | Q16:3 Q10:85 Q6:4735 Q4:2801 Q3:1 Q2:12 Q1:1446 |
| warmup | nano_q7e2_dkv | 690.9 | 1.11x | 0.05 | 3.43 | 44.3 | - | - | - |
| warmup | nano_q7e2_dslots | 620.8 | - | 0.07 | 3.85 | 45.3 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7e2_dkv_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 163 | 222 / 331 |
| nano_q7e2_dkv_docqa_c64 | 768344 | 645824 | 84.1% | 224 | 370 | 423 | 169 / 331 |
| nano_q7e2_dkv_fewshot_c16 | 140489 | 132320 | 94.2% | 63 | 68 | 0 | 84 / 331 |
| nano_q7e2_dkv_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 71 | 269 / 331 |
| nano_q7e2_dkv_specpchi | 1659661 | 1452672 | 87.5% | 591 | 826 | 657 | 169 / 331 |
| nano_q7e2_dslots_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q7e2_dslots_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q7e2_dslots_fewshot_c16 | 140489 | 131840 | 93.8% | 63 | 68 | 0 | 84 / 176 |
| nano_q7e2_dslots_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 164 | 176 / 176 |
| nano_q7e2_dslots_specpchi | 1659661 | 1453984 | 87.6% | 591 | 825 | 649 | 176 / 176 |

## What each server logged

### nano_q7e2_dkv

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 18880 blocks (302080 tokens, 16.13 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 3.8 s
```

### nano_q7e2_dslots

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 119.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 74.1 s
```

