# Run s16a-20261123-140926-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 106 |
| download_bf16 | 0 | 113 |
| download_w4a | 0 | 113 |
| install_sglang | 0 | 119 |
| nano_deps | 0 | 13 |
| tests | 1 | 1307 |
| kbench | 0 | 25 |
| nano | 0 | 272 |
| prefill | 0 | 84 |
| environment | 0 | 21 |
| summarize | 0 | 0 |

## Tests on the GPU

```text
1 failed, 273 passed, 1 warning in 1304.74s (0:21:44)
```

## nano_vllm against its own dequantized weights (the hf keys read: that reference)

| | |
|---|---|
| model | Qwen3.5-9B-AWQ-4bit |
| reference | dequant |
| hf_class | nano, dequantized weights |
| dtype | bfloat16 |
| positions | 2048 |
| top1_agreement | 0.989258 |
| max_abs_logit_diff | 5.574219 |
| mean_abs_logit_diff | 0.024104 |
| kl_hf_to_nano | 0.000681 |
| hf_forward_s | 1.960000 |
| nano_forward_s | 5.000000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.986979 |
| paged_triton_cuda_decode_top1 | 0.992188 |
| paged_triton_cuda_mean_abs_logit_diff | 0.027521 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.026522 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## nano_vllm against its own dequantized weights (the hf keys read: that reference)

| | |
|---|---|
| model | Qwen3.5-9B-AWQ-4bit |
| reference | dequant |
| hf_class | nano, dequantized weights |
| dtype | bfloat16 |
| positions | 2048 |
| top1_agreement | 0.989258 |
| max_abs_logit_diff | 5.574219 |
| mean_abs_logit_diff | 0.024104 |
| kl_hf_to_nano | 0.000681 |
| hf_forward_s | 1.930000 |
| nano_forward_s | 4.510000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.986979 |
| paged_triton_cuda_decode_top1 | 0.992188 |
| paged_triton_cuda_mean_abs_logit_diff | 0.028713 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.028609 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## The Gated DeltaNet prefill kernels alone (one layer, eager)

| value columns a program | num_warps | matches the reference, fp32 | bf16 |
|---|---|---|---|
| 8 | 1 | True | True |

The delta rule's CUDA kernel:

| state rows a thread | computing warps | moving warps | tokens a slot | matches the reference, fp32 | bf16 |
|---|---|---|---|---|---|
| 16 | 2 | 1 | 16 | True | True |
| 32 | 4 | 1 | 16 | True | True |

The chunked rule (kernels/gdn_chunk.py):

| value columns a scan program | prep warps | scan warps | precision | scan stages | matches the reference, fp32 | bf16 |
|---|---|---|---|---|---|---|
| fla (kernels/fla_gdn.py) | | | | | ValueError: FLA's kernels take the keys, values and outputs in bf16 or fp16, one dtype | True |

ms: the inputs' launches, the output norm's, then the rule's (with its output norm) per build (columns:warps; cuda rows:warps:movers:tokens; chunk columns:prep warps:scan warps:precision:stages; fla (vLLM): vLLM's chunk_gated_delta_rule, without the output norm)

| sequences | tokens | inputs | norm | 8:1 | cuda 16:2:1:16 | cuda 32:4:1:16 | chunk fla | fla (vLLM) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 0.117 | 0.046 | 1.093 | 0.709 | 0.804 | 0.419 | 0.717 |
| 1 | 2048 | 0.208 | 0.069 | 2.662 | 1.791 | 2.045 | 0.502 | 0.721 |
| 1 | 4352 | 0.406 | 0.128 | 5.502 | 3.694 | 4.206 | 0.980 | 0.819 |
| 2 | 2048 | 0.310 | 0.094 | 2.838 | 2.985 | 2.236 | 0.771 | 0.752 |
| 2 | 4352 | 0.630 | 0.203 | 6.070 | 6.317 | 4.737 | 1.569 | 1.280 |
| 4 | 2048 | 0.594 | 0.190 | 4.269 | 7.824 | 3.690 | 1.531 | 1.225 |
| 8 | 1024 | 0.596 | 0.191 | 4.016 | 5.126 | 3.723 | 1.469 | 1.230 |
| 16 | 272 | 0.328 | 0.101 | 2.035 | 2.778 | 1.772 | 0.869 | 0.773 |

Against the token-by-token rule from the same states (relative to the mean magnitude):

| sequences | tokens | build | output mean | output max | state mean | state max |
|---|---|---|---|---|---|---|
| 1 | 1024 | chunk fla | 0.003117 | 0.67349 | 0.002641 | 0.41625 |
| 1 | 1024 | fla (vLLM) |  |  | 0.002641 | 0.41625 |
| 1 | 2048 | chunk fla | 0.003113 | 1.07672 | 0.002649 | 0.26784 |
| 1 | 2048 | fla (vLLM) |  |  | 0.002649 | 0.26784 |
| 1 | 4352 | chunk fla | 0.00312 | 1.0779 | 0.002656 | 0.53231 |
| 1 | 4352 | fla (vLLM) |  |  | 0.002656 | 0.53231 |
| 2 | 2048 | chunk fla | 0.003115 | 1.07835 | 0.002691 | 0.66535 |
| 2 | 2048 | fla (vLLM) |  |  | 0.002692 | 0.66535 |
| 2 | 4352 | chunk fla | 0.003117 | 1.07892 | 0.002675 | 0.67965 |
| 2 | 4352 | fla (vLLM) |  |  | 0.002675 | 0.67965 |
| 4 | 2048 | chunk fla | 0.003112 | 1.07738 | 0.002646 | 0.64333 |
| 4 | 2048 | fla (vLLM) |  |  | 0.002646 | 0.64333 |
| 8 | 1024 | chunk fla | 0.003116 | 1.61666 | 0.002648 | 0.59722 |
| 8 | 1024 | fla (vLLM) |  |  | 0.002648 | 0.59722 |
| 16 | 272 | chunk fla | 0.003114 | 1.07784 | 0.002676 | 0.57181 |
| 16 | 272 | fla (vLLM) |  |  | 0.002676 | 0.57181 |

## Prefill (engine steps, one output token a prompt)

| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |
|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.100 | 10275 | 1 | 53733 |
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.088 | 11656 | 1 | 53725 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.100 | 10282 | 1 | 52541 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.088 | 11637 | 1 | 52402 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.389 | 11174 | 3 | 53725 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.351 | 12407 | 3 | 53725 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.363 | 11991 | 1 | 52541 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.315 | 13810 | 1 | 52402 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.549 | 11238 | 9 | 53390 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.360 | 12797 | 9 | 53390 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.349 | 12900 | 3 | 52007 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.210 | 14392 | 3 | 51815 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.350 | 12135 | 8 | 52209 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.220 | 13432 | 8 | 52209 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.176 | 13930 | 2 | 50825 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.073 | 15270 | 2 | 50610 |

The same rows' timed pass (every stage between synchronizes), exclusive ms:

| label | prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass | of the GEMMs: dequantizing | of the attention: its kernel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 5 | 18 | 4 | 4 | 8 | 5 | 4 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 5 | 12 | 4 | 4 | 8 | 5 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 5 | 18 | 4 | 4 | 8 | 5 | 4 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 5 | 12 | 4 | 4 | 8 | 5 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 303 | 17 | 75 | 11 | 29 | 25 | 17 | 14 | 38 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 303 | 17 | 39 | 12 | 29 | 25 | 17 | 15 | 38 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 256 | 11 | 72 | 4 | 21 | 13 | 11 | 9 | 19 | 18 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 259 | 10 | 24 | 4 | 22 | 13 | 11 | 9 | 19 | 18 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1184 | 55 | 292 | 35 | 105 | 80 | 60 | 50 | 172 | 82 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1192 | 55 | 126 | 37 | 106 | 82 | 62 | 51 | 174 | 83 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 963 | 38 | 231 | 12 | 81 | 45 | 40 | 31 | 58 | 68 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 977 | 38 | 89 | 12 | 82 | 45 | 41 | 31 | 58 | 69 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1096 | 50 | 224 | 31 | 45 | 72 | 55 | 45 | 153 | 25 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1097 | 49 | 110 | 31 | 45 | 72 | 55 | 47 | 153 | 25 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 887 | 34 | 181 | 8 | 28 | 37 | 35 | 28 | 39 | 18 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 892 | 34 | 78 | 8 | 29 | 37 | 36 | 28 | 39 | 18 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/16 | 6.67 | 6.67 | 150 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.21 ms; the host's own work 0.36 ms a step |

