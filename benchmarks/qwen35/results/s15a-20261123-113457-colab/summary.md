# Run s15a-20261123-113457-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 108 |
| download_w4a | 0 | 112 |
| download_bf16 | 0 | 113 |
| install_sglang | 0 | 120 |
| nano_deps | 0 | 13 |
| tests | 1 | 680 |
| kbench | 0 | 31 |
| nano | 0 | 268 |
| prefill | 0 | 81 |
| environment | 0 | 22 |
| summarize | 1 | 0 |

## Tests on the GPU

```text
5 failed, 271 passed, 1 warning in 677.72s (0:11:17)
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
| hf_forward_s | 1.990000 |
| nano_forward_s | 4.950000 |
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
| hf_forward_s | 1.950000 |
| nano_forward_s | 4.560000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.984375 |
| paged_triton_cuda_decode_top1 | 0.992188 |
| paged_triton_cuda_mean_abs_logit_diff | 0.027374 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.026868 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## The Gated DeltaNet prefill kernels alone (one layer, eager)

| value columns a program | num_warps | matches the reference, fp32 | bf16 |
|---|---|---|---|
| 8 | 1 | True | True |
| 16 | 1 | True | True |

The delta rule's CUDA kernel:

| state rows a thread | computing warps | moving warps | tokens a slot | matches the reference, fp32 | bf16 |
|---|---|---|---|---|---|
| 16 | 2 | 1 | 16 | True | True |
| 32 | 4 | 1 | 16 | True | True |

The chunked rule (kernels/gdn_chunk.py):

| value columns a scan program | prep warps | scan warps | precision | scan stages | matches the reference, fp32 | bf16 |
|---|---|---|---|---|---|---|
| 32 | 4 | 4 | tf32 | 1 | False | True |
| 32 | 4 | 4 | tf32 | 2 | False | True |
| 64 | 4 | 4 | tf32 | 1 | False | True |
| 32 | 4 | 4 | tf32x3 | 1 | True | True |
| 32 | 4 | 4 | ieee | 1 | True | True |

ms: the inputs' launches, the output norm's, then the rule's (with its output norm) per build (columns:warps; cuda rows:warps:movers:tokens; chunk columns:prep warps:scan warps:precision:stages; fla (vLLM): vLLM's chunk_gated_delta_rule, without the output norm)

| sequences | tokens | inputs | norm | 16:1 | 8:1 | cuda 16:2:1:16 | cuda 32:4:1:16 | chunk 32:4:4:ieee:1 | chunk 32:4:4:tf32:1 | chunk 32:4:4:tf32:2 | chunk 32:4:4:tf32x3:1 | chunk 64:4:4:tf32:1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 0.115 | 0.044 | 1.318 | 1.100 | 0.709 | 0.805 | 22.360 | 1.128 | 1.182 | 13.593 | 1.210 |
| 1 | 2048 | 0.164 | 0.056 | 2.607 | 2.162 | 1.401 | 1.594 | 44.457 | 2.254 | 2.338 | 25.992 | 2.391 |
| 1 | 4352 | 0.323 | 0.101 | 5.512 | 4.567 | 2.960 | 3.370 | 93.956 | 4.798 | 4.937 | 55.120 | 5.039 |
| 2 | 2048 | 0.307 | 0.097 | 3.197 | 2.843 | 2.987 | 2.237 | 85.300 | 4.400 | 4.420 | 48.881 | 4.540 |
| 2 | 4352 | 0.627 | 0.204 | 6.903 | 6.059 | 6.315 | 4.738 | 180.675 | 9.398 | 9.416 | 102.779 | 9.704 |
| 4 | 2048 | 0.592 | 0.191 | 4.395 | 4.270 | 7.837 | 3.688 | 164.438 | 8.800 | 8.845 | 92.058 | 9.503 |
| 8 | 1024 | 0.591 | 0.191 | 3.597 | 4.013 | 5.127 | 3.750 | 158.623 | 8.966 | 8.892 | 87.652 | 9.340 |
| 16 | 272 | 0.326 | 0.101 | 1.771 | 2.041 | 2.781 | 1.773 | 98.932 | 5.494 | 5.457 | 54.513 | 5.692 |

Against the token-by-token rule from the same states (relative to the mean magnitude):

| sequences | tokens | build | output mean | output max | state mean | state max |
|---|---|---|---|---|---|---|
| 1 | 1024 | chunk 32:4:4:tf32:1 | 0.002157 | 0.5388 | 0.001026 | 0.08441 |
| 1 | 1024 | chunk 32:4:4:tf32:2 | 0.002157 | 0.5388 | 0.001026 | 0.08441 |
| 1 | 1024 | chunk 64:4:4:tf32:1 | 0.002157 | 0.5388 | 0.001026 | 0.08441 |
| 1 | 1024 | chunk 32:4:4:tf32x3:1 | 1e-06 | 0.2694 | 1e-06 | 0.00025 |
| 1 | 1024 | chunk 32:4:4:ieee:1 | 1e-06 | 0.2694 | 1e-06 | 0.00025 |
| 1 | 2048 | chunk 32:4:4:tf32:1 | 0.002161 | 1.07672 | 0.001019 | 0.09291 |
| 1 | 2048 | chunk 32:4:4:tf32:2 | 0.002161 | 1.07672 | 0.001019 | 0.09291 |
| 1 | 2048 | chunk 64:4:4:tf32:1 | 0.002161 | 1.07672 | 0.001019 | 0.09291 |
| 1 | 2048 | chunk 32:4:4:tf32x3:1 | 1e-06 | 0.26918 | 1e-06 | 0.00015 |
| 1 | 2048 | chunk 32:4:4:ieee:1 | 1e-06 | 0.13459 | 1e-06 | 0.00015 |
| 1 | 4352 | chunk 32:4:4:tf32:1 | 0.002158 | 1.0779 | 0.001019 | 0.11435 |
| 1 | 4352 | chunk 32:4:4:tf32:2 | 0.002158 | 1.0779 | 0.001019 | 0.11435 |
| 1 | 4352 | chunk 64:4:4:tf32:1 | 0.002158 | 1.0779 | 0.001019 | 0.11435 |
| 1 | 4352 | chunk 32:4:4:tf32x3:1 | 1e-06 | 0.40421 | 1e-06 | 0.00021 |
| 1 | 4352 | chunk 32:4:4:ieee:1 | 1e-06 | 0.40421 | 1e-06 | 0.0002 |
| 2 | 2048 | chunk 32:4:4:tf32:1 | 0.002159 | 1.07835 | 0.001013 | 0.11034 |
| 2 | 2048 | chunk 32:4:4:tf32:2 | 0.002159 | 1.07835 | 0.001013 | 0.11034 |
| 2 | 2048 | chunk 64:4:4:tf32:1 | 0.002159 | 1.07835 | 0.001013 | 0.11034 |
| 2 | 2048 | chunk 32:4:4:tf32x3:1 | 1e-06 | 0.26959 | 1e-06 | 0.00039 |
| 2 | 2048 | chunk 32:4:4:ieee:1 | 1e-06 | 0.26959 | 1e-06 | 0.00039 |
| 2 | 4352 | chunk 32:4:4:tf32:1 | 0.002157 | 1.07892 | 0.001022 | 0.16625 |
| 2 | 4352 | chunk 32:4:4:tf32:2 | 0.002157 | 1.07892 | 0.001022 | 0.16625 |
| 2 | 4352 | chunk 64:4:4:tf32:1 | 0.002157 | 1.07892 | 0.001022 | 0.16625 |
| 2 | 4352 | chunk 32:4:4:tf32x3:1 | 1e-06 | 0.26973 | 1e-06 | 0.0003 |
| 2 | 4352 | chunk 32:4:4:ieee:1 | 1e-06 | 0.13486 | 1e-06 | 0.00032 |
| 4 | 2048 | chunk 32:4:4:tf32:1 | 0.002159 | 1.07738 | 0.00103 | 0.2014 |
| 4 | 2048 | chunk 32:4:4:tf32:2 | 0.002159 | 1.07738 | 0.00103 | 0.2014 |
| 4 | 2048 | chunk 64:4:4:tf32:1 | 0.002159 | 1.07738 | 0.00103 | 0.2014 |
| 4 | 2048 | chunk 32:4:4:tf32x3:1 | 1e-06 | 0.26934 | 1e-06 | 0.00043 |
| 4 | 2048 | chunk 32:4:4:ieee:1 | 1e-06 | 0.26934 | 1e-06 | 0.00043 |
| 8 | 1024 | chunk 32:4:4:tf32:1 | 0.002156 | 1.07777 | 0.001021 | 0.17211 |
| 8 | 1024 | chunk 32:4:4:tf32:2 | 0.002156 | 1.07777 | 0.001021 | 0.17211 |
| 8 | 1024 | chunk 64:4:4:tf32:1 | 0.002156 | 1.07777 | 0.001021 | 0.17211 |
| 8 | 1024 | chunk 32:4:4:tf32x3:1 | 1e-06 | 0.26944 | 1e-06 | 0.00032 |
| 8 | 1024 | chunk 32:4:4:ieee:1 | 1e-06 | 0.26944 | 1e-06 | 0.00033 |
| 16 | 272 | chunk 32:4:4:tf32:1 | 0.002155 | 1.07784 | 0.001023 | 0.19153 |
| 16 | 272 | chunk 32:4:4:tf32:2 | 0.002155 | 1.07784 | 0.001023 | 0.19153 |
| 16 | 272 | chunk 64:4:4:tf32:1 | 0.002155 | 1.07784 | 0.001023 | 0.19153 |
| 16 | 272 | chunk 32:4:4:tf32x3:1 | 1e-06 | 0.53892 | 0.0 | 0.00014 |
| 16 | 272 | chunk 32:4:4:ieee:1 | 1e-06 | 0.53892 | 0.0 | 0.00014 |

## Prefill (engine steps, one output token a prompt)

| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |
|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.100 | 10262 | 1 | 53733 |
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.109 | 9352 | 1 | 52833 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.100 | 10280 | 1 | 51649 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.110 | 9344 | 1 | 51446 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.392 | 11099 | 3 | 52833 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.433 | 10053 | 3 | 52829 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.368 | 11840 | 1 | 51645 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 0.405 | 10754 | 1 | 51442 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.564 | 11129 | 9 | 52494 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.717 | 10138 | 9 | 52494 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.366 | 12748 | 3 | 51111 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.572 | 11074 | 3 | 50854 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.370 | 11957 | 8 | 51313 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.560 | 10505 | 8 | 51313 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.196 | 13699 | 2 | 49929 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1.421 | 11531 | 2 | 49673 |

The same rows' timed pass (every stage between synchronizes), exclusive ms:

| label | prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass | of the GEMMs: dequantizing | of the attention: its kernel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 6 | 18 | 4 | 5 | 8 | 5 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 89 | 5 | 29 | 4 | 4 | 8 | 6 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 5 | 18 | 4 | 4 | 8 | 5 | 4 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 88 | 5 | 29 | 4 | 4 | 8 | 5 | 4 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 303 | 17 | 75 | 11 | 29 | 25 | 18 | 14 | 39 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 302 | 17 | 123 | 12 | 28 | 25 | 18 | 15 | 38 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 259 | 11 | 73 | 4 | 22 | 13 | 11 | 9 | 20 | 18 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 257 | 10 | 117 | 4 | 22 | 13 | 11 | 9 | 20 | 18 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1188 | 56 | 293 | 36 | 108 | 81 | 62 | 51 | 173 | 84 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1185 | 55 | 477 | 35 | 106 | 80 | 60 | 50 | 173 | 83 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 978 | 39 | 235 | 13 | 83 | 45 | 41 | 31 | 59 | 69 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 972 | 39 | 463 | 14 | 82 | 48 | 42 | 32 | 60 | 69 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1097 | 50 | 224 | 31 | 45 | 71 | 55 | 46 | 153 | 25 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 1099 | 50 | 447 | 31 | 46 | 72 | 55 | 49 | 154 | 25 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | rule 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 902 | 35 | 185 | 9 | 29 | 38 | 36 | 28 | 39 | 18 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | chunk 8:1, 1+ 16:2:1:16 2+ 32:4:1:16 4+ triton | 883 | 34 | 440 | 9 | 29 | 38 | 36 | 28 | 39 | 18 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/16 | 6.69 | 6.68 | 150 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.11 ms; the host's own work 0.38 ms a step |

