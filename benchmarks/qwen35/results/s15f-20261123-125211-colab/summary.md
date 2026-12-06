# Run s15f-20261123-125211-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 112 |
| install_venv | 0 | 116 |
| download_bf16 | 0 | 117 |
| install_sglang | 0 | 126 |
| nano_deps | 0 | 13 |
| tests | 1 | 488 |
| kbench | 0 | 12 |
| environment | 0 | 21 |

## Tests on the GPU

```text
2 failed, 20 passed in 486.10s (0:08:06)
```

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
| 32 | 4 | 4 | tf32 | 1 | False | True |

ms: the inputs' launches, the output norm's, then the rule's (with its output norm) per build (columns:warps; cuda rows:warps:movers:tokens; chunk columns:prep warps:scan warps:precision:stages; fla (vLLM): vLLM's chunk_gated_delta_rule, without the output norm)

| sequences | tokens | inputs | norm | 8:1 | cuda 16:2:1:16 | cuda 32:4:1:16 | chunk 32:4:4:tf32:1 |
|---|---|---|---|---|---|---|---|
| 1 | 1024 | 0.120 | 0.049 | 1.350 | 0.910 | 1.035 | 1.376 |
| 1 | 2048 | 0.207 | 0.073 | 2.674 | 1.796 | 2.047 | 2.752 |
| 1 | 4352 | 0.323 | 0.100 | 4.573 | 2.965 | 3.372 | 4.697 |
| 2 | 2048 | 0.305 | 0.095 | 2.843 | 2.985 | 2.236 | 4.319 |
| 2 | 4352 | 0.626 | 0.203 | 6.075 | 6.317 | 4.738 | 9.092 |
| 4 | 2048 | 0.591 | 0.191 | 4.275 | 7.834 | 3.687 | 8.684 |
| 8 | 1024 | 0.591 | 0.193 | 4.021 | 5.127 | 3.735 | 8.758 |
| 16 | 272 | 0.325 | 0.100 | 2.032 | 2.778 | 1.773 | 5.377 |

Against the token-by-token rule from the same states (relative to the mean magnitude):

| sequences | tokens | build | output mean | output max | state mean | state max |
|---|---|---|---|---|---|---|
| 1 | 1024 | chunk 32:4:4:tf32:1 | 0.002157 | 0.5388 | 0.001026 | 0.08441 |
| 1 | 2048 | chunk 32:4:4:tf32:1 | 0.002161 | 1.07672 | 0.001019 | 0.09291 |
| 1 | 4352 | chunk 32:4:4:tf32:1 | 0.002158 | 1.0779 | 0.001019 | 0.11435 |
| 2 | 2048 | chunk 32:4:4:tf32:1 | 0.002159 | 1.07835 | 0.001013 | 0.11034 |
| 2 | 4352 | chunk 32:4:4:tf32:1 | 0.002157 | 1.07892 | 0.001022 | 0.16625 |
| 4 | 2048 | chunk 32:4:4:tf32:1 | 0.002159 | 1.07738 | 0.00103 | 0.2014 |
| 8 | 1024 | chunk 32:4:4:tf32:1 | 0.002156 | 1.07777 | 0.001021 | 0.17211 |
| 16 | 272 | chunk 32:4:4:tf32:1 | 0.002155 | 1.07784 | 0.001023 | 0.19153 |

