# Run s15f-20261123-130540-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 98 |
| download_bf16 | 0 | 105 |
| install_venv | 0 | 174 |
| install_sglang | 0 | 185 |
| nano_deps | 0 | 13 |
| tests | 0 | 130 |
| kbench | 0 | 124 |
| environment | 0 | 20 |
| summarize | 0 | 1 |

## Tests on the GPU

```text
2 passed in 127.91s (0:02:07)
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

| sequences | tokens | inputs | norm | 8:1 | cuda 16:2:1:16 | cuda 32:4:1:16 | chunk 32:4:4:tf32:1 | fla (vLLM) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 0.121 | 0.038 | 1.350 | 0.909 | 1.037 | 1.377 | 0.749 |
| 1 | 2048 | 0.163 | 0.055 | 2.160 | 1.401 | 1.594 | 2.223 | 0.740 |
| 1 | 4352 | 0.323 | 0.104 | 4.563 | 2.962 | 3.372 | 4.751 | 0.789 |
| 2 | 2048 | 0.305 | 0.094 | 2.844 | 2.984 | 2.236 | 4.322 | 0.754 |
| 2 | 4352 | 0.626 | 0.203 | 6.066 | 6.314 | 4.734 | 9.284 | 1.301 |
| 4 | 2048 | 0.592 | 0.191 | 4.267 | 7.815 | 3.690 | 8.672 | 1.288 |
| 8 | 1024 | 0.593 | 0.190 | 4.013 | 5.125 | 3.723 | 8.859 | 1.221 |
| 16 | 272 | 0.326 | 0.100 | 2.031 | 2.776 | 1.773 | 5.407 | 0.775 |

Against the token-by-token rule from the same states (relative to the mean magnitude):

| sequences | tokens | build | output mean | output max | state mean | state max |
|---|---|---|---|---|---|---|
| 1 | 1024 | chunk 32:4:4:tf32:1 | 0.002157 | 0.5388 | 0.001026 | 0.08441 |
| 1 | 1024 | fla (vLLM) |  |  | 0.002641 | 0.41625 |
| 1 | 2048 | chunk 32:4:4:tf32:1 | 0.002161 | 1.07672 | 0.001019 | 0.09291 |
| 1 | 2048 | fla (vLLM) |  |  | 0.002649 | 0.26784 |
| 1 | 4352 | chunk 32:4:4:tf32:1 | 0.002158 | 1.0779 | 0.001019 | 0.11435 |
| 1 | 4352 | fla (vLLM) |  |  | 0.002656 | 0.53231 |
| 2 | 2048 | chunk 32:4:4:tf32:1 | 0.002159 | 1.07835 | 0.001013 | 0.11034 |
| 2 | 2048 | fla (vLLM) |  |  | 0.002692 | 0.66535 |
| 2 | 4352 | chunk 32:4:4:tf32:1 | 0.002157 | 1.07892 | 0.001022 | 0.16625 |
| 2 | 4352 | fla (vLLM) |  |  | 0.002675 | 0.67965 |
| 4 | 2048 | chunk 32:4:4:tf32:1 | 0.002159 | 1.07738 | 0.00103 | 0.2014 |
| 4 | 2048 | fla (vLLM) |  |  | 0.002646 | 0.64333 |
| 8 | 1024 | chunk 32:4:4:tf32:1 | 0.002156 | 1.07777 | 0.001021 | 0.17211 |
| 8 | 1024 | fla (vLLM) |  |  | 0.002648 | 0.59722 |
| 16 | 272 | chunk 32:4:4:tf32:1 | 0.002155 | 1.07784 | 0.001023 | 0.19153 |
| 16 | 272 | fla (vLLM) |  |  | 0.002676 | 0.57181 |

