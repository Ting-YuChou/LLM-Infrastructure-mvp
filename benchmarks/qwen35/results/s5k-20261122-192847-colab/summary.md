# Run s5k-20261122-192847-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| kbench | 0 | 92 |
| environment | 0 | 4 |

## The Gated DeltaNet prefill kernels alone (one layer, eager)

| value columns a program | num_warps | matches the reference, fp32 | bf16 |
|---|---|---|---|
| 4 | 1 | True | True |
| 8 | 1 | True | True |
| 16 | 1 | True | True |

The delta rule's CUDA kernel:

| state rows a thread | computing warps | moving warps | tokens a slot | matches the reference, fp32 | bf16 |
|---|---|---|---|---|---|
| 64 | 1 | 1 | 8 | True | True |
| 64 | 1 | 1 | 16 | True | True |
| 64 | 2 | 1 | 16 | True | True |
| 32 | 1 | 1 | 8 | True | True |
| 32 | 1 | 1 | 15 | True | True |
| 32 | 2 | 1 | 16 | True | True |
| 32 | 4 | 1 | 16 | True | True |
| 16 | 1 | 1 | 7 | True | True |
| 16 | 2 | 1 | 8 | True | True |
| 16 | 2 | 1 | 16 | True | True |
| 16 | 4 | 1 | 16 | True | True |

ms: the inputs' launches, the output norm's, then the rule's (with its output norm) per build (columns:warps; cuda rows:warps:movers:tokens)

| sequences | tokens | inputs | norm | 4:1 | 8:1 | 16:1 | cuda 16:1:1:7 | cuda 16:2:1:8 | cuda 16:2:1:16 | cuda 16:4:1:16 | cuda 32:1:1:8 | cuda 32:1:1:15 | cuda 32:2:1:16 | cuda 32:4:1:16 | cuda 64:1:1:8 | cuda 64:1:1:16 | cuda 64:2:1:16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 0.120 | 0.045 | 1.180 | 1.348 | 1.628 | 1.533 | 0.950 | 0.908 | 0.925 | 0.978 | 0.946 | 1.030 | 1.035 | 1.221 | 1.155 | 1.359 |
| 1 | 4352 | 0.326 | 0.100 | 3.913 | 4.581 | 5.514 | 5.177 | 3.096 | 2.962 | 3.017 | 3.194 | 3.060 | 3.358 | 3.374 | 4.013 | 3.791 | 4.421 |
| 2 | 4352 | 0.629 | 0.203 | 6.683 | 6.073 | 6.885 | 12.222 | 6.319 | 6.319 | 5.029 | 5.762 | 6.063 | 4.986 | 4.742 | 5.932 | 5.753 | 6.565 |
| 8 | 1024 | 0.595 | 0.191 | 5.591 | 4.022 | 3.599 | 6.749 | 5.136 | 5.128 | 4.217 | 4.449 | 4.790 | 3.900 | 3.727 | 4.481 | 4.242 | 5.197 |
| 16 | 272 | 0.331 | 0.103 | 3.320 | 2.039 | 1.773 | 3.594 | 2.740 | 2.786 | 2.264 | 2.300 | 2.542 | 2.070 | 1.777 | 2.322 | 2.210 | 2.593 |

