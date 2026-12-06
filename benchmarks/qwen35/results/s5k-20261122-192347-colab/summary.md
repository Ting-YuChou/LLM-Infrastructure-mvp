# Run s5k-20261122-192347-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| kbench | 0 | 85 |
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
| 64 | 1 | 1 | 4 | True | True |
| 64 | 1 | 1 | 8 | True | True |
| 64 | 1 | 1 | 16 | True | True |
| 64 | 1 | 1 | 25 | True | True |
| 64 | 2 | 1 | 16 | True | True |
| 32 | 1 | 1 | 4 | True | True |
| 32 | 1 | 1 | 8 | True | True |
| 32 | 1 | 1 | 15 | True | True |
| 32 | 2 | 1 | 16 | True | True |
| 16 | 4 | 1 | 16 | True | True |
| 16 | 2 | 1 | 8 | True | True |

ms: the inputs' launches, the output norm's, then the rule's (with its output norm) per build (columns:warps; cuda rows:warps:movers:tokens)

| sequences | tokens | inputs | norm | 4:1 | 8:1 | 16:1 | cuda 16:2:1:8 | cuda 16:4:1:16 | cuda 32:1:1:4 | cuda 32:1:1:8 | cuda 32:1:1:15 | cuda 32:2:1:16 | cuda 64:1:1:4 | cuda 64:1:1:8 | cuda 64:1:1:16 | cuda 64:1:1:25 | cuda 64:2:1:16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 0.120 | 0.042 | 1.180 | 1.348 | 1.629 | 1.414 | 1.522 | 1.566 | 1.483 | 1.467 | 1.541 | 1.512 | 1.077 | 0.964 | 1.578 | 1.069 |
| 1 | 4352 | 0.329 | 0.101 | 3.911 | 4.586 | 5.524 | 5.837 | 6.255 | 6.448 | 6.109 | 6.013 | 6.328 | 5.100 | 3.555 | 3.217 | 5.401 | 4.396 |
| 8 | 1024 | 0.601 | 0.191 | 5.642 | 4.023 | 3.597 | 10.175 | 9.251 | 10.420 | 9.584 | 10.267 | 8.806 | 6.132 | 4.317 | 4.012 | 6.714 | 5.163 |

