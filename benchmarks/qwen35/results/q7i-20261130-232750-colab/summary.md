# Run q7i-20261130-232750-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 92 |
| download_w4a | 0 | 100 |
| download_bf16 | 0 | 101 |
| nano_deps | 0 | 14 |
| tests | 0 | 1304 |
| kbench | 0 | 166 |
| environment | 0 | 7 |

## Tests on the GPU

```text
377 passed in 1301.99s (0:21:41)
```

## The speculative step's block attention alone: the target's 8 layers as one CUDA graph

ms a step by launch (config/order; batch: the grid as it has always launched, rows: rows_first); KV MB: what the layers have to read once; GB/s: that over the fastest time

| sequences | block | context | KV MB | model/batch | model/rows | model+e/batch | model+e/rows | tuned-e/batch | tuned-e/rows | tuned/batch | tuned/rows | fastest | GB/s | largest diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 256 | 8.4 | 0.182 | 0.212 | 0.179 | 0.175 | 0.214 | 0.212 | 0.179 | 0.175 | tuned/rows | 48 | 0.0000 |
| 1 | 6 | 512 | 16.8 | 0.165 | 0.182 | 0.147 | 0.147 | 0.182 | 0.182 | 0.147 | 0.147 | model+e/batch | 114 | 0.0000 |
| 1 | 16 | 14136 | 463.2 | 1.063 | 1.073 | 1.058 | 1.033 | 1.218 | 1.250 | 1.228 | 1.204 | model+e/rows | 448 | 0.0000 |
| 4 | 16 | 256 | 33.6 | 0.193 | 0.221 | 0.161 | 0.254 | 0.350 | 0.403 | 0.304 | 0.353 | model+e/batch | 209 | 0.0000 |
| 4 | 16 | 1024 spread | 134.2 | 0.394 | 0.371 | 0.381 | 0.350 | 0.466 | 0.485 | 0.425 | 0.421 | model+e/rows | 383 | 0.0010 |
| 4 | 6 | 512 | 67.1 | 0.182 | 0.235 | 0.206 | 0.212 | 0.251 | 0.289 | 0.207 | 0.247 | model/batch | 368 | 0.0000 |
| 4 | 16 | 12864 spread | 1686.1 | 2.907 | 3.048 | 2.888 | 3.077 | 2.710 | 2.810 | 2.681 | 2.813 | tuned/batch | 629 | 0.0005 |
| 8 | 16 | 512 spread | 134.2 | 0.403 | 0.378 | 0.399 | 0.381 | 0.455 | 0.477 | 0.418 | 0.418 | model/rows | 355 | 0.0020 |
| 8 | 16 | 2048 spread | 536.9 | 1.097 | 1.093 | 1.101 | 1.108 | 1.093 | 1.115 | 1.086 | 1.115 | tuned/batch | 494 | 0.0010 |
| 16 | 16 | 64 | 33.6 | 0.224 | 0.286 | 0.272 | 0.275 | 0.369 | 0.387 | 0.337 | 0.349 | model/batch | 150 | 0.0000 |
| 16 | 16 | 256 | 134.2 | 0.405 | 0.406 | 0.419 | 0.411 | 0.468 | 0.488 | 0.438 | 0.442 | model/batch | 331 | 0.0000 |
| 16 | 6 | 512 spread | 268.4 | 0.461 | 0.468 | 0.460 | 0.470 | 0.531 | 0.537 | 0.531 | 0.545 | model+e/batch | 583 | 0.0020 |
| 16 | 16 | 7168 spread | 3758.1 | 8.987 | 6.702 | 8.993 | 6.742 | 10.031 | 5.652 | 10.016 | 5.689 | tuned-e/rows | 665 | 0.0005 |
| 32 | 16 | 512 spread | 536.9 | 1.508 | 1.050 | 1.521 | 1.095 | 1.605 | 1.135 | 1.687 | 1.414 | model/rows | 511 | 0.0020 |
| 64 | 6 | 512 spread | 1073.7 | 1.961 | 1.283 | 1.960 | 1.284 | 1.960 | 1.280 | 1.961 | 1.283 | tuned-e/rows | 838 | 0.0000 |

## The speculative step's block attention alone: the drafter's 6 layers as one CUDA graph

ms a step by launch (config/order; batch: the grid as it has always launched, rows: rows_first); KV MB: what the layers have to read once; GB/s: that over the fastest time

| sequences | block | context | KV MB | model/batch | model/rows | model+e/batch | model+e/rows | tuned-e/batch | tuned-e/rows | tuned/batch | tuned/rows | fastest | GB/s | largest diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 256 | 6.3 | 0.089 | 0.132 | 0.099 | 0.120 | 0.136 | 0.137 | 0.116 | 0.116 | model/batch | 71 | 0.0000 |
| 1 | 6 | 512 | 12.6 | 0.104 | 0.105 | 0.091 | 0.091 | 0.103 | 0.103 | 0.090 | 0.091 | tuned/batch | 140 | 0.0000 |
| 1 | 16 | 14136 | 142.1 | 0.327 | 0.349 | 0.316 | 0.329 | 0.295 | 0.328 | 0.291 | 0.316 | tuned/batch | 488 | 0.0000 |
| 4 | 16 | 256 | 25.2 | 0.144 | 0.127 | 0.139 | 0.139 | 0.145 | 0.167 | 0.133 | 0.156 | model/rows | 198 | 0.0000 |
| 4 | 16 | 1024 spread | 100.7 | 0.282 | 0.288 | 0.284 | 0.287 | 0.307 | 0.274 | 0.303 | 0.268 | tuned/rows | 376 | 0.0000 |
| 4 | 6 | 512 | 50.3 | 0.114 | 0.126 | 0.130 | 0.127 | 0.132 | 0.132 | 0.133 | 0.133 | model/batch | 443 | 0.0000 |
| 4 | 16 | 12864 spread | 547.5 | 0.876 | 0.929 | 1.057 | 1.156 | 0.963 | 0.955 | 0.961 | 0.948 | model/batch | 625 | 0.0000 |
| 8 | 16 | 512 spread | 100.7 | 0.245 | 0.296 | 0.299 | 0.298 | 0.288 | 0.283 | 0.285 | 0.277 | model/batch | 411 | 0.0000 |
| 8 | 16 | 2048 spread | 402.7 | 0.771 | 0.710 | 0.771 | 0.708 | 0.664 | 0.649 | 0.675 | 0.782 | tuned-e/rows | 621 | 0.0000 |
| 16 | 16 | 64 | 25.2 | 0.098 | 0.109 | 0.116 | 0.108 | 0.099 | 0.098 | 0.098 | 0.098 | model/batch | 257 | 0.0000 |
| 16 | 16 | 256 | 100.7 | 0.254 | 0.244 | 0.253 | 0.243 | 0.201 | 0.203 | 0.200 | 0.202 | tuned/batch | 504 | 0.0000 |
| 16 | 6 | 512 spread | 201.3 | 0.338 | 0.313 | 0.340 | 0.314 | 0.345 | 0.333 | 0.345 | 0.332 | model/rows | 642 | 0.0000 |
| 16 | 16 | 7168 spread | 1805.1 | 3.073 | 2.737 | 3.070 | 2.738 | 2.188 | 2.197 | 2.188 | 2.197 | tuned-e/batch | 825 | 0.0000 |
| 32 | 16 | 512 spread | 402.7 | 1.087 | 0.588 | 1.085 | 0.588 | 0.564 | 0.580 | 0.566 | 0.590 | tuned-e/batch | 714 | 0.0000 |
| 64 | 6 | 512 spread | 805.3 | 0.750 | 0.715 | 0.748 | 0.714 | 0.751 | 0.715 | 0.750 | 0.715 | model+e/rows | 1128 | 0.0000 |

