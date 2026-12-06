# Q0 run offline-20261121-105600-colab

## Steps

| step | exit | seconds |
|---|---|---|
| offline | 0 | 483 |
| nsys | 0 | 308 |
| ncu | 0 | 689 |
| environment | 0 | 16 |

## Offline decode (vLLM engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| ncu_vllm_w4a_b1 | Qwen3.5-9B-AWQ-4bit | 1 | 128/32 | 39.61 | 39.42 | 25 | engine_step |
| nsys_vllm_w4a_b1 | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.41 | 6.41 | 156 | engine_step |
| nsys_vllm_w4a_b64 | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 16.34 | 16.39 | 3916 | engine_step |
| nsys_vllm_bf16_b1 | Qwen3.5-9B | 1 | 128/256 | 13.71 | 13.71 | 73 | engine_step |
| nsys_vllm_bf16_b64 | Qwen3.5-9B | 64 | 1024/256 | 20.85 | 20.87 | 3070 | engine_step |
| vllm_bf16 | Qwen3.5-9B | 1 | 128/256 | 13.74 | 13.75 | 73 | engine_step |
| vllm_bf16 | Qwen3.5-9B | 16 | 1024/256 | 15.09 | 15.12 | 1061 | engine_step |
| vllm_bf16 | Qwen3.5-9B | 64 | 1024/256 | 20.85 | 20.89 | 3070 | engine_step |
| vllm_bf16 | Qwen3.5-9B | 128 | 1024/256 | 28.95 | 29.41 | 4421 | engine_step |
| vllm_bf16 | Qwen3.5-9B | 256 | 512/256 | 23.34 | 24.52 | 10969 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.42 | 6.42 | 156 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.49 | 8.49 | 1885 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 16.36 | 16.39 | 3913 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 27.05 | 27.25 | 4732 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 256 | 512/256 | 46.19 | 46.58 | 5542 | engine_step |
| vllm_w4b | Qwen3.5-9B-AWQ | 1 | 128/256 | 8.71 | 8.71 | 115 | engine_step |
| vllm_w4b | Qwen3.5-9B-AWQ | 16 | 1024/256 | 10.40 | 10.42 | 1538 | engine_step |
| vllm_w4b | Qwen3.5-9B-AWQ | 64 | 1024/256 | 17.54 | 17.58 | 3649 | engine_step |
| vllm_w4b | Qwen3.5-9B-AWQ | 128 | 1024/256 | 27.93 | 28.14 | 4583 | engine_step |
| vllm_w4b | Qwen3.5-9B-AWQ | 256 | 512/256 | 34.23 | 44.41 | 7479 | engine_step |

