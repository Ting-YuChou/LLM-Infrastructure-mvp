# Run q5b-20261205-000409-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 91 |
| download_bf16 | 0 | 100 |
| install_venv | 0 | 110 |
| nano_deps | 0 | 14 |
| tests | 0 | 526 |
| kbench | 0 | 154 |
| quality | 0 | 1303 |
| longctx | 0 | 422 |
| environment | 0 | 7 |

## Tests on the GPU

```text
101 passed in 524.58s (0:08:44)
```

## Positions past 8,192 (nano_q35.py longctx)

| checkpoint | length | chunks | ppl | ppl by position | decode vs prompt batches: top-1 | max abs logit diff | KL | greedy, graphs vs eager: same tokens |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B-AWQ-4bit | 16384 | 4 | 8.267 | 0-2048: 9.446, 2048-4096: 9.255, 4096-8192: 9.807, 8192-16384: 7.137 | 0.9902 | 3.836 | 0.000976 | 256 / 256 |
| Qwen3.5-9B-AWQ-4bit | 16384 | 4 | 8.272 | 0-2048: 9.432, 2048-4096: 9.241, 4096-8192: 9.813, 8192-16384: 7.148 | 0.9922 | 6.062 | 0.001438 | 256 / 256 |
| Qwen3.5-9B-AWQ-4bit | 16384 | 4 | 8.273 | 0-2048: 9.442, 2048-4096: 9.253, 4096-8192: 9.809, 8192-16384: 7.147 | 0.9907 | 4.639 | 0.000833 | 256 / 256 |
| Qwen3.5-9B-AWQ-4bit | 32768 | 1 | 7.226 | 0-2048: 7.175, 2048-4096: 10.161, 4096-8192: 9.602, 8192-16384: 4.849, 16384-32768: 7.880 | 0.9922 | 2.125 | 0.000735 | 256 / 256 |
| Qwen3.5-9B-AWQ-4bit | 32768 | 1 | 7.193 | 0-2048: 7.120, 2048-4096: 10.130, 4096-8192: 9.490, 8192-16384: 4.828, 16384-32768: 7.859 | 0.9932 | 7.594 | 0.001539 | 256 / 256 |
| Qwen3.5-9B-AWQ-4bit | 32768 | 1 | 7.218 | 0-2048: 7.166, 2048-4096: 10.167, 4096-8192: 9.581, 8192-16384: 4.847, 16384-32768: 7.869 | 0.9912 | 3.227 | 0.001102 | 256 / 256 |

## Quality (wikitext-2, teacher forced)

| label | checkpoint | perplexity | top-1 agreement |
|---|---|---|---|
| nano_w4a | Qwen3.5-9B-AWQ-4bit | 8.267 | reference |
| nano_w4a_kvfp8 | Qwen3.5-9B-AWQ-4bit | 8.272 | 98.31% vs nano_w4a |
| nano_w4a_kvint8 | Qwen3.5-9B-AWQ-4bit | 8.273 | 98.77% vs nano_w4a |
| nano_w4a | Qwen3.5-9B-AWQ-4bit | 7.226 | reference |
| nano_w4a_kvfp8 | Qwen3.5-9B-AWQ-4bit | 7.193 | 98.43% vs nano_w4a |
| nano_w4a_kvint8 | Qwen3.5-9B-AWQ-4bit | 7.218 | 98.76% vs nano_w4a |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 8.699 | reference |
| paged_w4a | Qwen3.5-9B-AWQ-4bit | 8.689 | 98.71% vs vllm_w4a |
| paged_w4a_kvfp8 | Qwen3.5-9B-AWQ-4bit | 8.688 | 98.20% vs vllm_w4a |
| paged_w4a_kvint8 | Qwen3.5-9B-AWQ-4bit | 8.689 | 98.59% vs vllm_w4a |

