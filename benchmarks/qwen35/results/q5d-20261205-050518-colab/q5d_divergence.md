# Where the greedy texts fork: q5d-20261205-050518-colab

## GSM8K (thinking off): 1319 problems, greedy, c=64

| right or wrong (vLLM bf16, nano bf16, nano int8) | problems |
|---|---|
| right, right, right | 1231 |
| wrong, wrong, wrong | 53 |
| right, right, wrong | 11 |
| right, wrong, right | 10 |
| wrong, right, right | 6 |
| right, wrong, wrong | 4 |
| wrong, wrong, right | 3 |
| wrong, right, wrong | 1 |

- the only one wrong (vLLM bf16, nano bf16, nano int8): [6, 10, 11], exact p 0.473 against equal chances
- the only one right: [4, 1, 3], exact p 0.552
- both nano runs against vLLM bf16 (the engine, whichever cache): nano right on 6, vLLM right on 4, p 0.754

| b against a | identical texts | forked | first fork, tokens p25 / p50 / p75 | one fork every (tokens) | forks that changed the score | b - a | largest gap 95% of equal pairs show |
|---|---|---|---|---|---|---|---|
| the T2 gate: nano int8 against vLLM bf16 | 576 / 1319 | 743 | 45 / 111 / 226 | 412 | 24 (3.2%) | -6 (-0.45 pp, p 0.307) | ±10 (0.76 pp) |
| the engines: nano bf16 against vLLM bf16 | 660 / 1319 | 659 | 48 / 122 / 240 | 505 | 21 (3.2%) | -7 (-0.53 pp, p 0.189) | ±9 (0.68 pp) |
| the cache alone: nano int8 against nano bf16 | 589 / 1319 | 730 | 42 / 112 / 226 | 427 | 25 (3.4%) | +1 (+0.08 pp, p 1.000) | ±9 (0.68 pp) |

**The problems vLLM bf16 and nano bf16 split** (fork: the first token their texts differ at, in vLLM bf16's tokens)

| # | reference | vLLM bf16 | nano bf16 | nano int8 | fork at token | right |
|---|---|---|---|---|---|---|
| 12 | 13 | 12 (boxed, 539 tokens) | 13 (boxed, 899 tokens) | right | 99 | nano bf16 |
| 139 | 70 | 70 (boxed, 1583 tokens) | 2 (last_number, 2048 tokens, at the cap) | right | 0 | vLLM bf16 |
| 163 | 50 | 50 (boxed, 403 tokens) | 54 (boxed, 357 tokens) | right | 32 | vLLM bf16 |
| 197 | 6277 | 6277 (boxed, 418 tokens) | 16277 (boxed, 486 tokens) | wrong | 22 | vLLM bf16 |
| 241 | 6 | 6 (boxed, 382 tokens) | 3 (boxed, 468 tokens) | right | 7 | vLLM bf16 |
| 245 | 7 | 7 (last_number, 2048 tokens, at the cap) | 14 (last_number, 2048 tokens, at the cap) | wrong | 171 | vLLM bf16 |
| 301 | 8 | 8 (boxed, 1309 tokens) | 32 (last_number, 2048 tokens, at the cap) | right | 119 | vLLM bf16 |
| 434 | 5 | 5.06 (last_number, 2048 tokens, at the cap) | 5 (boxed, 539 tokens) | right | 0 | nano bf16 |
| 511 | 110 | 50 (boxed, 238 tokens) | 110 (boxed, 255 tokens) | right | 17 | nano bf16 |
| 534 | 300 | 1 (last_number, 2048 tokens, at the cap) | 300 (last_number, 2048 tokens, at the cap) | wrong | 313 | nano bf16 |
| 539 | 35 | 35 (boxed, 1268 tokens) | 60 (last_number, 2048 tokens, at the cap) | right | 326 | vLLM bf16 |
| 752 | 240 | 300 (boxed, 284 tokens) | 240 (boxed, 311 tokens) | right | 38 | nano bf16 |
| 754 | 89 | 89 (boxed, 1329 tokens) | 107 (boxed, 659 tokens) | right | 22 | vLLM bf16 |
| 796 | 2880000 | 2880000 (last_number, 2048 tokens, at the cap) | 260 (last_number, 2048 tokens, at the cap) | wrong | 49 | vLLM bf16 |
| 809 | 50 | 50 (last_number, 2048 tokens, at the cap) | 150 (last_number, 2048 tokens, at the cap) | wrong | 59 | vLLM bf16 |
| 858 | 3430 | 3430 (boxed, 876 tokens) | 490 (last_number, 2048 tokens, at the cap) | right | 171 | vLLM bf16 |
| 943 | 50 | 50 (boxed, 2048 tokens, at the cap) | 40 (last_number, 2048 tokens, at the cap) | right | 83 | vLLM bf16 |
| 953 | 452 | 452 (boxed, 915 tokens) | 23 (boxed, 1755 tokens) | right | 170 | vLLM bf16 |
| 960 | 11 | 11 (boxed, 768 tokens) | 31 (last_number, 2048 tokens, at the cap) | right | 164 | vLLM bf16 |
| 1070 | 18 | 12 (boxed, 450 tokens) | 18 (boxed, 800 tokens) | right | 31 | nano bf16 |
| 1227 | 66 | 5 (boxed, 1052 tokens) | 66 (boxed, 646 tokens) | right | 235 | nano bf16 |

- lost: vLLM bf16 7 (2 at the cap), nano bf16 14 (9 at the cap)
- at the cap: vLLM bf16 23, nano bf16 29, nano int8 22; only nano bf16 11, only vLLM bf16 5, p 0.210

## W2b texts kept by 41 runs (random-token prompts, seed 0, greedy, --ignore-eos, 128 tokens, c=16)

| engines | pairs of runs | identical texts, share min / median / max | one fork every (tokens) min / median / max |
|---|---|---|---|
| nano - nano | 465 | 0.61 / 0.68 / 0.81 | 239 / 317 / 583 |
| nano - sglang | 93 | 0.62 / 0.67 / 0.72 | 250 / 298 / 371 |
| nano - vllm | 217 | 0.57 / 0.62 / 0.68 | 213 / 256 / 319 |
| sglang - sglang | 3 | 0.66 / 0.69 / 0.72 | 291 / 326 / 366 |
| sglang - vllm | 21 | 0.59 / 0.62 / 0.66 | 238 / 264 / 302 |
| vllm - vllm | 21 | 0.64 / 0.69 / 0.85 | 271 / 329 / 756 |

| vLLM run | vLLM run | identical texts | one fork every (tokens) |
|---|---|---|---|
| q6:vllm_q6 | s11:vllm_w4a | 130 / 192 | 307 |
| q6:vllm_q6 | s13:vllm_w4a | 133 / 192 | 329 |
| q6:vllm_q6 | s16b:vllm_w4a | 131 / 192 | 318 |
| q6:vllm_q6 | s16d:vllm_w4a | 126 / 192 | 291 |
| q6:vllm_q6 | s17:vllm_w4a | 133 / 192 | 325 |
| q6:vllm_q6 | s18:vllm_w4a | 133 / 192 | 337 |
| s11:vllm_w4a | s13:vllm_w4a | 163 / 192 | 756 |
| s11:vllm_w4a | s16b:vllm_w4a | 145 / 192 | 431 |
| s11:vllm_w4a | s16d:vllm_w4a | 151 / 192 | 509 |
| s11:vllm_w4a | s17:vllm_w4a | 129 / 192 | 302 |
| s11:vllm_w4a | s18:vllm_w4a | 158 / 192 | 639 |
| s13:vllm_w4a | s16b:vllm_w4a | 138 / 192 | 371 |
| s13:vllm_w4a | s16d:vllm_w4a | 160 / 192 | 701 |
| s13:vllm_w4a | s17:vllm_w4a | 129 / 192 | 292 |
| s13:vllm_w4a | s18:vllm_w4a | 154 / 192 | 574 |
| s16b:vllm_w4a | s16d:vllm_w4a | 132 / 192 | 327 |
| s16b:vllm_w4a | s17:vllm_w4a | 123 / 192 | 273 |
| s16b:vllm_w4a | s18:vllm_w4a | 138 / 192 | 374 |
| s16d:vllm_w4a | s17:vllm_w4a | 123 / 192 | 271 |
| s16d:vllm_w4a | s18:vllm_w4a | 151 / 192 | 510 |
| s17:vllm_w4a | s18:vllm_w4a | 126 / 192 | 286 |

