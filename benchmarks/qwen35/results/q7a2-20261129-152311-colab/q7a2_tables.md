# Q7 tables: q7a2-20261129-152311-colab

## Offline decode at long contexts (w4a, async, ms a step)

| batch | prompt | nano mean | nano p50 | vLLM mean | vLLM p50 | vLLM steps | nano / vLLM (p50) |
|---|---|---|---|---|---|---|---|
| 1 | 4096 | 6.18 | 6.17 | 6.54 | 6.56 | 254 | 0.94 |
| 1 | 16384 | 6.54 | 6.53 | 6.87 | 6.89 | 254 | 0.95 |
| 1 | 32768 | 6.99 | 6.96 | 7.32 | 7.30 | 254 | 0.95 |
| 16 | 8192 | 10.67 | 10.66 | 11.07 | 11.06 | 254 | 0.96 |
| 16 | 16384 | 13.65 | 13.62 | 14.06 | 14.04 | 254 | 0.97 |
| 32 | 8192 | 15.57 | 15.55 | 15.93 | 15.88 | 254 | 0.98 |
| 64 | 4096 | 19.76 | 19.75 | 21.13 | 21.11 | 254 | 0.94 |

## W4: long outputs (1,024-token prompts, --ignore-eos, greedy)

Each cell: nano / nano ckpt16 (c64 only) / vLLM / SGLang. **Bold**: the best opponent beats nano's best.

| level | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | preemptions |
|---|---|---|---|---|---|---|---|

Requests SGLang retracted (its log's #retracted_reqs, all levels): —

## W4: ms a token by output position (long_positions.py)

## Every W4 loss (nano's best server, and nano's default where it is not the best, against the best opponent)

| nano | level | metric | nano | opponent | who | worse by | winner's tok/s, TTFT p50 (nano default's) |
|---|---|---|---|---|---|---|---|
| — | — | none | | | | | |

## Positions past 8,192 (nano_q35.py longctx; vLLM on the same chunks)

