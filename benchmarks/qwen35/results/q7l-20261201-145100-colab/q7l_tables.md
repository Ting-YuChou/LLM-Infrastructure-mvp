# Q7l: fast_stream_output on and off (q7l-20261201-145100-colab)

## The servers' own lines

- nano_q7l_on: INFO:__main__:nano-vLLM event loop: uvloop.Loop; INFO:src.serving.nano_vllm.engine:nano-vLLM fast stream output: on, detokenizing through the tokenizers backend; compile warnings 0
- nano_q7l_off: INFO:__main__:nano-vLLM event loop: uvloop.Loop; compile warnings 0

## humrep: humaneval, rounds of c=16 and c=64

Mean of the rounds ± its standard error (ms; tok/s for throughput); on − off and its standard error.

| c | metric | on | off | on − off |
|---|---|---|---|---|
| 16 | TTFT p50 | 68.2 ± 2.3 | 63.7 ± 3.5 | +4.5 ± 4.1 |
| 16 | TTFT p99 | 118.2 ± 17.7 | 117.6 ± 17.1 | +0.6 ± 24.6 |
| 16 | E2EL p50 | 814 ± 30 | 801 ± 27 | +12 ± 40 |
| 16 | TPOT p50 | 3.54 ± 0.14 | 3.51 ± 0.13 | +0.04 ± 0.19 |
| 16 | ITL p99 | 40.5 ± 1.1 | 41.4 ± 1.4 | -0.9 ± 1.8 |
| 16 | tok/s | 3,755 ± 99 | 3,781 ± 102 | -27 ± 142 |
| 64 | TTFT p50 | 139.6 ± 8.0 | 141.0 ± 8.2 | -1.4 ± 11.5 |
| 64 | TTFT p99 | 300.6 ± 54.1 | 316.2 ± 54.2 | -15.7 ± 76.6 |
| 64 | E2EL p50 | 2,320 ± 60 | 2,328 ± 57 | -8 ± 83 |
| 64 | TPOT p50 | 10.40 ± 0.26 | 10.36 ± 0.26 | +0.03 ± 0.37 |
| 64 | ITL p99 | 71.8 ± 6.0 | 72.2 ± 5.9 | -0.4 ± 8.4 |
| 64 | tok/s | 5,189 ± 115 | 5,194 ± 114 | -5 ± 162 |

Each round's TTFT p50 (ms), in the order they ran:

| c | on | off |
|---|---|---|
| 16 | 82.8, 67.8, 71.3, 64.8, 64.1, 62.3, 65.0, 67.2 | 87.3, 64.4, 59.1, 59.2, 59.9, 58.2, 61.6, 59.4 |
| 64 | 192.1, 125.8, 130.9, 142.8, 145.1, 121.7, 129.6, 129.1 | 190.3, 135.5, 140.1, 112.7, 149.4, 143.6, 136.0, 120.5 |

Rounds: on 8 + 8, off 8 + 8.

## think16: long reasoning at c=16

| metric | on | off | on / off |
|---|---|---|---|
| TTFT p50 | 159.5 | 180.2 | 0.885 |
| TTFT p99 | 204.3 | 203.3 | 1.005 |
| E2EL p50 | 56,870 | 60,538 | 0.939 |
| TPOT p50 | 4.43 | 4.32 | 1.027 |
| ITL p99 | 45.3 | 44.8 | 1.011 |
| tok/s | 3,113 | 3,074 | 1.013 |

The client's chunk gaps by output position (ms; p50 is a gap inside one message's tokens):

| positions | on p50 | off p50 | on p90 | off p90 | on p99 | off p99 |
|---|---|---|---|---|---|---|
| 0–2,048 | 0.037 | 0.058 | 18.7 | 18.8 | 44.2 | 45.1 |
| 2,048–4,096 | 0.037 | 0.058 | 20.5 | 20.4 | 44.8 | 44.5 |
| 4,096–8,192 | 0.036 | 0.060 | 22.9 | 22.2 | 45.7 | 44.8 |
| 8,192–16,384 | 0.036 | 0.059 | 18.6 | 20.2 | 45.3 | 44.7 |

## The frontend's step trace

Pooled over a workload's runs. A message's time: dispatch to streamed (ms), and per output (µs, the sum over
the sum of outputs). Lag: the reader thread's message to its dispatch on the loop. Waited: new requests whose
handler started within 2 ms after a message's tokens were streamed, and how long after
that message's dispatch (ms). TTFT at the frontend: received to first token (ms).

| workload | setting | runs | messages | outputs p50 | time p50 | p90 | max | µs/output | lag p50 | p90 | waited | p50 | p90 | frontend TTFT p50 | p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warm-up | on | 2 | 95 | 9 | 0.58 | 1.38 | 3.3 | 68.7 | 0.08 | 0.11 | 18/32 | 2.6 | 3.3 | 54.4 | 132.5 |
| warm-up | off | 2 | 95 | 9 | 0.80 | 1.58 | 3.4 | 83.7 | 0.07 | 0.08 | 24/32 | 2.3 | 2.8 | 50.3 | 100.8 |
| humaneval c16 | on | 8 | 987 | 92 | 3.80 | 7.86 | 14.6 | 41.3 | 0.08 | 0.11 | 377/512 | 6.5 | 10.3 | 55.8 | 92.9 |
| humaneval c16 | off | 8 | 971 | 93 | 6.05 | 11.18 | 17.2 | 60.5 | 0.08 | 0.10 | 383/512 | 9.9 | 12.6 | 51.4 | 88.3 |
| humaneval c64 | on | 8 | 1,098 | 320 | 10.99 | 21.06 | 115.7 | 42.1 | 0.09 | 0.12 | 815/1312 | 12.4 | 22.4 | 118.2 | 178.5 |
| humaneval c64 | off | 8 | 1,100 | 320 | 18.38 | 20.67 | 47.3 | 60.9 | 0.08 | 0.11 | 821/1312 | 20.0 | 21.7 | 117.7 | 256.4 |
| think c16 | on | 1 | 4,687 | 79 | 2.91 | 5.48 | 14.1 | 36.6 | 0.08 | 0.10 | 16/32 | 7.2 | 8.5 | 156.1 | 191.1 |
| think c16 | off | 1 | 4,829 | 73 | 4.89 | 10.05 | 23.2 | 67.7 | 0.08 | 0.10 | 16/32 | 10.2 | 19.3 | 188.4 | 190.1 |

think c16: µs per output by seconds into the run:

| seconds | on | off |
|---|---|---|
| 0–10 | 38.2 | 65.9 |
| 10–30 | 35.3 | 65.6 |
| 30–60 | 38.3 | 67.2 |
| 60–90 | 35.0 | 65.8 |
| 90–end | 36.5 | 72.7 |

Each humrep round's messages of 50 outputs or more: µs per output p50 / p90, and the share above 50 µs:

| setting | c=16 rounds | c=64 rounds |
|---|---|---|
| on | 38/44 (5%), 39/65 (41%), 37/63 (23%), 36/54 (19%), 35/50 (9%), 38/47 (3%), 37/40 (1%), 48/66 (47%) | 35/47 (8%), 35/43 (3%), 35/43 (5%), 64/69 (61%), 34/38 (1%), 34/39 (4%), 35/42 (3%), 66/74 (64%) |
| off | 65/70 (100%), 56/64 (98%), 60/67 (100%), 57/65 (100%), 60/83 (100%), 60/68 (100%), 60/70 (100%), 60/69 (100%) | 57/66 (100%), 57/66 (100%), 60/111 (100%), 59/66 (100%), 58/67 (100%), 59/75 (100%), 58/64 (100%), 58/67 (100%) |

TTFT at the frontend, split (ms, p50 of each part over the workload's requests; the parts' p50s need
not add up to the TTFT's):

| workload | setting | requests | tokenize | to the core | queue | prompt's steps | back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| humaneval c16 | on | 512 | 1.6 | 20.7 | 6.6 | 25.8 | 1.0 | 55.8 |
| humaneval c16 | off | 512 | 1.7 | 18.1 | 6.4 | 24.8 | 1.0 | 51.4 |
| humaneval c64 | on | 1312 | 2.9 | 36.0 | 6.3 | 51.6 | 3.1 | 118.2 |
| humaneval c64 | off | 1312 | 2.7 | 30.1 | 5.6 | 51.6 | 3.1 | 117.7 |
| think c16 | on | 32 | 1.9 | 28.3 | 1.4 | 67.8 | 2.9 | 156.1 |
| think c16 | off | 32 | 1.8 | 27.1 | 1.5 | 61.8 | 3.0 | 188.4 |

