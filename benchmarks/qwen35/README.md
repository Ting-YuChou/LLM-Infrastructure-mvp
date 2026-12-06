# Qwen3.5-9B on an A100

nano_vllm (`src/serving/nano_vllm`) serving Qwen3.5-9B on one A100-SXM4-40GB (Colab), against
vLLM 0.34.0 and SGLang 0.5.23. Qwen3.5-9B is a hybrid model: 24 Gated DeltaNet layers, which keep
a fixed-size recurrent state per sequence, and 8 attention layers. All three engines load the same
4-bit checkpoint, `cyankiwi/Qwen3.5-9B-AWQ-4bit`. nano runs it losslessly by default: bf16 KV
cache, fp32 recurrent states and an exact bf16 `lm_head`.

## Highlights

- **Speculative decoding**, 24 cells of real text: nano with its drafter has the highest tok/s in
  every cell against the best of up to eight opponent servers, 1.15x to 2.09x (geometric mean
  1.42x).
- **Serving without speculative decoding**, 13 cells: the highest tok/s in 12 and a tie in the
  13th (geometric mean 1.12x), and the lowest TTFT p50 and mean E2EL in every cell.
- **Offline decode**: a step takes 0.95x to 0.99x of vLLM's time at batch 1 to 256, and 0.94x to
  0.98x at 4k to 32k tokens of context.
- **Long reasoning** (thinking on, up to 16k output tokens) with drafters: 1.86x the best vLLM
  server's tok/s at c1 and 1.28x at c16.
- **Opt-in int8 KV cache**: +18% tok/s on long outputs at c16 and c64, 1.59x vLLM's own 8-bit
  cache, with GSM8K accuracy unchanged.
- **Same model**: wikitext-2 perplexity 8.692 against vLLM's 8.698, top-1 agreement 98.68%.

## Speculative decoding

nano's tok/s over the best opponent server in each cell. The opponents: vLLM with no drafter, with
MTP 1, 2 and 3 and with DFlash 7 and 15; SGLang with no drafter and with NEXTN (the sampled and
shared-prefix cells ran vLLM with no drafter, with MTP 3 and with DFlash 7 and 15). Real prompts, up
to 256 output tokens, greedy unless marked, all servers on one VM (run
[`q6`](results/q6-20261128-012931-colab/summary.md)).

| workload | c1 | c4 | c16 | c64 |
|---|---|---|---|---|
| alpaca | 1.44 | 1.41 | 1.31 | 1.15 |
| humaneval | 1.64 | 1.44 | 1.17 | 1.38 |
| gsm8k | 1.58 | | 1.33 | |
| gsm8k, thinking on | 1.58 | | 1.34 | |
| long prompts | 1.38 | | 1.15 | |
| alpaca, sampled | 1.35 | | 1.35 | |
| humaneval, sampled | 1.64 | | 1.18 | |
| docqa (shared prefixes) | 1.53 | | 1.27 | 1.28 |
| fewshot (shared prefixes) | 1.61 | | 1.79 | 2.09 |

For example, humaneval c1: 1,110 tok/s against vLLM DFlash 15's 677; humaneval c64: 4,616 against
vLLM DFlash 7's 3,336.

## Serving without speculative decoding

Random 1,024-token prompts and 256 output tokens unless noted, greedy, run `q6`. Each cell lists
nano / vLLM / SGLang.

| workload | tok/s | TTFT p50 ms | mean E2EL ms |
|---|---|---|---|
| c1, prompts sent before | 179 / 151 / 151 | 25 / 57 / 105 | 1,426 / 1,698 / 1,695 |
| c16, prompts sent before | 1,586 / 1,277 / 1,266 | 114 / 507 / 839 | 2,573 / 3,198 / 3,233 |
| c64, prompts sent before | 2,106 / 1,804 / 644 | 491 / 733 / 3,611 | 7,728 / 9,027 / 23,963 |
| c16, new prompts, 128 output tokens | 926 / 816 / 828 | 473 / 640 / 868 | 2,203 / 2,501 / 2,471 |
| c64, sampled | 2,090 / 1,754 / 649 | 492 / 597 / 3,599 | 7,784 / 9,289 / 23,773 |
| c16, prompts sharing 4,096-token prefixes, 128 output tokens | 718 / 643 / 560 | 209 / 275 / 1,157 | 2,845 / 3,174 / 3,657 |
| Poisson arrivals, 4 req/s | 966 / 954 / 958 | 118 / 225 / 125 | 3,020 / 4,034 / 3,632 |

Cells where nano is as good or better, counting nano's better server (with or without its drafter)
against the opponents' best server for each metric:

| metric | speculative (24 cells) | without (13 cells) |
|---|---|---|
| tok/s | 24 | 13 |
| TTFT p50 | 24 | 13 |
| TTFT p99 | 24 | 12 |
| TPOT p50 | 21 | 9 |
| ITL p99 | 23 | 6 |
| mean E2EL | 24 | 13 |

Where nano loses:

- TPOT p50 and ITL p99 at c16 and c64. The winning server runs fewer sequences at a time (it runs
  out of KV or state capacity, or prefills in waves), and its queued requests pay for it: a TTFT
  p50 1.8x to 95x nano's, and fewer tok/s.
- Long prompts arriving next to 32 busy streams: ITL p99 121 ms against vLLM's 64.
- Long reasoning at c16 with drafters: TTFT p50 183 ms and ITL p99 47 ms against vLLM MTP 2's 139
  and 32. nano's longest steps verify 16 tokens of each sequence; MTP 2 drafts 2.

## Offline decode

ms a decode step with async scheduling, both engines on one VM (run
[`q6d`](results/q6d-20261128-171658-colab)). b=256 compares medians.

| batch | nano | vLLM | ratio |
|---|---|---|---|
| 1 | 6.15 | 6.40 | 0.96 |
| 16 | 8.07 | 8.46 | 0.95 |
| 64 | 15.44 | 16.31 | 0.95 |
| 128 | 26.12 | 26.92 | 0.97 |
| 256 | 45.43 | 45.87 | 0.99 |

At 4,096 to 32,768 tokens of context (batch 1 to 64), nano's step takes 0.94x to 0.98x of vLLM's
(run [`q7a2`](results/q7a2-20261129-152311-colab/q7a2_tables.md)).

## Long outputs

| workload | nano tok/s | best opponent | ratio |
|---|---|---|---|
| c1, 2 × 16,384 output tokens | 174.7 | 155.1 (SGLang) | 1.13 |
| c16, 16 × 16,384 | 1,530 | 1,412 (SGLang) | 1.08 |
| c64, 64 × 8,192 | 2,937 | 2,749 (vLLM) | 1.07 |
| long reasoning c1, with drafters | 985 | 531 (vLLM DFlash 15) | 1.86 |
| long reasoning c16, with drafters | 3,058 | 2,383 (vLLM DFlash 7) | 1.28 |

- The first three rows: random 1,024-token prompts, output to the length shown (runs
  [`q7a`](results/q7a-20261129-054740-colab/q7a_tables.md) and
  [`q7f`](results/q7f-20261130-163026-colab/q7f_tables.md)). SGLang ran c64 at 1,000 tok/s in
  q7a: its recurrent-state pool fits 41 running requests.
- Long reasoning: MATH-500's level-5 problems, thinking on, greedy, up to 16,384 tokens (runs
  [`q7b`](results/q7b-20261129-162119-colab/q7b_tables.md) and
  [`q7h`](results/q7h-20261130-201409-colab/q7h_tables.md)). SGLang was not run on it.
- Not every row's servers shared a VM; each table names its run.

## int8 KV cache (opt-in)

`KV_CACHE_DTYPE=fp8` stores the attention layers' KV in 8 bits, as int8 codes by default
(`NANO_KV_CODEC=fp8` for e4m3): 16.25 KiB a token against bf16's 32, so the same memory holds 1.97x
the tokens. Long outputs, one VM (run [`q5c`](results/q5c-20261205-023322-colab/q5c_tables.md)):

| 1,024-token prompts | bf16 KV | int8 KV |
|---|---|---|
| c16, 16 × 16,384 tokens: tok/s | 1,533 | 1,804 (+17.7%) |
| c64, 64 × 8,192 tokens: tok/s | 2,939 | 3,491 (+18.8%) |
| c64: ITL p99 ms | 27.3 | 21.3 (−22%) |

On the same VM, vLLM's only 8-bit KV cache on the A100 (`--kv-cache-dtype int8_per_token_head`)
ran c64 at 2,200 tok/s, 0.80x its bf16 cache; nano's int8 cache is 1.59x that.

Quality against the bf16 cache: wikitext-2 perplexity +0.00%, top-1 agreement 98.69% (run
[`q5b`](results/q5b-20261205-000409-colab/q5b_tables.md)). GSM8K, all 1,319 test problems, greedy,
thinking off (run [`q5d`](results/q5d-20261205-050518-colab/q5d_tables.md)):

| server | accuracy |
|---|---|
| vLLM, bf16 KV | 95.22% |
| nano, bf16 KV | 94.69% |
| nano, int8 KV | 94.77% |

Neither gap to vLLM is significant (McNemar p = 0.31 and 0.19). The engines' kernels round
differently, so greedy decoding parts ways where two tokens are nearly tied, and about 3% of the
texts that part change their score. vLLM alone, run again on the same random prompts, changes
15–36% of its 128-token greedy outputs
([q5d_divergence.md](results/q5d-20261205-050518-colab/q5d_divergence.md)).

## What's inside

All in `src/serving/nano_vllm`; the Llama 3.1 8B paths and their tuning are unchanged.

- `qwen35.py`: the hybrid model, loading both the BF16 and the W4A16 checkpoint.
- `state_pool.py`: recurrent-state slots, and checkpoints of those states that give the hybrid model
  a prefix cache. The checkpoints live in KV blocks.
- Gated DeltaNet kernels: a layer's decode step in one launch (`kernels/gdn.py`); prefill in four
  launches with a CUDA delta rule (`gdn_prefill.py`, `gdn_rule.py`), and FLA's chunked delta rule
  for long prefills (`fla_gdn.py`); a speculative step's verify and commit, one launch each
  (`gdn_verify.py`).
- A decode step's 4-bit products for the checkpoint's group-32 scales in 0.94x to 0.97x of
  Marlin's time (`w4a16_g32.py`, `csrc/w4a16_g32*.cu`).
- A two-stage `lm_head`: int8 logits pick the candidate rows and bf16 computes only those, with the
  same greedy tokens (`two_stage_head.py`).
- The decode step and each speculative cycle as one CUDA graph; Triton launches without Triton's
  per-launch host work (`fast_launch.py`).
- Speculative decoding with the public DFlash drafter, `z-lab/Qwen3.5-9B-DFlash`, in 4 bits with a
  4-bit draft head, its sliding-window layers attending as trained, and verify lengths chosen from
  measured step times (`spec.py`).
- The verify step's attention reads each sequence's KV once (`block_attention.py`); the 8-bit KV
  cache is `kv_pairs.py`.

## Run it

```bash
MODEL_NAME=/path/to/Qwen3.5-9B-AWQ-4bit MAX_NUM_SEQS=64 MAX_NUM_BATCHED_TOKENS=1536 \
  ENGINE_MULTIPROCESS=true ENGINE_CORE_READER_THREAD=true TOKENIZE_IN_THREAD=true \
  python -m src.serving.nano_vllm.server --config config/nano_vllm_config.yaml
```

With the drafter, add `SPECULATIVE_MODEL=/path/to/Qwen3.5-9B-DFlash NUM_SPECULATIVE_TOKENS=15
SPECULATIVE_WEIGHT_QUANT=w4a16 SPECULATIVE_QUANT_MAX_ROWS=128 SPECULATIVE_HEAD_QUANT=w4a16`; for the
int8 KV cache, `KV_CACHE_DTYPE=fp8`.

The benchmarks run on Colab through one driver, which starts a VM, runs the steps and downloads the
results:

```bash
BENCH_PHASE=qwen35 COLAB_SESSION=qwen35 Q35_STEPS="installs tests nano offline quality serve summarize" bash benchmarks/phase0/colab_phase0.sh
```

`run_qwen35.sh` documents the steps, workloads, server variants and `Q35_*` settings. Each run's
tables are in its directory under `results/`; the per-step traces, prompt files, Prometheus
snapshots and nsys event exports are not in the repository. Tests:
`tests/unit/test_nano_vllm_qwen35_*.py` and `tests/unit/test_qwen35_*.py` on CPU,
`tests/gpu/test_nano_vllm_qwen35_*_gpu.py` on a GPU.
