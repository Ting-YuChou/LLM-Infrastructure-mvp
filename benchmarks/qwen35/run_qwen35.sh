#!/usr/bin/env bash
# The Qwen3.5-9B line on one A100. Q0: where vLLM and
# SGLang stand on this model. Q1: nano_vllm loads it (BF16, the PyTorch reference
# path): its tests on the GPU, parity with transformers, perplexity, eager decode
# and serving. Every step logs to <run>/logs/<step>.log and appends to
# status.tsv; a failed step does not stop the ones after it.
#
# On Colab:
#   BENCH_PHASE=qwen35 COLAB_SESSION=qwen35 bash benchmarks/phase0/colab_phase0.sh [rerun]
# (colab_launcher.py sets P0_ROOT=/content/p0, P0_REPO_DIR and P0_RUN_ID). The
# venvs, models and caches of this line live under ${P0_ROOT}/q35, apart from
# the Llama phases' ${P0_ROOT}/{venvs,models}; only results/<run id> is shared,
# because the launcher packs the report from there.
#
# Models, by key:
#   bf16  Q35_MODEL (default Qwen/Qwen3.5-9B)
#   w4a   first of Q35_W4_MODELS (default cyankiwi/Qwen3.5-9B-AWQ-4bit: llm-compressor,
#         4-bit symmetric, group 32, every decoder linear but in_proj_a/b)
#   w4b   second of Q35_W4_MODELS (default QuantTrio/Qwen3.5-9B-AWQ: AutoAWQ, 4-bit,
#         group 128, the MLPs of layers 1-31 only)
# Every server serves its checkpoint under the BF16 model's path, so one
# tokenizer and one set of requests apply to all of them.
#
# Steps (Q35_STEPS, default "installs smoke"):
#   installs  vLLM and SGLang venvs, nsys, the three checkpoints
#   tests     nano_vllm's tests on the GPU: Q35_TESTS (pytest paths), default all of
#             tests/gpu and tests/unit/test_nano_vllm_*.py; any SKIPPED fails it
#   kbench    kbench_qwen35.py: nano_vllm's Qwen kernels alone at the 9B model's sizes,
#             the parts in Q35_KBENCH_PARTS (default "gdn check chunks prefill"; "w4": the
#             W4A16 products against vLLM's Marlin, Q35_KBENCH_W4_BATCHES rows, with the kernel
#             of prefill-sized batches from Q35_KBENCH_W4_LARGE_FROM rows; "w4step": a step's 128
#             products past max_rows, each weight dequantized before its product, the next one
#             dequantized on a side stream meanwhile, and cuBLAS on bf16 weights, for
#             Q35_KBENCH_W4STEP_ROWS rows (default 1024,2048,4096); "mma": a loop of
#             nothing but mma (mma_probe.cu), TFLOPS by warps an SM holds; "dense": the
#             BF16 rows of a 4-bit projection through cuBLAS and through kernels/dense_rows.py,
#             Q35_KBENCH_DENSE_BATCHES rows and Q35_KBENCH_DENSE_BLOCKS outputs x inputs[x warps];
#             "draft": the DFlash drafter's products (layers, fc, head) dense against 4-bit and
#             8-bit copies, Q35_KBENCH_DRAFT_BATCHES rows (default kbench_qwen35.py's); "verify": the
#             Gated DeltaNet verify and commit kernels, whole heads against split builds, for
#             Q35_KBENCH_VERIFY_SHAPES n:Q and Q35_KBENCH_VERIFY_BUILDS [c]split:warps[:dot] (kbench_qwen35.py's);
#             "attention": the prefill attention kernel at the 9B heads, each of
#             Q35_KBENCH_ATTN_CONFIGS rows:keys:warps[:stages] on Q35_KBENCH_ATTN_SHAPES n:T[:cached];
#             "block": a speculative step's block attention layers (the target's 8, the drafter's 6) as
#             one CUDA graph, Q35_KBENCH_BLOCK_PARTS, _SHAPES / _DRAFTER_SHAPES n:Q:L[:s] and _CONFIGS /
#             _DRAFTER_CONFIGS model, tuned (speculative_block_launch's) or rows:keys:warps[:splits shift],
#             +e / -e adding or taking out skip_empty, each in both grid orders or in
#             Q35_KBENCH_BLOCK_ORDERS batch,rows; "kv8": the attention layers with an 8-bit KV cache
#             (kernels/kv_pairs.py) against the bf16 one, Q35_KBENCH_KV8_PARTS of
#             decode,verify,prefill,write, _DECODE_SHAPES n:L[:s], _VERIFY_SHAPES n:Q:L[:s],
#             _PREFILL_SHAPES n:T[:P], _WRITE_SHAPES tokens, _DECODE_TILES block_n:warps:stages,
#             _VERIFY_TILES block_r:block_n:warps:stages, _PREFILL_TILES block_m:block_n:warps:stages,
#             _CODECS fp8,int8, _FP8PY=1 the Llama line's fp8 kernels too)
#             (Q35_KBENCH_BATCHES, Q35_KBENCH_WARPS; the prefill's pieces and kernels for
#             Q35_KBENCH_SHAPES n:T,..., the delta rule's kernel in each of Q35_KBENCH_BUILDS
#             columns:warps,... and its CUDA kernel in each of Q35_KBENCH_RULES
#             rows:warps:movers:tokens,..., "none" for none of them, and the chunked rule in each of
#             Q35_KBENCH_CHUNK_BUILDS columns:prep warps:scan warps:precision,... or "none")
#   head      nano_q35.py head on the Q35_HEAD_MODEL checkpoint (default w4a): K5's go / no-go, the
#             vocab rows a provable bound keeps per position for coarse copies of the lm_head, on
#             Q35_HEAD_CHUNKS (default 8) wikitext chunks of 2048 tokens, and the head's products
#   head2     nano_q35.py head2 on the Q35_HEAD_MODEL checkpoint: K5's gate with the kernels
#             (kernels/two_stage_head.py), Q35_HEAD2_POSITIONS (default 1048576) positions of wikitext's
#             train split in blocks of 16 through the bf16 head and the two-stage head: the same
#             argmax everywhere and the candidates' logits bit for bit, the candidates per position,
#             and both heads' times at 1 and 16 rows
#   nano      nano_q35.py on the Q35_NANO_MODEL checkpoint (a key, default bf16): parity with
#             transformers (a quantized checkpoint: with nano on its dequantized weights), then the
#             engine's decode ms/step (Q35_NANO_RUNS b:in:out,...; Q35_NANO_BACKENDS
#             attention:linear[:gdn[:norm[:fuse]]] entries, "torch" for the reference Gated DeltaNet
#             step, norms and small steps; Q35_NANO_MODES graph, eager or both, default graph;
#             Q35_NANO_SCHEDULING async, sync or both, default async, as the engine and vLLM
#             run; Q35_NANO_SAMPLING temperature:top_p:top_k for one more pass that samples,
#             e.g. 0.7:0.8:20, the model card's setting; Q35_NANO_PARITY_CHUNK=N one more parity
#             pass with the delta rule in chunks for prefill steps of N tokens or more, NANO_GDN_CHUNK)
#   prefill   nano_q35.py prefill on the Q35_PREFILL_MODEL checkpoint (default bf16): seconds and tokens/s of Q35_PREFILL_RUNS (b:tokens or
#             b:lo-hi,...) at each Q35_PREFILL_BUDGETS max_num_batched_tokens, the Gated
#             DeltaNet layers taking a step's sequences through each of Q35_PREFILL_VARIANTS
#             (kernel, rule, large[@rows[:ahead]], groups, single; default "kernel,groups"; rule:
#             the delta rule as its CUDA kernel, Q35_PREFILL_RULE_TIERS
#             sequences=rows:warps:movers:tokens,... or the model's own tiers; large: rule with the
#             4-bit products past `rows` rows through the kernel of prefill-sized batches, its
#             loads `ahead` tiles ahead), with the time of each stage
#             (Q35_PREFILL_MAX_LEN: the model's max_model_len, for prompts past 4096 tokens); then vLLM on
#             Q35_PREFILL_VLLM_RUNS (b:in:out) of each Q35_PREFILL_VLLM checkpoint (default
#             bf16; "none" for none) with its prefix cache off, so that every prompt token
#             is computed (vllm_offline_q35.py warms up on the prompts it then times)
#   smoke     each checkpoint steps once inside vLLM (vllm_offline_q35.py, one short
#             run) and each Q35_SMOKE_RUNS server answers a few requests
#   offline   vLLM decode ms/step per checkpoint and batch (Q35_OFFLINE_RUNS)
#   nsys      nsys timelines of Q35_NSYS decode runs (key:batch:in:out; the key "nano"
#             profiles nano_vllm's decode steps on the BF16 checkpoint, "nano<key>" (nanow4a)
#             on that one, and takes a fifth field, its backends
#             as attention-linear[-gdn[-norm[-fuse]]], default triton-cuda; Q35_NSYS_REPLAY=1
#             profiles replays of its decode graph alone instead, as K1 to K4 did)
#   ncu       hardware counters of one decode step (Q35_NCU_MODELS, b=1); Q35_NCU_TARGET=gemm: of
#             the 4-bit products of a Q35_NCU_ROWS-row step (default 2048) instead, every path on
#             Q35_NCU_SHAPES (default gate_up,down), ncu's full set, read by gemm_ncu.py;
#             Q35_NCU_TARGET=verify: of the Gated DeltaNet verify and commit kernels the model picks
#             for Q35_NCU_VERIFY_SHAPES (n sequences:blocks of Q tokens, default 16:4,16:6,64:2,64:6),
#             one layer's call of each, ncu's full set, read by verify_ncu.py; Q35_NCU_TARGET=block:
#             of the speculative step's block attention, one layer's call per shape and launch
#             (Q35_NCU_BLOCK_PARTS, _SHAPES, _DRAFTER_SHAPES, _CONFIGS, _DRAFTER_CONFIGS as kbench's
#             block; default kbench_qwen35.py block_profile's), ncu's full set, read by block_ncu.py
#   serve     each Q35_RUNS entry: start its server, run its workloads, stop it
#             (Q35_SERVE_DETAILED=1: W2b also keeps each request's TTFT and ITLs)
#   longctx   Q7: positions past 8,192 on the Q35_LONGCTX_MODEL checkpoint (default w4a),
#             for each Q35_LONGCTX entry length:chunks:decode_chunks (default "16384:4:2 32768:1:1"):
#             nano_q35.py longctx (wikitext chunks through the serving paths: perplexity by position,
#             the last 1,024 positions as decode steps against prompt batches, graph decode against
#             eager after the long prompt), then vLLM's perplexity on the same chunks, into
#             quality/long<length>/; Q35_LONGCTX_KV "auto fp8 int8" runs nano once per KV cache
#             (8-bit codecs; default auto alone), Q35_LONGCTX_VLLM=0 leaves vLLM out
#   quality   wikitext-2 perplexity of each Q35_QUALITY_MODELS checkpoint under vLLM;
#             the key "nano" scores the BF16 checkpoint through nano_vllm ("nano<key>",
#             e.g. nanow4a, that checkpoint), "hf" through transformers; "paged<key>[:codec]" through
#             nano's paged path with its KV in bf16 or in 8 bits (pagedw4a, pagedw4a:fp8, pagedw4a:int8;
#             Q35_QUALITY_TAIL positions of a chunk as decode steps)
#   summarize summary.md
#
# Q35_RUNS / Q35_SMOKE_RUNS entries are engine:model:label:workloads[:variant],
# engine vllm, sglang or nano, workloads comma-separated (below), variant a
# "+"-separated list of:
#   nano    torch (PyTorch attention, linear and Gated DeltaNet step instead of the kernels),
#           kvfp8 / kvint8 (an 8-bit KV cache of the attention layers, e4m3 or int8 codes,
#           kernels/kv_pairs.py; bf16 is the default),
#           Since S18 every nano server runs as S17/S18's best: the core in its own process with a
#           thread reading its pipe, prompts tokenized on a thread of their own, a 1,536-token step
#           budget; inproc / noreader / notok / mbt2048 give the earlier settings back (mp, reader
#           and tokthread stay accepted and change nothing).
#           sync (no async scheduling), mp (the engine core in its own process, as the Llama
#           line served: the frontend's tokenizing no longer holds up the steps), reader (with mp: a
#           thread in the core reads the frontend's pipe while steps run, core_reader_thread),
#           tokthread (prompts tokenized on worker threads, off the event loop, tokenize_in_thread),
#           prefetch (prefill-sized 4-bit products dequantize the next weight on a side stream,
#           NANO_W4_PREFETCH), pyprof (cProfile of the host's launch of prompt steps, core.py's
#           NANO_PYTHON_PROFILE, into serve/<label>_pyprof[.large].txt; it slows them),
#           noflaunch (the Qwen kernels' launches through Triton's own path, NANO_FAST_LAUNCH=0, as before
#           Q4q: kernels/fast_launch.py off), eager (no CUDA graphs), seqs<N> (max_num_seqs, default 64),
#           mbt<N> (max_num_batched_tokens, default 1536 since S18; 2048 before), nopc (no prefix cache),
#           burst<B>at<T> (a step's budget is B while the waiting prompts have T or more tokens
#           left to compute: backlog_max_num_batched_tokens, backlog_prefill_tokens),
#           share (share_prefill_budget: a step's first prompt takes at most half the budget
#           while others wait),
#           ckpt<N> (state checkpoints: since Q7e at most N at a time in KV blocks, default as
#           many as they hold; with ckslots N slots of their own, default half the cache
#           memory), cki<N> (tokens between the checkpoints inside a prompt, default 1024; 0:
#           only before its last token),
#           ckptlru (state_checkpoint_eviction lru: one queue by last use, as before S7),
#           ckv / ckslots (state_checkpoint_memory: checkpoints in KV blocks, given up for KV
#           before a preemption, Qwen3.5's default since Q7e; ckslots in slots
#           of their own, the default before),
#           ckst<N> (state_checkpoint_staging: staging slots in KV blocks, default 16),
#           chunk[N] (the delta rule of prefill steps with N prompt tokens or more, default 0: all,
#           in chunks on the tensor cores, FLA's kernels in kernels/fla_gdn.py; NANO_GDN_CHUNK;
#           without either variant nano takes them from 1,024 tokens on, qwen35.GDN_CHUNK_DEFAULT_TOKENS),
#           nochunk (every prefill step token by token: NANO_GDN_CHUNK=off, as before S16e),
#           trace (the engine's step trace into serve/<label>_trace.jsonl, read by step_trace.py),
#           nsys (the server under nsys, which records Q35_PROFILE_WINDOW's steps, after:count,
#           default 48:600: from the first step after 48 requests came in, with the engine's
#           NVTX ranges; at the end nsys/<label>.nsys-rep, read by nsys_steps.py into
#           nsys/<label>_steps.md, with trace's step trace when the variant has it),
#           pwin<after>_<count> (after nsys: this server's window instead, NANO_PROFILE_WINDOW after:count),
#           dflash<N> (speculative decoding with Q35_DFLASH_MODEL's drafter, N drafts a cycle at
#           most: 15 = its block of 16; the adaptive policy picks each step's verify length from
#           speculative_verify_lens, 1 a plain step), fixed (every step the whole block, as vLLM),
#           vl<a>_<b>_.. (speculative_verify_lens a,b,..), dw4 (the drafter's projections in
#           4 bits at load, speculative_weight_quant w4a16), dq<N> (speculative_quant_max_rows N: the
#           4-bit copies, and the quantized draft head, only in calls of at most N rows; dense past
#           them), dh8 / dh4 (speculative_head_quant w8a16 / w4a16: the drafts' lm_head in 8 / 4 bits),
#           dt<T> (speculative_draft_temperature T: a sampled request's drafts are drawn with its
#           target noise at T times its temperature; 0 argmax drafts, 1 fully coupled, default 0.25),
#           dla / dlaoff (speculative_layer_attention: the drafter's sliding layers causal within
#           their window, as the checkpoint was trained; Qwen's default since Q7c;
#           dlaoff every layer sees everything),
#           cpl / cploff (speculative_cost_per_length: the adaptive policy times each verify
#           length's steps apart; cploff one time for every cycle length, as before),
#           blk / blkoff (speculative_block_launch: the speculative step's block attention with
#           the row tiles first and twice the splits for the target, the drafter's block in one
#           program; Qwen's default since Q7h; blkoff the kernel's tiers, as
#           before),
#           pw<W> (speculative_prompt_weight W: in a step with prompt rows each waiting prompt is
#           charged the step's time as W decode rows; Qwen's default is 4 since Q4m, pw0 leaves
#           them out as before),
#           first / early / drain (first_tokens_first: a step's outputs list the first tokens
#           before the rest; send_collected_early: the tokens a step collects before its launch
#           go to the frontend at once; drain_after_collect: requests that came while a step
#           waited for the one in flight join it; Q4n), io (all three; Qwen's default
#           since Q4n), noio (all three off, as before Q4n),
#           tb (tokenize_batch: the tokenizer thread encodes every prompt waiting in one call; Q4o),
#           rayon<N> (RAYON_NUM_THREADS N: the fast tokenizer's threads for a batch),
#           fso / fsooff (fast_stream_output: the frontend detokenizes through the tokenizers
#           backend, keeps no text already sent and builds SSE chunks from a template, the same
#           bytes; off is every model's default, Q7l; fsooff: off),
#           gvsoff / gvs<rows>x<columns>[_..] (NANO_GDN_VERIFY_SPLITS: the verify and commit kernels'
#           value columns a program by sequences; off: whole heads, as before Q4d; x c<columns> the
#           chunk kernels (Q4e), a further x<warps> their warps, b<N> blocks of N tokens or more:
#           gvs4xc32b6_4x32_64xc32x8b10 = "4:c32@6,4:32,64:c32:8@10"; p<columns> the prep kernels (Q4r);
#           since Q4t it sets the cycles' table and the eager steps' both),
#           gvseoff / gvse<rows>x.. (NANO_GDN_VERIFY_SPLITS_EAGER: the eager steps' table alone, Q4t),
#           gcd<dot> (NANO_GDN_CHUNK_DOT: the chunk kernels' tl.dot precision, e.g. gcdtf32x3),
#           h2 (lm_head_quant two_stage, K5: the int8 pass picks the candidates of each row's greedy
#           token, the bf16 head computes them; rows that sample take the bf16 head; since Q4i what
#           "auto", nano's default, is on the A100), h0 (lm_head_quant none: the bf16 head)
#   vllm    mtp1..mtp5 (MTP speculative decoding), dflash<N> (DFlash, Q35_DFLASH_MODEL's drafter
#           proposing N tokens a cycle: 15 = its block of 16, 7 = a block of 8), nopc (no prefix caching),
#           gdncuda (VLLM_GDN_DECODE_KERNEL=cuda), mbt<N> (--max-num-batched-tokens)
#           kvint8pth (--kv-cache-dtype int8_per_token_head: int8 codes and an fp32 scale per (token,
#           head), the Triton backend; the only quantized KV cache 0.34 runs here on the A100),
#           kvfp8 (--kv-cache-dtype fp8: FlashAttention needs SM90 for it, Triton SM89, and FlashInfer's
#           kernels are not installed in this venv, so it fails to start on the A100)
#   sglang  nextn (MTP as NEXTN: 3 steps, 4 draft tokens, the card's setting), dflash<B> (DFLASH
#           with Q35_DFLASH_MODEL's drafter, verify blocks of B tokens),
#           nobuf (--mamba-radix-cache-strategy no_buffer with
#           --disable-overlap-schedule, which 0.5.23 requires with it;
#           0.5.23 defaults to extra_buffer, 5 state slots per request),
#           mcache<N> (--max-mamba-cache-size), ssmbf16 (--mamba-ssm-dtype bfloat16),
#           triton (Triton attention, PyTorch sampling)
#
# Workloads (random token prompts, --ignore-eos, seed 0, temperature 0 but w1s):
#   smoke  128/32, 4 requests, c=1
#   w1     1024/256 at each Q35_CONCURRENCY after a warm-up
#   w1c64  w1 at c=64 only
#   w1s    w1 at c=1, 16, 64 with temperature 0.7 and top-p 0.8 (the model card's
#          non-thinking setting; vllm bench serve sends no top-k)
#   w1u    1024/128 at c=1 and c=16 with their own seeds: prompts no earlier run
#          sent, so TTFT includes the whole prefill
#   w1r    1024/256 arriving at each Q35_RATES req/s (Poisson, 30 s of arrivals)
#   w2b    48 prefixes of 4096 tokens + 256-token suffixes, output 128, c=16
#   w3     background 256/1024 at c=32 with 4096/8 prompts arriving at 0.25 req/s
#   w4     long outputs (Q7), 1024-token prompts after a warm-up: 2 requests of 16,384
#          tokens at c=1, 16 of 16,384 at c=16, 64 of 8,192 at c=64 (Q35_W4_LEVELS: some of
#          "1 16 64"); needs Q35_MAX_MODEL_LEN 17408 or more. Each level keeps its requests' ITLs
#          (--save-detailed), which long_positions.py turns into serve/<label>_w4_c<c>.positions.json
#          (ITL percentiles by output position) and a compact .itls.json.gz; /metrics and nano's
#          /stats (num_preemptions) before and after each level
#   w4c64  w4 at c=64 only
#
# Speculative-decoding workloads (Q4; real prompts from make_spec_workloads.py, made once per VM
# in <q35>/spec_workloads and copied into the run's workloads/; up to 256 output tokens, stopping
# at EOS; each level's /metrics before and after, and for SGLang the accept lengths its log printed):
#   spec   greedy: alpaca and humaneval at c=1, 4, 16, 64, gsm8k, long and gsm8k_think (thinking
#          on) at c=1 and 16
#   spec1  greedy, every dataset at c=1 only
#   specs  sampled (temperature 0.7, top-p 0.8): alpaca and humaneval at c=1 and 16
#   specpc greedy, the shared-prefix datasets at c=1, 16 and 64 (the prefix cache next to
#          speculative decoding): fewshot (GSM8K after one set of worked examples) and docqa
#          (articles with several questions each, asked in rounds)
#   specpchi specpc's levels from c=16 up (where prompts wait next to decode rows)
#   spechi greedy, spec's levels from c=16 up (a control without a drafter where it competes)
#   spec1hum greedy, humaneval at c=1 only (an nsys window of cycles that accept most drafts)
#   humrep greedy, humaneval at c=16 and 64, Q35_REPEATS (default 8) rounds of both (labels
#          humaneval_c<c>_r<round>; rounds after the first resend its prompts, which hit the prefix
#          cache: 95% of their prompt tokens in Q7l)
#   think  Q7's long reasoning: MATH-500's level-5 problems with thinking on
#          (make_long_workloads.py, made once per VM in <q35>/long_workloads), greedy, stopping at
#          EOS or at Q35_THINK_TOKENS (default 16384) tokens, at c=1 (4 problems) and c=16 (32);
#          ITLs by output position as in w4, and the outputs' texts (where servers' greedy outputs part)
#   think16 think at c=16 only
#   one_<dataset>_c<level>[_at<clients>] greedy, that one file of prompts, at its own concurrency or by
#          <clients> clients: one_alpaca_c64_at16 sends alpaca's 256 prompts of c=64 at c=16 (a long
#          steady state for an nsys window)
#
# Answer accuracy (Q5d; make_eval_workloads.py's files, made once per VM in
# <q35>/eval_workloads): every GSM8K test problem (1,319) with Qwen's \boxed{} instruction, greedy,
# at c=64 after a warm-up of 64 train questions, stopping at EOS or at the cap; the outputs' texts
# kept (serve/<label>_<dataset>_c64.itls.json.gz) and scored by gsm8k_score.py
# (serve/<label>_<dataset>_c64.score.json, a Q35_GSM8K line):
#   gsm8keval      thinking off, up to Q35_EVAL_TOKENS (default 2048) tokens a request
#   gsm8kevalthink thinking on, up to Q35_EVAL_THINK_TOKENS (default 8192); needs Q35_MAX_MODEL_LEN
#                  past 8,192 (the longest prompt plus the cap; the workload stops before its warm-up
#                  when it is short)
#   Q35_EVAL_TIMEOUT: the benchmark's limit (default 1800 s, thinking on 5400 s)
#
# Env: P0_ROOT (default /workspace/p0), P0_RUN_ID, P0_REPO_DIR, Q35_STEPS,
# Q35_DFLASH_MODEL (default z-lab/Qwen3.5-9B-DFlash) at Q35_DFLASH_REVISION (default the
# 2026-06-19 retrain), downloaded when a run's variant names dflash,
# Q35_VLLM_VERSION (default 0.34.0), Q35_SGLANG_SPEC (default sglang[all]),
# Q35_MAX_MODEL_LEN (default 8192: every server's max model length; above 8192 nano's
# max_new_tokens and request limit, otherwise 4096, follow it),
# Q35_VLLM_ARGS (default "--language-model-only --generation-config vllm"),
# Q35_SGLANG_ARGS (default "--sampling-defaults openai": 0.5.23 otherwise takes the
# checkpoint's generation_config.json, which only the quantized repos have), Q35_CONCURRENCY (default "1 4 16 64"), Q35_RATES (default
# "4"), and the per-step variables above.
set -uo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P0_DIR="$(cd "${CODE_DIR}/../phase0" && pwd)"
ROOT="${P0_ROOT:-/workspace/p0}"
Q="${ROOT}/q35"
RUN_ID="${P0_RUN_ID:-$(date -u +%Y%m%d-%H%M%S)}"
OUT="${ROOT}/results/${RUN_ID}"
MODEL_ID="${Q35_MODEL:-Qwen/Qwen3.5-9B}"
MODEL="${Q}/models/$(basename "${MODEL_ID}")"
read -r -a W4_IDS <<< "${Q35_W4_MODELS:-cyankiwi/Qwen3.5-9B-AWQ-4bit QuantTrio/Qwen3.5-9B-AWQ}"
DFLASH_ID="${Q35_DFLASH_MODEL:-z-lab/Qwen3.5-9B-DFlash}"
DFLASH_REVISION="${Q35_DFLASH_REVISION:-5fc3b3d474760f18c516db87d84c37edbfd3ede6}"
VENVS="${Q}/venvs"
PY="${VENVS}/vllm/bin/python"
VLLM_VERSION="${Q35_VLLM_VERSION:-0.34.0}"
SGLANG_SPEC="${Q35_SGLANG_SPEC:-sglang[all]}"
VLLM_ARGS="${Q35_VLLM_ARGS---language-model-only --generation-config vllm}"
SGLANG_ARGS="${Q35_SGLANG_ARGS---sampling-defaults openai}"
REPO_DIR="${P0_REPO_DIR:-$(cd "${CODE_DIR}/../.." && pwd)}"
STEPS="${Q35_STEPS:-installs smoke}"
read -r -a CONCURRENCY <<< "${Q35_CONCURRENCY:-1 4 16 64}"
MAX_LEN="${Q35_MAX_MODEL_LEN:-8192}"
NEW_TOKENS=4096  # nano's max_new_tokens and its server's max_tokens limit; past 8,192 they follow MAX_LEN
(( MAX_LEN > 8192 )) && NEW_TOKENS="${MAX_LEN}"
SMOKE_RUNS="${Q35_SMOKE_RUNS:-vllm:bf16:smoke_vllm_bf16:smoke vllm:w4a:smoke_vllm_w4a:smoke \
sglang:bf16:smoke_sglang_bf16:smoke sglang:w4a:smoke_sglang_w4a:smoke sglang:w4b:smoke_sglang_w4b:smoke}"
RUNS="${Q35_RUNS:-vllm:bf16:vllm_bf16:w1,w1u,w1s,w2b,w3 vllm:w4a:vllm_w4a:w1,w1u,w1s,w2b,w3 \
sglang:bf16:sglang_bf16:w1,w1u,w1s,w2b,w3 sglang:w4a:sglang_w4a:w1,w1u,w1s,w2b,w3}"

export HF_HOME="${Q}/hf_cache" UV_CACHE_DIR="${Q}/uv_cache" UV_PYTHON_INSTALL_DIR="${Q}/uv_python"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg SERVE_TAG=Q35_SERVE BENCH_TEMPERATURE=0
mkdir -p "${Q}/models" "${OUT}"/{logs,serve,nsys,ncu,offline,quality,kbench}
exec 3>&1  # console; step output goes to ${OUT}/logs/<step>.log

log() { echo "[q35 $(date -u +%H:%M:%S)] $*" >&3; }
# run_step, want, install_vllm/sglang/nsys, start_server/bench_serve/stop_server, nsys_run, ncu_run
# shellcheck source-path=SCRIPTDIR source=../phase0/lib.sh
source "${P0_DIR}/lib.sh"

model_id() {
  case "$1" in
    bf16) echo "${MODEL_ID}" ;;
    w4a) echo "${W4_IDS[0]:-}" ;;
    w4b) echo "${W4_IDS[1]:-}" ;;
    dflash) echo "${DFLASH_ID}" ;;  # a drafter, not a target
    *) return 1 ;;
  esac
}

model_dir() {  # key: where its checkpoint is (or goes)
  local id
  id="$(model_id "$1")" && [[ -n "${id}" ]] && echo "${Q}/models/$(basename "${id}")"
}

# --- installs ----------------------------------------------------------------
download() {  # key. lib.sh's download_model leaves out the chat template and merges.txt.
  local id dir
  local revision=""
  id="$(model_id "$1")" && dir="$(model_dir "$1")" || return 1
  [[ "$1" == dflash ]] && revision="${DFLASH_REVISION}"  # a fixed revision: the card retrained it once
  python3 - "${id}" "${dir}" "${revision}" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], revision=sys.argv[3] or None,
                  allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.jinja", "merges.txt"])
EOF
  du -sh "${dir}"
}

install_venv() {
  local have
  have="$("${PY}" -c "import importlib.metadata as m; print(m.version('vllm'))" 2>/dev/null)"
  if [[ "${have}" != "${VLLM_VERSION}" ]]; then
    rm -rf "${VENVS}/vllm"
    install_vllm || return 1
  fi
  "${PY}" -c "import torch, vllm, transformers; print('vllm', vllm.__version__, '| torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__)"
}

installs() {
  local rc=0 key pids=()
  command -v uv > /dev/null || python3 -m pip install -q uv > "${OUT}/logs/install_uv.log" 2>&1
  for key in bf16 w4a w4b dflash; do
    [[ -n "$(model_id "${key}")" ]] || continue
    [[ -f "$(model_dir "${key}")/config.json" ]] && continue
    [[ "${key}" == dflash && "${RUNS}" != *dflash* ]] && continue
    run_step "download_${key}" download "${key}" & pids+=($!)
  done
  if [[ " ${RUNS} ${SMOKE_RUNS} " == *" sglang:"* && ! -x "${VENVS}/sglang/bin/python" ]]; then
    # A uv cache of its own: beside install_venv on the same cache, uv's lock timed out (run s16b).
    UV_CACHE_DIR="${Q}/uv_cache_sglang" run_step install_sglang install_sglang & pids+=($!)
  fi
  run_step install_nsys install_nsys & pids+=($!)
  run_step install_venv install_venv || rc=1
  local pid
  for pid in ${pids[@]+"${pids[@]}"}; do wait "${pid}" || rc=1; done
  df -h "${Q}" | tail -1 >&3
  return "${rc}"
}

# --- workloads ---------------------------------------------------------------
random_args() {  # input_len output_len concurrency
  echo --dataset-name random --random-input-len "$1" --random-output-len "$2" \
    --random-range-ratio 0.0 --max-concurrency "$3"
}

smoke() { bench_serve "$1" "$2" smoke 4 32 $(random_args 128 32 1); }

w1() {  # name port
  bench_serve "$1" "$2" warmup 32 64 $(random_args 1024 64 16)
  rm -f "${OUT}/serve/$1_warmup.json"
  local c n rc=0
  for c in "${CONCURRENCY[@]}"; do
    n=$(( c * 4 > 16 ? c * 4 : 16 )); (( c == 1 )) && n=10
    bench_serve "$1" "$2" "w1_c${c}" "${n}" 256 $(random_args 1024 256 "${c}") || rc=1
  done
  return "${rc}"
}

w1c64() { bench_serve "$1" "$2" w1_c64 256 256 $(random_args 1024 256 64); }

w1s() {
  local c n rc=0
  for c in 1 16 64; do
    n=$(( c * 4 > 16 ? c * 4 : 16 )); (( c == 1 )) && n=10
    BENCH_TEMPERATURE=0.7 BENCH_TOP_P=0.8 \
      bench_serve "$1" "$2" "w1s_c${c}" "${n}" 256 $(random_args 1024 256 "${c}") || rc=1
  done
  return "${rc}"
}

w1u() {
  bench_serve "$1" "$2" w1u_c1 10 128 $(random_args 1024 128 1) --seed 101 &&
  bench_serve "$1" "$2" w1u_c16 64 128 $(random_args 1024 128 16) --seed 116
}

w1r() {
  local r rc=0
  for r in ${Q35_RATES:-4}; do
    bench_serve "$1" "$2" "w1r_r${r}" $(( r * 30 )) 256 --dataset-name random --random-input-len 1024 \
      --random-output-len 256 --random-range-ratio 0.0 --request-rate "${r}" --seed $(( 200 + r )) || rc=1
  done
  return "${rc}"
}

w2b() {  # Q35_SERVE_DETAILED: the per-request lists stay, in serve/<label>_w2b.raw.json
  SERVE_KEEP_RAW="${Q35_SERVE_DETAILED:+1}" bench_serve "$1" "$2" w2b 192 128 --dataset-name prefix_repetition \
    --prefix-repetition-prefix-len 4096 --prefix-repetition-suffix-len 256 \
    --prefix-repetition-num-prefixes 48 --prefix-repetition-output-len 128 --max-concurrency 16 \
    ${Q35_SERVE_DETAILED:+--save-detailed}
}

w3() {
  local bg rc=0
  SERVE_KEEP_RAW=1 bench_serve "$1" "$2" w3_bg 96 1024 $(random_args 256 1024 32) \
    --metric-percentiles 50,90,99,99.9,100 &
  bg=$!
  sleep 15
  SERVE_KEEP_RAW=1 bench_serve "$1" "$2" w3_fg 8 8 --dataset-name random --random-input-len 4096 \
    --random-output-len 8 --random-range-ratio 0.0 --request-rate 0.25 --seed 1 \
    --metric-percentiles 50,90,99,100 || rc=1
  wait "${bg}" || rc=1
  return "${rc}"
}

# --- long outputs (Q7) ---------------------------------------------------------------
positions() {  # name label: a detailed result's ITLs by output position (long_positions.py), the raw file
  # compacted (POSITIONS_TEXTS=1: with the outputs' texts)
  local raw="${OUT}/serve/$1_$2.raw.json"
  [[ -f "${raw}" ]] || { log "$1_$2: no raw result"; return 1; }
  "${PY}" "${CODE_DIR}/long_positions.py" "${raw}" --label "$1_$2" ${POSITIONS_TEXTS:+--keep-texts} >&3
}

w4_level() {  # name port concurrency
  local n out rc
  case "$3" in
    1) n=2; out=16384 ;;
    16) n=16; out=16384 ;;
    64) n=64; out=8192 ;;
    *) log "w4: no level c=$3 (1, 16 or 64)"; return 1 ;;
  esac
  snapshot "$1_w4_c$3_before" "$2"
  SERVE_KEEP_RAW=1 BENCH_TIMEOUT=3600 bench_serve "$1" "$2" "w4_c$3" "${n}" "${out}" \
    $(random_args 1024 "${out}" "$3") --seed $(( 400 + $3 )) --save-detailed
  rc=$?
  snapshot "$1_w4_c$3_after" "$2"
  positions "$1" "w4_c$3" || rc=1
  return "${rc}"
}

w4_warmup() {  # name port: every level's batch shape once, short
  bench_serve "$1" "$2" warmup 64 32 $(random_args 1024 32 64) --seed 399
  rm -f "${OUT}/serve/$1_warmup.json"
}

w4() {  # name port
  local c rc=0
  w4_warmup "$1" "$2"
  for c in ${Q35_W4_LEVELS:-1 16 64}; do w4_level "$1" "$2" "${c}" || rc=1; done
  return "${rc}"
}

w4c64() { w4_warmup "$1" "$2"; w4_level "$1" "$2" 64; }

# --- speculative-decoding workloads (Q4) -----------------------------------------
SPEC_WORKLOADS="${Q}/spec_workloads"
spec_files() {  # make_spec_workloads.py's files, made once per VM; a copy goes with the run's results
  if [[ ! -f "${SPEC_WORKLOADS}/manifest.json" ]]; then
    # datasets reads the prompts; vllm bench's custom dataset needs pandas.
    "${PY}" -c "import datasets, pandas" 2>/dev/null ||
      uv pip install -p "${PY}" datasets pandas > "${OUT}/logs/spec_deps.log" 2>&1 || return 1
    if ! "${PY}" "${CODE_DIR}/make_spec_workloads.py" --model "${MODEL}" --out "${SPEC_WORKLOADS}" \
        > "${OUT}/logs/spec_workloads.log" 2>&1; then
      log "make_spec_workloads.py failed"; tail -20 "${OUT}/logs/spec_workloads.log" >&3; return 1
    fi
    grep Q35_WORKLOAD "${OUT}/logs/spec_workloads.log" >&3
  fi
  mkdir -p "${OUT}/workloads" && cp "${SPEC_WORKLOADS}"/* "${OUT}/workloads/"
}

spec_level() {  # name port dataset concurrency [label suffix [clients]]: one file of prompts, as many requests
  # (clients: the benchmark's concurrency when it is not the file's level). SPEC_DIR (default
  # SPEC_WORKLOADS) holds the files, SPEC_TOKENS (default 256) caps the output; SPEC_DETAILED=1 keeps
  # each request's ITLs, read by long_positions.py
  local name=$1 port=$2 dataset=$3 c=$4 suffix=${5:-} clients=${6:-$4} file n label server_log lines rc
  local tokens="${SPEC_TOKENS:-256}" detailed=()
  [[ -n "${SPEC_DETAILED:-}" ]] && detailed=(--save-detailed)
  file="${SPEC_DIR:-${SPEC_WORKLOADS}}/${dataset}_c${c}.jsonl"
  n="$(wc -l < "${file}")"
  label="${dataset}_c${c}${suffix}"
  server_log="${OUT}/logs/${name}_server.log"
  lines="$(wc -l < "${server_log}" 2>/dev/null || echo 0)"
  snapshot "${name}_${label}_before" "${port}"
  BENCH_IGNORE_EOS=0 SERVE_KEEP_RAW="${SPEC_DETAILED:-}" BENCH_TIMEOUT="${SPEC_TIMEOUT:-1200}" \
    bench_serve "${name}" "${port}" "${label}" "${n}" "${tokens}" --dataset-name custom \
    --dataset-path "${file}" --custom-output-len "${tokens}" --skip-chat-template --disable-shuffle --no-oversample \
    --max-concurrency "${clients}" ${detailed[@]+"${detailed[@]}"}
  rc=$?
  snapshot "${name}_${label}_after" "${port}"
  # SGLang prints its accept length in each decode log line instead of counting drafts in /metrics.
  tail -n "+$(( lines + 1 ))" "${server_log}" 2>/dev/null | grep -o 'accept len: [0-9.]*' \
    > "${OUT}/serve/${name}_${label}.accept.txt"
  [[ -s "${OUT}/serve/${name}_${label}.accept.txt" ]] || rm -f "${OUT}/serve/${name}_${label}.accept.txt"
  if [[ -n "${SPEC_DETAILED:-}" ]]; then positions "${name}" "${label}" || rc=1; fi
  return "${rc}"
}

spec_warmup() {  # name port (SPEC_DIR: another directory's warmup.jsonl)
  bench_serve "$1" "$2" warmup 16 32 --dataset-name custom --dataset-path "${SPEC_DIR:-${SPEC_WORKLOADS}}/warmup.jsonl" \
    --custom-output-len 32 --skip-chat-template --disable-shuffle --no-oversample --max-concurrency 4
  rm -f "${OUT}/serve/$1_warmup.json"
}

spec_levels() {  # dataset: its concurrency levels in make_spec_workloads.py
  case "$1" in
    alpaca|humaneval) echo 1 4 16 64 ;;
    fewshot|docqa) echo 1 16 64 ;;
    *) echo 1 16 ;;
  esac
}

spec() {  # name port
  local dataset c rc=0
  spec_files && spec_warmup "$1" "$2" || return 1
  for dataset in alpaca humaneval gsm8k long gsm8k_think; do
    for c in $(spec_levels "${dataset}"); do spec_level "$1" "$2" "${dataset}" "${c}" || rc=1; done
  done
  return "${rc}"
}

spec1() {  # name port
  local dataset rc=0
  spec_files && spec_warmup "$1" "$2" || return 1
  for dataset in alpaca humaneval gsm8k long gsm8k_think; do spec_level "$1" "$2" "${dataset}" 1 || rc=1; done
  return "${rc}"
}

spechi() {  # name port
  local dataset c rc=0
  spec_files && spec_warmup "$1" "$2" || return 1
  for dataset in alpaca humaneval gsm8k long gsm8k_think; do
    for c in $(spec_levels "${dataset}"); do
      (( c >= 16 )) || continue
      spec_level "$1" "$2" "${dataset}" "${c}" || rc=1
    done
  done
  return "${rc}"
}

spec1hum() {  # name port
  spec_files && spec_warmup "$1" "$2" || return 1
  spec_level "$1" "$2" humaneval 1
}

spec_one() {  # name port one_<dataset>_c<level>[_at<clients>]: the warm-up, then that one file of prompts, at
  # its own concurrency or by <clients> clients (one_alpaca_c64_at16: alpaca's 256 prompts of c=64 by 16 clients)
  local level="${3#one_}" clients=""
  if [[ "${level}" == *_at[0-9]* ]]; then clients="${level##*_at}"; level="${level%_at*}"; fi
  [[ "${level}" =~ ^[a-z0-9_]+_c[0-9]+$ ]] || { log "workload $3: want one_<dataset>_c<level>[_at<clients>]"; return 1; }
  spec_files && spec_warmup "$1" "$2" || return 1
  [[ -f "${SPEC_WORKLOADS}/${level}.jsonl" ]] || { log "workload $3: no ${level}.jsonl"; return 1; }
  spec_level "$1" "$2" "${level%_c*}" "${level##*_c}" "${clients:+at${clients}}" "${clients}"
}

specpc() {  # name port
  local dataset c rc=0
  spec_files && spec_warmup "$1" "$2" || return 1
  for dataset in fewshot docqa; do
    for c in $(spec_levels "${dataset}"); do spec_level "$1" "$2" "${dataset}" "${c}" || rc=1; done
  done
  return "${rc}"
}

specpchi() {  # name port
  local dataset c rc=0
  spec_files && spec_warmup "$1" "$2" || return 1
  for dataset in fewshot docqa; do
    for c in $(spec_levels "${dataset}"); do
      (( c >= 16 )) || continue
      spec_level "$1" "$2" "${dataset}" "${c}" || rc=1
    done
  done
  return "${rc}"
}

specs() {  # name port: the model card's non-thinking sampling (vllm bench serve sends no top-k)
  local dataset c rc=0
  spec_files && spec_warmup "$1" "$2" || return 1
  for dataset in alpaca humaneval; do
    for c in 1 16; do
      BENCH_TEMPERATURE=0.7 BENCH_TOP_P=0.8 spec_level "$1" "$2" "${dataset}" "${c}" s || rc=1
    done
  done
  return "${rc}"
}

LONG_WORKLOADS="${Q}/long_workloads"
long_files() {  # make_long_workloads.py's files, made once per VM; a copy goes with the run's results
  if [[ ! -f "${LONG_WORKLOADS}/manifest.json" ]]; then
    "${PY}" -c "import datasets, pandas" 2>/dev/null ||
      uv pip install -p "${PY}" datasets pandas > "${OUT}/logs/long_deps.log" 2>&1 || return 1
    if ! "${PY}" "${CODE_DIR}/make_long_workloads.py" --model "${MODEL}" --out "${LONG_WORKLOADS}" \
        > "${OUT}/logs/long_workloads.log" 2>&1; then
      log "make_long_workloads.py failed"; tail -20 "${OUT}/logs/long_workloads.log" >&3; return 1
    fi
    grep Q35_WORKLOAD "${OUT}/logs/long_workloads.log" >&3
  fi
  mkdir -p "${OUT}/workloads/long" && cp "${LONG_WORKLOADS}"/* "${OUT}/workloads/long/"
}

think() {  # name port [levels]: Q7's long reasoning, greedy, up to Q35_THINK_TOKENS tokens a request
  local c rc=0
  long_files || return 1
  SPEC_DIR="${LONG_WORKLOADS}" spec_warmup "$1" "$2" || return 1
  for c in ${3:-1 16}; do
    SPEC_DIR="${LONG_WORKLOADS}" SPEC_TOKENS="${Q35_THINK_TOKENS:-16384}" SPEC_DETAILED=1 SPEC_TIMEOUT=3600 \
      POSITIONS_TEXTS=1 spec_level "$1" "$2" math_think "${c}" || rc=1
  done
  return "${rc}"
}

think16() { think "$1" "$2" 16; }

humrep() {  # name port: humaneval at c=16 and c=64, Q35_REPEATS (default 8) rounds of both (Q7l:
  # Q7h's two servers were 14-35 ms apart in TTFT p50 there, more than the effect it measures)
  local r c rc=0
  spec_files && spec_warmup "$1" "$2" || return 1
  for r in $(seq 1 "${Q35_REPEATS:-8}"); do
    for c in 16 64; do spec_level "$1" "$2" humaneval "${c}" "_r${r}" || rc=1; done
  done
  return "${rc}"
}

# --- answer accuracy (Q5d) -------------------------------------------------------
EVAL_WORKLOADS="${Q}/eval_workloads"
eval_files() {  # make_eval_workloads.py's files, made once per VM; a copy goes with the run's results
  if [[ ! -f "${EVAL_WORKLOADS}/manifest.json" ]]; then
    "${PY}" -c "import datasets, pandas" 2>/dev/null ||
      uv pip install -p "${PY}" datasets pandas > "${OUT}/logs/eval_deps.log" 2>&1 || return 1
    if ! "${PY}" "${CODE_DIR}/make_eval_workloads.py" --model "${MODEL}" --out "${EVAL_WORKLOADS}" \
        > "${OUT}/logs/eval_workloads.log" 2>&1; then
      log "make_eval_workloads.py failed"; tail -20 "${OUT}/logs/eval_workloads.log" >&3; return 1
    fi
    grep Q35_WORKLOAD "${OUT}/logs/eval_workloads.log" >&3
  fi
  mkdir -p "${OUT}/workloads/eval" && cp "${EVAL_WORKLOADS}"/* "${OUT}/workloads/eval/"
}

eval_warmup() {  # name port: GSM8K train questions in one batch of c=64, a few tokens each
  bench_serve "$1" "$2" warmup 64 32 --dataset-name custom --dataset-path "${EVAL_WORKLOADS}/warmup.jsonl" \
    --custom-output-len 32 --skip-chat-template --disable-shuffle --no-oversample --max-concurrency 64
  rm -f "${OUT}/serve/$1_warmup.json"
}

eval_level() {  # name port dataset max_tokens timeout: every GSM8K test problem at c=64, greedy, stopping at
  # EOS or at max_tokens; the outputs' texts kept (POSITIONS_TEXTS), then scored by gsm8k_score.py
  local name=$1 port=$2 dataset=$3 tokens=$4 longest rc
  eval_files || return 1
  longest="$("${PY}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["files"][sys.argv[2]]["tokens_max"])' \
    "${EVAL_WORKLOADS}/manifest.json" "${dataset}_c64.jsonl")" || { log "${dataset}: not in the manifest"; return 1; }
  if (( longest + tokens > MAX_LEN || tokens > NEW_TOKENS )); then
    log "${dataset}: ${longest} prompt + ${tokens} output tokens need Q35_MAX_MODEL_LEN $(( longest + tokens )) or more (now ${MAX_LEN})"
    return 1
  fi
  eval_warmup "${name}" "${port}" || return 1
  SPEC_DIR="${EVAL_WORKLOADS}" SPEC_TOKENS="${tokens}" SPEC_DETAILED=1 SPEC_TIMEOUT="$5" POSITIONS_TEXTS=1 \
    spec_level "${name}" "${port}" "${dataset}" 64
  rc=$?
  "${PY}" "${CODE_DIR}/gsm8k_score.py" "${OUT}/serve/${name}_${dataset}_c64.itls.json.gz" \
    --answers "${EVAL_WORKLOADS}/answers.json" --file "${dataset}_c64.jsonl" --max-tokens "${tokens}" \
    --out "${OUT}/serve/${name}_${dataset}_c64.score.json" >&3 || rc=1
  return "${rc}"
}

gsm8keval() { eval_level "$1" "$2" gsm8k_eval "${Q35_EVAL_TOKENS:-2048}" "${Q35_EVAL_TIMEOUT:-1800}"; }
gsm8kevalthink() { eval_level "$1" "$2" gsm8k_eval_think "${Q35_EVAL_THINK_TOKENS:-8192}" "${Q35_EVAL_TIMEOUT:-5400}"; }

# --- servers -----------------------------------------------------------------
VARGS=()
VENV=()
WRAP=()
variant_flags() {  # engine variant: fills VARGS (server arguments), VENV (environment), WRAP (a command around the server)
  VARGS=(); VENV=(); WRAP=()
  # nano: a warning in the server log for every Triton kernel compiled once it serves (compile_log.py).
  [[ "$1" == nano ]] && VENV+=(NANO_LOG_COMPILES=1)
  local v
  for v in ${2//+/ }; do
    case "$1:${v}" in
      vllm:mtp[1-5]) VARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${v#mtp}}") ;;
      vllm:dflash[0-9]*) VARGS+=(--speculative-config
        "{\"method\": \"dflash\", \"model\": \"$(model_dir dflash)\", \"num_speculative_tokens\": ${v#dflash}}") ;;
      vllm:nopc) VARGS+=(--no-enable-prefix-caching) ;;
      vllm:gdncuda) VENV+=(VLLM_GDN_DECODE_KERNEL=cuda) ;;
      vllm:mbt[0-9]*) VARGS+=(--max-num-batched-tokens "${v#mbt}") ;;
      vllm:kvint8pth) VARGS+=(--kv-cache-dtype int8_per_token_head) ;;
      vllm:kvfp8) VARGS+=(--kv-cache-dtype fp8) ;;
      sglang:nextn) VARGS+=(--speculative-algorithm NEXTN --speculative-num-steps 3
        --speculative-eagle-topk 1 --speculative-num-draft-tokens 4) ;;
      sglang:dflash[0-9]*) VARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path
        "$(model_dir dflash)" --speculative-dflash-block-size "${v#dflash}") ;;
      # 0.5.23 refuses no_buffer with its overlap scheduler on (run s17).
      sglang:nobuf) VARGS+=(--mamba-radix-cache-strategy no_buffer --disable-overlap-schedule) ;;
      sglang:mcache[0-9]*) VARGS+=(--max-mamba-cache-size "${v#mcache}") ;;
      sglang:ssmbf16) VARGS+=(--mamba-ssm-dtype bfloat16) ;;
      sglang:triton) VARGS+=(--attention-backend triton --sampling-backend pytorch) ;;
      nano:torch) VENV+=(ATTENTION_BACKEND=torch LINEAR_BACKEND=torch USE_TRITON=false) ;;
      # An 8-bit KV cache of the attention layers (kernels/kv_pairs.py), by codec.
      nano:kvfp8) VENV+=(KV_CACHE_DTYPE=fp8 NANO_KV_CODEC=fp8) ;;
      nano:kvint8) VENV+=(KV_CACHE_DTYPE=fp8 NANO_KV_CODEC=int8) ;;
      nano:sync) VENV+=(ASYNC_SCHEDULING=false) ;;
      nano:mp) VENV+=(ENGINE_MULTIPROCESS=true) ;;
      nano:inproc) VENV+=(ENGINE_MULTIPROCESS=false ENGINE_CORE_READER_THREAD=false) ;;
      nano:noreader) VENV+=(ENGINE_CORE_READER_THREAD=false) ;;
      nano:notok) VENV+=(TOKENIZE_IN_THREAD=false) ;;
      nano:reader) VENV+=(ENGINE_CORE_READER_THREAD=true) ;;
      nano:tokthread) VENV+=(TOKENIZE_IN_THREAD=true) ;;
      nano:prefetch) VENV+=(NANO_W4_PREFETCH=1) ;;
      # cProfile of the host's launch of prompt steps (core.py's NANO_PYTHON_PROFILE): it slows
      # them, so a server run of its own; read into serve/<label>_pyprof.txt when the server stops.
      nano:pyprof) VENV+=(NANO_PYTHON_PROFILE="${OUT}/serve/${label}_pyprof.prof") ;;
      # Every launch of the Qwen kernels through Triton's own launch path (kernels/fast_launch.py off).
      nano:noflaunch) VENV+=(NANO_FAST_LAUNCH=0) ;;
      nano:chunk) VENV+=(NANO_GDN_CHUNK=0) ;;
      nano:nochunk) VENV+=(NANO_GDN_CHUNK=off) ;;
      nano:chunk[0-9]*) VENV+=(NANO_GDN_CHUNK="${v#chunk}") ;;
      nano:eager) VENV+=(ENFORCE_EAGER=true) ;;
      nano:seqs[0-9]*) VENV+=(MAX_NUM_SEQS="${v#seqs}") ;;
      nano:mbt[0-9]*) VENV+=(MAX_NUM_BATCHED_TOKENS="${v#mbt}") ;;
      nano:burst[0-9]*at[0-9]*) local big="${v#burst}"
        VENV+=(BACKLOG_MAX_NUM_BATCHED_TOKENS="${big%%at*}" BACKLOG_PREFILL_TOKENS="${v##*at}") ;;
      nano:nopc) VENV+=(ENABLE_PREFIX_CACHE=false) ;;
      nano:dflash[0-9]*) VENV+=(SPECULATIVE_MODEL="$(model_dir dflash)" NUM_SPECULATIVE_TOKENS="${v#dflash}") ;;
      nano:fixed) VENV+=(SPECULATIVE_POLICY=fixed) ;;
      nano:vl[0-9_]*) local lens="${v#vl}"; VENV+=(SPECULATIVE_VERIFY_LENS="${lens//_/,}") ;;
      nano:dw4) VENV+=(SPECULATIVE_WEIGHT_QUANT=w4a16) ;;
      nano:dq[0-9]*) VENV+=(SPECULATIVE_QUANT_MAX_ROWS="${v#dq}") ;;
      nano:dh8) VENV+=(SPECULATIVE_HEAD_QUANT=w8a16) ;;
      nano:dh4) VENV+=(SPECULATIVE_HEAD_QUANT=w4a16) ;;
      nano:dt[0-9]*) VENV+=(SPECULATIVE_DRAFT_TEMPERATURE="${v#dt}") ;;
      # The drafter's layers as its checkpoint was trained (causal and sliding-window
      # layers, Q7c): dla on (Qwen's default since Q7c), dlaoff off.
      nano:dla) VENV+=(SPECULATIVE_LAYER_ATTENTION=true) ;;
      nano:dlaoff) VENV+=(SPECULATIVE_LAYER_ATTENTION=false) ;;
      # The policy's step times per verify length (Q7d): cpl on, cploff off.
      nano:cpl) VENV+=(SPECULATIVE_COST_PER_LENGTH=true) ;;
      nano:cploff) VENV+=(SPECULATIVE_COST_PER_LENGTH=false) ;;
      # The block attention's launches for speculative steps (Q7g-Q7h): blk on, blkoff off.
      nano:blk) VENV+=(SPECULATIVE_BLOCK_LAUNCH=true) ;;
      nano:blkoff) VENV+=(SPECULATIVE_BLOCK_LAUNCH=false) ;;
      nano:pw[0-9]*) VENV+=(SPECULATIVE_PROMPT_WEIGHT="${v#pw}") ;;
      nano:first) VENV+=(FIRST_TOKENS_FIRST=true) ;;
      nano:early) VENV+=(SEND_COLLECTED_EARLY=true) ;;
      nano:drain) VENV+=(DRAIN_AFTER_COLLECT=true) ;;
      nano:io) VENV+=(FIRST_TOKENS_FIRST=true SEND_COLLECTED_EARLY=true DRAIN_AFTER_COLLECT=true) ;;
      nano:noio) VENV+=(FIRST_TOKENS_FIRST=false SEND_COLLECTED_EARLY=false DRAIN_AFTER_COLLECT=false) ;;
      nano:tb) VENV+=(TOKENIZE_BATCH=true) ;;
      # The frontend's per-token work (fast_stream_output): fso on, fsooff off (the
      # default since Q7l).
      nano:fso) VENV+=(FAST_STREAM_OUTPUT=true) ;;
      nano:fsooff) VENV+=(FAST_STREAM_OUTPUT=false) ;;
      nano:rayon[0-9]*) VENV+=(RAYON_NUM_THREADS="${v#rayon}") ;;
      # The split verify / commit kernels by sequences (qwen35.GDN_VERIFY_SPLITS): gvsoff (whole
      # heads always, as before Q4d), gvs<rows>x[c|p]<columns>[x<warps>][b<min block>][_<rows>x..] (c:
      # the chunk kernels, Q4e; p: the prep kernels, Q4r; b: blocks of at least that many tokens), for
      # the captured cycles and the eager steps both; gvseoff / gvse..: the eager steps' table alone
      # (qwen35.GDN_VERIFY_SPLITS_EAGER, Q4t); gcd<dot>: the chunk kernels' tl.dot precision
      # (gdn_verify.CHUNK_DOT).
      nano:gvsoff) VENV+=(NANO_GDN_VERIFY_SPLITS=off) ;;
      nano:gvs[0-9]*) local splits="${v#gvs}"; splits="${splits//x/:}"; splits="${splits//b/@}"
        VENV+=(NANO_GDN_VERIFY_SPLITS="${splits//_/,}") ;;
      nano:gvseoff) VENV+=(NANO_GDN_VERIFY_SPLITS_EAGER=off) ;;
      nano:gvse[0-9]*) local splits="${v#gvse}"; splits="${splits//x/:}"; splits="${splits//b/@}"
        VENV+=(NANO_GDN_VERIFY_SPLITS_EAGER="${splits//_/,}") ;;
      nano:gcd*) VENV+=(NANO_GDN_CHUNK_DOT="${v#gcd}") ;;
      nano:h2) VENV+=(LM_HEAD_QUANT=two_stage) ;;
      nano:h0) VENV+=(LM_HEAD_QUANT=none) ;;
      nano:share) VENV+=(SHARE_PREFILL_BUDGET=true) ;;
      nano:ckpt[0-9]*) VENV+=(NUM_STATE_CHECKPOINTS="${v#ckpt}") ;;
      nano:cki[0-9]*) VENV+=(STATE_CHECKPOINT_INTERVAL="${v#cki}") ;;
      nano:ckptlru) VENV+=(STATE_CHECKPOINT_EVICTION=lru) ;;
      # Where state checkpoints live (Q7e): KV blocks, or slots of their own.
      nano:ckv) VENV+=(STATE_CHECKPOINT_MEMORY=kv) ;;
      nano:ckslots) VENV+=(STATE_CHECKPOINT_MEMORY=slots) ;;
      nano:ckst[0-9]*) VENV+=(STATE_CHECKPOINT_STAGING="${v#ckst}") ;;
      # The engine's step trace (core.py's NANO_STEP_TRACE; step_trace.py, summarize.py).
      nano:trace) VENV+=(NANO_STEP_TRACE="${OUT}/serve/${label}_trace.jsonl") ;;
      # The core starts and stops the CUDA profiler (core.py's NANO_PROFILE_WINDOW); nsys_finish.
      nano:nsys) VENV+=(NANO_NVTX=1 NANO_PROFILE_WINDOW="${Q35_PROFILE_WINDOW:-48:600}")
        WRAP=("$(find_nsys)" profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi
          --capture-range-end=stop --sample=none --cpuctxsw=none -f true -o "${OUT}/nsys/${label}")
        [[ -n "${WRAP[0]}" ]] || { log "nsys not installed"; return 1; } ;;
      # This server's nsys window instead of Q35_PROFILE_WINDOW (after nsys in the variant: env keeps the last).
      nano:pwin[0-9]*_[0-9]*) local window="${v#pwin}"; VENV+=(NANO_PROFILE_WINDOW="${window/_/:}") ;;
      *) log "unknown variant '${v}' for $1"; return 1 ;;
    esac
  done
}

snapshot() {  # name port: the server's /metrics around a workload, and nano's /stats (its caches' counters)
  curl -sf "http://127.0.0.1:$2/metrics" > "${OUT}/serve/$1.metrics.txt" 2>/dev/null || rm -f "${OUT}/serve/$1.metrics.txt"
  curl -sf "http://127.0.0.1:$2/stats" > "${OUT}/serve/$1.stats.json" 2>/dev/null || rm -f "${OUT}/serve/$1.stats.json"
}

facts() {  # label: what the server said about its kernels, caches and limits
  grep -iE 'marlin|quantiz|gdn|mamba|linear.attn|kv cache|state pool|hybrid|attention backend|attn backend|batched.tokens|cudagraph|cuda graph|prefix|max_num_seqs|speculative|version|compiled|warm' \
    "${OUT}/logs/$1_server.log" | grep -v 'Attempted to load weight\|Prefill batch\|Decode batch' | cut -c1-400 | awk '!seen[$0]++' | head -60 > "${OUT}/serve/$1_facts.txt"
}

run_server() {  # engine model label workloads [variant]
  local engine=$1 key=$2 label=$3 workloads=$4 variant=${5:-} dir port ready cmd=() w rc=0
  dir="$(model_dir "${key}")" || { log "unknown model ${key}"; return 1; }
  [[ -f "${dir}/config.json" ]] || { log "${label}: no checkpoint in ${dir}"; return 1; }
  variant_flags "${engine}" "${variant}" || return 1
  case "${engine}" in
    vllm)
      port=8000; ready=/health
      # shellcheck disable=SC2206  # VLLM_ARGS is a word list
      cmd=(env ${VENV[@]+"${VENV[@]}"} "${VENVS}/vllm/bin/vllm" serve "${dir}" --served-model-name "${MODEL}"
        --host 127.0.0.1 --port 8000 --max-model-len "${MAX_LEN}" --seed 0 ${VLLM_ARGS} ${VARGS[@]+"${VARGS[@]}"}) ;;
    sglang)
      port=30000; ready=/health_generate
      # shellcheck disable=SC2206
      cmd=(env "PATH=${VENVS}/sglang/bin:${PATH}" ${VENV[@]+"${VENV[@]}"} "${VENVS}/sglang/bin/python"
        -m sglang.launch_server --model-path "${dir}" --served-model-name "${MODEL}" --host 127.0.0.1
        --port 30000 --context-length "${MAX_LEN}" --random-seed 0 ${SGLANG_ARGS} ${VARGS[@]+"${VARGS[@]}"}) ;;
    nano)
      port=8001; ready=/ready
      # The variant's settings come last: env keeps the last assignment of a name.
      nano_env
      cmd=(${WRAP[@]+"${WRAP[@]}"} env "${NANO_ENV[@]}" MODEL_NAME="${dir}" SERVED_MODEL_NAME="${MODEL}" DTYPE=bfloat16 HOST=127.0.0.1 PORT=8001
        MAX_MODEL_LEN="${MAX_LEN}" MAX_NEW_TOKENS="${NEW_TOKENS}" REQUEST_MAX_TOKENS="${NEW_TOKENS}"
        MAX_NUM_SEQS=64 MAX_CONCURRENT_REQUESTS=256
        MAX_NUM_BATCHED_TOKENS=1536 ENGINE_MULTIPROCESS=true ENGINE_CORE_READER_THREAD=true TOKENIZE_IN_THREAD=true ${VENV[@]+"${VENV[@]}"}
        "${PY}" -m src.serving.nano_vllm.server --config "${REPO_DIR}/config/nano_vllm_config.yaml") ;;
    *) log "unknown engine ${engine}"; return 1 ;;
  esac
  if ! start_server "${label}" "${port}" "${ready}" "${cmd[@]}"; then
    [[ "${engine}" == sglang && "+${variant}+" != *+triton+* ]] || return 1
    # flashinfer's JIT needs an nvcc that matches torch's CUDA; Triton kernels need none.
    log "${label} failed with SGLang's default backends; retrying with triton attention"
    mv "${OUT}/logs/${label}_server.log" "${OUT}/logs/${label}_server_default.log"
    start_server "${label}" "${port}" "${ready}" "${cmd[@]}" \
      --attention-backend triton --sampling-backend pytorch || return 1
  fi
  facts "${label}"
  for w in ${workloads//,/ }; do
    snapshot "${label}_${w}_before" "${port}"
    case "${w}" in
      one_*) spec_one "${label}" "${port}" "${w}" || rc=1 ;;
      *) "${w}" "${label}" "${port}" || rc=1 ;;
    esac
    snapshot "${label}_${w}_after" "${port}"
  done
  facts "${label}"
  if (( ${#WRAP[@]} )); then nsys_finish "${label}" || rc=1; fi
  stop_server
  pyprof_report "${label}"
  return "${rc}"
}

pyprof_report() {  # label: the statistics NANO_PYTHON_PROFILE left (variant pyprof), as text
  local prof="${OUT}/serve/$1_pyprof.prof" kind
  for kind in "" .large; do
    [[ -f "${prof}${kind}" ]] || continue
    "${PY}" - "${prof}${kind}" > "${OUT}/serve/$1_pyprof${kind}.txt" 2>&1 <<'PYEOF'
import pstats, sys
stats = pstats.Stats(sys.argv[1])
print(f"{stats.total_calls} calls, {stats.total_tt:.3f} s")
stats.sort_stats("tottime").print_stats(45)
stats.sort_stats("cumulative").print_stats(60)
PYEOF
  done
}

nano_server_pids() {  # the Python processes of nano's server (nsys's own command line names it too)
  # and their children: with ENGINE_MULTIPROCESS (variant mp) the engine core is a spawned process,
  # which nsys also waits for before it writes the report.
  local pid child
  for pid in $(pgrep -f 'src.serving.nano_vllm.server'); do
    [[ "$(basename "$(ps -o comm= -p "${pid}")")" == python* ]] || continue
    echo "${pid}"
    for child in $(pgrep -P "${pid}"); do
      [[ "$(basename "$(ps -o comm= -p "${child}")")" == python* ]] && echo "${child}"
    done
  done
}

nsys_finish() {  # label: stop the server inside nsys, which then writes the report; then nsys_steps.py
  # A background job of a script ignores SIGINT, so nsys may never see one: the server gets
  # SIGTERM instead, and nsys writes the report when its application has exited.
  local label=$1 i rep="${OUT}/nsys/$1" pids
  pids="$(nano_server_pids)"
  [[ -n "${pids}" ]] && kill -TERM ${pids} 2>/dev/null
  for i in $(seq 300); do
    kill -0 "${SERVER_PID}" 2>/dev/null || break
    (( i == 60 )) && pids="$(nano_server_pids)" && [[ -n "${pids}" ]] && kill -KILL ${pids} 2>/dev/null
    sleep 2
  done
  [[ -f "${rep}.nsys-rep" ]] || { log "${label}: no nsys report"; return 1; }
  if ! "$(find_nsys)" export --type sqlite -f true -o "${rep}.sqlite" "${rep}.nsys-rep" > "${OUT}/logs/${label}_nsys_export.log" 2>&1; then
    log "${label}: nsys export failed"; tail -20 "${OUT}/logs/${label}_nsys_export.log" >&3; return 1
  fi
  if ! "${PY}" "${CODE_DIR}/nsys_steps.py" "${rep}.sqlite" --trace "${OUT}/serve/${label}_trace.jsonl" \
      --dump "${rep}_events.json.gz" --out "${rep}_steps.json" > "${rep}_steps.md" 2> "${OUT}/logs/${label}_nsys_steps.log"; then
    log "${label}: nsys_steps.py failed"; tail -20 "${OUT}/logs/${label}_nsys_steps.log" >&3; return 1
  fi
  log "${label}: $(sed -n 2p "${rep}_steps.md")"
}

serve_runs() {  # entries...
  local entry engine key label workloads variant rc=0
  for entry in "$@"; do
    IFS=: read -r engine key label workloads variant <<< "${entry}"
    log "serve ${label}: ${engine} on ${key}, ${workloads}${variant:+ (${variant})}"
    run_server "${engine}" "${key}" "${label}" "${workloads}" "${variant}" || { rc=1; log "${label} failed"; }
  done
  return "${rc}"
}

# --- nano_vllm ---------------------------------------------------------------
# nano_vllm runs in the vLLM venv (its torch and triton). Its CUDA kernels are
# built by torch.utils.cpp_extension with the nvcc on PATH, which has to be the
# CUDA major version torch was built with (the image's 13.0 for torch +cu130).
NANO_ENV=()
nano_env() {  # fills NANO_ENV: what nano_vllm and its JIT builds need
  local arch
  arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')"
  NANO_ENV=("PATH=${VENVS}/vllm/bin:${PATH}" "PYTHONPATH=${REPO_DIR}" "TORCH_EXTENSIONS_DIR=${Q}/torch_ext"
    "TORCH_CUDA_ARCH_LIST=${arch:-8.0}")
}

nano() {  # command or shell function...: run under NANO_ENV
  nano_env
  ( export "${NANO_ENV[@]}"; "$@" )
}

nano_deps() {
  uv pip install -p "${PY}" pytest ninja nanobind datasets || return 1
  "${PY}" -c "import torch, triton, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| triton', triton.__version__, '| transformers', transformers.__version__, '| Qwen3.5 in transformers:', hasattr(transformers, 'Qwen3_5ForCausalLM'))"
  echo "nvcc: $(command -v nvcc) $(nvcc --version 2>/dev/null | tail -1)"
}

tests_step() {  # lib.sh's gpu_tests takes its paths from P1_TESTS
  mkdir -p "${OUT}/tests"
  P1_TESTS="${Q35_TESTS:-}" nano gpu_tests
}

kbench_step() {
  local part
  for part in ${Q35_KBENCH_PARTS:-gdn check chunks prefill}; do
    case "${part}" in
      w4) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" w4 --batches "${Q35_KBENCH_W4_BATCHES:-1,16,64,128,256,512}" \
        ${Q35_KBENCH_W4_LARGE_FROM:+--large-from "${Q35_KBENCH_W4_LARGE_FROM}"} \
        --out "${OUT}/kbench/w4.json" || return 1 ;;
      mma) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" mma --out "${OUT}/kbench/mma.json" || return 1 ;;
      verify) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" verify \
        ${Q35_KBENCH_VERIFY_SHAPES:+--shapes "${Q35_KBENCH_VERIFY_SHAPES}"} \
        ${Q35_KBENCH_VERIFY_BUILDS:+--builds "${Q35_KBENCH_VERIFY_BUILDS}"} --out "${OUT}/kbench/verify.json" || return 1 ;;
      draft) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" draft \
        ${Q35_KBENCH_DRAFT_BATCHES:+--batches "${Q35_KBENCH_DRAFT_BATCHES}"} --out "${OUT}/kbench/draft.json" || return 1 ;;
      w4step) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" w4step --rows "${Q35_KBENCH_W4STEP_ROWS:-1024,2048,4096}" \
        --out "${OUT}/kbench/w4step.json" || return 1 ;;
      dense) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" dense --batches "${Q35_KBENCH_DENSE_BATCHES:-1,16,64,128,256}" \
        --blocks "${Q35_KBENCH_DENSE_BLOCKS:-1x4096,2x2048,4x1024,8x1024,16x512}" --out "${OUT}/kbench/dense.json" || return 1 ;;
      attention) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" attention \
        ${Q35_KBENCH_ATTN_CONFIGS:+--configs "${Q35_KBENCH_ATTN_CONFIGS}"} \
        ${Q35_KBENCH_ATTN_SHAPES:+--shapes "${Q35_KBENCH_ATTN_SHAPES}"} \
        --out "${OUT}/kbench/attention.json" || return 1 ;;
      gdn) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" gdn --batches "${Q35_KBENCH_BATCHES:-1,16,64}" \
        --warps "${Q35_KBENCH_WARPS:-1,2,4}" --out "${OUT}/kbench/gdn.json" || return 1 ;;
      check) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" check --out "${OUT}/kbench/gdn_check.json" || return 1 ;;
      chunks) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" chunks \
        --shapes "${Q35_KBENCH_SHAPES:-1:1024,2:1024,8:1024,64:128}" --out "${OUT}/kbench/gdn_chunks.json" || return 1 ;;
      kv8) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" kv8 \
        ${Q35_KBENCH_KV8_PARTS:+--parts "${Q35_KBENCH_KV8_PARTS}"} \
        ${Q35_KBENCH_KV8_DECODE_SHAPES:+--decode-shapes "${Q35_KBENCH_KV8_DECODE_SHAPES}"} \
        ${Q35_KBENCH_KV8_VERIFY_SHAPES:+--verify-shapes "${Q35_KBENCH_KV8_VERIFY_SHAPES}"} \
        ${Q35_KBENCH_KV8_PREFILL_SHAPES:+--prefill-shapes "${Q35_KBENCH_KV8_PREFILL_SHAPES}"} \
        ${Q35_KBENCH_KV8_WRITE_SHAPES:+--write-shapes "${Q35_KBENCH_KV8_WRITE_SHAPES}"} \
        ${Q35_KBENCH_KV8_DECODE_TILES:+--decode-tiles "${Q35_KBENCH_KV8_DECODE_TILES}"} \
        ${Q35_KBENCH_KV8_VERIFY_TILES:+--verify-tiles "${Q35_KBENCH_KV8_VERIFY_TILES}"} \
        ${Q35_KBENCH_KV8_PREFILL_TILES:+--prefill-tiles "${Q35_KBENCH_KV8_PREFILL_TILES}"} \
        ${Q35_KBENCH_KV8_CODECS:+--codecs "${Q35_KBENCH_KV8_CODECS}"} ${Q35_KBENCH_KV8_FP8PY:+--fp8py} \
        --out "${OUT}/kbench/kv8.json" || return 1 ;;
      block) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" block \
        ${Q35_KBENCH_BLOCK_PARTS:+--parts "${Q35_KBENCH_BLOCK_PARTS}"} \
        ${Q35_KBENCH_BLOCK_SHAPES:+--shapes "${Q35_KBENCH_BLOCK_SHAPES}"} \
        ${Q35_KBENCH_BLOCK_DRAFTER_SHAPES:+--drafter-shapes "${Q35_KBENCH_BLOCK_DRAFTER_SHAPES}"} \
        ${Q35_KBENCH_BLOCK_CONFIGS:+--configs "${Q35_KBENCH_BLOCK_CONFIGS}"} \
        ${Q35_KBENCH_BLOCK_DRAFTER_CONFIGS:+--drafter-configs "${Q35_KBENCH_BLOCK_DRAFTER_CONFIGS}"} \
        ${Q35_KBENCH_BLOCK_ORDERS:+--orders "${Q35_KBENCH_BLOCK_ORDERS}"} \
        --out "${OUT}/kbench/block.json" || return 1 ;;
      prefill) nano "${PY}" "${CODE_DIR}/kbench_qwen35.py" prefill \
        --shapes "${Q35_KBENCH_SHAPES:-1:1024,2:1024,8:1024,64:128}" \
        --builds "${Q35_KBENCH_BUILDS:-8:1,16:1,32:1,32:2,64:1,64:2,64:4,128:1,128:2,128:4}" \
        ${Q35_KBENCH_RULES:+--rules "${Q35_KBENCH_RULES}"} \
        ${Q35_KBENCH_CHUNK_BUILDS:+--chunk-builds "${Q35_KBENCH_CHUNK_BUILDS}"} \
        --out "${OUT}/kbench/gdn_prefill.json" || return 1 ;;
      *) echo "unknown kbench part ${part}"; return 1 ;;
    esac
  done
  # The per-tile times are in the JSON and the summary; the console gets the totals.
  grep -h 'Q35_KBENCH\|Q35_KCHECK\|Q35_KCHUNKS\|Q35_KPREFILL\|Q35_KW4\|Q35_KW4STEP\|Q35_KDENSE\|Q35_KATTN\|Q35_KMMA\|Q35_KDRAFT\|Q35_KVERIFY\|Q35_KBLOCK\|Q35_KKV8' "${OUT}/logs/kbench.log" |
    sed 's/"nano [0-9x ]*": [0-9.]*, //g' | cut -c1-600 >&3
}

nano_step() {
  local rc=0 key="${Q35_NANO_MODEL:-bf16}" dir reference=()
  local backends="${Q35_NANO_BACKENDS:-torch:torch,triton:cuda:triton:torch,triton:triton,triton:cuda}"
  dir="$(model_dir "${key}")" || { echo "unknown model ${key}"; return 1; }
  [[ "${key}" == bf16 ]] || reference=(--reference dequant --name "parity_${key}")
  nano "${PY}" "${CODE_DIR}/nano_q35.py" parity --model "${dir}" --out "${OUT}/quality" \
    --backends "${backends}" ${reference[@]+"${reference[@]}"} || rc=1
  if [[ -n "${Q35_NANO_PARITY_CHUNK:-}" ]]; then  # the same with the delta rule in chunks (kernels/gdn_chunk.py)
    nano env NANO_GDN_CHUNK="${Q35_NANO_PARITY_CHUNK}" "${PY}" "${CODE_DIR}/nano_q35.py" parity --model "${dir}" \
      --out "${OUT}/quality/chunk" --backends "${backends##*,}" ${reference[@]+"${reference[@]}"} || rc=1
  fi
  nano "${PY}" "${CODE_DIR}/nano_q35.py" decode --model "${dir}" --label "nano_${key}" --backends "${backends}" \
    --runs "${Q35_NANO_RUNS:-1:128:128,16:1024:128,64:1024:128}" --modes "${Q35_NANO_MODES:-graph}" \
    --scheduling "${Q35_NANO_SCHEDULING:-async}" --out "${OUT}/offline/nano_${key}.json" || rc=1
  if [[ -n "${Q35_NANO_SAMPLING:-}" ]]; then
    local temperature top_p top_k
    IFS=: read -r temperature top_p top_k <<< "${Q35_NANO_SAMPLING}"
    # The last backends entry only: the others are there to compare kernels, not samplers.
    nano "${PY}" "${CODE_DIR}/nano_q35.py" decode --model "${dir}" --label "nano_${key}" --backends "${backends##*,}" \
      --runs "${Q35_NANO_RUNS:-1:128:128,16:1024:128,64:1024:128}" --temperature "${temperature}" \
      --top-p "${top_p:-1.0}" --top-k "${top_k:-0}" --out "${OUT}/offline/nano_${key}_sampled.json" || rc=1
  fi
  grep -h 'Q35_PARITY\|Q35_OFFLINE' "${OUT}/logs/nano.log" | cut -c1-600 >&3
  return "${rc}"
}

prefill_step() {
  local key rc=0 mine="${Q35_PREFILL_MODEL:-bf16}"
  nano "${PY}" "${CODE_DIR}/nano_q35.py" prefill --model "$(model_dir "${mine}")" --label "nano_${mine}" \
    --backends "${Q35_PREFILL_BACKENDS:-triton:cuda}" \
    --runs "${Q35_PREFILL_RUNS:-1:1024,16:1024,64:1024,64:256-1024}" \
    --budgets "${Q35_PREFILL_BUDGETS:-2048,8192}" --variants "${Q35_PREFILL_VARIANTS:-kernel,groups}" \
    ${Q35_PREFILL_RULE_TIERS:+--rule-tiers "${Q35_PREFILL_RULE_TIERS}"} \
    ${Q35_PREFILL_MAX_LEN:+--max-model-len "${Q35_PREFILL_MAX_LEN}"} \
    --out "${OUT}/offline/nano_${mine}_prefill.json" || rc=1
  for key in ${Q35_PREFILL_VLLM-bf16}; do
    [[ "${key}" == none ]] && continue  # the driver does not pass an empty variable on
    offline_run "${key}" "vllm_${key}_uncached" "${Q35_PREFILL_VLLM_RUNS:-1:1024:16,16:1024:16,64:1024:16}" \
      --llm-kwargs '{"enable_prefix_caching": false}' || rc=1
  done
  # The stages are in the JSON; the console gets the totals.
  grep -h 'Q35_PREFILL\|Q35_OFFLINE' "${OUT}/logs/prefill.log" | sed 's/, "stages": .*/}/' | cut -c1-600 >&3
  return "${rc}"
}

# --- steps -------------------------------------------------------------------
offline_run() {  # key label runs [vllm_offline_q35.py arguments...]
  local key=$1 label=$2 runs=$3; shift 3
  "${PY}" "${CODE_DIR}/vllm_offline_q35.py" --model "$(model_dir "${key}")" --label "${label}" \
    --runs "${runs}" --out "${OUT}/offline/${label}.json" "$@"
}

smoke_step() {
  local key rc=0
  for key in ${Q35_SMOKE_MODELS:-bf16 w4a w4b}; do
    [[ -f "$(model_dir "${key}")/config.json" ]] || { echo "no checkpoint for ${key}"; rc=1; continue; }
    offline_run "${key}" "smoke_vllm_${key}" 1:64:32 || rc=1
  done
  grep -h Q35_OFFLINE "${OUT}/logs/smoke.log" >&3
  # shellcheck disable=SC2086
  serve_runs ${SMOKE_RUNS} || rc=1
  return "${rc}"
}

offline() {
  local key rc=0 runs="${Q35_OFFLINE_RUNS:-1:128:256,16:1024:256,64:1024:256,128:1024:256,256:512:256}"
  for key in ${Q35_OFFLINE_MODELS:-bf16 w4a w4b}; do
    offline_run "${key}" "vllm_${key}" "${runs}" || rc=1
  done
  grep -h Q35_OFFLINE "${OUT}/logs/offline.log" >&3
  return "${rc}"
}

nsys_step() {
  local spec key mine b i o backends label rc=0 replay=()
  [[ "${Q35_NSYS_REPLAY:-0}" == 1 ]] && replay=(--profile-replay)
  for spec in ${Q35_NSYS:-w4a:1:128:256 w4a:64:1024:256 bf16:1:128:256 bf16:64:1024:256}; do
    IFS=: read -r key b i o backends <<< "${spec}"
    if [[ "${key}" == nano* ]]; then
      mine="${key#nano}"; mine="${mine:-bf16}"
      backends="${backends:-triton-cuda}"
      label="nano_${mine}_${backends//-/_}_b${b}"
      nano nsys_run "${label}" "${PY}" "${CODE_DIR}/nano_q35.py" decode --model "$(model_dir "${mine}")" \
        --label "nano_${mine}" --backends "${backends//-/:}" --runs "${b}:${i}:${o}" --profile-steps 64 \
        ${replay[@]+"${replay[@]}"} --out "${OUT}/offline/nsys_${label}.json" || rc=1
      continue
    fi
    nsys_run "vllm_${key}_b${b}" "${PY}" "${CODE_DIR}/vllm_offline_q35.py" --model "$(model_dir "${key}")" \
      --label "nsys_vllm_${key}_b${b}" --runs "${b}:${i}:${o}" --profile-steps 64 \
      --out "${OUT}/offline/nsys_vllm_${key}_b${b}.json" || rc=1
  done
  return "${rc}"
}

ncu_gemm() {  # the 4-bit products of a prefill-sized step under ncu's full set (gemm_ncu.py)
  local label=gemm_w4 ncu kernel file
  nano ncu_run "${label}" "${Q35_NCU_LAUNCHES:-40}" --set full --import-source yes -- \
    "${PY}" "${CODE_DIR}/kbench_qwen35.py" gemm_profile --rows "${Q35_NCU_ROWS:-2048}" \
    --shapes "${Q35_NCU_SHAPES:-gate_up,down}" --out "${OUT}/ncu/${label}_plan.json" || return 1
  "${PY}" "${CODE_DIR}/gemm_ncu.py" "${OUT}/ncu/${label}_raw.csv" "${OUT}/ncu/${label}_plan.json" \
    --out "${OUT}/ncu/${label}_kernels.json" > "${OUT}/ncu/${label}.md" || return 1
  cat "${OUT}/ncu/${label}.md" >&3
  ncu="$(find_ncu)"
  # ncu's own reading of each kernel (its rules name bank conflicts, stalls and the like).
  "${ncu}" --import "${OUT}/ncu/${label}.ncu-rep" --page details --csv > "${OUT}/ncu/${label}_details.csv" 2>&1 || true
  # Stall samples by SASS instruction, for the first launch of each 4-bit kernel.
  for kernel in w4g32_kernel w4g32_large_kernel; do
    file="${OUT}/ncu/${label}_${kernel}_source.csv"
    "${ncu}" --import "${OUT}/ncu/${label}.ncu-rep" --page source --csv --print-source sass \
      --kernel-name "regex:${kernel}" --launch-count 1 > "${file}" 2>&1 ||
      echo "source page of ${kernel}: ncu exit $?, see ${file}" >&3
  done
}

ncu_verify() {  # the Gated DeltaNet verify and commit kernels the model picks, under ncu's full set (verify_ncu.py)
  local label=gdn_verify ncu kernel file shapes="${Q35_NCU_VERIFY_SHAPES:-16:4,16:6,64:2,64:6}"
  # One layer's call of each per shape inside the profiler range: at most 4 launches a shape.
  nano ncu_run "${label}" "${Q35_NCU_LAUNCHES:-40}" --set full --import-source yes -- \
    "${PY}" "${CODE_DIR}/kbench_qwen35.py" verify_profile --shapes "${shapes}" \
    --out "${OUT}/ncu/${label}_plan.json" || return 1
  "${PY}" "${CODE_DIR}/verify_ncu.py" "${OUT}/ncu/${label}_raw.csv" "${OUT}/ncu/${label}_plan.json" \
    --out "${OUT}/ncu/${label}_kernels.json" > "${OUT}/ncu/${label}.md" || return 1
  cat "${OUT}/ncu/${label}.md" >&3
  ncu="$(find_ncu)"
  "${ncu}" --import "${OUT}/ncu/${label}.ncu-rep" --page details --csv > "${OUT}/ncu/${label}_details.csv" 2>&1 || true
  # Stall samples by SASS instruction, for the first launch of each verify and commit kernel.
  for kernel in _gdn_verify_kernel _gdn_commit_kernel _gdn_verify_chunk_kernel _gdn_commit_chunk_kernel \
      _gdn_verify_split_kernel _gdn_commit_split_kernel; do
    grep -q "${kernel}" "${OUT}/ncu/${label}_raw.csv" || continue
    file="${OUT}/ncu/${label}_${kernel#_}_source.csv"
    "${ncu}" --import "${OUT}/ncu/${label}.ncu-rep" --page source --csv --print-source sass \
      --kernel-name "regex:${kernel}" --launch-count 1 > "${file}" 2>&1 ||
      echo "source page of ${kernel}: ncu exit $?, see ${file}" >&3
  done
}

ncu_block() {  # one layer's block attention per shape and launch, under ncu's full set (block_ncu.py)
  local label=block_attention
  # One call a launch inside the profiler range: a split kernel, and a reduce kernel past one split.
  nano ncu_run "${label}" "${Q35_NCU_LAUNCHES:-400}" --set full -- \
    "${PY}" "${CODE_DIR}/kbench_qwen35.py" block_profile \
    ${Q35_NCU_BLOCK_PARTS:+--parts "${Q35_NCU_BLOCK_PARTS}"} \
    ${Q35_NCU_BLOCK_SHAPES:+--shapes "${Q35_NCU_BLOCK_SHAPES}"} \
    ${Q35_NCU_BLOCK_DRAFTER_SHAPES:+--drafter-shapes "${Q35_NCU_BLOCK_DRAFTER_SHAPES}"} \
    ${Q35_NCU_BLOCK_CONFIGS:+--configs "${Q35_NCU_BLOCK_CONFIGS}"} \
    ${Q35_NCU_BLOCK_DRAFTER_CONFIGS:+--drafter-configs "${Q35_NCU_BLOCK_DRAFTER_CONFIGS}"} \
    --out "${OUT}/ncu/${label}_plan.json" || return 1
  "${PY}" "${CODE_DIR}/block_ncu.py" "${OUT}/ncu/${label}_raw.csv" "${OUT}/ncu/${label}_plan.json" \
    --out "${OUT}/ncu/${label}_kernels.json" > "${OUT}/ncu/${label}.md" || return 1
  cat "${OUT}/ncu/${label}.md" >&3
}

ncu_step() {
  local key rc=0
  # Q35_NCU_TARGET=gemm: the 4-bit products alone instead of vLLM's decode step; verify: the Gated DeltaNet
  # verify and commit kernels.
  if [[ "${Q35_NCU_TARGET:-vllm}" == gemm ]]; then ncu_gemm; return; fi
  if [[ "${Q35_NCU_TARGET:-vllm}" == verify ]]; then ncu_verify; return; fi
  if [[ "${Q35_NCU_TARGET:-vllm}" == block ]]; then ncu_block; return; fi
  # ncu backs up the memory a kernel may write before each pass; with most of the
  # GPU taken that goes to the host and one kernel takes ~20 s (Phase 0). At 0.45
  # the 4-bit checkpoints and a small KV cache fit and the backup stays on the GPU.
  for key in ${Q35_NCU_MODELS:-w4a}; do
    ncu_run "vllm_${key}_b1" "${Q35_NCU_LAUNCHES:-700}" "${PY}" "${CODE_DIR}/vllm_offline_q35.py" \
      --model "$(model_dir "${key}")" --label "ncu_vllm_${key}_b1" --runs 1:128:32 --profile-steps 1 \
      --gpu-memory-utilization 0.45 --out "${OUT}/offline/ncu_vllm_${key}_b1.json" || rc=1
  done
  return "${rc}"
}

head_step() {  # K5's go / no-go: coarse lm_head copies on the inputs the head gets
  "${PY}" -c "import datasets" 2>/dev/null || uv pip install -p "${PY}" datasets || return 1
  nano "${PY}" "${CODE_DIR}/nano_q35.py" head --model "$(model_dir "${Q35_HEAD_MODEL:-w4a}")" --tokenizer "${MODEL}" \
    --out "${OUT}/head" --max-chunks "${Q35_HEAD_CHUNKS:-8}" || return 1
}

head2_step() {  # K5's gate with the kernels: two-stage greedy tokens against the bf16 head's
  "${PY}" -c "import datasets" 2>/dev/null || uv pip install -p "${PY}" datasets || return 1
  nano "${PY}" "${CODE_DIR}/nano_q35.py" head2 --model "$(model_dir "${Q35_HEAD_MODEL:-w4a}")" --tokenizer "${MODEL}" \
    --out "${OUT}/head2" --positions "${Q35_HEAD2_POSITIONS:-1048576}" || return 1
}

quality() {
  local key mine engine rc=0
  "${PY}" -c "import datasets" 2>/dev/null || uv pip install -p "${PY}" datasets || return 1
  for key in ${Q35_QUALITY_MODELS:-bf16 w4a w4b}; do
    # paged<key>[:codec]: nano's paged path (the kernels), the KV in bf16 or in 8 bits (fp8 or int8);
    # the last Q35_QUALITY_TAIL (default 256) positions of a chunk as decode steps.
    if [[ "${key}" == paged* ]]; then
      local codec=""
      IFS=: read -r mine codec <<< "${key#paged}"
      nano env NANO_KV_CODEC="${codec}" "${PY}" "${CODE_DIR}/nano_q35.py" quality --model "$(model_dir "${mine}")" \
        --tokenizer "${MODEL}" --label "paged_${mine}${codec:+_kv${codec}}" --engine paged --backends triton:cuda \
        ${codec:+--kv-cache-dtype fp8} --tail "${Q35_QUALITY_TAIL:-256}" \
        --out "${OUT}/quality" --max-chunks "${Q35_QUALITY_CHUNKS:-64}" || rc=1
      continue
    fi
    if [[ "${key}" == nano* || "${key}" == hf ]]; then
      engine="${key}"; mine=bf16
      [[ "${key}" == nano?* ]] && { engine=nano; mine="${key#nano}"; }
      nano "${PY}" "${CODE_DIR}/nano_q35.py" quality --model "$(model_dir "${mine}")" --tokenizer "${MODEL}" \
        --label "${engine}_${mine}" --engine "${engine}" \
        --out "${OUT}/quality" --max-chunks "${Q35_QUALITY_CHUNKS:-64}" || rc=1
      continue
    fi
    "${PY}" "${CODE_DIR}/quality_vllm_q35.py" --model "$(model_dir "${key}")" --tokenizer "${MODEL}" \
      --label "vllm_${key}" --out "${OUT}/quality" --max-chunks "${Q35_QUALITY_CHUNKS:-64}" || rc=1
  done
  [[ -f "${OUT}/quality/quality.md" ]] && cat "${OUT}/quality/quality.md" >&3
  return "${rc}"
}

longctx_step() {  # Q7: positions past 8,192 through nano's serving paths, vLLM's perplexity on the same chunks
  local key="${Q35_LONGCTX_MODEL:-w4a}" spec length chunks decode dir kv codec rc=0
  "${PY}" -c "import datasets" 2>/dev/null || uv pip install -p "${PY}" datasets || return 1
  for spec in ${Q35_LONGCTX:-16384:4:2 32768:1:1}; do
    IFS=: read -r length chunks decode <<< "${spec}"
    dir="${OUT}/quality/long${length}"
    # nano first: it writes the chunks (chunks.pt) both score.
    for kv in ${Q35_LONGCTX_KV:-auto}; do
      codec="${kv#auto}"
      nano env NANO_KV_CODEC="${codec}" "${PY}" "${CODE_DIR}/nano_q35.py" longctx --model "$(model_dir "${key}")" \
        --tokenizer "${MODEL}" --label "nano_${key}${codec:+_kv${codec}}" ${codec:+--kv-cache-dtype fp8} \
        --out "${dir}" --length "${length}" --chunks "${chunks}" \
        --decode-chunks "${decode}" --buckets 0,2048,4096,8192,16384 || rc=1
    done
    [[ "${Q35_LONGCTX_VLLM:-1}" == 0 ]] && continue
    "${PY}" "${CODE_DIR}/quality_vllm_q35.py" --model "$(model_dir "${key}")" --tokenizer "${MODEL}" \
      --label "vllm_${key}" --out "${dir}" --length "${length}" --max-chunks "${chunks}" \
      --max-num-batched-tokens 2048 --buckets 0,2048,4096,8192,16384 || rc=1
  done
  grep -h 'Q35_LONGCTX\|Q35_QUALITY' "${OUT}/logs/longctx.log" | cut -c1-900 >&3
  return "${rc}"
}

environment() {
  {
    echo "run_id: ${RUN_ID}"
    nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
    "${PY}" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, '| torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__)"
    "${VENVS}/sglang/bin/python" -c "import sglang, torch; print('sglang', sglang.__version__, '| torch', torch.__version__)
try:
    import flashinfer; print('flashinfer', flashinfer.__version__)
except Exception as e: print('flashinfer', e)"
    "$(find_nsys)" --version
    "$(find_ncu)" --version | tail -1
    local key
    for key in bf16 w4a w4b dflash; do echo "${key}: $(model_id "${key}") $(du -sh "$(model_dir "${key}")" 2>/dev/null | cut -f1)"; done
    [[ -d "$(model_dir dflash)" ]] && echo "dflash revision: ${DFLASH_REVISION}"
    # Q7: whether this vLLM's DFlash drafter attends within the drafter's sliding window (nano's does not)
    local dflash_py
    dflash_py="$("${PY}" -c 'import os, vllm; print(os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/qwen3_dflash.py"))' 2>/dev/null)"
    [[ -f "${dflash_py}" ]] && grep -n "sliding" "${dflash_py}" | head -8 | sed 's/^/vllm qwen3_dflash.py:/'
    df -h "${Q}" | tail -1
  } > "${OUT}/environment.txt" 2>&1
  cat "${OUT}/environment.txt" >&3
}

summarize() {
  "${PY}" "${CODE_DIR}/roofline_qwen35.py" --out "${OUT}/roofline.json" > "${OUT}/roofline.md"
  "${PY}" "${CODE_DIR}/summarize.py" "${OUT}" "${ROOT}/console.log" > /dev/null && cat "${OUT}/summary.md" >&3
}

log "qwen35 run ${RUN_ID}: steps '${STEPS}', vLLM ${VLLM_VERSION}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader >&3
want installs && installs
if want tests || want nano || want kbench || want prefill || want longctx ||
  [[ "${Q35_NCU_TARGET:-}" == gemm || "${Q35_NCU_TARGET:-}" == verify || "${Q35_NCU_TARGET:-}" == block ]] ||
  [[ " ${STEPS} ${RUNS} ${Q35_QUALITY_MODELS:-} ${Q35_NSYS:-} " == *" nano"* ]]; then
  run_step nano_deps nano_deps
fi
want tests && run_step tests tests_step
want kbench && run_step kbench kbench_step
want head && run_step head head_step
want head2 && run_step head2 head2_step
want nano && run_step nano nano_step
want prefill && run_step prefill prefill_step
want smoke && run_step smoke smoke_step
want offline && run_step offline offline
want nsys && run_step nsys nsys_step
want ncu && run_step ncu ncu_step
# shellcheck disable=SC2086
want serve && run_step serve serve_runs ${RUNS}
want quality && run_step quality quality
want longctx && run_step longctx longctx_step
run_step environment environment
want summarize && run_step summarize summarize
log "Q35_DONE ${RUN_ID}; status:"
cat "${OUT}/status.tsv" >&3
