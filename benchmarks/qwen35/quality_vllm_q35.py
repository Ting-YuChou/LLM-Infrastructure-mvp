#!/usr/bin/env python3
"""Teacher-forced perplexity of a Qwen3.5-9B checkpoint under vLLM (Q0).

wikitext-2-raw-v1 test, tokenized once with the BF16 model's tokenizer and cut
into --length token chunks (kept in <out>/chunks.pt, so every checkpoint scores
the same tokens). Qwen has no BOS token, so a chunk starts with its own first
token and positions 1.. are scored through vLLM's prompt logprobs. The first
label written is the reference of the top-1 agreement column.

  python quality_vllm_q35.py --model <bf16 dir> --label vllm_bf16 --out results/quality
  python quality_vllm_q35.py --model <w4 dir> --tokenizer <bf16 dir> --label vllm_w4a --out results/quality
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch


def chunks(out: Path, tokenizer_dir: str, length: int, max_chunks: int) -> list[list[int]]:
    path = out / "chunks.pt"
    if path.exists():
        return torch.load(path).tolist()
    from datasets import load_dataset
    from tokenizers import Tokenizer

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    data = [ids[i : i + length] for i in range(0, len(ids) - length + 1, length)][:max_chunks]
    torch.save(torch.tensor(data, dtype=torch.int32), path)
    print(f"{len(ids)} tokens, {len(data)} chunks of {length}", flush=True)
    return data


def load(model: str, length: int, gpu_memory_utilization: float, batched_tokens: int = 0):
    from vllm import LLM

    kwargs = dict(
        model=model,
        max_model_len=length + 16,
        # One chunk per step by default: its fp32 logits are 2 GB at 2,048 tokens. Longer chunks
        # (Q7's 16k) go in steps of batched_tokens.
        max_num_batched_tokens=batched_tokens or length + 16,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=False,
        seed=0,
    )
    error = None
    for text_only in ({"language_model_only": True}, {"limit_mm_per_prompt": {"image": 0, "video": 0}}, {}):
        try:
            return LLM(**kwargs, **text_only)
        except TypeError as e:
            error = e
    raise error


def position_buckets(nll: torch.Tensor, edges: list[int]) -> list[dict]:
    """Perplexity of the positions in each [edges[i], edges[i + 1]): ``nll`` by
    scoring position (position p's logits score token p + 1), averaged over chunks."""
    out = []
    for lo, hi in zip(edges, edges[1:]):
        part = nll[lo:hi]
        if part.numel():
            out.append({"from": lo, "to": hi, "positions": part.numel(), "ppl": math.exp(float(part.double().mean()))})
    return out


def record(
    out: Path, label: str, model: str, nll: float, count: int, top1: list[int], load_s: float, eval_s: float,
    extra: dict | None = None,
) -> dict:
    """Add ``label``'s row (and ``extra``'s fields) to <out>/quality.json and
    quality.md (top-1 agreement against the first label written) and print it
    as "Q35_QUALITY {json}"."""
    (out / "top1").mkdir(parents=True, exist_ok=True)
    top1 = torch.tensor(top1, dtype=torch.int32)
    torch.save(top1, out / "top1" / f"{label}.pt")
    path = out / "quality.json"
    results = json.loads(path.read_text()) if path.exists() else []
    results = [r for r in results if r["label"] != label]
    row = {
        "label": label,
        "model": Path(model).name,
        "ppl": math.exp(nll / count),
        "tokens": count,
        "load_s": round(load_s, 1),
        "eval_s": round(eval_s, 1),
        **(extra or {}),
    }
    if results:
        reference = results[0]["label"]
        row["top1_agreement_vs"] = reference
        row["top1_agreement"] = float((top1 == torch.load(out / "top1" / f"{reference}.pt")).float().mean())
    results.append(row)
    path.write_text(json.dumps(results, indent=2))
    lines = ["| label | checkpoint | perplexity | top-1 agreement | tokens |", "|---|---|---|---|---|"]
    for r in results:
        agreement = f"{r['top1_agreement'] * 100:.2f}% vs {r['top1_agreement_vs']}" if "top1_agreement" in r else "reference"
        lines.append(f"| {r['label']} | {r['model']} | {r['ppl']:.3f} | {agreement} | {r['tokens']} |")
    (out / "quality.md").write_text("\n".join(lines) + "\n")
    print("Q35_QUALITY " + json.dumps(row), flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", help="directory with tokenizer.json (default: --model)")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--max-chunks", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--max-num-batched-tokens", type=int, default=0,
                        help="prompt tokens a step (default: a whole chunk)")
    parser.add_argument("--buckets", default="", help="position bucket starts, e.g. 0,2048,4096,8192 (Q7)")
    args = parser.parse_args()

    from vllm import SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = chunks(out, args.tokenizer or args.model, args.length, args.max_chunks)
    length = len(data[0])
    start = time.perf_counter()
    llm = load(args.model, length, args.gpu_memory_utilization, args.max_num_batched_tokens)
    load_s = time.perf_counter() - start
    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1, detokenize=False)
    start = time.perf_counter()
    outputs = llm.generate([{"prompt_token_ids": chunk} for chunk in data], params)
    nll, count, top1 = 0.0, 0, []
    by_position = torch.zeros(length - 1, dtype=torch.float64)
    for chunk, output in zip(data, outputs):
        for pos in range(1, length):
            entries = output.prompt_logprobs[pos]
            nll -= entries[chunk[pos]].logprob
            by_position[pos - 1] -= entries[chunk[pos]].logprob
            count += 1
            top1.append(next(token for token, lp in entries.items() if lp.rank == 1))
    extra = None
    if args.buckets:
        edges = [int(b) for b in args.buckets.split(",")] + [length]
        extra = {"ppl_by_position": position_buckets(by_position / len(data), edges)}
    record(out, args.label, args.model, nll, count, top1, load_s, time.perf_counter() - start, extra)


if __name__ == "__main__":
    main()
