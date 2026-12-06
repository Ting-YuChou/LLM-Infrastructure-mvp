"""kernels/fla_gdn.py (the port of FLA's chunked delta rule) under TRITON_INTERPRET=1 on the CPU,
against the token-by-token rule in fp64.

  docker run --rm -e TRITON_INTERPRET=1 -v "$PWD":/repo:ro -w /repo nano-q35-interp \
      python benchmarks/qwen35/interp/interp_fla_gdn.py

Several stretches in one launch as a wave of a step with snapshots leaves them (gaps between them,
lengths 1 to three chunks), one that starts on a slot full of NaN, ones that continue a state, slots
no stretch names that must not change; head sizes below and at 64 and grouped heads. The reference
takes the same bf16 queries, keys and values the kernels take, so what is left is the kernels' own
rounding (their intermediates are bf16 by design): reported, and held to bounds a wrong index or
formula is far outside of. It says nothing about speed or the compiled code.
"""

import sys
import traceback

import torch

sys.path.insert(0, "/repo/src")

from serving.nano_vllm.kernels.fla_gdn import fla_chunk_plan, fla_chunk_rule  # noqa: E402


def inputs(tokens, key_heads, repeat, kd, vd, generator):
    value_heads = key_heads * repeat
    q = torch.randn(tokens, key_heads, kd, generator=generator)
    k = torch.randn(tokens, key_heads, kd, generator=generator)
    q = q / q.norm(dim=-1, keepdim=True) * kd**-0.5
    k = k / k.norm(dim=-1, keepdim=True)
    keys = torch.cat((q.reshape(tokens, -1), k.reshape(tokens, -1)), dim=1).to(torch.bfloat16).contiguous()
    qk = torch.zeros(tokens, key_heads)  # the kernels do not read it
    beta = torch.rand(tokens, value_heads, generator=generator).to(torch.bfloat16).float()
    log_decay = -torch.rand(tokens, value_heads, generator=generator) * 2
    log_decay[torch.rand(tokens, value_heads, generator=generator) < 0.05] = -80.0  # forgets at once
    gates = torch.cat((qk, beta, log_decay), dim=1).contiguous()
    values = torch.randn(tokens, value_heads * vd, generator=generator).to(torch.bfloat16)
    return keys, gates, values


def rule_fp64(keys, gates, values, state, starts, lens, slots, keep, key_heads, kd, vd):
    """The token-by-token rule in fp64 (gdn_prefill.py's docstring): outputs [tokens, value dim], states."""
    tokens = keys.shape[0]
    value_heads = state.shape[1]
    repeat = value_heads // key_heads
    q = keys[:, : key_heads * kd].double().reshape(tokens, key_heads, kd)
    k = keys[:, key_heads * kd :].double().reshape(tokens, key_heads, kd)
    beta = gates[:, key_heads : key_heads + value_heads].double()
    alpha = gates[:, key_heads + value_heads :].double().exp()
    v = values.double().reshape(tokens, value_heads, vd)
    out = torch.zeros(tokens, value_heads, vd, dtype=torch.float64)
    state = state.double().clone()
    for s in range(len(starts)):
        S = state[slots[s]].clone() if keep[s] else torch.zeros_like(state[0])
        for t in range(starts[s], starts[s] + lens[s]):
            for h in range(value_heads):
                kh = h // repeat
                qk = (q[t, kh] * k[t, kh]).sum()
                u = S[h].T @ k[t, kh]
                r = S[h].T @ q[t, kh]
                delta = beta[t, h] * (v[t, h] - alpha[t, h] * u)
                S[h] = alpha[t, h] * S[h] + torch.outer(k[t, kh], delta)
                out[t, h] = alpha[t, h] * r + qk * delta
        state[slots[s]] = S
    return out.reshape(tokens, -1), state


def launch(keys, gates, values, state, starts, lens, slots, keep, key_heads, raw=None):
    pairs, offsets, chunks = fla_chunk_plan(lens)
    raw = torch.zeros_like(values) if raw is None else raw
    fla_chunk_rule(
        keys, gates, values, state, torch.tensor(starts), torch.tensor(lens), torch.tensor(slots), torch.tensor(keep),
        raw, key_heads, torch.tensor(pairs, dtype=torch.long), torch.tensor(offsets, dtype=torch.long), chunks,
    )
    return raw


def case_wave(key_heads, repeat, kd, vd, seed):
    generator = torch.Generator().manual_seed(seed)
    # Stretches with rows between them that this launch must not write (another wave's).
    lens = [1, 63, 64, 2 * 64 + 5, 3]
    gaps = [2, 0, 7, 1, 4]
    starts, row = [], 0
    for gap, length in zip(gaps, lens):
        row += gap
        starts.append(row)
        row += length
    tokens = row + 3
    keep = [0, 1, 1, 0, 1]
    slots = [4, 0, 2, 5, 1]
    keys, gates, values = inputs(tokens, key_heads, repeat, kd, vd, generator)
    state = torch.randn(7, key_heads * repeat, kd, vd, generator=generator) * 0.3
    want_out, want_state = rule_fp64(keys, gates, values, state, starts, lens, slots, keep, key_heads, kd, vd)
    got_state = state.clone()
    got_state[4] = float("nan")  # slot 4's sequence starts here: what it held must not count
    got_state[5] = 1e6
    marker = torch.full_like(values, 7.0)
    raw = launch(keys, gates, values, got_state, starts, lens, slots, keep, key_heads, raw=marker.clone())
    rows = torch.zeros(tokens, dtype=torch.bool)
    for start, length in zip(starts, lens):
        rows[start : start + length] = True
    scale = want_out[rows].abs().mean()
    err_out_mean = ((raw[rows].double() - want_out[rows]).abs().mean() / scale).item()
    err_out_max = ((raw[rows].double() - want_out[rows]).abs().max() / want_out[rows].abs().max()).item()
    s = got_state[slots].double() - want_state[slots]
    err_state_mean = (s.abs().mean() / want_state[slots].abs().mean()).item()
    err_state_max = (s.abs().max() / want_state[slots].abs().max()).item()
    untouched = torch.equal(got_state[3], state[3]) and torch.equal(got_state[6], state[6])
    gaps_kept = torch.equal(raw[~rows], marker[~rows])
    finite = bool(torch.isfinite(raw[rows].float()).all() and torch.isfinite(got_state[slots]).all())
    # bf16 intermediates: a few tenths of a percent on average; a wrong index or formula is O(1).
    ok = (
        err_out_mean <= 2e-2 and err_out_max <= 1e-1 and err_state_mean <= 1e-2 and err_state_max <= 5e-2
        and untouched and gaps_kept and finite
    )
    return ok, (
        f"out mean {err_out_mean:.1e} max {err_out_max:.1e}; state mean {err_state_mean:.1e} max {err_state_max:.1e}; "
        f"untouched {untouched}, gaps kept {gaps_kept}, finite {finite}"
    )


def case_cut(kd, vd, seed):
    """One sequence of 3 chunks + 9 tokens: one launch, and cut at its 64th token into two launches,
    the second continuing the state: the same values up to rounding."""
    generator = torch.Generator().manual_seed(seed)
    key_heads, repeat = 2, 2
    tokens = 3 * 64 + 9
    keys, gates, values = inputs(tokens, key_heads, repeat, kd, vd, generator)
    state = torch.randn(1, key_heads * repeat, kd, vd, generator=generator) * 0.3
    whole_state = state.clone()
    whole = launch(keys, gates, values, whole_state, [0], [tokens], [0], [1], key_heads)
    part_state = state.clone()
    raw = launch(keys, gates, values, part_state, [0], [64], [0], [1], key_heads)
    launch(keys, gates, values, part_state, [64], [tokens - 64], [0], [1], key_heads, raw=raw)
    same = torch.equal(raw, whole) and torch.equal(part_state, whole_state)
    diff = (part_state - whole_state).abs().max().item()
    return same, f"cut at a chunk's end: same bits {same} (state diff {diff:.1e})"


def main():
    cases = [
        ("wave kd=32 vd=32, 2 x 2 heads", lambda: case_wave(2, 2, 32, 32, 1)),
        ("wave kd=64 vd=32, 1 x 3 heads", lambda: case_wave(1, 3, 64, 32, 2)),
        ("wave kd=16 vd=48, 2 x 1 heads", lambda: case_wave(2, 1, 16, 48, 3)),
        ("wave kd=128 vd=64, 1 x 2 heads", lambda: case_wave(1, 2, 128, 64, 4)),
        ("cut kd=32 vd=32", lambda: case_cut(32, 32, 5)),
    ]
    failed = 0
    for name, run in cases:
        try:
            ok, detail = run()
        except Exception:
            ok, detail = False, traceback.format_exc()
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)
    print(f"{len(cases) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
