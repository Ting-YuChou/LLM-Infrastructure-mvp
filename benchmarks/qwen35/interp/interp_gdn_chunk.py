"""kernels/gdn_chunk.py under TRITON_INTERPRET=1 on the CPU, against the token-by-token rule in fp64.

  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_gdn_chunk.py

The chunked rule alone on random inputs as gdn_prefill_inputs leaves them: several stretches in one
launch (lengths 1 to several chunks, phases 0 to C - 1, one that starts on a slot full of NaN, ones
that continue a state), head sizes below and at the tensor cores' tile, two chunk sizes. Then the
property the chunks' alignment is for: a sequence cut into launches at multiples of C gives the
same bits as one launch, and a cut elsewhere the same values up to rounding. It catches indexing,
masking and formula bugs; it says nothing about speed, nor about the compiled code's precision
("tf32" runs as fp32 here).
"""

import sys
import traceback

import torch

sys.path.insert(0, "/repo/src")

from serving.nano_vllm.kernels.gdn_chunk import chunk_phases, gdn_chunk_rule  # noqa: E402


def inputs(tokens, key_heads, repeat, kd, vd, generator, dtype):
    value_heads = key_heads * repeat
    q = torch.randn(tokens, key_heads, kd, generator=generator)
    k = torch.randn(tokens, key_heads, kd, generator=generator)
    q = q / q.norm(dim=-1, keepdim=True) * kd**-0.5
    k = k / k.norm(dim=-1, keepdim=True)
    keys = torch.cat((q.reshape(tokens, -1), k.reshape(tokens, -1)), dim=1).contiguous()
    qk = (q * k).sum(-1)
    beta = torch.rand(tokens, value_heads, generator=generator)
    alpha = torch.exp(-torch.rand(tokens, value_heads, generator=generator) * 2)
    alpha[torch.rand(tokens, value_heads, generator=generator) < 0.05] = 0.0  # forgets at once
    gates = torch.cat((qk, beta, alpha), dim=1).contiguous()
    values = torch.randn(tokens, value_heads * vd, generator=generator).to(dtype)
    return keys, gates, values


def rule_fp64(keys, gates, values, state, starts, lens, slots, keep, key_heads, kd, vd):
    """The token-by-token rule (gdn_prefill.py's docstring) in fp64: outputs [tokens, value dim], states."""
    tokens = keys.shape[0]
    value_heads = state.shape[1]
    repeat = value_heads // key_heads
    q = keys[:, : key_heads * kd].double().reshape(tokens, key_heads, kd)
    k = keys[:, key_heads * kd :].double().reshape(tokens, key_heads, kd)
    qk = gates[:, :key_heads].double()
    beta = gates[:, key_heads : key_heads + value_heads].double()
    alpha = gates[:, key_heads + value_heads :].double()
    v = values.double().reshape(tokens, value_heads, vd)
    out = torch.zeros(tokens, value_heads, vd, dtype=torch.float64)
    state = state.double().clone()
    for s in range(len(starts)):
        S = state[slots[s]].clone() if keep[s] else torch.zeros_like(state[0])
        for t in range(starts[s], starts[s] + lens[s]):
            for h in range(value_heads):
                kh = h // repeat
                u = S[h].T @ k[t, kh]
                r = S[h].T @ q[t, kh]
                delta = beta[t, h] * (v[t, h] - alpha[t, h] * u)
                S[h] = alpha[t, h] * S[h] + torch.outer(k[t, kh], delta)
                out[t, h] = alpha[t, h] * r + qk[t, kh] * delta
        state[slots[s]] = S
    return out.reshape(tokens, -1), state


def launch(keys, gates, values, state, starts, lens, positions, slots, keep, key_heads, build, chunk, raw=None):
    phases, most = chunk_phases(positions, lens, chunk)
    raw = torch.zeros_like(values) if raw is None else raw
    gdn_chunk_rule(
        keys, gates, values, state, torch.tensor(starts), torch.tensor(lens), torch.tensor(phases), most,
        torch.tensor(slots), torch.tensor(keep), raw, key_heads, build, chunk=chunk,
    )
    return raw


def case_random(key_heads, repeat, kd, vd, chunk, build, dtype, seed):
    generator = torch.Generator().manual_seed(seed)
    lens = [1, chunk - 1, chunk, 2 * chunk + 5, 3]
    positions = [0, 7, chunk, 3, 4 * chunk - 1]  # phases 0, 7, 0, 3, chunk - 1
    starts = [sum(lens[:i]) for i in range(len(lens))]
    keep = [0, 1, 1, 0, 1]
    slots = [4, 0, 2, 5, 1]
    tokens = sum(lens)
    keys, gates, values = inputs(tokens, key_heads, repeat, kd, vd, generator, dtype)
    state = torch.randn(6, key_heads * repeat, kd, vd, generator=generator) * 0.3
    want_out, want_state = rule_fp64(keys, gates, values, state, starts, lens, slots, keep, key_heads, kd, vd)
    got_state = state.clone()
    got_state[4] = float("nan")  # slot 4's sequence starts here: what it held must not count
    got_state[5] = 1e6
    raw = launch(keys, gates, values, got_state, starts, lens, positions, slots, keep, key_heads, build, chunk)
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    err_out = ((raw.double() - want_out).abs().max() / want_out.abs().max()).item()
    err_state = ((got_state[slots].double() - want_state[slots]).abs().max() / want_state[slots].abs().max()).item()
    untouched = torch.equal(got_state[3], state[3])
    ok = err_out <= tol and err_state <= tol and untouched
    return ok, f"out {err_out:.1e} state {err_state:.1e} untouched {untouched}"


def case_cuts(kd, vd, chunk, build, seed):
    """One sequence of 3 chunks + 9 tokens from position 2 * chunk: one launch, cut at a chunk
    boundary (same bits), cut inside a chunk (same values)."""
    generator = torch.Generator().manual_seed(seed)
    key_heads, repeat = 2, 2
    tokens = 3 * chunk + 9
    keys, gates, values = inputs(tokens, key_heads, repeat, kd, vd, generator, torch.float32)
    state = torch.randn(1, key_heads * repeat, kd, vd, generator=generator) * 0.3
    whole_state = state.clone()
    whole = launch(keys, gates, values, whole_state, [0], [tokens], [2 * chunk], [0], [1], key_heads, build, chunk)
    results = []
    for cut in (chunk, chunk + 5):
        part_state = state.clone()
        raw = launch(keys, gates, values, part_state, [0], [cut], [2 * chunk], [0], [1], key_heads, build, chunk)
        launch(keys, gates, values, part_state, [cut], [tokens - cut], [2 * chunk + cut], [0], [1], key_heads,
               build, chunk, raw=raw)
        results.append((torch.equal(raw, whole) and torch.equal(part_state, whole_state),
                        (raw - whole).abs().max().item(), (part_state - whole_state).abs().max().item()))
    same_bits = results[0][0]
    close = results[1][1] <= 1e-4 and results[1][2] <= 1e-4
    return same_bits and close, f"cut at {chunk}: same bits {same_bits}; cut at {chunk + 5}: diff {results[1][1]:.1e} / {results[1][2]:.1e}"


def main():
    cases = []
    for chunk in (16, 64):
        for kd, vd in ((16, 16), (32, 16), (12, 20)):
            for build in ((16, 4, 4, "ieee", 1), (32, 4, 2, "tf32", 2)):
                for dtype in (torch.float32, torch.bfloat16):
                    if chunk == 64 and (kd, vd) != (32, 16) and dtype == torch.bfloat16:
                        continue  # the interpreter is slow; the 64-token chunk once per head size is enough
                    cases.append((f"random C={chunk} kd={kd} vd={vd} {build} {dtype}",
                                  lambda c=chunk, a=kd, b=vd, bu=build, d=dtype: case_random(2, 2, a, b, c, bu, d, 1)))
        cases.append((f"cuts C={chunk}", lambda c=chunk: case_cuts(16, 16, c, (16, 4, 4, "ieee", 1), 2)))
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
