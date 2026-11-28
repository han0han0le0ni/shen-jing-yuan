"""R2.1: sparse associative memory — capacity vs pattern-completion fidelity.

Store N random k-hot signatures with a one-shot Hebbian rule (no learning,
no backprop), then retrieve each from a 50%-of-active-bits cue with k-WTA
dynamics. Reports overlap rho = |retrieved & stored| / k.

Run:
    python ref/b3/memory_slots.py --seeds 10 --sizes 100,500,1000,2000
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch as th


def make_patterns(n: int, dim: int, k: int, gen: th.Generator) -> th.Tensor:
    pats = th.zeros(n, dim)
    seen: set[tuple[int, ...]] = set()
    for i in range(n):
        while True:
            idx = th.randperm(dim, generator=gen)[:k]
            key = tuple(sorted(int(x) for x in idx))
            if key not in seen:
                seen.add(key)
                break
        pats[i, idx] = 1.0
    return pats


def build_weights(pats: th.Tensor, k: int) -> th.Tensor:
    f = k / pats.shape[1]
    z = pats - f
    w = (z.t() @ z) / k
    w.fill_diagonal_(0.0)
    return w


@th.no_grad()
def retrieve(w: th.Tensor, cues: th.Tensor, k: int, steps: int) -> tuple[th.Tensor, th.Tensor]:
    s = cues.clone()
    first_stable = th.zeros(cues.shape[0], dtype=th.long)
    for t in range(1, steps + 1):
        h = s @ w.t()
        idx = th.topk(h, k, dim=1).indices
        s_new = th.zeros_like(s)
        s_new.scatter_(1, idx, 1.0)
        stable = (s_new == s).all(dim=1)
        first_stable[(first_stable == 0) & stable] = t
        s = s_new
        if bool(stable.all()):
            break
    return s, first_stable


@th.no_grad()
def retrieve_adapt(w: th.Tensor, cues: th.Tensor, k: int, steps: int,
                   beta: float, lam: float) -> tuple[th.Tensor, th.Tensor]:
    """Sync k-WTA with per-neuron fatigue: score = h - beta*theta, theta <- lam*theta + s."""
    s = cues.clone()
    theta = th.zeros_like(s)
    first_stable = th.zeros(cues.shape[0], dtype=th.long)
    for t in range(1, steps + 1):
        h = s @ w.t()
        idx = th.topk(h - beta * theta, k, dim=1).indices
        s_new = th.zeros_like(s)
        s_new.scatter_(1, idx, 1.0)
        stable = (s_new == s).all(dim=1)
        first_stable[(first_stable == 0) & stable] = t
        theta = lam * theta + s_new
        s = s_new
        if bool(stable.all()):
            break
    return s, first_stable


@th.no_grad()
def retrieve_async(w: th.Tensor, cues: th.Tensor, k: int, max_tries: int,
                   stale: int, theta_beta: float = 0.0, lam: float = 0.9) -> th.Tensor:
    """Async single-swap descent on E = -0.5 s^T W s (W symmetric, zero diagonal).

    The cue (partial, <k active) is first completed to exactly k active bits by one
    k-WTA pass, then single swaps a->b (a active, b inactive) are accepted iff they
    lower the energy, i.e. iff h_b - h_a - W_ab > 0, with h updated incrementally.
    Stops after `stale` consecutive tries with no accepted swap.
    """
    n, dim = cues.shape
    h0 = cues @ w.t()
    s = th.zeros_like(cues)
    s.scatter_(1, th.topk(h0, k, dim=1).indices, 1.0)
    h = s @ w.t()
    theta = th.zeros_like(s)
    acceptable = th.ones(dim, dtype=th.bool)
    streak = 0
    for _ in range(max_tries):
        inactive = acceptable.float().unsqueeze(0).expand(n, dim) - s
        pick_a = th.multinomial(s + 1e-9, 1).squeeze(1)
        pick_b = th.multinomial(inactive + 1e-9, 1).squeeze(1)
        gain = h.gather(1, pick_b.unsqueeze(1)).squeeze(1) \
            - h.gather(1, pick_a.unsqueeze(1)).squeeze(1) \
            - w[pick_a, pick_b]
        if theta_beta > 0:
            gain = gain - theta_beta * (theta.gather(1, pick_b.unsqueeze(1)).squeeze(1)
                                        - theta.gather(1, pick_a.unsqueeze(1)).squeeze(1))
        accept = gain > 0
        if not bool(accept.any()):
            streak += 1
            if streak >= stale:
                break
            continue
        streak = 0
        rows = th.nonzero(accept).squeeze(1)
        a_rows, b_rows = pick_a[rows], pick_b[rows]
        s[rows, a_rows] = 0.0
        s[rows, b_rows] = 1.0
        h[rows] += w[:, b_rows].t() - w[:, a_rows].t()
        if theta_beta > 0:
            theta = lam * theta + s
    return s


def run(seed: int, sizes: list[int], dim: int, k: int, cue_keep: float, steps: int,
        dyn: str = "sync", beta: float = 1.0, lam: float = 0.9,
        async_tries: int = 2000, async_stale: int = 200) -> list[dict]:
    gen = th.Generator().manual_seed(seed)
    pats = make_patterns(max(sizes), dim, k, gen)
    rows: list[dict] = []
    for n in sizes:
        w = build_weights(pats[:n], k)
        cues = pats[:n].clone()
        drop_n = int(round(k * (1.0 - cue_keep)))
        for i in range(n):
            on = th.nonzero(pats[i]).flatten()
            drop = on[th.randperm(k, generator=gen)[:drop_n]]
            cues[i, drop] = 0.0
        if dyn == "async":
            out = retrieve_async(w, cues, k, async_tries, async_stale)
            first_stable = th.full((n,), async_tries, dtype=th.long)
            stable_flag = th.ones(n, dtype=th.long)
        elif dyn == "async_adapt":
            out = retrieve_async(w, cues, k, async_tries, async_stale, theta_beta=beta, lam=lam)
            first_stable = th.full((n,), async_tries, dtype=th.long)
            stable_flag = th.ones(n, dtype=th.long)
        elif dyn == "adapt":
            out, first_stable = retrieve_adapt(w, cues, k, steps, beta, lam)
            stable_flag = (first_stable > 0).long()
        else:
            out, first_stable = retrieve(w, cues, k, steps)
            stable_flag = (first_stable > 0).long()
        rho = (out * pats[:n]).sum(dim=1) / k
        for i in range(n):
            rows.append({
                "seed": seed,
                "n": n,
                "pattern": i,
                "dyn": dyn,
                "rho": round(float(rho[i]), 4),
                "stable": int(stable_flag[i]),
                "steps": int(first_stable[i]) if first_stable[i] > 0 else steps,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--sizes", default="100,500,1000,2000")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--cue-keep", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--dyn", choices=("sync", "async", "adapt", "async_adapt"), default="sync")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--async-tries", type=int, default=2000)
    ap.add_argument("--async-stale", type=int, default=200)
    ap.add_argument("--out", default="data/b3/memory_capacity_s10.csv")
    args = ap.parse_args()

    th.set_num_threads(2)
    sizes = [int(x) for x in args.sizes.split(",")]
    rows: list[dict] = []
    for i in range(args.seeds):
        rows.extend(run(401 + i, sizes, args.dim, args.k, args.cue_keep, args.steps,
                        args.dyn, args.beta, args.lam, args.async_tries, args.async_stale))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"memory capacity | dyn={args.dyn} D={args.dim} k={args.k} "
          f"cue_keep={args.cue_keep} seeds={args.seeds}")
    for n in sizes:
        rn = [r for r in rows if r["n"] == n]
        mean = sum(r["rho"] for r in rn) / len(rn)
        good = sum(1 for r in rn if r["rho"] >= 0.7) / len(rn)
        exact = sum(1 for r in rn if r["rho"] >= 0.999) / len(rn)
        stable = sum(r["stable"] for r in rn) / len(rn)
        print(f"  N={n:5d}: rho {mean:.3f} | >=0.7 {good*100:.1f}% | "
              f"exact {exact*100:.1f}% | stable {stable*100:.1f}%")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
