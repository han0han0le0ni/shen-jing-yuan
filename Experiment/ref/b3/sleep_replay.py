"""R2.4: sleep replay with explicit decay + re-consolidation on the R2.1 slot memory.

Weight decay is the forgetting term; replay re-adds a fixed subset of patterns.
Retention is measured per subset with async energy-descent retrieval (see R2.2).

Run:
    python ref/b3/sleep_replay.py --seeds 5 --n 1000
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch as th

sys.path.insert(0, str(Path(__file__).parent))
from memory_slots import make_patterns, retrieve_async  # noqa: E402

ARMS = {
    "A_control": {"decay": False, "prune": 0.0, "replay": 0.0},
    "B_decay": {"decay": True, "prune": 0.0, "replay": 0.0},
    "C_decay_replay_all": {"decay": True, "prune": 0.0, "replay": 1.0},
    "D_decay_replay_half": {"decay": True, "prune": 0.0, "replay": 0.5},
    "E_prune": {"decay": True, "prune": 0.1, "replay": 0.0},
    "F_prune_replay_half": {"decay": True, "prune": 0.1, "replay": 0.5},
}


def build(pats: th.Tensor, k: int) -> th.Tensor:
    f = k / pats.shape[1]
    z = pats - f
    w = (z.t() @ z) / k
    w.fill_diagonal_(0.0)
    return w


def add_pattern(w: th.Tensor, pat: th.Tensor, k: int) -> None:
    z = pat - k / pat.shape[0]
    w.add_(th.outer(z, z) / k)


def prune(w: th.Tensor, frac: float) -> None:
    """Zero out the smallest |w| off-diagonal synapses (structural forgetting)."""
    if frac <= 0:
        return
    flat = w.abs().flatten()
    thr = th.quantile(flat[flat > 0], frac)
    w.mul_((w.abs() > thr).to(w.dtype))


def run_arm(seed: int, arm: str, n: int, dim: int, k: int, cue_keep: float,
            cycles: int, gamma: float, tries: int, stale: int,
            replay_frac: float) -> list[dict]:
    spec = ARMS[arm]
    gen = th.Generator().manual_seed(seed)
    pats = make_patterns(n, dim, k, gen)
    w = build(pats, k)

    replay_idx = th.tensor([], dtype=th.long)
    if spec["replay"] > 0:
        perm = th.randperm(n, generator=gen)
        replay_idx = perm[: max(1, int(round(n * spec["replay"])))].sort().values

    for _ in range(cycles):
        if spec["decay"]:
            w.mul_(gamma)
        if spec["prune"] > 0:
            prune(w, spec["prune"])
        if spec["replay"] >= 1.0:
            for i in range(n):
                add_pattern(w, pats[i], k)
        elif spec["replay"] > 0:
            for i in replay_idx.tolist():
                add_pattern(w, pats[i], k)
        if spec["replay"] > 0:
            # keep the no-self-coupling constraint W_ii = 0 after re-adding patterns
            w.fill_diagonal_(0.0)

    cues = pats.clone()
    drop_n = int(round(k * (1.0 - cue_keep)))
    for i in range(n):
        on = th.nonzero(pats[i]).flatten()
        drop = on[th.randperm(k, generator=gen)[:drop_n]]
        cues[i, drop] = 0.0
    out = retrieve_async(w, cues, k, tries, stale)
    rho = (out * pats).sum(dim=1) / k

    replayed = th.zeros(n, dtype=th.long)
    if spec["replay"] > 0 and spec["replay"] < 1.0:
        replayed[replay_idx] = 1
    rows = []
    for i in range(n):
        rows.append({
            "seed": seed,
            "arm": arm,
            "pattern": i,
            "rho": round(float(rho[i]), 4),
            "replayed": int(replayed[i]),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--cue-keep", type=float, default=0.5)
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--tries", type=int, default=2000)
    ap.add_argument("--stale", type=int, default=200)
    ap.add_argument("--replay-frac", type=float, default=0.5)
    ap.add_argument("--arms", default="A_control,B_decay,C_decay_replay_all,D_decay_replay_half,E_prune,F_prune_replay_half")
    ap.add_argument("--out", default="data/b3/sleep_replay_s5.csv")
    args = ap.parse_args()

    th.set_num_threads(2)
    arms = [a for a in args.arms.split(",") if a]
    rows: list[dict] = []
    for arm in arms:
        for i in range(args.seeds):
            rows.extend(run_arm(501 + i, arm, args.n, args.dim, args.k, args.cue_keep,
                                args.cycles, args.gamma, args.tries, args.stale,
                                args.replay_frac))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"sleep replay | N={args.n} D={args.dim} k={args.k} cycles={args.cycles} "
          f"gamma={args.gamma} cue_keep={args.cue_keep} seeds={args.seeds}")
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        allr = sum(r["rho"] for r in sub) / len(sub)
        g7 = sum(1 for r in sub if r["rho"] >= 0.7) / len(sub)
        rep = [r["rho"] for r in sub if r["replayed"] == 1]
        held = [r["rho"] for r in sub if r["replayed"] == 0]
        line = f"  {arm:20s} all {allr:.3f} (>=0.7 {g7*100:5.1f}%)"
        if rep:
            line += f" | replayed {sum(rep)/len(rep):.3f} | heldout {sum(held)/len(held):.3f}"
        print(line)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()