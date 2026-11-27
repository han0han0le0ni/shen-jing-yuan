"""Pair tanh vs ReLU at 360k across 8 seeds.

Sources:
  tanh: ref/sannac/runs_stage2/MLP/{303,808} + ref/sannac/runs_360/tanh/*
  relu: ref/sac_her/runs/{303,404,707,808} + ref/sannac/runs_360/relu/*
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("ref")
SEEDS = [303, 404, 707, 808, 111, 222, 555, 999]


def tanh_dir(seed: int) -> Path:
    if seed in (303, 808):
        return ROOT / "sannac" / "runs_stage2" / "MLP" / str(seed)
    return ROOT / "sannac" / "runs_360" / "tanh" / str(seed)


def relu_dir(seed: int) -> Path:
    if seed in (303, 404, 707, 808):
        return ROOT / "sac_her" / "runs_sparse" / str(seed)
    return ROOT / "sannac" / "runs_360" / "relu" / str(seed)


def near_hits(path: Path) -> tuple[int, int] | None:
    f = path / "eval.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    n = d["near_origin"]
    return int(n["arrived"]), int(n["n"])


def main():
    print("seed | tanh | relu | diff")
    t_tot = r_tot = n_tot = 0
    t_wins = 0
    diffs = []
    for s in SEEDS:
        t = near_hits(tanh_dir(s))
        r = near_hits(relu_dir(s))
        if not t or not r:
            print(f"{s:>4} | {t} | {r} | pending")
            continue
        d = t[0] - r[0]
        diffs.append(d)
        t_wins += int(d > 0)
        t_tot += t[0]
        r_tot += r[0]
        n_tot += t[1]
        print(f"{s:>4} | {t[0]}/{t[1]} | {r[0]}/{r[1]} | {d:+d}")

    if not diffs:
        print("\nno paired data yet")
        return
    print(f"\ntanh {t_tot}/{n_tot} = {t_tot / n_tot:.1%} | relu {r_tot}/{n_tot} = {r_tot / n_tot:.1%}")
    mean_diff = sum(diffs) / len(diffs)
    print(f"tanh wins {t_wins}/{len(diffs)} pairs | mean diff {mean_diff:+.1f} hits ({100 * mean_diff / 30:+.1f}pp)")


if __name__ == "__main__":
    main()