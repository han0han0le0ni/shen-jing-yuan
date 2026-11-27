"""8-seed LIF vs ReLU/tanh at 360k.

LIF: ref/sannac/runs_full/{303,404,707,808} + ref/sannac/runs_lif8/{111,222,555,999}
ReLU/tanh: as in summarize_360.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("ref")
SEEDS = [303, 404, 707, 808, 111, 222, 555, 999]


def lif_dir(seed: int) -> Path:
    if seed in (303, 404, 707, 808):
        return ROOT / "sannac" / "runs_full" / str(seed)
    return ROOT / "sannac" / "runs_lif8" / str(seed)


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
    print("seed | lif | tanh | relu | lif-relu | lif-tanh")
    tot = {"lif": 0, "tanh": 0, "relu": 0}
    n_tot = 0
    diffs_r, diffs_t = [], []
    for s in SEEDS:
        vals = {"lif": near_hits(lif_dir(s)), "tanh": near_hits(tanh_dir(s)), "relu": near_hits(relu_dir(s))}
        if any(v is None for v in vals.values()):
            print(f"{s:>4} | pending {vals}")
            continue
        l, t, r = vals["lif"], vals["tanh"], vals["relu"]
        diffs_r.append(l[0] - r[0])
        diffs_t.append(l[0] - t[0])
        for k, v in vals.items():
            tot[k] += v[0]
        n_tot += l[1]
        print(f"{s:>4} | {l[0]}/{l[1]} | {t[0]}/{t[1]} | {r[0]}/{r[1]} | {l[0]-r[0]:+d} | {l[0]-t[0]:+d}")

    if not diffs_r:
        print("\nno paired data yet")
        return
    for k in ("lif", "tanh", "relu"):
        print(f"{k}: {tot[k]}/{n_tot} = {tot[k] / n_tot:.1%}")
    wins_r = sum(d > 0 for d in diffs_r)
    wins_t = sum(d > 0 for d in diffs_t)
    print(f"lif wins vs relu {wins_r}/{len(diffs_r)} | mean diff {sum(diffs_r)/len(diffs_r):+.1f} hits "
          f"({100*sum(diffs_r)/len(diffs_r)/30:+.1f}pp)")
    print(f"lif wins vs tanh {wins_t}/{len(diffs_t)} | mean diff {sum(diffs_t)/len(diffs_t):+.1f} hits "
          f"({100*sum(diffs_t)/len(diffs_t)/30:+.1f}pp)")


if __name__ == "__main__":
    main()