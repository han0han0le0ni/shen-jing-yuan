"""Break down near-origin success by target radius and official near-origin rows."""

from __future__ import annotations

import glob
import json


def main():
    rows = []
    for p in glob.glob("ref/sac_her/runs_sparse/*/eval.json"):
        d = json.load(open(p, encoding="utf-8"))
        rows += d["near_origin_rows"]

    print("near-origin probe by radius:")
    for lo, hi in [(0.34, 0.38), (0.38, 0.42), (0.42, 0.46), (0.46, 0.501)]:
        s = [r for r in rows if lo <= r["target_norm"] < hi]
        hit = sum(1 for r in s if r["arrived"])
        print(f"  [{lo:.2f},{hi:.2f}): {hit}/{len(s)}")

    print("official eval targets with |t|<0.5:")
    for p in sorted(glob.glob("ref/sac_her/runs_sparse/*/eval.json")):
        d = json.load(open(p, encoding="utf-8"))
        s = [r for r in d["official_rows"] if r["target_norm"] < 0.5]
        hit = sum(1 for r in s if r["arrived"])
        detail = [(round(r["target_norm"], 3), r["arrived"], round(r["final_dist"], 3)) for r in s]
        print(f"  seed {d['seed']}: {hit}/{len(s)} {detail}")


if __name__ == "__main__":
    main()
