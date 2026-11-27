"""Aggregate SAC+HER oracle results across seeds and apply the pre-registered rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ref/sac_her/runs")
    args = ap.parse_args()

    root = Path(args.root)
    rows = []
    for p in sorted(root.glob("*/eval.json")):
        prog = p.parent / "progress.csv"
        last_ts = 0
        if prog.exists():
            try:
                last_ts = int(prog.read_text(encoding="utf-8").strip().splitlines()[-1].split(",")[0])
            except Exception:  # noqa: BLE001
                last_ts = 0
        if last_ts < 300_000:
            print(f"skip {p.parent.name}: only {last_ts} steps")
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"skip {p}: {e}")
            continue
        rows.append(d)

    if not rows:
        print("no eval.json found")
        return

    print("seed | official medR / medD / arrived | near-origin arrived")
    off_pass = 0
    near_hit = near_n = 0
    for d in rows:
        o, n = d["official"], d["near_origin"]
        if o["medR"] <= 0.20:
            off_pass += 1
        near_hit += n["arrived"]
        near_n += n["n"]
        print(
            f"{d['seed']:>4} | {o['medR']:.4f} / {o['medD']:.4f} / {o['arrived']}/{o['n']} "
            f"| {n['arrived']}/{n['n']}"
        )

    rate = near_hit / near_n if near_n else 0.0
    print(f"\nseeds={len(rows)} official_pass(medR<=0.20)={off_pass}/{len(rows)} "
          f"near_origin={near_hit}/{near_n}={rate:.1%}")
    if rate >= 0.80 and off_pass >= 3:
        verdict = "O1: task solvable (off-policy SAC+HER solves near-origin)"
    elif rate <= 0.20:
        verdict = "O2: task structurally hard (oracle also fails near-origin)"
    else:
        verdict = "PARTIAL: task partially solvable"
    print("verdict:", verdict)

    out = root / "summary.json"
    payload = {
        "seeds": len(rows),
        "official_pass": off_pass,
        "near_origin_hit": near_hit,
        "near_origin_n": near_n,
        "near_origin_rate": round(rate, 4),
        "verdict": verdict,
        "per_seed": [
            {
                "seed": d["seed"],
                "official_medR": d["official"]["medR"],
                "official_medD": d["official"]["medD"],
                "official_arrived": d["official"]["arrived"],
                "near_arrived": d["near_origin"]["arrived"],
                "near_n": d["near_origin"]["n"],
            }
            for d in rows
        ],
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
