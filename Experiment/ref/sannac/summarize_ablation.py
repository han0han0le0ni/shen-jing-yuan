"""Summarize the T/decay ablation (config/seed/ eval.json) and compare to baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# 120k screening baseline (T=8, decay=0.5), from ref/sannac/runs_screen
BASELINE_120K = {"303": (0.0727, 20, 20, 15, 30), "808": (0.0734, 19, 20, 17, 30)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)

    print("config | seed | medR | official arrived | near-origin | spike rates")
    rows = {}
    for cfg_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for ev in sorted(cfg_dir.glob("*/eval.json")):
            seed = ev.parent.name
            d = json.loads(ev.read_text(encoding="utf-8"))
            meta = {}
            mp = ev.parent / "meta.json"
            if mp.exists():
                meta = json.loads(mp.read_text(encoding="utf-8"))
            rates = meta.get("spike_rates", {})
            o, n = d["official"], d["near_origin"]
            print(
                f"{cfg_dir.name:>5} | {seed:>4} | {o['medR']:.4f} | {o['arrived']}/{o['n']} "
                f"| {n['arrived']}/{n['n']} | {rates.get('lif1', 0):.3f}/{rates.get('lif2', 0):.3f}"
            )
            rows.setdefault(cfg_dir.name, []).append((o["medR"], n["arrived"], n["n"]))

    print("\nconfig summary (mean over seeds):")
    print("config | medR | near-origin hit rate | vs T8/0.5 baseline (120k)")
    base_rate = sum(B[3] for B in BASELINE_120K.values()) / sum(B[4] for B in BASELINE_120K.values())
    for cfg, vals in rows.items():
        medr = sum(v[0] for v in vals) / len(vals)
        hit = sum(v[1] for v in vals) / sum(v[2] for v in vals)
        print(f"{cfg:>5} | {medr:.4f} | {hit:.1%} | baseline {base_rate:.1%} (delta {hit - base_rate:+.1%})")


if __name__ == "__main__":
    main()