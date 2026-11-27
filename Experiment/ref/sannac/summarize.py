"""Summarize the SANNAC screening run and apply Gate 1."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def quick_hits(path: Path) -> int:
    best = 0
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["probe_near_n"]) > 0:
                best = max(best, int(row["probe_near_arrived"]))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)

    gate_pass = False
    print("seed | official medR/medD/arrived | near arrived | best quick probe")
    for d in sorted(root.glob("*/eval.json")):
        seed = d.parent.name
        data = json.loads(d.read_text(encoding="utf-8"))
        o, n = data["official"], data["near_origin"]
        q = quick_hits(d.parent / "progress.csv")
        ok = (q >= 3) or (o["medR"] <= 0.30) or (n["arrived"] / max(n["n"], 1) >= 0.30)
        gate_pass = gate_pass or ok
        print(
            f"{seed:>4} | {o['medR']:.4f}/{o['medD']:.4f}/{o['arrived']}/{o['n']} "
            f"| {n['arrived']}/{n['n']} | {q}/6 {'PASS' if ok else 'fail'}"
        )

    print("\nGate1:", "PASS -> run full 4x360k" if gate_pass else "FAIL -> stop, diagnose")


if __name__ == "__main__":
    main()
