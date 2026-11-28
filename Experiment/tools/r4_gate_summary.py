"""R4 门控 B2 汇总（只读，不训练）。

口径与 tools/b2_m2_summary.py / judgments §2 一致：
  只取 is_eval=1；剔除 init_dist < 0.10；标准中位数；主判据 medR ≤ 0.20，10 seed ≥8。
附加：成功率（final_dist < 0.04）、到达率（arrived=1，半径 0.15）、平均到达步数、门控漂移。

用法：python tools/r4_gate_summary.py [--dir data_b2/r4_gate]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INIT_MIN = 0.10
MEDR_THRESH = 0.20
NEED = 8
SUCCESS_R = 0.04


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def load_csv(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("is_eval") != "1":
                continue
            try:
                init = float(r["init_dist"])
                final = float(r["final_dist"])
                ratio = float(r["dist_ratio"])
                arrived = int(r["arrived"])
                atick = int(r["arrival_tick"])
            except (KeyError, ValueError):
                continue
            if init < INIT_MIN:
                continue
            rows.append({"init": init, "final": final, "ratio": ratio,
                         "arrived": arrived, "arrival_tick": atick})
    return rows


def seed_stats(path: Path):
    rows = load_csv(path)
    if not rows:
        return None
    ratios = [r["ratio"] for r in rows]
    arrived = [r for r in rows if r["arrived"] == 1]
    return {
        "file": path.name,
        "n_valid": len(rows),
        "medR": med(ratios),
        "meanR": statistics.fmean(ratios),
        "sdR": statistics.pstdev(ratios) if len(ratios) > 1 else 0.0,
        "success_4cm": sum(1 for r in rows if r["final"] < SUCCESS_R) / len(rows),
        "arrival_rate": len(arrived) / len(rows),
        "arrival_tick_mean": statistics.fmean([r["arrival_tick"] for r in arrived]) if arrived else None,
    }


def wilcoxon_exact(xs, ys):
    """配对双侧精确符号秩置换检验（n≤12 全枚举；零差忽略）。"""
    d = [x - y for x, y in zip(xs, ys) if abs(x - y) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-12:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    pos = [r for r, v in zip(ranks, d) if v > 0]
    observed = sum(pos)
    total = sum(ranks)
    cnt = 0
    hits = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s)
        if abs(w - total / 2.0) >= abs(observed - total / 2.0) - 1e-9:
            hits += 1
        cnt += 1
    return hits / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data_b2" / "r4_gate"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    base = Path(args.dir)
    arms = ["b0", "g1", "g2", "g3"]

    per_arm = {}
    for arm in arms:
        files = sorted((base / arm).glob("r4_*.csv"))
        seeds = {}
        for f in files:
            key = f.stem.split("_s")[-1]
            seeds[key] = seed_stats(f)
        seeds = {k: v for k, v in seeds.items() if v}
        if not seeds:
            continue
        medrs = [v["medR"] for v in seeds.values()]
        per_arm[arm] = {
            "seeds": seeds,
            "n": len(seeds),
            "medR_mean": statistics.fmean(medrs),
            "medR_sd": statistics.pstdev(medrs) if len(medrs) > 1 else 0.0,
            "medR_median": med(medrs),
            "pass": sum(1 for m in medrs if m <= MEDR_THRESH),
            "success_4cm_mean": statistics.fmean(v["success_4cm"] for v in seeds.values()),
            "arrival_rate_mean": statistics.fmean(v["arrival_rate"] for v in seeds.values()),
            "arrival_tick_mean": statistics.fmean(
                [v["arrival_tick_mean"] for v in seeds.values() if v["arrival_tick_mean"] is not None]
            ) if any(v["arrival_tick_mean"] is not None for v in seeds.values()) else None,
            "gate_drift_mean": None,
            "decay_mean": None,
            "gain_mean": None,
        }
        drifts, dm, gmean = [], [], []
        for key in seeds:
            gs = base / arm / f"gate_stats_{arm}_s{key}.json"
            if gs.exists():
                j = json.loads(gs.read_text(encoding="utf-8"))
                drifts.append(j.get("drift_sum", 0.0))
                dm.append(j.get("decay_mean", float("nan")))
                gmean.append(j.get("gain_mean", float("nan")))
        if drifts:
            per_arm[arm]["gate_drift_mean"] = statistics.fmean(drifts)
            per_arm[arm]["decay_mean"] = statistics.fmean(dm)
            per_arm[arm]["gain_mean"] = statistics.fmean(gmean)

    print(f"{'arm':<5}{'n':>3}{'medR mean±sd':>20}{'<=0.20':>9}{'succ<4cm':>10}{'arrive':>9}{'drift':>10}")
    print("-" * 70)
    for arm, a in per_arm.items():
        print(f"{arm:<5}{a['n']:>3}{a['medR_mean']:>12.4f} ±{a['medR_sd']:>6.4f}{a['pass']:>6}/{a['n']:<2}"
              f"{a['success_4cm_mean']*100:>9.1f}%{a['arrival_rate_mean']*100:>8.1f}%"
              f"{(a['gate_drift_mean'] if a['gate_drift_mean'] is not None else 0):>10.1f}")
    print("\nper-seed medR")
    seed_keys = sorted(set().union(*[set(a["seeds"]) for a in per_arm.values()]), key=lambda x: int(x))
    print("seed  " + "".join(f"{arm:>9}" for arm in per_arm))
    for k in seed_keys:
        print(f"{k:<6}" + "".join(
            f"{per_arm[arm]['seeds'][k]['medR']:>9.4f}" if k in per_arm[arm]["seeds"] else f"{'-':>9}"
            for arm in per_arm))

    comparisons = {}
    for other in ("b0", "g1", "g2"):
        if "g3" in per_arm and other in per_arm:
            common = sorted(set(per_arm["g3"]["seeds"]) & set(per_arm[other]["seeds"]), key=int)
            xs = [per_arm["g3"]["seeds"][k]["medR"] for k in common]
            ys = [per_arm[other]["seeds"][k]["medR"] for k in common]
            if len(common) >= 5:
                p = wilcoxon_exact(xs, ys)
                rel = (statistics.fmean(ys) - statistics.fmean(xs)) / statistics.fmean(ys) * 100 if statistics.fmean(ys) else 0.0
                comparisons[f"g3_vs_{other}"] = {
                    "n": len(common), "mean_diff": statistics.fmean(xs) - statistics.fmean(ys),
                    "rel_drop_pct": rel, "wilcoxon_p": p, "seeds": common,
                }
                print(f"\ng3 vs {other}: n={len(common)} mean_diff={comparisons[f'g3_vs_{other}']['mean_diff']:+.4f} "
                      f"rel={rel:+.1f}%  exact signed-rank p={p:.4f}")

    if "g3" in per_arm:
        verdict = "PASS" if per_arm["g3"]["pass"] >= NEED else "FAIL"
        print(f"\n主判据 §2：g3 medR≤0.20 {per_arm['g3']['pass']}/{per_arm['g3']['n']} (需 ≥{NEED}) ⇒ {verdict}")

    out = Path(args.json) if args.json else base / "r4_summary.json"
    out.write_text(json.dumps({"arms": per_arm, "comparisons": comparisons},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
