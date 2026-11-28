"""R4c 汇总（只读）：FWD（fwd_mode=1，局部 RLS 前向模型 + 相对信用）对 R4 b0 配对比较。

口径与 tools/r4_gate_summary.py 完全一致：
  只取 is_eval=1；剔除 init_dist < 0.10；标准中位数；主判据 medR ≤ 0.20，10 seed ≥8。
诊断（H-FWD-MOVE）：读 fwd_stats_*.json，比较 pred_err 首 20 ep vs 末 20 ep，以及 mean|q|、饱和比例。

用法：
  py tools/r4c_summary.py [--new-dir data_b2/r4c_fwd] [--ref-dir data_b2/r4_gate]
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


def seed_stats(path: Path):
    ratios, finals, arrived = [], [], []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("is_eval") != "1":
                continue
            try:
                init = float(r["init_dist"])
                if init < INIT_MIN:
                    continue
                ratios.append(float(r["dist_ratio"]))
                finals.append(float(r["final_dist"]))
                if int(r["arrived"]) == 1:
                    arrived.append(int(r["arrival_tick"]))
            except (KeyError, ValueError):
                continue
    if not ratios:
        return None
    return {
        "n_valid": len(ratios),
        "medR": med(ratios),
        "success_4cm": sum(1 for d in finals if d < SUCCESS_R) / len(finals),
        "arrival_rate": len(arrived) / len(ratios),
        "arrival_tick_mean": statistics.fmean(arrived) if arrived else None,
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
    hits = cnt = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s)
        if abs(w - total / 2.0) >= abs(observed - total / 2.0) - 1e-9:
            hits += 1
        cnt += 1
    return hits / cnt


def load_arm(base: Path, arm: str):
    seeds = {}
    for f in sorted((base / arm).glob("r4_*.csv")):
        key = f.stem.split("_s")[-1]
        st = seed_stats(f)
        if st:
            seeds[key] = st
    drifts = []
    for key in seeds:
        gs = base / arm / f"gate_stats_{arm}_s{key}.json"
        if gs.exists():
            j = json.loads(gs.read_text(encoding="utf-8"))
            seeds[key]["drift"] = j.get("drift_sum", 0.0)
            seeds[key]["decay_mean"] = j.get("decay_mean", float("nan"))
            seeds[key]["gain_mean"] = j.get("gain_mean", float("nan"))
            seeds[key]["gate_rec"] = j.get("gate_rec", 0)
            drifts.append(seeds[key]["drift"])
    return seeds


def load_fwd(base: Path, arm: str):
    """逐 seed 载入 fwd_stats_*.json：pred_err 首/末 20 ep、mean|q|、饱和。"""
    out = {}
    for f in sorted((base / arm).glob("fwd_stats_*.json")):
        key = f.stem.split("_s")[-1]
        j = json.loads(f.read_text(encoding="utf-8"))
        pred = [float(v) for v in j.get("pred_err", [])]
        absq = [float(v) for v in j.get("mean_absq", [])]
        sat = [float(v) for v in j.get("sat_frac", [])]
        eps = [int(v) for v in j.get("train_ep", [])]
        n = len(pred)
        if n == 0:
            continue
        k = min(20, n)
        first = statistics.fmean(pred[:k])
        last = statistics.fmean(pred[-k:])
        out[key] = {
            "train_eps": n,
            "pred_first20": first,
            "pred_last20": last,
            "pred_drop_pct": (1.0 - last / first) * 100.0 if first > 0 else 0.0,
            "absq_mean": statistics.fmean(absq) if absq else 0.0,
            "absq_last20": statistics.fmean(absq[-k:]) if absq else 0.0,
            "sat_mean": statistics.fmean(sat) if sat else 0.0,
            "sat_max": max(sat) if sat else 0.0,
            "pred_by_ep": dict(zip(eps, pred)),
        }
    return out


def csv_ratio_by_ep(path: Path):
    """ep -> dist_ratio（仅 is_eval=0 且 init_dist ≥ INIT_MIN）。"""
    out = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("is_eval") != "0":
                continue
            try:
                if float(r["init_dist"]) < INIT_MIN:
                    continue
                out[int(r["episode"])] = float(r["dist_ratio"])
            except (KeyError, ValueError):
                continue
    return out


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx <= 0 or sy <= 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def summarize(name, seeds):
    medrs = [v["medR"] for v in seeds.values()]
    return {
        "name": name,
        "n": len(medrs),
        "medR_mean": statistics.fmean(medrs),
        "medR_sd": statistics.pstdev(medrs) if len(medrs) > 1 else 0.0,
        "pass": sum(1 for m in medrs if m <= MEDR_THRESH),
        "success_4cm_mean": statistics.fmean(v["success_4cm"] for v in seeds.values()),
        "arrival_rate_mean": statistics.fmean(v["arrival_rate"] for v in seeds.values()),
        "arrival_tick_mean": statistics.fmean(
            [v["arrival_tick_mean"] for v in seeds.values() if v["arrival_tick_mean"] is not None]
        ) if any(v["arrival_tick_mean"] is not None for v in seeds.values()) else None,
        "drift_mean": statistics.fmean([v["drift"] for v in seeds.values() if "drift" in v])
        if any("drift" in v for v in seeds.values()) else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-dir", default=str(ROOT / "data_b2" / "r4c_fwd"))
    ap.add_argument("--ref-dir", default=str(ROOT / "data_b2" / "r4_gate"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    new_dir, ref_dir = Path(args.new_dir), Path(args.ref_dir)

    arms = {"fwd": load_arm(new_dir, "fwd")}
    for a in ("b0",):
        ref = load_arm(ref_dir, a)
        if ref:
            arms[a] = ref
    if not arms["fwd"]:
        raise SystemExit(f"no fwd csv under {new_dir / 'fwd'}")

    rows = {k: summarize(k, v) for k, v in arms.items()}
    print(f"{'arm':<5}{'n':>3}{'medR mean±sd':>22}{'<=0.20':>9}{'succ<4cm':>10}{'arrive':>9}")
    print("-" * 62)
    for k, r in rows.items():
        print(f"{k:<5}{r['n']:>3}{r['medR_mean']:>12.4f} ±{r['medR_sd']:>6.4f}"
              f"{r['pass']:>6}/{r['n']:<2}{r['success_4cm_mean']*100:>9.1f}%"
              f"{r['arrival_rate_mean']*100:>8.1f}%")

    keys = sorted(set().union(*[set(v) for v in arms.values()]), key=int)
    print("\nper-seed medR")
    print("seed  " + "".join(f"{k:>9}" for k in arms))
    for s in keys:
        print(f"{s:<6}" + "".join(
            f"{arms[k][s]['medR']:>9.4f}" if s in arms[k] else f"{'-':>9}" for k in arms))

    comp = {}
    for other in ("b0",):
        if other not in arms:
            continue
        common = [s for s in keys if s in arms["fwd"] and s in arms[other]]
        xs = [arms["fwd"][s]["medR"] for s in common]
        ys = [arms[other][s]["medR"] for s in common]
        p = wilcoxon_exact(xs, ys)
        better = sum(1 for a, b in zip(xs, ys) if a < b)
        rel = (statistics.fmean(ys) - statistics.fmean(xs)) / statistics.fmean(ys) * 100
        comp[f"fwd_vs_{other}"] = {
            "n": len(common), "mean_diff": statistics.fmean(xs) - statistics.fmean(ys),
            "rel_drop_pct": rel, "wilcoxon_p": p, "seeds_better": better,
        }
        print(f"\nfwd vs {other}: n={len(common)} mean_diff={comp[f'fwd_vs_{other}']['mean_diff']:+.4f} "
              f"rel={rel:+.1f}%  better={better}/{len(common)}  exact signed-rank p={p:.4f}")

    fwd_diag = load_fwd(new_dir, "fwd")
    if fwd_diag:
        print("\nH-FWD-MOVE diagnostics (per seed)")
        print(f"{'seed':<6}{'eps':>5}{'pred_first20':>14}{'pred_last20':>13}{'drop%':>8}"
              f"{'|q|mean':>9}{'|q|last20':>11}{'sat':>8}")
        for s in sorted(fwd_diag, key=int):
            d = fwd_diag[s]
            print(f"{s:<6}{d['train_eps']:>5}{d['pred_first20']:>14.6f}{d['pred_last20']:>13.6f}"
                  f"{d['pred_drop_pct']:>8.1f}{d['absq_mean']:>9.4f}{d['absq_last20']:>11.4f}"
                  f"{d['sat_mean']*100:>7.1f}%")
        drops = [d["pred_drop_pct"] for d in fwd_diag.values()]
        print(f"  pred_err drop: mean={statistics.fmean(drops):.1f}% "
              f"seeds>=10%={sum(1 for x in drops if x >= 10.0)}/{len(drops)}")

        # H-FWD-CORR（描述性）：ep 级预测误差与 dist_ratio 的同 seed 内相关
        corrs = {}
        for s in sorted(fwd_diag, key=int):
            csvf = new_dir / "fwd" / f"r4_fwd_s{s}.csv"
            pe = fwd_diag[s].get("pred_by_ep", {})
            if not csvf.exists() or not pe:
                continue
            ratio = csv_ratio_by_ep(csvf)
            common = [e for e in pe if e in ratio]
            if len(common) < 3:
                continue
            r = pearson([pe[e] for e in common], [ratio[e] for e in common])
            corrs[s] = r
            fwd_diag[s]["corr_pred_ratio"] = r
        if corrs:
            print("  H-FWD-CORR (pred_err vs dist_ratio, per seed): "
                  + " ".join(f"{s}:{v:+.3f}" for s, v in corrs.items())
                  + f"  mean={statistics.fmean(corrs.values()):+.3f}")

    for d in fwd_diag.values():
        d.pop("pred_by_ep", None)

    verdict = "PASS" if (rows["fwd"]["pass"] >= NEED and
                         comp.get("fwd_vs_b0", {}).get("wilcoxon_p", 1.0) < 0.05 and
                         comp.get("fwd_vs_b0", {}).get("mean_diff", 1.0) < 0.0) else "FAIL"
    print(f"\n主判据：fwd medR≤0.20 {rows['fwd']['pass']}/{rows['fwd']['n']} (需 ≥{NEED}) "
          f"+ 配对 p<0.05 且方向降低 ⇒ {verdict}")

    out = Path(args.json) if args.json else new_dir / "r4c_summary.json"
    out.write_text(json.dumps({"arms": {k: {"summary": rows[k], "seeds": arms[k]} for k in arms},
                               "comparisons": comp, "fwd_diag": fwd_diag,
                               "verdict": verdict},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
