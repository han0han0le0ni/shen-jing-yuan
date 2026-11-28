"""基元库扩展消融：固定库（零初始化）vs forge 提取（每标签 1/3 个原型）。

复刻 spiking_dialogue.run_arm 的 E_multi 路径（G4 + 全率码 + 6 轮睡眠重放 + idf），
仅把读出层换成可选的「多原型库」：score = 每标签取最大余弦。

    python ref/b3/forge_library.py --arms F0,F1,F3 --seeds 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch as th

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import spiking_dialogue as sd  # noqa: E402
from common.runlog import RunLog, norm_path  # noqa: E402
from common.seed_bundle import SeedBundle  # noqa: E402

L, K_WTA = sd.N_LAB, sd.K_WTA


def extract_prototypes(clean_acts: list[tuple[th.Tensor, int]], k_per: int,
                       gen: th.Generator) -> th.Tensor:
    """每标签从单位化干净码提取 k_per 个原型；返回 (L, k_per, n_exc)。"""
    protos = []
    for lab in range(L):
        X = th.stack([a for a, t in clean_acts if t == lab])
        Xn = X / X.norm(dim=1, keepdim=True).clamp(min=1e-8)
        if k_per == 1:
            c = Xn.mean(0)
            protos.append((c / c.norm().clamp(min=1e-8)).unsqueeze(0))
            continue
        C = Xn[th.randperm(Xn.shape[0], generator=gen)[:k_per]].clone()
        for _ in range(30):
            assign = (Xn @ C.t()).argmax(1)
            newC = C.clone()
            for k in range(k_per):
                mem = Xn[assign == k]
                if mem.shape[0]:
                    v = mem.mean(0)
                    newC[k] = v / v.norm().clamp(min=1e-8)
            if th.allclose(newC, C, atol=1e-6):
                C = newC
                break
            C = newC
        protos.append(C)
    return th.stack(protos)


def score_multi(w: th.Tensor, a: th.Tensor, k_per: int) -> th.Tensor:
    wn = w / w.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return (wn @ a).view(L, k_per).max(1).values


def eval_multi(w: th.Tensor, acts: list[tuple[th.Tensor, int]], temp: float,
               k_per: int) -> tuple[float, list[float], list[int]]:
    confs: list[float] = []
    corrects: list[int] = []
    for a, target in acts:
        s = score_multi(w, a, k_per)
        confs.append(float(th.softmax(s * temp, dim=0).max()))
        corrects.append(int(int(th.argmax(s)) == target))
    return sum(corrects) / len(corrects), confs, corrects


def run_arm(seed: int, arm: str, n_utt: int, rounds: int, replay: int, calib: int,
            k_per: int, forge: bool, anchor_print: bool = False) -> list[dict]:
    sb = SeedBundle(seed).child(f"b3spk-{seed}")
    g_pat = sb.torch("init")
    g_conn = sb.torch("input")
    g_noise = sb.torch("noise")
    g_eval = sb.torch("plasticity")

    utt = sd.make_patterns(n_utt, g_pat)
    ctx = sd.make_patterns(sd.N_CTX, g_pat)
    cues = sd.make_cues(utt, ctx)
    n_pairs = cues.shape[0]

    net = sd.SpikingNet(g_conn, sd.INH_GAIN, True, True, "rate", 1.0, 0)
    net.calibrate([cues[int(th.randint(0, n_pairs, (1,), generator=g_conn))] for _ in range(16)])

    clean_acts = [(net.encode(cues[q]), q % L) for q in range(n_pairs)]
    if forge:
        g_forge = SeedBundle(seed).child("forge").torch("init")
        w = extract_prototypes(clean_acts, k_per, g_forge).reshape(L * k_per, net.n_exc)
    else:
        w = th.zeros(L, net.n_exc)
    n_rows = L if k_per == 1 and not forge else L * k_per

    visits = th.zeros(n_pairs)
    errs = th.zeros(n_pairs)
    writes = 0

    def sc(a: th.Tensor) -> th.Tensor:
        return sd.score(w, a) if n_rows == L else score_multi(w, a, k_per)

    def write_row(row: int, vec: th.Tensor, sign: float) -> None:
        w[row].add_(vec * sign)

    for r in range(rounds):
        q = int(th.randint(0, n_pairs, (1,), generator=g_noise))
        target = q % L
        a = net.encode(sd.dropout(cues[q], 0.5, g_noise))
        an = a / a.norm().clamp(min=1e-8)
        s = sc(a)
        pred = int(th.argmax(s))
        if pred != target:
            nov = 1.0 / (1.0 + float(visits[q]))
            er = float(errs[q]) / (1.0 + float(errs[q]))
            if n_rows == L:
                write_row(target, an, nov * sd.LTP)
                write_row(pred, an, -(0.5 + er) * sd.LTP)
            else:
                wn = w / w.norm(dim=1, keepdim=True).clamp(min=1e-8)
                sf = wn @ a
                kt = int(sf[target * k_per:(target + 1) * k_per].argmax())
                kp = int(sf[pred * k_per:(pred + 1) * k_per].argmax())
                write_row(target * k_per + kt, an, nov * sd.LTP)
                write_row(pred * k_per + kp, an, -(0.5 + er) * sd.LTP)
            errs[q] += 1
            writes += 1
        visits[q] += 1
        if (r + 1) % 250 == 0:  # 与 run_arm 同步消耗 g_eval
            sd.make_eval_acts(net, cues, g_eval, 100, 0.8, n_pairs)

    clean_before = sum(1 for a, t in clean_acts if int(th.argmax(sc(a))) == t) / n_pairs

    def ev(acts, temp):
        return sd.eval_acts(w, acts, temp) if n_rows == L else eval_multi(w, acts, temp, k_per)

    cal = sd.make_eval_acts(net, cues, g_eval, calib, 0.8, n_pairs)
    best = min(sd.TEMPS, key=lambda t: sd.ece(*ev(cal, t)[1:]))
    hold = sd.make_eval_acts(net, cues, g_eval, 200, 0.8, n_pairs)
    before, confs, corr = ev(hold, best)
    e_before = sd.ece(confs, corr)

    for _ in range(replay):
        for q, (a, target) in enumerate(clean_acts):
            if int(th.argmax(sc(a))) != target:
                an = a / a.norm().clamp(min=1e-8)
                if n_rows == L:
                    write_row(target, an, sd.LTP)
                else:
                    wn = w / w.norm(dim=1, keepdim=True).clamp(min=1e-8)
                    kt = int((wn[target * k_per:(target + 1) * k_per] @ a).argmax())
                    write_row(target * k_per + kt, an, sd.LTP)
                writes += 1

    df = th.zeros(n_exc := net.n_exc)
    for a, _ in clean_acts:
        df += (a > 0).float()
    w = w * th.log1p(n_pairs / df.clamp(min=1.0)).unsqueeze(0)

    cal2 = sd.make_eval_acts(net, cues, g_eval, calib, 0.8, n_pairs)
    temp_after = min(sd.TEMPS, key=lambda t: sd.ece(*ev(cal2, t)[1:]))
    hold2 = sd.make_eval_acts(net, cues, g_eval, 200, 0.8, n_pairs)
    after, confs2, corr2 = ev(hold2, temp_after)
    clean_after = sum(1 for a, t in clean_acts if int(th.argmax(sc(a))) == t) / n_pairs

    lib_acc = None
    if forge:
        hits = 0
        wn = w / w.norm(dim=1, keepdim=True).clamp(min=1e-8)
        for a, t in clean_acts:
            hits += int((th.argmax(wn @ a) // k_per) == t)
        lib_acc = hits / n_pairs

    if anchor_print:
        print(f"  F0 seed={seed} after={after:.4f} ece={sd.ece(confs2, corr2):.4f} "
              f"clean={clean_after:.4f} writes={writes}")

    return [{
        "seed": seed, "arm": arm, "kind": "final", "n_utt": n_utt, "n_pairs": n_pairs,
        "rounds": rounds, "k_per": k_per, "forge": forge, "lib_size": L * k_per,
        "writes": writes, "before": round(before, 4), "after": round(after, 4),
        "ece_before": round(e_before, 4), "ece_after": round(sd.ece(confs2, corr2), 4),
        "clean_acc_before": round(clean_before, 4), "clean_acc_after": round(clean_after, 4),
        "temp": best, "temp_after": temp_after, "lib_acc": lib_acc,
        "neurons": net.neurons, "synapses": net.synapses,
        "config": "G4+rate+replay6+idf", "t_steps": sd.T_STEPS,
    }]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=2001)
    ap.add_argument("--n-utt", type=int, default=334)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--replay", type=int, default=6)
    ap.add_argument("--calib", type=int, default=600)
    ap.add_argument("--t-steps", type=int, default=40)
    ap.add_argument("--arms", default="F0,F1,F3")
    ap.add_argument("--out", default="data/b3/spiking/forge_1k.jsonl")
    args = ap.parse_args()

    th.set_num_threads(2)
    sd.T_STEPS = args.t_steps
    specs = {"F0": (1, False), "F1": (1, True), "F3": (3, True)}
    arms = [a for a in args.arms.split(",") if a]
    out = Path(args.out)
    log = RunLog(out, meta={
        "experiment": "b3_forge_library_ablation",
        "prereg": "b3_spiking_prereg_2026-11-28 补充 20",
        "n_utt": args.n_utt, "pairs": args.n_utt * sd.N_CTX, "rounds": args.rounds,
        "replay": args.replay, "calib": args.calib, "t_steps": args.t_steps,
        "arms": arms, "config": "G4+rate+replay6+idf",
        "substrate": {"input": sd.D_IN, "exc": sd.E_NEU, "inh": sd.I_NEU, "labels": sd.N_LAB},
        "data": norm_path(out),
    })
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        for arm in arms:
            k_per, forge = specs[arm]
            for rec in run_arm(seed, arm, args.n_utt, args.rounds, args.replay,
                               args.calib, k_per, forge, anchor_print=(arm == "F0")):
                log.write(rec)
    log.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
