"""B3 prototype: minimal dialogue loop.

(utterance, context) pairs -> 10 response labels.
Online contrastive hetero-association; no backprop.

    python ref/b3/dialogue_loop.py --seeds 5
    python ref/b3/dialogue_loop.py --utt-list 100,160 --rounds-list 1000,3000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runlog import RunLog, norm_path  # noqa: E402
from common.seed_bundle import SeedBundle  # noqa: E402

D = 1024
K = 32
N_CTX, N_LAB = 3, 10
BIND_SHIFT = 37
TEMPS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)


def make_patterns(n: int, gen: th.Generator, d: int = D, k: int = K) -> th.Tensor:
    pats = th.zeros(n, d)
    for i in range(n):
        idx = th.randperm(d, generator=gen)[:k]
        pats[i, idx] = 1.0
    return pats


def make_cues(utt: th.Tensor, ctx: th.Tensor, d: int = D) -> th.Tensor:
    """Bind context into the utterance code by a context-specific roll."""
    n_utt, n_ctx = utt.shape[0], ctx.shape[0]
    cues = th.zeros(n_utt * n_ctx, d)
    for u in range(n_utt):
        for c in range(n_ctx):
            cues[u * n_ctx + c] = ((th.roll(utt[u], c * BIND_SHIFT) + ctx[c]) > 0).float()
    return cues


def dropout(x: th.Tensor, keep: float, gen: th.Generator) -> th.Tensor:
    mask = (th.rand(x.shape[0], generator=gen) < keep).float()
    out = x * mask
    if out.sum() == 0:
        out[int(th.randint(0, x.shape[0], (1,), generator=gen))] = 1.0
    return out


def score(w_het: th.Tensor, x: th.Tensor, readout: str = "dot") -> th.Tensor:
    if readout == "dot":
        return w_het @ x
    w = w_het / w_het.norm(dim=1, keepdim=True).clamp(min=1e-8)
    if readout == "norm":
        return w @ x
    if readout == "cos":
        return w @ (x / x.norm().clamp(min=1e-8))
    raise ValueError(f"unknown readout {readout!r}")


def clean_errors(w_het: th.Tensor, cues: th.Tensor, readout: str = "dot") -> int:
    """Misclassified clean cues over the whole table (no dropout, no RNG)."""
    return sum(1 for q in range(cues.shape[0])
               if int(th.argmax(score(w_het, cues[q], readout))) != q % N_LAB)


def learn(w_het: th.Tensor, x: th.Tensor, target: int, pred: int) -> None:
    if pred != target:
        w_het[target].add_(x)
        w_het[pred].sub_(x)


def rehearse(w_het: th.Tensor, x: th.Tensor, target: int) -> None:
    w_het[target].add_(x)


def make_eval_set(cues: th.Tensor, gen: th.Generator, trials: int,
                  n_pairs: int) -> list[tuple[th.Tensor, int]]:
    return [(dropout(cues[t % n_pairs], 0.8, gen), (t % n_pairs) % N_LAB) for t in range(trials)]


def eval_set(w_het: th.Tensor, evalset: list[tuple[th.Tensor, int]],
             temp: float, readout: str = "dot") -> tuple[float, list[float], list[int]]:
    confs: list[float] = []
    corrects: list[int] = []
    for x, target in evalset:
        s = score(w_het, x, readout)
        confs.append(float(th.softmax(s * temp, dim=0).max()))
        corrects.append(int(int(th.argmax(s)) == target))
    return sum(corrects) / len(corrects), confs, corrects


def ece(confs: list[float], corrects: list[int], bins: int = 10) -> float:
    n = len(confs)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confs) if lo <= c < hi or (b == bins - 1 and c >= hi)]
        if not idx:
            continue
        acc = sum(corrects[i] for i in idx) / len(idx)
        conf = sum(confs[i] for i in idx) / len(idx)
        total += len(idx) / n * abs(acc - conf)
    return total


def run_arm(seed: int, arm: str, rounds: int, n_utt: int,
            readout: str = "dot", calib: int = 100,
            dim: int = D, k: int = K, replay_rounds: int = 5) -> list[dict]:
    sb = SeedBundle(seed).child(f"b3loop-{seed}")
    g_pat = sb.torch("init")
    g_order = sb.torch("input")
    g_noise = sb.torch("noise")
    g_eval = sb.torch("plasticity")

    utt = make_patterns(n_utt, g_pat, dim, k)
    ctx = make_patterns(N_CTX, g_pat, dim, k)
    cues = make_cues(utt, ctx, dim)
    n_pairs = cues.shape[0]

    w_het = th.zeros(N_LAB, dim)
    records: list[dict] = []
    learn_on = arm != "A_frozen"

    for r in range(rounds):
        q = int(th.randint(0, n_pairs, (1,), generator=g_order))
        target = q % N_LAB
        x = dropout(cues[q], 0.5, g_noise)
        pred = int(th.argmax(score(w_het, x, readout)))
        if learn_on:
            learn(w_het, x, target, pred)
        if (r + 1) % 250 == 0:
            val = make_eval_set(cues, g_eval, 100, n_pairs)
            acc, _, _ = eval_set(w_het, val, 1.0, readout)
            records.append({"seed": seed, "arm": arm, "kind": "curve",
                            "readout": readout, "dim": dim, "k": k,
                            "n_utt": n_utt, "n_pairs": n_pairs, "rounds": rounds,
                            "round": r + 1, "val_acc": round(acc, 4)})

    cal = make_eval_set(cues, g_eval, calib, n_pairs)
    best = min(TEMPS, key=lambda t: ece(*eval_set(w_het, cal, t, readout)[1:]))
    hold = make_eval_set(cues, g_eval, 200, n_pairs)
    before, confs, corr = eval_set(w_het, hold, best, readout)
    e_before = ece(confs, corr)

    after, e_after = before, e_before
    temp_after = best
    writes = 0
    writes_round: list[int] = []
    clean_err0 = clean_errors(w_het, cues, readout)
    clean_err1 = clean_err0
    if arm in ("C_sleep", "D_random", "E_error", "E_uncert", "E_interval"):
        for rp in range(replay_rounds):
            w_this = 0
            if arm == "E_uncert":
                kk = max(1, n_pairs // 8)
                marg = []
                for q in range(n_pairs):
                    s = score(w_het, cues[q], readout)
                    top2 = th.topk(s, 2).values
                    marg.append((float(top2[0] - top2[1]), q))
                marg.sort()
                for _, q in marg[:kk]:
                    rehearse(w_het, cues[q], q % N_LAB)
                    writes += 1
                    w_this += 1
            elif arm == "E_interval":
                kk = max(1, n_pairs // 8)
                start = (rp * kk) % n_pairs
                for j in range(kk):
                    q = (start + j) % n_pairs
                    rehearse(w_het, cues[q], q % N_LAB)
                    writes += 1
                    w_this += 1
            else:
                for q in range(n_pairs):
                    if arm == "C_sleep":
                        rehearse(w_het, cues[q], q % N_LAB)
                        writes += 1
                        w_this += 1
                    elif arm == "E_error":
                        if int(th.argmax(score(w_het, cues[q], readout))) != q % N_LAB:
                            rehearse(w_het, cues[q], q % N_LAB)
                            writes += 1
                            w_this += 1
                    else:
                        qq = int(th.randint(0, n_pairs, (1,), generator=g_order))
                        lab = int(th.randint(0, N_LAB, (1,), generator=g_order))
                        rehearse(w_het, cues[qq], lab)
                        writes += 1
                        w_this += 1
            writes_round.append(w_this)
        cal2 = make_eval_set(cues, g_eval, calib, n_pairs)
        temp_after = min(TEMPS, key=lambda t: ece(*eval_set(w_het, cal2, t, readout)[1:]))
        hold2 = make_eval_set(cues, g_eval, 200, n_pairs)
        after, confs2, corr2 = eval_set(w_het, hold2, temp_after, readout)
        e_after = ece(confs2, corr2)
        clean_err1 = clean_errors(w_het, cues, readout)

    records.append({
        "seed": seed, "arm": arm, "kind": "final",
        "readout": readout, "dim": dim, "k": k,
        "n_utt": n_utt, "n_pairs": n_pairs, "rounds": rounds, "temp": best,
        "temp_after": temp_after, "writes": writes, "replay_rounds": replay_rounds,
        "writes_round": writes_round, "clean_err_before": clean_err0,
        "clean_err_after": clean_err1,
        "clean_acc_after": round(1.0 - clean_err1 / n_pairs, 4),
        "before": round(before, 4), "after": round(after, 4),
        "ece_before": round(e_before, 4), "ece_after": round(e_after, 4),
    })
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=701)
    ap.add_argument("--utt-list", default="100")
    ap.add_argument("--rounds-list", default="1000")
    ap.add_argument("--arms", default="A_frozen,B_learn,C_sleep,D_random")
    ap.add_argument("--readout-list", default="dot")
    ap.add_argument("--dim-list", default=str(D))
    ap.add_argument("--k-list", default=str(K))
    ap.add_argument("--calib-trials", type=int, default=100)
    ap.add_argument("--replay-rounds-list", default="5")
    ap.add_argument("--experiment", default="b3_dialogue_loop")
    ap.add_argument("--prereg", default="b3_dialogue_prereg_2026-11-28")
    ap.add_argument("--out", default="data/b3/dialogue/loop2.jsonl")
    args = ap.parse_args()

    th.set_num_threads(2)
    arms = [a for a in args.arms.split(",") if a]
    utts = [int(x) for x in args.utt_list.split(",")]
    rounds_list = [int(x) for x in args.rounds_list.split(",")]
    readouts = [r for r in args.readout_list.split(",") if r]
    dims = [int(x) for x in args.dim_list.split(",")]
    ks = [int(x) for x in args.k_list.split(",")]
    replay_rounds_list = [int(x) for x in args.replay_rounds_list.split(",")]
    out = Path(args.out)
    log = RunLog(out, meta={
        "experiment": args.experiment,
        "prereg": args.prereg,
        "dims": dims, "ks": ks, "contexts": N_CTX, "labels": N_LAB,
        "utt_list": utts, "rounds_list": rounds_list,
        "readouts": readouts, "calib_trials": args.calib_trials,
        "replay_rounds_list": replay_rounds_list,
        "temps": list(TEMPS), "data": norm_path(out),
    })
    for i in range(args.seeds):
        seed = args.first_seed + i
        for n_utt in utts:
            for rounds in rounds_list:
                for dim in dims:
                    for k in ks:
                        for rr in replay_rounds_list:
                            for arm in arms:
                                for readout in readouts:
                                    for rec in run_arm(seed, arm, rounds, n_utt, readout,
                                                       args.calib_trials, dim, k, rr):
                                        log.write(rec)
    log.close()
    print(f"{args.experiment} | seeds={args.seeds} utt={utts} rounds={rounds_list} "
          f"dims={dims} ks={ks} arms={arms} readout={readouts} replay={replay_rounds_list}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()