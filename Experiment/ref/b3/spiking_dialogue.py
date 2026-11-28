"""B3 skeleton: neuron-level dialogue loop (P1).

Sparse binary cues -> 16,384 input neurons -> 8,192 LIF excitatory neurons
(fan-in 512, 20 ticks) + 1,024 LIF inhibitory interneurons (global subtractive
feedback) -> 10 label neurons with error-gated hetero-associative plasticity
and 6-round sleep replay. 25,610 neurons, ~4.34M synapses.

    python ref/b3/spiking_dialogue.py --seeds 3 --n-utt 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runlog import RunLog, norm_path  # noqa: E402
from common.seed_bundle import SeedBundle  # noqa: E402

D_IN = 16384
K_IN = 32
N_CTX, N_LAB = 3, 10
E_NEU, I_NEU = 8192, 1024
FAN_IN, FAN_EI = 512, 64
T_STEPS, DECAY = 20, 0.90
K_WTA = 410
BIND_SHIFT = 37
INH_GAIN = 20.0
REF_ACTIVE = 64.0
TEMPS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)
LTP = 1.0
TRACE_LAMBDA = 0.5
TRACE_DECAY = 0.90


def make_patterns(n: int, gen: th.Generator, d: int = D_IN, k: int = K_IN) -> th.Tensor:
    pats = th.zeros(n, d)
    for i in range(n):
        idx = th.randperm(d, generator=gen)[:k]
        pats[i, idx] = 1.0
    return pats


def make_cues(utt: th.Tensor, ctx: th.Tensor, d: int = D_IN) -> th.Tensor:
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


def score(w: th.Tensor, a: th.Tensor) -> th.Tensor:
    wn = w / w.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return wn @ a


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


def group_inverse(n_keys: int, n_payload: int, fan: int,
                  keys: th.Tensor, w: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
    """Group synapses by their key unit: rows = key, cols = payload units."""
    payload = th.arange(n_payload).repeat_interleave(fan)
    flat_k = keys.flatten()
    order = th.argsort(flat_k, stable=True)
    sk, sp, sw = flat_k[order], payload[order], w.flatten()[order]
    counts = th.bincount(sk, minlength=n_keys)
    offsets = th.cat([th.zeros(1, dtype=th.long), counts.cumsum(0)[:-1]])
    pos = th.arange(n_payload * fan) - offsets.repeat_interleave(counts)
    inv_idx = th.zeros(n_keys, int(counts.max()), dtype=th.long)
    inv_w = th.zeros(n_keys, int(counts.max()))
    inv_idx[sk, pos] = sp
    inv_w[sk, pos] = sw
    return inv_idx, inv_w


class SpikingNet:
    """Fixed random input expansion + LIF dynamics; only W_out is plastic."""

    def __init__(self, g_conn: th.Generator, inh_gain: float = INH_GAIN,
                 gain_norm: bool = False, unit_theta: bool = False,
                 code: str = "topk", gamma: float = 1.0,
                 neuro: int = 0) -> None:
        self.inh_gain = inh_gain
        self.gain_norm = gain_norm
        self.unit_theta = unit_theta
        self.code = code
        self.gamma = gamma
        self.neuro = neuro
        self.n_exc = E_NEU + neuro
        self.w_in_idx = th.randint(0, D_IN, (self.n_exc, FAN_IN), generator=g_conn)
        self.w_in_w = th.rand(self.n_exc, FAN_IN, generator=g_conn) + 0.5
        self.w_ei_idx = th.randint(0, self.n_exc, (I_NEU, FAN_EI), generator=g_conn)
        self.w_ei_w = th.rand(I_NEU, FAN_EI, generator=g_conn) * (2.0 / FAN_EI)
        self.in_idx, self.in_w = group_inverse(D_IN, self.n_exc, FAN_IN,
                                               self.w_in_idx, self.w_in_w)
        self.ei_idx, self.ei_w = group_inverse(self.n_exc, I_NEU, FAN_EI,
                                               self.w_ei_idx, self.w_ei_w)
        self.theta_e = th.tensor(1.0)
        self.theta_i = th.tensor(1.0)
        self.neurons = D_IN + self.n_exc + I_NEU + N_LAB
        self.k_units = K_WTA
        self.synapses = (self.n_exc * FAN_IN + I_NEU * FAN_EI + I_NEU
                         + N_LAB * self.n_exc)

    def input_current(self, x: th.Tensor) -> th.Tensor:
        act = th.nonzero(x).squeeze(1)
        cur = th.zeros(self.n_exc).index_add_(0, self.in_idx[act].flatten(),
                                              self.in_w[act].flatten())
        if self.gain_norm:
            cur = cur * (REF_ACTIVE / max(1.0, float(act.numel())))
        return cur

    def calibrate(self, refs: list[th.Tensor]) -> None:
        cur = [self.input_current(x) for x in refs]
        vinf = th.cat([c / (1.0 - DECAY) for c in cur])
        if self.unit_theta:
            vinf2 = vinf.reshape(len(cur), self.n_exc)
            self.theta_e = th.quantile(vinf2, 0.90, dim=0).clamp(min=1e-3)
        else:
            self.theta_e = th.quantile(vinf, 0.90).clamp(min=1e-3)
        vinf_i = []
        for c in cur:
            v = th.zeros(self.n_exc)
            vi = th.zeros(I_NEU)
            vmax = th.zeros(I_NEU)
            for _ in range(T_STEPS):
                v = DECAY * v + c
                sp = v > self.theta_e
                v = v * (~sp).float()
                ae = th.nonzero(sp).squeeze(1)
                if ae.numel():
                    ci = th.zeros(I_NEU).index_add_(
                        0, self.ei_idx[ae].flatten(), self.ei_w[ae].flatten())
                else:
                    ci = th.zeros(I_NEU)
                vi = DECAY * vi + ci
                vmax = th.maximum(vmax, vi)
            vinf_i.append(vmax)
        self.theta_i = th.quantile(th.cat(vinf_i), 0.90).clamp(min=1e-4)

    def rates(self, x: th.Tensor) -> th.Tensor:
        cur = self.input_current(x)
        v = th.zeros(self.n_exc)
        vi = th.zeros(I_NEU)
        inh = th.zeros(1)
        counts = th.zeros(self.n_exc)
        for _ in range(T_STEPS):
            v = DECAY * v + cur - inh
            sp = v > self.theta_e
            v = v * (~sp).float()
            counts += sp.float()
            ae = th.nonzero(sp).squeeze(1)
            if ae.numel():
                ci = th.zeros(I_NEU).index_add_(
                    0, self.ei_idx[ae].flatten(), self.ei_w[ae].flatten())
            else:
                ci = th.zeros(I_NEU)
            vi = DECAY * vi + ci
            spi = vi > self.theta_i
            vi = vi * (~spi).float()
            inh = self.inh_gain * spi.float().mean()
        return counts / T_STEPS

    def encode(self, x: th.Tensor) -> th.Tensor:
        r = self.rates(x)
        if self.code == "rate":
            return r.pow(self.gamma)
        vals, idx = th.topk(r, K_WTA)
        a = th.zeros(self.n_exc)
        a.index_copy_(0, idx, vals)
        return a


class DirectNet:
    """Homogeneous control: no expansion, the input code is the readout code."""

    neurons = D_IN + N_LAB
    synapses = N_LAB * D_IN
    k_units = D_IN

    def encode(self, x: th.Tensor) -> th.Tensor:
        return x


def make_eval_acts(net, cues: th.Tensor, gen: th.Generator,
                   trials: int, keep: float, n_pairs: int) -> list[tuple[th.Tensor, int]]:
    return [(net.encode(dropout(cues[t % n_pairs], keep, gen)), (t % n_pairs) % N_LAB)
            for t in range(trials)]


def eval_acts(w: th.Tensor, acts: list[tuple[th.Tensor, int]],
              temp: float) -> tuple[float, list[float], list[int]]:
    confs: list[float] = []
    corrects: list[int] = []
    for a, target in acts:
        s = score(w, a)
        confs.append(float(th.softmax(s * temp, dim=0).max()))
        corrects.append(int(int(th.argmax(s)) == target))
    return sum(corrects) / len(corrects), confs, corrects


def run_arm(seed: int, arm: str, rounds: int, n_utt: int,
            replay_rounds: int = 6, calib: int = 600,
            inh_gain: float = INH_GAIN, interference_rounds: int = 0,
            encoder: str = "expanded", sleep_mask_mode: str = "clean",
            sleep_masks: int = 1, gain_norm: bool = False,
            unit_theta: bool = False, refresh_rounds: int = 0,
            code: str = "topk", gamma: float = 1.0,
            readout_idf: bool = False, neuro: int = 0,
            neuro_budget: float = 0.5) -> list[dict]:
    sb = SeedBundle(seed).child(f"b3spk-{seed}")
    g_pat = sb.torch("init")
    g_conn = sb.torch("input")
    g_noise = sb.torch("noise")
    g_eval = sb.torch("plasticity")

    utt = make_patterns(n_utt, g_pat)
    ctx = make_patterns(N_CTX, g_pat)
    cues = make_cues(utt, ctx)
    n_pairs = cues.shape[0]

    if encoder == "direct":
        net = DirectNet()
    else:
        net = SpikingNet(g_conn, inh_gain, gain_norm, unit_theta, code, gamma, neuro)
        net.calibrate([cues[int(th.randint(0, n_pairs, (1,), generator=g_conn))]
                       for _ in range(16)])

    n_code = D_IN if encoder == "direct" else net.n_exc
    if arm == "A_frozen":
        w = th.randn(N_LAB, n_code, generator=g_conn)
    else:
        w = th.zeros(N_LAB, n_code)

    records: list[dict] = []
    writes = 0
    use_trace = arm in ("E_trace", "E_trace_multi")
    use_nov = arm in ("E_multi", "E_trace_multi", "E_nov")
    use_err = arm in ("E_multi", "E_trace_multi", "E_err")
    trace = th.zeros(N_LAB, n_code) if use_trace else None
    visits = th.zeros(n_pairs)
    errs = th.zeros(n_pairs)
    lam = TRACE_LAMBDA if use_trace else 0.0
    pos_sum, neg_sum, n_mod = 0.0, 0.0, 0
    for r in range(rounds):
        q = int(th.randint(0, n_pairs, (1,), generator=g_noise))
        target = q % N_LAB
        x = dropout(cues[q], 0.5, g_noise)
        a = net.encode(x)
        an = a / a.norm().clamp(min=1e-8)
        s = score(w, a)
        pred = int(th.argmax(s))
        if use_trace:
            trace.mul_(TRACE_DECAY)
        if arm == "B_stdp":
            w[target].add_(an * LTP)
            writes += 1
        elif arm in ("E_error", "E_nosleep", "E_trace", "E_multi", "E_trace_multi",
                     "E_nov", "E_err") and pred != target:
            base = an + lam * trace[target] if use_trace else an
            nov = 1.0 / (1.0 + float(visits[q])) if use_nov else 1.0
            er = float(errs[q]) / (1.0 + float(errs[q])) if use_err else 0.0
            neg_k = (0.5 + er) if use_err else 1.0
            pos = base * nov * LTP
            neg = base * neg_k * LTP
            pos_sum += nov
            neg_sum += neg_k
            n_mod += 1
            if use_err:
                errs[q] += 1
            w[target].add_(pos)
            w[pred].sub_(neg)
            writes += 1
            if use_trace:
                trace[target].add_(an)
        visits[q] += 1
        if (r + 1) % 250 == 0:
            val = make_eval_acts(net, cues, g_eval, 100, 0.8, n_pairs)
            acc, _, _ = eval_acts(w, val, 1.0)
            records.append({"seed": seed, "arm": arm, "kind": "curve", "n_utt": n_utt,
                            "n_pairs": n_pairs, "rounds": rounds, "round": r + 1,
                            "val_acc": round(acc, 4)})

    clean_acts = [(net.encode(cues[q]), q % N_LAB) for q in range(n_pairs)]
    clean_before = sum(1 for a, tg in clean_acts if int(th.argmax(score(w, a))) == tg) / n_pairs
    mean_rate = sum(float(a.sum()) for a, _ in clean_acts) / max(1, n_pairs * net.k_units)

    cal = make_eval_acts(net, cues, g_eval, calib, 0.8, n_pairs)
    best = min(TEMPS, key=lambda t: ece(*eval_acts(w, cal, t)[1:]))
    hold = make_eval_acts(net, cues, g_eval, 200, 0.8, n_pairs)
    before, confs, corr = eval_acts(w, hold, best)
    e_before = ece(confs, corr)

    after, e_after, temp_after = before, e_before, best
    clean_after, writes_round = clean_before, []
    recruited = pruned = 0
    if arm in ("E_error", "E_trace", "E_multi", "E_trace_multi", "E_nov", "E_err"):
        C = th.stack([a for a, _ in clean_acts]) if neuro > 0 else None
        m_all = C.mean(0) if neuro > 0 else None
        free = th.zeros(net.n_exc, dtype=th.bool)
        if neuro > 0:
            free[E_NEU:] = True
        per = max(1, neuro // (N_LAB * max(1, replay_rounds))) if neuro > 0 else 0
        for _ in range(replay_rounds):
            n_w = 0
            for q, (a, target) in enumerate(clean_acts):
                if int(th.argmax(score(w, a))) != target:
                    if sleep_mask_mode == "noisy":
                        codes = [net.encode(dropout(cues[q], 0.5, g_noise))
                                 for _ in range(sleep_masks)]
                    else:
                        codes = [a]
                    for c in codes:
                        an = c / c.norm().clamp(min=1e-8)
                        w[target].add_(an * LTP)
                        writes += 1
                        n_w += 1
            if neuro > 0:
                for lab in range(N_LAB):
                    bad = [q for q, (a, tg) in enumerate(clean_acts)
                           if tg == lab and int(th.argmax(score(w, a))) != lab]
                    if not bad:
                        continue
                    spec = C[bad].mean(0) - m_all
                    spec[~free] = -1e9
                    vals, units = th.topk(spec, per)
                    tot = float(vals.clamp(min=0).sum())
                    if tot <= 1e-9:
                        continue
                    gnorm = neuro_budget * float(w[lab].norm())
                    for v, j in zip(vals.tolist(), units.tolist()):
                        if v > 0:
                            w[lab, j] += gnorm * (v / tot)
                            free[j] = False
                            recruited += 1
            writes_round.append(n_w)
        if readout_idf:
            df = th.zeros(w.shape[1])
            for a, _ in clean_acts:
                df += (a > 0).float()
            g = th.log1p(n_pairs / df.clamp(min=1.0))
            w = w * g.unsqueeze(0)
        cal2 = make_eval_acts(net, cues, g_eval, calib, 0.8, n_pairs)
        temp_after = min(TEMPS, key=lambda t: ece(*eval_acts(w, cal2, t)[1:]))
        hold2 = make_eval_acts(net, cues, g_eval, 200, 0.8, n_pairs)
        after, confs2, corr2 = eval_acts(w, hold2, temp_after)
        e_after = ece(confs2, corr2)
        clean_after = sum(1 for a, tg in clean_acts
                          if int(th.argmax(score(w, a))) == tg) / n_pairs

    clean_inter = clean_after
    if interference_rounds > 0:
        utt2 = make_patterns(n_utt, g_pat)
        ctx2 = make_patterns(N_CTX, g_pat)
        cues2 = make_cues(utt2, ctx2)
        n2 = cues2.shape[0]
        for _ in range(interference_rounds):
            q = int(th.randint(0, n2, (1,), generator=g_noise))
            target = q % N_LAB
            a = net.encode(dropout(cues2[q], 0.5, g_noise))
            an = a / a.norm().clamp(min=1e-8)
            pred = int(th.argmax(score(w, a)))
            if arm == "B_stdp":
                w[target].add_(an * LTP)
            elif arm in ("E_error", "E_nosleep", "E_trace", "E_multi", "E_trace_multi",
                         "E_nov", "E_err") and pred != target:
                w[target].add_(an * LTP)
                w[pred].sub_(an * LTP)
        clean_inter = sum(1 for a, tg in clean_acts
                          if int(th.argmax(score(w, a))) == tg) / n_pairs
        if refresh_rounds > 0:
            for _ in range(refresh_rounds):
                for a, target in clean_acts:
                    if int(th.argmax(score(w, a))) != target:
                        an = a / a.norm().clamp(min=1e-8)
                        w[target].add_(an * LTP)
                        writes += 1
            clean_inter = sum(1 for a, tg in clean_acts
                              if int(th.argmax(score(w, a))) == tg) / n_pairs
        hold3 = make_eval_acts(net, cues, g_eval, 200, 0.8, n_pairs)
        noisy_inter, _, _ = eval_acts(w, hold3, temp_after)
    else:
        noisy_inter = after

    records.append({
        "seed": seed, "arm": arm, "kind": "final", "n_utt": n_utt, "n_pairs": n_pairs,
        "rounds": rounds, "neurons": net.neurons, "synapses": net.synapses,
        "encoder": encoder, "sleep_mask_mode": sleep_mask_mode, "sleep_masks": sleep_masks,
        "gain_norm": gain_norm, "unit_theta": unit_theta, "t_steps": T_STEPS,
        "refresh_rounds": refresh_rounds, "code": code, "gamma": gamma,
        "readout_idf": readout_idf, "neuro": neuro, "neuro_budget": neuro_budget,
        "recruited": recruited, "pruned": pruned,
        "mean_rate_top": round(mean_rate, 4), "temp": best, "temp_after": temp_after,
        "inh_gain": inh_gain, "interference_rounds": interference_rounds,
        "trace_lambda": lam, "nov": use_nov, "err_hist": use_err,
        "pos_scale": round(pos_sum / n_mod, 4) if n_mod else 1.0,
        "neg_scale": round(neg_sum / n_mod, 4) if n_mod else 1.0,
        "trace_mass": round(float(trace.norm()), 4) if trace is not None else 0.0,
        "clean_acc_interference": round(clean_inter, 4),
        "noisy_acc_interference": round(noisy_inter, 4),
        "writes": writes, "writes_round": writes_round, "replay_rounds": replay_rounds,
        "before": round(before, 4), "after": round(after, 4),
        "ece_before": round(e_before, 4), "ece_after": round(e_after, 4),
        "clean_acc_before": round(clean_before, 4), "clean_acc_after": round(clean_after, 4),
    })
    return records


def main() -> None:
    global T_STEPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=2001)
    ap.add_argument("--n-utt-list", default="100")
    ap.add_argument("--rounds-list", default="1000")
    ap.add_argument("--arms", default="A_frozen,B_stdp,E_error")
    ap.add_argument("--replay-rounds", type=int, default=6)
    ap.add_argument("--calib-trials", type=int, default=600)
    ap.add_argument("--inh-gain", type=float, default=INH_GAIN)
    ap.add_argument("--interference-rounds", type=int, default=0)
    ap.add_argument("--encoder", default="expanded", choices=("expanded", "direct"))
    ap.add_argument("--sleep-mask-mode", default="clean", choices=("clean", "noisy"))
    ap.add_argument("--sleep-masks", type=int, default=1)
    ap.add_argument("--gain-norm", action="store_true")
    ap.add_argument("--unit-theta", action="store_true")
    ap.add_argument("--t-steps", type=int, default=T_STEPS)
    ap.add_argument("--refresh-rounds", type=int, default=0)
    ap.add_argument("--code", default="topk", choices=("topk", "rate"))
    ap.add_argument("--code-gamma", type=float, default=1.0)
    ap.add_argument("--readout-idf", action="store_true")
    ap.add_argument("--neurogenesis", type=int, default=0)
    ap.add_argument("--neuro-budget", type=float, default=0.5)
    ap.add_argument("--experiment", default="b3_spiking_skeleton")
    ap.add_argument("--prereg", default="b3_spiking_prereg_2026-11-28")
    ap.add_argument("--out", default="data/b3/spiking/stage1.jsonl")
    args = ap.parse_args()

    th.set_num_threads(2)
    T_STEPS = args.t_steps
    arms = [a for a in args.arms.split(",") if a]
    utts = [int(x) for x in args.n_utt_list.split(",")]
    rounds_list = [int(x) for x in args.rounds_list.split(",")]
    out = Path(args.out)
    log = RunLog(out, meta={
        "experiment": args.experiment,
        "prereg": args.prereg,
        "neurons": D_IN + E_NEU + I_NEU + N_LAB,
        "layers": {"input": D_IN, "exc": E_NEU, "inh": I_NEU, "labels": N_LAB},
        "fan_in": FAN_IN, "fan_ei": FAN_EI, "ticks": T_STEPS, "decay": DECAY,
        "k_wta": K_WTA, "inh_gain": args.inh_gain, "contexts": N_CTX, "labels": N_LAB,
        "n_utt_list": utts, "rounds_list": rounds_list, "arms": arms,
        "replay_rounds": args.replay_rounds, "calib_trials": args.calib_trials,
        "interference_rounds": args.interference_rounds, "encoder": args.encoder,
        "sleep_mask_mode": args.sleep_mask_mode, "sleep_masks": args.sleep_masks,
        "gain_norm": args.gain_norm, "unit_theta": args.unit_theta,
        "t_steps_run": args.t_steps, "refresh_rounds": args.refresh_rounds,
        "code": args.code, "gamma": args.code_gamma, "readout_idf": args.readout_idf,
        "neurogenesis": args.neurogenesis, "neuro_budget": args.neuro_budget,
        "temps": list(TEMPS), "data": norm_path(out),
    })
    for i in range(args.seeds):
        seed = args.first_seed + i
        for n_utt in utts:
            for rounds in rounds_list:
                for arm in arms:
                    for rec in run_arm(seed, arm, rounds, n_utt,
                                       args.replay_rounds, args.calib_trials,
                                       args.inh_gain, args.interference_rounds,
                                       args.encoder, args.sleep_mask_mode,
                                       args.sleep_masks, args.gain_norm,
                                       args.unit_theta, args.refresh_rounds,
                                       args.code, args.code_gamma,
                                       args.readout_idf, args.neurogenesis,
                                       args.neuro_budget):
                        log.write(rec)
    log.close()
    print(f"{args.experiment} | seeds={args.seeds} utt={utts} rounds={rounds_list} arms={arms}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
