"""B0-4: next-symbol prediction on cyclic binary sequences.

Each trial presents a binary sequence tick-by-tick; the network must
predict the next symbol (t -> t+1). Sequence period p sets how far back
the network has to remember (p=1 trivial ... p=4 needs a 4-step memory).

Run:
    python ref/b0/seq_predict.py --seeds 5 --epochs 1500
    python ref/b0/seq_predict.py --seeds 5 --epochs 1500 --no-recur
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import torch as th
from torch import nn


class LIF(nn.Module):
    def __init__(self, decay: float = 0.95, v_th: float = 1.0, alpha: float = 4.0):
        super().__init__()
        self.decay = decay
        self.v_th = v_th
        self.alpha = alpha

    def step(self, cur: th.Tensor, mem: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        mem = self.decay * mem + cur
        soft = th.sigmoid(self.alpha * (mem - self.v_th))
        hard = (mem > self.v_th).to(cur.dtype)
        spike = hard.detach() + soft - soft.detach()
        mem = mem - hard.detach() * self.v_th
        return spike, mem


class SeqNet(nn.Module):
    def __init__(self, in_dim: int = 2, out_dim: int = 2, hidden: int = 64,
                 decay: float = 0.95, rec_gain: float = 1.0, mem_reset: bool = False):
        super().__init__()
        self.mem_reset = mem_reset
        self.fc_in = nn.Linear(in_dim, hidden)
        self.fc_rec = nn.Linear(hidden, hidden)
        self.lif = LIF(decay)
        self.fc_out = nn.Linear(hidden, out_dim)
        for layer in (self.fc_in, self.fc_out):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.fc_rec.weight, gain=rec_gain)
        nn.init.zeros_(self.fc_rec.bias)

    def forward(self, seq: th.Tensor) -> th.Tensor:
        # seq: (L, in_dim) -> logits: (L, out_dim) predicting the next symbol
        mem = th.zeros(1, self.fc_in.out_features)
        last = th.zeros(1, self.fc_rec.out_features)
        logits = []
        for t in range(seq.shape[0]):
            if self.mem_reset:
                mem = th.zeros_like(mem)
            cur = self.fc_in(seq[t:t + 1]) + self.fc_rec(last)
            spike, mem = self.lif.step(cur, mem)
            last = spike
            logits.append(self.fc_out(spike))
        return th.cat(logits, dim=0)


class SeqNetEI(nn.Module):
    """Excitatory-inhibitory recurrent layer (E 75% / I 25%), sign-constrained.

    E->E and E->I weights are kept >= 0, I->E weights <= 0 (projected after
    every optimiser step).  Only E spikes feed the linear readout.
    """

    def __init__(self, in_dim: int = 2, out_dim: int = 2, hidden: int = 64,
                 decay: float = 0.95, rec_gain: float = 0.5, ei_ratio: float = 0.75):
        super().__init__()
        self.n_e = int(round(hidden * ei_ratio))
        self.n_i = hidden - self.n_e
        self.fc_in_e = nn.Linear(in_dim, self.n_e)
        self.fc_in_i = nn.Linear(in_dim, self.n_i)
        self.fc_ee = nn.Linear(self.n_e, self.n_e)
        self.fc_ie = nn.Linear(self.n_e, self.n_i)
        self.fc_ei = nn.Linear(self.n_i, self.n_e)
        self.lif_e = LIF(decay)
        self.lif_i = LIF(decay)
        self.fc_out = nn.Linear(self.n_e, out_dim)
        for layer in (self.fc_in_e, self.fc_in_i, self.fc_out):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.fc_ee.weight, gain=rec_gain)
        nn.init.orthogonal_(self.fc_ie.weight, gain=0.3)
        nn.init.orthogonal_(self.fc_ei.weight, gain=0.6)
        with th.no_grad():
            self.fc_ei.weight.neg_()
        for layer in (self.fc_ee, self.fc_ie, self.fc_ei):
            nn.init.zeros_(layer.bias)

    def project(self) -> None:
        with th.no_grad():
            self.fc_ee.weight.clamp_(min=0)
            self.fc_ie.weight.clamp_(min=0)
            self.fc_ei.weight.clamp_(max=0)

    def forward(self, seq: th.Tensor) -> th.Tensor:
        mem_e = th.zeros(1, self.n_e)
        mem_i = th.zeros(1, self.n_i)
        last_e = th.zeros(1, self.n_e)
        last_i = th.zeros(1, self.n_i)
        logits = []
        for t in range(seq.shape[0]):
            x = seq[t:t + 1]
            cur_e = self.fc_in_e(x) + self.fc_ee(last_e) + self.fc_ei(last_i)
            cur_i = self.fc_in_i(x) + self.fc_ie(last_e)
            spike_e, mem_e = self.lif_e.step(cur_e, mem_e)
            spike_i, mem_i = self.lif_i.step(cur_i, mem_i)
            last_e, last_i = spike_e, spike_i
            logits.append(self.fc_out(spike_e))
        return th.cat(logits, dim=0)

    @th.no_grad()
    def rates(self, seq: th.Tensor) -> tuple[float, float]:
        mem_e = th.zeros(1, self.n_e)
        mem_i = th.zeros(1, self.n_i)
        last_e = th.zeros(1, self.n_e)
        last_i = th.zeros(1, self.n_i)
        acc_e = acc_i = 0.0
        for t in range(seq.shape[0]):
            x = seq[t:t + 1]
            cur_e = self.fc_in_e(x) + self.fc_ee(last_e) + self.fc_ei(last_i)
            cur_i = self.fc_in_i(x) + self.fc_ie(last_e)
            last_e, mem_e = self.lif_e.step(cur_e, mem_e)
            last_i, mem_i = self.lif_i.step(cur_i, mem_i)
            acc_e += float(last_e.mean())
            acc_i += float(last_i.mean())
        return acc_e / seq.shape[0], acc_i / seq.shape[0]


class SeqNetDeep(nn.Module):
    """Two stacked recurrent LIF layers (64 -> 64), readout from layer 2."""

    def __init__(self, in_dim: int = 2, out_dim: int = 2, hidden: int = 64,
                 decay: float = 0.95, rec_gain: float = 0.5):
        super().__init__()
        self.hidden = hidden
        self.fc_in1 = nn.Linear(in_dim, hidden)
        self.fc_rec1 = nn.Linear(hidden, hidden)
        self.fc_in2 = nn.Linear(hidden, hidden)
        self.fc_rec2 = nn.Linear(hidden, hidden)
        self.lif1 = LIF(decay)
        self.lif2 = LIF(decay)
        self.fc_out = nn.Linear(hidden, out_dim)
        for layer in (self.fc_in1, self.fc_in2, self.fc_out):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
        for layer in (self.fc_rec1, self.fc_rec2):
            nn.init.orthogonal_(layer.weight, gain=rec_gain)
            nn.init.zeros_(layer.bias)

    def forward(self, seq: th.Tensor) -> th.Tensor:
        z = th.zeros(1, self.hidden)
        mem1, mem2 = z.clone(), z.clone()
        last1, last2 = z.clone(), z.clone()
        logits = []
        for t in range(seq.shape[0]):
            x = seq[t:t + 1]
            cur1 = self.fc_in1(x) + self.fc_rec1(last1)
            s1, mem1 = self.lif1.step(cur1, mem1)
            cur2 = self.fc_in2(s1) + self.fc_rec2(last2)
            s2, mem2 = self.lif2.step(cur2, mem2)
            last1, last2 = s1, s2
            logits.append(self.fc_out(s2))
        return th.cat(logits, dim=0)

    @th.no_grad()
    def rates(self, seq: th.Tensor) -> tuple[float, float]:
        z = th.zeros(1, self.hidden)
        mem1, mem2 = z.clone(), z.clone()
        last1, last2 = z.clone(), z.clone()
        acc1 = acc2 = 0.0
        for t in range(seq.shape[0]):
            x = seq[t:t + 1]
            cur1 = self.fc_in1(x) + self.fc_rec1(last1)
            last1, mem1 = self.lif1.step(cur1, mem1)
            cur2 = self.fc_in2(last1) + self.fc_rec2(last2)
            last2, mem2 = self.lif2.step(cur2, mem2)
            acc1 += float(last1.mean())
            acc2 += float(last2.mean())
        return acc1 / seq.shape[0], acc2 / seq.shape[0]


class LIFGate(nn.Module):
    """LIF with a per-neuron learnable membrane decay."""

    def __init__(self, hidden: int, decay: float = 0.95, v_th: float = 1.0, alpha: float = 4.0):
        super().__init__()
        self.v_th = v_th
        self.alpha = alpha
        z = math.log(decay / (1.0 - decay))
        self.decay_logit = nn.Parameter(th.full((1, hidden), z))

    def step(self, cur: th.Tensor, mem: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        mem = th.sigmoid(self.decay_logit) * mem + cur
        soft = th.sigmoid(self.alpha * (mem - self.v_th))
        hard = (mem > self.v_th).to(cur.dtype)
        spike = hard.detach() + soft - soft.detach()
        mem = mem - hard.detach() * self.v_th
        return spike, mem


class SeqNetGate(nn.Module):
    """Single recurrent LIF layer with learnable leak and recurrent-gain gates."""

    def __init__(self, in_dim: int = 2, out_dim: int = 2, hidden: int = 64,
                 decay: float = 0.95, rec_gain: float = 0.5, gate_mode: str = "both"):
        super().__init__()
        self.gate_mode = gate_mode
        self.fc_in = nn.Linear(in_dim, hidden)
        self.fc_rec = nn.Linear(hidden, hidden)
        if gate_mode in ("both", "decay"):
            self.lif = LIFGate(hidden, decay)
        else:
            self.lif = LIF(decay)
        if gate_mode in ("both", "gain"):
            self.rec_logit = nn.Parameter(th.zeros(1, hidden))
        else:
            self.register_buffer("rec_logit", th.zeros(1, hidden))
        self.fc_out = nn.Linear(hidden, out_dim)
        for layer in (self.fc_in, self.fc_out):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.fc_rec.weight, gain=rec_gain)
        nn.init.zeros_(self.fc_rec.bias)

    def forward(self, seq: th.Tensor) -> th.Tensor:
        gate = 2.0 * th.sigmoid(self.rec_logit)
        mem = th.zeros(1, self.fc_in.out_features)
        last = th.zeros(1, self.fc_rec.out_features)
        logits = []
        for t in range(seq.shape[0]):
            cur = self.fc_in(seq[t:t + 1]) + gate * self.fc_rec(last)
            last, mem = self.lif.step(cur, mem)
            logits.append(self.fc_out(last))
        return th.cat(logits, dim=0)

    @th.no_grad()
    def stats(self) -> tuple[float, float]:
        if self.gate_mode in ("both", "decay"):
            decay = float(th.sigmoid(self.lif.decay_logit).mean())
        else:
            decay = float(self.lif.decay)
        gain = float((2.0 * th.sigmoid(self.rec_logit)).mean())
        return decay, gain


def _valid_pattern(pat: list[int]) -> bool:
    """Minimal period p and each symbol predicts both values at some offset."""
    p = len(pat)
    for d in range(1, p):
        if p % d == 0 and all(pat[i] == pat[i % d] for i in range(p)):
            return False
    if len(set(pat)) < 2:
        return False
    nxt = {0: set(), 1: set()}
    for i in range(p):
        nxt[pat[i]].add(pat[(i + 1) % p])
    return len(nxt[0]) == 2 and len(nxt[1]) == 2


def make_random_patterns(period: int, count: int) -> list[list[int]]:
    rng = random.Random(20261128 + period)
    out: list[list[int]] = []
    seen = set()
    while len(out) < count:
        pat = [rng.randint(0, 1) for _ in range(period)]
        key = tuple(pat)
        if key not in seen and _valid_pattern(pat):
            seen.add(key)
            out.append(pat)
    return out


def make_sequences(length: int, periods: tuple[int, ...] = (1, 2, 3, 4),
                   multi: int = 0) -> list[tuple[str, int, th.Tensor, th.Tensor]]:
    patterns = {
        1: [[0], [1]],
        2: [[0, 1], [1, 0]],
        3: [[0, 0, 1], [1, 1, 0]],
        4: [[0, 0, 1, 1], [1, 0, 0, 1]],
        5: [[0, 0, 1, 1, 0], [1, 1, 0, 0, 1]],
        6: [[0, 0, 1, 1, 0, 1], [1, 1, 0, 0, 1, 0]],
        7: [[0, 0, 1, 1, 0, 1, 1], [1, 1, 0, 0, 1, 0, 0]],
        8: [[0, 0, 0, 1, 1, 0, 1, 1], [1, 1, 1, 0, 0, 1, 0, 0]],
        9: [[0, 0, 0, 1, 1, 0, 1, 1, 0], [1, 1, 1, 0, 0, 1, 0, 0, 1]],
        10: [[0, 0, 0, 1, 1, 0, 1, 1, 0, 0], [1, 1, 1, 0, 0, 1, 0, 0, 1, 1]],
    }
    data = []
    for p in sorted(periods):
        if multi:
            pats = make_random_patterns(p, multi)
        else:
            pats = patterns.get(p, [])
            if not pats:
                continue
        for pi, pat in enumerate(pats):
            bits = [pat[i % p] for i in range(length + 1)]
            x = th.zeros(length, 2)
            for t in range(length):
                x[t, bits[t]] = 1.0
            y = th.tensor([bits[t + 1] for t in range(length)])
            name = f"m{p}_{pi}" if multi else f"p{p}_{pi}"
            data.append((name, p, x, y))
    return data


def _build_seq(pat: list[int], length: int, offset: int = 0,
               flip: float = 0.0, rng: random.Random | None = None):
    """Rebuild a sequence from its minimal-period pattern (R1.3 perturbations)."""
    p = len(pat)
    bits = [pat[(offset + i) % p] for i in range(length + 1)]
    x = th.zeros(length, 2)
    for t in range(length):
        x[t, bits[t]] = 1.0
    if flip > 0.0 and rng is not None:
        for t in range(length):
            if rng.random() < flip:
                x[t] = 1.0 - x[t]
    y = th.tensor([bits[t + 1] for t in range(length)])
    return x, y


@th.no_grad()
def _acc_warm(net, x: th.Tensor, y: th.Tensor, warm: int) -> float:
    pred = net(x).argmax(dim=1)
    return float((pred[warm:] == y[warm:]).float().mean())


def _noisy(x: th.Tensor, flip: float) -> th.Tensor:
    """Per-tick one-hot swap noise for training augmentation (R1.3b)."""
    if flip <= 0.0:
        return x
    xb = x.clone()
    mask = th.rand(x.shape[0]) < flip
    xb[mask] = 1.0 - xb[mask]
    return xb


@th.no_grad()
def _eprop_one(net, x, y, arch, alpha, v_th, hidden):
    """One sequence of e-prop: forward pass + eligibility traces, no autograd."""
    W_in, b_in = net.fc_in.weight, net.fc_in.bias
    W_rec, b_rec = net.fc_rec.weight, net.fc_rec.bias
    W_out, b_out = net.fc_out.weight, net.fc_out.bias
    gate = arch == "gate"
    if gate:
        d = th.sigmoid(net.lif.decay_logit)
        d_prime = d * (1 - d)
        u = net.rec_logit
        sig = th.sigmoid(u)
        g = 2 * sig
        g_prime = 2 * sig * (1 - sig)
    else:
        d = th.full((1, hidden), float(net.lif.decay))
        g = th.ones(1, hidden)

    dev = W_in.device
    v = th.zeros(1, hidden, device=dev)
    s_prev = th.zeros(1, hidden, device=dev)
    e_in = th.zeros(hidden, W_in.shape[1], device=dev)
    e_b_in = th.zeros(hidden, device=dev)
    e_rec = th.zeros(hidden, hidden, device=dev)
    e_b_rec = th.zeros(hidden, device=dev)
    e_z = th.zeros(hidden, device=dev)
    e_u = th.zeros(hidden, device=dev)
    gW_in = th.zeros_like(W_in)
    gb_in = th.zeros_like(b_in)
    gW_rec = th.zeros_like(W_rec)
    gb_rec = th.zeros_like(b_rec)
    gW_out = th.zeros_like(W_out)
    gb_out = th.zeros_like(b_out)
    gz = th.zeros(hidden, device=dev)
    gu = th.zeros(hidden, device=dev)

    loss = 0.0
    for t in range(x.shape[0]):
        x_t = x[t:t + 1]
        pre = th.matmul(W_rec, s_prev.t()).t() + b_rec
        cur = th.matmul(W_in, x_t.t()).t() + b_in + g * pre
        v_new = d * v + cur
        delta = alpha * (v_new - v_th)
        soft = th.sigmoid(delta)
        hard = (v_new > v_th).to(x.dtype)
        psi = alpha * soft * (1 - soft)
        logits = th.matmul(W_out, hard.t()).t() + b_out
        p = th.softmax(logits, dim=1)
        loss += float(-th.log(p[0, int(y[t])] + 1e-12))
        err = p.clone()
        err[0, int(y[t])] -= 1.0
        gW_out += err.t() @ hard
        gb_out += err.squeeze(0)
        L = (err @ W_out).squeeze(0)

        psi_row = psi.squeeze(0)
        psi_col = psi_row.unsqueeze(1)
        e_in = psi_col * x_t + psi_col * th.matmul(W_rec, e_in)
        e_b_in = psi_row + psi_row * th.matmul(W_rec, e_b_in)
        local_rec = g.squeeze(0).unsqueeze(1) * s_prev
        e_rec = psi_col * local_rec + psi_col * th.matmul(W_rec, e_rec)
        e_b_rec = psi_row * g.squeeze(0) + psi_row * th.matmul(W_rec, e_b_rec)
        if gate:
            local_z = d_prime.squeeze(0) * v.squeeze(0)
            e_z = psi_row * local_z + psi_row * th.matmul(W_rec, e_z)
            local_u = g_prime.squeeze(0) * pre.squeeze(0)
            e_u = psi_row * local_u + psi_row * th.matmul(W_rec, e_u)
        gW_in += L.unsqueeze(1) * e_in
        gb_in += L * e_b_in
        gW_rec += L.unsqueeze(1) * e_rec
        gb_rec += L * e_b_rec
        if gate:
            gz += L * e_z
            gu += L * e_u
        v = v_new - hard * v_th
        s_prev = hard

    grads = [gW_in, gb_in, gW_rec, gb_rec, gW_out, gb_out]
    if gate:
        grads += [gz, gu]
    return loss, grads


def train_eprop(net, data, epochs, lr, clip, arch):
    if arch == "gate":
        trainable = [net.fc_in.weight, net.fc_in.bias, net.fc_rec.weight, net.fc_rec.bias,
                     net.fc_out.weight, net.fc_out.bias, net.lif.decay_logit, net.rec_logit]
        alpha, v_th = net.lif.alpha, net.lif.v_th
    else:
        trainable = [net.fc_in.weight, net.fc_in.bias, net.fc_rec.weight, net.fc_rec.bias,
                     net.fc_out.weight, net.fc_out.bias]
        alpha, v_th = net.lif.alpha, net.lif.v_th
    hidden = net.fc_in.out_features
    opt = th.optim.Adam(trainable, lr=lr)
    last_loss = 0.0
    for _ in range(epochs):
        grads = [th.zeros_like(p) for p in trainable]
        epoch_loss = 0.0
        for _, _, x, y in data:
            loss, g = _eprop_one(net, x, y, arch, alpha, v_th, hidden)
            epoch_loss += loss / len(data)
            for i in range(len(grads)):
                grads[i] += g[i] / len(data)
        opt.zero_grad()
        for p, gr in zip(trainable, grads):
            p.grad = gr
        th.nn.utils.clip_grad_norm_(trainable, clip)
        opt.step()
        last_loss = epoch_loss
    return last_loss


def run(seed: int, epochs: int, lr: float, hidden: int, decay: float,
        clip: float, rec_gain: float, no_recur: bool, length: int, warm: int,
        mem_reset: bool = False, periods: tuple[int, ...] = (1, 2, 3, 4),
        arch: str = "plain", gate_mode: str = "both", multi: int = 0,
        rule: str = "bptt", robust: dict | None = None,
        rob_out: list | None = None, train_noise: float = 0.0) -> list[dict]:
    if arch != "plain" and (no_recur or mem_reset):
        raise ValueError(f"--arch {arch} does not support --no-recur / --mem-reset")
    if rule == "eprop" and arch not in ("plain", "gate"):
        raise ValueError("--rule eprop supports only --arch plain or gate")
    if rule == "eprop" and no_recur:
        raise ValueError("--rule eprop does not support --no-recur")
    th.manual_seed(seed)
    data = make_sequences(length, periods, multi)
    if arch == "ei":
        net = SeqNetEI(hidden=hidden, decay=decay, rec_gain=rec_gain)
    elif arch == "deep":
        net = SeqNetDeep(hidden=hidden, decay=decay, rec_gain=rec_gain)
    elif arch == "gate":
        net = SeqNetGate(hidden=hidden, decay=decay, rec_gain=rec_gain, gate_mode=gate_mode)
    else:
        net = SeqNet(hidden=hidden, decay=decay, rec_gain=rec_gain, mem_reset=mem_reset)
    if no_recur:
        with th.no_grad():
            net.fc_rec.weight.zero_()
            net.fc_rec.bias.zero_()
        net.fc_rec.weight.requires_grad_(False)
        net.fc_rec.bias.requires_grad_(False)
    if rule == "eprop":
        last_loss = train_eprop(net, data, epochs, lr, clip, arch)
    else:
        params = [p for p in net.parameters() if p.requires_grad]
        opt = th.optim.Adam(params, lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        last_loss = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            loss = 0.0
            for _, _, x, y in data:
                xb = _noisy(x, train_noise) if train_noise > 0.0 else x
                loss = loss + loss_fn(net(xb), y) / len(data)
            loss.backward()
            th.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            if arch == "ei":
                net.project()
            last_loss = float(loss.item())

    rows = []
    diag = []
    with th.no_grad():
        for name, p, x, y in data:
            if arch == "ei":
                rate_e, rate_i = net.rates(x)
                print(f"  [ei] seed {seed} {name}: rate_e={rate_e:.3f} rate_i={rate_i:.3f}")
            elif arch == "deep":
                diag.append(net.rates(x))
            pred = net(x).argmax(dim=1)
            correct = (pred == y)
            acc_all = float(correct.float().mean())
            acc_warm = float(correct[warm:].float().mean())
            rows.append({
                "seq": name,
                "period": p,
                "seed": seed,
                "acc_all": round(acc_all, 4),
                "acc_warm": round(acc_warm, 4),
                "solved": int(acc_warm == 1.0),
                "loss": round(last_loss, 4),
                "no_recur": int(no_recur),
                "arch": arch,
                "pred": "".join(str(int(a)) for a in pred),
                "tgt": "".join(str(int(a)) for a in y),
            })
            if robust and rob_out is not None:
                pat = [int(x[t].argmax()) for t in range(p)]
                clean_re = _acc_warm(net, *_build_seq(pat, length, 0), warm)
                base = {"seq": name, "period": p, "seed": seed,
                        "clean_warm": round(clean_re, 4),
                        "off0_ok": int(abs(clean_re - acc_warm) < 1e-9)}
                for q in robust.get("noise", []):
                    vals = []
                    for rep in range(robust.get("reps", 5)):
                        rng = random.Random(90000 + seed * 131
                                            + int(round(q * 10000)) + rep)
                        xq, yq = _build_seq(pat, length, 0, q, rng)
                        vals.append(_acc_warm(net, xq, yq, warm))
                    rob_out.append({**base, "perturb": "noise", "level": q,
                                    "acc_warm": round(sum(vals) / len(vals), 4)})
                for L in robust.get("lengths", []):
                    w = min(warm, max(1, L // 3))
                    xl, yl = _build_seq(pat, L, 0)
                    rob_out.append({**base, "perturb": "length", "level": L,
                                    "acc_warm": round(_acc_warm(net, xl, yl, w), 4)})
                if robust.get("offsets"):
                    vals = []
                    for off in range(p):
                        xo, yo = _build_seq(pat, length, off)
                        vals.append(_acc_warm(net, xo, yo, warm))
                    rob_out.append({**base, "perturb": "offset", "level": "all",
                                    "acc_warm": round(sum(vals) / len(vals), 4)})
    if arch == "deep":
        r1 = sum(v[0] for v in diag) / len(diag)
        r2 = sum(v[1] for v in diag) / len(diag)
        print(f"  [deep] seed {seed}: rate_l1={r1:.3f} rate_l2={r2:.3f}")
    elif arch == "gate":
        decay, gain = net.stats()
        print(f"  [gate] seed {seed}: decay_mean={decay:.3f} gain_mean={gain:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--decay", type=float, default=0.95)
    ap.add_argument("--length", type=int, default=24)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--clip", type=float, default=0.25)
    ap.add_argument("--rec-gain", type=float, default=0.5)
    ap.add_argument("--no-recur", action="store_true")
    ap.add_argument("--mem-reset", action="store_true")
    ap.add_argument("--arch", choices=("plain", "ei", "deep", "gate"), default="plain")
    ap.add_argument("--gate-mode", choices=("both", "decay", "gain"), default="both")
    ap.add_argument("--multi-patterns", type=int, default=0,
                    help="if >0, use this many random patterns per period")
    ap.add_argument("--rule", choices=("bptt", "eprop"), default="bptt")
    ap.add_argument("--periods", default="1,2,3,4")
    ap.add_argument("--robust-noise", default="",
                    help="R1.3: comma input-flip rates, e.g. 0.05,0.10")
    ap.add_argument("--robust-lengths", default="",
                    help="R1.3: comma eval lengths, e.g. 16,32")
    ap.add_argument("--robust-offsets", action="store_true",
                    help="R1.3: enumerate all start-phase offsets")
    ap.add_argument("--robust-reps", type=int, default=5)
    ap.add_argument("--train-noise", type=float, default=0.0,
                    help="R1.3b: per-tick input swap rate during training")
    ap.add_argument("--out-robust", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--first-seed", type=int, default=303,
                    help="S3 主判定用 401；默认 303 保持 B0 历史口径")
    args = ap.parse_args()

    th.set_num_threads(2)
    robust = None
    if args.robust_noise or args.robust_lengths or args.robust_offsets:
        robust = {
            "noise": [float(v) for v in args.robust_noise.split(",") if v],
            "lengths": [int(v) for v in args.robust_lengths.split(",") if v],
            "offsets": args.robust_offsets,
            "reps": args.robust_reps,
        }
    rows, rob_rows = [], []
    for i in range(args.seeds):
        periods = tuple(int(x) for x in args.periods.split(","))
        rows.extend(run(args.first_seed + i, args.epochs, args.lr, args.hidden, args.decay,
                        args.clip, args.rec_gain, args.no_recur, args.length, args.warm,
                        args.mem_reset, periods, args.arch, args.gate_mode,
                        args.multi_patterns, args.rule, robust, rob_rows,
                        args.train_noise))

    tag = "norecur" if args.no_recur else "recur"
    if args.arch != "plain":
        tag = f"{args.arch}_{tag}"
    if args.arch == "gate" and args.gate_mode != "both":
        tag = f"gate_{args.gate_mode}_{'norecur' if args.no_recur else 'recur'}"
    if args.multi_patterns:
        tag = f"multi{args.multi_patterns}_{tag}"
    if args.rule != "bptt":
        tag = f"{args.rule}_{tag}"
    if robust:
        tag = f"{tag}_robust"
    if args.train_noise > 0.0:
        tag = f"{tag}_tn{args.train_noise:g}"
    out = Path(args.out or f"data/b0/seq_predict_{tag}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".jsonl":
        meta = {
            "kind": "meta",
            "schema": "s2.seq.v1",
            "arch": args.arch,
            "rule": args.rule,
            "gate_mode": args.gate_mode,
            "hidden": args.hidden,
            "decay": args.decay,
            "rec_gain": args.rec_gain,
            "lr": args.lr,
            "clip": args.clip,
            "epochs": args.epochs,
            "length": args.length,
            "warm": args.warm,
            "multi_patterns": args.multi_patterns,
            "periods": periods,
            "seeds": list(range(303, 303 + args.seeds)),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": th.__version__,
            "python": sys.version.split()[0],
        }
        with out.open("w", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    if robust and rob_rows:
        rpath = Path(args.out_robust or str(out).replace(".csv", "_perturb.csv"))
        rpath.parent.mkdir(parents=True, exist_ok=True)
        if rpath.suffix == ".jsonl":
            rmeta = {
                "kind": "meta",
                "schema": "s3.robust.v1",
                "hidden": args.hidden,
                "epochs": args.epochs,
                "length": args.length,
                "warm": args.warm,
                "periods": periods,
                "train_noise": args.train_noise,
                "robust_noise": robust["noise"],
                "robust_lengths": robust["lengths"],
                "robust_offsets": robust["offsets"],
                "robust_reps": robust["reps"],
                "seeds": list(range(args.first_seed, args.first_seed + args.seeds)),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "torch": th.__version__,
                "python": sys.version.split()[0],
            }
            with rpath.open("w", encoding="utf-8") as f:
                f.write(json.dumps(rmeta, ensure_ascii=False) + "\n")
                for r in rob_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        else:
            with rpath.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rob_rows[0].keys()))
                w.writeheader()
                w.writerows(rob_rows)
        print(f"wrote {rpath}")

    print(f"sequence prediction | arch={args.arch} rule={args.rule} arm={tag} "
          f"seeds={args.seeds} epochs={args.epochs} L={args.length}")
    for p in sorted({r["period"] for r in rows}):
        rp = [r for r in rows if r["period"] == p]
        mean_all = sum(r["acc_all"] for r in rp) / len(rp)
        mean_warm = sum(r["acc_warm"] for r in rp) / len(rp)
        solved = sum(r["solved"] for r in rp)
        print(f"  p={p}: acc_all {mean_all:.3f} | acc_warm {mean_warm:.3f} | "
              f"solved {solved}/{len(rp)} | loss {rp[0]['loss']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
