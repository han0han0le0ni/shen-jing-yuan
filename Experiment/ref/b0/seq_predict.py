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


def make_sequences(length: int, periods: tuple[int, ...] = (1, 2, 3, 4)) -> list[tuple[str, int, th.Tensor, th.Tensor]]:
    patterns = {
        1: [[0], [1]],
        2: [[0, 1], [1, 0]],
        3: [[0, 0, 1], [1, 1, 0]],
        4: [[0, 0, 1, 1], [1, 0, 0, 1]],
        5: [[0, 0, 1, 1, 0], [1, 1, 0, 0, 1]],
        6: [[0, 0, 1, 1, 0, 1], [1, 1, 0, 0, 1, 0]],
    }
    data = []
    for p, pats in patterns.items():
        if p not in periods:
            continue
        for pi, pat in enumerate(pats):
            bits = [pat[i % p] for i in range(length + 1)]
            x = th.zeros(length, 2)
            for t in range(length):
                x[t, bits[t]] = 1.0
            y = th.tensor([bits[t + 1] for t in range(length)])
            data.append((f"p{p}_{pi}", p, x, y))
    return data


def run(seed: int, epochs: int, lr: float, hidden: int, decay: float,
        clip: float, rec_gain: float, no_recur: bool, length: int, warm: int,
        mem_reset: bool = False, periods: tuple[int, ...] = (1, 2, 3, 4),
        arch: str = "plain") -> list[dict]:
    if arch == "ei" and (no_recur or mem_reset):
        raise ValueError("--arch ei does not support --no-recur / --mem-reset")
    th.manual_seed(seed)
    data = make_sequences(length, periods)
    if arch == "ei":
        net = SeqNetEI(hidden=hidden, decay=decay, rec_gain=rec_gain)
    else:
        net = SeqNet(hidden=hidden, decay=decay, rec_gain=rec_gain, mem_reset=mem_reset)
    if no_recur:
        with th.no_grad():
            net.fc_rec.weight.zero_()
            net.fc_rec.bias.zero_()
        net.fc_rec.weight.requires_grad_(False)
        net.fc_rec.bias.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = th.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    last_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad()
        loss = 0.0
        for _, _, x, y in data:
            loss = loss + loss_fn(net(x), y) / len(data)
        loss.backward()
        th.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        if arch == "ei":
            net.project()
        last_loss = float(loss.item())

    rows = []
    with th.no_grad():
        for name, p, x, y in data:
            if arch == "ei":
                rate_e, rate_i = net.rates(x)
                print(f"  [ei] seed {seed} {name}: rate_e={rate_e:.3f} rate_i={rate_i:.3f}")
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
    ap.add_argument("--arch", choices=("plain", "ei"), default="plain")
    ap.add_argument("--periods", default="1,2,3,4")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    th.set_num_threads(2)
    rows = []
    for i in range(args.seeds):
        periods = tuple(int(x) for x in args.periods.split(","))
        rows.extend(run(303 + i, args.epochs, args.lr, args.hidden, args.decay,
                        args.clip, args.rec_gain, args.no_recur, args.length, args.warm,
                        args.mem_reset, periods, args.arch))

    tag = "norecur" if args.no_recur else "recur"
    if args.arch != "plain":
        tag = f"{args.arch}_{tag}"
    out = Path(args.out or f"data/b0/seq_predict_{tag}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"sequence prediction | arch={args.arch} arm={tag} seeds={args.seeds} "
          f"epochs={args.epochs} L={args.length}")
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
