"""B0-3: multi-timescale delayed XOR.

Hidden layer of 96 recurrent LIF neurons split into 3 groups with
decay 0.8 / 0.95 / 0.99. Control: same width with a single decay.

Run:
    python ref/b0/xor_multitau.py --mode multi --delays 20,40,80 --seeds 3
    python ref/b0/xor_multitau.py --mode single --delays 20,40,80 --seeds 3
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch as th
from torch import nn


class LIFVec(nn.Module):
    """LIF with a per-neuron decay vector (shape (1, H))."""

    def __init__(self, decay: th.Tensor, v_th: float = 1.0, alpha: float = 4.0):
        super().__init__()
        self.register_buffer("decay", decay)
        self.v_th = v_th
        self.alpha = alpha

    def step(self, current: th.Tensor, mem: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        mem = self.decay * mem + current
        soft = th.sigmoid(self.alpha * (mem - self.v_th))
        hard = (mem > self.v_th).to(current.dtype)
        spike = hard.detach() + soft - soft.detach()
        mem = mem - hard.detach() * self.v_th
        return spike, mem


class MultiTauRSNN(nn.Module):
    def __init__(self, in_dim: int = 2, out_dim: int = 2, group: int = 32,
                 decays: tuple[float, ...] = (0.8, 0.95, 0.99),
                 cue_ticks: int = 5, delay: int = 20, read_ticks: int = 10,
                 bg: float = 0.0, rec_gain: float = 1.0):
        super().__init__()
        self.cue_ticks, self.read_ticks, self.delay = cue_ticks, read_ticks, delay
        self.bg = bg
        self.total = cue_ticks + delay
        hidden = group * len(decays)
        self.group = group
        self.n_groups = len(decays)
        self.fc_in = nn.Linear(in_dim, hidden)
        self.fc_rec = nn.Linear(hidden, hidden)
        decay_vec = th.tensor([d for d in decays for _ in range(group)], dtype=th.float32).unsqueeze(0)
        self.lif = LIFVec(decay_vec)
        self.fc_out = nn.Linear(hidden, out_dim)
        self.out_lif = LIFVec(th.full((1, out_dim), 0.9))
        for layer in (self.fc_in, self.fc_rec, self.fc_out):
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.fc_rec.weight, gain=rec_gain)

    def forward(self, cue: th.Tensor) -> tuple[th.Tensor, list[float]]:
        b = cue.shape[0]
        h = self.fc_in.out_features
        mem = th.zeros(b, h)
        out_mem = th.zeros(b, self.fc_out.out_features)
        last = th.zeros(b, h)
        read: list[th.Tensor] = []
        group_rate = [0.0] * self.n_groups
        for t in range(self.total):
            x = cue if t < self.cue_ticks else th.zeros_like(cue)
            cur = self.fc_in(x) + self.fc_rec(last)
            if t >= self.cue_ticks and self.bg > 0.0:
                cur = cur + self.bg
            spike, mem = self.lif.step(cur, mem)
            last = spike
            if t < self.cue_ticks:
                for g in range(self.n_groups):
                    sl = slice(g * self.group, (g + 1) * self.group)
                    group_rate[g] += float(spike.detach()[:, sl].mean()) / self.cue_ticks
            if t >= self.total - self.read_ticks:
                s_out, out_mem = self.out_lif.step(self.fc_out(spike), out_mem)
                read.append(s_out)
        rates = th.stack(read, dim=0).mean(dim=0)
        return rates, group_rate


def run(seed: int, delay: int, epochs: int, lr: float, mode: str, bg: float = 0.0,
        curriculum: bool = False, clip: float = 1.0, rec_gain: float = 1.0) -> dict:
    th.manual_seed(seed)
    cue = th.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = th.tensor([0, 1, 1, 0])
    decays = (0.8, 0.95, 0.99) if mode == "multi" else (0.95, 0.95, 0.95)
    net = MultiTauRSNN(decays=decays, delay=delay, bg=bg, rec_gain=rec_gain)
    opt = th.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    def step() -> float:
        opt.zero_grad()
        rates, _ = net(cue)
        loss = loss_fn(rates * 20.0, y)
        loss.backward()
        th.nn.utils.clip_grad_norm_(net.parameters(), clip)
        opt.step()
        return float(loss.item())

    last_loss = 0.0
    if curriculum:
        stages = [d for d in (5, 10, 20, 30, 40, 60, 80) if d < delay] + [delay]
        per_stage = max(1, epochs // len(stages))
        for stage_d in stages:
            net.delay = stage_d
            net.total = net.cue_ticks + stage_d
            for _ in range(per_stage):
                last_loss = step()
    else:
        for _ in range(epochs):
            last_loss = step()

    with th.no_grad():
        rates, group_rate = net(cue)
        pred = rates.argmax(dim=1)
        acc = float((pred == y).float().mean())
    return {
        "mode": mode,
        "seed": seed,
        "delay": delay,
        "acc": acc,
        "pred": "".join(str(int(p)) for p in pred),
        "loss": round(last_loss, 4),
        "rate_08": round(group_rate[0], 4),
        "rate_095": round(group_rate[1], 4),
        "rate_099": round(group_rate[2], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["multi", "single"], default="multi")
    ap.add_argument("--delays", default="20,40,80")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--bg", type=float, default=0.0)
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--rec-gain", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    th.set_num_threads(2)
    rows = []
    for d in [int(x) for x in args.delays.split(",")]:
        for i in range(args.seeds):
            rows.append(run(303 + i, d, args.epochs, args.lr, args.mode, args.bg,
                            args.curriculum, args.clip, args.rec_gain))

    out = Path(args.out or f"data/b0/xor_multitau_{args.mode}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"delayed XOR | mode={args.mode} seeds={args.seeds} epochs={args.epochs}")
    for r in rows:
        print(f"  D={r['delay']:>2} seed {r['seed']}: acc={r['acc']:.2f} pred={r['pred']} loss={r['loss']} "
              f"rates={r['rate_08']}/{r['rate_095']}/{r['rate_099']}")
    for d in sorted({r["delay"] for r in rows}):
        accs = [r["acc"] for r in rows if r["delay"] == d]
        print(f"  D={d}: mean acc {sum(accs) / len(accs):.3f} | solved {sum(a == 1.0 for a in accs)}/{len(accs)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()