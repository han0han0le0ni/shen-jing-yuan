"""B0-2: delayed XOR with a small recurrent LIF network.

Cue (2 bits) is shown for `cue_ticks`; then input is silent for `delay` ticks;
the network must output XOR(cue) at the end. Readout = mean spikes over the
last `read_ticks` ticks. Trained with BPTT + surrogate gradients.

Run:
    python ref/b0/xor_delayed.py --delays 5,10,20 --seeds 3 --epochs 800
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch as th
from torch import nn


class LIF(nn.Module):
    def __init__(self, decay: float = 0.5, v_th: float = 1.0, alpha: float = 4.0):
        super().__init__()
        self.decay, self.v_th, self.alpha = decay, v_th, alpha
    def step(self, current: th.Tensor, mem: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        mem = self.decay * mem + current
        soft = th.sigmoid(self.alpha * (mem - self.v_th))
        hard = (mem > self.v_th).to(current.dtype)
        spike = hard.detach() + soft - soft.detach()
        mem = mem - hard.detach() * self.v_th
        return spike, mem


class RSNN(nn.Module):
    def __init__(self, in_dim: int = 2, hidden: int = 64, out_dim: int = 2,
                 cue_ticks: int = 5, delay: int = 10, read_ticks: int = 10, decay: float = 0.5):
        super().__init__()
        self.cue_ticks, self.delay, self.read_ticks = cue_ticks, delay, read_ticks
        self.total = cue_ticks + delay
        self.fc_in = nn.Linear(in_dim, hidden)
        self.fc_rec = nn.Linear(hidden, hidden)
        self.lif = LIF(decay=decay)
        self.fc_out = nn.Linear(hidden, out_dim)
        for layer in (self.fc_in, self.fc_rec, self.fc_out):
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

    def forward(self, cue: th.Tensor) -> tuple[th.Tensor, dict[str, float]]:
        b = cue.shape[0]
        mem = th.zeros(b, self.fc_rec.in_features)
        out_mem = th.zeros(b, self.fc_out.out_features)
        read: list[th.Tensor] = []
        rate_acc = 0.0
        for t in range(self.total):
            x = cue if t < self.cue_ticks else th.zeros_like(cue)
            cur = self.fc_in(x) + self.fc_rec(self._last_spike)
            spike, mem = self.lif.step(cur, mem)
            self._last_spike = spike
            rate_acc += float(spike.detach().mean())
            if t >= self.total - self.read_ticks:
                cur_out = self.fc_out(spike)
                s_out, out_mem = self.lif.step(cur_out, out_mem)
                read.append(s_out)
        rates = th.stack(read, dim=0).mean(dim=0) if read else th.zeros(b, self.fc_out.out_features)
        return rates, {"hidden_rate": rate_acc / self.total}

    _last_spike: th.Tensor


def make_delayed_xor(delay: int, cue_ticks: int, read_ticks: int) -> tuple[th.Tensor, th.Tensor]:
    cue = th.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = th.tensor([0, 1, 1, 0])
    return cue, y


def run(seed: int, delay: int, epochs: int, lr: float, hidden: int, decay: float = 0.5) -> dict:
    th.manual_seed(seed)
    cue, y = make_delayed_xor(delay, 5, 10)
    net = RSNN(hidden=hidden, delay=delay, decay=decay)
    opt = th.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    net._last_spike = th.zeros(cue.shape[0], hidden)
    last_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad()
        net._last_spike = th.zeros(cue.shape[0], hidden)
        rates, stats = net(cue)
        loss = loss_fn(rates * 20.0, y)
        loss.backward()
        th.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

    with th.no_grad():
        net._last_spike = th.zeros(cue.shape[0], hidden)
        rates, stats = net(cue)
        pred = rates.argmax(dim=1)
        acc = float((pred == y).float().mean())
    return {
        "seed": seed,
        "delay": delay,
        "acc": acc,
        "pred": "".join(str(int(p)) for p in pred),
        "hidden_rate": round(stats["hidden_rate"], 4),
        "loss": round(last_loss, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delays", default="5,10,20")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--decay", type=float, default=0.5)
    ap.add_argument("--out", default="data/b0/xor_delayed.csv")
    args = ap.parse_args()

    th.set_num_threads(2)
    rows = []
    for d in [int(x) for x in args.delays.split(",")]:
        for i in range(args.seeds):
            rows.append(run(303 + i, d, args.epochs, args.lr, args.hidden, args.decay))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"delayed XOR | seeds={args.seeds} epochs={args.epochs} hidden={args.hidden}")
    for r in rows:
        print(f"  D={r['delay']:>2} seed {r['seed']}: acc={r['acc']:.2f} pred={r['pred']} "
              f"loss={r['loss']} rate={r['hidden_rate']}")
    for d in sorted({r["delay"] for r in rows}):
        accs = [r["acc"] for r in rows if r["delay"] == d]
        print(f"  D={d}: mean acc {sum(accs) / len(accs):.3f} | solved {sum(a == 1.0 for a in accs)}/{len(accs)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()