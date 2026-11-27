"""B0-1: learn XOR with a two-layer LIF network (surrogate gradient).

Minimal standalone harness: 2 input channels held for T ticks -> 32 LIF ->
2 LIF readout -> class probabilities from mean spike counts. Trained with
cross-entropy on the 4 XOR patterns, full batch, Adam.

Run:
    python ref/b0/xor_lif.py --seeds 5 --epochs 600
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch as th
from torch import nn


class LIF(nn.Module):
    """One LIF layer over T steps (subtract reset, sigmoid surrogate)."""

    def __init__(self, decay: float = 0.5, v_th: float = 1.0, alpha: float = 4.0):
        super().__init__()
        self.decay = decay
        self.v_th = v_th
        self.alpha = alpha

    def forward(self, x: th.Tensor) -> th.Tensor:
        mem = th.zeros_like(x[0])
        out = []
        for t in range(x.shape[0]):
            mem = self.decay * mem + x[t]
            soft = th.sigmoid(self.alpha * (mem - self.v_th))
            hard = (mem > self.v_th).to(x.dtype)
            out.append(hard.detach() + soft - soft.detach())
            mem = mem - hard.detach() * self.v_th
        return th.stack(out, dim=0)


class LIFNet(nn.Module):
    def __init__(self, in_dim: int = 2, hidden: int = 32, out_dim: int = 2, steps: int = 20):
        super().__init__()
        self.steps = steps
        self.fc1 = nn.Linear(in_dim, hidden)
        self.lif1 = LIF()
        self.fc2 = nn.Linear(hidden, out_dim)
        self.lif2 = LIF()
        for layer in (self.fc1, self.fc2):
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

    def forward(self, feats: th.Tensor) -> tuple[th.Tensor, dict[str, float]]:
        x = feats.unsqueeze(0).repeat(self.steps, 1, 1)
        s1 = self.lif1(self.fc1(x))
        s2 = self.lif2(self.fc2(s1))
        rates = s2.mean(dim=0)
        return rates, {"rate1": float(s1.detach().mean()), "rate2": float(s2.detach().mean())}


def make_xor() -> tuple[th.Tensor, th.Tensor]:
    x = th.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = th.tensor([0, 1, 1, 0])
    return x, y


def run_seed(seed: int, epochs: int, lr: float, steps: int) -> dict:
    th.manual_seed(seed)
    x, y = make_xor()
    net = LIFNet(steps=steps)
    opt = th.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    curve: list[float] = []
    for ep in range(epochs):
        opt.zero_grad()
        rates, stats = net(x)
        loss = loss_fn(rates * 20.0, y)
        loss.backward()
        opt.step()
        if (ep + 1) % max(1, epochs // 10) == 0:
            acc = float((rates.argmax(dim=1) == y).float().mean())
            curve.append(acc)

    with th.no_grad():
        rates, stats = net(x)
        pred = rates.argmax(dim=1)
        acc = float((pred == y).float().mean())
    return {
        "seed": seed,
        "acc": acc,
        "pred": "".join(str(int(p)) for p in pred),
        "rate1": round(stats["rate1"], 4),
        "rate2": round(stats["rate2"], 4),
        "final_loss": round(float(loss.item()), 4),
        "curve": ",".join(f"{a:.2f}" for a in curve),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", default="data/b0/xor_lif.csv")
    args = ap.parse_args()

    th.set_num_threads(2)
    rows = [run_seed(303 + i, args.epochs, args.lr, args.steps) for i in range(args.seeds)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    accs = [r["acc"] for r in rows]
    print(f"XOR LIF | seeds={args.seeds} epochs={args.epochs} lr={args.lr} T={args.steps}")
    for r in rows:
        print(f"  seed {r['seed']}: acc={r['acc']:.2f} pred={r['pred']} loss={r['final_loss']} rates={r['rate1']}/{r['rate2']}")
    print(f"mean acc = {sum(accs) / len(accs):.3f} | solved {sum(a == 1.0 for a in accs)}/{len(accs)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()