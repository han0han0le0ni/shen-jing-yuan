"""R2.3: primitive-chain legality via hetero-associative memory (T7 minimal test).

10 primitives are directed edges over 6 abstract states. Each primitive gets a
random k-hot signature; legal successors are stored as a *mixture* (mean of
successor signatures), not a single hand-picked successor. Chains are generated
by decoding argmax overlap from the retrieved mixture and checked against the
independently derived pre/post rule.

Run:
    python ref/b3/primitive_chain.py --seeds 5 --chains 200
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import torch as th

END = 6
# (pre, post); states 1..5 and END
EDGES: list[tuple[int, int]] = [
    (1, 2), (2, 3), (3, 4), (4, 5), (5, END),
    (1, 3), (2, 4), (3, 5), (1, END), (2, END),
]


def make_edges(n_prim: int, graph_seed: int = 0) -> tuple[list[tuple[int, int]], int]:
    """Procedural table for the capacity curve: S = max(2, round(P/3)) states.

    A ring s->s+1 (and S->END) guarantees every state has an outgoing primitive,
    then unique random edges fill up to P. graph_seed=0 keeps the original
    R2.3/R2.5 instance; S1 uses graph_seed=20261129 for a fresh instance.
    """
    if n_prim == 10:
        return EDGES, END
    states = max(2, round(n_prim / 3))
    end = states + 1
    base = 20261128 if graph_seed == 0 else graph_seed
    rng = random.Random(base + n_prim)
    edges = [(s, s + 1) for s in range(1, states)]
    edges.append((states, end))
    seen = set(edges)
    while len(edges) < n_prim:
        pre = rng.randint(1, states)
        post = rng.choice(list(range(1, states + 1)) + [end])
        if post == pre or (pre, post) in seen:
            continue
        seen.add((pre, post))
        edges.append((pre, post))
    return edges, end


def successors(edges: list[tuple[int, int]]) -> list[list[int]]:
    return [[q for q, e in enumerate(edges) if e[0] == edges[p][1]] for p in range(len(edges))]


def make_patterns(n: int, dim: int, k: int, gen: th.Generator) -> th.Tensor:
    pats = th.zeros(n, dim)
    seen: set[tuple[int, ...]] = set()
    for i in range(n):
        while True:
            idx = th.randperm(dim, generator=gen)[:k]
            key = tuple(sorted(int(x) for x in idx))
            if key not in seen:
                seen.add(key)
                break
        pats[i, idx] = 1.0
    return pats


def build_hetero(pats: th.Tensor, succ: list[list[int]], k: int) -> th.Tensor:
    dim = pats.shape[1]
    w = th.zeros(dim, dim)
    for p, ss in enumerate(succ):
        if not ss:
            continue
        mix = pats[ss].mean(dim=0)
        w += th.outer(mix, pats[p]) / k
    return w


@th.no_grad()
def decode(w: th.Tensor, pats: th.Tensor, cur: int, bias: th.Tensor | None = None) -> int:
    h = w @ pats[cur]
    score = (pats @ h) / pats.shape[1]
    if bias is not None:
        score = score + bias
    return int(th.argmax(score))


def goal_bias(edges: list[tuple[int, int]], end: int, lam_d: float) -> th.Tensor:
    """Bias decoded primitives toward the successor whose post-state is closer to END."""
    states = sorted({e[0] for e in edges} | {e[1] for e in edges})
    dist: dict[int, int | None] = {s: None for s in states}
    dist[end] = 0
    changed = True
    while changed:
        changed = False
        for pre, post in edges:
            if dist[post] is not None and (dist[pre] is None or dist[pre] > dist[post] + 1):
                dist[pre] = dist[post] + 1
                changed = True
    d_max = max([d for d in dist.values() if d is not None] + [1])
    norm = {s: (d if d is not None else d_max + 1) / (d_max + 1) for s, d in dist.items()}
    return -lam_d * th.tensor([norm[e[1]] for e in edges])


def run(seed: int, chains: int, dim: int, k: int, n_prim: int = 10,
        buffer: str = "none", lam_d: float = 0.1, lam_v: float = 0.5,
        graph_seed: int = 0) -> list[dict]:
    gen = th.Generator().manual_seed(seed)
    py_rng = random.Random(seed)
    edges, end = make_edges(n_prim, graph_seed)
    succ = successors(edges)
    pats = make_patterns(len(edges), dim, k, gen)
    w = build_hetero(pats, succ, k)
    horizon = 5 if n_prim == 10 else len(edges) // 3 + 1
    gbias = goal_bias(edges, end, lam_d) if buffer in ("goal", "both") else None

    rows = []
    for c in range(chains):
        cur = py_rng.randrange(len(edges))
        visited = [cur]
        seen = {cur}
        legal_steps = 0
        total_steps = 0
        looped = 0
        terminated = 0
        for _ in range(horizon):
            if edges[cur][1] == end:
                terminated = 1
                break
            bias = gbias
            if buffer in ("visited", "both"):
                vmask = th.zeros(len(edges))
                for q in seen:
                    vmask[q] = -lam_v
                bias = vmask if bias is None else bias + vmask
            nxt = decode(w, pats, cur, bias)
            total_steps += 1
            if nxt in succ[cur]:
                legal_steps += 1
            if nxt in seen:
                looped = 1
            visited.append(nxt)
            seen.add(nxt)
            cur = nxt
        if not terminated and edges[cur][1] == end:
            terminated = 1
        rows.append({
            "seed": seed,
            "chain": c,
            "n_prim": n_prim,
            "buffer": buffer,
            "start": visited[0],
            "path": "-".join(f"e{x}" for x in visited),
            "len": len(visited) - 1,
            "legal_steps": legal_steps,
            "total_steps": total_steps,
            "chain_legal": int(legal_steps == total_steps and terminated and len(visited) - 1 <= horizon),
            "terminated": terminated,
            "looped": looped,
        })
    return rows


def baseline(succ: list[list[int]], n_prim: int) -> float:
    return sum(len(s) for s in succ) / (len(succ) * n_prim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--chains", type=int, default=200)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--primitives", default="10",
                    help="comma list of primitive counts; 10 uses the registered table")
    ap.add_argument("--buffer", default="none",
                    help="comma list of none,goal,visited,both")
    ap.add_argument("--out", default="data/b3/primitive_chain_s5.csv")
    ap.add_argument("--lam-d", type=float, default=0.1)
    ap.add_argument("--lam-v", type=float, default=0.5)
    ap.add_argument("--first-seed", type=int, default=501,
                    help="S1 uses 601; default keeps R2.3/R2.5 seeds")
    ap.add_argument("--graph-seed", type=int, default=0,
                    help="0 keeps the original P!=10 edge table; 20261129 = S1 fresh instance")
    args = ap.parse_args()

    th.set_num_threads(2)
    prim_list = [int(x) for x in args.primitives.split(",")]
    buf_list = [b for b in args.buffer.split(",") if b]
    seed_list = [args.first_seed + i for i in range(args.seeds)]
    rows: list[dict] = []
    for n_prim in prim_list:
        for buf in buf_list:
            for seed in seed_list:
                rows.extend(run(seed, args.chains, args.dim, args.k, n_prim, buf,
                                args.lam_d, args.lam_v, args.graph_seed))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".jsonl":
        script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        meta = {
            "kind": "meta",
            "schema": "s1.chain.v1",
            "graph_seed": args.graph_seed,
            "primitives": prim_list,
            "buffers": buf_list,
            "seeds": seed_list,
            "chains": args.chains,
            "dim": args.dim,
            "k": args.k,
            "lam_d": args.lam_d,
            "lam_v": args.lam_v,
            "horizon": {p: (5 if p == 10 else p // 3 + 1) for p in prim_list},
            "script_sha256": script_sha,
            "torch": th.__version__,
            "python": sys.version.split()[0],
        }
        with out.open("w", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"primitive chain | D={args.dim} k={args.k} chains/seed={args.chains} seeds={args.seeds} "
          f"graph_seed={args.graph_seed}")
    for n_prim in prim_list:
        edges, _ = make_edges(n_prim, args.graph_seed)
        succ = successors(edges)
        for buf in buf_list:
            sub = [r for r in rows if r["n_prim"] == n_prim and r["buffer"] == buf]
            tr = sum(r["legal_steps"] for r in sub) / max(1, sum(r["total_steps"] for r in sub))
            cl = sum(r["chain_legal"] for r in sub) / len(sub)
            tm = sum(r["terminated"] for r in sub) / len(sub)
            lp = sum(r["looped"] for r in sub) / len(sub)
            print(f"  P={n_prim:3d} {buf:8s} | trans {tr:.3f} | chain {cl:.3f} | "
                  f"term {tm:.3f} | loop {lp:.3f} | rand {baseline(succ, n_prim):.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()