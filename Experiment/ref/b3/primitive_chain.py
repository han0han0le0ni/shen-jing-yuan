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
import platform
import random
import sys
import time
from pathlib import Path

import torch as th

END = 6
# S1b explicit-state-machine arms (see audit/s1b_fsm_prereg_2026-11-29.md).
FSM_BUFFERS = ("fsm_oracle", "fsm_assoc")
STATE_SEED_OFFSET = 100000
STATE_K = 64
# S1c progress/termination arms (see audit/s1c_prereg_2026-11-30.md).
PROG_BUFFERS = ("fsm_prog_oracle", "fsm_prog_assoc")
DIST_SEED_OFFSET = 200000
DIST_K = 64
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


def _shortest_dist(edges: list[tuple[int, int]], end: int) -> dict[int, int | None]:
    """Hop distance to END over the stored edge table; None if unreachable."""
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
    return dist


def _run_fsm(seed: int, chains: int, dim: int, k: int, n_prim: int, buffer: str,
             edges: list[tuple[int, int]], end: int, succ: list[list[int]],
             pats: th.Tensor, py_rng: random.Random, horizon: int) -> list[dict]:
    """S1b arms: explicit state slot s drives candidate set and selection.

    Both arms use the same three associative matrices; only the source of the
    candidate set differs (real pre vs. decoded pre). State signatures use an
    independent generator so the primitive-signature RNG stream is untouched.
    """
    n = len(edges)
    state_values = sorted({pre for pre, _ in edges} | {post for _, post in edges})
    st_idx = {sv: i for i, sv in enumerate(state_values)}
    n_states = len(state_values)

    state_gen = th.Generator().manual_seed(seed + STATE_SEED_OFFSET)
    state_pats = make_patterns(n_states, dim, STATE_K, state_gen)

    w_pre = th.zeros(dim, dim)
    w_post = th.zeros(dim, dim)
    w_out = th.zeros(dim, dim)
    for p, (pre, post) in enumerate(edges):
        w_pre += th.outer(state_pats[st_idx[pre]], pats[p]) / k
        w_post += th.outer(state_pats[st_idx[post]], pats[p]) / k
    for sv in state_values:
        outs = [p for p, e in enumerate(edges) if e[0] == sv]
        if not outs:
            continue
        w_out += th.outer(pats[outs].mean(dim=0), state_pats[st_idx[sv]]) / k

    # Retrieval tables (deterministic, no RNG): decoded pre/post per primitive,
    # and W_out sigma_s scores for candidate selection.
    dec_pre = th.argmax(((w_pre @ pats.T).T @ state_pats.T) / dim, dim=1)
    dec_post = th.argmax(((w_post @ pats.T).T @ state_pats.T) / dim, dim=1)
    out_sc = (pats @ (w_out @ state_pats.T)) / dim

    if buffer == "fsm_oracle":
        elig_by_state = {sv: [q for q, e in enumerate(edges) if e[0] == sv]
                         for sv in state_values}
    else:
        elig_by_state = {sv: [int(q) for q in range(n) if int(dec_pre[q]) == st_idx[sv]]
                         for sv in state_values}

    prog = buffer in PROG_BUFFERS
    if prog:
        # Distance signatures + W_dist: written once from the stored edge table,
        # read-only during selection (prereg D2).
        dist = _shortest_dist(edges, end)
        d_max = max([d for d in dist.values() if d is not None] + [0])
        dist_gen = th.Generator().manual_seed(seed + DIST_SEED_OFFSET)
        dist_pats = make_patterns(d_max + 2, dim, DIST_K, dist_gen)
        true_d = {sv: (dist[sv] if dist[sv] is not None else d_max + 1)
                  for sv in state_values}
        w_dist = th.zeros(dim, dim)
        for sv in state_values:
            w_dist += th.outer(dist_pats[true_d[sv]], state_pats[st_idx[sv]]) / k
        dec_dist = {sv: int(th.argmax(dist_pats @ (w_dist @ state_pats[st_idx[sv]]) / dim))
                    for sv in state_values}

    rows = []
    for c in range(chains):
        cur = py_rng.randrange(n)
        visited = [cur]
        seen = {cur}
        legal_steps = total_steps = looped = terminated = empty_eligible = 0
        state_correct = state_checks = 0
        dist_correct = dist_checks = 0
        s = edges[cur][1]  # start state from the real edge table (both arms)
        if prog and buffer == "fsm_prog_oracle":
            def dhat_post(q: int) -> int:
                return true_d[edges[q][1]]
        else:
            def dhat_post(q: int) -> int:
                return dec_dist[state_values[int(dec_post[q])]]
        for _ in range(horizon):
            if prog:
                # Terminate when the current state slot sits at distance 0.
                d_now = true_d[s] if buffer == "fsm_prog_oracle" else dec_dist[s]
                if d_now == 0:
                    terminated = 1
                    break
            elif s == end:
                terminated = 1
                break
            elig = elig_by_state[s]
            if not elig:
                total_steps += 1
                empty_eligible += 1
                break
            si = st_idx[s]
            q = elig[0]
            if prog:
                best = (dhat_post(q), -out_sc[q, si])
                for cand in elig[1:]:
                    key = (dhat_post(cand), -out_sc[cand, si])
                    if key < best:  # strict: ties keep the smaller index
                        best = key
                        q = cand
            else:
                best = out_sc[q, si]
                for cand in elig[1:]:
                    v = out_sc[cand, si]
                    if v > best:  # strict: ties keep the smaller index
                        best = v
                        q = cand
            total_steps += 1
            if q in succ[cur]:
                legal_steps += 1
            if q in seen:
                looped = 1
            visited.append(q)
            seen.add(q)
            if buffer == "fsm_prog_oracle":
                s = edges[q][1]
            elif buffer in ("fsm_assoc", "fsm_prog_assoc"):
                s = state_values[int(dec_post[q])]
                state_checks += 1
                if s == edges[q][1]:
                    state_correct += 1
                if buffer == "fsm_prog_assoc":
                    dist_checks += 1
                    if dec_dist[s] == true_d[edges[q][1]]:
                        dist_correct += 1
            else:
                s = edges[q][1]
            cur = q
        if not terminated:
            if prog:
                d_end = true_d[s] if buffer == "fsm_prog_oracle" else dec_dist[s]
                if d_end == 0:
                    terminated = 1
            elif s == end:
                terminated = 1
        row = {
            "seed": seed,
            "chain": c,
            "n_prim": n_prim,
            "buffer": buffer,
            "start": visited[0],
            "path": "-".join(f"e{x}" for x in visited),
            "len": len(visited) - 1,
            "legal_steps": legal_steps,
            "total_steps": total_steps,
            "chain_legal": int(legal_steps == total_steps and terminated
                               and len(visited) - 1 <= horizon),
            "terminated": terminated,
            "looped": looped,
            "empty_eligible": empty_eligible,
        }
        if buffer == "fsm_assoc":
            row["state_acc"] = (state_correct / state_checks) if state_checks else 1.0
        if buffer == "fsm_prog_assoc":
            row["state_acc"] = (state_correct / state_checks) if state_checks else 1.0
            row["dist_acc"] = (dist_correct / dist_checks) if dist_checks else 1.0
        rows.append(row)
    return rows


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

    if buffer in FSM_BUFFERS or buffer in PROG_BUFFERS:
        return _run_fsm(seed, chains, dim, k, n_prim, buffer, edges, end, succ,
                        pats, py_rng, horizon)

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
                    help="comma list of none,goal,visited,both,fsm_oracle,fsm_assoc,"
                         "fsm_prog_oracle,fsm_prog_assoc")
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
    timings: list[dict] = []
    for n_prim in prim_list:
        for buf in buf_list:
            for seed in seed_list:
                t0 = time.perf_counter()
                rows.extend(run(seed, args.chains, args.dim, args.k, n_prim, buf,
                                args.lam_d, args.lam_v, args.graph_seed))
                timings.append({"n_prim": n_prim, "buffer": buf, "seed": seed,
                                "wall_s": round(time.perf_counter() - t0, 4)})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".jsonl":
        script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        prog = any(b in PROG_BUFFERS for b in buf_list)
        meta = {
            "kind": "meta",
            "schema": "s1c.prog.v1" if prog else "s1b.fsm.v1",
            "graph_seed": args.graph_seed,
            "primitives": prim_list,
            "buffers": buf_list,
            "seeds": seed_list,
            "seed_list": seed_list,
            "chains": args.chains,
            "dim": args.dim,
            "k": args.k,
            "state_k": STATE_K,
            "state_seed_offset": STATE_SEED_OFFSET,
            "dist_k": DIST_K,
            "dist_seed_offset": DIST_SEED_OFFSET,
            "progress_rule": "min_dhat_then_w_out",
            "lambda_p": None,
            "lam_d": args.lam_d,
            "lam_v": args.lam_v,
            "horizon": {p: (5 if p == 10 else p // 3 + 1) for p in prim_list},
            "script_sha256": script_sha,
            "torch": th.__version__,
            "python": sys.version.split()[0],
            "host": platform.node(),
            "timings": timings,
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
            extra = ""
            if buf in FSM_BUFFERS or buf in PROG_BUFFERS:
                se = sum(r["empty_eligible"] for r in sub) / max(1, sum(r["total_steps"] for r in sub))
                extra = f" | empty {se:.4f}"
                if buf in ("fsm_assoc", "fsm_prog_assoc"):
                    sa = sum(r["state_acc"] for r in sub) / len(sub)
                    extra += f" | st_acc {sa:.3f}"
                if buf == "fsm_prog_assoc":
                    da = sum(r["dist_acc"] for r in sub) / len(sub)
                    extra += f" | d_acc {da:.3f}"
            print(f"  P={n_prim:3d} {buf:10s} | trans {tr:.3f} | chain {cl:.3f} | "
                  f"term {tm:.3f} | loop {lp:.3f} | rand {baseline(succ, n_prim):.3f}{extra}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()