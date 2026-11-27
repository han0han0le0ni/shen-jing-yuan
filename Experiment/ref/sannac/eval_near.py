"""Near-origin-only evaluation for seeds without official B2 eval targets.

Reuses arm_env.near_origin_targets so probes are identical to the standard evaluate().
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch as th

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sac_her"))

from arm_env import ARRIVE_RADIUS, DEFAULT_STEPS, MAX_REACH, TwoLinkReachEnv, near_origin_targets  # noqa: E402
from spiking import MlpTanhSACPolicy, SpikingSACPolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--act", default="tanh")
    ap.add_argument("--probes", type=int, default=30)
    args = ap.parse_args()

    th.set_num_threads(2)
    MlpTanhSACPolicy.mlp_kwargs = dict(act=args.act, cap=1.0)

    from stable_baselines3 import SAC

    run = Path(args.run)
    env = TwoLinkReachEnv(max_steps=DEFAULT_STEPS, seed=args.seed, reward_mode="sparse")
    model = SAC.load(
        run / "model.zip",
        env=env,
        device="cpu",
        custom_objects={"SpikingSACPolicy": SpikingSACPolicy, "MlpTanhSACPolicy": MlpTanhSACPolicy},
    )

    rows = []
    for tx, ty in near_origin_targets(args.seed, args.probes):
        env.reset(seed=12345)
        env.set_target(tx, ty)
        obs = env._obs()
        dist = None
        arrived = False
        for _ in range(DEFAULT_STEPS):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            dist = float(info["dist"])
            if terminated:
                arrived = True
                break
            if truncated:
                break
        rows.append(
            {
                "target_x": float(tx),
                "target_y": float(ty),
                "target_norm": float(np.hypot(tx, ty)),
                "final_dist": dist,
                "dist_ratio": dist / MAX_REACH,
                "arrived": arrived,
            }
        )

    dists = sorted(r["final_dist"] for r in rows)
    n = len(dists)
    medd = 0.5 * (dists[(n - 1) // 2] + dists[n // 2])
    hit = sum(r["arrived"] for r in rows)
    result = {
        "seed": args.seed,
        "official": {"n": 0, "medR": None, "medD": None, "arrived": 0, "rows": []},
        "near_origin": {"n": n, "arrived": hit, "medD": round(float(medd), 4), "rows": rows},
        "near_origin_rows": rows,
    }
    with (run / "eval.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"seed {args.seed} act={args.act} near={hit}/{n} medD={medd:.4f}")


if __name__ == "__main__":
    main()