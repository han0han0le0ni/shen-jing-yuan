"""Train SAC + HER on the two-link reaching task and evaluate near-origin targets.

Usage:
  python train_eval.py --seed 303 --steps 360000 --out runs/303
  python train_eval.py --seed 303 --out runs/303 --eval-only

The oracle question: can a mature off-policy learner reach targets with
|t| < 0.5, which reward-based e-prop never reached in B2?
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Experiment/
sys.path.insert(0, str(HERE))

from arm_env import DEFAULT_STEPS, MAX_REACH, TwoLinkReachEnv, near_origin_targets  # noqa: E402


def set_threads(n: int):
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    import torch

    torch.set_num_threads(n)


def load_official_targets(seed: int) -> list[tuple[float, float]]:
    candidates = [
        ROOT / "data_b2" / "m4" / "ep_8s" / f"ep_lr1e05_s{seed}.csv",
        ROOT / "data_b2" / "rscher" / "c" / f"r1h0_s{seed}.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"official eval targets not found for seed {seed}: {candidates}")
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("is_eval") == "1":
                out.append((float(row["target_x"]), float(row["target_y"])))
    return out


def run_episode(env: TwoLinkReachEnv, model, tx: float, ty: float, max_steps: int):
    env.reset(seed=12345)
    env.set_target(tx, ty)
    obs = env._obs()
    dist = float("nan")
    steps = 0
    arrived = False
    for t in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, terminated, truncated, info = env.step(action)
        dist = float(info["dist"])
        steps = t + 1
        if terminated:
            arrived = True
            break
        if truncated:
            break
    return {
        "target_x": float(tx),
        "target_y": float(ty),
        "final_dist": dist,
        "dist_ratio": dist / MAX_REACH,
        "arrived": arrived,
        "steps": steps,
        "target_norm": math.hypot(tx, ty),
    }


def evaluate(model, seed: int, max_steps: int, reward_mode: str = "dense", quiet: bool = False):
    env = TwoLinkReachEnv(max_steps=max_steps, seed=seed, reward_mode=reward_mode)
    try:
        official_targets = load_official_targets(seed)
    except FileNotFoundError:
        official_targets = []
    official = [run_episode(env, model, tx, ty, max_steps) for tx, ty in official_targets]
    probe_targets = near_origin_targets(seed, 30)
    probe = [run_episode(env, model, tx, ty, max_steps) for tx, ty in probe_targets]

    def summary(rows):
        ratios = sorted(r["dist_ratio"] for r in rows)
        n = len(ratios)
        med = 0.5 * (ratios[(n - 1) // 2] + ratios[n // 2]) if n else float("nan")
        dists = sorted(r["final_dist"] for r in rows)
        medd = 0.5 * (dists[(n - 1) // 2] + dists[n // 2]) if n else float("nan")
        return {
            "n": n,
            "medR": round(float(med), 4),
            "medD": round(float(medd), 4),
            "arrived": int(sum(r["arrived"] for r in rows)),
            "rows": rows,
        }

    off = summary(official)
    prb = summary(probe)
    if not quiet:
        print(
            f"[eval] official medR={off['medR']:.4f} medD={off['medD']:.4f} "
            f"arrived={off['arrived']}/{off['n']} | near-origin arrived={prb['arrived']}/{prb['n']} "
            f"medR={prb['medR']:.4f}",
            flush=True,
        )
    return {
        "seed": seed,
        "official": {k: v for k, v in off.items() if k != "rows"},
        "near_origin": {k: v for k, v in prb.items() if k != "rows"},
        "official_rows": off["rows"],
        "near_origin_rows": prb["rows"],
    }


class ProgressCallback(BaseCallback):
    def __init__(self, log_path: Path, probe_seed: int, probe_n: int = 6, every: int = 60_000,
                 reward_mode: str = "dense"):
        super().__init__(verbose=0)
        self.log_path = log_path
        self.probe_seed = probe_seed
        self.probe_n = probe_n
        self.every = every
        self.reward_mode = reward_mode
        self.env = TwoLinkReachEnv(max_steps=DEFAULT_STEPS, seed=probe_seed, reward_mode=reward_mode)
        self.f = log_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.f)
        self.writer.writerow(["timesteps", "mean_reward", "mean_len", "probe_near_arrived", "probe_near_n"])
        self.f.flush()
        self._last = 0

    def _quick_probe(self):
        targets = near_origin_targets(self.probe_seed, self.probe_n)
        hits = sum(run_episode(self.env, self.model, tx, ty, DEFAULT_STEPS)["arrived"] for tx, ty in targets)
        return hits, len(targets)

    def _on_step(self) -> bool:
        num_timesteps = int(self.num_timesteps)
        if num_timesteps - self._last < 10_000:
            return True
        self._last = num_timesteps
        ep_info = self.model.ep_info_buffer
        mean_r = float(np.mean([e["r"] for e in ep_info])) if ep_info else float("nan")
        mean_l = float(np.mean([e["l"] for e in ep_info])) if ep_info else float("nan")
        hits, n = (0, 0)
        if num_timesteps % self.every == 0:
            hits, n = self._quick_probe()
        self.writer.writerow([num_timesteps, round(mean_r, 4), round(mean_l, 1), hits, n])
        self.f.flush()
        print(
            f"[train] steps={num_timesteps} mean_r={mean_r:.3f} mean_len={mean_l:.1f} "
            f"probe={hits}/{n}",
            flush=True,
        )
        return True

    def close(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=360_000)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--reward-mode", choices=["dense", "sparse"], default="dense")
    args = ap.parse_args()

    set_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from stable_baselines3 import SAC, HerReplayBuffer

    env = TwoLinkReachEnv(max_steps=args.max_steps, seed=args.seed, reward_mode=args.reward_mode)
    model_path = out / "model.zip"

    if args.eval_only:
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        model = SAC.load(model_path, env=env, device="cpu")
    else:
        model = SAC(
            "MultiInputPolicy",
            env,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=2400,
            batch_size=256,
            tau=0.005,
            gamma=0.995,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs=dict(net_arch=[256, 256]),
            seed=args.seed,
            device="cpu",
            verbose=0,
        )
        cb = ProgressCallback(out / "progress.csv", probe_seed=args.seed, reward_mode=args.reward_mode)
        t0 = time.time()
        model.learn(total_timesteps=args.steps, callback=cb, log_interval=100)
        cb.close()
        model.save(model_path)
        (out / "train_time_s.txt").write_text(f"{time.time() - t0:.1f}\n", encoding="utf-8")

    result = evaluate(model, args.seed, args.max_steps, reward_mode=args.reward_mode)
    with (out / "eval.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
