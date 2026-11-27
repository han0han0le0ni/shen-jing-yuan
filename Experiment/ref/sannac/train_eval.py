"""SANSAC-style spiking actor + SAC + sparse HER on the two-link reaching task.

Screening arm: can a spiking actor trained off-policy with sparse HER reach the
near-origin targets that reward-based e-prop never reached?

Usage:
  python train_eval.py --seed 303 --steps 120000 --out runs/303
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as th

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] if HERE.parents[1].name == "ref" else HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sac_her"))

from arm_env import DEFAULT_STEPS, TwoLinkReachEnv  # noqa: E402
from spiking import MlpTanhSACPolicy, SpikingActor, SpikingSACPolicy  # noqa: E402
from train_eval import ProgressCallback, evaluate  # noqa: E402
from stable_baselines3.common.torch_layers import CombinedExtractor  # noqa: E402


def spike_rates(model, seed: int) -> dict[str, float]:
    env = TwoLinkReachEnv(max_steps=DEFAULT_STEPS, seed=seed, reward_mode="sparse")
    obs_list = []
    for _ in range(32):
        obs, _ = env.reset()
        obs_list.append(obs)
    batch = {
        k: th.as_tensor(np.stack([o[k] for o in obs_list]), dtype=th.float32).to(model.device)
        for k in obs_list[0]
    }
    actor: SpikingActor = model.policy.actor
    was_training = actor.training
    actor.eval()
    with th.no_grad():
        actor(batch, deterministic=True)
    rates = actor.spike_net.spike_rates()
    actor.train(was_training)
    return rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=120_000)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--reward-mode", choices=["dense", "sparse"], default="sparse")
    ap.add_argument("--spike-steps", type=int, default=8)
    ap.add_argument("--decay", type=float, default=0.5)
    ap.add_argument("--v-th", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--actor", choices=["spiking", "mlp"], default="spiking")
    ap.add_argument("--act", choices=["relu", "tanh", "sigmoid", "hardtanh", "relu_clamp"], default="tanh")
    ap.add_argument("--act-cap", type=float, default=1.0)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    th.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    spike_cfg = dict(steps=args.spike_steps, decay=args.decay, v_th=args.v_th, alpha=args.alpha)
    SpikingSACPolicy.spiking_kwargs = dict(spike_cfg)
    MlpTanhSACPolicy.mlp_kwargs = dict(act=args.act, cap=args.act_cap)
    policy_cls = SpikingSACPolicy if args.actor == "spiking" else MlpTanhSACPolicy

    from stable_baselines3 import SAC, HerReplayBuffer

    env = TwoLinkReachEnv(max_steps=args.max_steps, seed=args.seed, reward_mode=args.reward_mode)
    model_path = out / "model.zip"

    if args.eval_only:
        model = SAC.load(
            model_path,
            env=env,
            device="cpu",
            custom_objects={"SpikingSACPolicy": SpikingSACPolicy, "MlpTanhSACPolicy": MlpTanhSACPolicy},
        )
    else:
        model = SAC(
            policy_cls,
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
            policy_kwargs=dict(net_arch=[256, 256], features_extractor_class=CombinedExtractor),
            seed=args.seed,
            device="cpu",
            verbose=0,
        )
        cb = ProgressCallback(out / "progress.csv", probe_seed=args.seed, reward_mode=args.reward_mode)
        t0 = time.time()
        model.learn(total_timesteps=args.steps, callback=cb, log_interval=100)
        cb.close()
        model.save(model_path)
        elapsed = time.time() - t0
        (out / "train_time_s.txt").write_text(f"{elapsed:.1f}\n", encoding="utf-8")
        rates = spike_rates(model, args.seed)
        meta = {
            "seed": args.seed,
            "steps": args.steps,
            "reward_mode": args.reward_mode,
            "train_time_s": round(elapsed, 1),
            "spike_rates": rates,
            "policy": policy_cls.__name__,
            "actor": args.actor,
            "act": args.act if args.actor == "mlp" else "lif",
            "act_cap": args.act_cap if args.actor == "mlp" else None,
            "spiking_kwargs": spike_cfg,
            "critic": "MLP 256x256",
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[gate0] spike_rates", rates, flush=True)

    result = evaluate(model, args.seed, args.max_steps, reward_mode=args.reward_mode)
    with (out / "eval.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
