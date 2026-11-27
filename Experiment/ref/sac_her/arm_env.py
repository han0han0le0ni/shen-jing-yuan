"""Two-link planar reaching environment, mirroring Experiment/brain_b2 physics.

Used only as an oracle: can a mature off-policy learner (SAC + HER) solve the
near-origin targets that reward-based e-prop fails on?

Constants are copied from brain_b2/benchmark2_core.h and arm_step():
  L1 = L2 = 1.0, DT = 0.02 s, |omega| <= 0.5 rad/s,
  theta2 in [-0.9*pi, 0.9*pi], theta1 wrapped, start (theta1, theta2) = (0, 0),
  reward = 1 - dist / 2, arrival radius = 0.15, episode length = 1200 ticks.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

L1 = 1.0
L2 = 1.0
DT = 0.02
MAX_OMEGA = 0.5
THETA2_MIN = -math.pi * 0.9
THETA2_MAX = math.pi * 0.9
MAX_REACH = L1 + L2
ARRIVE_RADIUS = 0.15
DEFAULT_STEPS = 1200


def forward_kinematics(theta1: float, theta2: float) -> tuple[float, float]:
    x = L1 * math.cos(theta1) + L2 * math.cos(theta1 + theta2)
    y = L1 * math.sin(theta1) + L2 * math.sin(theta1 + theta2)
    return x, y


def sample_target(rng: np.random.Generator) -> tuple[float, float]:
    """Mirror gen_target(): uniform ring around (2, 0), reachability-filtered."""
    for _ in range(100):
        r = 0.3 + float(rng.random()) * 1.5
        theta = float(rng.random()) * 2.0 * math.pi
        tx = MAX_REACH + r * math.cos(theta)
        ty = r * math.sin(theta)
        if math.hypot(tx, ty) <= MAX_REACH - 0.01:
            d0 = math.hypot(tx - MAX_REACH, ty)
            if 0.4 <= d0 <= MAX_REACH * 0.95:
                return tx, ty
    return 1.5, 0.5


class TwoLinkReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = DEFAULT_STEPS, seed: int | None = None, reward_mode: str = "dense"):
        super().__init__()
        if reward_mode not in ("dense", "sparse"):
            raise ValueError(reward_mode)
        self.reward_mode = reward_mode
        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(seed)
        self.theta1 = 0.0
        self.theta2 = 0.0
        self.end_x, self.end_y = MAX_REACH, 0.0
        self.target_x, self.target_y = 1.5, 0.5
        self.t = 0
        self.last_dist = MAX_REACH

        high = np.array([1.0, 1.0, 1.0, 1.0, MAX_REACH, MAX_REACH, 2.0, 2.0], dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(-high, high, dtype=np.float32),
                "achieved_goal": spaces.Box(-MAX_REACH, MAX_REACH, shape=(2,), dtype=np.float32),
                "desired_goal": spaces.Box(-MAX_REACH, MAX_REACH, shape=(2,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    # ---------------- Gym API ----------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.theta1 = 0.0
        self.theta2 = 0.0
        self.end_x, self.end_y = forward_kinematics(0.0, 0.0)
        self.target_x, self.target_y = sample_target(self.rng)
        self.t = 0
        self.last_dist = math.hypot(self.end_x - self.target_x, self.end_y - self.target_y)
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
        omega1 = MAX_OMEGA * float(a[0])
        omega2 = MAX_OMEGA * float(a[1])

        self.theta1 += omega1 * DT
        self.theta2 += omega2 * DT

        while self.theta1 > math.pi:
            self.theta1 -= 2.0 * math.pi
        while self.theta1 < -math.pi:
            self.theta1 += 2.0 * math.pi
        self.theta2 = min(max(self.theta2, THETA2_MIN), THETA2_MAX)

        self.end_x, self.end_y = forward_kinematics(self.theta1, self.theta2)
        self.t += 1
        dist = math.hypot(self.end_x - self.target_x, self.end_y - self.target_y)
        self.last_dist = dist

        reward = self._reward_for(dist)
        terminated = dist <= ARRIVE_RADIUS
        truncated = self.t >= self.max_steps
        info = self._info()
        info["TimeLimit.truncated"] = bool(truncated and not terminated)
        return self._obs(), float(reward), bool(terminated), bool(truncated), info

    # ---------------- GoalEnv helper ----------------
    def _reward_for(self, dist: float) -> float:
        if self.reward_mode == "sparse":
            return 0.0 if dist <= ARRIVE_RADIUS else -1.0
        return 1.0 - min(max(dist / MAX_REACH, 0.0), 1.0)

    def compute_reward(self, achieved_goal, desired_goal, info):
        ag = np.asarray(achieved_goal, dtype=np.float64)
        dg = np.asarray(desired_goal, dtype=np.float64)
        dist = np.linalg.norm(ag - dg, axis=-1)
        if self.reward_mode == "sparse":
            return (dist > ARRIVE_RADIUS).astype(np.float32) * -1.0
        return (1.0 - np.clip(dist / MAX_REACH, 0.0, 1.0)).astype(np.float32)

    def set_target(self, tx: float, ty: float):
        self.target_x = float(tx)
        self.target_y = float(ty)
        self.last_dist = math.hypot(self.end_x - self.target_x, self.end_y - self.target_y)

    def _obs(self):
        x, y = self.end_x, self.end_y
        obs = np.array(
            [
                math.cos(self.theta1),
                math.sin(self.theta1),
                math.cos(self.theta1 + self.theta2),
                math.sin(self.theta1 + self.theta2),
                x,
                y,
                self.target_x,
                self.target_y,
            ],
            dtype=np.float32,
        )
        return {
            "observation": obs,
            "achieved_goal": np.array([x, y], dtype=np.float32),
            "desired_goal": np.array([self.target_x, self.target_y], dtype=np.float32),
        }

    def _info(self):
        return {
            "is_success": bool(self.last_dist <= ARRIVE_RADIUS),
            "dist": float(self.last_dist),
        }


def near_origin_targets(seed: int, n: int = 30) -> list[tuple[float, float]]:
    """Targets with |t| in [0.34, 0.50]: reachable only by folding the elbow.

    Lower bound 0.34 is above the kinematic minimum 2*cos(0.9*pi/2) = 0.3129.
    """
    rng = np.random.default_rng(seed + 10_000)
    out = []
    for _ in range(n):
        r = 0.34 + float(rng.random()) * 0.16
        ang = float(rng.random()) * 2.0 * math.pi
        out.append((r * math.cos(ang), r * math.sin(ang)))
    return out
