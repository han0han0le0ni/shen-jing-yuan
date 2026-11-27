"""Fidelity checks for the Python oracle environment.

1. Physics: call arm_step() from b2_core.dll and compare against arm_env.py
   over a long mixed command sequence (including theta2 clamp and theta1 wrap).
2. Target distribution: property-level checks of sample_target().
"""

from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from arm_env import (  # noqa: E402
    L1,
    L2,
    MAX_OMEGA,
    THETA2_MAX,
    THETA2_MIN,
    TwoLinkReachEnv,
    forward_kinematics,
    sample_target,
)


class ArmState(ctypes.Structure):
    _fields_ = [
        ("theta1", ctypes.c_double),
        ("theta2", ctypes.c_double),
        ("omega1", ctypes.c_double),
        ("omega2", ctypes.c_double),
        ("end_x", ctypes.c_double),
        ("end_y", ctypes.c_double),
        ("target_x", ctypes.c_double),
        ("target_y", ctypes.c_double),
        ("max_reach", ctypes.c_double),
        ("reward", ctypes.c_double),
    ]


def check_physics(n: int = 5000) -> float:
    dll_path = ROOT / "b2_core.dll"
    lib = ctypes.CDLL(str(dll_path))
    lib.arm_step.argtypes = [ctypes.POINTER(ArmState), ctypes.c_double, ctypes.c_double]
    lib.arm_step.restype = None
    lib.arm_reward.argtypes = [ctypes.POINTER(ArmState)]
    lib.arm_reward.restype = ctypes.c_double

    c = ArmState()
    c.theta1 = 0.0
    c.theta2 = 0.0
    c.max_reach = L1 + L2
    c.target_x = 1.5
    c.target_y = 0.5

    t1 = 0.0
    t2 = 0.0
    max_diff = 0.0
    rng = np.random.default_rng(7)
    for k in range(n):
        # Mix random commands with sustained extremes to hit clamps and wraps.
        if k % 500 < 100:
            om1, om2 = MAX_OMEGA, MAX_OMEGA
        elif k % 500 < 200:
            om1, om2 = -MAX_OMEGA, MAX_OMEGA
        else:
            om1, om2 = float(rng.uniform(-MAX_OMEGA, MAX_OMEGA)), float(rng.uniform(-MAX_OMEGA, MAX_OMEGA))

        lib.arm_step(ctypes.byref(c), om1, om2)

        t1 += om1 * 0.02
        t2 += om2 * 0.02
        while t1 > math.pi:
            t1 -= 2.0 * math.pi
        while t1 < -math.pi:
            t1 += 2.0 * math.pi
        t2 = min(max(t2, THETA2_MIN), THETA2_MAX)
        ex, ey = forward_kinematics(t1, t2)

        max_diff = max(max_diff, abs(c.theta1 - t1), abs(c.theta2 - t2), abs(c.end_x - ex), abs(c.end_y - ey))
        if k % 97 == 0:
            env = TwoLinkReachEnv()
            env.theta1, env.theta2 = t1, t2
            env.target_x, env.target_y = 1.5, 0.5
            max_diff = max(max_diff, abs(lib.arm_reward(ctypes.byref(c)) - (1.0 - math.hypot(ex - 1.5, ey - 0.5) / 2.0)))
    print(f"[fidelity] physics max_abs_diff over {n} steps = {max_diff:.3e}")
    return max_diff


def check_targets(n: int = 100_000) -> dict:
    rng = np.random.default_rng(11)
    norms, d0s = [], []
    fallback = 0
    for _ in range(n):
        tx, ty = sample_target(rng)
        d = math.hypot(tx, ty)
        s = math.hypot(tx - 2.0, ty)
        if abs(tx - 1.5) < 1e-12 and abs(ty - 0.5) < 1e-12:
            fallback += 1
        assert d <= 1.99 + 1e-9, (tx, ty, d)
        assert 0.4 - 1e-9 <= s <= 1.9 + 1e-9, (tx, ty, s)
        norms.append(d)
        d0s.append(s)
    near = sum(1 for v in norms if v < 0.5)
    stats = {
        "samples": n,
        "fallback": fallback,
        "mean_target_norm": round(float(np.mean(norms)), 4),
        "near_origin_frac": round(near / n, 4),
        "mean_dist_from_start": round(float(np.mean(d0s)), 4),
        "min_target_norm": round(float(np.min(norms)), 4),
        "max_target_norm": round(float(np.max(norms)), 4),
    }
    print(f"[fidelity] targets {stats}")
    return stats


if __name__ == "__main__":
    d = check_physics()
    s = check_targets()
    ok = d < 1e-9 and s["fallback"] == 0
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)
