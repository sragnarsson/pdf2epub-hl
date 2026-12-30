"""Lightweight pure-Python 2D Lunar Lander meta-task (zero Box2D/SWIG deps).

Mirrors the episodic LunarLander-v3 demo (lateral drift, gravity, tilt thrust vectoring,
140-point trajectory diagnostics, golden regression seeds) in <20 ms on pure Python.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from types import ModuleType
from typing import Any

from hl.protocol import Sample

DEV_SEEDS = list(range(100, 120))
MAX_STEPS = 200
PASS_THRESHOLD = 150.0


def load_dev_samples() -> list[Sample]:
    return [
        Sample(
            sample_id=f"lander-{s}",
            obs={"seed": s},
            target=PASS_THRESHOLD,
            metadata={"split": "train" if i < 14 else "val"},
        )
        for i, s in enumerate(DEV_SEEDS)
    ]


def load_golden_samples(golden_path: Path) -> list[Sample]:
    if golden_path.exists():
        raw = json.loads(golden_path.read_text(encoding="utf-8"))
        if raw and "seed" in raw[0]:
            return [
                Sample(
                    sample_id=item["sample_id"],
                    obs={"seed": int(item["seed"])},
                    target=float(item["min_return"]),
                )
                for item in raw
            ]
    return [
        Sample(sample_id="gold-lander-100", obs={"seed": 100}, target=PASS_THRESHOLD),
        Sample(sample_id="gold-lander-105", obs={"seed": 105}, target=PASS_THRESHOLD),
    ]


def run_sample(
    policy_module: ModuleType,
    sample: Sample,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    rng = random.Random(int(sample.obs["seed"]))
    x = rng.uniform(-0.15, 0.15)
    y = 1.4
    vx = rng.uniform(-0.65, 0.65)
    vy = rng.uniform(-0.25, 0.25)
    angle = rng.uniform(-0.08, 0.08)
    omega = rng.uniform(-0.05, 0.05)

    dt = 0.05
    gravity = -1.6
    main_thrust = 3.6
    side_torque = 2.4
    fuel_cost = 0.0
    trajectory: list[list[float]] = []
    state: dict[str, Any] = {}
    t_dec = 0.0
    steps = 0

    for step in range(MAX_STEPS):
        trajectory.append([round(x, 3), round(y, 3), round(angle, 3)])
        obs = {
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "angle": angle,
            "omega": omega,
            "leg_l": float(y <= 0.02 and angle <= 0.2),
            "leg_r": float(y <= 0.02 and angle >= -0.2),
            "step": step,
        }
        t0 = time.perf_counter()
        res = policy_module.decide(obs, state)
        t_dec += (time.perf_counter() - t0) * 1000.0
        act = int(res[0]) if isinstance(res, tuple) else int(res)

        ax, ay = 0.0, gravity
        if act == 2:
            ax += -math.sin(angle) * main_thrust
            ay += math.cos(angle) * main_thrust
            fuel_cost += 0.30
        elif act == 1:
            omega += side_torque * dt
            fuel_cost += 0.04
        elif act == 3:
            omega -= side_torque * dt
            fuel_cost += 0.04

        vx += ax * dt
        vy += ay * dt
        x += vx * dt
        y += vy * dt
        angle += omega * dt
        omega *= 0.96
        steps = step + 1

        if abs(x) > 1.0 or y <= 0.0:
            break

    soft = y <= 0.0 and abs(x) <= 0.22 and abs(vy) <= 0.45 and abs(vx) <= 0.35 and abs(angle) <= 0.25
    if soft:
        ret = 250.0 - 80.0 * abs(x) - 60.0 * abs(vy) - fuel_cost
    elif abs(x) > 1.0:
        ret = -120.0 - fuel_cost
    else:
        ret = 40.0 - 140.0 * abs(x) - 100.0 * max(0.0, abs(vy) - 0.3) - 90.0 * abs(angle) - fuel_cost

    pred = {
        "return": round(ret, 2),
        "end_x": round(x, 3),
        "end_vy": round(vy, 3),
        "end_angle": round(angle, 3),
        "steps": steps,
    }
    # Deliberately emit a long trajectory to test `hl failures` compact summarization!
    diag = {"trajectory": trajectory + [[round(x, 3), round(y, 3), round(angle, 3)]] * max(0, 140 - len(trajectory))}
    return pred, diag, round(t_dec / max(1, steps), 5)


def score_sample(sample: Sample, prediction: dict[str, Any]) -> tuple[bool, float, str | None]:
    ret = float(prediction["return"])
    ok = ret >= float(sample.target)
    if ok:
        return True, ret, None
    tag = "crash_off_pad" if abs(float(prediction["end_x"])) > 0.25 else "hard_touchdown"
    return False, ret, tag


def summarize_obs(obs: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": obs["seed"],
        "end_x": prediction["end_x"],
        "end_vy": prediction["end_vy"],
        "end_angle": prediction["end_angle"],
    }
