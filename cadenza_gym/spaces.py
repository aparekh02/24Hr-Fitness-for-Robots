"""Discrete action space and observation space definitions for CadenzaGo1Env."""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

# Each entry: (cadenza method name, kwargs dict)
GO1_ACTIONS: list[tuple[str, dict]] = [
    ("stand",            {}),
    ("sit",              {}),
    ("lie_down",         {}),
    ("jump",             {"speed": 1.2, "extension": 1.0}),
    ("jump",             {"speed": 2.0, "extension": 1.3}),
    ("rear_up",          {}),
    ("shake_hand",       {}),
    ("walk_forward",     {"speed": 0.8, "distance_m": 0.5}),
    ("walk_forward",     {"speed": 1.5, "distance_m": 0.5}),
    ("walk_forward",     {"speed": 2.2, "distance_m": 0.5}),
    ("walk_backward",    {"speed": 0.8, "distance_m": 0.5}),
    ("trot_forward",     {"speed": 1.5, "distance_m": 0.5}),
    ("trot_forward",     {"speed": 2.5, "distance_m": 0.5}),
    ("crawl_forward",    {"distance_m": 0.5}),
    ("pace_forward",     {"distance_m": 0.5}),
    ("bound_forward",    {"distance_m": 0.5}),
    ("turn_left",        {}),
    ("turn_left",        {"repeat": 2}),
    ("turn_right",       {}),
    ("turn_right",       {"repeat": 2}),
    ("side_step_left",   {}),
    ("side_step_right",  {}),
]

N_ACTIONS = len(GO1_ACTIONS)

ACTION_LABELS: list[str] = [
    f"{m}({', '.join(f'{k}={v}' for k, v in kw.items())})" if kw else m
    for m, kw in GO1_ACTIONS
]

# Observation: [x, y, z, roll, pitch, yaw, vx, vy, vz, gait_phase]  (10-dim)
OBS_DIM  = 10
OBS_LOW  = np.full(OBS_DIM, -np.inf, dtype=np.float32)
OBS_HIGH = np.full(OBS_DIM,  np.inf, dtype=np.float32)

ACTION_SPACE = spaces.Discrete(N_ACTIONS)
OBS_SPACE    = spaces.Box(OBS_LOW, OBS_HIGH, dtype=np.float32)
