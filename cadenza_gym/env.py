"""CadenzaGo1Env — Gymnasium environment backed by cadenza Go1 primitives.

Each discrete action is one cadenza motor primitive. Observations use
dead-reckoning (updated from known action effects) and are overridden by
real robot state when available via robot.state().

Note: robot.run() is synchronous, so env.step() blocks until the action
completes. This is expected behaviour for physical robot control.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import gymnasium as gym

import cadenza

from .spaces import GO1_ACTIONS, ACTION_LABELS, ACTION_SPACE, OBS_SPACE, OBS_DIM


# Approximate forward displacement (m) produced by each action index.
# Used for dead-reckoning when robot.state() is unavailable.
_FORWARD_DELTA = {
    0:  0.0,    # stand
    1:  0.0,    # sit
    2:  0.0,    # lie_down
    3:  0.0,    # jump low
    4:  0.0,    # jump high
    5:  0.0,    # rear_up
    6:  0.0,    # shake_hand
    7:  0.5,    # walk_forward slow
    8:  0.5,    # walk_forward medium
    9:  0.5,    # walk_forward fast
    10: -0.5,   # walk_backward
    11: 0.5,    # trot_forward medium
    12: 0.5,    # trot_forward fast
    13: 0.5,    # crawl_forward
    14: 0.5,    # pace_forward
    15: 0.5,    # bound_forward
    16: 0.0,    # turn_left
    17: 0.0,    # turn_left x2
    18: 0.0,    # turn_right
    19: 0.0,    # turn_right x2
    20: 0.0,    # side_step_left
    21: 0.0,    # side_step_right
}

_YAW_DELTA = {
    16:  math.pi / 2,   # turn_left
    17:  math.pi,       # turn_left x2
    18: -math.pi / 2,   # turn_right
    19: -math.pi,       # turn_right x2
}


class CadenzaGo1Env(gym.Env):
    """
    Gymnasium environment where each action is a cadenza Go1 primitive.

    Observation space (10-dim float32):
        [x, y, z, roll, pitch, yaw, vx, vy, vz, gait_phase]

    Default reward shaping:
        +forward_progress_m   per step (encourages moving toward goal)
        +5.0                  on reaching goal_distance_m
        -1.0                  on fall (z < 0.15 m)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        goal_distance_m: float = 5.0,
        max_steps: int = 50,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.goal_distance_m = goal_distance_m
        self.max_steps       = max_steps
        self.render_mode     = render_mode

        self.action_space      = ACTION_SPACE
        self.observation_space = OBS_SPACE

        self._robot: Any = None
        self._step_count = 0
        self._obs = np.zeros(OBS_DIM, dtype=np.float32)
        self._obs[2] = 0.27  # nominal standing height

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._robot = cadenza.go1()
        self._robot.run([self._robot.stand()])
        self._step_count = 0
        self._obs = np.zeros(OBS_DIM, dtype=np.float32)
        self._obs[2] = 0.27
        obs = self._get_obs()
        self._obs = obs
        return obs, {}

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action {action}"
        method_name, kwargs = GO1_ACTIONS[action]
        fn = getattr(self._robot, method_name)
        self._robot.run([fn(**kwargs)])
        self._step_count += 1

        prev_obs = self._obs.copy()
        obs = self._get_obs(action_idx=action)
        reward = self._compute_reward(prev_obs, obs)
        terminated = self._is_terminated(obs)
        truncated  = self._step_count >= self.max_steps
        self._obs  = obs

        return obs, reward, terminated, truncated, {"action_label": ACTION_LABELS[action]}

    def render(self):
        pass  # cadenza sim handles its own rendering via MuJoCo viewer

    def close(self):
        self._robot = None

    # ── Internals ─────────────────────────────────────────────────────────────

    def _get_obs(self, action_idx: int | None = None) -> np.ndarray:
        """Return obs from robot.state() if available, else dead-reckon."""
        try:
            state = self._robot.state()
            if state:
                return np.array([
                    state.get("x",          self._obs[0]),
                    state.get("y",          self._obs[1]),
                    state.get("z",          0.27),
                    state.get("roll",       0.0),
                    state.get("pitch",      0.0),
                    state.get("yaw",        self._obs[5]),
                    state.get("vx",         0.0),
                    state.get("vy",         0.0),
                    state.get("vz",         0.0),
                    state.get("gait_phase", 0.0),
                ], dtype=np.float32)
        except (AttributeError, TypeError):
            pass

        # Dead-reckoning fallback
        obs = self._obs.copy()
        if action_idx is not None:
            dx  = _FORWARD_DELTA.get(action_idx, 0.0)
            yaw = float(obs[5])
            obs[0] += dx * math.cos(yaw)
            obs[1] += dx * math.sin(yaw)
            obs[5] += _YAW_DELTA.get(action_idx, 0.0)

            # Mark fall if it's a lie-down action
            if action_idx == 2:
                obs[2] = 0.10
            elif action_idx in (0, 1):
                obs[2] = 0.27
        return obs

    def _compute_reward(self, prev_obs: np.ndarray, obs: np.ndarray) -> float:
        z = float(obs[2])
        if z < 0.15:
            return -1.0
        progress = float(obs[0]) - float(prev_obs[0])
        reward = max(0.0, progress)
        if float(obs[0]) >= self.goal_distance_m:
            reward += 5.0
        return float(reward)

    def _is_terminated(self, obs: np.ndarray) -> bool:
        return float(obs[0]) >= self.goal_distance_m or float(obs[2]) < 0.15
