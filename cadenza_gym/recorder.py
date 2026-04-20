"""MacroRecorder and EpisodeBuffer: capture and replay cadenza demos for training.

Workflow:
    1. Wrap CadenzaGo1Env with MacroRecorder.
    2. Run episodes (manually via teleop or scripted).
    3. Call label_and_save("success" | "failure") to flush to disk.
    4. Load saved episodes with EpisodeBuffer for BC/RL training.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .spaces import ACTION_LABELS


@dataclass
class Step:
    obs:          list[float]
    action:       int
    action_label: str
    reward:       float
    done:         bool
    timestamp:    float = field(default_factory=time.time)


@dataclass
class Episode:
    steps:        list[Step]  = field(default_factory=list)
    outcome:      str         = "unknown"   # "success" | "failure" | "unknown"
    total_reward: float       = 0.0
    metadata:     dict        = field(default_factory=dict)

    def record(self, obs: np.ndarray, action: int, reward: float, done: bool) -> None:
        self.steps.append(Step(
            obs=obs.tolist(),
            action=action,
            action_label=ACTION_LABELS[action],
            reward=reward,
            done=done,
        ))
        self.total_reward += reward

    def label(self, outcome: str) -> None:
        assert outcome in ("success", "failure", "unknown"), f"Bad outcome: {outcome!r}"
        self.outcome = outcome

    def __len__(self) -> int:
        return len(self.steps)


class MacroRecorder:
    """Transparent wrapper around CadenzaGo1Env that records every step.

    Usage:
        recorder = MacroRecorder(env, save_dir="demos/")
        obs, _ = recorder.reset()
        obs, r, term, trunc, info = recorder.step(action)
        recorder.label_and_save("success")
    """

    def __init__(self, env, save_dir: str | Path = "demos"):
        self.env      = env
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._episode: Episode | None = None
        self._count   = 0

        # Pass through gymnasium spaces
        self.action_space      = env.action_space
        self.observation_space = env.observation_space

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._episode = Episode(metadata={"robot": "go1", "episode_id": self._count})
        return obs, info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self._episode is not None:
            self._episode.record(obs, action, reward, terminated or truncated)
        return obs, reward, terminated, truncated, info

    def label_and_save(self, outcome: str = "success") -> Path:
        """Flush the current episode to disk and return its path."""
        if self._episode is None:
            raise RuntimeError("No active episode — call reset() first.")
        self._episode.label(outcome)
        path = self.save_dir / f"ep_{self._count:04d}_{outcome}.json"
        path.write_text(json.dumps(asdict(self._episode), indent=2))
        self._count += 1
        self._episode = None
        return path

    @property
    def current_episode(self) -> Episode | None:
        return self._episode

    # Delegate remaining env attrs transparently
    def render(self):                       return self.env.render()
    def close(self):                        return self.env.close()


class EpisodeBuffer:
    """Load recorded episodes and expose them for behavioural cloning and RL.

    Usage:
        buf = EpisodeBuffer("demos/")
        obs_arr, act_arr = buf.as_arrays(outcome_filter="success")
        obs, act = buf.sample_step()
    """

    def __init__(self, demo_dir: str | Path):
        self.demo_dir = Path(demo_dir)
        self._episodes: list[Episode] = []
        self.reload()

    def reload(self) -> None:
        self._episodes = []
        for path in sorted(self.demo_dir.glob("ep_*.json")):
            data = json.loads(path.read_text())
            ep = Episode(
                steps=[Step(**s) for s in data["steps"]],
                outcome=data["outcome"],
                total_reward=data["total_reward"],
                metadata=data.get("metadata", {}),
            )
            self._episodes.append(ep)

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample_step(
        self,
        outcome_filter: str | None = "success",
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, int]:
        """Return a random (obs, action) pair from stored demos."""
        if rng is None:
            rng = np.random.default_rng()
        pool = self._filter(outcome_filter)
        if not pool:
            raise ValueError(f"No episodes with outcome={outcome_filter!r}")
        ep   = pool[rng.integers(len(pool))]
        step = ep.steps[rng.integers(len(ep.steps))]
        return np.array(step.obs, dtype=np.float32), step.action

    def as_arrays(
        self,
        outcome_filter: str | None = "success",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (obs_array [N, OBS_DIM], action_array [N]) for all matching steps."""
        obs_list, act_list = [], []
        for ep in self._filter(outcome_filter):
            for step in ep.steps:
                obs_list.append(step.obs)
                act_list.append(step.action)
        if not obs_list:
            return np.empty((0, 10), dtype=np.float32), np.empty(0, dtype=np.int64)
        return (
            np.array(obs_list, dtype=np.float32),
            np.array(act_list, dtype=np.int64),
        )

    # ── Introspection ─────────────────────────────────────────────────────────

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ep in self._episodes:
            counts[ep.outcome] = counts.get(ep.outcome, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self._episodes)

    def __repr__(self) -> str:
        return f"EpisodeBuffer(episodes={len(self)}, outcomes={self.summary()})"

    # ── Private ───────────────────────────────────────────────────────────────

    def _filter(self, outcome: str | None) -> list[Episode]:
        if outcome is None:
            return self._episodes
        return [e for e in self._episodes if e.outcome == outcome]
