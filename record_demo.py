"""Interactive session to record a cadenza demo episode and label it.

Designed for manual demonstration collection: type action indices to
build up an episode, then label it success/failure when done.

Usage:
    mjpython record_demo.py [--demos-dir demos/] [--goal 5.0]

Prompt commands:
    <number>            Execute that action index
    list                Print all available actions
    obs                 Print current observation
    done success        Save episode as "success"
    done failure        Save episode as "failure"
    done unknown        Save episode unlabelled
    quit / q            Discard episode and exit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cadenza_gym import ACTION_LABELS, CadenzaGo1Env, MacroRecorder, N_ACTIONS


def print_actions() -> None:
    print("\nAvailable actions:")
    print(f"  {'#':>3}  Action")
    print("  " + "─" * 40)
    for i, label in enumerate(ACTION_LABELS):
        print(f"  {i:>3}  {label}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a cadenza demo episode")
    parser.add_argument("--demos-dir", default="demos", type=Path)
    parser.add_argument("--goal",      default=5.0,    type=float, metavar="METRES")
    parser.add_argument("--max-steps", default=100,    type=int)
    args = parser.parse_args()

    env      = CadenzaGo1Env(goal_distance_m=args.goal, max_steps=args.max_steps)
    recorder = MacroRecorder(env, save_dir=args.demos_dir)

    obs, _ = recorder.reset()
    print(f"Episode started. Type 'list' to see actions, 'done success' to save.\n")
    print(f"Initial obs: {obs.round(3).tolist()}\n")

    while True:
        try:
            raw = input("action> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nDiscarding episode.")
            sys.exit(0)

        if not raw:
            continue

        if raw == "list":
            print_actions()
            continue

        if raw == "obs":
            ep = recorder.current_episode
            print(f"  obs: {obs.round(3).tolist()}")
            if ep:
                print(f"  steps so far: {len(ep)}  total reward: {ep.total_reward:.3f}")
            continue

        if raw.startswith("done"):
            parts   = raw.split()
            outcome = parts[1] if len(parts) > 1 else "unknown"
            if outcome not in ("success", "failure", "unknown"):
                print(f"  Outcome must be success / failure / unknown, got {outcome!r}")
                continue
            path = recorder.label_and_save(outcome=outcome)
            print(f"Saved → {path}")
            sys.exit(0)

        if raw in ("quit", "q"):
            print("Discarding episode.")
            sys.exit(0)

        try:
            action = int(raw)
        except ValueError:
            print(f"  Enter an action number 0–{N_ACTIONS - 1}, 'list', 'obs', 'done <label>', or 'quit'.")
            continue

        if not (0 <= action < N_ACTIONS):
            print(f"  Action must be 0–{N_ACTIONS - 1}")
            continue

        obs, reward, terminated, truncated, info = recorder.step(action)
        print(f"  ▶  {info['action_label']:<40} reward={reward:+.3f}  obs={obs.round(2).tolist()}")

        if terminated or truncated:
            reason = "goal reached" if terminated else "max steps"
            default = "success" if terminated else "failure"
            try:
                outcome = input(f"  Episode ended ({reason}). Label [{default}]: ").strip().lower() or default
            except (EOFError, KeyboardInterrupt):
                outcome = default
            path = recorder.label_and_save(outcome=outcome)
            print(f"Saved → {path}")
            sys.exit(0)


if __name__ == "__main__":
    main()
