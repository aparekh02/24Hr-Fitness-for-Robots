"""Demo-augmented policy training for CadenzaGo1Env.

Pipeline
────────
  1. Behavioural Cloning (BC) warm-start from recorded "success" demos.
  2. PPO fine-tuning with a demo-replay bonus reward.

The BC step initialises the PPO policy network with weights derived from
imitating human demonstrations, dramatically reducing the cold-start
exploration problem common in sparse-reward robot RL.

Usage:
    python train.py [--demos-dir demos/] [--bc-epochs 20] [--ppo-steps 200000]

Requirements:
    pip install stable-baselines3 torch gymnasium
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from cadenza_gym import ACTION_LABELS, CadenzaGo1Env, EpisodeBuffer, N_ACTIONS


# ── Behavioural Cloning ───────────────────────────────────────────────────────

class BCPolicy(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),  nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden,  hidden),  nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden,  n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_bc(
    demos: EpisodeBuffer,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 64,
) -> BCPolicy | None:
    obs_arr, act_arr = demos.as_arrays(outcome_filter="success")
    if len(obs_arr) == 0:
        print("  No success demos found — skipping BC warm-start.")
        return None

    X = torch.tensor(obs_arr, dtype=torch.float32)
    y = torch.tensor(act_arr, dtype=torch.long)
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)

    policy    = BCPolicy(obs_dim=X.shape[1], n_actions=N_ACTIONS)
    optimizer = optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            logits = policy(xb)
            loss   = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct    += (logits.argmax(1) == yb).sum().item()
            total      += len(yb)
        scheduler.step()
        if epoch % 5 == 0 or epoch == epochs:
            acc = correct / total * 100
            print(f"  BC epoch {epoch:>3}/{epochs}  loss={total_loss/len(loader):.4f}  acc={acc:.1f}%")

    return policy


# ── Demo-replay callback ──────────────────────────────────────────────────────

class DemoReplayCallback(BaseCallback):
    """Adds a bonus reward whenever the agent mirrors a demo action."""

    def __init__(self, demos: EpisodeBuffer, bonus: float = 0.25, verbose: int = 0):
        super().__init__(verbose)
        self.demos = demos
        self.bonus = bonus
        self._rng  = np.random.default_rng(42)

    def _on_step(self) -> bool:
        if len(self.demos) == 0:
            return True
        try:
            _, demo_action = self.demos.sample_step(outcome_filter="success", rng=self._rng)
        except ValueError:
            return True
        actions = self.locals.get("actions", [])
        rewards = self.locals.get("rewards")
        if rewards is not None:
            for i, act in enumerate(actions):
                if act == demo_action:
                    rewards[i] += self.bonus
        return True


# ── Weight transfer ────────────────────────────────────────────────────────────

def transfer_bc_weights(ppo_model: PPO, bc_policy: BCPolicy) -> int:
    """Copy BC MLP weights into PPO policy net layers. Returns transferred layer count."""
    transferred = 0
    try:
        ppo_layers = [
            m for m in ppo_model.policy.mlp_extractor.policy_net
            if isinstance(m, nn.Linear)
        ]
        bc_layers = [m for m in bc_policy.net if isinstance(m, nn.Linear)]
        with torch.no_grad():
            for ppo_l, bc_l in zip(ppo_layers, bc_layers):
                if ppo_l.weight.shape == bc_l.weight.shape:
                    ppo_l.weight.copy_(bc_l.weight)
                    ppo_l.bias.copy_(bc_l.bias)
                    transferred += 1
    except Exception:
        pass
    return transferred


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train a cadenza Go1 policy")
    parser.add_argument("--demos-dir",  default="demos",              type=Path)
    parser.add_argument("--bc-epochs",  default=20,                   type=int)
    parser.add_argument("--ppo-steps",  default=200_000,              type=int)
    parser.add_argument("--goal",       default=5.0,                  type=float)
    parser.add_argument("--save-path",  default="cadenza_policy",     type=str)
    parser.add_argument("--demo-bonus", default=0.25,                 type=float)
    parser.add_argument("--no-bc",      action="store_true")
    args = parser.parse_args()

    # ── Load demos ────────────────────────────────────────────────────────────
    demos = EpisodeBuffer(args.demos_dir)
    print(f"Demos loaded: {demos}")
    s = demos.summary()
    obs_arr, _ = demos.as_arrays("success")
    print(f"  Success steps available for BC: {len(obs_arr)}")

    # ── BC warm-start ─────────────────────────────────────────────────────────
    bc_policy = None
    if not args.no_bc:
        print("\n── Behavioural Cloning ─────────────────────────────────────")
        bc_policy = run_bc(demos, epochs=args.bc_epochs)

    # ── PPO fine-tuning ───────────────────────────────────────────────────────
    print("\n── PPO Fine-tuning ─────────────────────────────────────────")
    env      = DummyVecEnv([lambda: CadenzaGo1Env(goal_distance_m=args.goal, max_steps=50)])
    callback = DemoReplayCallback(demos, bonus=args.demo_bonus)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        learning_rate=3e-4,
        ent_coef=0.01,
        clip_range=0.2,
        policy_kwargs={"net_arch": [256, 256]},
    )

    if bc_policy is not None:
        n = transfer_bc_weights(model, bc_policy)
        print(f"  BC weights transferred: {n} layers")

    model.learn(total_timesteps=args.ppo_steps, callback=callback, progress_bar=True)

    save_path = f"{args.save_path}.zip"
    model.save(args.save_path)
    print(f"\nModel saved → {save_path}")

    # ── Quick eval ────────────────────────────────────────────────────────────
    print("\n── Evaluation (5 episodes) ─────────────────────────────────")
    eval_env   = CadenzaGo1Env(goal_distance_m=args.goal, max_steps=50)
    ep_rewards = []
    for _ in range(5):
        obs, _ = eval_env.reset()
        ep_r   = 0.0
        done   = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = eval_env.step(int(action))
            ep_r += r
            done  = term or trunc
        ep_rewards.append(ep_r)
    print(f"  Mean reward: {np.mean(ep_rewards):.2f} ± {np.std(ep_rewards):.2f}")
    eval_env.close()


if __name__ == "__main__":
    main()
