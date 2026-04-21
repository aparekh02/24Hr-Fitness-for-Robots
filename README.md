# cadenza-gym

![Python](https://img.shields.io/badge/python-3.10+-blue) ![License](https://img.shields.io/badge/license-Apache%202.0-green) ![cadenza-lab](https://img.shields.io/badge/cadenza--lab-latest-orange)

**cadenza-gym** bridges **human demonstrations and reinforcement learning** for the cadenza Go1. The idea is simple: instead of training a policy from scratch with random exploration, you **record action sequences** through a prompt, label them success or failure, then feed those demos to a **behavioural cloning warm-start** followed by PPO fine-tuning with a demo-replay bonus. The policy starts from what you showed it — not from zero. Each cadenza primitive is a discrete action, so the action space is grounded in real motor commands the robot already knows how to execute.

---

The visual demo shows the **full RL pipeline** side-by-side: a terminal panel tracks the current phase (Demo Replay → Policy Rollout), action label, step counter, and a scrolling action log — all composited alongside the live Go1 sim:

![demo](demo.gif)

## Install

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install cadenza-lab gymnasium numpy stable-baselines3 torch
```

---

## Workflow

### 1 — Record demos

```bash
mjpython record_demo.py --demos-dir demos/
```

Type action indices at the prompt to build an episode, then label it `success` or `failure`. Episodes are saved as JSON in `demos/`.

### 2 — Train

```bash
python train.py --demos-dir demos/ --bc-epochs 20 --ppo-steps 200000
```

Runs **behavioural cloning** on your success demos first, transfers those weights into the PPO policy network, then fine-tunes with a **demo-replay bonus reward**.

### 3 — Use the env directly

```python
from cadenza_gym import CadenzaGo1Env, MacroRecorder, EpisodeBuffer

# Plain gymnasium env
env = CadenzaGo1Env(goal_distance_m=5.0, max_steps=50)
obs, _ = env.reset()
obs, reward, terminated, truncated, info = env.step(8)  # walk_forward 1.5 m/s

# Record a session
recorder = MacroRecorder(env, save_dir="demos/")
obs, _ = recorder.reset()
recorder.step(8)
recorder.label_and_save("success")   # → demos/ep_0000_success.json

# Load saved demos
buf = EpisodeBuffer("demos/")
obs_arr, act_arr = buf.as_arrays(outcome_filter="success")  # numpy arrays for BC
```

---

## Spaces

| | |
|---|---|
| **Action** | `Discrete(22)` — all Go1 cadenza primitives |
| **Observation** | `Box(10,)` — `[x, y, z, roll, pitch, yaw, vx, vy, vz, gait_phase]` |

<details>
<summary>Full action list</summary>

| # | Action |
|---|---|
| 0 | stand |
| 1 | sit |
| 2 | lie_down |
| 3 | jump (low) |
| 4 | jump (high) |
| 5 | rear_up |
| 6 | shake_hand |
| 7 | walk_forward 0.8 m/s |
| 8 | walk_forward 1.5 m/s |
| 9 | walk_forward 2.2 m/s |
| 10 | walk_backward 0.8 m/s |
| 11 | trot_forward 1.5 m/s |
| 12 | trot_forward 2.5 m/s |
| 13 | crawl_forward |
| 14 | pace_forward |
| 15 | bound_forward |
| 16 | turn_left |
| 17 | turn_left ×2 |
| 18 | turn_right |
| 19 | turn_right ×2 |
| 20 | side_step_left |
| 21 | side_step_right |

</details>

---

## Training pipeline

```
Human demos ──► Behavioural Cloning
                   │  (cross-entropy on success steps)
                   ▼
             PPO fine-tuning
             + Demo-replay bonus
                   │
                   ▼
            cadenza_policy.zip
```

**BC weight transfer** seeds the PPO policy network before any RL rollouts, cutting cold-start exploration time significantly.

---

## API reference

| | |
|---|---|
| `CadenzaGo1Env` | `gymnasium.Env` wrapping cadenza Go1 — 22 discrete actions, 10-dim obs |
| `MacroRecorder` | Transparent env wrapper that records every `(obs, action, reward, done)` step |
| `EpisodeBuffer` | Loads demo JSONs; `as_arrays()` for BC, `sample_step()` for RL bonus |

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
