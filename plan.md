# Agent-Sim Pipeline: Data Collection + Policy Deployment

## Context

agent_sim is a robot simulation framework built on Isaac Lab / Isaac Sim. The user is building a full pipeline:
1. **Env generation** from human description — done (set_env.py + scene_gen.py)
2. **Data collection** in lerobot format — **NOT DONE**
3. **Training** with lerobot — done (separate env)
4. **Policy deployment** (trained models) — **NOT DONE**
5. **Pre-trained policy deployment** (e.g., pi0.5-droid via openpi) — partially done in sim-evals, **NOT in agent_sim**

The data collection will use cuRobo-based planning (provided by others) — we write mock functions for now. Deployment uses a policy server pattern (WebSocket). Everything will eventually be behind a UI.

### Key constraint
lerobot and isaacsim have conflicting dependencies (`packaging==23.0` vs `>=24.2`, `torchvision` version mismatch). We'll import lerobot's dataset module via sys.path from the local source at `/home/jihai/workspace/lerobot/src/`.

---

## Plan

### Step 1: Import lerobot dataset module via sys.path

Add a utility to safely import lerobot's dataset module without installing it as a dependency.

**New file:** `src/sim_evals/utils/lerobot_compat.py`
```python
import sys
sys.path.insert(0, "/home/jihai/workspace/lerobot/src")
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa
```

We'll test if this import works in the isaacsim env. If there are transitive import issues, we'll address them.

### Step 2: Create the data collection module

**New file:** `src/sim_evals/data_collection.py`

Responsibilities:
- Wraps an Isaac Lab DROID env and collects demonstration episodes
- Uses `LeRobotDataset.create()` / `add_frame()` / `save_episode()` API
- Defines features matching the DROID env observations:
  - `observation.images.exterior_cam` — 224x224x3 RGB
  - `observation.images.exterior_cam_2` — 224x224x3 RGB
  - `observation.images.wrist_cam` — 224x224x3 RGB
  - `observation.state` — 8-dim (7 arm joints + 1 gripper)
  - `action` — 8-dim (7 arm joint deltas + 1 gripper)
- Mock `get_action(obs, instruction)` function that returns zero actions (placeholder for cuRobo planner integration)
- Episode loop: reset → step with planner actions → save_episode
- Support resume (load existing dataset)

### Step 3: Create data collection script

**New file:** `collect_data.py` (root level, alongside set_env.py)

CLI interface:
```bash
python collect_data.py --episodes 10 --scene 1 --headless --repo-id user/my_dataset
python collect_data.py --episodes 5 --prompt "put the cube in the bowl" --repo-id user/my_dataset
```

Flow:
1. Launch Isaac Sim + DROID env (same pattern as set_env.py)
2. Create or resume LeRobotDataset
3. For each episode: reset env → run planner → add_frame per step → save_episode
4. Finalize dataset

### Step 4: Bring inference client into agent_sim

Copy from sim-evals (already working code):
- **Copy:** `sim-evals/src/sim_evals/inference/` → `agent_sim/src/sim_evals/inference/`
  - `abstract_client.py` — base InferenceClient interface
  - `droid_jointpos.py` — WebSocket client for openpi policy server

### Step 5: Create policy deployment script

**New file:** `run_eval.py` (adapted from sim-evals/run_eval.py)

This handles both pre-trained policies (pi0.5-droid via openpi) and custom lerobot-trained models served via a policy server.

CLI interface:
```bash
# Deploy pre-trained pi0.5-droid
python run_eval.py --episodes 10 --scene 1 --headless --host localhost --port 8000

# Deploy with custom prompt
python run_eval.py --prompt "put the cube in the bowl" --host localhost --port 8000
```

Flow:
1. Launch Isaac Sim + DROID env
2. Connect to policy server via WebSocket
3. Run episode loop: obs → infer → step → record video
4. Save episode videos to `runs/YYYY-MM-DD/HH-MM-SS/`

### Step 6: Create lerobot model server script

**New file:** `serve_lerobot_policy.py`

A lightweight WebSocket server that loads a lerobot-trained model and serves actions. This runs in a **separate environment** (lerobot venv) from the simulator.

- Loads a lerobot checkpoint
- Accepts observations via WebSocket (same protocol as openpi)
- Returns actions
- Compatible with the `DroidJointPosClient` in inference/

> Note: This script runs outside the isaacsim env, so it can freely import lerobot.

---

## Files to create/modify

| File | Action | Purpose |
|------|--------|---------|
| `src/sim_evals/utils/lerobot_compat.py` | Create | sys.path import helper for lerobot |
| `src/sim_evals/data_collection.py` | Create | Data collection logic with LeRobotDataset API |
| `collect_data.py` | Create | CLI script for data collection |
| `src/sim_evals/inference/__init__.py` | Copy from sim-evals | Package init |
| `src/sim_evals/inference/abstract_client.py` | Copy from sim-evals | Base inference client |
| `src/sim_evals/inference/droid_jointpos.py` | Copy from sim-evals | WebSocket policy client |
| `run_eval.py` | Create (adapted from sim-evals) | Policy deployment + evaluation |
| `serve_lerobot_policy.py` | Create | Serve lerobot model as WebSocket policy server |
| `pyproject.toml` | Modify | Add openpi-client dependency |

---

## Verification

1. **Data collection**: `python collect_data.py --episodes 2 --scene 1 --headless --repo-id test/droid_demo` → produces lerobot v3.0 compatible dataset
2. **Pre-trained policy**: Start openpi server → `python run_eval.py --episodes 1 --scene 1 --headless` → completes episode, saves video
3. **Lerobot model**: `python serve_lerobot_policy.py --checkpoint path/to/model` (in lerobot env) + `python run_eval.py --episodes 1 --scene 1` (in isaacsim env) → completes episode
