# Fix import path and lazy-load robot configs

**Date:** 2026-02-15
**Status:** Implemented

## Context

Steps 1-5 from the previous plan were implemented. When running:
```bash
python set_env.py --env CUSTOMIZE --prompt "use a franka to put the cube in the bowl"
```
we get:
```
ModuleNotFoundError: No module named 'isaaclab_assets.isaaclab_assets'
```

**Root cause:** `isaaclab_assets` is NOT a top-level pip package. It lives at `.venv/.../isaaclab/source/isaaclab_assets/` and gets added to `sys.path` by the AppLauncher at startup. After that, the correct import is `from isaaclab_assets.robots import ...` — NOT `from isaaclab_assets.isaaclab_assets.robots import ...`.

Additionally, `scene_gen.py` imports `from sim_evals.robots import available_robots` at module level, which triggers the heavy isaaclab_assets import. This should be separated: `available_robots()` should work without loading configs, and configs should load lazily.

---

## Plan

### Fix 1: Correct import path + lazy-load in `src/sim_evals/robots.py`

- Change import from `isaaclab_assets.isaaclab_assets.robots` → `isaaclab_assets.robots`
- Move the config imports inside a `_build_registry()` function that runs lazily on first `get_robot()` call
- Keep `available_robots()` returning a static list of names (no config import needed)
- Keep `_ALIASES` and `get_robot()` as-is, just have `get_robot()` trigger lazy init

```python
# Module-level: only store joint info (no isaaclab imports)
_ROBOT_SPECS = {
    "franka": {
        "cfg_import": ("isaaclab_assets.robots", "FRANKA_PANDA_HIGH_PD_CFG"),
        "arm_joint_names": [...],
        ...
    },
    ...
}

_registry_built = False

def _build_registry():
    """Lazily import robot configs (requires IsaacLab to be initialized)."""
    global _registry_built
    if _registry_built:
        return
    for name, spec in _ROBOT_SPECS.items():
        module_path, attr = spec["cfg_import"]
        mod = importlib.import_module(module_path)
        spec["cfg"] = getattr(mod, attr)
    _registry_built = True

def get_robot(name):
    _build_registry()
    ...
```

### Fix 2: Remove module-level import in `src/sim_evals/scene_gen.py`

- Remove `from sim_evals.robots import available_robots` at module top
- Hardcode the robot names directly in `SYSTEM_PROMPT` (they're static and rarely change)
- This avoids triggering any isaaclab imports when scene_gen.py is loaded

---

## Files modified

| File | Change |
|------|--------|
| `src/sim_evals/robots.py` | Fix import path, lazy-load configs |
| `src/sim_evals/scene_gen.py` | Remove robots import, hardcode robot names in prompt |

---

## Verification

```bash
python set_env.py --env CUSTOMIZE --prompt "use a franka to put the cube in the bowl"
```
Should load without `ModuleNotFoundError` and configure the Franka robot with scene objects.
