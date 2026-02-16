"""Shared scene generation utilities for DROID and CUSTOMIZE environments.

Provides:
- build_random_scene / build_dynamic_scene — configure scene from LLM output or USD files
- resolve_overlaps — post-process object positions to prevent physics explosions
- settle_objects — step physics until dropped objects come to rest
- BinaryJointPositionZeroToOneAction — binary gripper action with 0-1 input range
"""

import math
import torch
import isaaclab.sim as sim_utils

from pathlib import Path
from pxr import Usd, UsdPhysics

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
from isaaclab.utils import configclass
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

DATA_PATH = Path(__file__).parent / "../../../assets/"


# ---------------------------------------------------------------------------
# Binary gripper action (shared between DROID and CUSTOMIZE)
# ---------------------------------------------------------------------------

class BinaryJointPositionZeroToOneAction(BinaryJointPositionAction):
    """Binary joint action that interprets >0.5 as close, <=0.5 as open."""

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if actions.dtype == torch.bool:
            binary_mask = actions == 0
        else:
            binary_mask = actions > 0.5
        self._processed_actions = torch.where(
            binary_mask, self._close_command, self._open_command
        )
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._clip[:, :, 0],
                max=self._clip[:, :, 1],
            )


@configclass
class BinaryJointPositionZeroToOneActionCfg(BinaryJointPositionActionCfg):
    """Configuration for BinaryJointPositionZeroToOneAction."""
    class_type = BinaryJointPositionZeroToOneAction


# ---------------------------------------------------------------------------
# Object overlap resolution
# ---------------------------------------------------------------------------

def resolve_overlaps(
    objects: list[dict],
    min_separation: float = 0.05,
    max_iterations: int = 50,
) -> list[dict]:
    """Nudge overlapping objects apart so PhysX doesn't explode them.

    Operates on objects whose ``position`` is a 2-element [x, y] list
    relative to table center (before world-space transform).
    """
    if len(objects) < 2:
        return objects

    def _radius(obj):
        shape = obj.get("shape", "cube")
        size = obj.get("size", [0.04])
        if shape == "sphere":
            return size[0]
        elif shape in ("cylinder", "cone", "capsule"):
            return size[0]
        elif shape == "cube":
            return max(size[0], size[1]) / 2.0 if len(size) >= 2 else size[0] / 2.0
        return 0.04

    positions = [[obj["position"][0], obj["position"][1]] for obj in objects]
    radii = [_radius(obj) for obj in objects]

    for _ in range(max_iterations):
        moved = False
        for i in range(len(objects)):
            for j in range(i + 1, len(objects)):
                dx = positions[j][0] - positions[i][0]
                dy = positions[j][1] - positions[i][1]
                dist = math.sqrt(dx * dx + dy * dy)
                required = radii[i] + radii[j] + min_separation
                if dist < required:
                    if dist > 1e-6:
                        overlap = required - dist
                        nx, ny = dx / dist, dy / dist
                        positions[i][0] -= nx * overlap / 2
                        positions[i][1] -= ny * overlap / 2
                        positions[j][0] += nx * overlap / 2
                        positions[j][1] += ny * overlap / 2
                    else:
                        positions[j][0] += required
                    moved = True
        if not moved:
            break

    for idx, obj in enumerate(objects):
        obj["position"] = [
            max(-0.15, min(0.15, positions[idx][0])),
            max(-0.15, min(0.15, positions[idx][1])),
        ]
    return objects


# ---------------------------------------------------------------------------
# Scene builders
# ---------------------------------------------------------------------------

def build_dynamic_scene(scene_cfg, scene_name: str, data_path: Path | None = None):
    """Load a pre-built USD scene and register its rigid bodies on *scene_cfg*."""
    data_path = data_path or DATA_PATH
    environment_path = data_path / f"scene{scene_name}.usd"

    scene_cfg.scene = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/scene",
        spawn=sim_utils.UsdFileCfg(usd_path=str(environment_path)),
    )

    stage = Usd.Stage.Open(str(environment_path))
    scene_prim = stage.GetPrimAtPath("/World")

    for child in scene_prim.GetChildren():
        if not UsdPhysics.RigidBodyAPI(child):
            continue
        name = child.GetName()
        print(f"Found rigid body: {name}")
        pos = child.GetAttribute("xformOp:translate").Get()
        rot = child.GetAttribute("xformOp:orient").Get()
        rot = (rot.GetReal(), rot.GetImaginary()[0], rot.GetImaginary()[1], rot.GetImaginary()[2])
        asset = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/scene/{name}",
            spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
        )
        setattr(scene_cfg, name, asset)


def build_random_scene(
    scene_cfg,
    objects: list[dict],
    table_center: tuple[float, float] = (0.5, 0.0),
    drop_height: float = 1.0,
    robot_reach: float | None = None,
    data_path: Path | None = None,
) -> list[str]:
    """Spawn a table and LLM-generated objects on *scene_cfg*.

    Returns the list of spawned object attribute names (for settling).
    """
    data_path = data_path or DATA_PATH

    # Spawn table
    scene_cfg.table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/table",
        spawn=sim_utils.UsdFileCfg(usd_path=str(data_path / "table.usd")),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(table_center[0], table_center[1], 0.0)),
    )

    # Resolve overlaps before positioning
    objects = resolve_overlaps(objects)

    # Convert relative positions to world-space (with drop height)
    for obj in objects:
        pos = obj.get("position", [0, 0])
        lx = max(-0.15, min(0.15, float(pos[0]) if len(pos) > 0 else 0.0))
        ly = max(-0.15, min(0.15, float(pos[1]) if len(pos) > 1 else 0.0))
        obj["position"] = (table_center[0] + lx, table_center[1] + ly, drop_height)

    # Reachability warning
    if robot_reach is not None:
        for obj in objects:
            ox, oy, _ = obj["position"]
            dist = math.sqrt(ox * ox + oy * oy)
            if dist > robot_reach * 0.9:
                print(
                    f"Warning: object '{obj.get('name', '?')}' at ({ox:.2f},{oy:.2f}) "
                    f"may be outside robot reach ({robot_reach:.2f}m)"
                )

    shape_map = {
        "cube": lambda o: sim_utils.CuboidCfg(
            size=tuple(o["size"]),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(o["color"])),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        "sphere": lambda o: sim_utils.SphereCfg(
            radius=o["size"][0],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(o["color"])),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        "cylinder": lambda o: sim_utils.CylinderCfg(
            radius=o["size"][0],
            height=o["size"][1],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(o["color"])),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        "cone": lambda o: sim_utils.ConeCfg(
            radius=o["size"][0],
            height=o["size"][1],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(o["color"])),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        "capsule": lambda o: sim_utils.CapsuleCfg(
            radius=o["size"][0],
            height=o["size"][1],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(o["color"])),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
    }

    spawned_names = []
    for obj in objects:
        obj["color"] = tuple(float(c) for c in obj["color"])
        obj["size"] = [float(s) for s in obj["size"]]
        obj["position"] = tuple(float(p) for p in obj["position"])
        rot = tuple(float(r) for r in obj.get("rotation", (1, 0, 0, 0)))

        print(f"Spawning object: {obj['name']} shape={obj['shape']} "
              f"size={obj['size']} pos={obj['position']} color={obj['color']}")

        spawn_cfg = shape_map[obj["shape"]](obj)
        asset = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{obj['name']}",
            spawn=spawn_cfg,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(obj["position"]), rot=rot),
        )
        setattr(scene_cfg, obj["name"], asset)
        spawned_names.append(obj["name"])

    scene_cfg._spawned_object_names = spawned_names
    return spawned_names


# ---------------------------------------------------------------------------
# Physics settling
# ---------------------------------------------------------------------------

def settle_objects(env, max_steps: int = 200, vel_threshold: float = 0.01):
    """Step physics until all spawned rigid bodies come to rest.

    Call after env.reset() for LLM-generated scenes where objects are dropped
    from a height and need to settle on the table before observations are valid.

    Args:
        env: The unwrapped ManagerBasedRLEnv instance.
        max_steps: Maximum number of physics steps before giving up.
        vel_threshold: Maximum linear velocity (m/s) to consider settled.
    """
    scene_cfg = env.cfg.scene
    object_names = getattr(scene_cfg, "_spawned_object_names", [])
    if not object_names:
        return

    # Find which object names actually exist as rigid objects in the scene
    tracked = []
    for name in object_names:
        if hasattr(env.scene, name):
            tracked.append(name)

    if not tracked:
        return

    step_batch = 4
    for i in range(0, max_steps, step_batch):
        for _ in range(step_batch):
            env.sim.step(render=False)
        # Update scene data
        env.scene.update(dt=env.cfg.sim.dt * step_batch)

        all_settled = True
        for name in tracked:
            obj = env.scene[name]
            lin_vel = obj.data.body_lin_vel_w
            if lin_vel.abs().max().item() > vel_threshold:
                all_settled = False
                break
        if all_settled:
            print(f"Objects settled after {i + step_batch} physics steps")
            return

    print(f"Warning: objects may not have fully settled after {max_steps} steps")
