import copy
import torch
import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp

from pathlib import Path
from pxr import Usd, UsdPhysics

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
from isaaclab.utils import configclass, noise
from isaaclab.assets import AssetBaseCfg, ArticulationCfg, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.sensors import CameraCfg

DATA_PATH = Path(__file__).parent / "../../../assets/"

# Module-level robot info, set by EnvCfg.set_robot() before env creation.
_active_robot_info: dict | None = None


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Configuration for a customizable scene."""

    sphere_light = AssetBaseCfg(
        prim_path="/World/sphere",
        spawn=sim_utils.SphereLightCfg(intensity=5000),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -0.6, 0.7)),
    )

    # Robot is set dynamically via EnvCfg.set_robot()
    robot: ArticulationCfg | None = None

    external_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/external_cam",
        height=224,
        width=224,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.05, 0.57, 0.66), rot=(-0.393, -0.195, 0.399, 0.805), convention="opengl"
        ),
    )

    external_cam_2 = CameraCfg(
        prim_path="{ENV_REGEX_NS}/external_cam_2",
        height=224,
        width=224,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.05, -0.57, 0.66), rot=(0.805, 0.399, -0.195, -0.393), convention="opengl"
        ),
    )

    # Wrist cam is set dynamically via EnvCfg.set_robot() based on ee_link
    wrist_cam: CameraCfg | None = None

    def dynamic_scene(self, scene_name: str):
        environment_path = DATA_PATH / f"scene{scene_name}.usd"
        scene = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/scene",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(environment_path),
                    ),
                )
        self.scene = scene

        stage = Usd.Stage.Open(str(environment_path))
        scene_prim = stage.GetPrimAtPath("/World")
        children = scene_prim.GetChildren()

        for child in children:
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
                        init_state=RigidObjectCfg.InitialStateCfg(
                            pos=pos,
                            rot=rot,
                        ),
                    )
            setattr(self, name, asset)

    def random_scene(self, objects: list[dict]):
        TABLE_CENTER = (0.5, 0.0)

        # Spawn table in front of the robot
        self.table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/table",
            spawn=sim_utils.UsdFileCfg(usd_path=str(DATA_PATH / "table.usd")),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_CENTER[0], TABLE_CENTER[1], 0.0)),
        )

        # Post-process object positions: LLM gives x,y relative to table center
        # z = generous drop height; gravity + collision settle objects on the table
        DROP_HEIGHT = 1.0
        for obj in objects:
            pos = obj.get("position", [0, 0])
            lx = float(pos[0]) if len(pos) > 0 else 0.0
            ly = float(pos[1]) if len(pos) > 1 else 0.0
            lx = max(-0.15, min(0.15, lx))
            ly = max(-0.15, min(0.15, ly))
            obj["position"] = (TABLE_CENTER[0] + lx, TABLE_CENTER[1] + ly, DROP_HEIGHT)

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

        for obj in objects:
            obj["color"] = tuple(float(c) for c in obj["color"])
            obj["size"] = [float(s) for s in obj["size"]]
            obj["position"] = tuple(float(p) for p in obj["position"])
            rot = tuple(float(r) for r in obj.get("rotation", (1, 0, 0, 0)))
            print(f"Spawning object: {obj['name']} shape={obj['shape']} size={obj['size']} pos={obj['position']} color={obj['color']}")
            spawn_cfg = shape_map[obj["shape"]](obj)
            asset = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{obj['name']}",
                spawn=spawn_cfg,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=tuple(obj["position"]),
                    rot=rot,
                ),
            )
            setattr(self, obj["name"], asset)


class BinaryJointPositionZeroToOneAction(BinaryJointPositionAction):
    # override
    def process_actions(self, actions: torch.Tensor):
        # store the raw actions
        self._raw_actions[:] = actions
        # compute the binary mask
        if actions.dtype == torch.bool:
            # true: close, false: open
            binary_mask = actions == 0
        else:
            # true: close, false: open
            binary_mask = actions > 0.5
        # compute the command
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
    """Configuration for the binary joint position action term.

    See :class:`BinaryJointPositionAction` for more details.
    """

    class_type = BinaryJointPositionZeroToOneAction


@configclass
class ActionCfg:
    """Actions — populated dynamically by EnvCfg.set_robot()."""
    body: mdp.JointPositionActionCfg | None = None
    finger_joint: BinaryJointPositionZeroToOneActionCfg | None = None


def arm_joint_pos(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    robot = env.scene[asset_cfg.name]
    joint_names = _active_robot_info["arm_joint_names"]
    # get joint indices
    joint_indices = [
        i for i, name in enumerate(robot.data.joint_names) if name in joint_names
    ]
    joint_pos = robot.data.joint_pos[0, joint_indices]
    return joint_pos


def gripper_pos(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    robot = env.scene[asset_cfg.name]
    gripper_names = _active_robot_info["gripper_joint_names"]

    if not gripper_names:
        # No gripper — return a single zero
        return torch.zeros(1, device=robot.data.joint_pos.device)

    joint_indices = [
        i for i, name in enumerate(robot.data.joint_names) if name in gripper_names
    ]
    joint_pos = robot.data.joint_pos[0, joint_indices]

    # Rescale to 0-1 range
    gripper_open = _active_robot_info["gripper_open"]
    gripper_close = _active_robot_info["gripper_close"]
    span = gripper_close - gripper_open
    if abs(span) > 1e-6:
        joint_pos = (joint_pos - gripper_open) / span
    else:
        joint_pos = torch.zeros_like(joint_pos)

    return joint_pos


@configclass
class ObservationCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy."""

        arm_joint_pos = ObsTerm(func=arm_joint_pos)
        gripper_pos = ObsTerm(
            func=gripper_pos, noise=noise.GaussianNoiseCfg(std=0.05), clip=(0, 1)
        )
        external_cam = ObsTerm(
                func=mdp.observations.image,
                params={
                    "sensor_cfg": SceneEntityCfg("external_cam"),
                    "data_type": "rgb",
                    "normalize": False,
                    }
                )
        external_cam_2 = ObsTerm(
                func=mdp.observations.image,
                params={
                    "sensor_cfg": SceneEntityCfg("external_cam_2"),
                    "data_type": "rgb",
                    "normalize": False,
                    }
                )
        wrist_cam = ObsTerm(
                func=mdp.observations.image,
                params={
                    "sensor_cfg": SceneEntityCfg("wrist_cam"),
                    "data_type": "rgb",
                    "normalize": False,
                    }
                )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

@configclass
class CommandsCfg:
    """Command terms for the MDP."""


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

@configclass
class CurriculumCfg:
    """Curriculum configuration."""


@configclass
class EnvCfg(ManagerBasedRLEnvCfg):
    scene = SceneCfg(num_envs=1, env_spacing=7.0)

    observations = ObservationCfg()
    actions = ActionCfg()
    rewards = RewardsCfg()

    terminations = TerminationsCfg()
    commands = CommandsCfg()
    events = EventCfg()
    curriculum = CurriculumCfg()

    def __post_init__(self):
        self.episode_length_s = 30

        self.viewer.eye = (4.5, 0.0, 6.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)

        self.decimation = 8
        self.sim.dt = 1 / (15 * 8)
        self.sim.render_interval = self.decimation

        self.sim.physx.enable_ccd = True
        self.sim.physx.gpu_temp_buffer_capacity = 2**30
        self.sim.physx.gpu_heap_capacity = 2**30
        self.sim.physx.gpu_collision_stack_size = 2**30
        self.rerender_on_reset = True

    def set_robot(self, robot_name: str):
        """Configure the environment for a specific robot from the registry."""
        global _active_robot_info
        from sim_evals.robots import get_robot

        info = get_robot(robot_name)
        _active_robot_info = info

        # Deep-copy the robot ArticulationCfg and set prim_path
        robot_cfg = copy.deepcopy(info["cfg"])
        robot_cfg.prim_path = "{ENV_REGEX_NS}/robot"
        self.scene.robot = robot_cfg

        # Set up arm action
        self.actions.body = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=[info["arm_joint_pattern"]],
            preserve_order=True,
            use_default_offset=False,
        )

        # Set up gripper action (or None if no gripper)
        if info["gripper_joint_pattern"] is not None:
            first_gripper = info["gripper_joint_names"][0]
            self.actions.finger_joint = BinaryJointPositionZeroToOneActionCfg(
                asset_name="robot",
                joint_names=[info["gripper_joint_pattern"]],
                open_command_expr={first_gripper: info["gripper_open"]},
                close_command_expr={first_gripper: info["gripper_close"]},
            )
        else:
            self.actions.finger_joint = None

        # Set up wrist cam on the ee_link
        ee_link = info["ee_link"]
        self.scene.wrist_cam = CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/robot/{ee_link}/wrist_cam",
            height=224,
            width=224,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=2.8,
                focus_distance=28.0,
                horizontal_aperture=5.376,
                vertical_aperture=3.024,
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.011, -0.031, -0.074), rot=(-0.420, 0.570, 0.576, -0.409), convention="opengl"
            ),
        )

        print(f"Robot configured: {robot_name} (arm: {len(info['arm_joint_names'])} DOF, "
              f"gripper: {len(info['gripper_joint_names'])} joints, ee: {ee_link})")

    def set_scene(self, scene_input):
        if isinstance(scene_input, int):
            self.scene.dynamic_scene(str(scene_input))
        else:
            from sim_evals.scene_gen import parse_prompt
            robot_name, objects = parse_prompt(scene_input)
            self.set_robot(robot_name)
            self.scene.random_scene(objects)
