import copy
import torch
import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp

from pathlib import Path

from isaaclab.utils import configclass, noise
from isaaclab.assets import AssetBaseCfg, ArticulationCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.sensors import CameraCfg

from .scene_utils import (
    BinaryJointPositionZeroToOneActionCfg,
    build_dynamic_scene,
    build_random_scene,
)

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
        build_dynamic_scene(self, scene_name, DATA_PATH)

    def random_scene(self, objects: list[dict], table_center: tuple[float, float] = (0.5, 0.0),
                     robot_reach: float | None = None):
        build_random_scene(self, objects, table_center=table_center,
                          robot_reach=robot_reach, data_path=DATA_PATH)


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
            # Use per-robot table distance and reach
            info = _active_robot_info
            table_x = info.get("table_distance", 0.5)
            reach = info.get("reach")
            self.scene.random_scene(objects, table_center=(table_x, 0.0), robot_reach=reach)
