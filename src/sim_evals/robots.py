"""Robot registry for configurable environment selection.

Maps robot names to their IsaacLab configurations, joint patterns,
gripper info, and end-effector links.
"""

import importlib

ROBOT_REGISTRY = {
    "franka": {
        "cfg_import": ("isaaclab_assets.robots", "FRANKA_PANDA_HIGH_PD_CFG"),
        "arm_joint_names": [
            "panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
            "panda_joint5", "panda_joint6", "panda_joint7",
        ],
        "arm_joint_pattern": "panda_joint.*",
        "gripper_joint_names": ["panda_finger_joint1", "panda_finger_joint2"],
        "gripper_joint_pattern": "panda_finger_joint.*",
        "gripper_open": 0.04,
        "gripper_close": 0.0,
        "ee_link": "panda_hand",
        "table_distance": 0.50,
        "reach": 0.85,
    },
    "ur10": {
        "cfg_import": ("isaaclab_assets.robots", "UR10_CFG"),
        "arm_joint_names": [
            "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
        ],
        "arm_joint_pattern": ".*",
        "gripper_joint_names": [],
        "gripper_joint_pattern": None,
        "gripper_open": None,
        "gripper_close": None,
        "ee_link": "ee_link",
        "table_distance": 0.65,
        "reach": 1.30,
    },
    "kinova_7dof": {
        "cfg_import": ("isaaclab_assets.robots", "KINOVA_JACO2_N7S300_CFG"),
        "arm_joint_names": [
            "j2n7s300_joint_1", "j2n7s300_joint_2", "j2n7s300_joint_3",
            "j2n7s300_joint_4", "j2n7s300_joint_5", "j2n7s300_joint_6",
            "j2n7s300_joint_7",
        ],
        "arm_joint_pattern": ".*_joint_[1-7]",
        "gripper_joint_names": [
            "j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2",
            "j2n7s300_joint_finger_3",
        ],
        "gripper_joint_pattern": ".*_finger_[1-3]",
        "gripper_open": 0.0,
        "gripper_close": 1.3,
        "ee_link": "j2n7s300_end_effector",
        "table_distance": 0.50,
        "reach": 0.90,
    },
    "kinova_6dof": {
        "cfg_import": ("isaaclab_assets.robots", "KINOVA_JACO2_N6S300_CFG"),
        "arm_joint_names": [
            "j2n6s300_joint_1", "j2n6s300_joint_2", "j2n6s300_joint_3",
            "j2n6s300_joint_4", "j2n6s300_joint_5", "j2n6s300_joint_6",
        ],
        "arm_joint_pattern": ".*_joint_[1-6]",
        "gripper_joint_names": [
            "j2n6s300_joint_finger_1", "j2n6s300_joint_finger_2",
            "j2n6s300_joint_finger_3",
        ],
        "gripper_joint_pattern": ".*_finger_[1-3]",
        "gripper_open": 0.0,
        "gripper_close": 1.3,
        "ee_link": "j2n6s300_end_effector",
        "table_distance": 0.50,
        "reach": 0.90,
    },
    "kinova_gen3": {
        "cfg_import": ("isaaclab_assets.robots", "KINOVA_GEN3_N7_CFG"),
        "arm_joint_names": [
            "joint_1", "joint_2", "joint_3", "joint_4",
            "joint_5", "joint_6", "joint_7",
        ],
        "arm_joint_pattern": "joint_[1-7]",
        "gripper_joint_names": [],
        "gripper_joint_pattern": None,
        "gripper_open": None,
        "gripper_close": None,
        "ee_link": "EndEffector_Link",
        "table_distance": 0.50,
        "reach": 0.90,
    },
    "sawyer": {
        "cfg_import": ("isaaclab_assets.robots", "SAWYER_CFG"),
        "arm_joint_names": [
            "right_j0", "right_j1", "right_j2", "right_j3",
            "right_j4", "right_j5", "right_j6",
        ],
        "arm_joint_pattern": "right_j[0-6]",
        "gripper_joint_names": [],
        "gripper_joint_pattern": None,
        "gripper_open": None,
        "gripper_close": None,
        "ee_link": "right_hand",
        "table_distance": 0.60,
        "reach": 1.26,
    },
}

# Aliases for common alternative names
_ALIASES = {
    "panda": "franka",
    "franka_panda": "franka",
    "universal_robots": "ur10",
    "ur": "ur10",
    "kinova_jaco2_7dof": "kinova_7dof",
    "kinova_jaco2_6dof": "kinova_6dof",
    "kinova_gen3_n7": "kinova_gen3",
    "jaco": "kinova_7dof",
}

_registry_built = False


def _build_registry():
    """Lazily import robot configs (requires IsaacLab to be initialized)."""
    global _registry_built
    if _registry_built:
        return
    for spec in ROBOT_REGISTRY.values():
        module_path, attr = spec.pop("cfg_import")
        mod = importlib.import_module(module_path)
        spec["cfg"] = getattr(mod, attr)
    _registry_built = True


def get_robot(name: str) -> dict:
    """Look up a robot by name (case-insensitive, supports aliases).

    Returns a copy of the registry entry so callers can modify it freely.
    """
    key = name.lower().strip()
    key = _ALIASES.get(key, key)
    if key not in ROBOT_REGISTRY:
        available = sorted(set(list(ROBOT_REGISTRY.keys()) + list(_ALIASES.keys())))
        raise ValueError(
            f"Unknown robot '{name}'. Available robots: {available}"
        )
    _build_registry()
    return dict(ROBOT_REGISTRY[key])


def available_robots() -> list[str]:
    """Return list of primary robot names."""
    return list(ROBOT_REGISTRY.keys())
