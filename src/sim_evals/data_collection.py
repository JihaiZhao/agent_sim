"""
Data collection module for DROID environments using LeRobotDataset v3.0.

Collects demonstration episodes from Isaac Lab DROID environments and stores
them in lerobot format. Uses a mock planner (placeholder for cuRobo integration).
"""

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

from sim_evals.utils.lerobot_compat import LeRobotDataset

# Dataset features matching the DROID environment observations
DROID_FEATURES = {
    "observation.images.exterior_cam": {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.images.exterior_cam_2": {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.images.wrist_cam": {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": None,
    },
    "action": {
        "dtype": "float32",
        "shape": (8,),
        "names": None,
    },
}

FPS = 15  # Matches env control frequency (sim dt=1/120, decimation=8 → 15 Hz)


def get_action(obs: dict, instruction: str) -> np.ndarray:
    """Mock planner that returns zero actions.

    Placeholder for cuRobo-based motion planning integration.

    Args:
        obs: Current observation dict from the environment.
        instruction: Task instruction string.

    Returns:
        8-dim action array (7 arm joint deltas + 1 gripper).
    """
    return np.zeros(8, dtype=np.float32)


def extract_obs(obs: dict) -> dict:
    """Extract observation data from the environment obs dict.

    Args:
        obs: Raw observation dict from gym env (obs["policy"][...]).

    Returns:
        Dict with numpy arrays ready for LeRobotDataset.add_frame().
    """
    policy = obs["policy"]
    arm_joints = policy["arm_joint_pos"][0].cpu().numpy()    # (7,)
    gripper = policy["gripper_pos"][0].cpu().numpy()          # (1,)
    state = np.concatenate([arm_joints, gripper])             # (8,)

    exterior_cam = policy["external_cam"][0].cpu().numpy()    # (224, 224, 3)
    exterior_cam_2 = policy["external_cam_2"][0].cpu().numpy()  # (224, 224, 3)
    wrist_cam = policy["wrist_cam"][0].cpu().numpy()          # (224, 224, 3)

    return {
        "observation.state": state,
        "observation.images.exterior_cam": exterior_cam,
        "observation.images.exterior_cam_2": exterior_cam_2,
        "observation.images.wrist_cam": wrist_cam,
    }


def create_dataset(
    repo_id: str,
    root: str | Path | None = None,
    robot_type: str = "franka_robotiq",
    image_writer_threads: int = 4,
) -> LeRobotDataset:
    """Create a new LeRobotDataset for DROID data collection.

    Args:
        repo_id: HuggingFace-style repo ID (e.g., "user/my_dataset").
        root: Local directory for dataset storage. Defaults to ~/.cache/huggingface/lerobot/.
        robot_type: Robot type identifier.
        image_writer_threads: Number of threads for async image writing.

    Returns:
        A new LeRobotDataset instance ready for recording.
    """
    kwargs = dict(
        repo_id=repo_id,
        fps=FPS,
        features=DROID_FEATURES,
        robot_type=robot_type,
        use_videos=True,
        image_writer_threads=image_writer_threads,
    )
    if root is not None:
        kwargs["root"] = root
    return LeRobotDataset.create(**kwargs)


def load_dataset(
    repo_id: str,
    root: str | Path | None = None,
    image_writer_threads: int = 4,
) -> LeRobotDataset:
    """Load an existing LeRobotDataset to resume data collection.

    Args:
        repo_id: HuggingFace-style repo ID.
        root: Local directory where dataset is stored.
        image_writer_threads: Number of threads for async image writing.

    Returns:
        Existing LeRobotDataset instance ready for appending episodes.
    """
    kwargs = dict(
        repo_id=repo_id,
        image_writer_threads=image_writer_threads,
    )
    if root is not None:
        kwargs["root"] = root
    return LeRobotDataset(**kwargs)


def collect_episodes(
    env,
    dataset: LeRobotDataset,
    instruction: str,
    num_episodes: int = 1,
    planner_fn=None,
) -> LeRobotDataset:
    """Collect demonstration episodes and save to dataset.

    Args:
        env: Gymnasium DROID environment.
        dataset: LeRobotDataset to record into.
        instruction: Task instruction string.
        num_episodes: Number of episodes to collect.
        planner_fn: Callable(obs, instruction) -> action. Defaults to get_action.

    Returns:
        The dataset with new episodes appended.
    """
    if planner_fn is None:
        planner_fn = get_action

    max_steps = env.env.max_episode_length

    with torch.no_grad():
        for ep in range(num_episodes):
            obs, _ = env.reset()

            for step in tqdm(range(max_steps), desc=f"Episode {ep + 1}/{num_episodes}"):
                obs_data = extract_obs(obs)
                action = planner_fn(obs, instruction)

                frame = {
                    **obs_data,
                    "action": action,
                    "task": instruction,
                }
                dataset.add_frame(frame)

                action_tensor = torch.tensor(action)[None]
                obs, _, term, trunc, _ = env.step(action_tensor)
                if term or trunc:
                    break

            dataset.save_episode()
            print(f"Saved episode {ep + 1}/{num_episodes}")

    return dataset
