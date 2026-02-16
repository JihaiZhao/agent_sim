"""
Deploy a policy (pre-trained or custom lerobot-trained) on a DROID environment.

Connects to a policy server via WebSocket and runs evaluation episodes.
Works with both openpi (pi0.5-droid) and custom lerobot model servers.

Usage:

    # Deploy pre-trained pi0.5-droid (openpi server on localhost:8000)
    python run_eval.py --episodes 10 --scene 1 --headless --host localhost --port 8000

    # Deploy with custom prompt
    python run_eval.py --prompt "put the cube in the bowl" --host localhost --port 8000

    # Deploy custom lerobot model (served via serve_lerobot_policy.py)
    python run_eval.py --episodes 5 --scene 1 --host localhost --port 8001
"""

import tyro
import argparse
import gymnasium as gym
import torch
import cv2
import mediapy
from datetime import datetime
from pathlib import Path
from tqdm import tqdm


def main(
    episodes: int = 10,
    headless: bool = True,
    scene: int = 1,
    prompt: str | None = None,
    host: str = "localhost",
    port: int = 8000,
):
    # Launch omniverse app (must happen before IsaacLab imports)
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Run policy evaluation on DROID env.")
    AppLauncher.add_app_launcher_args(parser)
    args_cli, _ = parser.parse_known_args()
    args_cli.enable_cameras = True
    args_cli.headless = headless
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    # IsaacLab imports after app launch
    import sim_evals.environments  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from sim_evals.inference.droid_jointpos import Client as DroidJointPosClient

    # Configure environment
    env_cfg = parse_env_cfg(
        "DROID",
        device=args_cli.device,
        num_envs=1,
        use_fabric=True,
    )
    instruction = None
    if prompt is not None:
        instruction = prompt
        env_cfg.set_scene(prompt)
    else:
        match scene:
            case 1:
                instruction = "put the cube in the bowl"
            case 2:
                instruction = "put the can in the mug"
            case 3:
                instruction = "put banana in the bin"
            case _:
                raise ValueError(f"Scene {scene} not supported")
        env_cfg.set_scene(scene)

    env = gym.make("DROID", cfg=env_cfg)
    obs, _ = env.reset()
    # Settle dropped objects before starting (LLM-generated scenes only)
    if prompt is not None:
        from sim_evals.environments.scene_utils import settle_objects
        settle_objects(env.unwrapped)
    obs, _ = env.reset()  # Second reset for RTX sensor warmup

    # Connect to policy server
    client = DroidJointPosClient(remote_host=host, remote_port=port)
    print(f"Connected to policy server at {host}:{port}")

    # Create video output directory
    video_dir = Path("runs") / datetime.now().strftime("%Y-%m-%d") / datetime.now().strftime("%H-%M-%S")
    video_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving videos to {video_dir}")

    max_steps = env.env.max_episode_length

    with torch.no_grad():
        for ep in range(episodes):
            video = []
            for _ in tqdm(range(max_steps), desc=f"Episode {ep + 1}/{episodes}"):
                ret = client.infer(obs, instruction)

                if not headless:
                    cv2.imshow("Camera Views", cv2.cvtColor(ret["viz"], cv2.COLOR_RGB2BGR))
                    cv2.waitKey(1)

                video.append(ret["viz"])

                action = torch.tensor(ret["action"])[None]
                obs, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    break

            client.reset()
            video_path = video_dir / f"episode_{ep}.mp4"
            mediapy.write_video(video_path, video, fps=15)
            print(f"Saved {video_path}")
            video = []

            # Reset env for next episode
            if ep < episodes - 1:
                obs, _ = env.reset()

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    tyro.cli(main)
