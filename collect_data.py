"""
Collect demonstration data in lerobot format from a DROID environment.

Usage:

    python collect_data.py --episodes 10 --scene 1 --headless --repo-id user/my_dataset
    python collect_data.py --episodes 5 --prompt "put the cube in the bowl" --repo-id user/my_dataset
    python collect_data.py --episodes 5 --scene 1 --resume --repo-id user/my_dataset
"""

import tyro
import argparse
import gymnasium as gym


def main(
    repo_id: str = "user/droid_demo",
    episodes: int = 10,
    headless: bool = True,
    scene: int = 1,
    prompt: str | None = None,
    resume: bool = False,
    root: str | None = None,
):
    # Launch omniverse app (must happen before IsaacLab imports)
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Collect DROID demonstration data.")
    AppLauncher.add_app_launcher_args(parser)
    args_cli, _ = parser.parse_known_args()
    args_cli.enable_cameras = True
    args_cli.headless = headless
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    # IsaacLab imports after app launch
    import sim_evals.environments  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from sim_evals.data_collection import (
        create_dataset,
        load_dataset,
        collect_episodes,
    )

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
    env.reset()
    # Settle dropped objects before starting (LLM-generated scenes only)
    if prompt is not None:
        from sim_evals.environments.scene_utils import settle_objects
        settle_objects(env.unwrapped)
    env.reset()  # Second reset for RTX sensor warmup

    # Create or resume dataset
    if resume:
        dataset = load_dataset(repo_id, root=root)
        print(f"Resuming dataset '{repo_id}' with {dataset.num_episodes} existing episodes")
    else:
        dataset = create_dataset(repo_id, root=root)
        print(f"Created new dataset '{repo_id}'")

    # Collect episodes
    collect_episodes(
        env=env,
        dataset=dataset,
        instruction=instruction,
        num_episodes=episodes,
    )

    # Finalize
    dataset.finalize()
    print(f"Dataset finalized: {dataset.num_episodes} total episodes")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    tyro.cli(main)
