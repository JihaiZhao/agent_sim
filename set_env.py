"""
Set up an environment based on a scene number or prompt.

Usage:

    python set_env.py --scene 1 --headless
    python set_env.py --prompt "put the cube in the bowl" --headless
    python set_env.py --env CUSTOMIZE --prompt "use a franka to put the cube in the bowl" --headless
"""

import tyro
import argparse
import gymnasium as gym


def main(
        headless: bool = True,
        scene: int = 1,
        prompt: str | None = None,
        env: str = "DROID",
        ):
    # launch omniverse app with arguments (inside function to prevent overriding tyro)
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description="Tutorial on creating an empty stage.")
    AppLauncher.add_app_launcher_args(parser)
    args_cli, _ = parser.parse_known_args()
    args_cli.enable_cameras = True
    args_cli.headless = headless
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    # All IsaacLab dependent modules should be imported after the app is launched
    import sim_evals.environments # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg


    # Initialize the env
    env_cfg = parse_env_cfg(
        env,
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
    sim_env = gym.make(env, cfg=env_cfg)
    sim_env.reset()
    # Settle dropped objects before starting (LLM-generated scenes only)
    if prompt is not None:
        from sim_evals.environments.scene_utils import settle_objects
        settle_objects(sim_env.unwrapped)
    sim_env.reset()  # second reset for RTX sensor / texture warmup

    # Keep the simulation running until the user closes it (render only, no physics step)
    while simulation_app.is_running():
        sim_env.unwrapped.sim.render()

    sim_env.close()
    simulation_app.close()

if __name__ == "__main__":
    args = tyro.cli(main)
