"""
Serve a lerobot-trained policy as a WebSocket server.

This script runs in the lerobot environment (NOT the isaacsim env) and serves
actions via WebSocket, compatible with the DroidJointPosClient / openpi protocol.

Protocol:
    1. On connection: send metadata dict via msgpack
    2. Loop: receive observation dict (msgpack) → infer → send action dict (msgpack)

Usage (in lerobot venv):

    python serve_lerobot_policy.py --checkpoint path/to/model --port 8001
    python serve_lerobot_policy.py --checkpoint path/to/model --port 8001 --action-horizon 8
"""

import argparse
import asyncio
import time

import msgpack
import numpy as np
import websockets


# --- msgpack numpy support (compatible with openpi-client) ---

def _encode_ndarray(obj, chain=None):
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported numpy dtype: {obj.dtype}")
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported numpy dtype: {obj.dtype}")
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj if chain is None else chain(obj)


def _decode_ndarray(obj, chain=None):
    try:
        if b"__ndarray__" in obj:
            return np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"dtype"])).reshape(
                obj[b"shape"]
            )
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    except KeyError:
        pass
    return obj if chain is None else chain(obj)


class Packer(msgpack.Packer):
    def __init__(self, **kwargs):
        kwargs.setdefault("default", _encode_ndarray)
        super().__init__(**kwargs)


def unpackb(data, **kwargs):
    kwargs.setdefault("object_hook", _decode_ndarray)
    kwargs.setdefault("raw", True)
    return msgpack.unpackb(data, **kwargs)


# --- Policy wrapper ---

class LeRobotPolicyServer:
    def __init__(self, checkpoint_path: str, action_horizon: int = 8):
        self.action_horizon = action_horizon
        self.policy = self._load_policy(checkpoint_path)
        self.packer = Packer()

    def _load_policy(self, checkpoint_path: str):
        """Load a lerobot-trained policy from checkpoint.

        Attempts to load using lerobot's pretrained policy loader.
        Falls back to a mock policy if loading fails.
        """
        try:
            from lerobot.common.policies.factory import make_policy
            from lerobot.common.utils.utils import init_hydra_config

            cfg = init_hydra_config(checkpoint_path)
            policy = make_policy(cfg=cfg.policy, ds_meta=None)
            policy.eval()
            print(f"Loaded policy from {checkpoint_path}")
            return policy
        except Exception as e:
            print(f"Warning: Could not load policy from '{checkpoint_path}': {e}")
            print("Using mock policy (zero actions)")
            return None

    def infer(self, obs: dict) -> dict:
        """Run inference on observation and return action chunk."""
        if self.policy is not None:
            import torch

            # Build policy input from observation
            policy_input = {}
            for key, value in obs.items():
                if isinstance(value, np.ndarray):
                    policy_input[key] = torch.from_numpy(value).unsqueeze(0)
                elif isinstance(value, str):
                    policy_input[key] = value
                else:
                    policy_input[key] = value

            with torch.no_grad():
                action = self.policy.select_action(policy_input)

            # Convert to numpy action chunk
            if isinstance(action, dict):
                actions = action.get("action", action.get("actions"))
            else:
                actions = action
            actions = actions.cpu().numpy()
            if actions.ndim == 1:
                actions = actions[np.newaxis]
        else:
            # Mock: return zero action chunk
            actions = np.zeros((self.action_horizon, 8), dtype=np.float32)

        return {"actions": actions}

    async def handler(self, websocket):
        """Handle a single WebSocket client connection."""
        # Send server metadata on connection
        metadata = {
            "policy_type": "lerobot",
            "action_horizon": self.action_horizon,
        }
        await websocket.send(self.packer.pack(metadata))
        print("Client connected")

        prev_total_ms = 0.0
        try:
            async for message in websocket:
                start = time.monotonic()

                if isinstance(message, str):
                    print(f"Received text message (unexpected): {message}")
                    continue

                obs = unpackb(message)
                # Decode byte keys to strings
                obs = {
                    (k.decode() if isinstance(k, bytes) else k): v
                    for k, v in obs.items()
                }

                infer_start = time.monotonic()
                result = self.infer(obs)
                infer_ms = (time.monotonic() - infer_start) * 1000

                result["server_timing"] = {
                    "infer_ms": infer_ms,
                    "prev_total_ms": prev_total_ms,
                }

                await websocket.send(self.packer.pack(result))
                prev_total_ms = (time.monotonic() - start) * 1000

        except websockets.exceptions.ConnectionClosed:
            print("Client disconnected")


async def serve(checkpoint: str, host: str, port: int, action_horizon: int):
    server = LeRobotPolicyServer(checkpoint, action_horizon=action_horizon)
    print(f"Starting lerobot policy server on {host}:{port}")
    async with websockets.serve(server.handler, host, port):
        await asyncio.Future()  # Run forever


def main():
    parser = argparse.ArgumentParser(description="Serve a lerobot policy via WebSocket.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to lerobot model checkpoint")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8001, help="Server port")
    parser.add_argument("--action-horizon", type=int, default=8, help="Number of actions per chunk")
    args = parser.parse_args()

    asyncio.run(serve(args.checkpoint, args.host, args.port, args.action_horizon))


if __name__ == "__main__":
    main()
