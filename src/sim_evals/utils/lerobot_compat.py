"""
Import lerobot dataset module via sys.path to avoid dependency conflicts
between lerobot and isaacsim (packaging version, torchvision mismatch).

Usage:
    from sim_evals.utils.lerobot_compat import LeRobotDataset
"""

import sys

LEROBOT_SRC = "/home/jihai/workspace/lerobot/src"

if LEROBOT_SRC not in sys.path:
    sys.path.insert(0, LEROBOT_SRC)

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402, F401
