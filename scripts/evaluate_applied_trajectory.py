#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.evaluation.evaluate_trajectory import evaluate_trajectory
from src.utils.io_utils import load_config
from src.entities.datasets import get_dataset
from src.utils.utils import torch2np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trajectory for an offline-applied checkpoint")
    parser.add_argument("checkpoint_path", type=str, help="Path to applied checkpoint directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint_path).resolve()
    config = load_config(checkpoint_path / "config.yaml")
    dataset = get_dataset(config["dataset_name"])({**config["data"], **config["cam"]})
    gt_poses = np.array(dataset.poses)
    estimated_c2w = torch2np(torch.load(checkpoint_path / "estimated_c2w.ckpt", map_location="cpu"))
    evaluate_trajectory(estimated_c2w, gt_poses, checkpoint_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
