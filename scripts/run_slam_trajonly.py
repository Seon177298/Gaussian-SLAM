#!/usr/bin/env python3
from __future__ import annotations

import os
import time
import uuid

import wandb

from src.entities.gaussian_slam import GaussianSLAM
from src.evaluation.evaluator import Evaluator
from src.utils.io_utils import load_config, log_metrics_to_wandb
from src.utils.utils import setup_seed
from run_slam import get_args, update_config_with_args


if __name__ == "__main__":
    args = get_args()
    config = load_config(args.config_path)
    config = update_config_with_args(config, args)

    if os.getenv('DISABLE_WANDB') == 'true':
        config["use_wandb"] = False
    if config["use_wandb"]:
        wandb.init(
            project=config["project_name"],
            config=config,
            dir="/home/yli3/scratch/outputs/slam/wandb",
            group=config["data"]["scene_name"] if not args.group_name else args.group_name,
            name=f'{config["data"]["scene_name"]}_{time.strftime("%Y%m%d_%H%M%S", time.localtime())}_{str(uuid.uuid4())[:5]}',
        )
        wandb.run.log_code(".", include_fn=lambda path: path.endswith(".py"))

    setup_seed(config["seed"])
    gslam = GaussianSLAM(config)
    gslam.run()

    evaluator = Evaluator(gslam.output_path, gslam.output_path / "config.yaml")
    evaluator.run_trajectory_eval()
    if config["use_wandb"]:
        log_metrics_to_wandb(["ate_aligned.json"], gslam.output_path, "Evaluation")
        wandb.finish()
    print("Trajectory-only run done.✨")
