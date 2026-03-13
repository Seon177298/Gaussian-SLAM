from __future__ import annotations

""" This module includes the Gaussian-SLAM class, which is responsible for controlling Mapper and Tracker
    It also decides when to start a new submap and when to update the estimated camera poses.
"""
import os
import pprint
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from src.entities.analysis_store import AnalysisStore, rotation_delta_degrees, summarize_gaussian_params, summarize_numeric_array
from src.entities.arguments import OptimizationParams
from src.entities.datasets import get_dataset
from src.entities.gaussian_model import GaussianModel
from src.entities.global_consistency_harness import GlobalConsistencyHarness, merge_global_consistency_config
from src.entities.mapper import Mapper
from src.entities.tracker import Tracker
from src.entities.logger import Logger
from src.utils.io_utils import save_dict_to_ckpt, save_dict_to_yaml
from src.utils.mapper_utils import exceeds_motion_thresholds
from src.utils.utils import np2torch, setup_seed, torch2np
from src.utils.vis_utils import *  # noqa - needed for debugging


class GaussianSLAM(object):

    def __init__(self, config: dict) -> None:

        self._setup_output_path(config)
        self.device = "cuda"
        self.config = config

        self.scene_name = config["data"]["scene_name"]
        self.dataset_name = config["dataset_name"]
        dataset_config = {**config["data"], **config["cam"]}
        if "frame_limit" in config:
            dataset_config["frame_limit"] = config["frame_limit"]
        self.dataset = get_dataset(config["dataset_name"])(dataset_config)

        n_frames = len(self.dataset)
        frame_ids = list(range(n_frames))
        self.mapping_frame_ids = frame_ids[::config["mapping"]["map_every"]] + [n_frames - 1]

        self.estimated_c2ws = torch.empty(len(self.dataset), 4, 4)
        self.estimated_c2ws[0] = torch.from_numpy(self.dataset[0][3])

        save_dict_to_yaml(config, "config.yaml", directory=self.output_path)

        self.submap_using_motion_heuristic = config["mapping"]["submap_using_motion_heuristic"]

        self.keyframes_info = {}
        self.opt = OptimizationParams(ArgumentParser(description="Training script parameters"))

        if self.submap_using_motion_heuristic:
            self.new_submap_frame_ids = [0]
        else:
            self.new_submap_frame_ids = frame_ids[::config["mapping"]["new_submap_every"]] + [n_frames - 1]
            self.new_submap_frame_ids.pop(0)

        self.analysis_store = AnalysisStore(self.output_path, config, self.dataset_name, self.scene_name)
        self.logger = Logger(self.output_path, config["use_wandb"], analysis_store=self.analysis_store)
        self.global_consistency_config = merge_global_consistency_config(config.get("global_consistency"))
        self.global_consistency_harness = GlobalConsistencyHarness(
            self.global_consistency_config, self.output_path, self.logger, self.device
        )
        self.mapper = Mapper(config["mapping"], self.dataset, self.logger)
        self.tracker = Tracker(config["tracking"], self.dataset, self.logger)

        print('Tracking config')
        pprint.PrettyPrinter().pprint(config["tracking"])
        print('Mapping config')
        pprint.PrettyPrinter().pprint(config["mapping"])

    def _setup_output_path(self, config: dict) -> None:
        """ Sets up the output path for saving results based on the provided configuration. If the output path is not
        specified in the configuration, it creates a new directory with a timestamp.
        Args:
            config: A dictionary containing the experiment configuration including data and output path information.
        """
        if "output_path" not in config["data"]:
            output_path = Path(config["data"]["output_path"])
            self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_path = output_path / self.timestamp
        else:
            self.output_path = Path(config["data"]["output_path"])
        self.output_path.mkdir(exist_ok=True, parents=True)
        os.makedirs(self.output_path / "mapping_vis", exist_ok=True)
        os.makedirs(self.output_path / "tracking_vis", exist_ok=True)

    def should_start_new_submap(self, frame_id: int) -> Tuple[bool, Optional[str]]:
        """ Determines whether a new submap should be started based on the motion heuristic or specific frame IDs.
        Args:
            frame_id: The ID of the current frame being processed.
        Returns:
            A boolean indicating whether to start a new submap.
        """
        if self.submap_using_motion_heuristic:
            if exceeds_motion_thresholds(
                self.estimated_c2ws[frame_id], self.estimated_c2ws[self.new_submap_frame_ids[-1]],
                    rot_thre=50, trans_thre=0.5):
                return True, "motion_threshold"
        elif frame_id in self.new_submap_frame_ids:
            return True, "scheduled_boundary"
        return False, None

    def build_observation_metrics(
        self,
        frame_id: int,
        image: np.ndarray,
        depth: np.ndarray,
        gt_c2w: np.ndarray,
        map_state_id: int,
        is_mapping_frame: bool,
    ) -> dict:
        gray = image.mean(axis=2).astype(np.float32)
        valid_depth = depth[depth > 0]
        zero_depth_ratio = float((depth <= 0).sum() / depth.size) if depth.size > 0 else 0.0
        depth_grad_y, depth_grad_x = np.gradient(depth)
        valid_depth_mask = depth > 0
        depth_boundary_strength = np.sqrt(depth_grad_x ** 2 + depth_grad_y ** 2)
        depth_boundary_strength = depth_boundary_strength[valid_depth_mask]
        rgb_grad_y, rgb_grad_x = np.gradient(gray)
        rgb_gradient_strength = np.sqrt(rgb_grad_x ** 2 + rgb_grad_y ** 2)
        return {
            "frame_id": int(frame_id),
            "map_state_id": int(map_state_id),
            "is_mapping_frame": bool(is_mapping_frame),
            "has_gt_pose": bool(np.isfinite(gt_c2w).all()),
            "timing": {
                "frame_index": int(frame_id),
            },
            "counts": {
                "num_pixels": int(depth.size),
                "valid_depth_pixels": int(valid_depth.size),
                "invalid_depth_pixels": int((depth <= 0).sum()),
            },
            "quality": {
                "valid_depth_ratio": float(valid_depth.size / depth.size) if depth.size > 0 else 0.0,
                "zero_depth_ratio": zero_depth_ratio,
                "depth_stats": summarize_numeric_array(valid_depth),
                "rgb_brightness": summarize_numeric_array(gray),
                "rgb_gradient": summarize_numeric_array(rgb_gradient_strength),
                "depth_boundary_strength": summarize_numeric_array(depth_boundary_strength),
            },
            "pose": {
                "gt_translation": gt_c2w[:3, 3].tolist(),
                "gt_rotation_deg": rotation_delta_degrees(np.eye(4), gt_c2w),
            },
        }

    def finalize_submap(self, frame_id: int, gaussian_model: GaussianModel, trigger_reason: Optional[str]) -> dict:
        """Save the current submap checkpoint and return a summary for downstream analysis.
        Args:
            frame_id: The ID of the current frame at which the new submap is started.
            gaussian_model: The current GaussianModel instance to capture for the current submap.
        Returns:
            Summary dict describing the finalized submap.
        """
        finalize_start_time = datetime.now().timestamp()
        gaussian_params = gaussian_model.capture_dict()
        submap_ckpt_name = str(self.submap_id).zfill(6)
        submap_ckpt = {
            "gaussian_params": gaussian_params,
            "submap_keyframes": sorted(list(self.keyframes_info.keys()))
        }
        save_dict_to_ckpt(
            submap_ckpt, f"{submap_ckpt_name}.ckpt", directory=self.output_path / "submaps")
        keyframe_ids = sorted(list(self.keyframes_info.keys()))
        if keyframe_ids:
            pose_start = torch2np(self.estimated_c2ws[keyframe_ids[0]])
            pose_end = torch2np(self.estimated_c2ws[keyframe_ids[-1]])
            psnr_values = [
                value for value in
                [self.keyframes_info[key]["opt_dict"].get("psnr_render") for key in keyframe_ids]
                if value is not None
            ]
            depth_losses = [
                value for value in
                [self.keyframes_info[key]["opt_dict"].get(key, {}).get("depth_loss") for key in keyframe_ids]
                if value is not None
            ]
            color_losses = [
                value for value in
                [self.keyframes_info[key]["opt_dict"].get(key, {}).get("color_loss") for key in keyframe_ids]
                if value is not None
            ]
        else:
            pose_start = np.eye(4)
            pose_end = np.eye(4)
            psnr_values = []
            depth_losses = []
            color_losses = []
        anchor_frame_id = keyframe_ids[-1] if keyframe_ids else None
        gt_pose_start = self.dataset[keyframe_ids[0]][-1] if keyframe_ids else np.eye(4)
        gt_pose_end = self.dataset[keyframe_ids[-1]][-1] if keyframe_ids else np.eye(4)
        xyz = torch2np(gaussian_params["xyz"])
        submap_centroid = xyz.mean(axis=0) if xyz.size > 0 else np.zeros(3)
        bounds_min = xyz.min(axis=0) if xyz.size > 0 else np.zeros(3)
        bounds_max = xyz.max(axis=0) if xyz.size > 0 else np.zeros(3)
        aabb_dims = np.maximum(bounds_max - bounds_min, 1e-8)
        aabb_volume = float(np.prod(aabb_dims))
        submap_metrics = {
            "submap_id": self.submap_id,
            "frame_id": int(frame_id),
            "map_state_id": self.submap_id,
            "trigger_reason": trigger_reason,
            "num_keyframes": len(keyframe_ids),
            "keyframe_ids": keyframe_ids,
            "frame_start_id": keyframe_ids[0] if keyframe_ids else None,
            "frame_end_id": keyframe_ids[-1] if keyframe_ids else None,
            "checkpoint_path": str((self.output_path / "submaps" / f"{submap_ckpt_name}.ckpt").resolve()),
            "anchor_frame_id": anchor_frame_id,
            "anchor_translation": pose_end[:3, 3].tolist(),
            "anchor_pose": pose_end.tolist(),
            "anchor_rotation_deg": rotation_delta_degrees(np.eye(4), pose_end),
            "gt_anchor_translation": gt_pose_end[:3, 3].tolist(),
            "gt_anchor_pose": gt_pose_end.tolist(),
            "gt_anchor_rotation_deg": rotation_delta_degrees(np.eye(4), gt_pose_end),
            "anchor_to_gt_translation": float(np.linalg.norm(pose_end[:3, 3] - gt_pose_end[:3, 3])),
            "anchor_to_gt_rotation_deg": rotation_delta_degrees(pose_end, gt_pose_end),
            "submap_centroid": submap_centroid.tolist(),
            "submap_aabb_volume": aabb_volume,
            "gaussian_density": float(xyz.shape[0] / aabb_volume) if aabb_volume > 0 else None,
            "pose_start": pose_start.tolist(),
            "pose_end": pose_end.tolist(),
            "pose_span_translation": float(np.linalg.norm(pose_end[:3, 3] - pose_start[:3, 3])),
            "pose_span_rotation_deg": rotation_delta_degrees(pose_start, pose_end),
            "gt_pose_span_translation": float(np.linalg.norm(gt_pose_end[:3, 3] - gt_pose_start[:3, 3])),
            "gt_pose_span_rotation_deg": rotation_delta_degrees(gt_pose_start, gt_pose_end),
            "psnr_render": {
                "mean": float(np.mean(psnr_values)) if psnr_values else None,
                "min": float(np.min(psnr_values)) if psnr_values else None,
                "max": float(np.max(psnr_values)) if psnr_values else None,
            },
            "depth_loss": {
                "mean": float(np.mean(depth_losses)) if depth_losses else None,
                "min": float(np.min(depth_losses)) if depth_losses else None,
                "max": float(np.max(depth_losses)) if depth_losses else None,
            },
            "color_loss": {
                "mean": float(np.mean(color_losses)) if color_losses else None,
                "min": float(np.min(color_losses)) if color_losses else None,
                "max": float(np.max(color_losses)) if color_losses else None,
            },
            "timing": {
                "finalize_started_at": float(finalize_start_time),
            },
        }
        submap_metrics.update(
            summarize_gaussian_params(
                gaussian_params["xyz"], gaussian_params["opacity"], gaussian_params["scaling"]
            )
        )
        self.logger.log_submap_metrics(submap_metrics)
        return submap_metrics

    def maybe_run_global_consistency(self, submap_summary: dict, estimated_c2ws: torch.Tensor) -> None:
        if self.global_consistency_config["mode"] == "off":
            self.global_consistency_harness.on_submap_finalized(submap_summary, estimated_c2ws)
            return
        self.global_consistency_harness.on_submap_finalized(submap_summary, estimated_c2ws)

    def reset_active_submap(self, frame_id: int) -> GaussianModel:
        """Reset active submap state after finalization and optional harness processing."""
        gaussian_model = GaussianModel(0)
        gaussian_model.training_setup(self.opt)
        self.mapper.keyframes = []
        self.keyframes_info = {}
        if self.submap_using_motion_heuristic:
            self.new_submap_frame_ids.append(frame_id)
            if frame_id not in self.mapping_frame_ids:
                self.mapping_frame_ids.append(frame_id)
        self.submap_id += 1
        return gaussian_model

    def run(self) -> None:
        """ Starts the main program flow for Gaussian-SLAM, including tracking and mapping. """
        setup_seed(self.config["seed"])
        gaussian_model = GaussianModel(0)
        gaussian_model.training_setup(self.opt)
        self.submap_id = 0

        for frame_id in range(len(self.dataset)):
            _, image, depth, gt_c2w = self.dataset[frame_id]
            is_mapping_frame = frame_id in self.mapping_frame_ids
            self.logger.log_observation_metrics(
                self.build_observation_metrics(
                    frame_id, image, depth, gt_c2w, self.submap_id, is_mapping_frame,
                )
            )

            if frame_id in [0, 1]:
                estimated_c2w = self.dataset[frame_id][-1]
            else:
                estimated_c2w = self.tracker.track(
                    frame_id, gaussian_model,
                    torch2np(self.estimated_c2ws[torch.tensor([0, frame_id - 2, frame_id - 1])]),
                    map_state_id=self.submap_id)
            self.estimated_c2ws[frame_id] = np2torch(estimated_c2w)

            # Reinitialize gaussian model for new segment
            should_split, trigger_reason = self.should_start_new_submap(frame_id)
            if should_split:
                save_dict_to_ckpt(self.estimated_c2ws[:frame_id + 1], "estimated_c2w.ckpt", directory=self.output_path)
                submap_summary = self.finalize_submap(frame_id, gaussian_model, trigger_reason)
                self.maybe_run_global_consistency(submap_summary, self.estimated_c2ws[:frame_id + 1])
                gaussian_model = self.reset_active_submap(frame_id)

            if frame_id in self.mapping_frame_ids:
                print("\nMapping frame", frame_id)
                gaussian_model.training_setup(self.opt)
                estimate_c2w = torch2np(self.estimated_c2ws[frame_id])
                new_submap = not bool(self.keyframes_info)
                opt_dict = self.mapper.map(frame_id, estimate_c2w, gaussian_model, new_submap, self.submap_id)

                # Keyframes info update
                self.keyframes_info[frame_id] = {
                    "keyframe_id": len(self.keyframes_info.keys()),
                    "opt_dict": opt_dict
                }
        final_frame_id = len(self.dataset) - 1
        save_dict_to_ckpt(self.estimated_c2ws[:final_frame_id + 1], "estimated_c2w.ckpt", directory=self.output_path)
