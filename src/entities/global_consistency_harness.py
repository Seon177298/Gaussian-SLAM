from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import time

import numpy as np
import open3d as o3d
import torch


DEFAULT_GLOBAL_CONSISTENCY_CONFIG = {
    "mode": "off",
    "candidate_source": "temporal",
    "decision_mode": "legacy",
    "top_k": 3,
    "min_submap_gap": 2,
    "max_anchor_distance": 3.0,
    "min_overlap_ratio": 0.0,
    "overlap_weight": 0.7,
    "score_threshold": 0.3,
    "min_fitness": 0.25,
    "icp_distance_threshold": 0.2,
    "max_points": 3000,
    "apply_policy": "score_threshold_v1",
    "save_corrections": True,
    "reliability_score_threshold": 0.58,
    "reliability_margin_threshold": 0.08,
    "reliability_min_overlap_for_accept": 0.30,
    "reliability_max_anchor_distance_for_accept": 3.0,
    "reliability_rmse_cap": 0.15,
    "reliability_fitness_cap": 0.30,
    "reliability_weights": {
        "overlap": 0.35,
        "fitness": 0.30,
        "rmse": 0.15,
        "anchor": 0.10,
        "motion": 0.10,
    },
}


def merge_global_consistency_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULT_GLOBAL_CONSISTENCY_CONFIG)
    if config is not None:
        merged.update(config)
    return merged


class GlobalConsistencyHarness:
    def __init__(self, config: dict[str, Any], output_path: Path, logger, device: str = "cpu") -> None:
        self.config = merge_global_consistency_config(config)
        self.output_path = Path(output_path)
        self.logger = logger
        self.device = device
        self.root = self.output_path / "global_consistency"
        self.root.mkdir(parents=True, exist_ok=True)
        self.corrections_path = self.root / "corrections.json"
        self.submap_summaries: dict[int, dict[str, Any]] = {}
        self.corrections: list[dict[str, Any]] = []
        self._persist_corrections()

    def on_submap_finalized(
        self,
        submap_summary: dict[str, Any],
        estimated_c2ws: torch.Tensor,
    ) -> list[dict[str, Any]]:
        query_submap_id = int(submap_summary["submap_id"])
        accepted_corrections: list[dict[str, Any]] = []
        if self.config["mode"] == "off":
            self.submap_summaries[query_submap_id] = submap_summary
            self._persist_corrections()
            return accepted_corrections

        candidates = self.generate_candidates(submap_summary)
        evaluated_candidate_count = len(candidates)
        pair_scores: list[dict[str, Any]] = []
        for reference_summary in candidates:
            pair_score = self.score_candidate(submap_summary, reference_summary, estimated_c2ws)
            pair_score = self._annotate_reliability(submap_summary, reference_summary, pair_score)
            pair_scores.append(pair_score)

        pair_scores = self._finalize_pair_decisions(pair_scores)
        for rank, pair_score in enumerate(pair_scores, start=1):
            pair_score["candidate_rank"] = rank
            pair_score["apply_mode"] = self.config["mode"]
            pair_score["evaluated_candidate_count"] = evaluated_candidate_count
            self.logger.log_pair_metrics(pair_score)
            if pair_score["accepted"]:
                reference_summary = pair_score["reference_summary"]
                correction = self._build_correction_record(submap_summary, reference_summary, pair_score)
                accepted_corrections.append(correction)
                self.corrections.append(correction)
                self.logger.log_correction_metrics(correction)

        self.submap_summaries[query_submap_id] = submap_summary
        self._persist_corrections()
        return accepted_corrections

    def _annotate_reliability(
        self,
        query_summary: dict[str, Any],
        reference_summary: dict[str, Any],
        pair_score: dict[str, Any],
    ) -> dict[str, Any]:
        overlap_value = float(pair_score["candidate_overlap_ratio"])
        fitness_cap = max(float(self.config["reliability_fitness_cap"]), 1e-8)
        rmse_cap = max(float(self.config["reliability_rmse_cap"]), 1e-8)
        anchor_cap = max(float(self.config["reliability_max_anchor_distance_for_accept"]), 1e-8)
        weights = dict(self.config["reliability_weights"])

        fitness_component = min(float(pair_score["fitness"]) / fitness_cap, 1.0)
        rmse_value = float(pair_score["rmse"]) if pair_score["rmse"] is not None else rmse_cap
        rmse_component = max(0.0, 1.0 - min(rmse_value / rmse_cap, 1.0))
        anchor_component = max(0.0, 1.0 - min(float(pair_score["candidate_anchor_distance"]) / anchor_cap, 1.0))

        query_trigger = query_summary.get("trigger_reason")
        reference_trigger = reference_summary.get("trigger_reason")
        if query_trigger == "motion_threshold" and reference_trigger == "motion_threshold":
            motion_component = 1.0
        elif query_trigger == "motion_threshold" or reference_trigger == "motion_threshold":
            motion_component = 0.5
        else:
            motion_component = 0.0

        reliability_score = (
            weights["overlap"] * overlap_value
            + weights["fitness"] * fitness_component
            + weights["rmse"] * rmse_component
            + weights["anchor"] * anchor_component
            + weights["motion"] * motion_component
        )

        pair_score["reference_summary"] = reference_summary
        pair_score["reliability"] = {
            "score": float(reliability_score),
            "components": {
                "overlap": float(overlap_value),
                "fitness": float(fitness_component),
                "rmse": float(rmse_component),
                "anchor": float(anchor_component),
                "motion": float(motion_component),
            },
        }
        return pair_score

    def _finalize_pair_decisions(self, pair_scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.config["decision_mode"] != "reliability_v1":
            for pair_score in pair_scores:
                pair_score["decision"]["legacy_accepted"] = bool(pair_score["accepted"])
            return pair_scores

        pair_scores.sort(
            key=lambda pair: (
                -float(pair["reliability"]["score"]),
                -float(pair["candidate_overlap_ratio"]),
                float(pair["candidate_anchor_distance"]),
            )
        )
        top_score = float(pair_scores[0]["reliability"]["score"]) if pair_scores else 0.0
        second_score = float(pair_scores[1]["reliability"]["score"]) if len(pair_scores) > 1 else None

        for index, pair_score in enumerate(pair_scores):
            reliability_score = float(pair_score["reliability"]["score"])
            margin_to_next = reliability_score - second_score if index == 0 and second_score is not None else None
            legacy_accepted = bool(pair_score["accepted"])
            accepted = False
            if index == 0:
                accepted = bool(
                    reliability_score >= float(self.config["reliability_score_threshold"])
                    and float(pair_score["candidate_overlap_ratio"]) >= float(self.config["reliability_min_overlap_for_accept"])
                    and float(pair_score["candidate_anchor_distance"]) <= float(self.config["reliability_max_anchor_distance_for_accept"])
                    and (margin_to_next is None or margin_to_next >= float(self.config["reliability_margin_threshold"]))
                )
            pair_score["accepted"] = accepted
            pair_score["decision"]["accepted"] = accepted
            pair_score["decision"]["legacy_accepted"] = legacy_accepted
            pair_score["decision"]["decision_mode"] = self.config["decision_mode"]
            pair_score["decision"]["reliability_score_threshold"] = float(self.config["reliability_score_threshold"])
            pair_score["decision"]["reliability_margin_threshold"] = float(self.config["reliability_margin_threshold"])
            pair_score["decision"]["reliability_min_overlap_for_accept"] = float(self.config["reliability_min_overlap_for_accept"])
            pair_score["reliability"]["margin_to_next"] = margin_to_next
        return pair_scores

    def generate_candidates(self, query_summary: dict[str, Any]) -> list[dict[str, Any]]:
        candidates: list[tuple[float, float, float, dict[str, Any]]] = []
        query_id = int(query_summary["submap_id"])
        query_anchor = np.asarray(query_summary.get("anchor_translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        for submap_id, reference_summary in self.submap_summaries.items():
            if abs(query_id - submap_id) < int(self.config["min_submap_gap"]):
                continue
            reference_anchor = np.asarray(reference_summary.get("anchor_translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            anchor_distance = float(np.linalg.norm(query_anchor - reference_anchor))
            overlap_ratio = self._aabb_overlap_ratio(query_summary, reference_summary)
            source = self.config["candidate_source"]
            if source == "temporal":
                if anchor_distance > float(self.config["max_anchor_distance"]):
                    continue
                ranking_score = -anchor_distance
            elif source == "aabb_overlap":
                if overlap_ratio < float(self.config["min_overlap_ratio"]):
                    continue
                ranking_score = overlap_ratio
            elif source == "hybrid":
                if anchor_distance > float(self.config["max_anchor_distance"]) and overlap_ratio < float(self.config["min_overlap_ratio"]):
                    continue
                distance_term = 1.0 - min(anchor_distance / max(float(self.config["max_anchor_distance"]), 1e-8), 1.0)
                ranking_score = float(self.config["overlap_weight"]) * overlap_ratio + (1.0 - float(self.config["overlap_weight"])) * distance_term
            else:
                raise ValueError(f"Unsupported candidate_source: {source}")

            candidate_summary = dict(reference_summary)
            candidate_summary["_candidate_meta"] = {
                "anchor_distance": anchor_distance,
                "overlap_ratio": overlap_ratio,
                "ranking_score": ranking_score,
            }
            candidates.append((ranking_score, overlap_ratio, anchor_distance, candidate_summary))

        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [summary for _, _, _, summary in candidates[: int(self.config["top_k"])]]

    def score_candidate(
        self,
        query_summary: dict[str, Any],
        reference_summary: dict[str, Any],
        estimated_c2ws: torch.Tensor,
    ) -> dict[str, Any]:
        score_start_time = time.perf_counter()
        query_points = self._load_xyz_points(Path(query_summary["checkpoint_path"]))
        reference_points = self._load_xyz_points(Path(reference_summary["checkpoint_path"]))
        pose_gap_translation = float(np.linalg.norm(
            np.asarray(query_summary.get("anchor_translation", [0.0, 0.0, 0.0]))
            - np.asarray(reference_summary.get("anchor_translation", [0.0, 0.0, 0.0]))
        ))
        pose_gap_rotation = abs(float(query_summary.get("anchor_rotation_deg", 0.0)) - float(reference_summary.get("anchor_rotation_deg", 0.0)))
        estimated_query_pose = np.asarray(query_summary.get("anchor_pose", np.eye(4)), dtype=np.float64)
        estimated_reference_pose = np.asarray(reference_summary.get("anchor_pose", np.eye(4)), dtype=np.float64)
        gt_query_pose = np.asarray(query_summary.get("gt_anchor_pose", estimated_query_pose), dtype=np.float64)
        gt_reference_pose = np.asarray(reference_summary.get("gt_anchor_pose", estimated_reference_pose), dtype=np.float64)
        estimated_relative_pose = np.linalg.inv(estimated_reference_pose) @ estimated_query_pose
        gt_relative_pose = np.linalg.inv(gt_reference_pose) @ gt_query_pose
        gt_relative_translation_error = float(np.linalg.norm(
            estimated_relative_pose[:3, 3] - gt_relative_pose[:3, 3]
        ))
        gt_relative_rotation_error = float(np.degrees(np.arccos(np.clip(
            (np.trace(gt_relative_pose[:3, :3].T @ estimated_relative_pose[:3, :3]) - 1.0) / 2.0,
            -1.0,
            1.0,
        ))))
        candidate_meta = reference_summary.get("_candidate_meta", {})
        diagnostics: dict[str, Any] = {
            "query_points": int(query_points.shape[0]),
            "reference_points": int(reference_points.shape[0]),
            "estimated_pose_count": int(estimated_c2ws.shape[0]),
            "candidate_overlap_ratio": float(candidate_meta.get("overlap_ratio", 0.0)),
            "candidate_anchor_distance": float(candidate_meta.get("anchor_distance", pose_gap_translation)),
            "candidate_ranking_score": float(candidate_meta.get("ranking_score", 0.0)),
            "score_threshold": float(self.config["score_threshold"]),
            "min_fitness": float(self.config["min_fitness"]),
            "gt_relative_translation_error": gt_relative_translation_error,
            "gt_relative_rotation_error_deg": gt_relative_rotation_error,
        }
        transform = None
        fitness = 0.0
        rmse = None
        icp_time = 0.0
        if query_points.shape[0] >= 3 and reference_points.shape[0] >= 3:
            reg = self._estimate_transform(query_points, reference_points)
            transform = reg["transform"]
            fitness = reg["fitness"]
            rmse = reg["rmse"]
            icp_time = reg["icp_time_s"]
            diagnostics.update(reg["diagnostics"])
        score = float(fitness / (1.0 + (rmse if rmse is not None else 1.0)))
        accepted = bool(
            transform is not None
            and fitness >= float(self.config["min_fitness"])
            and score >= float(self.config["score_threshold"])
        )
        return {
            "query_submap_id": int(query_summary["submap_id"]),
            "reference_submap_id": int(reference_summary["submap_id"]),
            "source": self.config["candidate_source"],
            "score": score,
            "accepted": accepted,
            "pose_gap_translation": pose_gap_translation,
            "pose_gap_rotation_deg": pose_gap_rotation,
            "gt_relative_translation_error": gt_relative_translation_error,
            "gt_relative_rotation_error_deg": gt_relative_rotation_error,
            "candidate_overlap_ratio": float(candidate_meta.get("overlap_ratio", 0.0)),
            "candidate_anchor_distance": float(candidate_meta.get("anchor_distance", pose_gap_translation)),
            "candidate_ranking_score": float(candidate_meta.get("ranking_score", 0.0)),
            "query_size": int(query_summary.get("num_gaussians", 0)),
            "reference_size": int(reference_summary.get("num_gaussians", 0)),
            "fitness": float(fitness),
            "rmse": None if rmse is None else float(rmse),
            "transform_4x4": None if transform is None else transform.tolist(),
            "timing": {
                "score_s": float(time.perf_counter() - score_start_time),
                "icp_s": float(icp_time),
            },
            "decision": {
                "score_threshold": float(self.config["score_threshold"]),
                "min_fitness": float(self.config["min_fitness"]),
                "accepted": accepted,
            },
            "diagnostics": diagnostics,
        }

    def save_corrections(self) -> Path:
        self._persist_corrections()
        return self.corrections_path

    def _build_correction_record(
        self,
        query_summary: dict[str, Any],
        reference_summary: dict[str, Any],
        pair_score: dict[str, Any],
    ) -> dict[str, Any]:
        keyframe_ids = list(query_summary.get("keyframe_ids", []))
        frame_start = min(keyframe_ids) if keyframe_ids else None
        frame_end = max(keyframe_ids) if keyframe_ids else None
        return {
            "query_submap_id": int(query_summary["submap_id"]),
            "reference_submap_id": int(reference_summary["submap_id"]),
            "accepted": bool(pair_score["accepted"]),
            "policy": self.config["apply_policy"],
            "mode": self.config["mode"],
            "score": float(pair_score["score"]),
            "fitness": float(pair_score["fitness"]),
            "rmse": pair_score["rmse"],
            "transform_4x4": pair_score["transform_4x4"],
            "checkpoint_path": query_summary["checkpoint_path"],
            "reference_checkpoint_path": reference_summary["checkpoint_path"],
            "keyframe_ids": keyframe_ids,
            "frame_start_id": frame_start,
            "frame_end_id": frame_end,
            "affected_keyframe_count": len(keyframe_ids),
            "applied": False,
            "pose": {
                "translation_norm": float(np.linalg.norm(np.asarray(pair_score["transform_4x4"])[:3, 3])) if pair_score["transform_4x4"] is not None else None,
                "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(pair_score["transform_4x4"])[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))) if pair_score["transform_4x4"] is not None else None,
            },
        }

    def _persist_corrections(self) -> None:
        payload = {
            "config": self.config,
            "num_submaps_seen": len(self.submap_summaries),
            "num_corrections": len(self.corrections),
            "corrections": self.corrections,
        }
        self.corrections_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _load_xyz_points(self, checkpoint_path: Path) -> np.ndarray:
        submap_ckpt = torch.load(checkpoint_path, map_location="cpu")
        xyz = np.asarray(submap_ckpt["gaussian_params"]["xyz"], dtype=np.float64)
        if xyz.shape[0] <= int(self.config["max_points"]):
            return xyz
        indices = np.linspace(0, xyz.shape[0] - 1, int(self.config["max_points"]), dtype=np.int64)
        return xyz[indices]

    def _aabb_overlap_ratio(self, query_summary: dict[str, Any], reference_summary: dict[str, Any]) -> float:
        query_min = np.asarray(query_summary.get("bounds_min", [0.0, 0.0, 0.0]), dtype=np.float64)
        query_max = np.asarray(query_summary.get("bounds_max", [0.0, 0.0, 0.0]), dtype=np.float64)
        reference_min = np.asarray(reference_summary.get("bounds_min", [0.0, 0.0, 0.0]), dtype=np.float64)
        reference_max = np.asarray(reference_summary.get("bounds_max", [0.0, 0.0, 0.0]), dtype=np.float64)
        inter_min = np.maximum(query_min, reference_min)
        inter_max = np.minimum(query_max, reference_max)
        inter_dims = np.maximum(inter_max - inter_min, 0.0)
        inter_vol = float(np.prod(inter_dims))
        query_vol = float(np.prod(np.maximum(query_max - query_min, 1e-8)))
        reference_vol = float(np.prod(np.maximum(reference_max - reference_min, 1e-8)))
        union_vol = query_vol + reference_vol - inter_vol
        if union_vol <= 0.0:
            return 0.0
        return inter_vol / union_vol

    def _estimate_transform(self, query_points: np.ndarray, reference_points: np.ndarray) -> dict[str, Any]:
        icp_start_time = time.perf_counter()
        query_cloud = o3d.geometry.PointCloud()
        query_cloud.points = o3d.utility.Vector3dVector(query_points)
        reference_cloud = o3d.geometry.PointCloud()
        reference_cloud.points = o3d.utility.Vector3dVector(reference_points)

        query_centroid = query_points.mean(axis=0)
        reference_centroid = reference_points.mean(axis=0)
        init = np.eye(4)
        init[:3, 3] = reference_centroid - query_centroid

        reg = o3d.pipelines.registration.registration_icp(
            query_cloud,
            reference_cloud,
            float(self.config["icp_distance_threshold"]),
            init,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        )
        return {
            "transform": reg.transformation,
            "fitness": float(reg.fitness),
            "rmse": float(reg.inlier_rmse),
            "icp_time_s": float(time.perf_counter() - icp_start_time),
            "diagnostics": {
                "query_centroid": query_centroid.tolist(),
                "reference_centroid": reference_centroid.tolist(),
                "pre_icp_centroid_distance": float(np.linalg.norm(reference_centroid - query_centroid)),
                "correspondence_count": int(len(reg.correspondence_set)) if hasattr(reg, "correspondence_set") else None,
            },
        }
