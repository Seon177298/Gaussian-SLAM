#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch

from src.utils.rigid_correction import apply_rigid_transform_to_c2ws, apply_rigid_transform_to_gaussian_params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply logged global-consistency corrections offline")
    parser.add_argument("--checkpoint_path", required=True, help="Path to a Gaussian-SLAM run directory")
    parser.add_argument("--policy", default="score_threshold_v1", help="Correction policy label to apply")
    parser.add_argument("--corrections_path", default="", help="Optional explicit corrections.json path")
    parser.add_argument("--output_path", default="", help="Optional explicit output directory")
    return parser.parse_args()


def load_corrections(corrections_path: Path) -> dict[str, Any]:
    return json.loads(corrections_path.read_text(encoding="utf-8"))


def apply_saved_corrections(checkpoint_path: Path, corrections_payload: dict[str, Any], output_path: Path, policy: str) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    corrected_submaps_dir = output_path / "submaps"
    corrected_submaps_dir.mkdir(parents=True, exist_ok=True)

    raw_estimated = torch.load(checkpoint_path / "estimated_c2w.ckpt", map_location="cpu")
    corrected_estimated = raw_estimated.clone()

    raw_submaps_dir = checkpoint_path / "submaps"
    config_path = checkpoint_path / "config.yaml"
    if config_path.exists():
        shutil.copy2(config_path, output_path / "config.yaml")
    for submap_path in sorted(raw_submaps_dir.glob("*.ckpt")):
        shutil.copy2(submap_path, corrected_submaps_dir / submap_path.name)

    applied_count = 0
    for correction in corrections_payload.get("corrections", []):
        if not correction.get("accepted", False):
            continue
        if correction.get("policy") != policy:
            continue
        transform = correction.get("transform_4x4")
        if transform is None:
            continue
        query_submap_id = int(correction["query_submap_id"])
        submap_name = f"{query_submap_id:06d}.ckpt"
        corrected_submap_path = corrected_submaps_dir / submap_name
        submap_ckpt = torch.load(corrected_submap_path, map_location="cpu")
        submap_ckpt["gaussian_params"] = apply_rigid_transform_to_gaussian_params(
            submap_ckpt["gaussian_params"], transform, clone=True
        )
        torch.save(submap_ckpt, corrected_submap_path)

        frame_start = correction.get("frame_start_id")
        frame_end = correction.get("frame_end_id")
        frame_ids = None
        if frame_start is not None and frame_end is not None:
            frame_ids = list(range(int(frame_start), int(frame_end) + 1))
        elif correction.get("keyframe_ids"):
            frame_ids = [int(frame_id) for frame_id in correction["keyframe_ids"]]
        corrected_estimated = apply_rigid_transform_to_c2ws(corrected_estimated, transform, frame_ids)
        applied_count += 1

    torch.save(corrected_estimated, output_path / "estimated_c2w.ckpt")
    apply_manifest = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "output_path": str(output_path.resolve()),
        "policy": policy,
        "applied_corrections": applied_count,
        "corrections_path": corrections_payload.get("_source_path"),
    }
    (output_path / "apply_manifest.json").write_text(json.dumps(apply_manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint_path).resolve()
    corrections_path = Path(args.corrections_path).resolve() if args.corrections_path else checkpoint_path / "global_consistency" / "corrections.json"
    output_path = Path(args.output_path).resolve() if args.output_path else checkpoint_path / "global_consistency" / "applied" / args.policy
    corrections_payload = load_corrections(corrections_path)
    corrections_payload["_source_path"] = str(corrections_path)
    apply_saved_corrections(checkpoint_path, corrections_payload, output_path, args.policy)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
