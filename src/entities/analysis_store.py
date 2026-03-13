from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCHEMA_VERSION = "stage2_v1"


def _to_numpy(values: Any) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def _to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return value.detach().cpu().tolist()
    return value


def summarize_numeric_array(values: Any, bins: int = 16) -> dict[str, Any] | None:
    array = _to_numpy(values).astype(np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    quantiles = np.quantile(array, [0.1, 0.5, 0.9, 0.95])
    hist_counts, hist_edges = np.histogram(array, bins=bins)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
        "p10": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p90": float(quantiles[2]),
        "p95": float(quantiles[3]),
        "histogram": {
            "counts": hist_counts.astype(int).tolist(),
            "edges": hist_edges.tolist(),
        },
    }


def summarize_boolean_mask(mask: Any) -> dict[str, Any]:
    array = _to_numpy(mask).astype(bool)
    true_count = int(array.sum())
    total = int(array.size)
    return {
        "true_count": true_count,
        "false_count": total - true_count,
        "ratio": float(true_count / total) if total > 0 else 0.0,
    }


def rotation_delta_degrees(reference: np.ndarray, target: np.ndarray) -> float:
    delta = reference[:3, :3].T @ target[:3, :3]
    trace_value = np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace_value)))


def summarize_gaussian_params(positions: Any, opacity: Any, scaling: Any) -> dict[str, Any]:
    xyz = _to_numpy(positions)
    opacity_values = _to_numpy(opacity).reshape(-1)
    scaling_values = _to_numpy(scaling)
    activated_opacity = 1.0 / (1.0 + np.exp(-opacity_values))
    if scaling_values.size == 0:
        scaling_activated = np.empty((0, 3), dtype=np.float64)
        anisotropy = np.empty((0,), dtype=np.float64)
    else:
        scaling_activated = np.exp(scaling_values)
        anisotropy = scaling_activated.max(axis=1) / np.clip(scaling_activated.min(axis=1), 1e-8, None)
    bounds_min = xyz.min(axis=0) if xyz.size > 0 else np.zeros(3)
    bounds_max = xyz.max(axis=0) if xyz.size > 0 else np.zeros(3)
    return {
        "num_gaussians": int(xyz.shape[0]),
        "opacity": summarize_numeric_array(activated_opacity),
        "scaling": summarize_numeric_array(scaling_activated),
        "anisotropy": summarize_numeric_array(anisotropy),
        "bounds_min": bounds_min.tolist(),
        "bounds_max": bounds_max.tolist(),
        "low_opacity_fraction": float((activated_opacity < 0.5).mean()) if activated_opacity.size > 0 else 0.0,
    }


class AnalysisStore:
    def __init__(self, output_path: Path, config: dict[str, Any], dataset_name: str, scene_name: str) -> None:
        self.root = Path(output_path) / "analysis"
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = Path(output_path).name
        self.dataset_name = dataset_name
        self.scene_name = scene_name
        config_payload = json.dumps(config, sort_keys=True, default=_to_serializable)
        self.config_hash = hashlib.sha256(config_payload.encode("utf-8")).hexdigest()[:16]
        self._event_counts: dict[str, int] = {}
        self._write_manifest(config)

    def _write_manifest(self, config: dict[str, Any]) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "dataset_name": self.dataset_name,
            "scene_name": self.scene_name,
            "config_hash": self.config_hash,
            "config": _to_serializable(config),
            "created_at": time.time(),
            "files": {
                "observation_metrics": "observation_metrics.jsonl",
                "frame_metrics": "frame_metrics.jsonl",
                "keyframe_metrics": "keyframe_metrics.jsonl",
                "submap_metrics": "submap_metrics.jsonl",
                "pair_metrics": "pair_metrics.jsonl",
                "correction_metrics": "correction_metrics.jsonl",
            },
        }
        manifest_path = self.root / "run_manifest.json"
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        for name in (
            "observation_metrics.jsonl",
            "frame_metrics.jsonl",
            "keyframe_metrics.jsonl",
            "submap_metrics.jsonl",
            "pair_metrics.jsonl",
            "correction_metrics.jsonl",
        ):
            path = self.root / name
            if not path.exists():
                path.write_text("", encoding="utf-8")

    def _append(self, file_name: str, module: str, payload: dict[str, Any]) -> None:
        event_index = self._event_counts.get(file_name, 0)
        self._event_counts[file_name] = event_index + 1
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "scene_name": self.scene_name,
            "sequence_id": self.scene_name,
            "dataset_name": self.dataset_name,
            "config_hash": self.config_hash,
            "timestamp": time.time(),
            "module": module,
            "event_index": event_index,
        }
        envelope.update(_to_serializable(payload))
        with open(self.root / file_name, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(envelope, sort_keys=True) + "\n")

    def emit_observation(self, payload: dict[str, Any]) -> None:
        self._append("observation_metrics.jsonl", "observation", payload)

    def emit_frame(self, payload: dict[str, Any]) -> None:
        self._append("frame_metrics.jsonl", "tracking", payload)

    def emit_keyframe(self, payload: dict[str, Any]) -> None:
        self._append("keyframe_metrics.jsonl", "mapping", payload)

    def emit_submap(self, payload: dict[str, Any]) -> None:
        self._append("submap_metrics.jsonl", "submap", payload)

    def emit_pair(self, payload: dict[str, Any]) -> None:
        self._append("pair_metrics.jsonl", "pair", payload)

    def emit_correction(self, payload: dict[str, Any]) -> None:
        self._append("correction_metrics.jsonl", "correction", payload)
