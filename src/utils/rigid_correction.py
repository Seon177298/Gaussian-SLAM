from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from src.utils.tracker_utils import multiply_quaternions


def _to_torch_transform(transform: np.ndarray | torch.Tensor, device: str | torch.device) -> torch.Tensor:
    if isinstance(transform, torch.Tensor):
        return transform.to(device=device, dtype=torch.float32)
    return torch.from_numpy(np.asarray(transform)).float().to(device)


def _rotation_quaternion_wxyz(transform: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(transform, torch.Tensor):
        rotation_matrix = transform.detach().cpu().numpy()[:3, :3]
    else:
        rotation_matrix = np.asarray(transform)[:3, :3]
    rotation = Rotation.from_matrix(rotation_matrix)
    try:
        quat_xyzw = rotation.as_quat(canonical=True)
    except TypeError:
        quat_xyzw = rotation.as_quat()
    quat_wxyz = np.roll(quat_xyzw, 1)
    return torch.from_numpy(quat_wxyz).float()


def apply_rigid_transform_to_points(
    points: torch.Tensor,
    transform: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    transform_t = _to_torch_transform(transform, points.device)
    ones = torch.ones((points.shape[0], 1), dtype=points.dtype, device=points.device)
    points_h = torch.cat([points, ones], dim=1)
    return (transform_t @ points_h.T).T[:, :3]


def apply_rigid_transform_to_quaternions(
    quaternions_wxyz: torch.Tensor,
    transform: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    rotation_quat = _rotation_quaternion_wxyz(transform).to(quaternions_wxyz.device)
    rotation_quat = rotation_quat.unsqueeze(0).repeat(quaternions_wxyz.shape[0], 1)
    transformed = multiply_quaternions(rotation_quat, quaternions_wxyz)
    return torch.nn.functional.normalize(transformed, dim=-1)


def apply_rigid_transform_to_gaussian_params(
    gaussian_params: dict[str, Any],
    transform: np.ndarray | torch.Tensor,
    clone: bool = True,
) -> dict[str, Any]:
    updated = {key: value.clone() if clone and isinstance(value, torch.Tensor) else value for key, value in gaussian_params.items()}
    updated["xyz"] = apply_rigid_transform_to_points(updated["xyz"], transform)
    updated["rotation"] = apply_rigid_transform_to_quaternions(updated["rotation"], transform)
    return updated


def apply_rigid_transform_to_c2ws(
    c2ws: torch.Tensor,
    transform: np.ndarray | torch.Tensor,
    frame_ids: list[int] | None = None,
) -> torch.Tensor:
    updated = c2ws.clone()
    transform_t = _to_torch_transform(transform, updated.device)
    if frame_ids is None:
        updated = transform_t.unsqueeze(0) @ updated
        return updated
    for frame_id in frame_ids:
        updated[frame_id] = transform_t @ updated[frame_id]
    return updated
