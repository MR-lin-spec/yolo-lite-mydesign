# -*- coding: utf-8 -*-
"""标定结果指标（utils 层，输出侧纯函数，无模型/数据依赖）。"""

from typing import Dict, Tuple

import numpy as np


def rot_err_deg(A: np.ndarray, B: np.ndarray) -> float:
    """两个 4x4 外参之间的旋转角误差（度）。"""
    dR = A[:3, :3] @ B[:3, :3].T
    c = (np.trace(dR) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def trans_err(A: np.ndarray, B: np.ndarray) -> float:
    """两个 4x4 外参之间的平移误差（米）。"""
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3]))


def to_camera(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """源坐标系点 → 相机系，只取前 3 维。"""
    return np.asarray(pts)[:, :3] @ T[:3, :3].T + T[:3, 3]


def project(pts_cam: np.ndarray, K: np.ndarray, hw: Tuple[int, int]):
    """相机系点 → 像素坐标；返回 (uv(N,2), valid(N,))。"""
    z = pts_cam[:, 2]
    uv = pts_cam[:, :2] / np.maximum(z[:, None], 1e-6) @ K[:2, :2].T + K[:2, 2]
    ok = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < hw[1])
          & (uv[:, 1] >= 0) & (uv[:, 1] < hw[0]))
    return uv, ok


def projection_error(pts: np.ndarray, A: np.ndarray, B: np.ndarray,
                     K: np.ndarray, hw: Tuple[int, int]) -> float:
    """同一批点分别用两个外参投影后的平均像素位移。"""
    ua, ma = project(to_camera(pts, A), K, hw)
    ub, mb = project(to_camera(pts, B), K, hw)
    ok = ma & mb
    if not ok.any():
        return float("nan")
    return float(np.linalg.norm(ua[ok] - ub[ok], axis=1).mean())


def compute_calib_metrics(Tb: np.ndarray, Ta: np.ndarray, Tgt: np.ndarray,
                          pts: np.ndarray, K: np.ndarray,
                          hw: Tuple[int, int]) -> Dict[str, float]:
    """训练前/后相对真值的完整指标字典。"""
    delta = np.linalg.inv(Tb) @ Ta
    metrics = {
        "rot_before_vs_gt_deg": rot_err_deg(Tb, Tgt),
        "rot_after_vs_gt_deg": rot_err_deg(Ta, Tgt),
        "trans_before_vs_gt_m": trans_err(Tb, Tgt),
        "trans_after_vs_gt_m": trans_err(Ta, Tgt),
        "delta_rot_deg": rot_err_deg(delta, np.eye(4)),
        "delta_trans_m": trans_err(delta, np.eye(4)),
        "proj_before_vs_gt_px": projection_error(pts, Tb, Tgt, K, hw),
        "proj_after_vs_gt_px": projection_error(pts, Ta, Tgt, K, hw),
        "proj_before_vs_after_px": projection_error(pts, Tb, Ta, K, hw),
        "img_hw": list(hw),
    }
    for key, kb, ka in (
        ("rot", "rot_before_vs_gt_deg", "rot_after_vs_gt_deg"),
        ("trans", "trans_before_vs_gt_m", "trans_after_vs_gt_m"),
        ("proj", "proj_before_vs_gt_px", "proj_after_vs_gt_px"),
    ):
        b, a = metrics[kb], metrics[ka]
        if np.isfinite(b) and b > 1e-9:
            metrics[f"{key}_improvement_pct"] = float((b - a) / b * 100.0)
    return metrics
