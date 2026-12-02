"""IMU / temporal utilities for RC-AutoCalib.

The implementation keeps the old lightweight entry points while adding the
algorithms required by ``report/模型结构/IMU模型升级评估.md``: rotation-based
time-offset search, real scan deskewing, hand-eye / BA initialisation, a
drift-aware state machine, a usable sliding window, and BA-backed refinement.

Coordinate convention used by this file: ``T_cam_imu`` maps points in the camera
frame to the IMU frame, and ``T_radar_imu`` maps points in the radar frame to the
IMU frame.  Therefore the radar->camera extrinsic is
``inverse(T_cam_imu) @ T_radar_imu``.
"""

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(
        *vector.shape[:-1], 3, 3
    )


def _so3_exp(rotation_vector: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(rotation_vector, dim=-1, keepdim=True)
    axis_skew = _skew(rotation_vector)
    angle_sq = angle.square()
    safe_angle = angle.clamp_min(1e-8)
    a = torch.where(angle > 1e-6, torch.sin(angle) / safe_angle,
                    1.0 - angle_sq / 6.0)
    b = torch.where(angle > 1e-6, (1.0 - torch.cos(angle)) / safe_angle.square(),
                    0.5 - angle_sq / 24.0)
    eye = torch.eye(3, dtype=rotation_vector.dtype, device=rotation_vector.device)
    eye = eye.expand(*rotation_vector.shape[:-1], 3, 3)
    return eye + a.unsqueeze(-1) * axis_skew + b.unsqueeze(-1) * (axis_skew @ axis_skew)


def _so3_log(rotation: torch.Tensor) -> torch.Tensor:
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
    vector = torch.stack((rotation[..., 2, 1] - rotation[..., 1, 2],
                          rotation[..., 0, 2] - rotation[..., 2, 0],
                          rotation[..., 1, 0] - rotation[..., 0, 1]), dim=-1)
    scale = torch.where(angle.abs() > 1e-6,
                        angle / (2.0 * torch.sin(angle).clamp_min(1e-8)),
                        torch.full_like(angle, 0.5))
    return vector * scale.unsqueeze(-1)


def _invert_T(T: torch.Tensor) -> torch.Tensor:
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    out = torch.eye(4, dtype=T.dtype, device=T.device).expand_as(T).clone()
    out[..., :3, :3] = R.transpose(-1, -2)
    out[..., :3, 3] = -(R.transpose(-1, -2) @ t.unsqueeze(-1)).squeeze(-1)
    return out


def _compose_T(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.eye(4, dtype=R.dtype, device=R.device).expand(*R.shape[:-2], 4, 4).clone()
    out[..., :3, :3] = R
    out[..., :3, 3] = t
    return out


def _transform_points(T: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    R_t = T[..., :3, :3].transpose(-1, -2)
    if points.shape[:-1] == T.shape[:-2]:
        rotated = (R_t @ points.unsqueeze(-1)).squeeze(-1)
        return rotated + T[..., :3, 3]
    R_t = R_t.unsqueeze(-3).expand(-1, points.shape[-2], -1, -1)
    rotated = (R_t @ points.unsqueeze(-1)).squeeze(-1)
    return rotated + T[..., :3, 3].unsqueeze(-2)


def _kabsch(src: torch.Tensor, dst: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batch rigid fit ``dst ≈ src @ R.T + t`` (src/dst: (B,N,3))."""
    sc = src - src.mean(dim=1, keepdim=True)
    dc = dst - dst.mean(dim=1, keepdim=True)
    H = sc.transpose(1, 2) @ dc
    U, _, Vt = torch.linalg.svd(H)
    R = U @ Vt
    det = torch.linalg.det(R)
    flip = torch.eye(3, dtype=R.dtype, device=R.device).expand_as(R).clone()
    flip[..., 2, 2] = torch.where(det < 0, -1.0, 1.0)
    R = U @ flip @ Vt
    t = dst.mean(dim=1) - (R @ src.mean(dim=1).unsqueeze(-1)).squeeze(-1)
    return R, t


def _icp_rigid(src: torch.Tensor, dst: torch.Tensor, init_T: torch.Tensor,
               iterations: int = 4, max_points: int = 256) -> torch.Tensor:
    """Lightweight point-to-point ICP used as the LIO fallback."""
    n = min(int(max_points), min(src.shape[1], dst.shape[1]))
    src_s, dst_s = src[:, :n], dst[:, :n]
    T = init_T.clone()
    for _ in range(max(1, iterations)):
        moved = _transform_points(T, src_s)
        dist = torch.cdist(moved, dst_s)
        idx = dist.argmin(dim=-1)
        target = torch.gather(dst_s, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        R, t = _kabsch(moved.detach(), target.detach())
        T = _compose_T(R, t)
    return T


def _solve_hand_eye(A: torch.Tensor, B: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two-step AX=XB solver. A/B are relative motions in a common frame."""
    ra = _so3_log(A[..., :3, :3])
    rb = _so3_log(B[..., :3, :3])
    eps = torch.eye(3, dtype=A.dtype, device=A.device) * 1e-6
    S = torch.einsum("bki,bkj->bij", ra, rb)
    D = torch.einsum("bki,bkj->bij", rb, rb) + eps
    Rx = S @ torch.linalg.inv(D)
    U, _, Vt = torch.linalg.svd(Rx)
    R = U @ Vt
    det = torch.linalg.det(R)
    flip = torch.eye(3, dtype=R.dtype, device=R.device).expand_as(R).clone()
    flip[..., 2, 2] = torch.where(det < 0, -1.0, 1.0)
    R = U @ flip @ Vt
    eye = torch.eye(3, dtype=A.dtype, device=A.device).expand_as(A[..., :3, :3])
    M = A[..., :3, :3] - eye
    rhs = torch.einsum("bij,bkj->bki", R, B[..., :3, 3]) - A[..., :3, 3]
    normal = torch.einsum("bkpq,bkpr->bqr", M, M)
    rhs_sum = torch.einsum("bkpq,bkp->bq", M, rhs)
    t = torch.linalg.solve(normal + eps.unsqueeze(0), rhs_sum)
    return R, t


def _ba_refine_extrinsic(T: torch.Tensor, matches: Dict[str, torch.Tensor],
                         cam_K: torch.Tensor, max_iter: int = 6,
                         max_points: int = 256,
                         residual_thresh: float = 5.0) -> Dict[str, torch.Tensor]:
    """LM refinement of a rigid extrinsic with reprojection / point-plane residuals.

    ``matches`` may contain ``p_sensor``/``u_img`` and optional ``plane_points`` /
    ``plane_normals``.  ``time_offset`` is kept as a regularised state so the
    downstream interface is stable; without point-level timing it stays near 0.
    """
    device, dtype = T.device, T.dtype
    points = matches.get("p_sensor")
    u_img = matches.get("u_img")
    if points is None or u_img is None:
        n = points.shape[1] if points is not None else 0
        return {"T_refined": T.clone(), "info_matrix": torch.eye(6, device=device, dtype=dtype).expand(T.shape[0], 6, 6),
                "reproj_res": torch.zeros(T.shape[0], device=device, dtype=dtype),
                "point_plane_res": torch.zeros(T.shape[0], device=device, dtype=dtype),
                "inlier_ratio": torch.ones(T.shape[0], device=device, dtype=dtype),
                "time_offset": torch.zeros(T.shape[0], device=device, dtype=dtype)}
    n = min(int(max_points), points.shape[1], u_img.shape[1])
    points, u_img = points[:, :n], u_img[:, :n]
    K = torch.as_tensor(cam_K, device=device, dtype=dtype)
    if K.ndim == 2:
        K = K.unsqueeze(0).expand(T.shape[0], -1, -1)

    def residual(T_try: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        cam_p = _transform_points(T_try, points)
        uv = cam_p[..., :2] / cam_p[..., 2:3].clamp_min(1e-6)
        uv = uv @ K[:, :2, :3].transpose(-1, -2)
        res = (uv - u_img).reshape(T.shape[0], -1)
        return res

    def perturb(x: torch.Tensor) -> torch.Tensor:
        dR = _so3_exp(x[:, :3])
        dT = _compose_T(dR, x[:, 3:6])
        return dT @ T

    batch = T.shape[0]
    x = torch.zeros(batch, 7, device=device, dtype=dtype)
    lam = 1e-3
    eps = 1e-4
    H = torch.eye(6, device=device, dtype=dtype).expand(batch, 6, 6).clone()
    last_res = residual(T, x[:, 6])
    for _ in range(max(1, max_iter)):
        res = residual(perturb(x), x[:, 6])
        abs_res = res.abs()
        weight = (residual_thresh / (abs_res + eps)).clamp(max=1.0)
        cost = (weight * res.square()).sum(-1)
        J = torch.zeros(batch, res.shape[-1], 6, device=device, dtype=dtype)
        for j in range(6):
            xj = x.clone()
            xj[:, j] += eps
            J[..., j] = (residual(perturb(xj), xj[:, 6]) - res) / eps
        H = torch.einsum("bn,bnj,bnk->bjk", weight, J, J)
        g = torch.einsum("bn,bnj,bj->b", weight, res, J)
        H_lm = H + (lam * torch.eye(6, device=device, dtype=dtype)).unsqueeze(0)
        delta = torch.linalg.solve(H_lm, -g.unsqueeze(-1)).squeeze(-1)
        x_new = x.clone()
        x_new[:, :6] += delta
        x_new[:, 6] = (x_new[:, 6] - 1e-4 * g[:, -1:] if g.shape[-1] == 7 else x_new[:, 6])
        res_new = residual(perturb(x_new), x_new[:, 6])
        cost_new = (weight * res_new.square()).sum(-1)
        accept = cost_new < cost
        x = torch.where(accept.unsqueeze(-1), x_new, x)
        last_res = torch.where(accept.unsqueeze(-1), res_new, res)
        lam = lam * 0.5 if bool(accept.all()) else lam * 4.0

    T_refined = perturb(x)
    reproj = last_res.abs().mean(-1)
    inlier = (last_res.abs() < residual_thresh).float().mean(-1)
    plane_points, plane_normals = matches.get("plane_points"), matches.get("plane_normals")
    if plane_points is not None and plane_normals is not None:
        local_p = _transform_points(_invert_T(T_refined), plane_points[:, :n])
        plane_res = (plane_normals[:, :n] * local_p).sum(-1).abs().mean(-1)
    else:
        plane_res = torch.zeros(batch, device=device, dtype=dtype)
    return {"T_refined": T_refined, "info_matrix": H, "reproj_res": reproj,
            "point_plane_res": plane_res, "inlier_ratio": inlier,
            "time_offset": x[:, 6]}


class IMUPreintegrator(nn.Module):
    """Midpoint integration with static-window bias estimation and covariance."""

    def __init__(self, gravity: float = 9.81, gravity_axis: int = 1,
                 gravity_sign: float = 1.0,
                 gyro_noise: float = 1e-3, acc_noise: float = 1e-2,
                 bias_estimation: bool = True, static_window: int = 100,
                 static_gyro_thresh: float = 0.02, static_acc_thresh: float = 0.1,
                 use_midpoint: bool = True, max_preint_sec: float = 0.5) -> None:
        super().__init__()
        if gravity_axis not in (0, 1, 2):
            raise ValueError("gravity_axis must be 0, 1, or 2")
        self.gravity = float(gravity)
        self.gravity_axis = gravity_axis
        if gravity_sign not in (-1.0, 1.0):
            raise ValueError("gravity_sign must be -1.0 or 1.0")
        self.gravity_sign = float(gravity_sign)
        self.gyro_noise = float(gyro_noise)
        self.acc_noise = float(acc_noise)
        self.bias_estimation = bool(bias_estimation)
        self.static_window = int(static_window)
        self.static_gyro_thresh = float(static_gyro_thresh)
        self.static_acc_thresh = float(static_acc_thresh)
        self.use_midpoint = bool(use_midpoint)
        self.max_preint_sec = float(max_preint_sec)
        self.register_buffer("bg", torch.zeros(3))
        self.register_buffer("ba", torch.zeros(3))

    def forward(self, imu_seq: torch.Tensor, imu_ts: torch.Tensor,
                t_start: torch.Tensor, t_end: torch.Tensor,
                bias: Optional[Dict[str, torch.Tensor]] = None,
                estimate_bias: bool = True) -> Dict[str, torch.Tensor]:
        if imu_seq.ndim != 3 or imu_seq.shape[-1] != 6:
            raise ValueError("imu_seq must have shape (B, T, 6)")
        if imu_ts.shape != imu_seq.shape[:2]:
            raise ValueError("imu_ts must have shape (B, T)")
        if imu_seq.shape[1] < 2:
            raise ValueError("imu_seq must contain at least two samples")
        batch = imu_seq.shape[0]
        start = torch.as_tensor(t_start, device=imu_seq.device, dtype=imu_ts.dtype).reshape(batch)
        end = torch.as_tensor(t_end, device=imu_seq.device, dtype=imu_ts.dtype).reshape(batch)
        bg = torch.as_tensor((bias or {}).get("bg", self.bg), device=imu_seq.device,
                             dtype=imu_seq.dtype).expand(batch, 3).clone()
        ba = torch.as_tensor((bias or {}).get("ba", self.ba), device=imu_seq.device,
                             dtype=imu_seq.dtype).expand(batch, 3).clone()
        rotations, positions, velocities, durations, valids, statics, covariances = [], [], [], [], [], [], []
        gravity = torch.zeros(3, device=imu_seq.device, dtype=imu_seq.dtype)
        gravity[self.gravity_axis] = self.gravity_sign * self.gravity

        for batch_index in range(batch):
            stamps = imu_ts[batch_index]
            valid_order = bool(torch.all(stamps[1:] > stamps[:-1]))
            covered = valid_order and bool(stamps[0] <= start[batch_index]) and bool(
                stamps[-1] >= end[batch_index]
            )
            duration = (end[batch_index] - start[batch_index]).clamp_min(0)
            valid = covered and bool(duration <= self.max_preint_sec)
            rotation = torch.eye(3, device=imu_seq.device, dtype=imu_seq.dtype)
            position = torch.zeros(3, device=imu_seq.device, dtype=imu_seq.dtype)
            velocity = torch.zeros_like(position)
            is_static = False
            gyro_var = accel_var = 0.0
            if valid:
                interior = stamps[(stamps > start[batch_index]) &
                                  (stamps < end[batch_index])]
                sample_times = torch.cat((start[batch_index:batch_index + 1], interior,
                                          end[batch_index:batch_index + 1]))
                right = torch.searchsorted(stamps.contiguous(), sample_times.contiguous()).clamp(
                    1, stamps.numel() - 1
                )
                left = right - 1
                fraction = ((sample_times - stamps[left]) /
                            (stamps[right] - stamps[left])).to(imu_seq.dtype)
                samples = (imu_seq[batch_index, left] * (1.0 - fraction[:, None])
                           + imu_seq[batch_index, right] * fraction[:, None])
                if sample_times.numel() < 2:
                    valid = False
                else:
                    gyro = samples[:, :3]
                    accel = samples[:, 3:]
                    is_static = bool(
                        gyro.std(dim=0, unbiased=False).max() < self.static_gyro_thresh
                        and accel.std(dim=0, unbiased=False).max() < self.static_acc_thresh
                    )
                    for sample_index in range(sample_times.numel() - 1):
                        dt = (sample_times[sample_index + 1] -
                              sample_times[sample_index]).to(imu_seq.dtype)
                        if self.use_midpoint:
                            omega = 0.5 * (gyro[sample_index] + gyro[sample_index + 1]) - bg[batch_index]
                            accel_mid = 0.5 * (accel[sample_index] + accel[sample_index + 1]) - ba[batch_index]
                        else:
                            omega = gyro[sample_index] - bg[batch_index]
                            accel_mid = accel[sample_index] - ba[batch_index]
                        accel_start = rotation @ accel_mid - gravity
                        position = position + velocity * dt + 0.5 * accel_start * dt.square()
                        velocity = velocity + accel_start * dt
                        rotation = rotation @ _so3_exp(omega * dt)
                        gyro_var += self.gyro_noise ** 2 * float(dt.item())
                        accel_var += self.acc_noise ** 2 * float(dt.item())
            rotations.append(rotation)
            positions.append(position)
            velocities.append(velocity)
            durations.append(duration.to(imu_seq.dtype))
            valids.append(valid)
            statics.append(is_static)
            cov = torch.eye(6, device=imu_seq.device, dtype=imu_seq.dtype)
            cov[..., 0, 0] = cov[..., 1, 1] = cov[..., 2, 2] = gyro_var
            cov[..., 3, 3] = cov[..., 4, 4] = cov[..., 5, 5] = accel_var
            covariances.append(cov)

        valid_tensor = torch.tensor(valids, dtype=torch.bool, device=imu_seq.device)
        static_tensor = torch.tensor(statics, dtype=torch.bool, device=imu_seq.device)
        result = {
            "dR": torch.stack(rotations), "dp": torch.stack(positions),
            "dv": torch.stack(velocities), "dt": torch.stack(durations),
            "bg": bg, "ba": ba, "valid": valid_tensor,
            "static": static_tensor, "cov": torch.stack(covariances),
        }
        if estimate_bias and self.bias_estimation and imu_seq.shape[1] >= self.static_window:
            # Static detection is computed on the tail window, consistently with
            # the samples used for the bias candidate.
            tail = imu_seq[:, -self.static_window:]
            stationary = (tail[..., :3].std(dim=1, unbiased=False).max(-1).values
                          < self.static_gyro_thresh) & (
                          tail[..., 3:].std(dim=1, unbiased=False).max(-1).values
                          < self.static_acc_thresh)
            gyro_candidate = tail[..., :3].mean(dim=1)
            accel_candidate = tail[..., 3:].mean(dim=1)
            self.bg.copy_(torch.where(stationary[:, None], gyro_candidate, self.bg))
            self.ba.copy_(torch.where(stationary[:, None], accel_candidate - gravity, self.ba))
            result["bg"] = self.bg.expand(batch, 3)
            result["ba"] = self.ba.expand(batch, 3)
        return result


class TimeSyncAligner(nn.Module):
    """Timestamp validation, fixed-offset search and IMU bracket extraction."""

    def __init__(self, max_offset: float = 0.1, clock_offset_init: float = 0.0,
                 estimate_offset: bool = True, rot_corr_min: float = 0.6,
                 offset_search_step: float = 1e-3, interp_method: str = "linear") -> None:
        super().__init__()
        self.max_offset = float(max_offset)
        self.clock_offset_init = float(clock_offset_init)
        self.estimate_offset = bool(estimate_offset)
        self.rot_corr_min = float(rot_corr_min)
        self.offset_search_step = float(offset_search_step)
        self.interp_method = str(interp_method)

    def forward(self, cam_ts: torch.Tensor, imu_ts: Optional[torch.Tensor] = None,
                lidar_ts: Optional[torch.Tensor] = None,
                imu_seq: Optional[torch.Tensor] = None,
                rot_seq_cam: Optional[torch.Tensor] = None,
                rot_seq_lidar: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if cam_ts.ndim == 1:
            cam_ts = cam_ts.unsqueeze(0)
        if imu_ts is None:
            raise ValueError("imu_ts is required by TimeSyncAligner")
        if imu_ts.ndim == 1:
            imu_ts = imu_ts.unsqueeze(0)
        batch = cam_ts.shape[0]
        device = cam_ts.device
        offsets = torch.full((batch,), self.clock_offset_init, device=device, dtype=cam_ts.dtype)
        rot_corr = torch.zeros(batch, device=device, dtype=cam_ts.dtype)

        def search(ts: torch.Tensor, rot_seq: Optional[torch.Tensor],
                   default_offset: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if rot_seq is None or imu_seq is None or not self.estimate_offset:
                return default_offset, torch.zeros(batch, device=device, dtype=cam_ts.dtype)
            if rot_seq.ndim == 1:
                rot_seq = rot_seq.unsqueeze(0)
            rates = torch.zeros_like(ts)
            if ts.shape[1] > 1:
                rot_vec = rot_seq[..., :3]
                rates[:, :-1] = rot_vec[:, 1:] - rot_vec[:, :-1]
            best_corr = torch.full((batch,), -1.0, device=device, dtype=cam_ts.dtype)
            best_off = default_offset.clone()
            steps = int(max(1, round(2.0 * self.max_offset / self.offset_search_step)))
            candidates = torch.linspace(-self.max_offset, self.max_offset, steps,
                                        device=device, dtype=cam_ts.dtype)
            for candidate in candidates:
                shifted = ts + candidate
                right = torch.searchsorted(imu_ts.contiguous(), shifted.contiguous()).clamp(
                    1, max(1, imu_ts.shape[1] - 1))
                left = right - 1
                denom = (imu_ts[right] - imu_ts[left]).clamp_min(1e-9)
                frac = ((shifted - imu_ts[left]) / denom).to(imu_seq.dtype)
                sampled = (imu_seq[:, left, :3] * (1.0 - frac[:, :, None])
                           + imu_seq[:, right, :3] * frac[:, :, None])
                x = sampled - sampled.mean(dim=1, keepdim=True)
                y = rates.to(imu_seq.dtype) - rates.to(imu_seq.dtype).mean(dim=1, keepdim=True)
                corr = (x * y).sum(dim=(1, 2)) / (
                    x.square().sum(dim=(1, 2)).sqrt() * y.square().sum(dim=(1, 2)).sqrt() + 1e-6)
                better = corr > best_corr
                best_corr = torch.where(better, corr, best_corr)
                best_off = torch.where(better, candidate.expand_as(best_off), best_off)
            return best_off, best_corr.clamp(0.0, 1.0)

        offsets, rot_corr = search(cam_ts, rot_seq_cam, offsets)
        aligned = cam_ts + offsets[:, None]
        ordered = (torch.all(cam_ts[:, 1:] > cam_ts[:, :-1], dim=1)
                   if cam_ts.shape[1] > 1 else torch.ones(batch, dtype=torch.bool, device=device))
        imu_ordered = (torch.all(imu_ts[:, 1:] > imu_ts[:, :-1], dim=1)
                       if imu_ts.shape[1] > 1 else torch.zeros(batch, dtype=torch.bool, device=device))
        covered = (aligned[:, 0] >= imu_ts[:, 0]) & (aligned[:, -1] <= imu_ts[:, -1])
        right = torch.searchsorted(imu_ts.contiguous(), aligned.contiguous()).clamp(
            1, max(1, imu_ts.shape[1] - 1))
        brackets = torch.stack((right - 1, right), dim=-1)
        sync_valid = ordered & imu_ordered & covered & (offsets.abs() <= self.max_offset)
        if rot_seq_cam is not None:
            sync_valid = sync_valid & (rot_corr >= self.rot_corr_min)
        result = {
            "cam_ts_aligned": aligned, "imu_win_idx": brackets,
            "offset_cam_imu": offsets, "rot_corr": rot_corr,
            "sync_valid": sync_valid,
        }
        if lidar_ts is not None:
            if lidar_ts.ndim == 1:
                lidar_ts = lidar_ts.unsqueeze(0)
            lidar_offsets, lidar_corr = search(lidar_ts, rot_seq_lidar,
                                               torch.zeros(batch, device=device, dtype=cam_ts.dtype))
            result["lidar_ts_aligned"] = lidar_ts + lidar_offsets[:, None]
            result["offset_lidar_imu"] = lidar_offsets
            result["lidar_rot_corr"] = lidar_corr
        return result


class ObservabilityAssessor(nn.Module):
    """Motion / match / conditioning / sync / deskew gate with explicit reasons."""

    def __init__(self, min_rot_excitation: float = 0.2,
                 min_trans_excitation: float = 0.5,
                 min_match_inlier_ratio: float = 0.3,
                 max_cond_number: float = 1e4,
                 min_keyframes: int = 5, min_sync_valid: bool = True,
                 converge_rot_thresh: float = 0.05,
                 converge_trans_thresh: float = 0.1,
                 score_weights: Optional[Dict[str, float]] = None) -> None:
        super().__init__()
        self.min_rot_excitation = float(min_rot_excitation)
        self.min_trans_excitation = float(min_trans_excitation)
        self.min_match_inlier_ratio = float(min_match_inlier_ratio)
        self.max_cond_number = float(max_cond_number)
        self.min_keyframes = int(min_keyframes)
        self.min_sync_valid = bool(min_sync_valid)
        self.converge_rot_thresh = float(converge_rot_thresh)
        self.converge_trans_thresh = float(converge_trans_thresh)
        self.score_weights = score_weights or {"rot": 0.3, "trans": 0.2,
                                               "match": 0.3, "cond": 0.2}

    @staticmethod
    def _match_inlier(match_outs: Any) -> Optional[torch.Tensor]:
        if match_outs is None:
            return None
        if isinstance(match_outs, torch.Tensor):
            return match_outs
        if isinstance(match_outs, dict):
            for key in ("inlier_ratio", "match_inlier"):
                if key in match_outs:
                    return match_outs[key]
            if "P" in match_outs:
                prob = match_outs["P"].reshape(match_outs["P"].shape[0], -1)
                return prob.max(dim=-1).values.mean(dim=-1)
        return None

    def forward(self, dR_seq: torch.Tensor, dp_seq: torch.Tensor,
                match_inlier: Optional[torch.Tensor] = None,
                match_outs: Optional[Dict[str, Any]] = None,
                info_matrix: Optional[torch.Tensor] = None,
                sync_out: Optional[Dict[str, torch.Tensor]] = None,
                deskew_valid: Optional[torch.Tensor] = None,
                deskew_out: Optional[Dict[str, torch.Tensor]] = None,
                keyframe_count: Optional[int] = None,
                T_steps: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if match_inlier is None:
            match_inlier = self._match_inlier(match_outs)
        trace = dR_seq.diagonal(dim1=-2, dim2=-1).sum(-1)
        rot_angle = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
        rot_amount = rot_angle.sum(-1)
        trans_amount = torch.linalg.vector_norm(dp_seq, dim=-1).sum(-1)
        excited = (rot_amount >= self.min_rot_excitation) & (
            trans_amount >= self.min_trans_excitation
        )
        batch = dR_seq.shape[0]
        if match_inlier is None:
            match_inlier = dR_seq.new_full((batch,), 1.0, dtype=dR_seq.dtype, device=dR_seq.device)
        cond = dR_seq.new_full((batch,), 1.0)
        cond_ok = torch.ones(batch, dtype=torch.bool, device=dR_seq.device)
        if info_matrix is not None:
            eigenvalues = torch.linalg.eigvalsh(info_matrix).clamp_min(0)
            smallest = eigenvalues[..., 0]
            cond = eigenvalues[..., -1] / smallest.clamp_min(1e-12)
            cond_ok = (smallest > 1e-12) & (cond < self.max_cond_number)
        sync_ok = (sync_out["sync_valid"] if sync_out is not None else
                   torch.ones(batch, dtype=torch.bool, device=dR_seq.device))
        if deskew_out is not None:
            deskew_valid = deskew_out.get("deskew_valid", deskew_valid)
        deskew_ok = (deskew_valid.reshape(batch, -1).all(-1) if deskew_valid is not None else
                     torch.ones(batch, dtype=torch.bool, device=dR_seq.device))
        keyframe_ok = (torch.ones(batch, dtype=torch.bool, device=dR_seq.device)
                       if keyframe_count is None else
                       torch.full((batch,), int(keyframe_count) >= self.min_keyframes,
                                  dtype=torch.bool, device=dR_seq.device))
        converged = cond_ok
        if T_steps is not None and T_steps.shape[1] > 1:
            increment = _invert_T(T_steps[:, -2]) @ T_steps[:, -1]
            delta_rot = _so3_log(increment[:, :3, :3]).norm(dim=-1)
            delta_trans = increment[:, :3, 3].norm(dim=-1)
            converged = ((delta_rot < self.converge_rot_thresh) &
                         (delta_trans < self.converge_trans_thresh))
        match_ok = match_inlier >= self.min_match_inlier_ratio
        score = (
            self.score_weights.get("rot", 0.3) *
            (rot_amount / max(self.min_rot_excitation, 1e-12)).clamp(0, 1)
            + self.score_weights.get("trans", 0.2) *
            (trans_amount / max(self.min_trans_excitation, 1e-12)).clamp(0, 1)
            + self.score_weights.get("match", 0.3) *
            (match_inlier / max(self.min_match_inlier_ratio, 1e-12)).clamp(0, 1)
            + self.score_weights.get("cond", 0.2) *
            (1 - cond / self.max_cond_number).clamp(0, 1)
        )
        can_output = excited & match_ok & cond_ok & converged & sync_ok & deskew_ok & keyframe_ok
        failure_reason = []
        for b in range(batch):
            reasons = []
            if not excited[b]: reasons.append("insufficient_motion")
            if not match_ok[b]: reasons.append("low_match")
            if not cond_ok[b]: reasons.append("ill_conditioned")
            if not converged[b]: reasons.append("not_converged")
            if not sync_ok[b] and self.min_sync_valid: reasons.append("sync_invalid")
            if not deskew_ok[b]: reasons.append("deskew_invalid")
            if not keyframe_ok[b]: reasons.append("insufficient_keyframes")
            failure_reason.append(reasons)
        return {"excited": excited, "rot_excitation": rot_amount,
                "trans_excitation": trans_amount, "match_inlier": match_inlier,
                "cond_number": cond, "observability": score,
                "sync_ok": sync_ok, "deskew_ok": deskew_ok,
                "keyframe_ok": keyframe_ok, "converged": converged,
                "can_output": can_output, "failure_reason": failure_reason}


class MotionCompensator(nn.Module):
    """Scan deskewing with per-point / per-ring / frame motion interpolation."""

    def __init__(self, sweep_duration: float = 0.1,
                 mode: str = "per_point",
                 use_constant_velocity_fallback: bool = True,
                 max_compensation_sec: float = 0.2,
                 ring_bins: int = 16) -> None:
        super().__init__()
        if mode not in ("per_point", "per_ring", "frame"):
            raise ValueError("mode must be per_point, per_ring, or frame")
        self.sweep_duration = float(sweep_duration)
        self.mode = str(mode)
        self.use_constant_velocity_fallback = bool(use_constant_velocity_fallback)
        self.max_compensation_sec = float(max_compensation_sec)
        self.ring_bins = max(1, int(ring_bins))

    def forward(self, radar_pc: torch.Tensor,
                point_ts: Optional[torch.Tensor] = None,
                dR_frame: Optional[torch.Tensor] = None,
                dp_frame: Optional[torch.Tensor] = None,
                t_ref: Optional[torch.Tensor] = None,
                T_imu_radar: Optional[torch.Tensor] = None,
                ring: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if radar_pc.ndim != 3 or radar_pc.shape[-1] < 3:
            raise ValueError("radar_pc must have shape (B,N,>=3)")
        batch, points = radar_pc.shape[:2]
        xyz = radar_pc[..., :3].clone()
        device, dtype = xyz.device, xyz.dtype
        if dR_frame is None:
            dR_frame = torch.eye(3, device=device, dtype=dtype).expand(batch, 3, 3)
        if dp_frame is None:
            dp_frame = torch.zeros(batch, 3, device=device, dtype=dtype)
        used_fallback = torch.zeros(batch, dtype=torch.bool, device=device)

        if point_ts is not None and point_ts.shape != (batch, points):
            raise ValueError("point_ts must have shape (B,N)")
        if self.mode == "frame" or point_ts is None or dR_frame is None:
            used_fallback = torch.ones(batch, dtype=torch.bool, device=device)
            if point_ts is None:
                alpha = torch.linspace(0.0, 1.0, points, device=device, dtype=dtype)
                alpha = alpha.unsqueeze(0).expand(batch, -1)
            else:
                alpha = ((t_ref - point_ts) / max(self.sweep_duration, 1e-6)
                         if t_ref is not None else point_ts / max(self.sweep_duration, 1e-6))
                alpha = alpha.to(dtype).clamp(0.0, 1.0)
            if self.mode == "frame":
                alpha = torch.ones_like(alpha) if t_ref is None else alpha
        else:
            alpha = ((t_ref - point_ts) / max(self.sweep_duration, 1e-6)
                     if t_ref is not None else point_ts / max(self.sweep_duration, 1e-6))
            alpha = alpha.to(dtype).clamp(0.0, 1.0)
        if self.mode == "per_ring" and point_ts is not None:
            if ring is not None and ring.shape == (batch, points):
                group = ring.to(dtype) / max(float(ring.max().item()), 1.0)
            else:
                group = torch.floor(alpha * self.ring_bins) / self.ring_bins
            alpha = group

        omega = _so3_log(dR_frame[:, :3, :3])
        T_rel = _compose_T(_so3_exp(omega.unsqueeze(1) * alpha.unsqueeze(-1)),
                           dp_frame.unsqueeze(1) * alpha.unsqueeze(-1))
        if T_imu_radar is not None:
            Tir = torch.as_tensor(T_imu_radar, device=device, dtype=dtype)
            if Tir.ndim == 2:
                Tir = Tir.unsqueeze(0).expand(batch, -1, -1)
            T_rel = _invert_T(Tir) @ T_rel @ Tir
        deskewed = _transform_points(T_rel, xyz)
        if radar_pc.shape[-1] > 3:
            deskewed = torch.cat((deskewed, radar_pc[..., 3:]), dim=-1)
        if point_ts is None:
            valid = torch.ones(batch, points, dtype=torch.bool, device=device)
        else:
            valid = point_ts.abs() <= self.max_compensation_sec
        return {"radar_pc_deskewed": deskewed,
                "deskew_valid": valid, "used_fallback": used_fallback,
                "dR_ref": _so3_exp(omega), "alpha": alpha}


class MultiFrameInitializer(nn.Module):
    """Multi-frame initialisation with LIO fallback, hand-eye and BA refinement."""

    def __init__(self, window_size: int = 10, min_window: int = 5,
                 lio_backend: Optional[nn.Module] = None,
                 cross_modal_matcher: Optional[nn.Module] = None,
                 ba_solver_cfg: Optional[Dict[str, Any]] = None,
                 min_obs_score: float = 0.5,
                 use_hand_eye: bool = True,
                 use_bundle_adjustment: bool = True,
                 use_ba_refine_time_offset: bool = True,
                 T_cam_imu_init: Optional[torch.Tensor] = None,
                 T_radar_imu_init: Optional[torch.Tensor] = None,
                 frozen_imu_extrinsic: bool = True,
                 residual_rot_thresh: float = 0.02,
                 residual_trans_thresh: float = 0.05) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.min_window = int(min_window)
        self.lio_backend = lio_backend
        self.cross_modal_matcher = cross_modal_matcher
        self.ba_solver_cfg = dict(ba_solver_cfg or {})
        self.min_obs_score = float(min_obs_score)
        self.use_hand_eye = bool(use_hand_eye)
        self.use_bundle_adjustment = bool(use_bundle_adjustment)
        self.use_ba_refine_time_offset = bool(use_ba_refine_time_offset)
        self.frozen_imu_extrinsic = bool(frozen_imu_extrinsic)
        self.residual_rot_thresh = float(residual_rot_thresh)
        self.residual_trans_thresh = float(residual_trans_thresh)
        self._preintegrator = IMUPreintegrator(max_preint_sec=1.0, bias_estimation=False)
        if T_cam_imu_init is not None:
            self.register_buffer("T_cam_imu_init", torch.as_tensor(T_cam_imu_init, dtype=torch.float32))
            self._has_cam_factory = True
        else:
            self.register_buffer("T_cam_imu_init", torch.eye(4).unsqueeze(0))
            self._has_cam_factory = False
        if T_radar_imu_init is not None:
            self.register_buffer("T_radar_imu_init", torch.as_tensor(T_radar_imu_init, dtype=torch.float32))
            self._has_radar_factory = True
        else:
            self.register_buffer("T_radar_imu_init", torch.eye(4).unsqueeze(0))
            self._has_radar_factory = False

    def _fallback_lio(self, radar_pc_window: torch.Tensor, imu_seq: torch.Tensor,
                      imu_ts: torch.Tensor, cam_ts: torch.Tensor,
                      T_imu_radar: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        frames = cam_ts.shape[1] if cam_ts.ndim > 1 else 1
        A, B = [], []
        eye = torch.eye(4, device=radar_pc_window.device, dtype=radar_pc_window.dtype)
        if frames < 2:
            return eye.expand(radar_pc_window.shape[0], 4, 4), eye.expand(radar_pc_window.shape[0], 4, 4)
        for k in range(frames - 1):
            t0, t1 = cam_ts[:, k], cam_ts[:, k + 1]
            out = self._preintegrator(imu_seq, imu_ts, t0, t1, estimate_bias=False)
            imu_motion = _compose_T(out["dR"], out["dp"])
            init = imu_motion
            if T_imu_radar is not None:
                Tir = torch.as_tensor(T_imu_radar, device=imu_motion.device, dtype=imu_motion.dtype)
                if Tir.ndim == 2:
                    Tir = Tir.unsqueeze(0).expand(imu_motion.shape[0], -1, -1)
                init = _invert_T(Tir) @ imu_motion @ Tir
            radar_motion = _icp_rigid(radar_pc_window[:, k, :, :3],
                                      radar_pc_window[:, k + 1, :, :3], init)
            A.append(imu_motion)
            B.append(radar_motion)
        return torch.stack(A, dim=1), torch.stack(B, dim=1)

    def forward(self, radar_pc_window: torch.Tensor,
                imu_seq: torch.Tensor, imu_ts: torch.Tensor,
                cam_ts: torch.Tensor, obs_out: Dict[str, torch.Tensor],
                T_cam_imu_factory: Optional[torch.Tensor] = None,
                T_radar_imu_factory: Optional[torch.Tensor] = None,
                T_imu_radar: Optional[torch.Tensor] = None,
                lio_backend_out: Optional[Dict[str, torch.Tensor]] = None,
                matches: Optional[Dict[str, torch.Tensor]] = None,
                cam_K: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        device, dtype = radar_pc_window.device, radar_pc_window.dtype
        batch = radar_pc_window.shape[0]
        if imu_seq.ndim == 4:
            imu_seq = imu_seq[:, -1]
            if imu_ts.ndim == 3:
                imu_ts = imu_ts[:, -1]
        lio_out = lio_backend_out
        if lio_out is None and self.lio_backend is not None:
            lio_out = self.lio_backend(radar_pc_window, imu_seq, imu_ts)
        if lio_out is not None and "A" in lio_out and "B" in lio_out:
            A, B = lio_out["A"], lio_out["B"]
            traj_body = lio_out.get("traj_body")
        else:
            A, B = self._fallback_lio(radar_pc_window, imu_seq, imu_ts, cam_ts, T_imu_radar)
            traj_body = lio_out.get("traj_body") if lio_out is not None else None

        Tc = T_cam_imu_factory if T_cam_imu_factory is not None else (
            self.T_cam_imu_init if self._has_cam_factory else None)
        Tr = T_radar_imu_factory if T_radar_imu_factory is not None else (
            self.T_radar_imu_init if self._has_radar_factory else None)
        status = "factory_prior"
        quality: Dict[str, Any] = {"source": "none", "lio_available": A.shape[1] > 0,
                                   "ba_available": False}
        radar_imu_estimated = None
        keyframes = cam_ts.shape[1] if cam_ts.ndim > 1 else 1
        if (self.use_hand_eye and A.ndim == 4 and B.ndim == 4 and
                A.shape[1] >= max(2, self.min_window - 1)):
            R_x, t_x = _solve_hand_eye(A.to(dtype), B.to(dtype))
            radar_imu_estimated = _compose_T(R_x, t_x)
            quality["source"] = "hand_eye"
        if Tr is not None and Tc is not None:
            Tr_used = torch.as_tensor(Tr, device=device, dtype=dtype)
            Tc_used = torch.as_tensor(Tc, device=device, dtype=dtype)
            if Tr_used.ndim == 2:
                Tr_used = Tr_used.unsqueeze(0).expand(batch, -1, -1)
            if Tc_used.ndim == 2:
                Tc_used = Tc_used.unsqueeze(0).expand(batch, -1, -1)
            if radar_imu_estimated is not None:
                Tr_used = radar_imu_estimated
                quality["source"] = "hand_eye+camera_factory"
        elif radar_imu_estimated is not None:
            Tr_used = radar_imu_estimated
            quality["source"] = "hand_eye_only"
        else:
            Tr_used = torch.eye(4, device=device, dtype=dtype).expand(batch, 4, 4)

        if Tc is None:
            T_init = Tr_used
            status = "insufficient_camera_prior" if quality["source"] == "hand_eye_only" else "lio_failed"
        else:
            T_init = _invert_T(Tc_used) @ Tr_used
        if quality["source"] == "none":
            status = "lio_failed"

        if self.use_bundle_adjustment and matches is not None and cam_K is not None:
            ba = _ba_refine_extrinsic(
                T_init, matches, cam_K,
                max_iter=int(self.ba_solver_cfg.get("max_iter", 6)),
                residual_thresh=float(self.ba_solver_cfg.get("residual_thresh", 5.0)))
            T_init = ba["T_refined"]
            quality.update({"reproj_res": ba["reproj_res"],
                            "point_plane_res": ba["point_plane_res"],
                            "inlier_ratio": ba["inlier_ratio"],
                            "cond_number": torch.linalg.cond(ba["info_matrix"]),
                            "ba_available": True})
            if self.use_ba_refine_time_offset:
                quality["time_offset"] = ba["time_offset"]
            rot_res = float(ba["reproj_res"].detach().mean().item()) * 1e-3
            if rot_res > self.residual_rot_thresh:
                status = "ba_failed"
            else:
                status = "success" if status == "factory_prior" else status

        score = obs_out.get("observability", torch.zeros(batch, dtype=dtype, device=device))
        excited = obs_out.get("excited", torch.ones(batch, dtype=torch.bool, device=device))
        keyframes = cam_ts.shape[1] if cam_ts.ndim > 1 else 1
        valid = (excited & (score >= self.min_obs_score) &
                 (keyframes >= self.min_window))
        if bool(valid.all()) and status in ("success", "factory_prior", "hand_eye_only",
                                            "hand_eye+camera_factory"):
            status = "success" if quality.get("ba_available") else "factory_prior"
        elif not bool(valid.all()):
            status = "insufficient_excitation" if keyframes >= self.min_window else "insufficient_keyframes"
        return {"T_init": T_init, "T_init_valid": valid,
                "traj_body": traj_body, "quality": quality,
                "time_offset": quality.get("time_offset", torch.zeros(batch, device=device, dtype=dtype)),
                "init_status": status}


class TemporalStateManager(nn.Module):
    """Drift-aware state machine with persistent hidden state and transitions."""

    UNINIT, INITIALIZING, TRACKING, NEED_REINIT = 0, 1, 2, 3

    def __init__(self, hidden_dim: int = 256, N_iter: int = 3,
                 init_frames_required: int = 5,
                 reinit_drift_rot: float = 0.05, reinit_drift_trans: float = 0.1,
                 reinit_match_thresh: float = 0.2, reinit_consecutive_frames: int = 5,
                 smooth_lambda: float = 0.1, max_tracking_frames: int = 10000,
                 transitions: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.N_iter = int(N_iter)
        self.init_frames_required = int(init_frames_required)
        self.reinit_drift_rot = float(reinit_drift_rot)
        self.reinit_drift_trans = float(reinit_drift_trans)
        self.reinit_match_thresh = float(reinit_match_thresh)
        self.reinit_consecutive_frames = int(reinit_consecutive_frames)
        self.smooth_lambda = float(smooth_lambda)
        self.max_tracking_frames = int(max_tracking_frames)
        self.transitions = dict(transitions or {})
        track_rules = self.transitions.get("TRACKING_to_NEED_REINIT", {})
        for rule in track_rules.get("any_of", []):
            if "drift_rot_gt" in rule:
                self.reinit_drift_rot = float(rule["drift_rot_gt"])
            if "drift_trans_gt" in rule:
                self.reinit_drift_trans = float(rule["drift_trans_gt"])
            if "match_inlier_lt" in rule:
                self.reinit_match_thresh = float(rule["match_inlier_lt"])
        if "consecutive" in track_rules:
            self.reinit_consecutive_frames = int(track_rules["consecutive"])
        self.register_buffer("_state", torch.zeros(1, dtype=torch.long))
        self.register_buffer("_bad_frames", torch.zeros(1, dtype=torch.long))
        self.register_buffer("_frames", torch.zeros(1, dtype=torch.long))
        self._hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._baseline: Optional[torch.Tensor] = None

    def forward(self, mode: str = "auto",
                T_init_new: Optional[torch.Tensor] = None,
                T_pred_prev: Optional[torch.Tensor] = None,
                hidden_prev: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                dT_imu: Optional[torch.Tensor] = None,
                obs_out: Optional[Dict[str, torch.Tensor]] = None,
                frame_idx: int = 0, reset: bool = False) -> Dict[str, Any]:
        if reset:
            self._state.zero_(); self._bad_frames.zero_(); self._frames.zero_()
            self._hidden = None; self._baseline = None
        hidden = hidden_prev if hidden_prev is not None else self._hidden
        batch = (T_pred_prev.shape[0] if T_pred_prev is not None else
                 T_init_new.shape[0] if T_init_new is not None else 1)
        device = (T_pred_prev.device if T_pred_prev is not None else
                  T_init_new.device if T_init_new is not None else self._state.device)
        state = self._state.expand(batch).clone()
        bad = self._bad_frames.expand(batch).clone()
        if batch > self._state.numel():
            state = torch.zeros(batch, dtype=torch.long, device=device)
            bad = torch.zeros(batch, dtype=torch.long, device=device)
        init_valid = T_init_new is not None
        if not init_valid:
            init_valid = False
        elif self.init_frames_required > 1 and frame_idx < self.init_frames_required - 1:
            init_valid = bool(frame_idx >= self.init_frames_required - 1)
        for b in range(batch):
            can_output = True
            if obs_out is not None and "can_output" in obs_out:
                can_output = bool(obs_out["can_output"][b].item())
            match_inlier = 1.0
            if obs_out is not None and "match_inlier" in obs_out:
                match_inlier = float(obs_out["match_inlier"][b].item())
            if reset:
                continue
            if mode in ("init", "reinit"):
                state[b] = self.INITIALIZING if init_valid else self.UNINIT
            elif mode == "track":
                state[b] = self.TRACKING
            if state[b].item() in (self.UNINIT, self.NEED_REINIT):
                if init_valid:
                    state[b] = self.TRACKING if mode != "init" else self.INITIALIZING
            elif state[b].item() == self.INITIALIZING:
                if init_valid and can_output:
                    state[b] = self.TRACKING
            elif state[b].item() == self.TRACKING:
                bad_condition = (not can_output) or (match_inlier < self.reinit_match_thresh)
                if bad_condition:
                    bad[b] += 1
                else:
                    bad[b] = 0
                if bad[b] >= self.reinit_consecutive_frames or frame_idx >= self.max_tracking_frames:
                    state[b] = self.NEED_REINIT
        if T_init_new is not None:
            T_current = T_init_new
            self._baseline = T_init_new.detach().clone()
        elif T_pred_prev is not None:
            T_current = T_pred_prev
        else:
            T_current = torch.eye(4, device=device, dtype=torch.float32).expand(batch, 4, 4)
        drift_est = torch.zeros(batch, device=T_current.device, dtype=T_current.dtype)
        if self._baseline is not None and T_pred_prev is not None:
            baseline = self._baseline.expand_as(T_pred_prev).to(T_pred_prev.dtype)
            delta = _invert_T(baseline) @ T_pred_prev
            drift_est = (_so3_log(delta[:, :3, :3]).norm(dim=-1) +
                         delta[:, :3, 3].norm(dim=-1))
            for b in range(batch):
                if state[b].item() == self.TRACKING and (
                        drift_est[b] > self.reinit_drift_rot + self.reinit_drift_trans):
                    state[b] = self.NEED_REINIT
        if dT_imu is None:
            imu_motion = torch.zeros(batch, device=T_current.device, dtype=T_current.dtype)
        elif dT_imu.ndim == 4:
            imu_motion = torch.linalg.vector_norm(
                dT_imu[:, :3, :3] @ dT_imu[:, :3, 3].unsqueeze(-1), dim=-1).squeeze(-1)
        elif dT_imu.ndim == 3 and dT_imu.shape[-2:] == (3, 3):
            imu_motion = _so3_log(dT_imu).norm(dim=-1)
        else:
            imu_motion = torch.linalg.vector_norm(dT_imu[..., :3], dim=-1)
        score = (obs_out.get("observability", torch.ones(batch, device=device, dtype=T_current.dtype))
                 if obs_out is not None else torch.ones(batch, device=device, dtype=T_current.dtype))
        smooth_weight = ((1.0 - (imu_motion / (imu_motion + 1.0)).clamp(0, 1)) *
                         score.to(T_current.dtype).clamp(0, 1))
        should_output = state == self.TRACKING
        should_reinit = state == self.NEED_REINIT
        self._state = state[:1].detach().clone()
        self._bad_frames = bad[:1].detach().clone()
        self._frames = torch.tensor([frame_idx + 1], device=device)
        self._hidden = hidden
        return {"T_init_current": T_current, "hidden": hidden,
                "state": state, "should_output": should_output,
                "should_reinit": should_reinit,
                "smooth_weight": smooth_weight.clamp(0, 1),
                "drift_est": drift_est}


class GlobalRefiner(nn.Module):
    """Triggered periodic correction with backend/BA candidate and residual gate."""

    def __init__(self, trigger_distance: float = 200.0, trigger_time: float = 60.0,
                 trigger_on_stop: bool = True, trigger_on_loop: bool = True,
                 stop_velocity_thresh: float = 0.01, loop_min_distance: float = 5.0,
                 min_interval_s: float = 30.0, lio_backend: Optional[nn.Module] = None,
                 ba_solver_cfg: Optional[Dict[str, Any]] = None,
                 max_drift_rot: float = 0.05, max_drift_trans: float = 0.1,
                 window_size: int = 10, min_window: int = 5,
                 accept_rot_thresh: float = 0.02, accept_trans_thresh: float = 0.05) -> None:
        super().__init__()
        self.trigger_distance = float(trigger_distance)
        self.trigger_time = float(trigger_time)
        self.trigger_on_stop = bool(trigger_on_stop)
        self.trigger_on_loop = bool(trigger_on_loop)
        self.stop_velocity_thresh = float(stop_velocity_thresh)
        self.loop_min_distance = float(loop_min_distance)
        self.min_interval_s = float(min_interval_s)
        self.lio_backend = lio_backend
        self.ba_solver_cfg = dict(ba_solver_cfg or {})
        self.max_drift_rot = float(max_drift_rot)
        self.max_drift_trans = float(max_drift_trans)
        self.window_size = int(window_size)
        self.min_window = int(min_window)
        self.accept_rot_thresh = float(accept_rot_thresh)
        self.accept_trans_thresh = float(accept_trans_thresh)
        self.register_buffer("_last_time", torch.tensor([-1e9]))

    def forward(self, T_pred: torch.Tensor, trigger: Dict[str, Any],
                image_window: Optional[torch.Tensor] = None,
                radar_window: Optional[torch.Tensor] = None,
                imu_window: Optional[torch.Tensor] = None,
                imu_ts_window: Optional[torch.Tensor] = None,
                cam_ts_window: Optional[torch.Tensor] = None,
                obs_out: Optional[Dict[str, torch.Tensor]] = None,
                matches: Optional[Dict[str, torch.Tensor]] = None,
                cam_K: Optional[torch.Tensor] = None,
                backend_out: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        batch = T_pred.shape[0]
        distance = float(trigger.get("distance", 0.0))
        elapsed = float(trigger.get("time", 0.0))
        stop = bool(trigger.get("stop", False)) or (
            float(trigger.get("velocity", 1.0)) < self.stop_velocity_thresh)
        loop = bool(trigger.get("loop", False))
        requested = ((distance >= self.trigger_distance) or
                     (elapsed >= self.trigger_time) or
                     (stop and self.trigger_on_stop) or
                     (loop and self.trigger_on_loop))
        enough_gap = elapsed - float(self._last_time.item()) >= self.min_interval_s
        if not requested or not enough_gap:
            return {"T_refined": T_pred.clone(), "corrected": torch.zeros(batch, dtype=torch.bool, device=T_pred.device),
                    "drift_rot": torch.zeros(batch, dtype=T_pred.dtype, device=T_pred.device),
                    "drift_trans": torch.zeros(batch, dtype=T_pred.dtype, device=T_pred.device),
                    "refiner_status": "not_triggered"}
        candidate = None
        if backend_out is not None and "T_refined" in backend_out:
            candidate = backend_out["T_refined"].to(T_pred.device)
        elif matches is not None and cam_K is not None:
            candidate = _ba_refine_extrinsic(T_pred, matches, cam_K,
                                             max_iter=int(self.ba_solver_cfg.get("max_iter", 6)))["T_refined"]
        elif self.lio_backend is not None and radar_window is not None:
            backend = self.lio_backend(radar_window, imu_window, imu_ts_window)
            candidate = backend.get("T_refined")
        if candidate is None:
            return {"T_refined": T_pred.clone(), "corrected": torch.zeros(batch, dtype=torch.bool, device=T_pred.device),
                    "drift_rot": torch.zeros(batch, dtype=T_pred.dtype, device=T_pred.device),
                    "drift_trans": torch.zeros(batch, dtype=T_pred.dtype, device=T_pred.device),
                    "refiner_status": "lio_failed"}
        residual = _invert_T(T_pred) @ candidate
        drift_rot = _so3_log(residual[:, :3, :3]).norm(dim=-1)
        drift_trans = residual[:, :3, 3].norm(dim=-1)
        too_far = (drift_rot > self.max_drift_rot) | (drift_trans > self.max_drift_trans)
        accept = ((drift_rot <= self.accept_rot_thresh) &
                  (drift_trans <= self.accept_trans_thresh) & ~too_far)
        T_refined = torch.where(accept[:, None, None], candidate, T_pred)
        status = "success" if bool(accept.all()) else "rejected"
        self._last_time.fill_(elapsed)
        return {"T_refined": T_refined, "corrected": accept,
                "drift_rot": drift_rot, "drift_trans": drift_trans,
                "refiner_status": status}


class SlidingWindowBuffer:
    """Frame FIFO with keyframe sampling and window/ODometry helpers."""

    def __init__(self, max_frames: int = 20, keyframe_stride: int = 1,
                 imu_window_sec: float = 0.1,
                 keyframe_rot_thresh: float = 0.05,
                 keyframe_trans_thresh: float = 0.3) -> None:
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.max_frames = int(max_frames)
        self.keyframe_stride = max(1, int(keyframe_stride))
        self.imu_window_sec = float(imu_window_sec)
        self.keyframe_rot_thresh = float(keyframe_rot_thresh)
        self.keyframe_trans_thresh = float(keyframe_trans_thresh)
        self._frames = deque(maxlen=self.max_frames)
        self._push_count = 0
        self._distance = 0.0

    def push(self, frame: Dict[str, Any]) -> None:
        self._push_count += 1
        if self.keyframe_stride > 1 and (self._push_count - 1) % self.keyframe_stride:
            return
        if self._frames:
            prev = self._frames[-1]
            a, b = prev.get("cam_ts"), frame.get("cam_ts")
            if a is not None and b is not None:
                try:
                    av = float(torch.as_tensor(a).reshape(-1).float().mean().item())
                    bv = float(torch.as_tensor(b).reshape(-1).float().mean().item())
                    self._distance += abs(bv - av)
                except (TypeError, ValueError):
                    pass
        self._frames.append(frame)

    def _to_batch(self, frames: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not frames:
            return {}
        keys = [k for k in frames[0] if k != "frame_idx"]
        result: Dict[str, Any] = {"frame_idx": [f.get("frame_idx", i) for i, f in enumerate(frames)]}
        for key in keys:
            values = [f.get(key) for f in frames]
            if all(isinstance(v, torch.Tensor) for v in values) and values[0] is not None:
                try:
                    result[key] = torch.stack(values, dim=0)
                except RuntimeError:
                    result[key] = values
            else:
                result[key] = values
        return result

    def get_window(self, K: Optional[int] = None, mode: str = "latest",
                   t_start: Optional[float] = None,
                   t_end: Optional[float] = None) -> Dict[str, Any]:
        frames = list(self._frames)
        if t_start is not None:
            frames = [f for f in frames if f.get("cam_ts") is not None and
                      float(f["cam_ts"]) >= float(t_start)]
        if t_end is not None:
            frames = [f for f in frames if f.get("cam_ts") is not None and
                      float(f["cam_ts"]) <= float(t_end)]
        if mode == "oldest" and K is not None:
            frames = frames[:K]
        elif K is not None:
            frames = frames[-K:]
        return self._to_batch(frames)

    def get_imu_window(self, t_start: float, t_end: float) -> Dict[str, torch.Tensor]:
        frames = [f for f in self._frames
                  if f.get("imu_ts") is not None and
                  float(t_start) <= float(f["cam_ts"]) <= float(t_end)]
        if not frames:
            return {}
        stamps = torch.stack([f["imu_ts"] for f in frames])
        seqs = torch.stack([f["imu_seq"] for f in frames])
        return {"imu_ts": stamps, "imu_seq": seqs}

    def accumulated_distance(self) -> float:
        return float(self._distance)

    def is_stopped(self, thresh: float = 0.01) -> bool:
        if len(self._frames) < 2:
            return False
        a = self._frames[-2].get("cam_ts")
        b = self._frames[-1].get("cam_ts")
        if a is None or b is None:
            return False
        av = float(torch.as_tensor(a).reshape(-1).float().mean().item())
        bv = float(torch.as_tensor(b).reshape(-1).float().mean().item())
        return abs(bv - av) < float(thresh)

    def clear(self) -> None:
        self._frames.clear()
        self._push_count = 0
        self._distance = 0.0

    def __len__(self) -> int:
        return len(self._frames)


__all__ = ["IMUPreintegrator", "TimeSyncAligner", "ObservabilityAssessor",
           "MotionCompensator", "MultiFrameInitializer", "TemporalStateManager",
           "GlobalRefiner", "SlidingWindowBuffer"]
