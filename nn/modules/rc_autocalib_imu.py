"""Optional IMU and temporal utilities for RC-AutoCalib."""

from collections import deque
from typing import Dict, Optional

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


class IMUPreintegrator(nn.Module):
    """Midpoint IMU integration for one requested interval per batch item."""

    def __init__(self, gravity: float = 9.81, gravity_axis: int = 1,
                 gravity_sign: float = 1.0,
                 gyro_noise: float = 1e-3, acc_noise: float = 1e-2,
                 bias_estimation: bool = False, static_window: int = 100,
                 static_gyro_thresh: float = 0.02, static_acc_thresh: float = 0.1,
                 max_preint_sec: float = 0.5) -> None:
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
        self.max_preint_sec = float(max_preint_sec)
        self.register_buffer("bg", torch.zeros(3))
        self.register_buffer("ba", torch.zeros(3))

    def forward(self, imu_seq: torch.Tensor, imu_ts: torch.Tensor,
                t_start: torch.Tensor, t_end: torch.Tensor,
                bias: Optional[Dict[str, torch.Tensor]] = None,
                estimate_bias: bool = False) -> Dict[str, torch.Tensor]:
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
                             dtype=imu_seq.dtype).expand(batch, 3)
        ba = torch.as_tensor((bias or {}).get("ba", self.ba), device=imu_seq.device,
                             dtype=imu_seq.dtype).expand(batch, 3)
        rotations, positions, velocities, durations, valids, statics = [], [], [], [], [], []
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
                        omega = 0.5 * (gyro[sample_index] + gyro[sample_index + 1]) - bg[batch_index]
                        accel_mid = 0.5 * (accel[sample_index] + accel[sample_index + 1]) - ba[batch_index]
                        accel_start = rotation @ accel_mid - gravity
                        position = position + velocity * dt + 0.5 * accel_start * dt.square()
                        velocity = velocity + accel_start * dt
                        rotation = rotation @ _so3_exp(omega * dt)
            rotations.append(rotation)
            positions.append(position)
            velocities.append(velocity)
            durations.append(duration.to(imu_seq.dtype))
            valids.append(valid)
            statics.append(is_static)

        valid_tensor = torch.tensor(valids, dtype=torch.bool, device=imu_seq.device)
        result = {
            "dR": torch.stack(rotations), "dp": torch.stack(positions),
            "dv": torch.stack(velocities), "dt": torch.stack(durations),
            "bg": bg, "ba": ba, "valid": valid_tensor,
            "static": torch.tensor(statics, dtype=torch.bool, device=imu_seq.device),
        }
        if estimate_bias and self.bias_estimation and imu_seq.shape[1] >= self.static_window:
            tail = imu_seq[:, -self.static_window:]
            stationary = result["static"]
            gyro_candidate = tail[..., :3].mean(dim=1)
            accel_candidate = tail[..., 3:].mean(dim=1)
            gravity_batch = gravity.expand(batch, 3)
            self.bg.copy_(torch.where(stationary[:, None], gyro_candidate, self.bg))
            self.ba.copy_(torch.where(stationary[:, None], accel_candidate - gravity_batch, self.ba))
            result["bg"] = self.bg.expand(batch, 3)
            result["ba"] = self.ba.expand(batch, 3)
        return result


class TimeSyncAligner(nn.Module):
    """Validate monotonic timestamps and locate IMU brackets for camera times."""

    def __init__(self, max_offset: float = 0.1, clock_offset_init: float = 0.0,
                 estimate_offset: bool = False, rot_corr_min: float = 0.6) -> None:
        super().__init__()
        self.max_offset = float(max_offset)
        self.clock_offset_init = float(clock_offset_init)
        self.estimate_offset = bool(estimate_offset)
        self.rot_corr_min = float(rot_corr_min)

    def forward(self, cam_ts: torch.Tensor, imu_ts: torch.Tensor,
                lidar_ts: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if cam_ts.ndim == 1:
            cam_ts = cam_ts.unsqueeze(0)
        if imu_ts.ndim == 1:
            imu_ts = imu_ts.unsqueeze(0)
        offset = torch.full((cam_ts.shape[0],), self.clock_offset_init,
                            device=cam_ts.device, dtype=cam_ts.dtype)
        aligned = cam_ts + offset[:, None]
        ordered = (torch.all(cam_ts[:, 1:] > cam_ts[:, :-1], dim=1)
                   if cam_ts.shape[1] > 1 else torch.ones(cam_ts.shape[0], dtype=torch.bool,
                                                           device=cam_ts.device))
        imu_ordered = (torch.all(imu_ts[:, 1:] > imu_ts[:, :-1], dim=1)
                       if imu_ts.shape[1] > 1 else torch.zeros(cam_ts.shape[0], dtype=torch.bool,
                                                               device=cam_ts.device))
        covered = (aligned[:, 0] >= imu_ts[:, 0]) & (aligned[:, -1] <= imu_ts[:, -1])
        right = torch.searchsorted(imu_ts.contiguous(), aligned.contiguous()).clamp(
            1, max(1, imu_ts.shape[1] - 1)
        )
        brackets = torch.stack((right - 1, right), dim=-1)
        result = {
            "cam_ts_aligned": aligned, "imu_win_idx": brackets,
            "offset_cam_imu": offset,
            "sync_valid": ordered & imu_ordered & covered &
                          (offset.abs() <= self.max_offset),
        }
        if lidar_ts is not None:
            if lidar_ts.ndim == 1:
                lidar_ts = lidar_ts.unsqueeze(0)
            result["lidar_ts_aligned"] = lidar_ts
            result["offset_lidar_imu"] = torch.zeros_like(offset)
        return result


class ObservabilityAssessor(nn.Module):
    """Combine motion excitation, matching, synchronization, and deskew validity."""

    def __init__(self, min_rot_excitation: float = 0.2,
                 min_trans_excitation: float = 0.5,
                 min_match_inlier_ratio: float = 0.3,
                 max_cond_number: float = 1e4,
                 min_keyframes: int = 5,
                 score_weights: Optional[Dict[str, float]] = None) -> None:
        super().__init__()
        self.min_rot_excitation = float(min_rot_excitation)
        self.min_trans_excitation = float(min_trans_excitation)
        self.min_match_inlier_ratio = float(min_match_inlier_ratio)
        self.max_cond_number = float(max_cond_number)
        self.min_keyframes = int(min_keyframes)
        self.score_weights = score_weights or {"rot": 0.3, "trans": 0.2,
                                               "match": 0.3, "cond": 0.2}

    def forward(self, dR_seq: torch.Tensor, dp_seq: torch.Tensor,
                match_inlier: Optional[torch.Tensor] = None,
                info_matrix: Optional[torch.Tensor] = None,
                sync_out: Optional[Dict[str, torch.Tensor]] = None,
                deskew_valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        trace = dR_seq.diagonal(dim1=-2, dim2=-1).sum(-1)
        rot_angle = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
        rot_amount = rot_angle.sum(-1)
        trans_amount = torch.linalg.vector_norm(dp_seq, dim=-1).sum(-1)
        excited = (rot_amount >= self.min_rot_excitation) & (
            trans_amount >= self.min_trans_excitation
        )
        batch = dR_seq.shape[0]
        if match_inlier is None:
            match_inlier = dR_seq.new_zeros(batch)
        cond = dR_seq.new_full((batch,), float("inf"))
        cond_ok = torch.zeros(batch, dtype=torch.bool, device=dR_seq.device)
        if info_matrix is not None:
            eigenvalues = torch.linalg.eigvalsh(info_matrix).clamp_min(0)
            smallest = eigenvalues[..., 0]
            cond = eigenvalues[..., -1] / smallest.clamp_min(1e-12)
            cond_ok = (smallest > 1e-12) & (cond < self.max_cond_number)
        sync_ok = (sync_out["sync_valid"] if sync_out is not None else
                   torch.ones(batch, dtype=torch.bool, device=dR_seq.device))
        deskew_ok = (deskew_valid.reshape(batch, -1).all(-1) if deskew_valid is not None else
                     torch.ones(batch, dtype=torch.bool, device=dR_seq.device))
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
        can_output = excited & match_ok & cond_ok & sync_ok & deskew_ok
        return {"excited": excited, "rot_excitation": rot_amount,
                "trans_excitation": trans_amount, "match_inlier": match_inlier,
                "cond_number": cond, "observability": score,
                "sync_ok": sync_ok, "deskew_ok": deskew_ok,
                "converged": cond_ok, "can_output": can_output}


class SlidingWindowBuffer:
    """Small in-process FIFO of synchronized frame dictionaries."""

    def __init__(self, max_frames: int = 20) -> None:
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        self._frames = deque(maxlen=max_frames)

    def push(self, frame: Dict) -> None:
        self._frames.append(frame)

    def get_window(self, size: Optional[int] = None) -> list:
        frames = list(self._frames)
        return frames[-size:] if size is not None else frames

    def clear(self) -> None:
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)


__all__ = ["IMUPreintegrator", "TimeSyncAligner", "ObservabilityAssessor",
           "SlidingWindowBuffer"]
