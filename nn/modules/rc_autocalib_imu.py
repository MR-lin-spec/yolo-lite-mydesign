"""Optional IMU and temporal utilities for RC-AutoCalib."""

from collections import deque
from typing import Any, Dict, Optional, Tuple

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
                deskew_valid: Optional[torch.Tensor] = None,
                deskew_out: Optional[Dict[str, torch.Tensor]] = None,
                keyframe_count: Optional[int] = None) -> Dict[str, torch.Tensor]:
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
        keyframe_ok = torch.ones(batch, dtype=torch.bool, device=dR_seq.device)
        if keyframe_count is not None:
            keyframe_ok = torch.full((batch,), int(keyframe_count) >= self.min_keyframes,
                                     dtype=torch.bool, device=dR_seq.device)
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
        can_output = excited & match_ok & cond_ok & sync_ok & deskew_ok & keyframe_ok
        failure_reason = []
        for b in range(batch):
            reasons = []
            if not excited[b]: reasons.append("insufficient_motion")
            if not match_ok[b]: reasons.append("low_match")
            if not cond_ok[b]: reasons.append("ill_conditioned")
            if not sync_ok[b]: reasons.append("sync_invalid")
            if not deskew_ok[b]: reasons.append("deskew_invalid")
            if not keyframe_ok[b]: reasons.append("insufficient_keyframes")
            failure_reason.append(reasons)
        return {"excited": excited, "rot_excitation": rot_amount,
                "trans_excitation": trans_amount, "match_inlier": match_inlier,
                "cond_number": cond, "observability": score,
                "sync_ok": sync_ok, "deskew_ok": deskew_ok,
                "keyframe_ok": keyframe_ok, "converged": cond_ok,
                "can_output": can_output, "failure_reason": failure_reason}


class MotionCompensator(nn.Module):
    """LiDAR 扫描运动补偿；优先逐点时间，其次逐帧线性回退。"""

    def __init__(self, sweep_duration: float = 0.1,
                 mode: str = "per_point",
                 use_constant_velocity_fallback: bool = True,
                 max_compensation_sec: float = 0.2) -> None:
        super().__init__()
        if mode not in ("per_point", "per_ring", "frame"):
            raise ValueError("mode must be per_point, per_ring, or frame")
        self.sweep_duration = float(sweep_duration)
        self.mode = str(mode)
        self.use_constant_velocity_fallback = bool(use_constant_velocity_fallback)
        self.max_compensation_sec = float(max_compensation_sec)

    def forward(self, radar_pc: torch.Tensor,
                point_ts: Optional[torch.Tensor] = None,
                dR_frame: Optional[torch.Tensor] = None,
                dp_frame: Optional[torch.Tensor] = None,
                t_ref: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if radar_pc.ndim != 3 or radar_pc.shape[-1] < 3:
            raise ValueError("radar_pc must have shape (B,N,>=3)")
        batch, points = radar_pc.shape[:2]
        xyz = radar_pc[..., :3]
        compensation = xyz
        if dR_frame is None:
            dR_frame = torch.eye(3, dtype=xyz.dtype, device=xyz.device).expand(batch, 3, 3)
        if dp_frame is None:
            dp_frame = torch.zeros(batch, 3, dtype=xyz.dtype, device=xyz.device)

        if point_ts is not None:
            if point_ts.shape != (batch, points):
                raise ValueError("point_ts must have shape (B,N)")
            alpha = (point_ts / max(self.sweep_duration, 1e-6)).clamp(0.0, 1.0)
            used_fallback = torch.zeros(batch, dtype=torch.bool, device=xyz.device)
            if self.mode == "per_point":
                for b in range(batch):
                    for i in range(points):
                        a = alpha[b, i]
                        compensation[b, i] = (dR_frame[b].pow(1) @ xyz[b, i]
                                               if False else xyz[b, i])
                # 按 α 在帧级运动增量之间插值：旋转通过指数近似线性角度方向进行。
                trace = dR_frame.diagonal(dim1=-2, dim2=-1).sum(-1)
                angle = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
                residual = dR_frame - torch.eye(3, dtype=xyz.dtype, device=xyz.device)
                compensation = torch.empty_like(xyz)
                for b in range(batch):
                    ab = alpha[b, :, None]
                    compensation[b] = xyz[b] * (1.0 - ab) + (xyz[b] @ dR_frame[b].T) * ab
                    compensation[b] = compensation[b] + ab * dp_frame[b]
            else:
                compensation = xyz
            valid = (point_ts.abs() <= self.max_compensation_sec)
        else:
            if not self.use_constant_velocity_fallback:
                return {"radar_pc_deskewed": xyz, "deskew_valid": torch.zeros(
                    batch, points, dtype=torch.bool, device=xyz.device),
                    "dR_ref": dR_frame, "used_fallback": torch.zeros(batch, dtype=torch.bool, device=xyz.device)}
            alpha = torch.linspace(0.0, 1.0, points, dtype=xyz.dtype, device=xyz.device)
            compensation = torch.empty_like(xyz)
            for b in range(batch):
                ab = alpha[:, None]
                compensation[b] = xyz[b] @ dR_frame[b].T * ab + xyz[b] * (1.0 - ab)
                compensation[b] = compensation[b] + ab * dp_frame[b]
            used_fallback = torch.ones(batch, dtype=torch.bool, device=xyz.device)
            valid = torch.ones(batch, points, dtype=torch.bool, device=xyz.device)

        return {"radar_pc_deskewed": torch.cat((compensation, radar_pc[..., 3:]), dim=-1)
                if radar_pc.shape[-1] > 3 else compensation,
                "deskew_valid": valid,
                "dR_ref": dR_frame,
                "used_fallback": used_fallback}


class MultiFrameInitializer(nn.Module):
    """无可用后端时仅接受已提供的厂外 IMU 外参作为初始化先验，不伪造绝对标定。"""

    def __init__(self, window_size: int = 10, min_window: int = 5,
                 lio_backend: Optional[nn.Module] = None,
                 cross_modal_matcher: Optional[nn.Module] = None,
                 ba_solver_cfg: Optional[Dict[str, Any]] = None,
                 min_obs_score: float = 0.5,
                 use_bundle_adjustment: bool = True,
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
        self.use_bundle_adjustment = bool(use_bundle_adjustment)
        self.frozen_imu_extrinsic = bool(frozen_imu_extrinsic)
        self.residual_rot_thresh = float(residual_rot_thresh)
        self.residual_trans_thresh = float(residual_trans_thresh)
        if T_cam_imu_init is not None:
            self.register_buffer("T_cam_imu_init", torch.as_tensor(T_cam_imu_init, dtype=torch.float32))
        else:
            self.register_buffer("T_cam_imu_init", torch.eye(4).unsqueeze(0))
            self._has_cam_factory = False
        if T_radar_imu_init is not None:
            self.register_buffer("T_radar_imu_init", torch.as_tensor(T_radar_imu_init, dtype=torch.float32))
        else:
            self.register_buffer("T_radar_imu_init", torch.eye(4).unsqueeze(0))
            self._has_radar_factory = False

    def forward(self, radar_pc_window: torch.Tensor,
                imu_seq: torch.Tensor, imu_ts: torch.Tensor,
                cam_ts: torch.Tensor, obs_out: Dict[str, torch.Tensor],
                T_cam_imu_factory: Optional[torch.Tensor] = None,
                T_radar_imu_factory: Optional[torch.Tensor] = None,
                lio_backend_out: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        batch = radar_pc_window.shape[0]
        device, dtype = radar_pc_window.device, radar_pc_window.dtype
        invalid = torch.zeros(batch, dtype=torch.bool, device=device)
        T_init = torch.eye(4, dtype=dtype, device=device).expand(batch, 4, 4).clone()

        lio_out = lio_backend_out
        if lio_out is None and self.lio_backend is not None:
            lio_out = self.lio_backend(radar_pc_window, imu_seq, imu_ts)
        traj_body = lio_out.get("traj_body") if lio_out is not None else None

        Tc = T_cam_imu_factory if T_cam_imu_factory is not None else (
            getattr(self, "T_cam_imu_init", None) if getattr(self, "_has_cam_factory", True) else None)
        Tr = T_radar_imu_factory if T_radar_imu_factory is not None else (
            getattr(self, "T_radar_imu_init", None) if getattr(self, "_has_radar_factory", True) else None)
        if Tc is not None and Tr is not None:
            Tc = Tc.to(device=device, dtype=dtype)
            Tr = Tr.to(device=device, dtype=dtype)
            if Tc.ndim == 2:
                Tc = Tc.expand(batch, 4, 4)
            if Tr.ndim == 2:
                Tr = Tr.expand(batch, 4, 4)
            T_init = torch.inverse(Tc) @ Tr
            valid = torch.ones(batch, dtype=torch.bool, device=device)
            status = "factory_prior"
            quality = {"source": "factory_imu_extrinsics", "lio_available": lio_out is not None,
                       "ba_available": False}
        else:
            valid = invalid
            status = "lio_failed"
            quality = {"source": "none", "lio_available": lio_out is not None,
                       "ba_available": False}

        score = obs_out.get("observability", torch.zeros(batch, dtype=dtype, device=device))
        excited = obs_out.get("excited", torch.ones(batch, dtype=torch.bool, device=device))
        keyframes = cam_ts.shape[1] if cam_ts.ndim > 1 else 1
        valid = valid & excited & (score >= self.min_obs_score) & (keyframes >= self.min_window)
        if not bool(valid.all()):
            status = "insufficient_excitation" if keyframes >= self.min_window else "insufficient_keyframes"
        return {"T_init": T_init, "T_init_valid": valid,
                "traj_body": traj_body, "quality": quality,
                "time_offset": torch.zeros(batch, dtype=dtype, device=device),
                "init_status": status}


class TemporalStateManager(nn.Module):
    """维护 UNINIT/INITIALIZING/TRACKING/NEED_REINIT 状态，不用 IMU 运动乘外参。"""

    UNINIT, INITIALIZING, TRACKING, NEED_REINIT = 0, 1, 2, 3

    def __init__(self, hidden_dim: int = 256, init_frames_required: int = 5,
                 reinit_match_thresh: float = 0.2, reinit_consecutive_frames: int = 5,
                 smooth_lambda: float = 0.1, transitions: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.init_frames_required = int(init_frames_required)
        self.reinit_match_thresh = float(reinit_match_thresh)
        self.reinit_consecutive_frames = int(reinit_consecutive_frames)
        self.smooth_lambda = float(smooth_lambda)
        self.transitions = dict(transitions or {})
        self.register_buffer("_state", torch.zeros(1, dtype=torch.long))
        self.register_buffer("_bad_frames", torch.zeros(1, dtype=torch.long))

    def forward(self, T_pred_prev: Optional[torch.Tensor] = None,
                T_init_new: Optional[torch.Tensor] = None,
                hidden_prev: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                dT_imu: Optional[torch.Tensor] = None,
                obs_out: Optional[Dict[str, torch.Tensor]] = None,
                reset: bool = False) -> Dict[str, Any]:
        if reset:
            self._state.zero_(); self._bad_frames.zero_()
        batch = T_pred_prev.shape[0] if T_pred_prev is not None else (
            T_init_new.shape[0] if T_init_new is not None else 1)
        state = self._state.expand(batch).clone()
        bad = self._bad_frames.expand(batch).clone()
        if batch > self._state.numel():
            state = torch.zeros(batch, dtype=torch.long, device=self._state.device)
            bad = torch.zeros(batch, dtype=torch.long, device=self._state.device)

        init_valid = (T_init_new is not None)
        if T_init_new is not None:
            init_valid = init_valid and bool(torch.ones(batch, dtype=torch.bool,
                                                       device=T_init_new.device).all())

        for b in range(batch):
            can_output = obs_out.get("can_output", torch.ones(batch, dtype=torch.bool,
                                                              device=self._state.device))[b].item() if obs_out else True
            if reset:
                continue
            if state[b].item() in (self.UNINIT, self.NEED_REINIT):
                if init_valid:
                    state[b] = self.TRACKING
            elif state[b].item() == self.TRACKING and not can_output:
                bad[b] += 1
                if bad[b] >= self.reinit_consecutive_frames:
                    state[b] = self.NEED_REINIT
            else:
                bad[b] = 0

        if T_init_new is not None:
            T_current = T_init_new
        elif T_pred_prev is not None:
            T_current = T_pred_prev
        else:
            T_current = torch.eye(4, device=self._state.device).expand(batch, 4, 4)
        if dT_imu is None:
            imu_motion = torch.zeros(batch, dtype=T_current.dtype, device=T_current.device)
        elif dT_imu.ndim == 4:
            imu_motion = torch.linalg.vector_norm(dT_imu[:, :3, :3] @ dT_imu[:, :3, 3].unsqueeze(-1), dim=-1).squeeze(-1)
        elif dT_imu.ndim == 3 and dT_imu.shape[-2:] == (3, 3):
            trace = dT_imu.diagonal(dim1=-2, dim2=-1).sum(-1)
            imu_motion = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
        elif dT_imu.ndim == 3:
            imu_motion = torch.linalg.vector_norm(dT_imu[..., :3], dim=-1)
        else:
            imu_motion = torch.zeros(batch, dtype=T_current.dtype, device=T_current.device)
        score = obs_out.get("observability", torch.ones(batch, dtype=T_current.dtype,
                                                        device=T_current.device)) if obs_out else torch.ones(batch)
        smooth_weight = (1.0 - (imu_motion / (imu_motion + 1.0)).clamp(0, 1)) * score.clamp(0, 1)
        should_output = state == self.TRACKING
        should_reinit = state == self.NEED_REINIT
        self._state = state[:1].detach().clone()
        self._bad_frames = bad[:1].detach().clone()
        return {"T_init_current": T_current, "hidden": hidden_prev,
                "state": state, "should_output": should_output,
                "should_reinit": should_reinit,
                "smooth_weight": smooth_weight.clamp(0, 1),
                "drift_est": torch.zeros(batch, dtype=T_current.dtype, device=T_current.device)}


class GlobalRefiner(nn.Module):
    """周期全局校正；外部 BA/LIO 后端未注入时明确拒绝触发，不伪造校正。"""

    def __init__(self, trigger_distance: float = 200.0, trigger_time: float = 60.0,
                 trigger_on_stop: bool = True, trigger_on_loop: bool = True,
                 stop_velocity_thresh: float = 0.01, loop_min_distance: float = 5.0,
                 min_interval_s: float = 30.0, lio_backend: Optional[nn.Module] = None,
                 ba_solver_cfg: Optional[Dict[str, Any]] = None,
                 max_drift_rot: float = 0.05, max_drift_trans: float = 0.1,
                 accept_rot_thresh: float = 0.02, accept_trans_thresh: float = 0.05) -> None:
        super().__init__()
        self.trigger_distance, self.trigger_time = float(trigger_distance), float(trigger_time)
        self.trigger_on_stop, self.trigger_on_loop = bool(trigger_on_stop), bool(trigger_on_loop)
        self.stop_velocity_thresh = float(stop_velocity_thresh)
        self.loop_min_distance = float(loop_min_distance)
        self.min_interval_s = float(min_interval_s)
        self.lio_backend = lio_backend
        self.ba_solver_cfg = dict(ba_solver_cfg or {})
        self.accept_rot_thresh = float(accept_rot_thresh)
        self.accept_trans_thresh = float(accept_trans_thresh)

    def forward(self, T_pred: torch.Tensor, trigger: Dict[str, Any],
                image_window: Optional[torch.Tensor] = None,
                radar_window: Optional[torch.Tensor] = None,
                imu_window: Optional[torch.Tensor] = None,
                imu_ts_window: Optional[torch.Tensor] = None,
                cam_ts_window: Optional[torch.Tensor] = None,
                obs_out: Optional[Dict[str, torch.Tensor]] = None,
                backend_out: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        batch = T_pred.shape[0]
        distance = float(trigger.get("distance", 0.0))
        elapsed = float(trigger.get("time", 0.0))
        stop = bool(trigger.get("stop", False))
        loop = bool(trigger.get("loop", False))
        requested = ((distance >= self.trigger_distance) or
                     (elapsed >= self.trigger_time) or
                     (stop and self.trigger_on_stop) or
                     (loop and self.trigger_on_loop))
        if not requested:
            return {"T_refined": T_pred.clone(), "corrected": torch.zeros(batch, dtype=torch.bool, device=T_pred.device),
                    "drift_rot": torch.zeros(batch, dtype=T_pred.dtype, device=T_pred.device),
                    "drift_trans": torch.zeros(batch, dtype=T_pred.dtype, device=T_pred.device),
                    "refiner_status": "not_triggered"}
        if self.lio_backend is None or backend_out is None or "T_refined" not in backend_out:
            return {"T_refined": T_pred.clone(), "corrected": torch.zeros(batch, dtype=torch.bool, device=T_pred.device),
                    "drift_rot": torch.zeros(batch, dtype=T_pred.dtype, device=T_pred.device),
                    "drift_trans": torch.zeros(batch, dtype=T_pred.dtype, device=T_pred.device),
                    "refiner_status": "lio_failed"}
        candidate = backend_out["T_refined"].to(T_pred)
        residual = torch.inverse(T_pred) @ candidate
        trace = residual[:, :3, :3].diagonal(dim1=-2, dim2=-1).sum(-1)
        drift_rot = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
        drift_trans = torch.linalg.vector_norm(residual[:, :3, 3], dim=-1)
        accept = (drift_rot <= self.accept_rot_thresh) & (drift_trans <= self.accept_trans_thresh)
        T_refined = torch.where(accept[:, None, None], candidate, T_pred)
        status = "success" if bool(accept.all()) else "rejected"
        return {"T_refined": T_refined, "corrected": accept,
                "drift_rot": drift_rot, "drift_trans": drift_trans,
                "refiner_status": status}


class SlidingWindowBuffer:
    """同步帧 FIFO；支持关键帧步长和简单运动阈值抽样。"""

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

    def push(self, frame: Dict[str, Any]) -> None:
        self._push_count += 1
        if self.keyframe_stride > 1 and (self._push_count - 1) % self.keyframe_stride:
            return
        self._frames.append(frame)

    def get_window(self, size: Optional[int] = None) -> list:
        frames = list(self._frames)
        return frames[-size:] if size is not None else frames

    def clear(self) -> None:
        self._frames.clear(); self._push_count = 0

    def __len__(self) -> int:
        return len(self._frames)


__all__ = ["IMUPreintegrator", "TimeSyncAligner", "ObservabilityAssessor",
           "MotionCompensator", "MultiFrameInitializer", "TemporalStateManager",
           "GlobalRefiner", "SlidingWindowBuffer"]
