# -*- coding: utf-8 -*-
"""RC-AutoCalib 顶层 5 模块 + 迭代闭环容器（可运行实现）
================================================================================
数据流（对应论文 Fig.3）：

    image / radar_pc / T_init
      → ① DataTransform     双视角表征（FV 深度图 + BEV 高度图）
      → ② FeatureExtractor  4 组 8x 下采样特征
      → ③ FeatureMatching   FV / BEV 各一套：MCA + 显式匹配监督，FV 多挂抗噪匹配器
      → ④ SelectiveFusion   SKNet 式通道注意力加权融合
      → ⑤ RegressionHead    LSTM 自回归输出增量外参 T_inc
      → 迭代 T = T @ T_inc（N=3），输出 T_final 与 loss

本文件通过 ``nn/modules/__init__.py`` 注册；``build_rc_autocalib`` 负责按
``cfg/rc_autocalib.yaml`` 装配，是"注册-插入"的插入点。
"""

import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rc_autocalib_submodules import (
    ActionLSTM,
    CompactDescriptor,
    CrossAttention,
    DepthEstimator,
    ImgDerivConv,
    MatchHead,
    NoiseResistantMatcher,
    ParamHead,
    PseudoBEVProjector,
    RadarBackbone,
    RadarProjector,
    RCChannelAttention,
    SemanticBackbone,
    SemanticFuse,
    make_bev_K_prime,
)
from .rc_autocalib_imu import (
    GlobalRefiner,
    IMUPreintegrator,
    MotionCompensator,
    MultiFrameInitializer,
    ObservabilityAssessor,
    SlidingWindowBuffer,
    TemporalStateManager,
    TimeSyncAligner,
)


# ----------------------------------------------------------------------------
# 训练期额外扰动：与 convert_manual_calib.py 的扰动公式一致，但不依赖 data 层
# ----------------------------------------------------------------------------
def _rodrigues_np(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        axis = axis / n
    kx, ky, kz = axis
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def sample_train_perturbation(rot_range: float, trans_range: float,
                              rng: np.random.Generator):
    """x/y/z 三轴各自独立采样 ±rot_range/±trans_range。

    Returns:
        (delta(4,4), info) —— info 记录带符号的各轴扰动量，供日志调试。
    """
    rot_vec = rng.uniform(-abs(rot_range), abs(rot_range), size=3)
    t = rng.uniform(-abs(trans_range), abs(trans_range), size=3)
    R = _rodrigues_np(rot_vec, float(np.linalg.norm(rot_vec)))
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3], delta[:3, 3] = R, t
    info = {
        "rot_vec_deg": np.degrees(rot_vec).tolist(),
        "trans_vec_m": t.tolist(),
    }
    return delta, info


# ----------------------------------------------------------------------------
# 容器层辅助：匹配真值与损失
# ----------------------------------------------------------------------------
def build_diagonal_match_mask(idx: torch.Tensor, valid: torch.Tensor,
                              reliable: torch.Tensor,
                              token_hw: Tuple[int, int]) -> torch.Tensor:
    """由雷达点栅格索引构造 (B,m,m) 对角真值匹配矩阵。

    雷达 FV/BEV 与图像 FV/BEV 共用同一套栅格和 K'，因此可靠点所在 token 与图像侧
    同位置 token 对应，真值矩阵为对角阵；FV 的可靠掩码先由 NoiseResistantMatcher
    用 LiDAR 包围盒过滤。token 网格由 ``token_hw`` 给定，避免构造超大矩阵。
    """
    B, N = idx.shape
    h, w = token_hw
    m = h * w
    M = torch.zeros(B, m, m, device=idx.device, dtype=torch.float32)
    sel = valid & reliable
    for b in range(B):
        j = idx[b][sel[b]].clamp(0, m - 1)
        if j.numel():
            M[b, j, j] = 1.0
    return M


def calibration_loss(T_pred: torch.Tensor, T_gt: torch.Tensor) -> torch.Tensor:
    """L_calib 的可运行近似：R 增量用 Frobenius 平滑 L1，t 用平滑 L1。

    复现时可替换为 CalibDepth 原版损失；逐步累加由 RCAutoCalib 完成。
    """
    R_err = T_pred[:, :3, :3] @ T_gt[:, :3, :3].transpose(1, 2)
    eye = torch.eye(3, device=T_pred.device, dtype=T_pred.dtype).expand_as(R_err)
    return (
        F.smooth_l1_loss(R_err, eye)
        + F.smooth_l1_loss(T_pred[:, :3, 3], T_gt[:, :3, 3])
    )


class CalibrationLoss(nn.Module):
    """L_calib + beta*L_matching + L_smooth + L_init + L_obs + L_deskew."""

    def __init__(self, beta: float = 0.1, lam: float = 0.75,
                 lambda_smooth: float = 0.1, lambda_init: float = 0.5,
                 lambda_obs: float = 0.05, lambda_deskew: float = 0.1,
                 smooth_use_adaptive_weight: bool = True) -> None:
        super().__init__()
        self.beta, self.lam = float(beta), float(lam)
        self.lambda_smooth = float(lambda_smooth)
        self.lambda_init = float(lambda_init)
        self.lambda_obs = float(lambda_obs)
        self.lambda_deskew = float(lambda_deskew)
        self.smooth_use_adaptive_weight = bool(smooth_use_adaptive_weight)

    def forward(self, T_pred: torch.Tensor, T_gt: torch.Tensor,
                match_outs_list: Sequence[Dict[str, torch.Tensor]],
                T_steps: Optional[torch.Tensor] = None,
                init_out: Optional[Dict[str, Any]] = None,
                obs_out: Optional[Dict[str, torch.Tensor]] = None,
                deskew_out: Optional[Dict[str, torch.Tensor]] = None,
                prev_T_pred: Optional[torch.Tensor] = None,
                smooth_weight: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        device, dtype = T_pred.device, T_pred.dtype
        zero = T_pred.new_zeros(())
        loss_calib = calibration_loss(T_pred, T_gt)
        loss_match = zero
        for step in match_outs_list or []:
            for key, out in step.items():
                if isinstance(out, dict) and "gt_match" in out:
                    loss_match = loss_match + matching_loss(
                        out["P"], out["sigma_r"], out["sigma_i"], out["gt_match"], self.lam)
        loss_smooth = zero
        if prev_T_pred is not None:
            delta = torch.linalg.inv(prev_T_pred) @ T_pred
            R = delta[:, :3, :3]
            trace = R.diagonal(dim1=-2, dim2=-1).sum(-1)
            angle = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
            rot_norm = angle + delta[:, :3, 3].norm(dim=-1)
            if self.smooth_use_adaptive_weight and smooth_weight is not None:
                rot_norm = rot_norm * smooth_weight.to(dtype).reshape(-1)
            loss_smooth = rot_norm.mean()
        loss_init = zero
        if init_out is not None:
            quality = init_out.get("quality", {})
            terms = [v for k, v in quality.items()
                     if k in ("reproj_res", "point_plane_res") and isinstance(v, torch.Tensor)]
            if "inlier_ratio" in quality and isinstance(quality["inlier_ratio"], torch.Tensor):
                terms.append(1.0 - quality["inlier_ratio"])
            if terms:
                loss_init = sum(t.mean() for t in terms) / len(terms)
        loss_obs = zero
        if obs_out is not None and "observability" in obs_out:
            observability = obs_out["observability"].to(dtype).reshape(-1)
            delta_T = (T_steps[:, -1] if T_steps is not None else T_pred)
            magnitude = delta_T[:, :3, 3].norm(dim=-1)
            loss_obs = ((1.0 - observability) * magnitude).mean()
        loss_deskew = zero
        if deskew_out is not None and "used_fallback" in deskew_out:
            loss_deskew = deskew_out["used_fallback"].to(dtype).float().mean()
        loss = (loss_calib + self.beta * loss_match
                + self.lambda_smooth * loss_smooth
                + self.lambda_init * loss_init
                + self.lambda_obs * loss_obs
                + self.lambda_deskew * loss_deskew)
        return {"loss": loss, "loss_calib": loss_calib,
                "loss_matching": loss_match, "loss_smooth": loss_smooth,
                "loss_init": loss_init, "loss_obs": loss_obs,
                "loss_deskew": loss_deskew}


def matching_loss(P: torch.Tensor, sigma_r: torch.Tensor, sigma_i: torch.Tensor,
                  gt_M: torch.Tensor, lam: float = 0.75,
                  eps: float = 1e-6) -> torch.Tensor:
    """L_matching：LightGlue 式负对数似然（Eq.16-19 的可运行近似）。

    正样本用真值 M 监督分配矩阵 P；张侧不可匹配点分别用 (1-σ) 监督，
    正负样本按 lam=0.75 平衡。
    """
    pos = -(gt_M * torch.log(P.clamp_min(eps))).sum() / gt_M.sum().clamp_min(1.0)
    neg_i_target = (1.0 - gt_M.sum(-1, keepdim=True)).clamp(0.0, 1.0)
    neg_r_target = (1.0 - gt_M.sum(-2, keepdim=True)).clamp(0.0, 1.0)
    neg_i = -(neg_i_target * torch.log((1 - sigma_i).clamp_min(eps))).sum() \
        / neg_i_target.sum().clamp_min(1.0)
    neg_r = -(neg_r_target * torch.log((1 - sigma_r).clamp_min(eps))).sum() \
        / neg_r_target.sum().clamp_min(1.0)
    return lam * pos + (1.0 - lam) * 0.5 * (neg_i + neg_r)


# ----------------------------------------------------------------------------
# ① DataTransform
# ----------------------------------------------------------------------------
class DataTransform(nn.Module):
    """图像 + 雷达点云 → FV/BEV 双视角表征，无可学习参数（深度模型冻结）。

    与早期接口签名稿的一处口径统一：投影图输出**全分辨率**
    (B,1,H,W)/(B,1,Hb,Wb)，8 倍下采样在 FeatureExtractor 中完成，
    这样四组特征与论文 MCA 的 m=(H//8)*(W//8) 对齐。

    forward 输入：image(B,3,H,W), radar_pc(B,N_r,>=3), T(B,4,4),
                  lidar_pc(B,N_l,3) 可选（仅训练期抗噪真值）。
    forward 输出 dict：IFV_R/IBEV_R/IFV_I/IBEV_I/rgb/depth/radar_cam/
                       gt_match_mask_FV/gt_match_mask_BEV/token_hw_FV/token_hw_BEV 等。
    """

    def __init__(self, img_size: Tuple[int, int], bev_size: Tuple[int, int],
                 cam_K: torch.Tensor, bev_K_prime: Optional[torch.Tensor] = None,
                 bev_resolution: float = 0.4,
                 bev_origin: Tuple[float, float] = (0.0, 0.0),
                 depth_encoder: Optional[nn.Module] = None,
                 depth_metric: Optional[nn.Module] = None,
                 ground_offset: float = 0.0, pseudo_stride: int = 4,
                 matcher_3d: Optional[nn.Module] = None,
                 fv_max_tokens: int = 0, bev_max_tokens: int = 0,
                 perturb_enabled: bool = False, perturb_seed: int = 0,
                 perturb_rot_range: float = 0.0,
                 perturb_trans_range: float = 0.0) -> None:
        super().__init__()
        self.img_size, self.bev_size = tuple(img_size), tuple(bev_size)
        Kp = bev_K_prime if bev_K_prime is not None else make_bev_K_prime(
            bev_size, bev_resolution, bev_origin
        )
        self.Kp = torch.as_tensor(Kp, dtype=torch.float32)
        self.depth = DepthEstimator(depth_encoder, depth_metric)
        self.radar_proj = RadarProjector(cam_K, self.Kp, self.img_size,
                                         self.bev_size, ground_offset)
        self.pseudo_bev = PseudoBEVProjector(cam_K, self.Kp, self.bev_size,
                                             pseudo_stride, ground_offset)
        self.matcher_3d = matcher_3d
        self.fv_max_tokens, self.bev_max_tokens = fv_max_tokens, bev_max_tokens
        # 训练期额外扰动（与 convert_manual_calib.py 的扰动公式一致，多加一层）
        self.perturb_enabled = bool(perturb_enabled)
        self.perturb_rot_range = float(perturb_rot_range)
        self.perturb_trans_range = float(perturb_trans_range)
        self._perturb_rng = np.random.default_rng(perturb_seed)
        self.last_perturb = {
            "enabled": self.perturb_enabled,
            "rot_vec_deg": None, "trans_vec_m": None, "call": 0,
        }
        self.register_buffer("_dummy", torch.zeros(1))

    @staticmethod
    def _token_hw(feat_hw: Tuple[int, int], max_tokens: int) -> Tuple[int, int]:
        h, w = feat_hw
        if max_tokens and h * w > max_tokens:
            scale = (max_tokens / (h * w)) ** 0.5
            h, w = max(1, int(h * scale)), max(1, int(w * scale))
        return h, w

    @staticmethod
    def _to_token_idx(idx: torch.Tensor, full_hw: Tuple[int, int],
                      token_hw: Tuple[int, int]) -> torch.Tensor:
        H, W = full_hw
        h, w = token_hw
        u, v = idx % W, idx // W
        return (v * h // H).clamp(0, h - 1) * w + (u * w // W).clamp(0, w - 1)

    def forward(self, image: torch.Tensor, radar_pc: torch.Tensor,
                T: torch.Tensor, lidar_pc: Optional[torch.Tensor] = None,
                point_ts: Optional[torch.Tensor] = None,
                radar_pc_deskewed: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        H, W = self.img_size
        Hb, Wb = self.bev_size
        pc_used = radar_pc_deskewed if radar_pc_deskewed is not None else radar_pc
        depth = self.depth(image)                                  # (B,1,H,W)
        T_used = T
        if self.training and self.perturb_enabled:
            delta, pinfo = sample_train_perturbation(
                self.perturb_rot_range, self.perturb_trans_range, self._perturb_rng
            )
            T_used = T @ torch.as_tensor(delta, dtype=T.dtype, device=T.device)
            self.last_perturb = {
                "enabled": True, "call": self.last_perturb["call"] + 1,
                **pinfo,
            }
        else:
            self.last_perturb = {
                "enabled": False, "call": self.last_perturb["call"],
                "rot_vec_deg": None, "trans_vec_m": None,
            }
        r = self.radar_proj(pc_used, T_used)                       # Eq.1/2（含训练期扰动）
        p = self.pseudo_bev(depth)                                 # Eq.3
        rgb = F.interpolate(image, size=(H, W), mode="bilinear", align_corners=False)

        N = radar_pc.shape[1]
        reliable = torch.ones(N, dtype=torch.bool, device=image.device)
        if self.matcher_3d is not None and lidar_pc is not None:
            # lidar_pc 需已转换到相机系（与 radar_cam 同坐标系），推理时不需要
            lidar_cam = lidar_pc[..., :3]
            reliable = self.matcher_3d(r["radar_cam"][0], lidar_cam[0])

        t_hw_fv = self._token_hw((math.ceil(H / 8), math.ceil(W / 8)), self.fv_max_tokens)
        t_hw_bev = self._token_hw((math.ceil(Hb / 8), math.ceil(Wb / 8)), self.bev_max_tokens)
        idx_fv = self._to_token_idx(r["idx_FV"], (H, W), t_hw_fv)
        idx_bev = self._to_token_idx(r["idx_BEV"], (Hb, Wb), t_hw_bev)
        gt_fv = build_diagonal_match_mask(idx_fv, r["valid_FV"], reliable, t_hw_fv)
        gt_bev = build_diagonal_match_mask(idx_bev, r["valid_BEV"], reliable, t_hw_bev)

        return {
            "IFV_R": r["IFV_R"], "IBEV_R": r["IBEV_R"],
            "IFV_I": depth, "IBEV_I": p["IBEV_I"], "rgb": rgb,
            "depth": depth, "radar_cam": r["radar_cam"],
            "mask_FV": r["mask_FV"], "mask_BEV": r["mask_BEV"],
            "valid_FV": r["valid_FV"], "valid_BEV": r["valid_BEV"],
            "idx_FV": idx_fv, "idx_BEV": idx_bev,
            "gt_match_mask_FV": gt_fv, "gt_match_mask_BEV": gt_bev,
            "token_hw_FV": t_hw_fv, "token_hw_BEV": t_hw_bev,
            "T_used": T_used,   # 本次投影实际使用的外参（训练期含额外扰动）
            "radar_pc_used": pc_used,
            "deskew_applied": torch.tensor(radar_pc_deskewed is not None,
                                           device=T.device, dtype=torch.bool).expand(T.shape[0]),
        }


# ----------------------------------------------------------------------------
# ② FeatureExtractor
# ----------------------------------------------------------------------------
class FeatureExtractor(nn.Module):
    """双分支 + 语义增强，输出 FV_R/FV_I/BEV_R/BEV_I 共 4 组 8x 特征。

    __init__: C 统一通道；pretrained_semantic 控制 ImageNet 语义支；
    share_backbone 控制 FV/BEV 是否共享雷达/衍生图主干（默认独立）。
    """

    def __init__(self, C: int = 256, pretrained_semantic: bool = True,
                 share_backbone: bool = False) -> None:
        super().__init__()
        self.radar_fv = RadarBackbone(C)
        self.radar_bev = self.radar_fv if share_backbone else RadarBackbone(C)
        self.img_fv = ImgDerivConv(C)
        self.img_bev = self.img_fv if share_backbone else ImgDerivConv(C)
        self.semantic = SemanticBackbone(C, pretrained_semantic)
        self.sem_fuse = SemanticFuse("add")

    def forward(self, views: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        FV_R = self.radar_fv(views["IFV_R"])
        BEV_R = self.radar_bev(views["IBEV_R"])
        FV_I = self.img_fv(views["IFV_I"])
        BEV_I = self.img_bev(views["IBEV_I"])
        FV_I = self.sem_fuse(FV_I, self.semantic(views["rgb"]))
        return {"FV_R": FV_R, "FV_I": FV_I, "BEV_R": BEV_R, "BEV_I": BEV_I}


# ----------------------------------------------------------------------------
# ③ FeatureMatching
# ----------------------------------------------------------------------------
class FeatureMatching(nn.Module):
    """单视图匹配引擎；网络中实例化两份（FV 套含抗噪匹配器，BEV 套不含）。

    forward(F_r, F_i, gt_match=None)：
      MCA → Fhat → MatchHead → P/σ；返回 F_match(B,C) 供选择性融合，
      同时返回 P/sigma_r/sigma_i/S 供匹配损失，gt_match 自动对齐到 token 数。
    """

    def __init__(self, C: int, d_k: int = 64, mlp_hidden: int = 256,
                 max_tokens: int = 0, d_desc: int = 128,
                 matcher_3d: Optional[nn.Module] = None,
                 use_3d_matcher: bool = False,
                 temporal: bool = False, temporal_window: int = 1,
                 cross_frame_attn: bool = True,
                 cross_frame_weight: float = 0.2) -> None:
        super().__init__()
        self.mca = CrossAttention(C, d_k, mlp_hidden, max_tokens)
        self.match_head = MatchHead(C, d_desc)
        self.matcher_3d = matcher_3d
        self.use_3d_matcher = use_3d_matcher
        self.max_tokens = max_tokens
        self.temporal = bool(temporal)
        self.temporal_window = max(1, int(temporal_window))
        self.cross_frame_attn = bool(cross_frame_attn)
        self.cross_frame_weight = float(cross_frame_weight)

    def forward(self, F_r: torch.Tensor, F_i: torch.Tensor,
                gt_match: Optional[torch.Tensor] = None,
                F_r_seq: Optional[torch.Tensor] = None,
                F_i_seq: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        mca_out = self.mca(F_r, F_i)
        mh = self.match_head(mca_out["Fhat_r"], mca_out["Fhat_i"])
        out = {
            "F_match": mca_out["F_view"],
            "P": mh["P"], "sigma_r": mh["sigma_r"], "sigma_i": mh["sigma_i"],
            "S": mh["S"], "Fhat_r": mca_out["Fhat_r"],
            "Fhat_i": mca_out["Fhat_i"], "token_hw": mca_out["token_hw"],
        }
        if self.temporal and F_r_seq is not None and F_i_seq is not None:
            if F_r_seq.ndim == 4:
                F_r_seq = F_r_seq.flatten(2).transpose(1, 2)
                F_i_seq = F_i_seq.flatten(2).transpose(1, 2)
            P_seq = []
            for t in range(1, min(self.temporal_window + 1, F_r_seq.shape[1])):
                prev = self.mca(F_r_seq[:, t], F_i_seq[:, t])
                prev_mh = self.match_head(prev["Fhat_r"], prev["Fhat_i"])
                P_seq.append(prev_mh["P"])
            if P_seq:
                cross_P = torch.stack(P_seq, dim=1)
                consistency = torch.cosine_similarity(
                    mh["P"].flatten(1), cross_P.flatten(2).mean(1), dim=-1)
                out["cross_frame_P"] = cross_P
                out["temporal_consistency"] = consistency
                if self.cross_frame_attn:
                    out["F_match"] = (out["F_match"] +
                                      self.cross_frame_weight * prev["F_view"])
        if gt_match is not None:
            B, t = mh["P"].shape[0], mh["P"].shape[-1]
            if gt_match.shape[-1] != t:
                side = math.ceil(t ** 0.5)
                gt_match = F.interpolate(
                    gt_match[:, None], size=(side, side), mode="area"
                )[:, 0].reshape(B, side * side, side * side)[:, :t, :t]
            out["gt_match"] = gt_match
        return out


# ----------------------------------------------------------------------------
# ④ SelectiveFusion
# ----------------------------------------------------------------------------
class SelectiveFusion(nn.Module):
    """SKNet 式选择融合：compact descriptor Eq.15 + 双路通道注意力 → F_select(B,C)。

    可选注入自定义 fc / att 子模块（保持早期签名风格的插拔能力）。
    """

    def __init__(self, C: int = 256, r: int = 4,
                 fc: Optional[nn.Module] = None,
                 att: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.compact = fc if fc is not None else CompactDescriptor(C, r)
        self.att = att if att is not None else RCChannelAttention(C, r)

    def forward(self, F_BEV: torch.Tensor, F_FV: torch.Tensor) -> torch.Tensor:
        z = self.compact(F_BEV, F_FV)
        return self.att(z, F_BEV, F_FV)                             # (B,C)


# ----------------------------------------------------------------------------
# ⑤ RegressionHead
# ----------------------------------------------------------------------------
class RegressionHead(nn.Module):
    """LSTM 自回归输出本步增量外参。

    forward(F_select, hidden=None) 走一步并返回 dict：
    T_inc(B,4,4), rot_vec(B,3), trans(B,3), hidden；RCAutoCalib 跨迭代步传递 hidden。
    可用 ``forward_sequence`` 一次展开 N 步。
    """

    def __init__(self, C: int = 256, hidden: int = 256, N: int = 3,
                 rot_scale: float = 0.1, lstm: Optional[nn.Module] = None,
                 rot_head: Optional[nn.Module] = None,
                 trans_head: Optional[nn.Module] = None,
                 use_imu_prior: bool = False, imu_prior_dim: int = 6,
                 imu_prior_fuse: str = "gate", obs_gate: bool = True) -> None:
        super().__init__()
        self.lstm = lstm if lstm is not None else ActionLSTM(C, hidden, N)
        self.param = ParamHead(hidden, rot_scale, imu_prior_dim=imu_prior_dim,
                               imu_prior_fuse=imu_prior_fuse, obs_gate=obs_gate)
        if rot_head is not None:
            self.param.rot = rot_head
        if trans_head is not None:
            self.param.trans = trans_head
        self.N = N
        self.use_imu_prior = bool(use_imu_prior)

    def forward(self, F_select: torch.Tensor,
                hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                imu_prior: Optional[torch.Tensor] = None,
                obs_score: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        out, h = self.lstm(F_select, hidden)
        p = self.param(out, imu_prior=imu_prior if self.use_imu_prior else None,
                       obs_score=obs_score)
        result = {
            "T_inc": p["T_inc"], "rot_vec": p["rot_vec"],
            "trans": p["trans"], "hidden": h,
            "T_inc_raw": p["T_inc_raw"],
        }
        if "gate_value" in p:
            result["gate_value"] = p["gate_value"]
        return result

    def forward_sequence(self, F_select: torch.Tensor,
                         steps: Optional[int] = None) -> torch.Tensor:
        steps = steps or self.N
        outs, hidden = [], None
        for _ in range(steps):
            o = self.forward(F_select, hidden)
            outs.append(o["T_inc"])
            hidden = o["hidden"]
        return torch.stack(outs, dim=1)                             # (B,N,4,4)


# ----------------------------------------------------------------------------
# ⑥ RCAutoCalib —— 最外层容器 + 迭代闭环
# ----------------------------------------------------------------------------
class RCAutoCalib(nn.Module):
    """5 顶层模块装配 + forward 内 Python 循环实现 N 步迭代，损失在本层汇总。

    输出 dict：T_final(B,4,4)、T_steps(B,N,4,4)；训练且提供 gt_T 时另含
    loss = L_calib + beta * L_matching，以及各项分损失与每步匹配输出。
    """

    def __init__(self, data_transform: DataTransform,
                 feature_extract: FeatureExtractor,
                 fm_fv: FeatureMatching, fm_bev: FeatureMatching,
                 selective_fusion: SelectiveFusion,
                 regression_head: RegressionHead,
                 N: int = 3, beta: float = 0.1, lam: float = 0.75,
                 graph: Optional[list] = None,
                 imu_preintegrator: Optional[nn.Module] = None,
                 time_sync_aligner: Optional[nn.Module] = None,
                 observability_assessor: Optional[nn.Module] = None,
                 window_buffer: Optional[SlidingWindowBuffer] = None,
                 motion_compensator: Optional[nn.Module] = None,
                 initializer: Optional[nn.Module] = None,
                 state_manager: Optional[nn.Module] = None,
                 global_refiner: Optional[nn.Module] = None,
                 use_imu_prior: bool = False,
                 init_mode: str = "factory", strict_output: bool = True,
                 enable_initializer: bool = True, enable_global_refiner: bool = True,
                 cam_K: Optional[torch.Tensor] = None,
                 T_imu_radar: Optional[torch.Tensor] = None,
                 T_cam_imu_factory: Optional[torch.Tensor] = None,
                 T_radar_imu_factory: Optional[torch.Tensor] = None,
                 loss_args: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        self.data_transform = data_transform
        self.feature_extract = feature_extract
        self.fm_fv = fm_fv
        self.fm_bev = fm_bev
        self.selective_fusion = selective_fusion
        self.regression_head = regression_head
        self.N, self.beta, self.lam = N, beta, lam
        self.imu_preintegrator = imu_preintegrator
        self.time_sync_aligner = time_sync_aligner
        self.observability_assessor = observability_assessor
        self.window_buffer = window_buffer
        self.use_imu_prior = bool(use_imu_prior)
        self.motion_compensator = motion_compensator
        self.initializer = initializer
        self.state_manager = state_manager
        self.global_refiner = global_refiner
        self.init_mode = str(init_mode)
        self.strict_output = bool(strict_output)
        self.enable_initializer = bool(enable_initializer)
        self.enable_global_refiner = bool(enable_global_refiner)
        self.cam_K = cam_K
        self.T_imu_radar = T_imu_radar
        self.T_cam_imu_factory = T_cam_imu_factory
        self.T_radar_imu_factory = T_radar_imu_factory
        self.loss_fn = CalibrationLoss(**(loss_args or {})) if loss_args is not None else None
        self.graph = graph or _default_rc_graph()
        role_modules = {
            "data_transform": data_transform,
            "feature_extract": feature_extract,
            "fm_fv": fm_fv,
            "fm_bev": fm_bev,
            "selective_fusion": selective_fusion,
            "regression_head": regression_head,
        }
        self._layer_modules = {
            layer["index"]: role_modules[layer["role"]] for layer in self.graph
        }

    def forward(self, image: torch.Tensor, radar_pc: torch.Tensor,
                T_init: Optional[torch.Tensor], lidar_pc: Optional[torch.Tensor] = None,
                gt_T: Optional[torch.Tensor] = None,
                imu_seq: Optional[torch.Tensor] = None,
                imu_ts: Optional[torch.Tensor] = None,
                cam_ts: Optional[torch.Tensor] = None,
                point_ts: Optional[torch.Tensor] = None,
                lidar_ts: Optional[torch.Tensor] = None,
                mode: str = "auto", frame_idx: int = 0, reset: bool = False,
                rot_seq_cam: Optional[torch.Tensor] = None,
                rot_seq_lidar: Optional[torch.Tensor] = None,
                ring: Optional[torch.Tensor] = None,
                init_matches: Optional[Dict[str, torch.Tensor]] = None,
                refine_matches: Optional[Dict[str, torch.Tensor]] = None,
                backend_out: Optional[Dict[str, torch.Tensor]] = None,
                trigger: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if reset:
            if self.window_buffer is not None:
                self.window_buffer.clear()
            if self.state_manager is not None:
                self.state_manager(mode="auto", reset=True)
        fallbacks: List[Dict[str, Any]] = []

        def mark_fallback(code: str, **detail: Any) -> None:
            fallbacks.append({"code": code, **detail})

        if T_init is None:
            T_init_used = torch.eye(4, dtype=radar_pc.dtype, device=radar_pc.device)
            T_init_used = T_init_used.expand(image.shape[0], 4, 4).contiguous()
            mark_fallback("identity_init_fallback",
                          reason="T_init not provided; using identity until initializer succeeds")
        else:
            T_init_used = T_init
        T, hidden = T_init_used, None
        init_accepted: Optional[torch.Tensor] = None
        steps, match_outs, perturb_logs = [], [], []
        sync_out = imu_out = deskew_out = obs_out = init_out = state_out = refiner_out = None
        imu_prior = None
        imu_prior_active = False
        if imu_seq is not None:
            if imu_ts is None or cam_ts is None:
                raise ValueError("imu_ts and cam_ts are required when imu_seq is provided")
            if self.time_sync_aligner is not None:
                sync_out = self.time_sync_aligner(
                    cam_ts=cam_ts, imu_ts=imu_ts, lidar_ts=lidar_ts,
                    imu_seq=imu_seq, rot_seq_cam=rot_seq_cam,
                    rot_seq_lidar=rot_seq_lidar)
                if (rot_seq_cam is None and
                        getattr(self.time_sync_aligner, "estimate_offset", False)):
                    mark_fallback("time_sync_fixed_offset",
                                  reason="no rot_seq_cam; clock_offset_init used")
                if sync_out is not None and not bool(sync_out["sync_valid"].all()):
                    mark_fallback("time_sync_invalid",
                                  reason="timestamp order/coverage/rot_corr gate failed")
            if self.imu_preintegrator is not None:
                aligned_cam_ts = (sync_out["cam_ts_aligned"] if sync_out is not None
                                  else cam_ts)
                if aligned_cam_ts.ndim == 1:
                    aligned_cam_ts = aligned_cam_ts.unsqueeze(0)
                t_end = aligned_cam_ts[:, -1]
                t_start = (aligned_cam_ts[:, -2] if aligned_cam_ts.shape[-1] > 1 else
                           t_end - self.imu_preintegrator.max_preint_sec)
                imu_out = self.imu_preintegrator(imu_seq, imu_ts, t_start, t_end)
                if not bool(imu_out["valid"].all()):
                    mark_fallback("imu_preintegration_invalid",
                                  reason="IMU window not fully covered or too long")
                if self.use_imu_prior:
                    delta_time = (t_end - t_start).to(dtype=imu_seq.dtype).unsqueeze(-1)
                    rotation_prior = imu_seq[:, :, :3].mean(1) * delta_time
                    imu_prior = torch.cat((rotation_prior, imu_out["dp"]), dim=-1)
                    valid_prior = imu_out["valid"]
                    if sync_out is not None:
                        valid_prior = valid_prior & sync_out["sync_valid"]
                    if not bool(valid_prior.all()):
                        mark_fallback("imu_prior_zeroed",
                                      reason="preintegration or sync invalid; prior masked to zero")
                    else:
                        imu_prior_active = True
                    imu_prior = (imu_prior * valid_prior.unsqueeze(-1)).to(T.dtype)
        if self.motion_compensator is not None:
            deskew_out = self.motion_compensator(
                radar_pc, point_ts=point_ts, ring=ring,
                dR_frame=(imu_out or {}).get("dR"),
                dp_frame=(imu_out or {}).get("dp"),
                t_ref=cam_ts[:, -1] if cam_ts is not None else None,
                T_imu_radar=self.T_imu_radar)
            radar_pc = deskew_out["radar_pc_deskewed"]
            if point_ts is None or bool(deskew_out.get("used_fallback",
                                                       torch.zeros(image.shape[0], dtype=torch.bool,
                                                                   device=T.device)).any()):
                mark_fallback("deskew_frame_fallback",
                              reason="point_ts missing or frame fallback applied")
        if self.window_buffer is not None:
            self.window_buffer.push({
                "image": image.detach(), "radar_pc": radar_pc.detach(),
                "cam_ts": cam_ts, "lidar_ts": lidar_ts, "imu_ts": imu_ts,
                "imu_seq": imu_seq, "frame_idx": frame_idx,
            })

        window = self.window_buffer.get_window() if self.window_buffer is not None else {}

        def window_tensor(key: str) -> Optional[torch.Tensor]:
            value = window.get(key)
            if isinstance(value, torch.Tensor) and value.ndim >= 2:
                return value.transpose(0, 1).contiguous()
            return None

        if self.observability_assessor is not None and imu_seq is not None:
            if imu_out is not None:
                dR_seq, dp_seq = imu_out["dR"].unsqueeze(1), imu_out["dp"].unsqueeze(1)
            else:
                dR_seq = torch.eye(3, dtype=T.dtype, device=T.device).expand(T.shape[0], 1, 3, 3)
                dp_seq = torch.zeros(T.shape[0], 1, 3, dtype=T.dtype, device=T.device)
            pre_obs = self.observability_assessor(
                dR_seq, dp_seq, sync_out=sync_out, deskew_out=deskew_out,
                keyframe_count=len(self.window_buffer) if self.window_buffer else 1)
            obs_score = pre_obs["observability"]
        else:
            pre_obs, obs_score = None, None

        if (self.initializer is not None and self.enable_initializer and
                self.init_mode == "online" and window_tensor("radar_pc") is not None and
                window_tensor("cam_ts") is not None and imu_seq is not None):
            cam_ts_win = window_tensor("cam_ts")
            if cam_ts_win.shape[-1] == 1:
                cam_ts_win = cam_ts_win.squeeze(-1)
            init_out = self.initializer(
                radar_pc_window=window_tensor("radar_pc"),
                imu_seq=window_tensor("imu_seq") if window_tensor("imu_seq") is not None else imu_seq,
                imu_ts=window_tensor("imu_ts") if window_tensor("imu_ts") is not None else imu_ts,
                cam_ts=cam_ts_win, obs_out=pre_obs or {},
                T_cam_imu_factory=self.T_cam_imu_factory,
                T_radar_imu_factory=self.T_radar_imu_factory,
                T_imu_radar=self.T_imu_radar, matches=init_matches, cam_K=self.cam_K)
            status = str(init_out.get("init_status", "unknown"))
            if bool(init_out["T_init_valid"].all()):
                T = init_out["T_init"].to(T.dtype)
                init_accepted = T
            else:
                mark_fallback("initializer_rejected",
                              status=status,
                              reason="T_init_valid=False; keeping previous/identity extrinsic")
        init_source = ("initializer" if init_accepted is not None else
                       "provided_T_init" if T_init is not None else "identity_fallback")
        T_base = init_accepted if init_accepted is not None else T_init_used

        for _ in range(self.N):
            layer_outputs = {}
            runtime_inputs = {"image": image, "radar_pc": radar_pc,
                              "lidar_pc": lidar_pc, "gt_T": gt_T,
                              "imu_prior": imu_prior, "obs_score": obs_score}
            runtime_state = {"T": T}
            matched = {}
            reg = None
            for layer in self.graph:
                args = [self._resolve_source(source, layer["index"], layer_outputs,
                                             runtime_inputs, runtime_state)
                        for source in layer["from"]]
                module = self._layer_modules[layer["index"]]
                role = layer["role"]
                if role == "data_transform":
                    output = module(*args)
                    perturb_logs.append(dict(module.last_perturb))
                elif role == "feature_extract":
                    output = module(args[0])
                elif role in ("fm_fv", "fm_bev"):
                    output = module(*args)
                    matched[role] = output
                elif role == "selective_fusion":
                    output = module(*args)
                else:
                    reg = module(args[0], hidden=hidden, imu_prior=imu_prior,
                                 obs_score=obs_score)
                    hidden = reg["hidden"]
                    T = T @ reg["T_inc"]
                    runtime_state["T"] = T
                    output = reg
                layer_outputs[layer["index"]] = output
            steps.append(T)
            match_outs.append({"fv": matched["fm_fv"], "bev": matched["fm_bev"]})

        T_steps = torch.stack(steps, dim=1)
        if self.observability_assessor is not None and imu_seq is not None:
            info_matrix = None
            if init_out is not None:
                info_matrix = init_out.get("quality", {}).get("info_matrix")
            obs_out = self.observability_assessor(
                imu_out["dR"].unsqueeze(1) if imu_out is not None else
                torch.eye(3, dtype=T.dtype, device=T.device).expand(T.shape[0], 1, 3, 3),
                imu_out["dp"].unsqueeze(1) if imu_out is not None else
                torch.zeros(T.shape[0], 1, 3, dtype=T.dtype, device=T.device),
                match_outs=match_outs[-1], info_matrix=info_matrix,
                sync_out=sync_out, deskew_out=deskew_out,
                keyframe_count=len(self.window_buffer) if self.window_buffer else 1,
                T_steps=T_steps)

        if (self.global_refiner is not None and self.enable_global_refiner and
                mode != "init" and window_tensor("radar_pc") is not None):
            if trigger is None:
                cam_ts_win = window_tensor("cam_ts")
                elapsed = 0.0
                if cam_ts_win is not None and cam_ts_win.shape[1] > 1:
                    elapsed = float((cam_ts_win[:, -1, 0] - cam_ts_win[:, 0, 0]).mean().item())
                trigger = {"distance": self.window_buffer.accumulated_distance(),
                           "time": elapsed,
                           "stop": self.window_buffer.is_stopped(), "loop": False}
            refiner_out = self.global_refiner(
                T_pred=T, trigger=trigger,
                radar_window=window_tensor("radar_pc"),
                imu_window=window_tensor("imu_seq"),
                imu_ts_window=window_tensor("imu_ts"),
                cam_ts_window=window_tensor("cam_ts"),
                obs_out=obs_out, matches=refine_matches,
                cam_K=self.cam_K, backend_out=backend_out)
            T = refiner_out["T_refined"]
            refiner_status = str(refiner_out.get("refiner_status", "unknown"))
            if refiner_status != "success":
                mark_fallback("refiner_fallback", status=refiner_status,
                              reason="no backend/match accepted; T_pred unchanged")

        if self.state_manager is not None:
            state_out = self.state_manager(
                mode=mode, T_init_new=init_accepted,
                T_pred_prev=T, dT_imu=(imu_out or {}).get("dR", None),
                obs_out=obs_out, frame_idx=frame_idx, reset=False)
            if imu_seq is None and state_out is not None:
                state_out["state"] = torch.full((T.shape[0],), TemporalStateManager.TRACKING,
                                                dtype=torch.long, device=T.device)
                state_out["should_output"] = torch.ones(T.shape[0], dtype=torch.bool,
                                                        device=T.device)

        can_output = torch.ones(T.shape[0], dtype=torch.bool, device=T.device)
        if obs_out is not None and "can_output" in obs_out:
            can_output = can_output & obs_out["can_output"].to(torch.bool)
        if state_out is not None:
            can_output = can_output & state_out["should_output"].to(torch.bool)
        delta_T = T @ torch.linalg.inv(T_base)
        output_allowed = bool(can_output.all())
        T_final = T if (not self.strict_output or output_allowed) else None
        if not output_allowed:
            mark_fallback("output_gated",
                          can_output=can_output.detach().cpu().tolist(),
                          failure_reason=(obs_out or {}).get("failure_reason", []),
                          reason="observability/state gate rejected T_final")
            if not self.strict_output:
                mark_fallback("strict_output_disabled",
                              reason="returning T_pred despite can_output=False")
        result: Dict[str, Any] = {
            "T_final": T_final, "T_pred": T, "T_steps": T_steps,
            "delta_T": delta_T, "can_output": can_output,
            "state": state_out["state"] if state_out is not None else
                     torch.full((T.shape[0],), TemporalStateManager.TRACKING,
                                dtype=torch.long, device=T.device),
            "match_outs": match_outs, "perturb_logs": perturb_logs,
            "fallbacks": fallbacks, "init_source": init_source,
            "imu_used": imu_out is not None, "imu_prior_active": imu_prior_active,
        }
        for key, value in (("sync_out", sync_out), ("imu_out", imu_out),
                           ("deskew_out", deskew_out), ("obs_out", obs_out),
                           ("init_out", init_out), ("state_out", state_out),
                           ("refiner_out", refiner_out)):
            if value is not None:
                result[key] = value
        if self.window_buffer is not None:
            result["window_size"] = len(self.window_buffer)
        if self.training and gt_T is not None:
            if self.loss_fn is not None:
                loss_dict = self.loss_fn(
                    T, gt_T, match_outs, T_steps=T_steps, init_out=init_out,
                    obs_out=obs_out, deskew_out=deskew_out,
                    smooth_weight=(state_out or {}).get("smooth_weight"))
            else:
                loss_calib = sum(calibration_loss(T, gt_T) for _ in range(self.N))
                loss_match = T.new_zeros(())
                for step in match_outs:
                    for out in step.values():
                        if isinstance(out, dict) and "gt_match" in out:
                            loss_match = loss_match + matching_loss(
                                out["P"], out["sigma_r"], out["sigma_i"],
                                out["gt_match"], self.lam)
                loss_dict = {"loss": loss_calib + self.beta * loss_match,
                             "loss_calib": loss_calib, "loss_matching": loss_match,
                             "loss_smooth": T.new_zeros(()), "loss_init": T.new_zeros(()),
                             "loss_obs": T.new_zeros(()), "loss_deskew": T.new_zeros(())}
            result.update(loss_dict)
        return result

    @staticmethod
    def _resolve_source(source, layer_index, layer_outputs, inputs, state):
        if isinstance(source, int):
            if source == -1:
                source = layer_index - 1
            elif source < -1:
                source = layer_index + source
            if source not in layer_outputs:
                raise ValueError(f"YAML layer {layer_index} references unavailable layer {source}")
            return layer_outputs[source]

        if not isinstance(source, str):
            raise TypeError(f"Unsupported RC-AutoCalib layer source: {source!r}")
        if source.startswith("state."):
            key = source.split(".", 1)[1]
            if key not in state:
                raise ValueError(f"Unknown runtime state reference {source!r}")
            return state[key]
        if source.startswith("input."):
            source = source.split(".", 1)[1]
        if source in inputs:
            return inputs[source]

        layer_ref, separator, output_key = source.partition(".")
        try:
            layer_ref = int(layer_ref)
        except ValueError as exc:
            raise ValueError(f"Unknown RC-AutoCalib source reference {source!r}") from exc
        if layer_ref not in layer_outputs:
            raise ValueError(f"YAML layer {layer_index} references unavailable layer {layer_ref}")
        output = layer_outputs[layer_ref]
        if separator:
            if not isinstance(output, dict) or output_key not in output:
                raise KeyError(f"Layer {layer_ref} has no output {output_key!r}")
            return output[output_key]
        return output


# ----------------------------------------------------------------------------
# YAML layer graph：默认层图与模块解析
# ----------------------------------------------------------------------------
def _default_rc_graph():
    return [
        {"index": 0, "role": "data_transform", "from": ["image", "radar_pc", "state.T", "lidar_pc"]},
        {"index": 1, "role": "feature_extract", "from": [-1]},
        {"index": 2, "role": "fm_fv", "from": ["1.FV_R", "1.FV_I", "0.gt_match_mask_FV"]},
        {"index": 3, "role": "fm_bev", "from": ["1.BEV_R", "1.BEV_I", "0.gt_match_mask_BEV"]},
        {"index": 4, "role": "selective_fusion", "from": ["3.F_match", "2.F_match"]},
        {"index": 5, "role": "regression_head", "from": [-1]},
    ]


def _read_yaml(path):
    import yaml
    with open(path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def build_rc_autocalib(cfg) -> RCAutoCalib:
    """解析 RC-AutoCalib 的 ``[from, repeats, module, args]`` YAML 层图。

    传入旧式运行参数 dict 时，默认层图從 ``cfg/rc_autocalib.yaml`` 读取，
    dict 中的值只覆盖 ``parameters``。自定义网络结构需传入含 ``layers`` 的
    dict 或 YAML 文件。冻结深度模型仍通过 dict 注入，不写入 YAML。
    """
    default_path = Path(__file__).resolve().parents[2] / "cfg" / "rc_autocalib.yaml"
    if isinstance(cfg, (str, Path)):
        config = _read_yaml(cfg)
    elif isinstance(cfg, dict):
        config = dict(cfg)
    else:
        raise TypeError("cfg must be a mapping or a YAML path")

    default_config = _read_yaml(default_path)
    profile_name = str((config.get("model") or {}).get(
        "profile", (default_config.get("model") or {}).get("profile", "")))
    profile = (default_config.get("profiles") or {}).get(profile_name)
    config = _deep_merge(_deep_merge(default_config, profile or {}), config)

    parameters = dict(config.get("parameters", {}))
    section_keys = {"parameters", "layers", "model", "preprocess", "perception",
                    "initializer", "state_machine", "refiner", "loss", "profiles"}
    parameters.update({key: value for key, value in config.items()
                       if key not in section_keys})
    model_cfg = config.get("model", {}) or {}
    iterations = int(parameters.get("N", model_cfg.get("iterations", 3)))
    beta = float(parameters.get("beta", model_cfg.get("beta", 0.1)))
    lam = float(parameters.get("lam", model_cfg.get("lam", 0.75)))
    preprocess_cfg = config.get("preprocess", {}) or {}
    perception_cfg = config.get("perception", {}) or {}
    imu_cfg = dict(preprocess_cfg.get("imu_preintegrator", {}))
    sync_cfg = dict(preprocess_cfg.get("time_sync_aligner", {}))
    motion_cfg = dict(preprocess_cfg.get("motion_compensator", {}))
    obs_cfg = dict(perception_cfg.get("observability_assessor", {}))
    window_cfg = dict(perception_cfg.get("sliding_window_buffer", {}))
    init_cfg = dict(config.get("initializer") or perception_cfg.get("multi_frame_initializer") or {})
    state_cfg = dict(config.get("state_machine") or perception_cfg.get("temporal_state_manager") or {})
    refiner_cfg = dict(config.get("refiner") or perception_cfg.get("global_refiner") or {})
    loss_cfg = dict(config.get("loss") or {})
    init_mode = str(model_cfg.get("init_mode", "factory"))
    enable_initializer = bool(model_cfg.get("enable_initializer", False))
    enable_refiner = bool(model_cfg.get("enable_global_refiner", False))
    enable_observability = bool(model_cfg.get("enable_observability", False))
    strict_output = bool(model_cfg.get("strict_output", True))
    if init_mode == "online" and not (enable_initializer and init_cfg.get("enabled", False)
                                      and imu_cfg.get("enabled", False)
                                      and obs_cfg.get("enabled", False)):
        raise ValueError("init_mode=online requires initializer, IMU preintegration and observability")
    if enable_refiner and not (refiner_cfg.get("enabled", False)
                               and window_cfg.get("enabled", False)):
        raise ValueError("enable_global_refiner requires refiner and sliding_window_buffer")
    if motion_cfg.get("enabled", False) and not imu_cfg.get("enabled", False):
        raise ValueError("motion_compensator requires imu_preintegrator")
    if enable_observability and not obs_cfg.get("enabled", False):
        raise ValueError("enable_observability requires perception.observability_assessor")

    C = int(parameters.get("C", 256))
    img_size = tuple(parameters.get("img_size", (900, 1600)))
    bev_size = tuple(parameters.get("bev_size", (200, 200)))
    cam_K = torch.as_tensor(parameters.get(
        "cam_K", [[1266., 0., 800.], [0., 1266., 450.], [0., 0., 1.]]
    ), dtype=torch.float32)
    Kp = parameters.get("bev_K_prime")
    if Kp is None:
        Kp = make_bev_K_prime(
            bev_size, float(parameters.get("bev_resolution", 0.4)),
            tuple(parameters.get("bev_origin", (0.0, 0.0)))
        )
    else:
        Kp = torch.as_tensor(Kp, dtype=torch.float32)

    matcher_cfg = dict(parameters.get("matcher", {}))
    shared_matcher = None
    roles = {}
    graph = []
    module_names = {
        "DataTransform": "data_transform",
        "FeatureExtractor": "feature_extract",
        "FeatureMatching": None,
        "SelectiveFusion": "selective_fusion",
        "RegressionHead": "regression_head",
    }
    for index, row in enumerate(config["layers"]):
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(f"layers[{index}] must be [from, repeats, module, args]")
        sources, repeats, module_name, layer_args = row
        if repeats != 1:
            raise ValueError(f"layers[{index}] only supports repeats=1 for {module_name}")
        if module_name not in module_names:
            raise ValueError(f"Unsupported RC-AutoCalib layer module {module_name!r}")
        if not isinstance(layer_args, dict):
            raise TypeError(f"layers[{index}] args must be a mapping")
        source_list = sources if isinstance(sources, list) else [sources]
        layer_args = dict(layer_args)

        if module_name == "DataTransform":
            role = "data_transform"
            use_matcher = bool(layer_args.pop(
                "use_3d_matcher", parameters.get("use_3d_matcher", True)
            ))
            layer_matcher_cfg = dict(matcher_cfg)
            layer_matcher_cfg.update(layer_args.pop("matcher", {}))
            shared_matcher = NoiseResistantMatcher(
                tau=int(layer_matcher_cfg.get("tau", 3)),
                delta=float(layer_matcher_cfg.get("delta", 0.5)),
                ds=float(layer_matcher_cfg.get("ds", 0.1)),
                phi=float(layer_matcher_cfg.get("phi", 0.1)),
                chunk=int(layer_matcher_cfg.get("chunk", 256)),
            ) if use_matcher else None
            module_kwargs = {
                "img_size": img_size, "bev_size": bev_size,
                "cam_K": cam_K, "bev_K_prime": Kp,
                "depth_encoder": parameters.get("depth_encoder"),
                "depth_metric": parameters.get("depth_metric"),
                "ground_offset": float(parameters.get("ground_offset", 0.0)),
                "pseudo_stride": int(parameters.get("pseudo_stride", 4)),
                "matcher_3d": shared_matcher,
                "fv_max_tokens": int(parameters.get("fv_max_tokens", 1024)),
                "bev_max_tokens": int(parameters.get("bev_max_tokens", 0)),
                "perturb_enabled": bool(parameters.get("perturb_enabled", False)),
                "perturb_seed": int(parameters.get("perturb_seed", 0)),
                "perturb_rot_range": float(parameters.get("perturb_rot_range", 0.0)),
                "perturb_trans_range": float(parameters.get("perturb_trans_range", 0.0)),
            }
            module_kwargs.update(layer_args)
            module = DataTransform(**module_kwargs)
        elif module_name == "FeatureExtractor":
            role = "feature_extract"
            module_kwargs = {
                "C": C,
                "pretrained_semantic": bool(parameters.get("pretrained_semantic", True)),
                "share_backbone": bool(parameters.get("share_backbone", False)),
            }
            module_kwargs.update(layer_args)
            module = FeatureExtractor(**module_kwargs)
        elif module_name == "FeatureMatching":
            branch = str(layer_args.pop("branch", "")).lower()
            if branch not in {"fv", "bev"}:
                raise ValueError(f"layers[{index}] FeatureMatching args requires branch: fv|bev")
            role = f"fm_{branch}"
            module_kwargs = {
                "C": C, "d_k": int(parameters.get("d_k", 64)),
                "mlp_hidden": int(parameters.get("mlp_hidden", 256)),
                "d_desc": int(parameters.get("d_desc", 128)),
                "max_tokens": int(parameters.get(
                    "fv_max_tokens" if branch == "fv" else "bev_max_tokens",
                    1024 if branch == "fv" else 0,
                )),
                "matcher_3d": shared_matcher if branch == "fv" else None,
                "use_3d_matcher": branch == "fv" and shared_matcher is not None,
            }
            module_kwargs.update(layer_args)
            module = FeatureMatching(**module_kwargs)
        elif module_name == "SelectiveFusion":
            role = "selective_fusion"
            module_kwargs = {"C": C, "r": int(parameters.get("r", 4))}
            module_kwargs.update(layer_args)
            module = SelectiveFusion(**module_kwargs)
        else:
            role = "regression_head"
            module_kwargs = {
                "C": C, "hidden": int(parameters.get("hidden", 256)),
                "N": iterations, "rot_scale": float(parameters.get("rot_scale", 0.1)),
                "use_imu_prior": bool(parameters.get("use_imu_prior", False)),
                "imu_prior_dim": int(parameters.get("imu_prior_dim", 6)),
                "imu_prior_fuse": str(parameters.get("imu_prior_fuse", "gate")),
                "obs_gate": bool(parameters.get("obs_gate", True)),
            }
            module_kwargs.update(layer_args)
            module = RegressionHead(**module_kwargs)

        if role in roles:
            raise ValueError(f"Duplicate YAML layer role {role!r}")
        roles[role] = module
        graph.append({"index": index, "role": role, "from": source_list})
        if role in {"fm_fv", "fm_bev"}:
            graph[-1]["branch"] = role.removeprefix("fm_")

    required = {"data_transform", "feature_extract", "fm_fv", "fm_bev",
                "selective_fusion", "regression_head"}
    missing = required - roles.keys()
    if missing:
        raise ValueError(f"YAML layers are missing required roles: {', '.join(sorted(missing))}")
    if iterations < 1:
        raise ValueError("model.iterations must be at least 1")

    for cfg_section in (init_cfg, refiner_cfg):
        section_args = cfg_section.get("args")
        if isinstance(section_args, dict) and "ba_solver" in section_args:
            section_args.setdefault("ba_solver_cfg", section_args.pop("ba_solver"))
    imu_preintegrator = (IMUPreintegrator(**imu_cfg.get("args", {}))
                         if imu_cfg.get("enabled", False) else None)
    time_sync_aligner = (TimeSyncAligner(**sync_cfg.get("args", {}))
                         if sync_cfg.get("enabled", False) else None)
    observability_assessor = (ObservabilityAssessor(**obs_cfg.get("args", {}))
                              if obs_cfg.get("enabled", False) else None)
    window_buffer = (SlidingWindowBuffer(**window_cfg.get("args", {}))
                     if window_cfg.get("enabled", False) else None)
    motion_compensator = (MotionCompensator(**motion_cfg.get("args", {}))
                          if motion_cfg.get("enabled", False) else None)
    initializer = (MultiFrameInitializer(**init_cfg.get("args", {}))
                   if init_cfg.get("enabled", False) else None)
    state_manager = (TemporalStateManager(**state_cfg.get("args", {}))
                     if state_cfg.get("enabled", False) else None)
    global_refiner = (GlobalRefiner(**refiner_cfg.get("args", {}))
                      if refiner_cfg.get("enabled", False) else None)

    def extrinsic_param(name: str) -> Optional[torch.Tensor]:
        value = parameters.get(name)
        if value is None:
            return None
        return torch.as_tensor(value, dtype=torch.float32)

    loss_args = dict(loss_cfg.get("args", {}))
    loss_args.setdefault("beta", beta)
    loss_args.setdefault("lam", lam)
    return RCAutoCalib(
        roles["data_transform"], roles["feature_extract"], roles["fm_fv"],
        roles["fm_bev"], roles["selective_fusion"], roles["regression_head"],
        N=iterations, beta=beta, lam=lam, graph=graph,
        imu_preintegrator=imu_preintegrator, time_sync_aligner=time_sync_aligner,
        observability_assessor=observability_assessor, window_buffer=window_buffer,
        motion_compensator=motion_compensator, initializer=initializer,
        state_manager=state_manager, global_refiner=global_refiner,
        use_imu_prior=bool(parameters.get("use_imu_prior", False)),
        init_mode=init_mode, strict_output=strict_output,
        enable_initializer=enable_initializer, enable_global_refiner=enable_refiner,
        cam_K=cam_K, T_imu_radar=extrinsic_param("T_imu_radar"),
        T_cam_imu_factory=extrinsic_param("T_cam_imu"),
        T_radar_imu_factory=extrinsic_param("T_radar_imu"),
        loss_args=loss_args,
    )


__all__ = (
    "DataTransform", "FeatureExtractor", "FeatureMatching",
    "SelectiveFusion", "RegressionHead", "RCAutoCalib",
    "build_rc_autocalib", "build_diagonal_match_mask",
    "sample_train_perturbation", "calibration_loss", "matching_loss", "CalibrationLoss",
    "IMUPreintegrator", "TimeSyncAligner", "ObservabilityAssessor",
    "MotionCompensator", "MultiFrameInitializer", "TemporalStateManager",
    "GlobalRefiner", "SlidingWindowBuffer", "DepthEstimator", "RadarProjector",
)
