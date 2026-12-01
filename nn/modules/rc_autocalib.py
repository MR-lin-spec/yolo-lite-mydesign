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
from typing import Dict, Optional, Tuple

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
                T: torch.Tensor, lidar_pc: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        H, W = self.img_size
        Hb, Wb = self.bev_size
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
        r = self.radar_proj(radar_pc, T_used)                      # Eq.1/2（含训练期扰动）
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
                 use_3d_matcher: bool = False) -> None:
        super().__init__()
        self.mca = CrossAttention(C, d_k, mlp_hidden, max_tokens)
        self.match_head = MatchHead(C, d_desc)
        self.matcher_3d = matcher_3d
        self.use_3d_matcher = use_3d_matcher
        self.max_tokens = max_tokens

    def forward(self, F_r: torch.Tensor, F_i: torch.Tensor,
                gt_match: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        mca_out = self.mca(F_r, F_i)
        mh = self.match_head(mca_out["Fhat_r"], mca_out["Fhat_i"])
        out = {
            "F_match": mca_out["F_view"],
            "P": mh["P"], "sigma_r": mh["sigma_r"], "sigma_i": mh["sigma_i"],
            "S": mh["S"], "Fhat_r": mca_out["Fhat_r"],
            "Fhat_i": mca_out["Fhat_i"], "token_hw": mca_out["token_hw"],
        }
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
                 use_imu_prior: bool = False) -> None:
        super().__init__()
        self.lstm = lstm if lstm is not None else ActionLSTM(C, hidden, N)
        self.param = ParamHead(hidden, rot_scale)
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
                 use_imu_prior: bool = False) -> None:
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
                T_init: torch.Tensor, lidar_pc: Optional[torch.Tensor] = None,
                gt_T: Optional[torch.Tensor] = None,
                imu_seq: Optional[torch.Tensor] = None,
                imu_ts: Optional[torch.Tensor] = None,
                cam_ts: Optional[torch.Tensor] = None,
                point_ts: Optional[torch.Tensor] = None,
                lidar_ts: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        T, hidden = T_init, None
        steps, match_outs, perturb_logs = [], [], []
        loss_calib = T_init.new_zeros(())
        loss_match = T_init.new_zeros(())
        sync_out, imu_out = None, None
        deskew_out, obs_out, init_out, state_out, refiner_out = None, None, None, None, None
        imu_prior = None
        if imu_seq is not None:
            if imu_ts is None or cam_ts is None:
                raise ValueError("imu_ts and cam_ts are required when imu_seq is provided")
            if self.time_sync_aligner is not None:
                sync_out = self.time_sync_aligner(cam_ts, imu_ts, lidar_ts)
            if self.imu_preintegrator is not None:
                aligned_cam_ts = (sync_out["cam_ts_aligned"] if sync_out is not None
                                  else cam_ts)
                if aligned_cam_ts.ndim == 1:
                    aligned_cam_ts = aligned_cam_ts.unsqueeze(0)
                t_end = aligned_cam_ts[:, -1]
                t_start = (aligned_cam_ts[:, -2] if aligned_cam_ts.shape[-1] > 1 else
                           t_end - self.imu_preintegrator.max_preint_sec)
                imu_out = self.imu_preintegrator(imu_seq, imu_ts, t_start, t_end)
                if self.use_imu_prior:
                    delta_time = (t_end - t_start).to(dtype=imu_seq.dtype).unsqueeze(-1)
                    rotation_prior = imu_seq[:, :, :3].mean(1) * delta_time
                    imu_prior = torch.cat((rotation_prior, imu_out["dp"]), dim=-1)
                    valid_prior = imu_out["valid"]
                    if sync_out is not None:
                        valid_prior = valid_prior & sync_out["sync_valid"]
                    imu_prior = imu_prior * valid_prior.unsqueeze(-1)
                    imu_prior = imu_prior.to(dtype=T_init.dtype)
        if self.motion_compensator is not None:
            deskew_out = self.motion_compensator(radar_pc, point_ts=point_ts,
                                                 dR_frame=(imu_out or {}).get("dR"),
                                                 dp_frame=(imu_out or {}).get("dp"))
            radar_pc = deskew_out["radar_pc_deskewed"]
        if self.window_buffer is not None:
            self.window_buffer.push({"image": image.detach(), "radar_pc": radar_pc.detach(),
                                     "cam_ts": cam_ts, "imu_ts": imu_ts})

        for _ in range(self.N):
            layer_outputs = {}
            runtime_inputs = {
                "image": image, "radar_pc": radar_pc,
                "lidar_pc": lidar_pc, "gt_T": gt_T,
            }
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
                    reg = module(args[0], hidden=hidden, imu_prior=imu_prior)
                    hidden = reg["hidden"]
                    T = T @ reg["T_inc"]
                    runtime_state["T"] = T
                    output = reg
                layer_outputs[layer["index"]] = output

            out_fv, out_bev = matched["fm_fv"], matched["fm_bev"]
            steps.append(T)
            match_outs.append({"fv": out_fv, "bev": out_bev})

            if self.training and gt_T is not None:
                loss_calib = loss_calib + calibration_loss(T, gt_T)
                for out in (out_fv, out_bev):
                    if "gt_match" in out:
                        loss_match = loss_match + matching_loss(
                            out["P"], out["sigma_r"], out["sigma_i"],
                            out["gt_match"], self.lam
                        )

        if self.observability_assessor is not None:
            if imu_out is not None:
                dR_seq = imu_out["dR"].unsqueeze(1)
                dp_seq = imu_out["dp"].unsqueeze(1)
            else:
                dR_seq = torch.eye(3, dtype=T.dtype, device=T.device).expand(T.shape[0], 1, 3, 3)
                dp_seq = torch.zeros(T.shape[0], 1, 3, dtype=T.dtype, device=T.device)
            keyframes = len(self.window_buffer) if self.window_buffer is not None else 1
            obs_out = self.observability_assessor(dR_seq, dp_seq,
                                                  sync_out=sync_out,
                                                  deskew_out=deskew_out,
                                                  keyframe_count=keyframes)
        if self.state_manager is not None:
            state_out = self.state_manager(T_pred_prev=T,
                                           dT_imu=(imu_out or {}).get("dR", None),
                                           obs_out=obs_out)
        result = {
            "T_final": T,
            "T_steps": torch.stack(steps, dim=1),
            "match_outs": match_outs,
            "perturb_logs": perturb_logs,
        }
        if sync_out is not None:
            result["sync_out"] = sync_out
        if imu_out is not None:
            result["imu_out"] = imu_out
        if deskew_out is not None:
            result["deskew_out"] = deskew_out
        if obs_out is not None:
            result["obs_out"] = obs_out
        if init_out is not None:
            result["init_out"] = init_out
        if state_out is not None:
            result["state_out"] = state_out
        if refiner_out is not None:
            result["refiner_out"] = refiner_out
        if self.window_buffer is not None:
            result["window_size"] = len(self.window_buffer)
        if self.training and gt_T is not None:
            result.update({
                "loss": loss_calib + self.beta * loss_match,
                "loss_calib": loss_calib,
                "loss_matching": loss_match,
            })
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

    if "layers" not in config:
        default_config = _read_yaml(default_path)
        config = {**default_config, **config}

    parameters = dict(config.get("parameters", {}))
    parameters.update({key: value for key, value in config.items()
                       if key not in {"parameters", "layers", "model"}})
    model_cfg = config.get("model", {}) or {}
    iterations = int(parameters.get("N", model_cfg.get("iterations", 3)))
    beta = float(parameters.get("beta", model_cfg.get("beta", 0.1)))
    lam = float(parameters.get("lam", model_cfg.get("lam", 0.75)))
    preprocess_cfg = config.get("preprocess", {}) or {}
    perception_cfg = config.get("perception", {}) or {}
    imu_cfg = dict(preprocess_cfg.get("imu_preintegrator", {}))
    sync_cfg = dict(preprocess_cfg.get("time_sync_aligner", {}))
    obs_cfg = dict(perception_cfg.get("observability_assessor", {}))
    window_cfg = dict(perception_cfg.get("sliding_window_buffer", {}))
    motion_cfg = dict(perception_cfg.get("motion_compensator", {}))
    init_cfg = dict(perception_cfg.get("multi_frame_initializer", {}))
    state_cfg = dict(perception_cfg.get("temporal_state_manager", {}))
    refiner_cfg = dict(perception_cfg.get("global_refiner", {}))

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

    return RCAutoCalib(
        roles["data_transform"], roles["feature_extract"], roles["fm_fv"],
        roles["fm_bev"], roles["selective_fusion"], roles["regression_head"],
        N=iterations, beta=beta, lam=lam, graph=graph,
        imu_preintegrator=imu_preintegrator, time_sync_aligner=time_sync_aligner,
        observability_assessor=observability_assessor, window_buffer=window_buffer,
        motion_compensator=motion_compensator, initializer=initializer,
        state_manager=state_manager, global_refiner=global_refiner,
        use_imu_prior=bool(parameters.get("use_imu_prior", False)),
    )


__all__ = (
    "DataTransform", "FeatureExtractor", "FeatureMatching",
    "SelectiveFusion", "RegressionHead", "RCAutoCalib",
    "build_rc_autocalib", "build_diagonal_match_mask",
    "sample_train_perturbation", "calibration_loss", "matching_loss",
    "IMUPreintegrator", "TimeSyncAligner", "ObservabilityAssessor",
    "SlidingWindowBuffer", "DepthEstimator", "RadarProjector",
)
