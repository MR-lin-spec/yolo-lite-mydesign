# -*- coding: utf-8 -*-
"""RC-AutoCalib 二级子模块（可运行实现）
================================================================================
对应论文 arXiv:2505.22427v1，按顶层模块归类：

  DataTransform     : DepthEstimator / RadarProjector / PseudoBEVProjector
  FeatureExtractor  : RadarBackbone / ImgDerivConv / SemanticBackbone / SemanticFuse
  FeatureMatching   : CrossAttention(MCA) / MatchHead / NoiseResistantMatcher
  SelectiveFusion   : CompactDescriptor / RCChannelAttention
  RegressionHead    : ActionLSTM / ParamHead

坐标与形状约定
--------------
* 张量统一通道优先 (B, C, H, W)；点云 (B, N, D)，前 3 维为相机系 (x, y, z)。
* 相机系采用 CV 约定：x 向右、y 向下、z 向前；离地高度 = ground_offset - y。
* 投影图（IFV_R/IBEV_R/IFV_I/IBEV_I）输出**全分辨率**，即 (B,1,H,W) /
  (B,1,Hb,Wb)；四组特征由 FeatureExtractor 统一下采样 8 倍得到
  (B,C,H//8,W//8) / (B,C,Hb//8,Wb//8)。这样 MCA 的 token 数
  m = (H//8)*(W//8)，与论文一致。
* ``bev_K_prime`` 接受 (3,4) 仿射矩阵，行为 [u, v, w]，作用于 (x, z, 1)；
  可用 :func:`make_bev_K_prime` 生成。传入 (3,3) 时自动补零列（无平移项）。
* 依赖冻结预训练深度模型 / LiDAR 真值的地方提供可运行的降级实现，并在
  类 docstring 中标注，便于先跑通形状与反向传播。

本文件通过 ``nn/modules/__init__.py`` 注册，可由 YAML 的 [from, n, module, args]
四元组直接实例化（注册-插入）。
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


# ----------------------------------------------------------------------------
# 通用几何工具
# ----------------------------------------------------------------------------
def rodrigues(rot_vec: torch.Tensor) -> torch.Tensor:
    """旋转向量（轴角，最后一维为 3）→ 旋转矩阵（最后两维 3x3）。

    ``theta≈0`` 时用一阶泰勒 ``I + K + 0.5*K^2`` 兜底，避免 sin(theta)/theta 数值不稳。
    输入形状 (..., 3)，输出形状 (..., 3, 3)。
    """
    theta = rot_vec.norm(dim=-1, keepdim=True)                 # (...,1)
    safe = theta.clamp_min(EPS)
    axis = rot_vec / safe
    kx, ky, kz = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(kx)
    K = torch.stack(
        (
            torch.stack((zero, -kz, ky), dim=-1),
            torch.stack((kz, zero, -kx), dim=-1),
            torch.stack((-ky, kx, zero), dim=-1),
        ),
        dim=-2,
    )                                                           # (...,3,3)
    K2 = K @ K
    eye = torch.eye(3, device=rot_vec.device, dtype=rot_vec.dtype).view(
        *([1] * (K.dim() - 2)), 3, 3
    )
    st, ct = torch.sin(theta).unsqueeze(-1), torch.cos(theta).unsqueeze(-1)
    R_large = eye + st * K + (1 - ct) * K2
    R_small = eye + K + 0.5 * K2
    small = (theta < EPS).unsqueeze(-1)
    return torch.where(small, R_small, R_large)


def to_homogeneous(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """R(...,3,3) + t(...,3) → 齐次变换矩阵 T(...,4,4)。"""
    lead = R.shape[:-2]
    eye = torch.eye(4, device=R.device, dtype=R.dtype).view(*([1] * len(lead)), 4, 4)
    T = eye.expand(*lead, 4, 4).clone()
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    return T


def transform_points(points: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """点云经齐次外参变换：points(B,N,3), T(B,4,4) → (B,N,3)。"""
    R, t = T[:, :3, :3], T[:, :3, 3]
    return points @ R.transpose(1, 2) + t[:, None, :]


def project_points(points: torch.Tensor, K: torch.Tensor,
                   size: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """相机内参投影（Eq.2 的 FV 部分）。

    Args:
        points: (B,N,3) 相机系点云。
        K: (3,3) 或 (B,3,3) 相机内参。
        size: (H,W) 目标 FV 栅格尺寸。
    Returns:
        uv: (B,N,2) 浮点像素坐标；valid: (B,N) bool，z>0 且落在栅格内。
    """
    H, W = size
    Km = K if K.dim() == 3 else K.unsqueeze(0).expand(points.shape[0], -1, -1)
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    px = x * Km[:, None, 0, 0] + y * Km[:, None, 0, 1] + z * Km[:, None, 0, 2]
    py = x * Km[:, None, 1, 0] + y * Km[:, None, 1, 1] + z * Km[:, None, 1, 2]
    uv = torch.stack((px, py), dim=-1) / z.clamp_min(EPS).unsqueeze(-1)
    valid = (
        (z > 0)
        & (uv[..., 0] >= 0) & (uv[..., 0] < W)
        & (uv[..., 1] >= 0) & (uv[..., 1] < H)
    )
    return uv, valid


def make_bev_K_prime(bev_size: Tuple[int, int], resolution: float,
                     origin: Tuple[float, float] = (0.0, 0.0)) -> torch.Tensor:
    """生成 BEV 投影矩阵 K'（3x4 仿射，作用于 (x, z, 1)）。

    u = (x - ox)/res + W/2, v = (z - oz)/res；相机 y 方向不参与 BEV 定位，
    其信息以"离地高度"作为栅格像素值。
    """
    H, W = bev_size
    ox, oz = origin
    return torch.tensor(
        [
            [1.0 / resolution, 0.0, W / 2.0 - ox / resolution],
            [0.0, 1.0 / resolution, -oz / resolution],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )


def project_bev_points(points: torch.Tensor, K_prime: torch.Tensor,
                       size: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """BEV 投影：points(B,N,3) 的 (x,z) 经 K'(3,4) → uv(B,N,2), valid(B,N)。"""
    H, W = size
    Kp = K_prime if K_prime.dim() == 3 else K_prime.unsqueeze(0).expand(points.shape[0], -1, -1)
    if Kp.shape[-1] == 3:
        Kp = torch.cat((Kp, torch.zeros_like(Kp[:, :, :1])), dim=-1)
    x, z = points[..., 0], points[..., 2]
    u = x * Kp[:, None, 0, 0] + z * Kp[:, None, 0, 1] + Kp[:, None, 0, 2]
    v = x * Kp[:, None, 1, 0] + z * Kp[:, None, 1, 1] + Kp[:, None, 1, 2]
    w = x * Kp[:, None, 2, 0] + z * Kp[:, None, 2, 1] + Kp[:, None, 2, 2]
    uv = torch.stack((u, v), dim=-1) / w.clamp_min(EPS).unsqueeze(-1)
    valid = (
        (w > 0)
        & (uv[..., 0] >= 0) & (uv[..., 0] < W)
        & (uv[..., 1] >= 0) & (uv[..., 1] < H)
    )
    return uv, valid


def rasterize_points(uv: torch.Tensor, values: torch.Tensor, valid: torch.Tensor,
                     size: Tuple[int, int], reduce: str = "amin"
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把带值的点栅格化成 (B,1,H,W)。

    多点到同一格时按 ``reduce`` 聚合：FV 取最近深度 'amin'，BEV 取最大高度 'amax'。
    无效点先写哨兵值，不污染任何格子；空格以 0 填充。

    Returns:
        grid: (B,1,H,W) 栅格图；mask: (B,1,H,W) bool 有效格；idx: (B,N) 展平索引。
    """
    H, W = size
    flat = (uv[..., 1].long().clamp(0, H - 1) * W + uv[..., 0].long().clamp(0, W - 1))
    valid = valid.reshape(uv.shape[0], -1)
    safe = flat.reshape(uv.shape[0], -1).masked_fill(~valid, 0)
    init = torch.finfo(values.dtype).max if reduce == "amin" else torch.finfo(values.dtype).min
    v = torch.where(valid, values.reshape(uv.shape[0], -1), torch.full_like(values.reshape(uv.shape[0], -1), init))
    grid = torch.full((uv.shape[0], H * W), init, dtype=values.dtype, device=values.device)
    grid.scatter_reduce_(1, safe, v, reduce=reduce, include_self=True)
    count = torch.zeros_like(grid).scatter_add_(1, safe, valid.to(grid.dtype))
    grid = torch.where(count > 0, grid, torch.zeros_like(grid))
    return grid.view(uv.shape[0], 1, H, W), (count > 0).view(uv.shape[0], 1, H, W), flat


def scale_intrinsics(K: torch.Tensor, src_size: Tuple[int, int],
                     dst_size: Tuple[int, int]) -> torch.Tensor:
    """图像缩放后同步缩放相机内参 K（仅缩放 fx/fy/cx/cy）。"""
    sy = dst_size[0] / src_size[0]
    sx = dst_size[1] / src_size[1]
    K2 = K.clone()
    K2[0] *= sx
    K2[1] *= sy
    return K2


# ----------------------------------------------------------------------------
# A. DataTransform 的子模块
# ----------------------------------------------------------------------------
class DepthEstimator(nn.Module):
    """冻结的相机侧度量深度估计：DepthAnything(相对深度) + ZoeDepth(度量深度)。

    * 传入的 ``depth_anything`` / ``zoedepth`` 会被 ``eval()`` 且冻结参数。
    * 未传入模型时使用可跑通的降级输出：相对深度缺省 → 常数图；度量深度缺省 →
      把相对深度线性映射到 [min_depth, max_depth]。**该降级只为形状/反向自检，
      真实复现必须传入官方冻结权重模型。**
    * forward: image(B,3,H,W) → depth(B,1,H,W)，单位为米，正值。
    """

    def __init__(self, depth_anything: Optional[nn.Module] = None,
                 depth_metric: Optional[nn.Module] = None,
                 detach: bool = True, min_depth: float = 0.1,
                 max_depth: float = 200.0) -> None:
        super().__init__()
        self.rel, self.metric = depth_anything, depth_metric
        for m in (self.rel, self.metric):
            if m is not None:
                m.eval()
                m.requires_grad_(False)
        self.detach = detach
        self.min_depth, self.max_depth = min_depth, max_depth

    @staticmethod
    def _unwrap(x):
        if isinstance(x, dict):
            for k in ("depth", "pred_depth", "metric_depth", "out"):
                if k in x:
                    return x[k]
            return next(iter(x.values()))
        if isinstance(x, (tuple, list)):
            return x[0]
        return x

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        B, _, H, W = image.shape
        with torch.no_grad():
            rel = None
            if self.rel is not None:
                rel = self._unwrap(self.rel(image))
                if rel.ndim == 3:
                    rel = rel.unsqueeze(1)
                rel = F.interpolate(rel.float(), (H, W), mode="bilinear", align_corners=False)
                if self.detach:
                    rel = rel.detach()
            if self.metric is not None:
                try:
                    out = self.metric(image)
                except Exception:
                    out = self.metric(rel, image)
                depth = self._unwrap(out)
                if depth.ndim == 3:
                    depth = depth.unsqueeze(1)
                depth = F.interpolate(depth.float(), (H, W), mode="bilinear", align_corners=False)
            elif rel is not None:
                r = (rel - rel.amin(dim=(2, 3), keepdim=True)) / (
                    rel.amax(dim=(2, 3), keepdim=True) - rel.amin(dim=(2, 3), keepdim=True) + EPS
                )
                depth = self.min_depth + r * (self.max_depth - self.min_depth)
            else:
                depth = torch.full((B, 1, H, W), self.max_depth / 2,
                                   device=image.device, dtype=torch.float32)
        return depth.clamp_min(EPS)


class RadarProjector(nn.Module):
    """雷达点 → FV 深度图（Eq.1/2）+ BEV 高度图。无可学习参数，可微分为索引聚合。

    输入 radar_pc(B,N,>=3) 与 T(B,4,4)：先转相机系，FV 用 cam_K 投影、像素值取
    深度 z（amin）；BEV 用 K'(3,4) 投影、像素值取离地高度 ground_offset-y（amax）。
    越界坐标先 clamp 再 scatter；z<=0 的点丢弃。

    forward 返回 dict：IFV_R / IBEV_R (B,1,·)、mask_FV / mask_BEV (B,1,·) bool、
    idx_FV / idx_BEV (B,N) 展平索引（供构造匹配真值）、radar_cam (B,N,3)。
    """

    def __init__(self, cam_K: torch.Tensor, bev_K_prime: torch.Tensor,
                 fv_size: Tuple[int, int], bev_size: Tuple[int, int],
                 ground_offset: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("cam_K", torch.as_tensor(cam_K, dtype=torch.float32))
        Kp = torch.as_tensor(bev_K_prime, dtype=torch.float32)
        if Kp.shape[-1] == 3:
            Kp = torch.cat((Kp, torch.zeros_like(Kp[:, :1])), dim=-1)
        self.register_buffer("bev_K", Kp)
        self.fv_size, self.bev_size = tuple(fv_size), tuple(bev_size)
        self.ground_offset = float(ground_offset)

    def forward(self, radar_pc: torch.Tensor, T: torch.Tensor) -> Dict[str, torch.Tensor]:
        pc = transform_points(radar_pc[..., :3], T)
        uv_fv, ok_fv = project_points(pc, self.cam_K, self.fv_size)
        IFV_R, mask_fv, idx_fv = rasterize_points(
            uv_fv, pc[..., 2], ok_fv, self.fv_size, reduce="amin"
        )
        uv_bv, ok_bv = project_bev_points(pc, self.bev_K, self.bev_size)
        height = self.ground_offset - pc[..., 1]
        IBEV_R, mask_bev, idx_bev = rasterize_points(
            uv_bv, height, ok_bv, self.bev_size, reduce="amax"
        )
        return {
            "IFV_R": IFV_R, "IBEV_R": IBEV_R,
            "mask_FV": mask_fv, "mask_BEV": mask_bev,
            "valid_FV": ok_fv, "valid_BEV": ok_bv,
            "idx_FV": idx_fv, "idx_BEV": idx_bev, "radar_cam": pc,
        }


class PseudoBEVProjector(nn.Module):
    """度量深度 → 伪点云（Eq.3）→ 伪 BEV 高度图。无可学习参数。

    对深度图按 ``stride`` 采样像素反投影：X=(u-cx)/fx*d, Y=(v-cy)/fy*d, Z=d，
    再乘**同一套 K'** 栅格化，像素值口径与 RadarProjector.BEV 完全一致（离地高度）。
    forward: depth(B,1,H,W) → dict(IBEV_I, mask_BEV, idx_BEV, pseudo_pc)。
    """

    def __init__(self, cam_K: torch.Tensor, bev_K_prime: torch.Tensor,
                 bev_size: Tuple[int, int], stride: int = 4,
                 ground_offset: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("cam_K", torch.as_tensor(cam_K, dtype=torch.float32))
        Kp = torch.as_tensor(bev_K_prime, dtype=torch.float32)
        if Kp.shape[-1] == 3:
            Kp = torch.cat((Kp, torch.zeros_like(Kp[:, :1])), dim=-1)
        self.register_buffer("bev_K", Kp)
        self.bev_size, self.stride = tuple(bev_size), max(1, int(stride))
        self.ground_offset = float(ground_offset)

    def forward(self, depth: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, _, H, W = depth.shape
        dev = depth.device
        us = torch.arange(0, W, self.stride, device=dev)
        vs = torch.arange(0, H, self.stride, device=dev)
        uu, vv = torch.meshgrid(us, vs, indexing="xy")
        d = depth[:, 0, vv, uu].reshape(B, -1)
        fx, fy = self.cam_K[0, 0], self.cam_K[1, 1]
        cx, cy = self.cam_K[0, 2], self.cam_K[1, 2]
        X = ((uu.reshape(-1)[None, :] - cx) / fx.clamp_min(EPS) * d).expand(B, -1)
        Y = ((vv.reshape(-1)[None, :] - cy) / fy.clamp_min(EPS) * d).expand(B, -1)
        pc = torch.stack((X, Y, d), dim=-1)
        ok = d > 0
        uv, valid = project_bev_points(pc, self.bev_K, self.bev_size)
        valid = valid & ok
        height = self.ground_offset - pc[..., 1]
        IBEV_I, mask, idx = rasterize_points(uv, height, valid, self.bev_size, reduce="amax")
        return {"IBEV_I": IBEV_I, "mask_BEV": mask, "idx_BEV": idx, "pseudo_pc": pc}


# ----------------------------------------------------------------------------
# B. FeatureExtractor 的子模块
# ----------------------------------------------------------------------------
class RadarBackbone(nn.Module):
    """雷达专用 ResNet 前 3 stage（从零训练，stem in_ch=1，总下采样 8x，投影到 C）。

    注意：不加载 ImageNet 权重（论文消融显示对雷达支有害）。
    """

    def __init__(self, C: int = 256) -> None:
        super().__init__()
        stem = nn.Sequential(
            nn.Conv2d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(3, 2, 1),
        )
        b1 = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True)
        )
        b2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True)
        )
        self.body = nn.Sequential(stem, b1, b2)
        self.proj = nn.Conv2d(128, C, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.body(x))                       # (B,C,H/8,W/8)


class ImgDerivConv(nn.Module):
    """图像衍生图（度量深度图 / 伪 BEV）专用 2 层卷积，stride 累计 8x，投影到 C。

    论文消融显示该支路语义已足够，加深主干无增益。
    """

    def __init__(self, C: int = 256, in_ch: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, 4, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, C, 3, 2, 1, bias=False), nn.BatchNorm2d(C), nn.ReLU(True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)                                   # (B,C,H/8,W/8)


class SemanticBackbone(nn.Module):
    """ImageNet 预训练 ResNet18 前 3 stage（conv1+layer1+layer2，8x，128ch）→ 1x1 投影到 C。

    离线环境下载失败时自动退回随机初始化卷积，保证可运行；真实复现请预置权重。
    """

    def __init__(self, C: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        ch = 128
        try:
            import torchvision
            weights = "IMAGENET1K_V1" if pretrained else None
            r = torchvision.models.resnet18(weights=weights)
            self.body = nn.Sequential(
                r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2
            )
        except Exception:
            self.body = nn.Sequential(
                nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
                nn.MaxPool2d(3, 2, 1),
                nn.Conv2d(64, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
            )
        self.proj = nn.Conv2d(ch, C, 1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.proj(self.body(rgb))                      # (B,C,H/8,W/8)


class SemanticFuse(nn.Module):
    """把语义特征融进相机 FV 特征 FV_I：默认逐元素相加（残差），分辨率/通道自动对齐。"""

    def __init__(self, mode: str = "add") -> None:
        super().__init__()
        self.mode = mode
        self._proj = None

    def _align(self, F_I: torch.Tensor, F_sem: torch.Tensor) -> torch.Tensor:
        if F_sem.shape[1] != F_I.shape[1]:
            if self._proj is None or self._proj.in_channels != F_sem.shape[1]:
                self._proj = nn.Conv2d(F_sem.shape[1], F_I.shape[1], 1).to(
                    device=F_sem.device, dtype=F_sem.dtype
                )
            F_sem = self._proj(F_sem)
        if F_sem.shape[-2:] != F_I.shape[-2:]:
            F_sem = F.interpolate(F_sem, size=F_I.shape[-2:], mode="bilinear", align_corners=False)
        return F_sem

    def forward(self, F_I: torch.Tensor, F_sem: torch.Tensor) -> torch.Tensor:
        F_sem = self._align(F_I, F_sem)
        if self.mode == "add":
            return F_I + F_sem
        if self.mode == "cat":
            return torch.cat((F_I, F_sem), dim=1)
        raise ValueError(f"unknown SemanticFuse mode: {self.mode}")


# ----------------------------------------------------------------------------
# C. FeatureMatching 的子模块
# ----------------------------------------------------------------------------
class CrossAttention(nn.Module):
    """MCA 多模态交叉注意力 + Θ 精炼 + 残差卷积聚合（Eq.5-8）。

    forward(F_r, F_i)：两侧特征先对齐到同一 token 网格（可用 ``max_tokens`` 自适应
    池化压缩 m×m 注意力矩阵以省显存），分数 a = K_I^T·K_R，双向 softmax 加权，
    Θ 精炼 = concat→FFN(LayerNorm→Linear→GELU→Linear)→残差加回，
    再经"1层conv + 2层conv"残差聚合与 MLP 得视图统一特征 (B,C)。

    Returns: dict(F_view(B,C), Fhat_r(B,m,C), Fhat_i(B,m,C), token_hw)。
    """

    def __init__(self, C: int, d_k: int = 64, mlp_hidden: int = 256,
                 max_tokens: int = 0) -> None:
        super().__init__()
        self.C, self.max_tokens = C, max_tokens
        self.to_k = nn.ModuleDict({"r": nn.Linear(C, d_k), "i": nn.Linear(C, d_k)})
        self.to_v = nn.ModuleDict({"r": nn.Linear(C, C), "i": nn.Linear(C, C)})

        def theta():
            return nn.Sequential(
                nn.LayerNorm(2 * C), nn.Linear(2 * C, C), nn.GELU(), nn.Linear(C, C)
            )

        self.theta_r, self.theta_i = theta(), theta()
        self.agg_one = nn.Conv2d(2 * C, C, 1)
        self.agg_two = nn.Sequential(nn.Conv2d(2 * C, C, 3, 1, 1), nn.Conv2d(C, C, 3, 1, 1))
        self.act = nn.LeakyReLU(0.2, True)
        self.mlp = nn.Sequential(
            nn.Flatten(2), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(C, mlp_hidden), nn.LeakyReLU(0.2, True), nn.Linear(mlp_hidden, C),
        )

    def forward(self, F_r: torch.Tensor, F_i: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, C = F_r.shape[:2]
        h, w = min(F_r.shape[-2], F_i.shape[-2]), min(F_r.shape[-1], F_i.shape[-1])
        if self.max_tokens and h * w > self.max_tokens:
            scale = (self.max_tokens / (h * w)) ** 0.5
            h, w = max(1, int(h * scale)), max(1, int(w * scale))

        def to_tokens(x):
            if x.shape[-2:] != (h, w):
                x = F.interpolate(x, (h, w), mode="bilinear", align_corners=False)
            return x.flatten(2).transpose(1, 2)

        sr, si = to_tokens(F_r), to_tokens(F_i)
        kr, ki = self.to_k["r"](sr), self.to_k["i"](si)
        vr, vi = self.to_v["r"](sr), self.to_v["i"](si)
        a = ki @ kr.transpose(1, 2)                            # (B,m,m) Eq.7
        m_r_from_i = torch.softmax(a.transpose(1, 2), -1) @ vi
        m_i_from_r = torch.softmax(a, -1) @ vr                 # Eq.6
        O_r = self.theta_r(torch.cat((sr, m_r_from_i), -1))
        O_i = self.theta_i(torch.cat((si, m_i_from_r), -1))
        Fhat_r, Fhat_i = sr + O_r, si + O_i                    # Eq.5 残差
        gr = Fhat_r.transpose(1, 2).reshape(B, C, h, w)
        gi = Fhat_i.transpose(1, 2).reshape(B, C, h, w)
        cat = torch.cat((gr, gi), 1)
        feat = self.act(self.agg_one(cat) + self.agg_two(cat))  # Eq.8
        F_view = self.mlp(feat)                                 # (B,C)
        return {"F_view": F_view, "Fhat_r": Fhat_r, "Fhat_i": Fhat_i,
                "token_hw": (h, w)}


class MatchHead(nn.Module):
    """LightGlue 式显式匹配监督头（Eq.9-11）。

    描述子 L2 归一 → S = d_r·d_i^T；可匹配性 σ=Sigmoid(Linear)；
    分配矩阵 P = σ_r^T ⊙ σ_i ⊙ softmax(S, -1) ⊙ softmax(S, -2)^T（双向归一）。
    Returns: dict(P(B,m,m), sigma_r(B,m,1), sigma_i(B,m,1), S(B,m,m))。
    """

    def __init__(self, C: int, d: int = 128) -> None:
        super().__init__()
        self.proj = nn.ModuleDict({"r": nn.Linear(C, d), "i": nn.Linear(C, d)})
        self.match = nn.ModuleDict({"r": nn.Linear(C, 1), "i": nn.Linear(C, 1)})

    def forward(self, Fhat_r: torch.Tensor, Fhat_i: torch.Tensor) -> Dict[str, torch.Tensor]:
        dr = F.normalize(self.proj["r"](Fhat_r), dim=-1)
        di = F.normalize(self.proj["i"](Fhat_i), dim=-1)
        S = dr @ di.transpose(1, 2)                            # Eq.10
        sig_r = torch.sigmoid(self.match["r"](Fhat_r))         # Eq.11
        sig_i = torch.sigmoid(self.match["i"](Fhat_i))
        P = (
            sig_r.transpose(1, 2) * sig_i
            * torch.softmax(S, -1)
            * torch.softmax(S, -2).transpose(1, 2)
        )                                                      # Eq.9
        return {"P": P, "sigma_r": sig_r, "sigma_i": sig_i, "S": S}


class NoiseResistantMatcher(nn.Module):
    """仅 FV 套：LiDAR 自适应 3D 包围盒剔除高程噪声点，构造可靠真值（Eq.12-14）。

    h_B=2(δ+Δs), w_B=|Δx|+2Δs, d_B=|Δz|+2Δs，其中
    Δx=R·sinθ(1−cosφ), Δz=R·cosθ(1−cosφ)，盒心偏移 (Δx/2,0,Δz/2)；
    θ 为仰角、φ 为方位角。盒内 LiDAR 点数 > tau 判可靠。无可学习参数，
    仅训练期需要 LiDAR；推理时传 lidar_cam=None 直接返回全 True。
    为避免 O(N_r*N_l) 显存峰值，按 chunk 分块统计。
    """

    def __init__(self, tau: int = 3, delta: float = 0.5, ds: float = 0.1,
                 phi: float = 0.1, chunk: int = 256) -> None:
        super().__init__()
        self.tau, self.delta, self.ds, self.phi = tau, delta, ds, phi
        self.chunk = chunk

    def forward(self, radar_cam: torch.Tensor, lidar_cam: Optional[torch.Tensor] = None
                ) -> torch.Tensor:
        N = radar_cam.shape[0]
        if lidar_cam is None or lidar_cam.shape[0] == 0:
            return torch.ones(N, dtype=torch.bool, device=radar_cam.device)
        R = radar_cam.norm(dim=-1).clamp_min(EPS)
        theta = torch.asin((radar_cam[:, 1] / R).clamp(-1.0, 1.0))
        phi = torch.atan2(radar_cam[:, 0], radar_cam[:, 2])
        phi = torch.where(phi.abs() < EPS, torch.full_like(phi, EPS), phi)
        dx = R * torch.sin(theta) * (1 - torch.cos(phi))
        dz = R * torch.cos(theta) * (1 - torch.cos(phi))
        hB = torch.full_like(R, 2 * (self.delta + self.ds))
        wB = dx.abs() + 2 * self.ds
        dB = dz.abs() + 2 * self.ds
        center = radar_cam + torch.stack((dx / 2, torch.zeros_like(dx), dz / 2), dim=-1)
        half = torch.stack((wB / 2, hB / 2, dB / 2), dim=-1)
        counts = []
        for start in range(0, N, self.chunk):
            diff = lidar_cam[None, :, :] - center[start:start + self.chunk, None, :]
            inside = (diff.abs() <= half[start:start + self.chunk, None, :]).all(-1).sum(1)
            counts.append(inside)
        return torch.cat(counts, dim=0) > self.tau


# ----------------------------------------------------------------------------
# D. SelectiveFusion 的子模块
# ----------------------------------------------------------------------------
class CompactDescriptor(nn.Module):
    """紧凑描述子 Eq.15：z = LeakyReLU(BN(Linear(F_BEV + F_FV)))，输出 (B,C//r)。"""

    def __init__(self, C: int, r: int = 4) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(C, max(1, C // r)), nn.BatchNorm1d(max(1, C // r)), nn.LeakyReLU(0.2, True)
        )

    def forward(self, F_BEV: torch.Tensor, F_FV: torch.Tensor) -> torch.Tensor:
        return self.body(F_BEV + F_FV)


class RCChannelAttention(nn.Module):
    """SKNet 式双路通道注意力：由 z 分别生成 FV/BEV 权重并加权求和 → F_select(B,C)。"""

    def __init__(self, C: int, r: int = 4) -> None:
        super().__init__()
        zc = max(1, C // r)
        self.att_fv = nn.Sequential(nn.Linear(zc, C), nn.Sigmoid())
        self.att_bev = nn.Sequential(nn.Linear(zc, C), nn.Sigmoid())

    def forward(self, z: torch.Tensor, F_BEV: torch.Tensor,
                F_FV: torch.Tensor) -> torch.Tensor:
        return self.att_bev(z) * F_BEV + self.att_fv(z) * F_FV


# ----------------------------------------------------------------------------
# E. RegressionHead 的子模块
# ----------------------------------------------------------------------------
class ActionLSTM(nn.Module):
    """自回归动作解码：以融合特征初始化 (h0,c0)，逐步输出隐状态。

    ``forward(F_select, hidden=None)`` 走**一步**：hidden=None 时喂入可学习 start token，
    否则以上一步的 h 作为输入（真正的自回归）。``forward_sequence`` 一次展开 N 步。
    Returns: (out(B,hidden), (h(B,hidden), c(B,hidden))) 或序列版本。
    """

    def __init__(self, C: int, hidden: int = 256, N: int = 3) -> None:
        super().__init__()
        self.hidden, self.N = hidden, N
        self.h0 = nn.Linear(C, hidden)
        self.c0 = nn.Linear(C, hidden)
        self.start = nn.Parameter(torch.zeros(1, 1, hidden))
        self.lstm = nn.LSTM(hidden, hidden, 1, batch_first=True)

    def forward(self, F_select: torch.Tensor,
                hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B = F_select.shape[0]
        if hidden is None:
            h = self.h0(F_select).unsqueeze(0)
            c = self.c0(F_select).unsqueeze(0)
            inp = self.start.expand(B, 1, -1)
        else:
            h, c = hidden
            inp = h[-1].unsqueeze(1)
        out, (h, c) = self.lstm(inp, (h, c))
        return out[:, -1, :], (h, c)

    def forward_sequence(self, F_select: torch.Tensor,
                         steps: Optional[int] = None) -> torch.Tensor:
        steps = steps or self.N
        outs, hidden = [], None
        for _ in range(steps):
            out, hidden = self.forward(F_select, hidden)
            outs.append(out)
        return torch.stack(outs, dim=1)                        # (B,steps,hidden)


class ParamHead(nn.Module):
    """隐状态 → 本步增量外参，可选 IMU 先验的 add/gate/concat 融合。"""

    def __init__(self, hidden: int = 256, rot_scale: float = 0.1,
                 imu_prior_dim: int = 6, imu_prior_fuse: str = "gate",
                 obs_gate: bool = True) -> None:
        super().__init__()
        if imu_prior_fuse not in ("add", "gate", "concat"):
            raise ValueError("imu_prior_fuse must be add, gate or concat")
        self.rot = nn.Linear(hidden, 3)
        self.trans = nn.Linear(hidden, 3)
        self.rot_scale = rot_scale
        self.imu_prior_fuse = imu_prior_fuse
        self.obs_gate = bool(obs_gate)
        if imu_prior_fuse == "concat":
            self.prior_rot = nn.Linear(max(1, int(imu_prior_dim)), 3)
            self.prior_trans = nn.Linear(max(1, int(imu_prior_dim)), 3)

    def forward(self, feat: torch.Tensor, imu_prior: Optional[torch.Tensor] = None,
                obs_score: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        base_rot = self.rot(feat)
        base_trans = self.trans(feat)
        T_inc_raw = to_homogeneous(rodrigues(base_rot * self.rot_scale), base_trans)
        rot_vec, trans = base_rot, base_trans
        gate = None
        if imu_prior is not None and self.imu_prior_fuse != "concat":
            gate = (torch.ones_like(imu_prior) if self.imu_prior_fuse == "add"
                    else torch.sigmoid(1.0 - imu_prior.abs()))
        if imu_prior is not None and self.obs_gate and obs_score is not None:
            score = obs_score.reshape(-1, 1).clamp(0.0, 1.0)
            if gate is None:
                gate = torch.ones_like(imu_prior)
            gate = gate * score
        if imu_prior is not None:
            if self.imu_prior_fuse == "concat":
                prior_rot = self.prior_rot(imu_prior)
                prior_trans = self.prior_trans(imu_prior)
                if gate is not None:
                    prior_rot = prior_rot * gate[:, :3]
                    prior_trans = prior_trans * gate[:, 3:]
                rot_vec = rot_vec + prior_rot
                trans = trans + prior_trans
            else:
                rot_vec = rot_vec + gate[:, :3] * imu_prior[:, :3]
                trans = trans + gate[:, 3:] * imu_prior[:, 3:]
        rot_vec = rot_vec * self.rot_scale
        T_inc = to_homogeneous(rodrigues(rot_vec), trans)
        result = {"T_inc": T_inc, "rot_vec": rot_vec, "trans": trans,
                  "T_inc_raw": T_inc_raw}
        if gate is not None:
            result["gate_value"] = gate
        return result


__all__ = (
    "rodrigues", "to_homogeneous", "transform_points", "project_points",
    "project_bev_points", "rasterize_points", "scale_intrinsics", "make_bev_K_prime",
    "DepthEstimator", "RadarProjector", "PseudoBEVProjector",
    "RadarBackbone", "ImgDerivConv", "SemanticBackbone", "SemanticFuse",
    "CrossAttention", "MatchHead", "NoiseResistantMatcher",
    "CompactDescriptor", "RCChannelAttention", "ActionLSTM", "ParamHead",
)
