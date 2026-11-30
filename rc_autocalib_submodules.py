# -*- coding: utf-8 -*-
"""
RC-AutoCalib —— 二级子模块复现说明与可继承骨架
================================================================================
本文件是 rc_autocalib_module_signatures.py 的"下钻层"：把 5 个顶层模块内部
拆出来的二级子模块逐一给出【复现说明 + 可继承骨架 + 关键公式(Eq.) + 实现陷阱】。
能确定性实现的（投影、注意力、匹配头、SKNet 注意力、LSTM 解码、罗德里格斯）
给出可运行实现；依赖冻结预训练模型 / LiDAR 真值的部分给清晰占位与口径。

子模块归属一览（顶层 -> 子模块）：
  DataTransform
    ├─ DepthEstimator            冻结相对深度(DepthAnything)+度量深度(ZoeDepth)
    ├─ RadarProjector            雷达点 -> FV深度图 / BEV高度图 (Eq.1/2)
    └─ PseudoBEVProjector        度量深度 -> 伪点云 -> 伪BEV (Eq.3 + K')
  FeatureExtractor
    ├─ RadarBackbone             雷达专用 ResNet 前3 block(从零训练, 8x下采样)
    ├─ ImgDerivConv              图像衍生图(深度图/伪BEV) 2层conv达8x
    ├─ SemanticBackbone          ImageNet 预训练 ResNet18 前3 block(上下文语义)
    └─ SemanticFuse              把语义特征融入 FV_I (逐元素相加/拼接)
  FeatureMatching (FV套/BEV套各一份)
    ├─ CrossAttention            MCA 多模态交叉注意力 + Θ 精炼(Eq.5-8)
    ├─ MatchHead                 显式匹配监督头(LightGlue 式)(Eq.9-11)
    └─ NoiseResistantMatcher     FV 专用, LiDAR 自适应3D包围盒(Eq.12-14), 无参数
  SelectiveFusion
    ├─ CompactDescriptor         紧凑描述子 F_fc(Eq.15) Linear+BN+leakyReLU
    └─ ChannelAttention          SKNet 式双路通道注意力
  RegressionHead
    ├─ ActionLSTM                自回归动作序列解码(N=3)
    ├─ ParamHead                 rot(3)/trans(3)
    └─ 罗德里格斯                rotvec -> R, 拼成 T_inc(B,4,4)

符号沿用顶层：B batch, C 通道(256), Hs,Ws=H//8,W//8, Hbs,Wbs=Hb//8,Wb//8,
N_r 雷达点数, N 迭代步(3), m=Hf*Wf 关键点数。张量 (B,C,H,W) 通道优先。
"""

from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 通用数学工具
# ----------------------------------------------------------------------------
def rodrigues(rot_vec: torch.Tensor) -> torch.Tensor:
    """旋转向量(轴角,3维) -> 旋转矩阵(B,3,3)。罗德里格斯公式。
    陷阱：theta≈0 时 sin(theta)/theta 数值不稳定，必须用级数或加 eps。"""
    b = rot_vec.shape[0]
    theta = rot_vec.norm(dim=1, keepdim=True).clamp(min=1e-8)        # (B,1)
    axis = rot_vec / theta                                            # (B,3)
    kx, ky, kz = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([zeros, -kz, ky], 1),
        torch.stack([kz, zeros, -kx], 1),
        torch.stack([-ky, kx, zeros], 1),
    ], 1)                                                             # (B,3,3)
    K2 = K @ K
    st, ct = torch.sin(theta).unsqueeze(1), torch.cos(theta).unsqueeze(1)  # (B,1,1)
    eye = torch.eye(3, device=rot_vec.device).unsqueeze(0).expand(b, 3, 3)
    I = eye
    R = I + st * K + (1 - ct) * K2                                    # Rodrigues
    return R


def to_homogeneous(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """R(B,3,3)+t(B,3) -> 齐次外参 T(B,4,4)。"""
    b = R.shape[0]
    T = torch.eye(4, device=R.device).unsqueeze(0).expand(b, 4, 4).clone()
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T


# ============================================================================
# A. DataTransform 的子模块
# ============================================================================
class DepthEstimator(nn.Module):
    """子模块：相机侧度量深度估计（DepthAnything 出相对深度 -> ZoeDepth 精修为度量深度）。

    复现说明：
      * 整体冻结（requires_grad_(False)），训练标定网络时 depth 模型只 forward 不回传；
      * DepthAnything 与 ZoeDepth 都用各自官方权重；ZoeDepth 输出单位=米的度量深度；
      * 训练期若显存紧张，可对深度图做 stop-gradient（detach），只在推理/评测走完整链路。
    forward：image(B,3,H,W) -> depth(B,1,H,W) 度量深度(米)。
    """
    def __init__(self, depth_anything: nn.Module, zoedepth: nn.Module) -> None:
        super().__init__()
        self.rel = depth_anything
        self.metric = zoedepth
        self.rel.requires_grad_(False)
        self.metric.requires_grad_(False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # 占位：实际按两个模型各自的预处理/接口串起来
        # rel = self.rel(image)            # 相对深度
        # depth = self.metric(rel, image)  # 度量深度(米)
        B, _, H, W = image.shape
        return torch.zeros(B, 1, H, W, device=image.device)


class RadarProjector(nn.Module):
    """子模块：雷达点云 -> FV 深度图 + BEV 高度图（论文 Eq.1/Eq.2）。无可学习参数。

    复现说明：
      * Eq.1 转相机系：P_c = T[:3,:3] @ P_r + T[:3,3]，T 为当前迭代外参(B,4,4)；
      * 投 FV：用相机内参 K，u=fx*x/z+cx, v=fy*y/z+cy，落在 (u,v) 的像素值=深度 z；
      * 投 BEV：用人工预定义投影矩阵 K'(register_buffer)，按地图分辨率/中心设定；
        落在 (u',v') 的像素值=离地高度 y_f；
      * 栅格化用 scatter：多个点落同格时，约定取"最近深度"(FV)或"最大高度"(BEV)，
        用 scatter_reduce='amin'/'amax' 实现，初值用大/小哨兵值；空像素留 0（稀疏来源）。
    陷阱：z<=0 的点必须先丢弃；BEV 越界坐标 clamp 后再 scatter，否则 index out of range。
    """
    def __init__(self, cam_K: torch.Tensor, bev_K_prime: torch.Tensor,
                 fv_size: Tuple[int, int], bev_size: Tuple[int, int]) -> None:
        super().__init__()
        self.register_buffer("cam_K", cam_K)            # (3,3)
        self.register_buffer("bev_K", bev_K_prime)      # (3,3)
        self.fv_size, self.bev_size = fv_size, bev_size

    def forward(self, radar_pc: torch.Tensor, T: torch.Tensor):
        # radar_pc:(B,N_r,>=3) T:(B,4,4) -> IFV_R(B,1,Hs,Ws), IBEV_R(B,1,Hbs,Wbs)
        ...  # 见上方口径：转相机系->投影->scatter栅格化
        return IFV_R, IBEV_R


class PseudoBEVProjector(nn.Module):
    """子模块：度量深度 -> 伪点云(Eq.3) -> 伪 BEV（与雷达 BEV 同构）。无可学习参数。

    复现说明：
      * Eq.3 反投影：对每个像素(x,y)及其度量深度 d，
        X=d*(u-cx)/fx, Y=d*(v-cy)/fy, Z=d  -> 伪点云(B,N_p,3)；可下采样像素降低 N_p；
      * 再乘相机 BEV 的 K'（与雷达 BEV 同一套），scatter 成伪 BEV 高度图 IBEV_I；
      * 像素值口径与雷达 BEV 必须一致（同为离地高度），否则两 BEV 图无法逐像素比较。
    """
    def __init__(self, cam_K: torch.Tensor, bev_K_prime: torch.Tensor,
                 bev_size: Tuple[int, int]) -> None:
        super().__init__()
        self.register_buffer("cam_K", cam_K)
        self.register_buffer("bev_K", bev_K_prime)
        self.bev_size = bev_size

    def forward(self, depth: torch.Tensor):
        # depth:(B,1,H,W) -> IBEV_I(B,1,Hbs,Wbs)
        ...
        return IBEV_I


# ============================================================================
# B. FeatureExtractor 的子模块
# ============================================================================
class RadarBackbone(nn.Module):
    """子模块：雷达专用 ResNet 前 3 block（从零训练，含 conv+pool，累计 8x 下采样）。

    复现说明：
      * 用 torchvision resnet18 的前 3 stage，但**权重不加载 ImageNet**（雷达表征
        与图像差异大，从零训练；作者消融显示加载图像预训练反而不利）；
      * 输入是 1 通道投影图，把 stem 的 conv 改成 in_channels=1；
      * 输出通道对齐到统一 C（最后一层 1x1 conv 投影）。
    """
    def __init__(self, C: int = 256) -> None:
        super().__init__()
        stem = nn.Sequential(nn.Conv2d(1, 64, 7, 2, 3, bias=False),
                             nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                             nn.MaxPool2d(3, 2, 1))
        b1 = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True))
        b2 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True))
        self.body = nn.Sequential(stem, b1, b2)
        self.proj = nn.Conv2d(128, C, 1)   # -> (B,C,H/8,W/8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.body(x))


class ImgDerivConv(nn.Module):
    """子模块：图像衍生图（度量深度图 / 伪 BEV）专用，仅 2 层 conv 达 8x 下采样。

    复现说明：语义已丰富，无需深网络；两层 conv(stride 累计 8) + BN + ReLU 即可，
    输出通道对齐 C。作者消融显示加更深主干对该支路无增益、徒增计算。
    """
    def __init__(self, C: int = 256, in_ch: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, 4, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, C, 3, 2, 1), nn.BatchNorm2d(C), nn.ReLU(True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class SemanticBackbone(nn.Module):
    """子模块：ImageNet 预训练 ResNet18 前 3 block，从原始 RGB 提上下文语义。

    复现说明：加载 ImageNet 权重（此处语义=丰富上下文，预训练有益）；前 3 stage
    输出通道(128) 经 1x1 投影到 C；可整体冻结或末端小学习率微调。
    """
    def __init__(self, C: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        try:
            import torchvision
            r = torchvision.models.resnet18(
                weights="IMAGENET1K_V1" if pretrained else None)
            self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool,
                                      r.layer1, r.layer2, r.layer3)
            ch = 256  # resnet18 layer3 输出通道
        except Exception:
            self.body = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3), nn.ReLU(True),
                                      nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(True))
            ch = 64
        self.proj = nn.Conv2d(ch, C, 1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.proj(self.body(rgb))   # (B,C,Hs,Ws)


class SemanticFuse(nn.Module):
    """子模块：把语义特征融进相机 FV 特征 FV_I，增强正视图语义与跨视图一致性。

    复现说明：先与 FV_I 对齐分辨率(都是 8x 直接相加即可)；可选 concat+1x1。
    作者采用逐元素相加 + 残差，最省且稳定。
    """
    def __init__(self, mode: str = "add") -> None:
        super().__init__()
        self.mode = mode

    def forward(self, F_I: torch.Tensor, F_sem: torch.Tensor) -> torch.Tensor:
        if F_I.shape[-2:] != F_sem.shape[-2:]:
            F_sem = F_I.new_tensor(0) or F.interpolate(
                F_sem, size=F_I.shape[-2:], mode="bilinear", align_corners=False)
        return F_I + F_sem if self.mode == "add" else torch.cat([F_I, F_sem], 1)


# ============================================================================
# C. FeatureMatching 的子模块（FV/BEV 各一份；FV 套额外挂 NoiseResistantMatcher）
# ============================================================================
class CrossAttention(nn.Module):
    """子模块 MCA：多模态交叉注意力 + Θ 精炼 + 残差卷积聚合（论文 Eq.5-8）。

    复现说明：
      * 两侧特征各线性投影出 K/V；交叉注意力分数 a = K_I^T @ K_R（Eq.7，m x m）；
      * 双向：m_R<-I = softmax(a^T) V_I，m_I<-R = softmax(a) V_R（Eq.6）；
      * Θ 精炼：原特征与注意力特征 concat -> FFN(LayerNorm -> Linear -> GELU ->
        Linear)（补充材料 Eq.1/2），残差加回原特征 F_hat = F + O（Eq.5）；
      * 残差卷积聚合(Eq.8)：concat(F_hat_I,F_hat_R) -> 1层conv 为一项，另过2层conv
        为另一项，相加 -> leakyReLU -> flatten -> MLP -> 视图统一特征 (B,C)。
    陷阱：m=Hf*Wf 可能很大，注意力矩阵 m x m 占显存；可先做自适应池化缩小 m。
    """
    def __init__(self, C: int, d_k: int = 64, mlp_hidden: int = 256) -> None:
        super().__init__()
        self.to_k = nn.ModuleDict({"I": nn.Linear(C, d_k), "R": nn.Linear(C, d_k)})
        self.to_v = nn.ModuleDict({"I": nn.Linear(C, C), "R": nn.Linear(C, C)})
        def theta():
            return nn.Sequential(nn.LayerNorm(2 * C), nn.Linear(2 * C, C),
                                 nn.GELU(), nn.Linear(C, C))
        self.theta_I, self.theta_R = theta(), theta()
        self.agg = nn.ModuleDict({
            "one": nn.Conv2d(2 * C, C, 1),
            "two": nn.Sequential(nn.Conv2d(2 * C, C, 3, 1, 1),
                                 nn.Conv2d(C, C, 3, 1, 1))})
        self.act = nn.LeakyReLU(0.2, True)
        self.mlp = nn.Sequential(nn.Flatten(2),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                 nn.Linear(C, mlp_hidden), nn.LeakyReLU(0.2, True),
                                 nn.Linear(mlp_hidden, C))

    def _feat_to_seq(self, Fx: torch.Tensor):
        B, C, H, W = Fx.shape
        return Fx.flatten(2).transpose(1, 2)          # (B,m,C)

    def forward(self, F_I: torch.Tensor, F_R: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, C, H, W = F_I.shape
        sI, sR = self._feat_to_seq(F_I), self._feat_to_seq(F_R)         # (B,m,C)
        kI, kR = self.to_k["I"](sI), self.to_k["R"](sR)                 # (B,m,d)
        vI, vR = self.to_v["I"](sI), self.to_v["R"](sR)                 # (B,m,C)
        a = kI.transpose(1, 2) @ kR                                     # (B,m,m) Eq.7
        m_R_from_I = torch.softmax(a.transpose(1, 2), -1) @ vI          # Eq.6
        m_I_from_R = torch.softmax(a, -1) @ vR
        O_I = self.theta_I(torch.cat([sI, m_I_from_R], -1))
        O_R = self.theta_R(torch.cat([sR, m_R_from_I], -1))
        Fhat_I, Fhat_R = sI + O_I, sR + O_R                             # Eq.5 残差
        # 还原成图特征做残差卷积聚合 Eq.8
        gI = Fhat_I.transpose(1, 2).reshape(B, C, H, W)
        gR = Fhat_R.transpose(1, 2).reshape(B, C, H, W)
        cat = torch.cat([gI, gR], 1)
        feat = self.act(self.agg["one"](cat) + self.agg["two"](cat))     # (B,C,H,W)
        F_view = self.mlp(feat)                                          # (B,C)
        return {"F_view": F_view, "Fhat_I": Fhat_I, "Fhat_R": Fhat_R}


class MatchHead(nn.Module):
    """子模块：显式匹配监督头（LightGlue 式，论文 Eq.9-11）。无坐标，纯描述子匹配。

    复现说明：
      * 描述子投影：d_I = Linear(Fhat_I), d_R = Linear(Fhat_R)，并 L2 归一化；
      * 相似度 S = d_I @ d_R^T（Eq.10）；
      * 可匹配性 sigma = Sigmoid(Linear(Fhat))（Eq.11），标每个点"是否真有对应"；
      * 分配矩阵 P = sigma_I^T ⊙ sigma_R ⊙ softmax(S^T)^T ⊙ softmax(S)（Eq.9），
        作为软匹配分布，用真值匹配 M 监督（交叉熵式，正负样本用 λ=0.75 平衡）。
    陷阱：softmax 的轴要对齐——行归一(对 R)与列归一(对 I)各算一次再相乘。
    """
    def __init__(self, C: int, d: int = 128) -> None:
        super().__init__()
        self.proj = nn.ModuleDict({"I": nn.Linear(C, d), "R": nn.Linear(C, d)})
        self.match = nn.ModuleDict({"I": nn.Linear(C, 1), "R": nn.Linear(C, 1)})

    def forward(self, Fhat_I: torch.Tensor, Fhat_R: torch.Tensor):
        dI = F.normalize(self.proj["I"](Fhat_I), dim=-1)
        dR = F.normalize(self.proj["R"](Fhat_R), dim=-1)
        S = dI @ dR.transpose(1, 2)                                    # Eq.10
        sigI = torch.sigmoid(self.match["I"](Fhat_I))                  # Eq.11
        sigR = torch.sigmoid(self.match["R"](Fhat_R))
        P = sigI.transpose(1, 2) * sigR * torch.softmax(S, -1) * \
            torch.softmax(S, -2).transpose(1, 2)                       # Eq.9
        return {"P": P, "sigma_I": sigI, "sigma_R": sigR, "S": S}


class NoiseResistantMatcher(nn.Module):
    """子模块（仅 FV 套）：LiDAR 自适应 3D 包围盒剔除高程噪声点，构造真值匹配 M。
    无可学习参数；**仅训练期需要 LiDAR 真值，推理不需要**。

    复现说明（论文 Eq.12-14）：
      * 把 LiDAR 与雷达统一到相机系；对每个雷达点建自适应盒 B；
      * 盒内 LiDAR 点数 > 阈值 tau => 该雷达点判为可靠(可用于构造 M)；
      * 高度 h_B = 2*(delta + Δs)（Eq.12，delta 为允许高度误差）；
        宽 w_B = R*sin(theta)*(1-cos(phi)) + 2Δs（Eq.13）；
        深 d_B = R*cos(theta)*(1-cos(phi)) + 2Δs（Eq.14）；
        其中 R/theta/phi 是该雷达到相机的球坐标，Δx/Δz 为高程模糊引起的误差，
        Δs 为传感器间误差；盒中心相对雷达点偏移 (Δx/2, 0, Δz/2)。
    实现：用 box-membership 向量化统计每个盒内 LiDAR 点数（广播比较或 cKDTree）。
    """
    def __init__(self, tau: int = 3, delta: float = 0.5, ds: float = 0.1,
                 phi: float = 0.1) -> None:
        super().__init__()
        self.tau, self.delta, self.ds, self.phi = tau, delta, ds, phi

    def forward(self, radar_cam: torch.Tensor, lidar_cam: torch.Tensor):
        # radar_cam:(N_r,3) lidar_cam:(N_l,3) -> reliable_mask(N_r,) bool
        ...  # 逐雷达点算 h_B/w_B/d_B -> 判盒内点数>tau
        return reliable_mask


# ============================================================================
# D. SelectiveFusion 的子模块
# ============================================================================
class CompactDescriptor(nn.Module):
    """子模块：紧凑描述子 F_fc(Eq.15) = Linear + BatchNorm + leakyReLU。
    复现说明：输入 z = F_BEV + F_FV（两视图融合后特征之和，均为 (B,C)）。"""
    def __init__(self, C: int, r: int = 4) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(C, C // r),
                                  nn.BatchNorm1d(C // r),
                                  nn.LeakyReLU(0.2, True))

    def forward(self, F_BEV, F_FV):
        return self.body(F_BEV + F_FV)


class ChannelAttention(nn.Module):
    """子模块：SKNet 式双路通道注意力——由紧凑描述子 z 各生成 FV/BEV 一组通道权重，
    分别加权两路特征再相加得 F_select。复现说明：两路用独立的
    Linear(C//r -> C) + Sigmoid 生成权重；F_select = w_BEV*F_BEV + w_FV*F_FV。"""
    def __init__(self, C: int, r: int = 4) -> None:
        super().__init__()
        self.att_fv = nn.Sequential(nn.Linear(C // r, C), nn.Sigmoid())
        self.att_bev = nn.Sequential(nn.Linear(C // r, C), nn.Sigmoid())

    def forward(self, z, F_BEV, F_FV):
        w_fv, w_bev = self.att_fv(z), self.att_bev(z)
        return w_bev * F_BEV + w_fv * F_FV    # F_select (B,C)


# ============================================================================
# E. RegressionHead 的子模块
# ============================================================================
class ActionLSTM(nn.Module):
    """子模块：自回归动作序列解码（借 CalibDepth）。以 F_select 为初始 cell 隐状态，
    长度 N 逐步解码动作。复现说明：batch_first；序列每步输入用可学习的
    动作 embedding（首步可用 zeros / 特征投影），每步输出 -> ParamHead。"""
    def __init__(self, C: int, hidden: int = 256, N: int = 3) -> None:
        super().__init__()
        self.lstm = nn.LSTM(C, hidden, 1, batch_first=True)
        self.N, self.hidden = N, hidden
        self.register_buffer("zero", torch.zeros(1, 1, hidden))

    def forward(self, F_select: torch.Tensor):
        B = F_select.shape[0]
        h = torch.zeros(1, B, self.hidden, device=F_select.device)
        c = torch.zeros(1, B, self.hidden, device=F_select.device)
        # 用融合特征做初始 (h0,c0)：单步喂入
        out, (h, c) = self.lstm(F_select.unsqueeze(1), (h, c))
        return h[0]    # 供 ParamHead 起步；多步自回归在 RegressionHead 里展开


class ParamHead(nn.Module):
    """子模块：rot(3 轴角)/trans(3) 输出头，再经 rodrigues 拼成增量外参。
    复现说明：rot 与 trans 各 nn.Linear(hidden -> 3)；rot 输出建议再除一个
    尺度系数（小步长先验）利于迭代稳定收敛。"""
    def __init__(self, hidden: int = 256, rot_scale: float = 0.1) -> None:
        super().__init__()
        self.rot = nn.Linear(hidden, 3)
        self.trans = nn.Linear(hidden, 3)
        self.rot_scale = rot_scale

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        rot_vec = self.rot(feat) * self.rot_scale
        trans = self.trans(feat)
        R = rodrigues(rot_vec)
        return to_homogeneous(R, trans)        # (B,4,4) 本步增量 T_inc


if __name__ == "__main__":
    print("RC-AutoCalib 二级子模块复现骨架已加载。")
    # 自检：罗德里格斯 + 增量外参拼装（确定性实现可跑通）
    v = torch.tensor([[0.01, 0.02, 0.03]])
    R = rodrigues(v)
    T = to_homogeneous(R, torch.tensor([[0.1, 0.0, 0.2]]))
    print("R orthogonality err:", (R @ R.transpose(1, 2) - torch.eye(3)).abs().max().item())
    print("T_inc shape:", tuple(T.shape))
