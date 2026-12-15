# YOLO-Lite 🚀 轻量化算子复现模块：PConv / GhostConv / SPPF-Lite
# 仅依赖 yololite 内部模块与 PyTorch，不引入 ultralytics / einops。
# 对应论文：
#   1) PConv / FasterNet (CVPR 2023)     -> PConvDown（浅层下采样）
#   2) GhostNet / GhostConv (CVPR 2020)  -> Ghost_C3k2（GhostBottleneck 化 C3k2）
#   3) SPPF-Lite / SimSPPF (2026)        -> SimSPPF、SPPF_Lite
# 改动隔离：只新增本文件 + 两处注册 + YAML 配置，不改动既有模块实现。

import torch
import torch.nn as nn

from .conv import Conv
from .block import C2f, GhostBottleneck


class PConvDown(nn.Module):
    """PConv 下采样（FasterNet 思想），替换浅层 stride-2 Conv（第 1/3 层）。

    仅对 1/n_div 的输入通道做 3x3 stride-2 空间混合，其余通道用 1x1 stride-2
    点卷积对齐分辨率并补足到 c2。要求 c1 能被 n_div 整除。
    """

    def __init__(self, c1, c2, k=3, s=2, n_div=4):
        super().__init__()
        assert c1 % n_div == 0, f"PConvDown 要求 c1({c1}) 能被 n_div({n_div}) 整除"
        c_p = c1 // n_div                                            # 参与 3x3 的通道
        self.spatial = nn.Conv2d(c_p, c_p, k, s, k // 2, bias=False)        # 部分 3x3 下采样
        self.pointwise = nn.Conv2d(c1 - c_p, c2 - c_p, 1, s, 0, bias=False) # 其余通道点卷积
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        x1 = x[:, : self.spatial.in_channels]
        x2 = x[:, self.spatial.in_channels:]
        out = torch.cat((self.spatial(x1), self.pointwise(x2)), dim=1)
        return self.act(self.bn(out))


class Ghost_C3k2(C2f):
    """GhostBottleneck 化的 C3k2，替换第 6/8 层 C3k2（论文 2）。

    复用 C2f 的 split + n*bottleneck + concat 结构，仅把内部 Bottleneck 换成
    项目已有 GhostBottleneck。参数签名与 C3k2 完全一致，便于 YAML 直接改名。
    替代方案（零代码）：直接用已有的 C3Ghost。
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, attn=False, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)   # c3k / attn 仅为签名占位
        self.m = nn.ModuleList(GhostBottleneck(self.c, self.c) for _ in range(n))


class SimSPPF(nn.Module):
    """SimSPPF（论文 3-B）：简化 SPPF 池化分支。

    与标准 SPPF 同构，但池化次数 n 可调（默认 2，少于 SPPF 的 3），用更少的
    串行池化分支与更小的拼接特征，压缩投影层参数/FLOPs、缩短训练时间。
    """

    def __init__(self, c1, c2, k=5, n=2, shortcut=False):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = [self.cv1(x)]
        for _ in range(self.n):
            y.append(self.m(y[-1]))
        y = self.cv2(torch.cat(y, 1))
        return y + x if self.add else y


class SPPF_Lite(nn.Module):
    """SPPF-L（论文 3-A）：分组逐点卷积投影 + 串行最大池化。

    把 cv1/cv2 的 1x1 全连接卷积替换为分组逐点卷积（groups=g），进一步降低
    投影层参数与 FLOPs。要求 g 能同时整除投影层的输入与输出通道。
    """

    def __init__(self, c1, c2, k=5, n=2, g=4, shortcut=False):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, g=g, act=False)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = [self.cv1(x)]
        for _ in range(self.n):
            y.append(self.m(y[-1]))
        y = self.cv2(torch.cat(y, 1))
        return y + x if self.add else y
