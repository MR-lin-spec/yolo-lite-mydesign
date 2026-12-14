# YOLO-Lite 🚀 轻量化模块：Fast_C3k2（PConv）+ C2PSA_MALA（线性注意力）
# 仅依赖 yololite 内部模块与 PyTorch，不引入 ultralytics / einops。

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv
from .block import C2f, C2PSA, PSABlock
from .OurConv import Faster_Block


class Fast_C3k2(C2f):
    """FDM-YOLO 风格的 Fast-C3k2。

    用项目自带的 ``Faster_Block``（PConv + MLP）替换 C3k2 内部的 Bottleneck。
    参数签名与 C3k2 完全一致，YAML 中只需把 ``C3k2`` 改为 ``Fast_C3k2``，
    ``c3k`` / ``attn`` 仅为签名占位，内部固定使用 Faster_Block。
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, attn=False, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            Faster_Block(self.c, self.c, n_div=4, drop_path=0.0, pconv_fw_type="split_cat")
            for _ in range(n)
        )


def rotate_half(x):
    """RoPE 旋转算子：按最后一维切成两半后旋转。"""
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x, sin, cos):
    """把 2D 位置编码广播到 (B, heads, N, head_dim)。"""
    return x * cos + rotate_half(x) * sin


class RoPE(nn.Module):
    """2D 轴向旋转位置编码（纯 PyTorch，ONNX / TensorRT 友好）。"""

    def __init__(self, dim, num_heads):
        super().__init__()
        head_dim = dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE 要求偶数 head_dim，得到 dim={dim}, num_heads={num_heads}")
        self.head_dim = head_dim
        self.half_dim = head_dim // 2
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.half_dim, dtype=torch.float32) / self.half_dim)
        )
        self.register_buffer("inv_freq", inv_freq)  # (half_dim,)

    def forward(self, h, w, dtype=None):
        device = self.inv_freq.device
        dtype = dtype or self.inv_freq.dtype
        inv_freq = self.inv_freq.to(dtype)

        hs = torch.arange(h, device=device, dtype=dtype)  # (h,)
        ws = torch.arange(w, device=device, dtype=dtype)  # (w,)

        cos_h = torch.cos(hs[:, None] * inv_freq[None, :])  # (h, half_dim)
        sin_h = torch.sin(hs[:, None] * inv_freq[None, :])
        cos_w = torch.cos(ws[:, None] * inv_freq[None, :])  # (w, half_dim)
        sin_w = torch.sin(ws[:, None] * inv_freq[None, :])

        # 前 half_dim 通道编码行位置，后 half_dim 通道编码列位置
        sin = torch.cat(
            (sin_h[:, None, :].repeat(1, w, 1), sin_w[None, :, :].repeat(h, 1, 1)),
            dim=-1,
        )  # (h, w, head_dim)
        cos = torch.cat(
            (cos_h[:, None, :].repeat(1, w, 1), cos_w[None, :, :].repeat(h, 1, 1)),
            dim=-1,
        )
        return sin.reshape(h * w, self.head_dim), cos.reshape(h * w, self.head_dim)


class AddLinearAttention(nn.Module):
    """MALA：幅度感知线性注意力，用于替换 PSABlock 内部的 Softmax 注意力。

    - 线性复杂度：先算 K^T V 上下文，再左乘 Q，避免 N×N 注意力矩阵
    - 幅度校准采用部署友好的 L2 范数简化实现
    - 全程无 einops，仅使用 view / reshape / permute / einsum
    """

    @staticmethod
    def resolve_num_heads(dim, num_heads):
        """选择能整除通道数且 head_dim 为偶数的头数，保证 RoPE 可用。"""
        heads = max(1, int(num_heads))
        while heads > 1 and (dim % heads != 0 or (dim // heads) % 2 != 0):
            heads -= 1
        if dim % heads != 0 or (dim // heads) % 2 != 0:
            raise ValueError(f"dim={dim} 无法拆分为偶数 head_dim")
        return heads

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = self.resolve_num_heads(dim, num_heads)
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.rope = RoPE(dim, self.num_heads)
        self.qkvo = Conv(dim, dim * 4, 1, act=False)          # q / k / v / o 一次投影
        self.lepe = Conv(dim, dim, 5, 1, 2, g=dim, act=False) # 深度卷积局部位置增强
        self.proj = Conv(dim, dim, 1, act=False)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        q_raw, k_raw, v_raw, o_raw = self.qkvo(x).chunk(4, dim=1)  # (B, C, H, W)

        def to_heads(t):
            return t.reshape(B, self.num_heads, self.head_dim, N).permute(0, 1, 3, 2).contiguous()

        q, k, v, o = (to_heads(t) for t in (q_raw, k_raw, v_raw, o_raw))

        sin, cos = self.rope(H, W, dtype=q.dtype)  # (N, head_dim)
        q = apply_rotary_pos_emb(q, sin, cos)
        k = apply_rotary_pos_emb(k, sin, cos)

        # ELU + 1 保证核函数非负
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0

        # 线性复杂度：KV -> Q·KV
        kv = torch.einsum("b h n d, b h n e -> b h d e", k, v)          # (B, h, d, d)
        attn = torch.einsum("b h n d, b h d e -> b h n e", q, kv) * self.scale
        attn = attn * torch.norm(q, dim=-1, keepdim=True)                 # 幅度感知校准

        # LEPE 作用在未重排的 v 上（部署友好）
        attn = attn + to_heads(self.lepe(v_raw))

        out = o * attn
        out = out.permute(0, 1, 3, 2).contiguous().reshape(B, C, H, W)
        return self.proj(out)


class PSABlock_MALA(PSABlock):
    """PSABlock 的线性注意力版本：只替换 attn，保留 ffn 与残差结构。"""

    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True):
        heads = AddLinearAttention.resolve_num_heads(c, num_heads)
        super().__init__(c, attn_ratio, heads, shortcut)  # 复用父类 ffn / add 与 forward
        self.attn = AddLinearAttention(c, heads)


class C2PSA_MALA(C2PSA):
    """C2PSA 的线性注意力版本，接口与 C2PSA 完全一致。"""

    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__(c1, c2, n, e)  # 复用 cv1 / cv2 与 self.c
        heads = AddLinearAttention.resolve_num_heads(self.c, max(self.c // 64, 1))
        self.m = nn.Sequential(
            *(PSABlock_MALA(self.c, attn_ratio=0.5, num_heads=heads) for _ in range(n))
        )
