# -*- coding: utf-8 -*-
"""QG-VOSR2 基础算子：RMSNorm、SwiGLU、视觉旋转位置编码。

说明：模块的 state_dict 键名必须与 VOSR 2.0 官方权重一致（checkpoint 契约），
实现为本包自写。
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """逐 token 的 RMS 归一化，带可学习缩放（无偏置）。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.full((dim,), 1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """门控前馈：w12 一次算出 (silu 分支, 门控分支)，再经 w3 投影回来。"""

    def __init__(self, dim: int, hidden: int, bias: bool = True):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2, bias=bias)
        self.w3 = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_in, lin = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate_in) * lin)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """把最后一维按相邻两两配对旋转： (x1, x2) -> (-x2, x1)。"""
    paired = x.reshape(x.shape[:-1] + (-1, 2))
    turned = torch.stack((-paired[..., 1], paired[..., 0]), dim=-1)
    return turned.reshape(x.shape)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, heads, tokens, head_dim)，cos/sin: (tokens, head_dim)。"""
    return x * cos + rotate_half(x) * sin


def rope_table(side: int, half_dim: int, ref_side: int,
               device=None, dtype=torch.float32) -> tuple:
    """生成二维旋转位置表 (cos, sin)，形状均为 (side*side, half_dim*2)。

    side 为当前 token 网格边长，ref_side 为训练时的网格边长；坐标按
    ``ref_side / side`` 缩放以适配不同分辨率。行、列两个方向各占半个
    head 维度，与官方权重内置的 freqs_cos / freqs_sin 保持同一构造方式。
    """
    inv = 1.0 / (10000.0 ** (
        torch.arange(0, half_dim, 2, device=device, dtype=torch.float32) / half_dim))
    # 坐标按 ``arange / side * ref_side`` 求值（先除后乘）以与训练端的浮点舍入逐位一致：
    # 写成 ``arange * (ref_side / side)`` 会差约 1 ULP，fp16 下表值会落到相邻量化档，
    # 非原生网格（如 grid=10）时经 DiT 放大成 1e-3 量级的输出偏差。
    pos = torch.arange(side, device=device, dtype=torch.float32) / float(side) * float(ref_side)
    angles = pos[:, None] * inv[None, :]
    angles = angles.repeat_interleave(2, dim=1)
    rows = angles[:, None, :].expand(side, side, half_dim)
    cols = angles[None, :, :].expand(side, side, half_dim)
    full = torch.cat((rows, cols), dim=-1).reshape(side * side, half_dim * 2)
    return full.cos().to(dtype), full.sin().to(dtype)


class VisionRoPE(nn.Module):
    """DiT 的二维旋转位置编码：默认缓冲区对齐训练网格，其他尺寸即时生成并缓存。"""

    def __init__(self, ref_side: int, half_dim: int):
        super().__init__()
        self.ref_side = int(ref_side)
        self.half_dim = int(half_dim)
        cos, sin = rope_table(self.ref_side, self.half_dim, self.ref_side)
        self.register_buffer("freqs_cos", cos)
        self.register_buffer("freqs_sin", sin)
        # (side, device, dtype) -> (cos, sin)：同一网格/设备/精度只生成（或转换）一次。
        # 只保留最近使用的 2 条（LRU），避免长期持有过多设备张量。
        self._table_cache = OrderedDict()

    def load_state_dict(self, *args, **kwargs):
        self._table_cache.clear()
        return super().load_state_dict(*args, **kwargs)

    def clear_location_cache(self) -> None:
        """清空动态位置表缓存（运行时释放 / offload 时调用）。"""
        self._table_cache.clear()

    def table(self, side: int, device=None, dtype=torch.float32) -> tuple:
        key = (int(side), torch.device(device) if device is not None else None, dtype)
        hit = self._table_cache.get(key)
        if hit is not None:
            self._table_cache.move_to_end(key)
            return hit
        if side == self.ref_side:
            cos = self.freqs_cos.to(device=device, dtype=dtype)
            sin = self.freqs_sin.to(device=device, dtype=dtype)
        else:
            cos, sin = rope_table(side, self.half_dim, self.ref_side, device=device, dtype=dtype)
        while len(self._table_cache) >= 2:
            self._table_cache.popitem(last=False)
        self._table_cache[key] = (cos, sin)
        return cos, sin


__all__ = ["RMSNorm", "SwiGLU", "rotate_half", "apply_rope", "rope_table", "VisionRoPE"]
