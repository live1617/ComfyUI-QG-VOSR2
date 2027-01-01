# -*- coding: utf-8 -*-
"""DINOv2 ViT-L/14 视觉条件编码器（自写实现，仅推理所需部分）。

只取前 ``layer + 1`` 个 block 的 patch token（VOSR 2.0 固定取第 17 层）。
模块命名与官方 ``dinov2_vitl14`` 权重键名保持一致：
patch_embed.proj / cls_token / pos_embed / mask_token / blocks.N.{norm1, attn.qkv,
 attn.proj, ls1.gamma, norm2, mlp.fc1, mlp.fc2, ls2.gamma} / norm。
"""

from __future__ import annotations

from collections import OrderedDict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._qg_vosr2_attn import scaled_dot_product_attention

DINOV2_LARGE = dict(image_size=518, patch=14, dim=1024, depth=24, heads=16, mlp_ratio=4.0)


class _PatchStem(nn.Module):
    def __init__(self, patch: int, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _VitAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class _VitMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _VitBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_hidden: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _VitAttention(dim, heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _VitMLP(dim, mlp_hidden)
        self.ls2 = _LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended = self.attn(self.norm1(x))
        hidden = x + self.ls1(attended)
        return hidden + self.ls2(self.mlp(self.norm2(hidden)))


class QGDinoViT(nn.Module):
    """ViT-L/14：输入 448x448（32x32=1024 token）时返回第 layer+1 个 block 的 patch token。"""

    def __init__(self, image_size: int = 518, patch: int = 14, dim: int = 1024,
                 depth: int = 24, heads: int = 16, mlp_ratio: float = 4.0):
        super().__init__()
        self.patch = patch
        self.dim = dim
        self.base_side = image_size // patch
        grid_tokens = self.base_side * self.base_side
        self.patch_embed = _PatchStem(patch, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_tokens + 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))
        self.blocks = nn.ModuleList(
            [_VitBlock(dim, heads, int(dim * mlp_ratio)) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        # (grid_h, grid_w, dtype, device) -> 插值后的位置表；权重加载后位置表不再变化。
        # 只保留最近使用的 2 条（LRU）：缓存持有设备张量，条数过多会在模型 offload 后白占显存。
        self._pos_cache = OrderedDict()

    def load_state_dict(self, *args, **kwargs):
        self._pos_cache.clear()
        return super().load_state_dict(*args, **kwargs)

    def clear_location_cache(self) -> None:
        """清空位置表缓存（运行时释放 / offload 时调用）。"""
        self._pos_cache.clear()

    def _position(self, grid_h: int, grid_w: int) -> torch.Tensor:
        """按当前 patch 网格（双三次）插值位置表，返回 (1, 1+gh*gw, dim)。"""
        pe = self.pos_embed
        count = grid_h * grid_w
        if count == pe.shape[1] - 1:
            return pe
        key = (grid_h, grid_w, pe.dtype, pe.device)
        cached = self._pos_cache.get(key)
        if cached is not None:
            self._pos_cache.move_to_end(key)
            return cached
        base = self.base_side
        cls_pe = pe[:, :1]
        patch_pe = pe[:, 1:].float().reshape(1, base, base, self.dim).permute(0, 3, 1, 2)
        # 目标网格略加 0.1 避免 scale_factor 路径上的浮点取整抖动
        scale_h = (grid_h + 0.1) / float(base)
        scale_w = (grid_w + 0.1) / float(base)
        resized = F.interpolate(patch_pe, scale_factor=(scale_h, scale_w), mode="bicubic")
        if resized.shape[-2] != grid_h or resized.shape[-1] != grid_w:
            resized = F.interpolate(patch_pe, size=(grid_h, grid_w), mode="bicubic")
        flat = resized.permute(0, 2, 3, 1).reshape(1, count, self.dim)
        out = torch.cat((cls_pe, flat), dim=1).to(pe.dtype)
        while len(self._pos_cache) >= 2:
            self._pos_cache.popitem(last=False)
        self._pos_cache[key] = out
        return out

    def forward(self, x: torch.Tensor, layer: int = 17) -> torch.Tensor:
        b, _, h, w = x.shape
        if h % self.patch or w % self.patch:
            raise ValueError("DINOv2 输入边长需为 %d 的倍数，收到 %dx%d" % (self.patch, w, h))
        end = int(layer) + 1
        if end > len(self.blocks):
            raise ValueError("DINOv2 只构建了 %d 层，无法取第 %d 层" % (len(self.blocks), layer))
        tokens = self.patch_embed(x)
        tokens = torch.cat((self.cls_token.expand(b, -1, -1), tokens), dim=1)
        tokens = tokens + self._position(h // self.patch, w // self.patch)
        for block in self.blocks[:end]:
            tokens = block(tokens)
        return tokens[:, 1:]


def build_dinov2_large(layers: int | None = None) -> QGDinoViT:
    """构建 ViT-L/14。

    ``layers``：只构建并运行前 ``layers`` 个 block 的版本（VOSR 2.0 只用第 17 层
    → 传 18，可跳过权重文件里 blocks.18–23 的读取与显存占用）；None 表示完整 24 层。
    """
    cfg = dict(DINOV2_LARGE)
    if layers is not None:
        layers = int(layers)
        if layers < 1 or layers > int(cfg["depth"]):
            raise ValueError("DINOv2 layers 必须在 1–%d 之间，收到 %r" % (cfg["depth"], layers))
        cfg["depth"] = layers
    return QGDinoViT(**cfg)


__all__ = ["QGDinoViT", "build_dinov2_large", "DINOV2_LARGE"]
