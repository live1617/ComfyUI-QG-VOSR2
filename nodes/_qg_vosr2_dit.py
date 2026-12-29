# -*- coding: utf-8 -*-
"""VOSR 2.0 的 LightningDiT 骨干（自写实现）。

输入 ``x = cat([lq_latent, z], dim=1)``（32 通道）、时间步 ``t`` 与视觉条件
token（DINOv2-L 第 17 层），输出一步流匹配的速度场，形状与 latent 相同（16 通道）。
内部子模块命名（x_embedder / blocks.N.attn.qkv / cross_attn.q_linear ...）与官方
发布权重的键名一一对应，保证严格加载；仅支持方形输入（网格边长 = H / patch）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._qg_vosr2_attn import scaled_dot_product_attention
from ._qg_vosr2_layers import RMSNorm, SwiGLU, VisionRoPE, apply_rope

AE_SCALE = 8  # Qwen 2D VAE 空间压缩倍数


@dataclass(frozen=True)
class DiTConfig:
    hidden: int = 1536
    depth: int = 36
    heads: int = 24
    patch: int = 2
    mlp_ratio: float = 4.0
    in_ch: int = 32
    out_ch: int = 16
    enc_dim: int = 1024
    enc_ratio: int = 3
    base_grid: int = 32
    use_rope: bool = True
    use_rmsnorm: bool = True
    use_qknorm: bool = True
    use_swiglu: bool = True

    @classmethod
    def from_args(cls, args: dict) -> "DiTConfig":
        patch = int(args["patch_size"])
        return cls(
            hidden=int(args["dim"]),
            depth=int(args["depth"]),
            heads=int(args["num_heads"]),
            patch=patch,
            mlp_ratio=float(args["mlp_ratio"]),
            enc_dim=int(args["enc_dim"]),
            enc_ratio=int(args["encdim_ratio"]),
            base_grid=int(args["resolution"]) // AE_SCALE // patch,
            use_rope=bool(args["use_rope"]),
            use_rmsnorm=bool(args["use_rmsnorm"]),
            use_qknorm=bool(args["use_qknorm"]),
            use_swiglu=bool(args["use_swiglu"]),
        )


class _Patchifier(nn.Module):
    """x_embedder：卷积切块，输出 (B, N, hidden) 的 token 序列。"""

    def __init__(self, patch: int, in_ch: int, hidden: int):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv2d(in_ch, hidden, kernel_size=patch, stride=patch, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _TimeEmbedder(nn.Module):
    """t_embedder：正弦时间嵌入 + 两层 MLP。"""

    def __init__(self, hidden: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden, bias=True),
            nn.SiLU(),
            nn.Linear(hidden, hidden, bias=True),
        )

    def _sinusoid(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        steps = torch.arange(half, dtype=torch.float32, device=t.device)
        freqs = torch.exp(-math.log(10000.0) * steps / half)
        phase = t.float()[:, None] * freqs[None, :]
        emb = torch.cat((phase.cos(), phase.sin()), dim=-1)
        if self.freq_dim % 2:
            emb = torch.cat((emb, emb.new_zeros(emb.shape[0], 1)), dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = self._sinusoid(t)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class _SelfAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, hidden * 3, bias=True)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(hidden, hidden, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        if cos is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        out = scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _CrossAttention(nn.Module):
    """DiT token 对视觉条件 token 的交叉注意力（无门控、无缩放）。"""

    def __init__(self, hidden: int, heads: int, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.q_linear = nn.Linear(hidden, hidden, bias=True)
        self.k_linear = nn.Linear(hidden, hidden, bias=True)
        self.v_linear = nn.Linear(hidden, hidden, bias=True)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(hidden, hidden, bias=True)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        bc, m, _ = cond.shape
        h, d = self.heads, self.head_dim
        q = self.q_linear(x).reshape(b, n, h, d).permute(0, 2, 1, 3)
        k = self.k_linear(cond).reshape(bc, m, h, d).permute(0, 2, 1, 3)
        v = self.v_linear(cond).reshape(bc, m, h, d).permute(0, 2, 1, 3)
        q = self.q_norm(q)
        k = self.k_norm(k)
        out = scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 2, 1, 3).reshape(b, n, c)
        return self.proj(out)


class _MLP(nn.Module):
    """mlp / mlp_ca 用的两层前馈（GELU tanh）。"""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _DiTBlock(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        hidden = cfg.hidden
        if cfg.use_rmsnorm:
            self.norm1 = RMSNorm(hidden)
            self.norm2 = RMSNorm(hidden)
        else:
            self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.attn = _SelfAttention(hidden, cfg.heads, cfg.use_qknorm)
        if cfg.use_swiglu:
            self.mlp = SwiGLU(hidden, int(2.0 / 3.0 * int(hidden * cfg.mlp_ratio)))
        else:
            self.mlp = _MLP(hidden, int(hidden * cfg.mlp_ratio), hidden)
        self.cross_attn = _CrossAttention(hidden, cfg.heads, cfg.use_qknorm)
        self.scale_shift_table = nn.Parameter(torch.zeros(6, hidden))

    @staticmethod
    def _affine(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        # shift / scale: (B, C) -> 广播到 (B, 1, C)
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, c: torch.Tensor, cond: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        six = self.scale_shift_table.unsqueeze(0) + c.reshape(b, 6, -1)
        shift1, scale1, gate1, shift2, scale2, gate2 = six.unbind(dim=1)
        x = x + gate1.unsqueeze(1) * self.attn(self._affine(self.norm1(x), shift1, scale1), cos, sin)
        x = x + self.cross_attn(x, cond)
        x = x + gate2.unsqueeze(1) * self.mlp(self._affine(self.norm2(x), shift2, scale2))
        return x


class _FinalHead(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        hidden = cfg.hidden
        self.norm_final = RMSNorm(hidden) if cfg.use_rmsnorm else nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden, cfg.patch * cfg.patch * cfg.out_ch, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden, 2 * hidden, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = self.norm_final(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.linear(x)


class Vosr2DiT(nn.Module):
    """VOSR 2.0 一步流匹配骨干（默认 1.4B：1536 维、36 层、24 头）。"""

    def __init__(self, cfg: DiTConfig | None = None):
        super().__init__()
        cfg = cfg or DiTConfig()
        self.cfg = cfg
        self.patch = cfg.patch
        self.hidden = cfg.hidden
        self.head_dim = cfg.hidden // cfg.heads

        self.x_embedder = _Patchifier(cfg.patch, cfg.in_ch, cfg.hidden)
        self.t_embedder = _TimeEmbedder(cfg.hidden)
        self.feat_rope = VisionRoPE(cfg.base_grid, self.head_dim // 2) if cfg.use_rope else None
        self.t_block = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.hidden, 6 * cfg.hidden, bias=True),
        )
        self.blocks = nn.ModuleList([_DiTBlock(cfg) for _ in range(cfg.depth)])
        self.final_layer = _FinalHead(cfg)
        self.layer_norm = nn.LayerNorm(cfg.enc_dim)
        self.mlp_ca = _MLP(cfg.enc_dim, cfg.hidden * cfg.enc_ratio, cfg.hidden)

    def clear_location_cache(self) -> None:
        """清空位置编码缓存（运行时释放 / offload 时调用）。"""
        if self.feat_rope is not None:
            self.feat_rope.clear_location_cache()

    def _unpatchify(self, x: torch.Tensor, grid: int) -> torch.Tensor:
        c = self.cfg.out_ch
        p = self.patch
        b = x.shape[0]
        x = x.reshape(b, grid, grid, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(b, c, grid * p, grid * p)
        return x

    def forward(self, x: torch.Tensor, t, cond) -> torch.Tensor:
        """x: (B, 32, H, W)；t: 标量或 (B,)；cond: (B, Nz, enc_dim) 或 [该张量]。"""
        b, _, h, w = x.shape
        if h != w:
            raise ValueError("VOSR2 DiT: 输入必须是方形 latent，收到 %dx%d" % (h, w))
        grid = h // self.patch
        if grid * self.patch != h:
            raise ValueError("VOSR2 DiT: latent 边长 %d 不能被 patch %d 整除" % (h, self.patch))

        tokens = self.x_embedder(x)
        if isinstance(t, torch.Tensor) and t.ndim > 0:
            t_vec = t.reshape(-1)
        else:
            t_vec = torch.full((b,), float(t), dtype=torch.float32, device=x.device)
        temb = self.t_embedder(t_vec)
        c = self.t_block(temb)

        if isinstance(cond, (list, tuple)):
            cond = cond[0]
        cond = self.mlp_ca(self.layer_norm(cond))

        if self.feat_rope is not None:
            cos, sin = self.feat_rope.table(grid, device=tokens.device, dtype=tokens.dtype)
        else:
            cos = sin = None

        for block in self.blocks:
            tokens = block(tokens, c, cond, cos, sin)

        out = self.final_layer(tokens, temb)
        return self._unpatchify(out, grid)


__all__ = ["DiTConfig", "Vosr2DiT"]
