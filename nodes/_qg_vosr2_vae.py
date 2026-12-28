# -*- coding: utf-8 -*-
"""Qwen-Image 2D VAE（自写实现，兼容官方 2D 权重键名）。

结构沿用发布权重的命名：encoder.down_blocks.N / mid_block.{resnets,attentions} /
decoder.up_blocks.N.resnets / up_blocks.N.upsamplers.0.resample.1 / quant_conv /
post_quant_conv。归一化为 RMSNorm2D（逐像素沿通道 L2 归一化 + 可学习 gamma）。
编码只取均值分支（确定性），解码输出裁剪到 [-1, 1]。
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

# Qwen-Image VAE 的 per-channel latent 统计量（config.json 缺省时使用）
DEFAULT_LATENTS_MEAN = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
DEFAULT_LATENTS_STD = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)


class RMSNorm2D(nn.Module):
    """x: (B, C, H, W)，沿通道维做 L2 归一化后乘 sqrt(C) 与 gamma。"""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.gamma = nn.Parameter(torch.ones(channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=1) * (self.channels ** 0.5) * self.gamma


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = RMSNorm2D(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = RMSNorm2D(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.conv_shortcut(x)
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return skip + h


class AttnBlock2D(nn.Module):
    """单头自注意力（空间 N = H*W），卷积形式 1x1 投影。"""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = RMSNorm2D(channels)
        self.to_qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.to_qkv(self.norm(x)).reshape(b, 3, c, h * w).permute(0, 1, 3, 2)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        # 4-D 单头布局走融合注意力核，避免 N^2 的显存开销
        out = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        out = out.transpose(1, 2).reshape(b, c, h, w)
        return self.proj(out) + x


class Downsample2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.Conv2d(channels, channels, kernel_size=3, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resample(x)


class Upsample2D(nn.Module):
    """最近邻放大 2 倍，再卷积把通道数减半。"""

    def __init__(self, channels: int):
        super().__init__()
        self.resample = nn.Sequential(
            nn.Upsample(scale_factor=2.0, mode="nearest"),
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resample(x)


class MidBlock2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.resnets = nn.ModuleList([ResBlock2D(channels, channels), ResBlock2D(channels, channels)])
        self.attentions = nn.ModuleList([AttnBlock2D(channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.resnets[0](x)
        for idx, attn in enumerate(self.attentions):
            h = self.resnets[idx + 1](attn(h))
        return h


class VaeEncoder(nn.Module):
    def __init__(self, base_dim: int, z_dim: int, dim_mult, num_res_blocks: int, attn_scales=()):
        super().__init__()
        widths = [base_dim] + [base_dim * int(m) for m in dim_mult]
        self.conv_in = nn.Conv2d(3, widths[0], 3, padding=1)

        blocks = []
        scale = 1.0
        for level in range(len(widths) - 1):
            in_ch, out_ch = widths[level], widths[level + 1]
            for _ in range(num_res_blocks):
                blocks.append(ResBlock2D(in_ch, out_ch))
                in_ch = out_ch
                if scale in attn_scales:
                    blocks.append(AttnBlock2D(out_ch))
            if level != len(dim_mult) - 1:
                blocks.append(Downsample2D(out_ch))
                scale /= 2.0
        self.down_blocks = nn.ModuleList(blocks)
        self.mid_block = MidBlock2D(widths[-1])
        self.norm_out = RMSNorm2D(widths[-1])
        self.conv_out = nn.Conv2d(widths[-1], z_dim * 2, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for layer in self.down_blocks:
            h = layer(h)
        h = self.mid_block(h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        return h


class VaeUpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_res_blocks: int, upsample: bool):
        super().__init__()
        resnets = []
        cur = in_ch
        for _ in range(num_res_blocks + 1):
            resnets.append(ResBlock2D(cur, out_ch))
            cur = out_ch
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = nn.ModuleList([Upsample2D(out_ch)]) if upsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for resnet in self.resnets:
            h = resnet(h)
        for up in self.upsamplers or ():
            h = up(h)
        return h


class VaeDecoder(nn.Module):
    def __init__(self, base_dim: int, z_dim: int, dim_mult, num_res_blocks: int):
        super().__init__()
        mult_rev = [int(dim_mult[-1])] + [int(m) for m in reversed(dim_mult)]
        widths = [base_dim * m for m in mult_rev]
        self.conv_in = nn.Conv2d(z_dim, widths[0], 3, padding=1)
        self.mid_block = MidBlock2D(widths[0])

        blocks = []
        cur = widths[0]
        for level in range(len(widths) - 1):
            out_ch = widths[level + 1]
            if level > 0:
                cur = cur // 2
            has_up = level != len(widths) - 2
            blocks.append(VaeUpBlock(cur, out_ch, num_res_blocks, has_up))
            cur = out_ch
        self.up_blocks = nn.ModuleList(blocks)
        self.norm_out = RMSNorm2D(widths[-1])
        self.conv_out = nn.Conv2d(widths[-1], 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        h = self.mid_block(h)
        for block in self.up_blocks:
            h = block(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class Qwen2DVae(nn.Module):
    """Qwen-Image 2D VAE 接口：encode_mean(x) -> 均值 latent；decode(z) -> [-1, 1] 像素。"""

    def __init__(self, base_dim: int = 96, z_dim: int = 16, dim_mult=(1, 2, 4, 4),
                 num_res_blocks: int = 2, attn_scales=(), latents_mean=None, latents_std=None):
        super().__init__()
        self.z_dim = int(z_dim)
        self.latents_mean = list(latents_mean) if latents_mean is not None else list(DEFAULT_LATENTS_MEAN)
        self.latents_std = list(latents_std) if latents_std is not None else list(DEFAULT_LATENTS_STD)
        self.encoder = VaeEncoder(base_dim, self.z_dim, dim_mult, num_res_blocks, attn_scales)
        self.quant_conv = nn.Conv2d(self.z_dim * 2, self.z_dim * 2, 1)
        self.post_quant_conv = nn.Conv2d(self.z_dim, self.z_dim, 1)
        self.decoder = VaeDecoder(base_dim, self.z_dim, dim_mult, num_res_blocks)

    @classmethod
    def from_config_dict(cls, config: dict) -> "Qwen2DVae":
        shape = {
            "base_dim": int(config.get("base_dim", 96)),
            "z_dim": int(config.get("z_dim", 16)),
            "dim_mult": tuple(config.get("dim_mult", (1, 2, 4, 4))),
            "num_res_blocks": int(config.get("num_res_blocks", 2)),
            "attn_scales": tuple(config.get("attn_scales", ())),
        }
        stats = (config.get("latents_mean"), config.get("latents_std"))
        return cls(latents_mean=stats[0], latents_std=stats[1], **shape)

    def encode_mean(self, x: torch.Tensor) -> torch.Tensor:
        moments = self.quant_conv(self.encoder(x))
        return moments[:, :self.z_dim]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z)).clamp(-1.0, 1.0)


def load_vae2d(vae_dir: str) -> Qwen2DVae:
    """从 bundle 的 Qwen-Image-vae-2d 目录读取 config.json 与 safetensors 并严格加载。"""
    cfg_path = os.path.join(vae_dir, "config.json")
    weight_path = os.path.join(vae_dir, "diffusion_pytorch_model.safetensors")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        config = json.load(fh)
    model = Qwen2DVae.from_config_dict(config)
    state = load_file(weight_path)
    model.load_state_dict(state, strict=True)
    del state
    model.eval().requires_grad_(False)
    return model


__all__ = ["Qwen2DVae", "load_vae2d", "RMSNorm2D"]
