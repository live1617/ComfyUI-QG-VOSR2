# -*- coding: utf-8 -*-
"""显存自适应建议（只读：记录推荐参数，不改写用户输入）。"""
from __future__ import annotations

import logging
import os

import torch

_GIB = 1024.0 ** 3


def vram_advice(free_bytes: int, total_bytes: int, th: int, tw: int,
                tile_size: int, vae_tile_size: int, tile_batch: int,
                compute_dtype=None) -> list:
    """按当前显卡总显存、空闲显存与参数给出建议列表（纯函数，便于测试）。"""
    if total_bytes <= 0:
        return []
    total_gb = total_bytes / _GIB
    free_ratio = max(0.0, min(1.0, free_bytes / float(total_bytes)))
    tips = []

    if total_gb < 6.0:
        if tile_batch > 1:
            tips.append("显存 %.1fGB 偏小，建议 tile_batch=1（大 batch 会触发显存换页，反而更慢）" % total_gb)
        if vae_tile_size > 512:
            tips.append("建议 vae_tile_size=512（当前 %d），4GB 卡上 1024 整图 VAE 峰值约 2.6GB" % vae_tile_size)
        if tile_size > 512:
            tips.append("建议 tile_size=512（当前 %d）以限制 DiT 单瓦片显存" % tile_size)
        if tile_size == 0 and (th > 512 or tw > 512):
            tips.append("输出 %dx%d 超过原生 512px，建议 tile_size=512" % (tw, th))
        if compute_dtype is not None and str(compute_dtype).endswith("float32"):
            tips.append("当前 DiT/DINO 精度为 fp32，可在 VOSR2 Model Loader 选 fp16 或 bf16 节省显存")
    elif total_gb < 12.0 and tile_batch > 2:
        tips.append("显存 %.1fGB 下 tile_batch=%d 可能偏大，显存不足时会自动回退逐片" % (total_gb, tile_batch))

    if free_ratio < 0.25:
        tips.append("当前可用显存仅约 %.0f%%，建议先释放其它显存占用或减小分块" % (free_ratio * 100.0))
    return tips


def warn_vram_advice(th: int, tw: int, tile_size: int, vae_tile_size: int,
                     tile_batch: int, compute_dtype=None) -> list:
    """读取 CUDA 显存状态并把建议写入日志；不可用或显式静默时返回空列表。"""
    if os.environ.get("QG_VOSR2_NO_VRAM_ADVICE") == "1":
        return []
    if not torch.cuda.is_available():
        return []
    try:
        free, total = torch.cuda.mem_get_info()
    except Exception:
        return []
    tips = list(vram_advice(free, total, th, tw, tile_size, vae_tile_size, tile_batch, compute_dtype))
    # 计算能力 < 8.0 的卡没有原生 bf16 张量核：bf16 可能反而更慢（显存溢出时更明显）
    if compute_dtype is not None and str(compute_dtype).endswith("bfloat16"):
        try:
            major, minor = torch.cuda.get_device_capability()
            if (major, minor) < (8, 0):
                tips.append("当前显卡（sm%d%d）无原生 bf16 加速，建议在加载器改选 fp16；"
                            "bf16 在显存紧张时可能明显更慢" % (major, minor))
        except Exception:
            pass
    for tip in tips:
        logging.warning("[QG-VOSR2] 显存建议：%s", tip)
    return tips


__all__ = ["vram_advice", "warn_vram_advice"]
