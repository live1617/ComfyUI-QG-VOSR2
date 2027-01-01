# -*- coding: utf-8 -*-
"""QG-VOSR2 推理几何与校色（与模型无关的纯函数）+ 端到端编排。

流程：双三次预放大 → 右/下补边到 16 倍数（整图路径再补成方形）→ VAE 编码取均值
→ DINOv2-L 条件 → 一步流匹配（t=1 → 0）→ VAE 解码 → 裁剪回目标尺寸 → 校色。
DiT 与 VAE 各自独立分块（高斯加权融合），整图放得下单个瓦片时走不分块路径。
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from ._qg_vosr2_advice import warn_vram_advice
from ._qg_vosr2_attn import (
    ATTENTION_MODES, mark_sage_broken, sage_calls, set_attention_mode,
)

AE_SCALE = 8        # Qwen 2D VAE 空间压缩倍数
DIT_PATCH = 2       # DiT patch 边长（latent 空间）
PAD_MULTIPLE = AE_SCALE * DIT_PATCH  # 16
COLOR_MODES = ("wavelet", "adain", "none")
VAE_ENCODE_AMPS = ("fp32", "bf16")  # fp16 在 512px+ 实测产出 NaN，不开放
VAE_DECODE_AMPS = ("fp32", "bf16")  # 与编码相同：仅开放 fp32 / bf16 autocast
COMPILE_MODES = ("off", "dit", "vision", "all")
COLOR_SIGMA = 5.0
TILE_BLEND_VAR = 0.01


def resolve_encode_amp(name: str):
    """选项名 → autocast dtype；fp32 返回 None（不启用 autocast）。"""
    name = str(name)
    if name == "fp32":
        return None
    if name == "bf16":
        return torch.bfloat16
    raise ValueError("QG-VOSR2: vae_encode_amp 只能是 %s，收到 %r"
                     % ("/".join(VAE_ENCODE_AMPS), name))


def resolve_decode_amp(name: str):
    """vae_decode_amp 选项名 → autocast dtype；fp32 返回 None（不启用 autocast）。"""
    name = str(name)
    if name == "fp32":
        return None
    if name == "bf16":
        return torch.bfloat16
    raise ValueError("QG-VOSR2: vae_decode_amp 只能是 %s，收到 %r"
                     % ("/".join(VAE_DECODE_AMPS), name))


# --------------------------------------------------------------------------
# 基础几何
# --------------------------------------------------------------------------
def _pad_mode(h: int, w: int, bottom: int, right: int) -> str:
    """反射填充要求每轴补边小于原长，极窄输入退回复制填充。"""
    return "reflect" if (bottom < h and right < w) else "replicate"


def pad_to_multiple(x: torch.Tensor, multiple: int = PAD_MULTIPLE):
    """右下补到边长整除 multiple，返回 (padded, 原始高, 原始宽)。"""
    h, w = x.shape[-2:]
    bottom = (-h) % multiple
    right = (-w) % multiple
    if bottom == 0 and right == 0:
        return x, h, w
    mode = _pad_mode(h, w, bottom, right)
    return F.pad(x, (0, right, 0, bottom), mode=mode), h, w


def pad_to_square(x: torch.Tensor) -> torch.Tensor:
    """右下补到正方形（反射填充；极窄输入已由 _pad_mode 退回复制填充）。"""
    h, w = x.shape[-2:]
    side = h if h > w else w
    bottom, right = side - h, side - w
    if bottom == 0 and right == 0:
        return x
    return F.pad(x, (0, right, 0, bottom), mode=_pad_mode(h, w, bottom, right))


def tile_positions(length: int, tile: int, overlap: int) -> list:
    """覆盖 [0, length) 的瓦片起点（末片贴右/下边，步长 = tile - overlap）。"""
    if length <= tile:
        return [0]
    stride = max(tile - overlap, 1)
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return sorted(set(starts))


_WINDOW_CACHE = OrderedDict()


def smooth_window(h: int, w: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(h, w) 二维高斯权重：中心浓、边缘淡，归一化坐标按 tile 自身尺寸。

    同一 (h, w, device, dtype) 复用同一张只读权重表（调用方只参与乘法/加法，不原地修改）。
    """
    key = (int(h), int(w), str(device), dtype)
    hit = _WINDOW_CACHE.get(key)
    if hit is not None:
        _WINDOW_CACHE.move_to_end(key)
        return hit
    mid_y, mid_x = (h - 1) / 2.0, (w - 1) / 2.0
    ys = torch.arange(h, dtype=torch.float32, device=device)
    xs = torch.arange(w, dtype=torch.float32, device=device)
    wy = torch.exp(-(((ys - mid_y) / float(h)) ** 2) / (2.0 * TILE_BLEND_VAR))
    wx = torch.exp(-(((xs - mid_x) / float(w)) ** 2) / (2.0 * TILE_BLEND_VAR))
    out = (wy[:, None] * wx[None, :]).to(dtype)
    while len(_WINDOW_CACHE) >= 8:
        _WINDOW_CACHE.popitem(last=False)
    _WINDOW_CACHE[key] = out
    return out


def dit_tile_shape(tile_px: int, overlap_px: int, lh: int, lw: int):
    """像素级 DiT 瓦片 → latent 瓦片边长 / 重叠（对齐 patch 大小）。"""
    lt = max((tile_px // AE_SCALE // DIT_PATCH) * DIT_PATCH, DIT_PATCH)
    lo = max(overlap_px // AE_SCALE, lt // 8)
    lt = min(lt, min(lh, lw))
    lo = min(lo, lt - 1)
    return lt, lo


def vae_tile_shape(tile_px: int, overlap_px: int, lh: int, lw: int):
    """像素级 VAE 瓦片 → latent 瓦片边长 / 重叠（VAE 不要求 patch 对齐）。"""
    lt = max(tile_px // AE_SCALE, 1)
    lo = max(overlap_px // AE_SCALE, lt // 8)
    lt = min(lt, min(lh, lw))
    lo = min(lo, lt - 1)
    return lt, lo


# --------------------------------------------------------------------------
# 校色（float 精度直接算，不走 PIL / uint8）
# --------------------------------------------------------------------------
def _gauss_1d(sigma: float, radius: int, device=None, dtype=torch.float32) -> torch.Tensor:
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    return (k / k.sum()).to(dtype)


def gaussian_blur(x: torch.Tensor, sigma: float = COLOR_SIGMA) -> torch.Tensor:
    """可分离高斯模糊（反射边界，逐通道）。x: (B, C, H, W)。"""
    channels, h, w = x.shape[1], x.shape[2], x.shape[3]
    radius = max(int(math.ceil(sigma * 4.0)), 1)
    ry = min(radius, h - 1)
    rx = min(radius, w - 1)
    if rx > 0:
        kx = _gauss_1d(sigma, rx, x.device, x.dtype).view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
        x = F.conv2d(F.pad(x, (rx, rx, 0, 0), mode="reflect"), kx, groups=channels)
    if ry > 0:
        ky = _gauss_1d(sigma, ry, x.device, x.dtype).view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
        x = F.conv2d(F.pad(x, (0, 0, ry, ry), mode="reflect"), ky, groups=channels)
    return x


def adain_color(decoded: torch.Tensor, reference: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """把 decoded 的逐通道均值/标准差对齐到 reference。"""
    d_mean = decoded.mean(dim=(2, 3), keepdim=True)
    d_std = decoded.std(dim=(2, 3), keepdim=True) + eps
    r_mean = reference.mean(dim=(2, 3), keepdim=True)
    r_std = reference.std(dim=(2, 3), keepdim=True) + eps
    return ((decoded - d_mean) / d_std * r_std + r_mean).clamp(0.0, 1.0)


def wavelet_color(decoded: torch.Tensor, reference: torch.Tensor,
                  sigma: float = COLOR_SIGMA) -> torch.Tensor:
    """保留 decoded 的高频细节，把低频颜色换成 reference 的低频。"""
    ref_low = gaussian_blur(reference, sigma)
    dec_low = gaussian_blur(decoded, sigma)
    return (ref_low + (decoded - dec_low)).clamp(0.0, 1.0)


def align_color(decoded: torch.Tensor, reference: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return decoded.clamp(0.0, 1.0)
    if mode == "adain":
        return adain_color(decoded, reference)
    if mode == "wavelet":
        return wavelet_color(decoded, reference)
    raise ValueError("未知的校色模式: %r（可选 %s）" % (mode, "/".join(COLOR_MODES)))


# --------------------------------------------------------------------------
# 噪声
# --------------------------------------------------------------------------
def seeded_noise(shape, seed: int, device, dtype) -> torch.Tensor:
    """用独立的 CPU Generator 生成一份高斯噪声，不触碰全局随机状态。"""
    # manual_seed 只接受 64 位无符号范围；批次 seed+i 越过上界时按 2^64 回绕
    gen = torch.Generator(device="cpu").manual_seed(int(seed) % (1 << 64))
    noise = torch.randn(tuple(shape), generator=gen, dtype=torch.float32)
    return noise.to(device=device, dtype=dtype)


# --------------------------------------------------------------------------
# VAE 编码 / 解码（含分块）
# --------------------------------------------------------------------------
_LATENT_STATS_CACHE = OrderedDict()


def _latent_stats(vae, device):
    """per-channel 均值/倒数标准差；同一 VAE 与设备上复用（只读张量），避免每块重新 H2D。"""
    mean_vals = tuple(float(v) for v in vae.latents_mean)
    std_vals = tuple(float(v) for v in vae.latents_std)
    key = (id(vae), str(device), mean_vals, std_vals)
    hit = _LATENT_STATS_CACHE.get(key)
    if hit is not None:
        _LATENT_STATS_CACHE.move_to_end(key)
        return hit
    mean = torch.tensor(mean_vals, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    inv_std = 1.0 / torch.tensor(std_vals, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    _LATENT_STATS_CACHE[key] = (mean, inv_std)
    while len(_LATENT_STATS_CACHE) >= 4:
        _LATENT_STATS_CACHE.popitem(last=False)
    return mean, inv_std


def _encode_plain(vae, x_pm1: torch.Tensor, amp_dtype=None):
    mean, inv_std = _latent_stats(vae, x_pm1.device)
    # 仅在 CUDA 上启用 autocast；权重保持 fp32，不落低精度副本
    ctx = (torch.autocast(device_type="cuda", dtype=amp_dtype)
           if amp_dtype is not None and x_pm1.device.type == "cuda" else nullcontext())
    with ctx:
        z = vae.encode_mean(x_pm1)
    return (z.float() - mean) * inv_std, mean, inv_std


def _decode_plain(vae, z_norm: torch.Tensor, mean, inv_std, amp_dtype=None) -> torch.Tensor:
    """反归一化后解码；``amp_dtype`` 非空时在 CUDA 上用 autocast（权重保持 fp32），输出恒 fp32。"""
    z = z_norm / inv_std + mean
    ctx = (torch.autocast(device_type="cuda", dtype=amp_dtype)
           if amp_dtype is not None and z.device.type == "cuda" else nullcontext())
    with ctx:
        out = vae.decode(z)
    return out.float()


def encode_latent(vae, x_pm1: torch.Tensor, tile_size: int = 0, tile_overlap: int = 0,
                  amp_dtype=None):
    """x_pm1: (B, 3, H, W) 在 [-1, 1]。返回 (归一化 latent, mean, inv_std)。"""
    if not tile_size or tile_size <= 0:
        return _encode_plain(vae, x_pm1, amp_dtype)

    orig_h, orig_w = x_pm1.shape[-2], x_pm1.shape[-1]
    pad, _, _ = pad_to_multiple(x_pm1, AE_SCALE)
    lh, lw = pad.shape[-2] // AE_SCALE, pad.shape[-1] // AE_SCALE
    # 先用未夹取的完整瓦片边长判断能否整张放下：非方形图只要最长边 <= 瓦片就不必分块
    # （vae_tile_shape 会把边长夹到 min(lh, lw)，直接拿它判断会把矩形小图误切多块）。
    full_lt = max(tile_size // AE_SCALE, 1)
    if lh <= full_lt and lw <= full_lt:
        return _encode_plain(vae, pad, amp_dtype)
    lt, lo = vae_tile_shape(tile_size, tile_overlap, lh, lw)

    ys = tile_positions(lh, lt, lo)
    xs = tile_positions(lw, lt, lo)
    window = smooth_window(lt, lt, device=pad.device)
    acc = wacc = None
    mean = inv_std = None
    for hi in ys:
        for wi in xs:
            tile = pad[:, :, hi * AE_SCALE:(hi + lt) * AE_SCALE,
                       wi * AE_SCALE:(wi + lt) * AE_SCALE]
            z_tile, mean, inv_std = _encode_plain(vae, tile, amp_dtype)
            if acc is None:
                acc = torch.zeros(z_tile.shape[0], z_tile.shape[1], lh, lw,
                                  dtype=z_tile.dtype, device=z_tile.device)
                wacc = torch.zeros_like(acc)
            acc[:, :, hi:hi + lt, wi:wi + lt] += z_tile * window
            wacc[:, :, hi:hi + lt, wi:wi + lt] += window

    blended = acc / wacc
    out_lh, out_lw = math.ceil(orig_h / AE_SCALE), math.ceil(orig_w / AE_SCALE)
    return blended[:, :, :out_lh, :out_lw], mean, inv_std


def decode_latent(vae, z_norm: torch.Tensor, mean, inv_std,
                  tile_size: int = 0, tile_overlap: int = 0, amp_dtype=None) -> torch.Tensor:
    """把归一化 latent 解回 [-1, 1] 像素（可选分块；``amp_dtype`` 为 autocast 精度）。"""
    if not tile_size or tile_size <= 0:
        return _decode_plain(vae, z_norm, mean, inv_std, amp_dtype)

    b, _, lh, lw = z_norm.shape
    full_lt = max(tile_size // AE_SCALE, 1)
    if lh <= full_lt and lw <= full_lt:
        return _decode_plain(vae, z_norm, mean, inv_std, amp_dtype)
    lt, lo = vae_tile_shape(tile_size, tile_overlap, lh, lw)

    ys = tile_positions(lh, lt, lo)
    xs = tile_positions(lw, lt, lo)
    out_h, out_w = lh * AE_SCALE, lw * AE_SCALE
    window = smooth_window(lt * AE_SCALE, lt * AE_SCALE, device=z_norm.device, dtype=z_norm.dtype)
    acc = torch.zeros(b, 3, out_h, out_w, dtype=z_norm.dtype, device=z_norm.device)
    wacc = torch.zeros_like(acc)
    for hi in ys:
        for wi in xs:
            he, we = hi + lt, wi + lt
            pix = _decode_plain(vae, z_norm[:, :, hi:he, wi:we], mean, inv_std, amp_dtype)
            acc[:, :, hi * AE_SCALE:he * AE_SCALE, wi * AE_SCALE:we * AE_SCALE] += pix * window
            wacc[:, :, hi * AE_SCALE:he * AE_SCALE, wi * AE_SCALE:we * AE_SCALE] += window
    return (acc / wacc).clamp(-1.0, 1.0)


# --------------------------------------------------------------------------
# 端到端编排
# --------------------------------------------------------------------------
def check_settings(upscale: int, color_alignment: str, tile_size: int, tile_overlap: int,
                   vae_tile_size: int, vae_tile_overlap: int,
                   tile_batch: int = 1, strength: float = 1.0, attention: str = "sdpa",
                   vae_encode_amp: str = "fp32", torch_compile: str = "off",
                   vae_decode_amp: str = "fp32") -> None:
    if int(upscale) < 1 or int(upscale) > 16:
        raise ValueError("QG-VOSR2: upscale 必须在 1–16 之间，收到 %r" % (upscale,))
    if tile_size < 0 or tile_size > 4096:
        raise ValueError("QG-VOSR2: tile_size 必须在 0–4096 之间，收到 %r" % (tile_size,))
    if tile_overlap < 0 or tile_overlap > 512:
        raise ValueError("QG-VOSR2: tile_overlap 必须在 0–512 之间，收到 %r" % (tile_overlap,))
    if tile_size > 0 and tile_overlap >= tile_size:
        raise ValueError("QG-VOSR2: tile_overlap (%d) 必须小于 tile_size (%d)" % (tile_overlap, tile_size))
    if vae_tile_size < 0 or vae_tile_size > 8192:
        raise ValueError("QG-VOSR2: vae_tile_size 必须在 0–8192 之间，收到 %r" % (vae_tile_size,))
    if vae_tile_overlap < 0 or vae_tile_overlap > 512:
        raise ValueError("QG-VOSR2: vae_tile_overlap 必须在 0–512 之间，收到 %r" % (vae_tile_overlap,))
    if vae_tile_size > 0 and vae_tile_overlap >= vae_tile_size:
        raise ValueError("QG-VOSR2: vae_tile_overlap (%d) 必须小于 vae_tile_size (%d)"
                         % (vae_tile_overlap, vae_tile_size))
    if color_alignment not in COLOR_MODES:
        raise ValueError("QG-VOSR2: color_alignment 必须是 %s，收到 %r"
                         % ("/".join(COLOR_MODES), color_alignment))
    try:
        tb = int(tile_batch)
    except (TypeError, ValueError):
        tb = None
    if tb is None or tb != tile_batch or tb < 1 or tb > 8:
        raise ValueError("QG-VOSR2: tile_batch 必须是 1–8 的整数，收到 %r" % (tile_batch,))
    try:
        st = float(strength)
    except (TypeError, ValueError):
        st = None
    if st is None or not math.isfinite(st) or st < 0.0 or st > 1.0:
        raise ValueError("QG-VOSR2: strength 必须在 0.0–1.0 之间，收到 %r" % (strength,))
    if attention not in ATTENTION_MODES:
        raise ValueError("QG-VOSR2: attention 只能是 %s，收到 %r"
                         % ("/".join(ATTENTION_MODES), attention))
    if vae_encode_amp not in VAE_ENCODE_AMPS:
        raise ValueError("QG-VOSR2: vae_encode_amp 只能是 %s，收到 %r"
                         % ("/".join(VAE_ENCODE_AMPS), vae_encode_amp))
    if vae_decode_amp not in VAE_DECODE_AMPS:
        raise ValueError("QG-VOSR2: vae_decode_amp 只能是 %s，收到 %r"
                         % ("/".join(VAE_DECODE_AMPS), vae_decode_amp))
    if torch_compile not in COMPILE_MODES:
        raise ValueError("QG-VOSR2: torch_compile 只能是 %s，收到 %r"
                         % ("/".join(COMPILE_MODES), torch_compile))


def _progress_ticker(total: int):
    """返回 tick 函数；没有 comfy.utils 时退化为无操作。"""
    bar = None
    try:
        import comfy.utils
        bar = comfy.utils.ProgressBar(max(1, int(total)))
    except Exception:
        bar = None

    def tick(count: int = 1):
        if bar is not None:
            bar.update(int(count))

    return tick


def _interrupt():
    try:
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


# CUDA 显存不足的异常类型（torch 2.x 提供 torch.OutOfMemoryError，老版本只保证 cuda 别名）
_OOM_ERRORS = tuple(dict.fromkeys(
    cls for cls in (getattr(torch, "OutOfMemoryError", None),
                    getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None))
    if isinstance(cls, type)
)) or (RuntimeError,)


def _empty_cache():
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def count_dit_tiles(h: int, w: int, tile_size: int, tile_overlap: int) -> int:
    ph = h + (-h) % PAD_MULTIPLE
    pw = w + (-w) % PAD_MULTIPLE
    lh, lw = ph // AE_SCALE, pw // AE_SCALE
    full_lt = max((tile_size // AE_SCALE // DIT_PATCH) * DIT_PATCH, DIT_PATCH)
    if lh <= full_lt and lw <= full_lt:
        return 1
    lt, lo = dit_tile_shape(tile_size, tile_overlap, lh, lw)
    return len(tile_positions(lh, lt, lo)) * len(tile_positions(lw, lt, lo))


def _run_untiled(runtime, base: torch.Tensor, seed: int, vae_ts: int, vae_ov: int,
                 tick, amp_dtype=None, decode_amp=None) -> torch.Tensor:
    b, _, h, w = base.shape
    padded, _, _ = pad_to_multiple(base, PAD_MULTIPLE)
    square_pad = pad_to_square(padded)
    x_pm1 = square_pad * 2.0 - 1.0

    lq, mean, inv_std = runtime.vae_encode(x_pm1, vae_ts, vae_ov, amp_dtype=amp_dtype)
    cond = runtime.vision_condition(square_pad)
    noise = torch.stack(
        [seeded_noise(lq.shape[1:], seed + i, lq.device, lq.dtype) for i in range(b)], dim=0)
    sr = runtime.denoise_step(lq, noise, cond)
    dec = runtime.vae_decode(sr, mean, inv_std, vae_ts, vae_ov, amp_dtype=decode_amp)
    tick(1)
    return dec[:, :, :h, :w]


def _run_tiled_batch(runtime, items: list, seeds: list, tile_size: int, tile_overlap: int,
                     vae_ts: int, vae_ov: int, tick, tile_batch: int = 1,
                     amp_dtype=None, decode_amp=None) -> list:
    """一批同尺寸图的分块路径（先补到 16 倍数，可不必先补方形），阶段化执行。

    阶段顺序：全部 VAE 编码 → 全部 DINOv2 条件 → 全部 DiT 瓦片 → 全部 VAE 解码，
    同一 phase 内连续处理所有图，模型在 GPU 上的换入换出次数从 O(批大小) 降到常数级。
    中间结果暂存 CPU（基准图 / latent / 条件），GPU 上同一时刻只有当前阶段的张量。

    单张图时与旧版逐张流程的操作顺序完全相同（逐位一致）。``tile_batch > 1`` 时把相邻的
    若干 DiT 瓦片（以及相应数量的 DINOv2 瓦片）拼成一个 batch 送入；显存不足时自动回退
    逐片重试。所有瓦片 latent 尺寸相同（lt×lt）、条件 token 数也相同，可直接堆叠。

    ``items``: 每项 (1, 3, H, W) 浮点张量（CPU/GPU 均可）；返回每张图的 [-1, 1] 结果（CPU）。
    """
    if not items:
        return []
    device = runtime.load_device
    full_lt = max((tile_size // AE_SCALE // DIT_PATCH) * DIT_PATCH, DIT_PATCH)
    step = max(int(tile_batch), 1)

    prep = []
    for item, seed in zip(items, seeds):
        src = item.detach().float().cpu()
        padded, h, w = pad_to_multiple(src, PAD_MULTIPLE)
        lh, lw = padded.shape[2] // AE_SCALE, padded.shape[3] // AE_SCALE
        fast_item = lh <= full_lt and lw <= full_lt
        entry = {"padded": padded, "h": h, "w": w, "lh": lh, "lw": lw, "seed": seed,
                 # 整张图（补成方形后）放得进一个 DiT 瓦片则按方形整图流程执行
                 # （dit_tile_shape 会把边长夹到 min(lh, lw)，不能用它判定：矩形小图会被误切多块）。
                 "fast": fast_item}
        if fast_item:
            entry["sq"] = pad_to_square(padded)
        prep.append(entry)
    fast = prep[0]["fast"]
    if any(p["fast"] != fast for p in prep):
        # 同批尺寸必然相同，正常不会走到这里；万一混合则逐张处理，保证正确性
        return [_run_tiled_batch(runtime, [item], [seed], tile_size, tile_overlap,
                                 vae_ts, vae_ov, tick, tile_batch, amp_dtype, decode_amp)[0]
                for item, seed in zip(items, seeds)]

    # ---- 阶段 1：VAE 编码 ----
    for p in prep:
        _interrupt()
        x = (p["sq"] if fast else p["padded"]).to(device) * 2.0 - 1.0
        lq, mean, inv_std = runtime.vae_encode(x, vae_ts, vae_ov, amp_dtype=amp_dtype)
        p["lq"] = lq.cpu()
        p["mean"] = mean.cpu()
        p["inv_std"] = inv_std.cpu()
        del x, lq

    if fast:
        # ---- 阶段 2a：DINOv2 条件（整图） ----
        for p in prep:
            _interrupt()
            cond = runtime.vision_condition(p["sq"].to(device))
            p["cond"] = [t.cpu() for t in cond]
            p.pop("padded", None)
        # ---- 阶段 3a：一步流匹配（每图 1 个 DiT 瓦片） ----
        for p in prep:
            _interrupt()
            lq = p["lq"].to(device)
            cond = [t.to(device) for t in p["cond"]]
            noise = seeded_noise(lq.shape[1:], p["seed"], lq.device, lq.dtype).unsqueeze(0)
            sr = runtime.denoise_step(lq, noise, cond)
            tick(1)
            p["sr"] = sr.cpu()
            p["cond"] = None
            del lq, cond, noise, sr
    else:
        lt, lo = dit_tile_shape(tile_size, tile_overlap, prep[0]["lh"], prep[0]["lw"])
        ys = tile_positions(prep[0]["lh"], lt, lo)
        xs = tile_positions(prep[0]["lw"], lt, lo)
        cells = [(hi, wi) for hi in ys for wi in xs]

        # ---- 阶段 2b：DINOv2 条件（逐瓦片；tile_batch>1 时相邻瓦片堆叠成批） ----
        for p in prep:
            crops = [p["padded"][:, :, hi * AE_SCALE:(hi + lt) * AE_SCALE,
                                wi * AE_SCALE:(wi + lt) * AE_SCALE] for hi, wi in cells]
            cond_tiles = {}
            start = 0
            step_v = step
            while start < len(cells):
                _interrupt()
                idx = list(range(start, min(start + step_v, len(cells))))
                group = [crops[j] for j in idx]
                stacked = cond = None
                try:
                    if len(group) == 1:
                        cond = runtime.vision_condition(group[0].to(device))
                        cond_tiles[cells[idx[0]]] = [t.cpu() for t in cond]
                    else:
                        stacked = torch.cat(group, dim=0).to(device)
                        cond = runtime.vision_condition(stacked)
                        for j, cell_idx in enumerate(idx):
                            cond_tiles[cells[cell_idx]] = [t[j:j + 1].cpu() for t in cond]
                    start += len(idx)
                except _OOM_ERRORS:
                    if len(group) == 1:
                        raise
                    stacked = cond = None
                    logging.warning("QG-VOSR2: DINOv2 瓦片批处理显存不足（tile_batch=%d），回退逐片。",
                                    step_v)
                    step_v = 1
                    _empty_cache()
            p["cond_tiles"] = cond_tiles
            del crops
            p.pop("padded", None)

        # ---- 阶段 3b：一步流匹配（逐瓦片，高斯加权融合） ----
        for p in prep:
            _interrupt()
            lq = p["lq"].to(device)
            channels = lq.shape[1]
            noise = seeded_noise((channels, p["lh"], p["lw"]), p["seed"],
                                 lq.device, lq.dtype).unsqueeze(0)
            z = noise
            acc = torch.zeros_like(lq)
            wacc = torch.zeros_like(lq)
            window = smooth_window(lt, lt, device=lq.device)
            cond_tiles = p["cond_tiles"]
            start = 0
            step_d = step
            while start < len(cells):
                _interrupt()
                group = cells[start:start + step_d]
                pairs = cond = velocity = None
                try:
                    if len(group) == 1:
                        hi, wi = group[0]
                        he, we = hi + lt, wi + lt
                        pairs = torch.cat([lq[:, :, hi:he, wi:we], z[:, :, hi:he, wi:we]], dim=1)
                        cond = [t.to(device) for t in cond_tiles[group[0]]]
                        velocity = runtime.dit_velocity(pairs, cond)
                        acc[:, :, hi:he, wi:we] += velocity.to(acc.dtype) * window
                        wacc[:, :, hi:he, wi:we] += window
                    else:
                        pairs = torch.cat(
                            [torch.cat([lq[:, :, hi:hi + lt, wi:wi + lt],
                                        z[:, :, hi:hi + lt, wi:wi + lt]], dim=1)
                             for hi, wi in group], dim=0)
                        n_cond = len(cond_tiles[group[0]])
                        cond = [torch.cat([cond_tiles[key][k].to(device) for key in group], dim=0)
                                for k in range(n_cond)]
                        velocity = runtime.dit_velocity(pairs, cond)
                        for j, (hi, wi) in enumerate(group):
                            acc[:, :, hi:hi + lt, wi:wi + lt] += velocity[j:j + 1].to(acc.dtype) * window
                            wacc[:, :, hi:hi + lt, wi:wi + lt] += window
                    tick(len(group))
                    start += len(group)
                except _OOM_ERRORS:
                    if len(group) == 1:
                        raise
                    # 释放本次批张量后降级为逐片，稍后从同一位置重试
                    pairs = cond = velocity = None
                    logging.warning("QG-VOSR2: DiT 瓦片批处理显存不足（tile_batch=%d），回退逐片。",
                                    step_d)
                    step_d = 1
                    _empty_cache()
            sr = z - acc / wacc
            p["sr"] = sr.cpu()
            p["cond_tiles"] = None
            del lq, z, acc, wacc, sr

    # ---- 阶段 4：VAE 解码 ----
    for p in prep:
        _interrupt()
        dec = runtime.vae_decode(p["sr"], p["mean"], p["inv_std"], vae_ts, vae_ov,
                                 amp_dtype=decode_amp)
        p["out"] = dec[:, :, :p["h"], :p["w"]].cpu()
        del dec, p["sr"], p["lq"], p["mean"], p["inv_std"]
        p.pop("padded", None); p.pop("sq", None); p.pop("cond", None)
    return [p["out"] for p in prep]


def _run_tiled_item(runtime, item: torch.Tensor, seed: int, tile_size: int, tile_overlap: int,
                    vae_ts: int, vae_ov: int, tick, tile_batch: int = 1,
                    amp_dtype=None, decode_amp=None) -> torch.Tensor:
    """单张图的分块路径（``_run_tiled_batch`` 的单图包装，保留供测试与兼容调用）。"""
    return _run_tiled_batch(runtime, [item], [seed], tile_size, tile_overlap,
                            vae_ts, vae_ov, tick, tile_batch, amp_dtype, decode_amp)[0]


def run_upscale(runtime, image: torch.Tensor, upscale: int = 4, seed: int = 42,
                color_alignment: str = "wavelet", tile_size: int = 0, tile_overlap: int = 32,
                vae_tile_size: int = 0, vae_tile_overlap: int = 32,
                tile_batch: int = 1, strength: float = 1.0,
                attention: str = "sdpa", vae_encode_amp: str = "fp32",
                torch_compile: str = "off", vae_decode_amp: str = "fp32") -> torch.Tensor:
    """VOSR2 一步超分入口：image (B, H, W, C) [0,1] → (B, H*k, W*k, 3 或 4) [0,1]。

    输入通道在入口归一化：C >= 3 取前 3 通道给模型；C < 3 取第一通道复制补齐（灰度）。
    C >= 4 时保留第 4 通道作为 alpha：RGB 走模型，alpha 单独双三次放大后拼回第 4 通道，
    输出 4 通道；否则输出 3 通道 RGB。

    strength: 1.0 为完整 VOSR2；0.0 为纯双三次基准（不跑模型）；之间为与双三次基准的
    残差混合（对校色后的输出做 ``base + strength * (sr - base)``）。
    attention: "sdpa"（默认）始终用 PyTorch SDPA；"auto" 仅在 ComfyUI 以
    ``--use-sage-attention`` 启动、显卡为 Ampere 及以上且为 fp16/bf16 时尝试 SageAttention，
    失败或输出含 NaN/Inf 时自动回退 SDPA。
    vae_encode_amp: "fp32"（默认）或 "bf16" autocast 编码；bf16 输出非有限时自动回退 fp32。
    torch_compile: "off"（默认）/ "dit" / "vision" / "all" 的实验性编译开关，失败自动回退。
    vae_decode_amp: "fp32"（默认）或 "bf16" autocast 解码；输出非有限时自动回退 fp32。
    """
    check_settings(upscale, color_alignment, tile_size, tile_overlap, vae_tile_size, vae_tile_overlap,
                   tile_batch=tile_batch, strength=strength, attention=attention,
                   vae_encode_amp=vae_encode_amp, torch_compile=torch_compile,
                   vae_decode_amp=vae_decode_amp)
    if image is None or not torch.is_tensor(image):
        raise ValueError("QG-VOSR2: 需要 IMAGE 输入")
    if image.ndim != 4:
        raise ValueError("QG-VOSR2: IMAGE 应为 4 维 (B, H, W, C)，收到 %r" % (tuple(image.shape),))
    channels = int(image.shape[-1])
    if channels < 1:
        raise ValueError("QG-VOSR2: IMAGE 没有通道，形状 %r" % (tuple(image.shape),))
    if not bool(torch.isfinite(image).all()):
        raise ValueError("QG-VOSR2: IMAGE 输入包含 NaN 或 Inf")
    # 通道归一化：>=3 通道取前 3 给模型，1/2 通道用首通道复制补齐；第 4 通道作为 alpha 单独保留
    alpha = None
    if channels >= 4:
        alpha = image[..., 3:4].contiguous()
        image = image[..., :3].contiguous()
    elif channels < 3:
        image = image[..., :1].expand(*image.shape[:-1], 3).contiguous()
    b, h0, w0, _ = image.shape
    if b < 1 or h0 < 1 or w0 < 1:
        raise ValueError("QG-VOSR2: IMAGE 尺寸非法: %r" % (tuple(image.shape),))

    device = runtime.load_device
    target = (h0 * upscale, w0 * upscale)
    th, tw = target
    strength = float(strength)

    def _bicubic(src_item: torch.Tensor) -> torch.Tensor:
        return F.interpolate(src_item, size=target, mode="bicubic").clamp(0.0, 1.0)

    def _finish(rgb01: torch.Tensor) -> torch.Tensor:
        """(B, H*k, W*k, 3) 结果拼上双三次放大的 alpha（若有）→ 4 通道；无 alpha 原样返回。"""
        if alpha is None:
            return rgb01
        a = _bicubic(alpha.detach().float().movedim(-1, 1).to(device))
        return torch.cat([rgb01, a.cpu().movedim(1, -1)], dim=-1).contiguous()

    if strength <= 0.0:
        # 纯双三次基准：不加载模型、不跑推理
        base = _bicubic(image.detach().float().movedim(-1, 1).to(device))
        return _finish(base.cpu().movedim(1, -1).contiguous())
    set_attention_mode(attention)
    encode_amp = resolve_encode_amp(vae_encode_amp)
    decode_amp = resolve_decode_amp(vae_decode_amp)
    if torch_compile != "off" and hasattr(runtime, "enable_compile"):
        runtime.enable_compile(torch_compile)
    # 只读显存建议（不改写用户参数）；可用 QG_VOSR2_NO_VRAM_ADVICE=1 静默
    warn_vram_advice(th, tw, tile_size, vae_tile_size, tile_batch,
                     getattr(runtime, "compute_dtype", None))

    if tile_size == 0 and (th > 512 or tw > 512):
        logging.warning(
            "QG-VOSR2: 输出 %dx%d 超过原生 512px，但 tile_size=0（关闭 DiT 分块），"
            "画质大概率下降；建议设 tile_size=512。", tw, th)
    if vae_tile_size == 0 and (th > 1024 or tw > 1024):
        logging.warning(
            "QG-VOSR2: 输出 %dx%d 且 vae_tile_size=0（关闭 VAE 分块），整图一次性解码"
            "很容易显存不足；建议设 vae_tile_size=512。", tw, th)

    def _blend(base01: torch.Tensor, sr01: torch.Tensor) -> torch.Tensor:
        if strength >= 1.0:
            return sr01
        return (base01 + strength * (sr01 - base01)).clamp(0.0, 1.0)

    def _infer() -> torch.Tensor:
        if tile_size > 0:
            total_ticks = b * count_dit_tiles(th, tw, tile_size, tile_overlap)
            tick = _progress_ticker(total_ticks)
            # 基准图在 GPU 上双三次放大后立刻转存 CPU：整批大图不会常驻显存
            bases = []
            for i in range(b):
                _interrupt()
                src_i = image[i:i + 1].detach().float().movedim(-1, 1).to(device)
                bases.append(_bicubic(src_i).cpu())
                del src_i
            outs = _run_tiled_batch(runtime, bases, [seed + i for i in range(b)],
                                    tile_size, tile_overlap, vae_tile_size, vae_tile_overlap,
                                    tick, tile_batch, amp_dtype=encode_amp, decode_amp=decode_amp)
            items = []
            for i in range(b):
                item01 = (outs[i].clamp(-1.0, 1.0) + 1.0) / 2.0
                items.append(_blend(bases[i], align_color(item01, bases[i], color_alignment)))
            return torch.cat(items, dim=0)
        src = image.detach().float().movedim(-1, 1).to(device)
        base = _bicubic(src)
        tick = _progress_ticker(max(1, b))
        pm1 = _run_untiled(runtime, base, seed, vae_tile_size, vae_tile_overlap, tick,
                           amp_dtype=encode_amp, decode_amp=decode_amp)
        base_cpu = base.cpu()
        return _blend(base_cpu, align_color(((pm1.clamp(-1.0, 1.0) + 1.0) / 2.0).cpu(),
                                            base_cpu, color_alignment))

    out01 = _infer()
    # SageAttention 是低精度注意力，只能在最后按输出兜底：含 NaN/Inf 时禁用 sage 并用 SDPA 重跑
    if attention == "auto" and sage_calls() > 0 and not bool(torch.isfinite(out01).all()):
        mark_sage_broken("输出含 NaN/Inf")
        set_attention_mode("sdpa")
        out01 = _infer()
    # bf16 VAE autocast 在部分显卡/尺寸上可能溢出：输出非有限时逐级回退 fp32 重跑。
    # 先回退解码（保留编码的 bf16 加速），仍非有限再回退编码。
    if decode_amp is not None and not bool(torch.isfinite(out01).all()):
        logging.warning("[QG-VOSR2] vae_decode_amp=bf16 输出含 NaN/Inf，回退 fp32 解码重跑。")
        decode_amp = None
        out01 = _infer()
    if encode_amp is not None and not bool(torch.isfinite(out01).all()):
        logging.warning("[QG-VOSR2] vae_encode_amp=bf16 输出含 NaN/Inf，回退 fp32 编码重跑。")
        encode_amp = None
        out01 = _infer()
    if not bool(torch.isfinite(out01).all()):
        logging.warning("QG-VOSR2: 重跑后输出仍含 NaN/Inf，请检查输入或改用其它 dtype/参数。")

    return _finish(out01.movedim(1, -1).contiguous())


__all__ = [
    "run_upscale", "check_settings", "count_dit_tiles", "align_color", "gaussian_blur",
    "adain_color", "wavelet_color", "tile_positions", "smooth_window", "dit_tile_shape",
    "vae_tile_shape", "encode_latent", "decode_latent", "seeded_noise", "pad_to_multiple",
    "pad_to_square", "VAE_ENCODE_AMPS", "VAE_DECODE_AMPS", "COMPILE_MODES",
    "resolve_encode_amp", "resolve_decode_amp",
]
