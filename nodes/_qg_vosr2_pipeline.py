# -*- coding: utf-8 -*-
"""QG-VOSR2 推理几何与校色（与模型无关的纯函数）+ 端到端编排。

流程：双三次预放大 → 右/下补边到 16 倍数（整图路径再补成方形）→ VAE 编码取均值
→ DINOv2-L 条件 → 一步流匹配（t=1 → 0）→ VAE 解码 → 裁剪回目标尺寸 → 校色。
DiT 与 VAE 各自独立分块（高斯加权融合），整图放得下单个瓦片时走不分块路径。
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F

from ._qg_vosr2_attn import ATTENTION_MODES, set_attention_mode

AE_SCALE = 8        # Qwen 2D VAE 空间压缩倍数
DIT_PATCH = 2       # DiT patch 边长（latent 空间）
PAD_MULTIPLE = AE_SCALE * DIT_PATCH  # 16
COLOR_MODES = ("wavelet", "adain", "none")
COLOR_SIGMA = 5.0
TILE_BLEND_VAR = 0.01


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


def smooth_window(h: int, w: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(h, w) 二维高斯权重：中心浓、边缘淡，归一化坐标按 tile 自身尺寸。"""
    mid_y, mid_x = (h - 1) / 2.0, (w - 1) / 2.0
    ys = torch.arange(h, dtype=torch.float32, device=device)
    xs = torch.arange(w, dtype=torch.float32, device=device)
    wy = torch.exp(-(((ys - mid_y) / float(h)) ** 2) / (2.0 * TILE_BLEND_VAR))
    wx = torch.exp(-(((xs - mid_x) / float(w)) ** 2) / (2.0 * TILE_BLEND_VAR))
    return (wy[:, None] * wx[None, :]).to(dtype)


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
def _latent_stats(vae, device):
    mean = torch.tensor(vae.latents_mean, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    inv_std = 1.0 / torch.tensor(vae.latents_std, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    return mean, inv_std


def _encode_plain(vae, x_pm1: torch.Tensor):
    mean, inv_std = _latent_stats(vae, x_pm1.device)
    z = vae.encode_mean(x_pm1)
    return (z - mean) * inv_std, mean, inv_std


def _decode_plain(vae, z_norm: torch.Tensor, mean, inv_std) -> torch.Tensor:
    return vae.decode(z_norm / inv_std + mean)


def encode_latent(vae, x_pm1: torch.Tensor, tile_size: int = 0, tile_overlap: int = 0):
    """x_pm1: (B, 3, H, W) 在 [-1, 1]。返回 (归一化 latent, mean, inv_std)。"""
    if not tile_size or tile_size <= 0:
        return _encode_plain(vae, x_pm1)

    orig_h, orig_w = x_pm1.shape[-2], x_pm1.shape[-1]
    pad, _, _ = pad_to_multiple(x_pm1, AE_SCALE)
    lh, lw = pad.shape[-2] // AE_SCALE, pad.shape[-1] // AE_SCALE
    # 先用未夹取的完整瓦片边长判断能否整张放下：非方形图只要最长边 <= 瓦片就不必分块
    # （vae_tile_shape 会把边长夹到 min(lh, lw)，直接拿它判断会把矩形小图误切多块）。
    full_lt = max(tile_size // AE_SCALE, 1)
    if lh <= full_lt and lw <= full_lt:
        return _encode_plain(vae, pad)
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
            z_tile, mean, inv_std = _encode_plain(vae, tile)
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
                  tile_size: int = 0, tile_overlap: int = 0) -> torch.Tensor:
    """把归一化 latent 解回 [-1, 1] 像素（可选分块）。"""
    if not tile_size or tile_size <= 0:
        return _decode_plain(vae, z_norm, mean, inv_std)

    b, _, lh, lw = z_norm.shape
    full_lt = max(tile_size // AE_SCALE, 1)
    if lh <= full_lt and lw <= full_lt:
        return _decode_plain(vae, z_norm, mean, inv_std)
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
            pix = _decode_plain(vae, z_norm[:, :, hi:he, wi:we], mean, inv_std)
            acc[:, :, hi * AE_SCALE:he * AE_SCALE, wi * AE_SCALE:we * AE_SCALE] += pix * window
            wacc[:, :, hi * AE_SCALE:he * AE_SCALE, wi * AE_SCALE:we * AE_SCALE] += window
    return (acc / wacc).clamp(-1.0, 1.0)


# --------------------------------------------------------------------------
# 端到端编排
# --------------------------------------------------------------------------
def check_settings(upscale: int, color_alignment: str, tile_size: int, tile_overlap: int,
                   vae_tile_size: int, vae_tile_overlap: int,
                   tile_batch: int = 1, strength: float = 1.0, attention: str = "auto") -> None:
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
                 tick) -> torch.Tensor:
    b, _, h, w = base.shape
    padded, _, _ = pad_to_multiple(base, PAD_MULTIPLE)
    square_pad = pad_to_square(padded)
    x_pm1 = square_pad * 2.0 - 1.0

    lq, mean, inv_std = runtime.vae_encode(x_pm1, vae_ts, vae_ov)
    cond = runtime.vision_condition(square_pad)
    noise = torch.stack(
        [seeded_noise(lq.shape[1:], seed + i, lq.device, lq.dtype) for i in range(b)], dim=0)
    sr = runtime.denoise_step(lq, noise, cond)
    dec = runtime.vae_decode(sr, mean, inv_std, vae_ts, vae_ov)
    tick(1)
    return dec[:, :, :h, :w]


def _run_tiled_item(runtime, item: torch.Tensor, seed: int, tile_size: int, tile_overlap: int,
                    vae_ts: int, vae_ov: int, tick, tile_batch: int = 1) -> torch.Tensor:
    """单张图的分块路径（先补到 16 倍数，可不必先补方形）。

    tile_batch > 1 时把相邻的若干 DiT 瓦片拼成一个 batch 送入骨干；
    所有瓦片 latent 尺寸相同（lt×lt），条件 token 数也相同，可直接堆叠。
    """
    _, _, h, w = item.shape
    padded, _, _ = pad_to_multiple(item, PAD_MULTIPLE)
    lh, lw = padded.shape[2] // AE_SCALE, padded.shape[3] // AE_SCALE
    full_lt = max((tile_size // AE_SCALE // DIT_PATCH) * DIT_PATCH, DIT_PATCH)

    if lh <= full_lt and lw <= full_lt:
        # 整张图（补成方形后）放得进一个 DiT 瓦片：按 untiled 的方形流程执行
        # （dit_tile_shape 会把边长夹到 min(lh, lw)，不能用它判定：矩形小图会被误切多块）。
        sq = pad_to_square(padded)
        lq, mean, inv_std = runtime.vae_encode(sq * 2.0 - 1.0, vae_ts, vae_ov)
        cond = runtime.vision_condition(sq)
        noise = seeded_noise(lq.shape[1:], seed, lq.device, lq.dtype).unsqueeze(0)
        sr = runtime.denoise_step(lq, noise, cond)
        tick(1)
    else:
        lt, lo = dit_tile_shape(tile_size, tile_overlap, lh, lw)
        lq, mean, inv_std = runtime.vae_encode(padded * 2.0 - 1.0, vae_ts, vae_ov)
        channels = lq.shape[1]
        ys = tile_positions(lh, lt, lo)
        xs = tile_positions(lw, lt, lo)
        cond_tiles = {}
        for hi in ys:
            for wi in xs:
                _interrupt()
                cond_tiles[(hi, wi)] = runtime.vision_condition(
                    padded[:, :, hi * AE_SCALE:(hi + lt) * AE_SCALE,
                           wi * AE_SCALE:(wi + lt) * AE_SCALE])

        noise = seeded_noise((channels, lh, lw), seed, lq.device, lq.dtype).unsqueeze(0)
        z = noise
        acc = torch.zeros_like(lq)
        wacc = torch.zeros_like(lq)
        window = smooth_window(lt, lt, device=lq.device)
        cells = [(hi, wi) for hi in ys for wi in xs]
        step = max(int(tile_batch), 1)
        for start in range(0, len(cells), step):
            _interrupt()
            group = cells[start:start + step]
            if len(group) == 1:
                hi, wi = group[0]
                he, we = hi + lt, wi + lt
                pair = torch.cat([lq[:, :, hi:he, wi:we], z[:, :, hi:he, wi:we]], dim=1)
                velocity = runtime.dit_velocity(pair, cond_tiles[(hi, wi)])
                acc[:, :, hi:he, wi:we] += velocity.to(acc.dtype) * window
                wacc[:, :, hi:he, wi:we] += window
            else:
                pairs = torch.cat(
                    [torch.cat([lq[:, :, hi:hi + lt, wi:wi + lt], z[:, :, hi:hi + lt, wi:wi + lt]], dim=1)
                     for hi, wi in group], dim=0)
                n_cond = len(cond_tiles[group[0]])
                cond = [torch.cat([cond_tiles[key][k] for key in group], dim=0)
                        for k in range(n_cond)]
                velocity = runtime.dit_velocity(pairs, cond)
                for j, (hi, wi) in enumerate(group):
                    acc[:, :, hi:hi + lt, wi:wi + lt] += velocity[j:j + 1].to(acc.dtype) * window
                    wacc[:, :, hi:hi + lt, wi:wi + lt] += window
            tick(len(group))
        sr = z - acc / wacc

    dec = runtime.vae_decode(sr, mean, inv_std, vae_ts, vae_ov)
    return dec[:, :, :h, :w]


def run_upscale(runtime, image: torch.Tensor, upscale: int = 4, seed: int = 42,
                color_alignment: str = "wavelet", tile_size: int = 0, tile_overlap: int = 32,
                vae_tile_size: int = 0, vae_tile_overlap: int = 32,
                tile_batch: int = 1, strength: float = 1.0,
                attention: str = "auto") -> torch.Tensor:
    """VOSR2 一步超分入口：image (B, H, W, 3) [0,1] → (B, H*k, W*k, 3) [0,1]。

    strength: 1.0 为完整 VOSR2；0.0 为纯双三次基准（不跑模型）；之间为与双三次基准的
    残差混合（对校色后的输出做 ``base + strength * (sr - base)``）。
    attention: "auto" 在支持的显卡/精度上启用 SageAttention，"sdpa" 始终用 PyTorch SDPA。
    """
    check_settings(upscale, color_alignment, tile_size, tile_overlap, vae_tile_size, vae_tile_overlap,
                   tile_batch=tile_batch, strength=strength, attention=attention)
    if image is None or not torch.is_tensor(image):
        raise ValueError("QG-VOSR2: 需要 IMAGE 输入")
    if image.ndim != 4:
        raise ValueError("QG-VOSR2: IMAGE 应为 4 维 (B, H, W, C)，收到 %r" % (tuple(image.shape),))
    if image.shape[-1] != 3:
        raise ValueError("QG-VOSR2: 只支持 3 通道 RGB，收到 %d 通道" % image.shape[-1])
    b, h0, w0, _ = image.shape
    if b < 1 or h0 < 1 or w0 < 1:
        raise ValueError("QG-VOSR2: IMAGE 尺寸非法: %r" % (tuple(image.shape),))

    device = runtime.load_device
    target = (h0 * upscale, w0 * upscale)
    th, tw = target
    strength = float(strength)

    def _bicubic(src_item: torch.Tensor) -> torch.Tensor:
        return F.interpolate(src_item, size=target, mode="bicubic").clamp(0.0, 1.0)

    if strength <= 0.0:
        # 纯双三次基准：不加载模型、不跑推理
        base = _bicubic(image.detach().float().movedim(-1, 1).to(device))
        return base.cpu().movedim(1, -1).contiguous()
    set_attention_mode(attention)

    if tile_size == 0 and (th > 512 or tw > 512):
        logging.warning(
            "QG-VOSR2: 输出 %dx%d 超过原生 512px，但 tile_size=0（关闭 DiT 分块），"
            "画质大概率下降；建议设 tile_size=512。", tw, th)
    if vae_tile_size == 0 and (th > 1024 or tw > 1024):
        logging.warning(
            "QG-VOSR2: 输出 %dx%d 且 vae_tile_size=0（关闭 VAE 分块），整图一次性解码"
            "很容易显存不足；建议设 vae_tile_size=1024。", tw, th)

    def _blend(base01: torch.Tensor, sr01: torch.Tensor) -> torch.Tensor:
        if strength >= 1.0:
            return sr01
        return (base01 + strength * (sr01 - base01)).clamp(0.0, 1.0)

    if tile_size > 0:
        total_ticks = b * count_dit_tiles(th, tw, tile_size, tile_overlap)
        tick = _progress_ticker(total_ticks)
        items = []
        # 逐 item 放大基准并推理：整批大图基准常驻显存会随批大小成倍增长
        for i in range(b):
            _interrupt()
            src_i = image[i:i + 1].detach().float().movedim(-1, 1).to(device)
            base_i = _bicubic(src_i)
            item_pm1 = _run_tiled_item(runtime, base_i, seed + i, tile_size, tile_overlap,
                                       vae_tile_size, vae_tile_overlap, tick, tile_batch=tile_batch)
            item01 = ((item_pm1.clamp(-1.0, 1.0) + 1.0) / 2.0).cpu()
            base_cpu = base_i.cpu()
            items.append(_blend(base_cpu, align_color(item01, base_cpu, color_alignment)))
            del src_i, base_i
        out01 = torch.cat(items, dim=0)
    else:
        src = image.detach().float().movedim(-1, 1).to(device)
        base = _bicubic(src)
        tick = _progress_ticker(max(1, b))
        pm1 = _run_untiled(runtime, base, seed, vae_tile_size, vae_tile_overlap, tick)
        base_cpu = base.cpu()
        out01 = _blend(base_cpu, align_color(((pm1.clamp(-1.0, 1.0) + 1.0) / 2.0).cpu(),
                                             base_cpu, color_alignment))

    return out01.movedim(1, -1).contiguous()


__all__ = [
    "run_upscale", "check_settings", "count_dit_tiles", "align_color", "gaussian_blur",
    "adain_color", "wavelet_color", "tile_positions", "smooth_window", "dit_tile_shape",
    "vae_tile_shape", "encode_latent", "decode_latent", "seeded_noise", "pad_to_multiple",
    "pad_to_square",
]
