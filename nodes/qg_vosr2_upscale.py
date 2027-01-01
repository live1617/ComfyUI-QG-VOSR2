# -*- coding: utf-8 -*-
"""QG_VOSR2Upscale —— VOSR 2.0 一步超分放大（支持批量与 DiT / VAE 两级分块）。"""

from __future__ import annotations

import math

from comfy_api.latest import io

from . import _qg_vosr2_attn as attn
from . import _qg_vosr2_pipeline as pipe

_MAX_SEED = 0xFFFFFFFFFFFFFFFF


class QGVosr2Upscale(io.ComfyNode):
    CATEGORY = "QG-VOSR2"
    DESCRIPTION = (
        "VOSR 2.0 一步超分：先把输入双三次放大到目标尺寸，再经 VAE 编码 / DINOv2 条件 / "
        "一步流匹配 / VAE 解码，最后按 wavelet、adain 或 none 与双三次基准做校色。"
        "strength < 1 时把结果与双三次基准做残差混合（0 = 纯双三次）。"
        "输出超过 512px 建议保持 tile_size=512；VAE 分块默认 512（显存紧的显卡上更快也更省）。"
        "VAE 编码 / 解码可分别选 bf16 autocast 加速（默认 fp32，异常时自动回退）。"
    )
    SEARCH_ALIASES = [
        "vosr", "vosr2", "vosr 2.0", "vosr upscale", "super resolution", "image upscale",
        "one step upscale", "超分", "超分放大", "图像放大", "画质提升", "qg",
    ]

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_VOSR2Upscale",
            display_name="VOSR2 Upscale",
            category=cls.CATEGORY,
            description=cls.DESCRIPTION,
            search_aliases=cls.SEARCH_ALIASES,
            inputs=[
                io.Custom("QG_VOSR2_MODEL").Input(
                    "model", tooltip="来自 VOSR2 Model Loader 的模型对象。"),
                io.Image.Input("image", tooltip="待放大的图像批次；1/2 通道按首通道补齐为 RGB；4 通道时第 4 通道作为 alpha 单独双三次放大并保留，输出 4 通道（3 通道输入输出 3 通道）。"),
                io.Int.Input(
                    "upscale", default=4, min=1, max=16, step=1,
                    tooltip="输出倍率（1–16，精确尺寸 = 输入 × 倍率）。超过 4 倍时效果视原图而定。"),
                io.Int.Input(
                    "seed", default=42, min=0, max=_MAX_SEED,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                    tooltip="latent 噪声种子；批次第 i 张使用 seed + i。"),
                io.Combo.Input(
                    "color_alignment", options=["wavelet", "adain", "none"], default="wavelet",
                    tooltip="与双三次基准的校色方式：wavelet（默认，保高频换低频色）/ adain / 不校色。"),
                io.Int.Input(
                    "tile_size", default=512, min=0, max=4096, step=64,
                    tooltip="DiT 分块边长（像素，建议 512）；0 关闭分块。输出超过 512px 时务必开启。"),
                io.Int.Input(
                    "tile_overlap", default=64, min=0, max=512, step=8,
                    tooltip="DiT 分块重叠（像素），须小于 tile_size。"),
                io.Int.Input(
                    "vae_tile_size", default=512, min=0, max=8192, step=64,
                    tooltip="VAE 分块边长（像素，默认 512）；0 关闭分块、整图一次编解码（显存与耗时随尺寸平方增长）。"),
                io.Int.Input(
                    "vae_tile_overlap", default=128, min=0, max=512, step=8,
                    tooltip="VAE 分块重叠（像素），须小于 vae_tile_size。"),
                io.Int.Input(
                    "tile_batch", default=1, min=1, max=8, step=1,
                    tooltip="瓦片批处理数（1–8，同时作用于 DiT 与 DINOv2 瓦片）：1 = 逐片推理（与旧版逐位一致）；"
                            "大于 1 时把相邻瓦片拼批送入，更快但更耗显存，且与逐片有极小数值差异；显存不足时自动回退逐片。"),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=1.0, step=0.01,
                    tooltip="强度（0–1）：1 = 完整 VOSR2；0 = 纯双三次基准（不跑模型）；中间值按 base + strength × (sr − base) 与双三次基准混合。"),
                io.Combo.Input(
                    "attention", options=list(attn.ATTENTION_MODES), default="sdpa",
                    tooltip="注意力后端：sdpa（默认）= 始终 PyTorch SDPA，数值与参考实现最接近；"
                            "auto = 仅当 ComfyUI 以 --use-sage-attention 启动、显卡为 Ampere 及以上且为 fp16/bf16 时启用 SageAttention，"
                            "调用失败或输出异常时自动回退 SDPA。"),
                io.Combo.Input(
                    "vae_encode_amp", options=list(pipe.VAE_ENCODE_AMPS), default="fp32",
                    tooltip="VAE 编码精度：fp32（默认，与参考实现一致）；bf16 = 编码用 bf16 autocast（权重仍 fp32），"
                            "在原生支持 bf16 的显卡（Ampere 及以上）上通常更快，但额外转换缓冲可能让显存峰值略升；"
                            "输出异常时自动回退 fp32。（fp16 实测会出 NaN，不提供）"),
                io.Combo.Input(
                    "torch_compile", options=list(pipe.COMPILE_MODES), default="off",
                    tooltip="实验性 torch.compile：off（默认）/ dit / vision / all。"
                            "首次编译需数分钟且每个新瓦片形状会重编译，失败自动回退；仅建议折腾性能的显卡尝试。"),
                io.Combo.Input(
                    "vae_decode_amp", options=list(pipe.VAE_DECODE_AMPS), default="fp32",
                    tooltip="VAE 解码精度：fp32（默认，与参考实现一致）；bf16 = 解码用 bf16 autocast（权重仍 fp32），"
                            "在原生支持 bf16 的显卡（Ampere 及以上）上通常更快，显存峰值可能略升；"
                            "输出异常时自动回退 fp32（先回退解码，保留编码的 bf16 加速）。"),
            ],
            outputs=[
                io.Image.Output("image", tooltip="放大并校色后的图像批次。"),
            ],
        )

    @classmethod
    def validate_inputs(cls, image=None, upscale=4, seed=42, color_alignment="wavelet",
                        tile_size=512, tile_overlap=64, vae_tile_size=512, vae_tile_overlap=128,
                        tile_batch=1, strength=1.0, attention="sdpa",
                        vae_encode_amp="fp32", torch_compile="off",
                        vae_decode_amp="fp32", **_kwargs):
        # 注意：声明 **_kwargs 后 ComfyUI 不再对输入做内置的 min/max/combo 检查，
        # 因此这里必须把 schema 里的范围限制完整重做一遍。
        try:
            upscale = int(upscale)
            seed = int(seed)
            tile_size = int(tile_size)
            tile_overlap = int(tile_overlap)
            vae_tile_size = int(vae_tile_size)
            vae_tile_overlap = int(vae_tile_overlap)
            tile_batch = int(tile_batch)
        except (TypeError, ValueError):
            return "QG-VOSR2: upscale / seed / 分块与 tile_batch 参数必须是整数。"
        try:
            strength = float(strength)
        except (TypeError, ValueError):
            return "QG-VOSR2: strength 必须是数字。"
        if upscale < 1 or upscale > 16:
            return "QG-VOSR2: upscale 必须在 1–16 之间，收到 %d。" % upscale
        if seed < 0 or seed > _MAX_SEED:
            return "QG-VOSR2: seed 必须在 0–%d 之间，收到 %d。" % (_MAX_SEED, seed)
        if tile_size < 0 or tile_size > 4096:
            return "QG-VOSR2: tile_size 必须在 0–4096 之间，收到 %d。" % tile_size
        if tile_overlap < 0 or tile_overlap > 512:
            return "QG-VOSR2: tile_overlap 必须在 0–512 之间，收到 %d。" % tile_overlap
        if tile_size > 0 and tile_overlap >= tile_size:
            return "QG-VOSR2: tile_overlap (%d) 必须小于 tile_size (%d)。" % (tile_overlap, tile_size)
        if vae_tile_size < 0 or vae_tile_size > 8192:
            return "QG-VOSR2: vae_tile_size 必须在 0–8192 之间，收到 %d。" % vae_tile_size
        if vae_tile_overlap < 0 or vae_tile_overlap > 512:
            return "QG-VOSR2: vae_tile_overlap 必须在 0–512 之间，收到 %d。" % vae_tile_overlap
        if vae_tile_size > 0 and vae_tile_overlap >= vae_tile_size:
            return "QG-VOSR2: vae_tile_overlap (%d) 必须小于 vae_tile_size (%d)。" % (
                vae_tile_overlap, vae_tile_size)
        if color_alignment not in pipe.COLOR_MODES:
            return "QG-VOSR2: color_alignment 只能是 %s。" % " / ".join(pipe.COLOR_MODES)
        if tile_batch < 1 or tile_batch > 8:
            return "QG-VOSR2: tile_batch 必须在 1–8 之间，收到 %d。" % tile_batch
        if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
            return "QG-VOSR2: strength 必须在 0.0–1.0 之间，收到 %r。" % (strength,)
        if attention not in attn.ATTENTION_MODES:
            return "QG-VOSR2: attention 只能是 %s。" % " / ".join(attn.ATTENTION_MODES)
        if vae_encode_amp not in pipe.VAE_ENCODE_AMPS:
            return "QG-VOSR2: vae_encode_amp 只能是 %s。" % " / ".join(pipe.VAE_ENCODE_AMPS)
        if vae_decode_amp not in pipe.VAE_DECODE_AMPS:
            return "QG-VOSR2: vae_decode_amp 只能是 %s。" % " / ".join(pipe.VAE_DECODE_AMPS)
        if torch_compile not in pipe.COMPILE_MODES:
            return "QG-VOSR2: torch_compile 只能是 %s。" % " / ".join(pipe.COMPILE_MODES)
        return True

    @classmethod
    def execute(cls, model, image, upscale=4, seed=42, color_alignment="wavelet",
                tile_size=512, tile_overlap=64, vae_tile_size=512, vae_tile_overlap=128,
                tile_batch=1, strength=1.0, attention="sdpa",
                vae_encode_amp="fp32", torch_compile="off", vae_decode_amp="fp32"):
        result = pipe.run_upscale(
            model, image,
            upscale=int(upscale), seed=int(seed), color_alignment=str(color_alignment),
            tile_size=int(tile_size), tile_overlap=int(tile_overlap),
            vae_tile_size=int(vae_tile_size), vae_tile_overlap=int(vae_tile_overlap),
            tile_batch=int(tile_batch), strength=float(strength), attention=str(attention),
            vae_encode_amp=str(vae_encode_amp), torch_compile=str(torch_compile),
            vae_decode_amp=str(vae_decode_amp),
        )
        return io.NodeOutput(result)


NODES = [QGVosr2Upscale]

__all__ = ["NODES", "QGVosr2Upscale"]
