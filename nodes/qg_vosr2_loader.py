# -*- coding: utf-8 -*-
"""QG_VOSR2Loader —— 加载 VOSR 2.0 模型包（DiT + Qwen-Image 2D VAE + DINOv2-L）。"""

from __future__ import annotations

from comfy_api.latest import io

from . import _qg_vosr2_bundle as bundle


class QGVosr2Loader(io.ComfyNode):
    CATEGORY = "QG-VOSR2"
    DESCRIPTION = (
        "VOSR 2.0（一步 1.4B）模型加载器：读取 models/vosr2/<模型包>/ 下的 "
        "LightningDiT、Qwen-Image 2D VAE 与 DINOv2-L 视觉编码器，输出可复用的模型对象。"
        "同一模型包 + dtype 重复执行时直接复用已加载实例。"
    )
    SEARCH_ALIASES = [
        "vosr", "vosr2", "vosr 2.0", "vosr2 loader", "super resolution", "one step sr",
        "超分", "超分模型", "图像放大", "一步超分", "qg",
    ]

    @classmethod
    def define_schema(cls):
        options = bundle.bundle_choices()
        return io.Schema(
            node_id="QG_VOSR2Loader",
            display_name="VOSR2 Model Loader",
            category=cls.CATEGORY,
            description=cls.DESCRIPTION,
            search_aliases=cls.SEARCH_ALIASES,
            inputs=[
                io.Combo.Input(
                    "model", options=options, default=options[0],
                    tooltip="models/vosr2/ 下的模型包文件夹（含 args.json）；默认 VOSR2。"),
                io.Combo.Input(
                    "dtype", options=["default", "fp16", "bf16"], default="default",
                    tooltip="DiT 与视觉编码器的计算精度；default 跟随 ComfyUI 判定（部分显卡如 GTX 16 系会被判为 fp32，显存不足时请改选 fp16 或 bf16）。VAE 固定 fp32。"),
            ],
            outputs=[
                io.Custom("QG_VOSR2_MODEL").Output(
                    "model", tooltip="传给 VOSR2 Upscale 的模型对象。"),
            ],
        )

    @classmethod
    def execute(cls, model="VOSR2", dtype="default"):
        runtime = bundle.load_runtime(model, dtype)
        return io.NodeOutput(runtime)


NODES = [QGVosr2Loader]

__all__ = ["NODES", "QGVosr2Loader"]
