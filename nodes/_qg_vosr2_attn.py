# -*- coding: utf-8 -*-
"""注意力后端分发（自写）：默认 PyTorch SDPA，支持时启用 SageAttention。

启用 SageAttention 的条件（全部满足才会尝试，否则静默回退 SDPA）：

* 当前后端模式为 ``auto``；
* 输入在 CUDA 上且为 fp16 / bf16（SageAttention 不支持 fp32）；
* 显卡计算能力 >= 8.0（Ampere 及以上）；
* ComfyUI 的 ``comfy.ldm.modules.attention`` 导入 SageAttention 成功
  （即模块级 ``SAGE_ATTENTION_IS_AVAILABLE`` 为 True）。

调用失败（例如运行库不兼容）时记录一次警告并永久回退 SDPA，不影响结果正确性。
SageAttention 采用低精度注意力（QK 量化），输出与 SDPA 有极小数值差异。
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

ATTENTION_MODES = ("auto", "sdpa")

_state = {"mode": "sdpa", "sage_broken": False}


def set_attention_mode(mode: str) -> None:
    """由管线入口设置当前注意力后端：``auto`` 或 ``sdpa``。"""
    mode = str(mode)
    if mode not in ATTENTION_MODES:
        raise ValueError("QG-VOSR2: attention 只能是 %s，收到 %r"
                         % ("/".join(ATTENTION_MODES), mode))
    _state["mode"] = mode


def get_attention_mode() -> str:
    return _state["mode"]


def _sage_usable(q: torch.Tensor) -> bool:
    if _state["sage_broken"]:
        return False
    if q.device.type != "cuda" or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        major, minor = torch.cuda.get_device_capability(q.device)
    except Exception:
        return False
    if (major, minor) < (8, 0):
        return False
    try:
        from comfy.ldm.modules import attention as comfy_attn
    except Exception:
        return False
    return bool(getattr(comfy_attn, "SAGE_ATTENTION_IS_AVAILABLE", False))


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q/k/v 形状 (B, heads, tokens, head_dim)，无 mask，返回同形状。

    ``auto`` 且设备满足条件时走 ComfyUI 的 ``attention_sage``（HND 布局直通），
    否则返回 ``F.scaled_dot_product_attention``。
    """
    if _state["mode"] == "auto" and _sage_usable(q):
        try:
            from comfy.ldm.modules.attention import attention_sage
            # 已按 (B, heads, tokens, head_dim) 布局排好，HND 直通；SageAttention 需连续内存
            return attention_sage(q.contiguous(), k.contiguous(), v.contiguous(), int(q.shape[1]),
                                  skip_reshape=True, skip_output_reshape=True)
        except Exception as exc:  # 任何运行时失败都不应中断推理
            _state["sage_broken"] = True
            logging.warning("[QG-VOSR2] SageAttention 调用失败，后续回退 SDPA：%s", exc)
    return F.scaled_dot_product_attention(q, k, v)


__all__ = [
    "ATTENTION_MODES", "set_attention_mode", "get_attention_mode", "scaled_dot_product_attention",
]
