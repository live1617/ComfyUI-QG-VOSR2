# -*- coding: utf-8 -*-
"""注意力后端分发（自写）：默认 PyTorch SDPA，仅在显式要求时尝试 SageAttention。

``attention="auto"`` 启用 SageAttention 需同时满足（否则静默用 SDPA）：

* ComfyUI 以 ``--use-sage-attention`` 启动（``model_management.sage_attention_enabled()``）；
* 输入在 CUDA 上且为 fp16 / bf16（SageAttention 不支持 fp32）；
* 显卡计算能力 >= 8.0（Ampere 及以上）；
* 能导入 ``sageattention.sageattn``。

本模块直接调用 ``sageattention.sageattn`` 并自行捕获异常：ComfyUI 的 ``attention_sage``
会在内部吞掉异常，导致失败无法被上层感知。任何一次调用失败或上层检测到输出含不可用数值
时，都会永久禁用 SageAttention 并回退 SDPA（只告警一次）。
模式与计数保存在 ``contextvars`` 里，并发执行的多个 prompt 互不影响。
"""

from __future__ import annotations

import contextvars
import logging
import math

import torch
import torch.nn.functional as F

ATTENTION_MODES = ("sdpa", "auto")

# 进程级：SageAttention 一旦失败就不再尝试（同一环境里通常会一直失败）
_SAGE_BROKEN = False


class _State:
    """单个执行上下文里的后端状态。"""

    __slots__ = ("mode", "sage_calls")

    def __init__(self, mode: str):
        self.mode = mode
        self.sage_calls = 0


_DEFAULT_STATE = _State("sdpa")
_STATE = contextvars.ContextVar("qg_vosr2_attn_state", default=_DEFAULT_STATE)


def set_attention_mode(mode: str) -> None:
    """在维护出上下文中开始一次新的推理：``auto`` 或 ``sdpa``。"""
    mode = str(mode)
    if mode not in ATTENTION_MODES:
        raise ValueError("QG-VOSR2: attention 只能是 %s，收到 %r"
                         % ("/".join(ATTENTION_MODES), mode))
    _STATE.set(_State(mode))


def get_attention_mode() -> str:
    return _STATE.get().mode


def sage_calls() -> int:
    """当前上下文里成功走过 SageAttention 的注意力调用次数。"""
    return _STATE.get().sage_calls


def mark_sage_broken(reason: str) -> None:
    """永久禁用 SageAttention（后续一律 SDPA），只在首次告警。"""
    global _SAGE_BROKEN
    if not _SAGE_BROKEN:
        _SAGE_BROKEN = True
        logging.warning("[QG-VOSR2] 已禁用 SageAttention，回退 SDPA：%s", reason)


def _sage_backend():
    """导入 sageattention.sageattn；不可用返回 None。"""
    try:
        from sageattention import sageattn
    except Exception:
        return None
    return sageattn


def _sage_requested() -> bool:
    """是否满足「显式启用」条件：ComfyUI 开了 --use-sage-attention 且未被禁用。"""
    if _SAGE_BROKEN:
        return False
    try:
        import comfy.model_management as mm
    except Exception:
        return False
    flag = getattr(mm, "sage_attention_enabled", None)
    if not callable(flag):
        return False
    try:
        return bool(flag())
    except Exception:
        return False


def _sage_usable(q: torch.Tensor) -> bool:
    if not _sage_requested():
        return False
    if q.device.type != "cuda" or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        major, minor = torch.cuda.get_device_capability(q.device)
    except Exception:
        return False
    if (major, minor) < (8, 0):
        return False
    return _sage_backend() is not None


def _call_sage(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """直接调用 sageattn（HND 布局、非因果、缩放与 SDPA 默认一致）。"""
    fn = _sage_backend()
    if fn is None:
        raise RuntimeError("sageattention 不可用")
    # SageAttention 要求连续内存；softmax 缩放取与 F.scaled_dot_product_attention 相同的 1/sqrt(d)
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    return fn(q.contiguous(), k.contiguous(), v.contiguous(),
              tensor_layout="HND", is_causal=False, sm_scale=scale)


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q/k/v 形状 (B, heads, tokens, head_dim)，无 mask，返回同形状。

    ``auto`` 且条件满足时走 SageAttention（首次输出做一次有限性检查），
    否则（以及任何失败之后）返回 ``F.scaled_dot_product_attention``。
    """
    state = _STATE.get()
    if state.mode == "auto" and _sage_usable(q):
        try:
            out = _call_sage(q, k, v)
        except Exception as exc:  # 任何运行时失败都不应中断推理
            mark_sage_broken("调用失败：%s" % exc)
        else:
            if state.sage_calls == 0 and not bool(torch.isfinite(out).all()):
                mark_sage_broken("输出含 NaN/Inf")
            else:
                state.sage_calls += 1
                return out
    return F.scaled_dot_product_attention(q, k, v)


__all__ = [
    "ATTENTION_MODES", "set_attention_mode", "get_attention_mode", "sage_calls",
    "mark_sage_broken", "scaled_dot_product_attention",
]
