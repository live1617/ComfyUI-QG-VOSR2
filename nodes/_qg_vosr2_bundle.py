# -*- coding: utf-8 -*-
"""VOSR 2.0 模型包的发现、校验、加载与运行时（自写）。

bundle 目录布局（官方发布格式）::

    <models>/vosr2/VOSR2/
        args.json
        checkpoints/ema_model.safetensors     （或 clean_weights/ 或根目录）
        Qwen-Image-vae-2d/{config.json, diffusion_pytorch_model.safetensors}
        dinov2_vitl14.safetensors

搜索根目录按顺序取：folder_paths 注册的 ``vosr2`` 目录，以及同级的其他模型目录
（diffusion_models / vae / checkpoints / clip_vision）的父目录下的 ``vosr2``。
本包不联网下载权重；缺失时直接报错并提示需要的文件。
"""

from __future__ import annotations

import gc
import json
import logging
import os
from collections import OrderedDict

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import _qg_vosr2_pipeline as pipe
from ._qg_vosr2_dino import build_dinov2_large
from ._qg_vosr2_dit import DiTConfig, Vosr2DiT
from ._qg_vosr2_vae import load_vae2d

FOLDER_KEY = "vosr2"
DEFAULT_BUNDLE = "VOSR2"
VAE_SUBDIR = "Qwen-Image-vae-2d"
VISION_FILENAME = "dinov2_vitl14.safetensors"
# 官方 one-step 推理同样接受 model.safetensors（如只保留非 EMA 权重时）
DIT_CANDIDATES = (
    os.path.join("clean_weights", "ema_model.safetensors"),
    os.path.join("checkpoints", "ema_model.safetensors"),
    "ema_model.safetensors",
    os.path.join("clean_weights", "model.safetensors"),
    os.path.join("checkpoints", "model.safetensors"),
    "model.safetensors",
)

# VOSR 2.0（一步 1.4B）固定结构签名（与官方 args.json 对照）；与其它 VOSR 版本或自训练权重不混用
_SPEC_PAIRS = (
    ("ae_type", "qwen"), ("enc_type", "dinov2l"), ("distill_type", "onestep"),
    ("dim", 1536), ("enc_dim", 1024), ("depth", 36), ("num_heads", 24),
    ("patch_size", 2), ("layer_dinov2b_list", [17]), ("auxiliary_time_cond", False),
)
REQUIRED_ARGS = dict(_SPEC_PAIRS)
EXTRA_ARG_KEYS = (
    "mlp_ratio", "use_qknorm", "use_swiglu", "use_rope", "use_rmsnorm", "encdim_ratio", "resolution",
)

_DOWNLOAD_HINT = (
    "权重在 Hugging Face 仓库 CSWRY/VOSR（https://huggingface.co/CSWRY/VOSR）："
    "VOSR2/args.json、VOSR2/checkpoints/ema_model.safetensors、"
    "Qwen-Image-vae-2d/config.json 与 diffusion_pytorch_model.safetensors，"
    "以及 torch_cache/checkpoints/dinov2_vitl14_pretrain.pth（转成 dinov2_vitl14.safetensors）。"
    "详见本插件 README 的「模型文件」一节。"
)

_PREFIX_STRIP = ("module.", "_orig_mod.", "ema_model.")
_TRAIN_ONLY_KEYS = {"n_averaged", "step_count", "decay"}

_REGISTERED = False
# 已加载运行时缓存（LRU，队尾最新）：同一 (bundle, dtype, 文件签名) 直接复用。
# 保留 2 槽：交替使用两种 dtype / 两个模型包时不必每次重读约 3.6GB 权重；
# 每槽在 CPU 侧约占 3.6GB 内存，加载新槽前会先驱逐并释放最久未用的槽。
_MAX_RUNTIME_SLOTS = 2
_RUNTIME_CACHE = OrderedDict()


# --------------------------------------------------------------------------
# 目录发现
# --------------------------------------------------------------------------
def register_root() -> None:
    """向 folder_paths 注册 <models>/vosr2 目录（失败不影响后面的兄弟目录探测）。"""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        import folder_paths
        target = os.path.join(folder_paths.models_dir, FOLDER_KEY)
        folder_paths.add_model_folder_path(FOLDER_KEY, target, is_default=True)
    except Exception:
        pass


register_root()


def search_roots() -> list:
    """返回所有候选的 vosr2 根目录（去重，保持注册顺序）。"""
    ordered = []
    seen = set()

    def push(path):
        if not path:
            return
        norm = os.path.normpath(os.path.abspath(path))
        key = os.path.normcase(norm)
        if key not in seen:
            seen.add(key)
            ordered.append(norm)

    try:
        import folder_paths
        try:
            for p in folder_paths.get_folder_paths(FOLDER_KEY):
                push(p)
        except Exception:
            pass
        # 未在 extra_model_paths.yaml 配 vosr2 时，从同级模型目录反推 <models>/vosr2
        for model_kind in ("diffusion_models", "vae", "checkpoints", "clip_vision"):
            try:
                paths = folder_paths.get_folder_paths(model_kind)
            except Exception:
                continue
            for p in paths:
                sibling = os.path.join(os.path.dirname(os.path.normpath(p)), FOLDER_KEY)
                if os.path.isdir(sibling):
                    push(sibling)
    except Exception:
        pass
    return ordered


def list_bundles() -> list:
    names = []
    for root in search_roots():
        try:
            entries = os.listdir(root)
        except OSError:
            continue
        for name in entries:
            if name in names:
                continue
            cand = os.path.join(root, name)
            if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "args.json")):
                names.append(name)
    return sorted(names)


def bundle_choices() -> list:
    """加载器下拉项：磁盘上找到的 bundle，外加默认名 VOSR2 兜底。"""
    found = list_bundles()
    if DEFAULT_BUNDLE not in found:
        found.insert(0, DEFAULT_BUNDLE)
    return found


def resolve_bundle(name: str) -> str:
    if not name or os.path.basename(name) != name or name in (".", "..") \
            or "/" in name or "\\" in name:
        raise ValueError("QG-VOSR2: 非法的模型包名 %r" % (name,))
    tried = search_roots()
    for root in tried:
        cand = os.path.join(root, name)
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "args.json")):
            return cand
    raise FileNotFoundError(
        "QG-VOSR2: 没找到模型包 %r（在 %s 下都没有 args.json）。\n%s"
        % (name, "、".join(tried) if tried else "（无可用搜索目录）", _DOWNLOAD_HINT))


def read_args(bundle_dir: str) -> dict:
    args_path = os.path.join(bundle_dir, "args.json")
    try:
        with open(args_path, "r", encoding="utf-8") as fh:
            args = json.load(fh)
    except OSError as exc:
        raise FileNotFoundError("QG-VOSR2: 读不到 %s" % args_path) from exc
    for key, expected in REQUIRED_ARGS.items():
        got = args.get(key)
        if got != expected:
            raise ValueError(
                "QG-VOSR2: %s 的 args.json 不兼容：%s 应为 %r，实际 %r；本插件只支持 VOSR 2.0"
                " 一步 1.4B 权重。" % (bundle_dir, key, expected, got))
    missing = [k for k in EXTRA_ARG_KEYS if k not in args]
    if missing:
        raise ValueError("QG-VOSR2: args.json 缺少字段 %s" % (missing,))
    return args


def locate_files(bundle_dir: str) -> dict:
    dit_path = None
    for rel in DIT_CANDIDATES:
        cand = os.path.join(bundle_dir, rel)
        if os.path.isfile(cand):
            dit_path = cand
            break
    if dit_path is None:
        raise FileNotFoundError(
            "QG-VOSR2: %s 下没有 ema_model.safetensors 或 model.safetensors（查过 clean_weights/、"
            "checkpoints/ 与根目录）。\n%s" % (bundle_dir, _DOWNLOAD_HINT))

    vae_dir = os.path.join(bundle_dir, VAE_SUBDIR)
    vae_cfg = os.path.join(vae_dir, "config.json")
    vae_weight = os.path.join(vae_dir, "diffusion_pytorch_model.safetensors")
    for path in (vae_cfg, vae_weight):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                "QG-VOSR2: 模型包缺少 Qwen-Image 2D VAE 文件 %s（VAE 的 latent 空间与 DiT 绑定，"
                "不能用其他 VAE 替代）。\n%s" % (path, _DOWNLOAD_HINT))

    vision_path = os.path.join(bundle_dir, VISION_FILENAME)
    if not os.path.isfile(vision_path):
        raise FileNotFoundError(
            "QG-VOSR2: 模型包缺少视觉编码器 %s。\n%s" % (vision_path, _DOWNLOAD_HINT))

    return {
        "bundle": bundle_dir,
        "dit": dit_path,
        "vae_dir": vae_dir,
        "vae_config": vae_cfg,
        "vae_weight": vae_weight,
        "vision": vision_path,
    }


# --------------------------------------------------------------------------
# 权重加载
# --------------------------------------------------------------------------
def _clean_key(key: str):
    for prefix in _PREFIX_STRIP:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    if key in _TRAIN_ONLY_KEYS:
        return None
    return key


def _stream_state(path: str, dtype: torch.dtype, keep=None) -> dict:
    """逐个张量从 safetensors 读出并转 dtype，避免整份 fp32 再复制一遍。

    ``keep(key)`` 为可选的键过滤谓词：返回 False 的键不读入（例如 DINOv2 用不到的后半层）。
    """
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for raw_key in fh.keys():
            key = _clean_key(raw_key)
            if key is None:
                continue
            if keep is not None and not keep(key):
                continue
            state[key] = fh.get_tensor(raw_key).to(dtype)
    return state


def _vision_key_needed(key: str, layers: int | None = None) -> bool:
    """DINOv2 只运行前 ``layers`` 个 block：blocks.<layers 及之后> 的权重不读入。

    VOSR 2.0 固定取第 17 层（layers=18），权重文件里 blocks.18–23（约 24.8% 参数）从不执行；
    其余键照常保留，strict 加载仍会校验前 layers 层与其它参数齐全且无多余未知键。
    """
    if layers is None:
        return True
    if key.startswith("blocks."):
        try:
            idx = int(key.split(".", 2)[1])
        except (IndexError, ValueError):
            return True
        return idx < int(layers)
    return True


def _load_module(module: torch.nn.Module, state: dict, what: str, source: str) -> None:
    try:
        module.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as exc:
        raise ValueError("QG-VOSR2: %s 权重与预期结构不一致（%s）：%s" % (what, source, exc)) from exc


def load_dit(path: str, compute_dtype: torch.dtype, args: dict) -> Vosr2DiT:
    cfg = DiTConfig.from_args(args)
    with torch.device("meta"):
        model = Vosr2DiT(cfg)
    state = _stream_state(path, compute_dtype)
    with torch.inference_mode(False):
        _load_module(model, state, "DiT", path)
    del state
    gc.collect()
    model = model.eval()
    model.requires_grad_(False)
    return model


def load_vision(path: str, compute_dtype: torch.dtype, layers: int | None = None):
    """加载 DINOv2-L；``layers`` 只构建/读取前若干层（VOSR 2.0 传 18）。"""
    with torch.device("meta"):
        model = build_dinov2_large(layers=layers)
    keep = None if layers is None else (lambda key: _vision_key_needed(key, layers))
    state = _stream_state(path, compute_dtype, keep=keep)
    with torch.inference_mode(False):
        _load_module(model, state, "DINOv2-L", path)
    del state
    gc.collect()
    model = model.eval()
    model.requires_grad_(False)
    return model


def resolve_dtype(choice: str, device) -> torch.dtype:
    if choice == "fp16":
        return torch.float16
    if choice == "bf16":
        return torch.bfloat16
    if choice == "default":
        try:
            import comfy.model_management as mm
            return mm.unet_dtype(device=device)
        except Exception:
            return torch.float32
    raise ValueError("QG-VOSR2: dtype 只能是 default / fp16 / bf16，收到 %r" % (choice,))


# --------------------------------------------------------------------------
# 运行时：三个组件各自一个 ModelPatcher，按需上卡、自动轮换
# --------------------------------------------------------------------------
class Vosr2Runtime:
    """一次加载后的可复用运行时对象（由 QG_VOSR2Loader 节点返回）。"""

    def __init__(self, args: dict, dit: Vosr2DiT, vae, vision, compute_dtype: torch.dtype):
        import comfy.model_management as mm
        import comfy.model_patcher as patcher_mod

        self.args = args
        self.dit = dit
        self.vae = vae
        self.vision = vision
        self.compute_dtype = compute_dtype
        self.vision_layer = int(args["layer_dinov2b_list"][0])
        self.vision_size = int(args.get("dinov2_size", 448))
        self.load_device = mm.get_torch_device()
        self.offload_device = mm.unet_offload_device()
        self._compiled = {}
        self._compile_failed = set()
        self._patchers = {}
        # (device, dtype) -> (mean, std)：DINOv2 归一化常量，随设备加载只建一次
        self._vision_stats = {}
        for role, module in (("dit", dit), ("vae", vae), ("vision", vision)):
            self._patchers[role] = patcher_mod.ModelPatcher(
                module, load_device=self.load_device, offload_device=self.offload_device)

    def enable_compile(self, mode: str) -> None:
        """实验性 torch.compile：仅包装 DiT / DINOv2 的可执行入口，ModelPatcher 仍管理原模块。"""
        if mode == "off":
            return
        roles = []
        if mode in ("dit", "all"):
            roles.append("dit")
        if mode in ("vision", "all"):
            roles.append("vision")
        for role in roles:
            if role in self._compiled or role in self._compile_failed:
                continue
            try:
                self._compiled[role] = torch.compile(getattr(self, role))
                logging.info("[QG-VOSR2] 已启用实验性 torch.compile：%s", role)
            except Exception as exc:
                self._compile_failed.add(role)
                logging.warning("[QG-VOSR2] torch.compile(%s) 不可用，回退原模块：%s", role, exc)

    def _forward(self, role: str, *args, **kwargs):
        """优先走编译包装；首次运行期失败时自动回退原模块一次。"""
        compiled = self._compiled.get(role)
        if compiled is None:
            return getattr(self, role)(*args, **kwargs)
        try:
            return compiled(*args, **kwargs)
        except Exception as exc:
            logging.warning("[QG-VOSR2] torch.compile(%s) 运行失败，回退原模块：%s", role, exc)
            self._compiled.pop(role, None)
            self._compile_failed.add(role)
            return getattr(self, role)(*args, **kwargs)

    def _activate(self, role: str):
        import comfy.model_management as mm
        patcher = self._patchers[role]
        # 自写模块是普通 nn.Module（没有 comfy 算子的低显存权重复制钩子），
        # 必须整份上卡；显存不够时由 free_memory 自动腾出其它组件的位置。
        mm.load_models_gpu([patcher], force_full_load=True)
        return getattr(self, role), mm.get_torch_device()

    # ---- 组件操作（管线只通过下面几个方法使用模型） ----
    def vae_encode(self, x_pm1: torch.Tensor, tile_size: int, tile_overlap: int,
                   amp_dtype=None):
        model, device = self._activate("vae")
        z, mean, inv_std = pipe.encode_latent(
            model, x_pm1.to(device=device), tile_size, tile_overlap, amp_dtype=amp_dtype)
        return z, mean, inv_std

    def vae_decode(self, z_norm: torch.Tensor, mean, inv_std,
                   tile_size: int, tile_overlap: int, amp_dtype=None) -> torch.Tensor:
        model, device = self._activate("vae")
        return pipe.decode_latent(
            model, z_norm.to(device=device), mean.to(device), inv_std.to(device),
            tile_size, tile_overlap, amp_dtype=amp_dtype)

    def vision_condition(self, pixels01: torch.Tensor) -> list:
        """pixels01: (B, 3, H, W) [0, 1] → [DINOv2-L 第 17 层 patch token]。"""
        model, device = self._activate("vision")
        x = pixels01.to(device=device, dtype=torch.float32)
        x = F.interpolate(x, size=(self.vision_size, self.vision_size), mode="bicubic").clamp(0.0, 1.0)
        stats = self._vision_stats.get((device, x.dtype))
        if stats is None:
            mean = torch.tensor((0.485, 0.456, 0.406), device=device, dtype=x.dtype).view(1, 3, 1, 1)
            std = torch.tensor((0.229, 0.224, 0.225), device=device, dtype=x.dtype).view(1, 3, 1, 1)
            stats = (mean, std)
            self._vision_stats[(device, x.dtype)] = stats
        stats_mean, stats_std = stats
        x = (x - stats_mean) / stats_std
        feats = self._forward("vision", x.to(model.pos_embed.dtype), layer=self.vision_layer)
        return [feats]

    def dit_velocity(self, inp: torch.Tensor, cond: list) -> torch.Tensor:
        model, device = self._activate("dit")
        dtype = model.t_embedder.mlp[0].weight.dtype
        inp = inp.to(device=device, dtype=dtype)
        cond = [c.to(device=device, dtype=dtype) for c in cond]
        t = torch.ones((inp.shape[0],), device=device, dtype=dtype)
        return self._forward("dit", inp, t, cond)

    def denoise_step(self, lq_latent: torch.Tensor, noise: torch.Tensor, cond: list) -> torch.Tensor:
        """一步欧拉：t=1 → 0，sr = z - v(cat([lq, z]), t=1, cond)。"""
        z = noise.to(self.load_device)
        pair = torch.cat([lq_latent.to(self.load_device), z], dim=1)
        velocity = self.dit_velocity(pair, cond)
        return z - velocity

    def release(self) -> None:
        """运行时被缓存驱逐时调用：从 ComfyUI 已加载列表卸载并清空位置编码缓存。"""
        try:
            import comfy.model_management as mm
            loaded = getattr(mm, "current_loaded_models", None)
            if isinstance(loaded, list):
                patchers = tuple(self._patchers.values())
                keep = []
                for lm in loaded:
                    if any(getattr(lm, "model", None) is p for p in patchers):
                        try:
                            lm.model_unload()
                        except Exception:
                            pass
                    else:
                        keep.append(lm)
                loaded[:] = keep
            mm.soft_empty_cache()
        except Exception:
            pass
        for module in (self.dit, self.vision):
            clear = getattr(module, "clear_location_cache", None)
            if callable(clear):
                try:
                    clear()
                except Exception:
                    pass
        self._vision_stats.clear()


# --------------------------------------------------------------------------
# 对外入口：加载 + 缓存
# --------------------------------------------------------------------------
def _signature(files: dict) -> tuple:
    out = []
    for key in ("dit", "vae_config", "vae_weight", "vision"):
        path = files[key]
        st = os.stat(path)
        out.append((path, st.st_mtime_ns, st.st_size))
    return tuple(out)


def _dispose_runtime(runtime) -> None:
    """释放一个被驱逐的运行时（通知 ComfyUI 卸载、清位置缓存）。"""
    release = getattr(runtime, "release", None)
    if callable(release):
        try:
            release()
        except Exception:
            pass


def load_runtime(model_name: str, dtype_choice: str = "default") -> Vosr2Runtime:
    """解析 bundle、校验配置并加载三件套；同路径同 dtype 且文件未变时复用缓存（LRU 2 槽）。"""
    import comfy.model_management as mm

    bundle_dir = resolve_bundle(model_name)
    args = read_args(bundle_dir)
    files = locate_files(bundle_dir)
    compute_dtype = resolve_dtype(dtype_choice, mm.get_torch_device())

    key = (bundle_dir, str(compute_dtype), _signature(files))
    cached = _RUNTIME_CACHE.get(key)
    if cached is not None:
        _RUNTIME_CACHE.move_to_end(key)
        return cached

    # 加载新权重前先驱逐最久未用的槽，避免新旧两套权重同时占内存
    while len(_RUNTIME_CACHE) >= _MAX_RUNTIME_SLOTS:
        _, old_runtime = _RUNTIME_CACHE.popitem(last=False)
        _dispose_runtime(old_runtime)
        del old_runtime
        gc.collect()

    logging.info("[QG-VOSR2] 加载模型包 %s（DiT/视觉编码器 dtype=%s，VAE fp32）...",
                 bundle_dir, compute_dtype)
    # DINOv2 只取第 layer 层 → 只加载/构建前 layer+1 个 block（24 层里的前 18 层）
    vision_layers = int(args["layer_dinov2b_list"][0]) + 1
    # 节点 execute() 运行在 ComfyUI 的 inference_mode 里；构建模块/加载权重需关掉它，
    # 否则参数会变成 inference 张量，后续交给 ModelPatcher 做 dtype 转换/调度会出错。
    with torch.inference_mode(False):
        dit = load_dit(files["dit"], compute_dtype, args)
        vision = load_vision(files["vision"], compute_dtype, layers=vision_layers)
        vae = load_vae2d(files["vae_dir"])
    runtime = Vosr2Runtime(args, dit, vae, vision, compute_dtype)
    _RUNTIME_CACHE[key] = runtime
    return runtime


__all__ = [
    "Vosr2Runtime", "load_runtime", "resolve_bundle", "bundle_choices", "list_bundles",
    "search_roots", "read_args", "locate_files", "resolve_dtype",
]
