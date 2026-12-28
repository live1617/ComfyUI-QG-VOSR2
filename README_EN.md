<div align="center">

# ComfyUI-QG-VOSR2 🔍 QG VOSR 2.0 Upscaler

[简体中文](README.md) | **English**

</div>

---

A standalone ComfyUI custom node pack (QG series, packaged and versioned separately from ComfyUI-QG-tools / ComfyUI-QG-VideoTools) that upscales an image or a batch with **VOSR 2.0**, a one-step 1.4B generative super-resolution model (LightningDiT + Qwen-Image 2D VAE + DINOv2-L conditioning).

- **Version**: v0.2.0 (V3 API, `comfy_entrypoint`)
- **Nodes**: 2 (VOSR2 Model Loader / VOSR2 Upscale)
- **Category**: `QG-VOSR2`
- **Dependencies**: none beyond what ComfyUI ships (torch, safetensors, folder_paths, comfy_api)
- **License**: [GPL-3.0-or-later](LICENSE); model weights and upstream structure credits are listed at the end

---

## Nodes

### VOSR2 Model Loader (`QG_VOSR2Loader`)

Loads a complete VOSR 2.0 bundle under `models/vosr2/<bundle>/` (DiT, its matched Qwen-Image 2D VAE and DINOv2-L) and outputs a `QG_VOSR2_MODEL` object. The loaded runtime is reused for repeat queues while the bundle, `dtype` and weight files stay unchanged.

| Input | Default | Notes |
|---|---|---|
| `model` | `VOSR2` | Bundle folder name (contains `args.json`); options come from disk plus the default `VOSR2` |
| `dtype` | `default` | `default` (ComfyUI unet dtype policy; some GPUs such as GTX 16-series resolve to fp32, pick `fp16`/`bf16` manually when VRAM is tight) / `fp16` / `bf16` for DiT + vision encoder; the VAE always runs fp32 |

### VOSR2 Upscale (`QG_VOSR2Upscale`)

Bicubic pre-resize to the exact target size → VAE encode → DINOv2-L conditioning → one flow-matching step (t=1→0) → VAE decode → color alignment against the bicubic reference. Batches are supported; item *i* uses `seed + i`.

| Input | Default | Range | Notes |
|---|---:|---|---|
| `model` | — | `QG_VOSR2_MODEL` | From the loader |
| `image` | — | `IMAGE` | RGB image batch |
| `upscale` | `4` | 1–16 | Exact multiplier |
| `seed` | `42` | ≥0 | Latent noise seed (fixed) |
| `color_alignment` | `wavelet` | `wavelet` / `adain` / `none` | Color fix against the bicubic target |
| `tile_size` | `512` | 0–4096, step 64 | DiT pixel tile; `0` disables |
| `tile_overlap` | `64` | 0–512, step 8 | DiT tile overlap |
| `vae_tile_size` | `1024` | 0–8192, step 64 | VAE pixel tile; `0` disables |
| `vae_tile_overlap` | `128` | 0–512, step 8 | VAE tile overlap |
| `tile_batch` | `1` | 1–8 | DiT tile batch size: `1` = one tile at a time (bit-exact with earlier versions); `>1` packs neighbouring tiles into one DiT batch, faster but uses more VRAM and differs numerically by a tiny amount |
| `strength` | `1.0` | 0–1 | Strength: `1` full VOSR2; `0` plain bicubic baseline (no model run); in between blends `base + strength × (sr − base)` |
| `attention` | `auto` | `auto` / `sdpa` | Attention backend: `auto` uses SageAttention when the GPU supports it (Ampere or newer, fp16/bf16) and ComfyUI reports it available, otherwise falls back to SDPA; `sdpa` always uses PyTorch SDPA (closest to the reference numerically) |

VOSR 2.0 is natively trained up to 512 px: keep `tile_size=512` for larger outputs, and `vae_tile_size=1024` well past ~1024 px to bound decode VRAM. DiT and VAE tiling are independent; images that fit in a single latent tile automatically take the untiled path. In batched mode the bicubic baseline and the model run item by item (only one item's large image is resident on the GPU at a time); the batch size only controls how many outputs are produced and the `seed + i` sequence.

### Performance notes

- `tile_batch` applies to DiT tiles only; DINOv2 conditioning is still computed per tile. Keep it at `1` when VRAM is tight.
- Position tables (DiT RoPE tables, DINOv2 pos_embed interpolation) are cached for the duration of the process instead of being recomputed for every tile.
- With `attention=auto`, SageAttention uses low-precision attention; its output differs from `sdpa` by a tiny amount (not bit-exact). Pick `sdpa` when you need strict agreement with the reference implementation.
- `strength=0` does not load any model; blending is applied after `align_color`.

### Known limitations

These are model-level limitations confirmed in the official VOSR 2.0 documentation and issues (independent of tiling settings):

- **512 px native ceiling**: trained at ≤512 px. Keep `tile_size=512` for larger outputs or quality drops noticeably; tiling mitigates but does not fully remove degradation beyond that size.
- **Not a universal restorer**: the model is trained mainly for ~4× upscaling; deblurring and 1× reconstruction (`upscale=1`) behave inconsistently compared with 4× super-resolution.
- **Tile seams**: DiT/VAE tiling can leave slight seams at tile borders (the Gaussian blend only reduces them); raise `tile_overlap` / `vae_tile_overlap` to mitigate.
- **Video flicker**: the model is per-image; applying it frame by frame flickers. Video-specific (VSR) weights are still being trained upstream.

---

## Installation

Requires a ComfyUI build with the V3 `comfy_entrypoint` API (verified on 0.50.0). Place this folder at `<ComfyUI>/custom_nodes/ComfyUI-QG-VOSR2` and restart.

---

## Model files

No weights are downloaded automatically. Expected layout (≈7 GB):

```text
<models>/vosr2/VOSR2/
├── args.json
├── checkpoints/ema_model.safetensors
├── Qwen-Image-vae-2d/{config.json, diffusion_pytorch_model.safetensors}
└── dinov2_vitl14.safetensors
```

`<models>` is searched via the `vosr2` folder registered in `folder_paths` (default `<ComfyUI>/models/vosr2`, configurable in `extra_model_paths.yaml`), plus the `vosr2` sibling of any `diffusion_models` / `vae` / `checkpoints` / `clip_vision` model directory (so a central `D:/comfyui/models/vosr2/` is picked up automatically).

Files come from the `CSWRY/VOSR` Hugging Face repo: `VOSR2/args.json`, `VOSR2/checkpoints/ema_model.safetensors`, `Qwen-Image-vae-2d/*`, and `torch_cache/checkpoints/dinov2_vitl14_pretrain.pth` converted once to `dinov2_vitl14.safetensors`:

```python
import torch
from safetensors.torch import save_file

state = torch.load("dinov2_vitl14_pretrain.pth", map_location="cpu", weights_only=True)
save_file({k: v.contiguous() for k, v in state.items()}, "dinov2_vitl14.safetensors")
```

**Alternative mirror (China): Quark netdisk** (no passcode, long-lived): <https://pan.quark.cn/s/9775d7dc6fc8>

The `vosr2/VOSR2/` folder inside already matches the layout above (5 files, ≈6.5 GB) with `dinov2_vitl14.safetensors` pre-converted — download the folder, drop `vosr2` under `<models>/`, and skip the conversion step.

---

## Differences from the reference package

This is an independent, self-written implementation; node behavior follows the VOSR 2.0 inference contract. Literal overlap with the reference `ComfyUI-VOSR2` package is limited to standard import lines and conventional idioms dictated by weight key names (per-file comparison: longest identical run is 4 lines and is an import statement; token similarity 0.14-0.62, the higher end being the DINOv2 / VAE modules whose skeleton mirrors the official checkpoint keys). Engineering differences:

- No automatic network download; missing files fail with a clear checklist.
- Safer defaults (tiling enabled at 512 / 1024, with automatic fallback to untiled for small images).
- Node ids `QG_VOSR2Loader` / `QG_VOSR2Upscale`, custom type `QG_VOSR2_MODEL`, category `QG-VOSR2`, bundled Chinese locale.
- Progress bar on both paths, interrupt checks inside tile loops, runtime cache in the loader.
- Extra options: `strength` residual blend against the bicubic baseline, `tile_batch` DiT tile batching, `attention=auto` (SageAttention when supported, SDPA fallback), and cached position tables.

Real-weight verification against the reference implementation (same weights, input, seed and settings) shows max absolute error around 1e-6 in fp16 for both untiled and tiled paths. That comparison uses `tile_batch=1` and `attention=sdpa`; `attention=auto` enables low-precision SageAttention where supported (larger numerical difference), and `tile_batch>1` introduces batch-level numerical differences of roughly 1e-4 mean absolute error.

---

## Credits & license

- **Code**: self-written for the QG series, released under [GPL-3.0-or-later](LICENSE).
- **Model architecture / weight contract**: VOSR 2.0 (Rongyuan Wu et al., [cswry/VOSR](https://github.com/cswry/VOSR), Apache-2.0), DINOv2 (Meta AI, Apache-2.0) and Qwen-Image 2D VAE (Qwen / Wan teams). Weights are not redistributed.
- **Interface reference**: [ylchen333/ComfyUI-VOSR2](https://github.com/ylchen333/ComfyUI-VOSR2) (Apache-2.0) public documentation and behavior; this package is a separate implementation and does not copy its source in blocks.
