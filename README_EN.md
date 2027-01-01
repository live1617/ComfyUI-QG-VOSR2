<div align="center">

# ComfyUI-QG-VOSR2 🔍 QG VOSR 2.0 Upscaler

[简体中文](README.md) | **English**

</div>

---

A standalone ComfyUI custom node pack (QG series, packaged and versioned separately from ComfyUI-QG-tools / ComfyUI-QG-VideoTools) that upscales an image or a batch with **VOSR 2.0**, a one-step 1.4B generative super-resolution model (LightningDiT + Qwen-Image 2D VAE + DINOv2-L conditioning).

- **Version**: v0.2.3 (V3 API, `comfy_entrypoint`)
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
| `image` | — | `IMAGE` | Image batch (3-channel RGB; 1–2 channels are expanded from the first channel; with 4 channels the 4th is kept as alpha, bicubic-upscaled separately, and output is 4-channel; 3-channel input gives 3-channel output) |
| `upscale` | `4` | 1–16 | Exact multiplier |
| `seed` | `42` | ≥0 | Latent noise seed (fixed) |
| `color_alignment` | `wavelet` | `wavelet` / `adain` / `none` | Color fix against the bicubic target |
| `tile_size` | `512` | 0–4096, step 64 | DiT pixel tile; `0` disables |
| `tile_overlap` | `64` | 0–512, step 8 | DiT tile overlap |
| `vae_tile_size` | `512` | 0–8192, step 64 | VAE pixel tile; `0` disables (full-image encode/decode, VRAM and time grow with the square of the size) |
| `vae_tile_overlap` | `128` | 0–512, step 8 | VAE tile overlap |
| `tile_batch` | `1` | 1–8 | Tile batch size (applies to both DiT and DINOv2 tiles): `1` = one tile at a time (bit-exact with earlier versions); `>1` packs neighbouring tiles into one batch, faster but uses more VRAM and differs numerically by a tiny amount; falls back to per-tile automatically on OOM |
| `strength` | `1.0` | 0–1 | Strength: `1` full VOSR2; `0` plain bicubic baseline (no model run); in between blends `base + strength × (sr − base)` |
| `attention` | `sdpa` | `sdpa` / `auto` | Attention backend: `sdpa` (default) always uses PyTorch SDPA (closest to the reference numerically); `auto` only tries SageAttention when ComfyUI is started with `--use-sage-attention`, the GPU is Ampere or newer and the dtype is fp16/bf16, falling back to SDPA on call failure or on NaN/Inf in the output |
| `vae_encode_amp` | `fp32` | `fp32` / `bf16` | VAE encode precision: `fp32` (default, matches the reference); `bf16` uses autocast encoding (weights stay fp32), faster on GPUs with native bf16 (Ampere+) though the extra conversion buffers can raise peak VRAM slightly; falls back to fp32 on non-finite output (fp16 produced NaN at 512px+ in testing and is not offered) |
| `torch_compile` | `off` | `off` / `dit` / `vision` / `all` | Experimental `torch.compile` switch (off by default); first compilation takes minutes and every new tile shape recompiles; compilation or runtime failures fall back automatically |
| `vae_decode_amp` | `fp32` | `fp32` / `bf16` | VAE decode precision: `fp32` (default, matches the reference); `bf16` uses autocast decoding (weights stay fp32), faster on Ampere+ GPUs, peak VRAM may rise slightly; falls back to fp32 on non-finite output (decode is reverted first so bf16 encoding stays enabled) |

New inputs are appended after the existing ones so saved values in older workflows never shift position.

VOSR 2.0 is natively trained up to 512 px: keep `tile_size=512` for larger outputs. VAE tiling defaults to `vae_tile_size=512`: measured on a 4GB GTX 1650, a 1024×1024 output needs ≈2.6GB peak and ≈44s for full-image VAE versus ≈0.6GB and ≈15s with 512 tiles; raise `vae_tile_size` or set it to `0` if you prefer whole-image encode/decode. DiT and VAE tiling are independent; images that fit in a single latent tile automatically take the untiled path. Batched runs execute in phases (all VAE encodes → all DINOv2 conditionings → all DiT passes → all VAE decodes), so the number of model swaps on the GPU does not grow with batch size; baselines, latents and conditions are staged on CPU so a whole batch of large images is never resident on the GPU at once. The 1.4B DiT (≈2.8GB in fp16/bf16) plus DINOv2 (≈0.44GB after the 18-layer trim) and the VAE make **8GB+ VRAM recommended**; on 4GB/6GB cards the three components cannot stay resident at once, so they are swapped per stage and performance collapses when VRAM overflows (a 128→512 run takes ≈2 minutes on a 4GB GTX 1650, >90% in DiT).

### Performance notes

- `tile_batch` applies to both DiT tiles and DINOv2 tiles (adjacent tiles of one image are fed together); it falls back to per-tile automatically on OOM. Keep it at `1` when VRAM is tight.
- Position tables (DiT RoPE tables, DINOv2 pos_embed interpolation) are cached as the 2 most recently used entries (LRU) instead of being recomputed for every tile; the Gaussian tile-weight table and the VAE latent statistics are cached as well.
- The DINOv2 vision encoder only builds/loads its first 18 blocks (VOSR 2.0 reads layer 17): `blocks.18–23` in the weight file are never read, saving ≈145MB of VRAM in bf16 and ≈25% of the vision-encoder load time with identical output.
- With `attention=auto`, SageAttention uses low-precision attention; its output differs from `sdpa` by a tiny amount (not bit-exact). `auto` only engages when ComfyUI is started with `--use-sage-attention`; a failed call or NaN/Inf output disables it permanently and reruns with SDPA.
- `strength=0` does not load any model; blending is applied after `align_color`.
- The loader caches the 2 most recent runtimes (model bundle + dtype); NaN/Inf in the input image raises an error instead of silently producing a broken result.
- `vae_encode_amp=bf16` affects VAE encoding only (DiT and DINOv2 keep their own dtypes); measured latent relative RMSE ≈0.23% on GTX 1650 with finite output. Peak VRAM is actually slightly higher with bf16 here (512 full-image encode: 0.55→0.88GB on a 4GB card). Keep the default `fp32` for strict agreement with the reference.
- `vae_decode_amp=bf16` likewise affects VAE decoding only; encoding and decoding can be enabled independently. On non-finite output the decode mode reverts first (keeping bf16 encoding), then the encode mode if still non-finite. Measured on GTX 1650 with the real VAE: 512 full-image decode 1.06→0.92s (1.15×), 1024 output with 512 tiles (3×3) 9.70→8.45s (1.15×); mean absolute pixel difference ≈1.5e-3, max ≈4e-2 (range [-1,1]); end-to-end untiled 64→128 with wavelet alignment differs from the default by 4.3e-4 mean / 3.4e-3 max with no NaN. Peak VRAM also rises slightly (0.65→1.40GB); keep `fp32` when VRAM is very tight.
- `torch_compile` is experimental: on this Windows / GTX 1650 (sm75) host a tiny model took ≈153s for the first compilation, so the real 1.4B DiT takes considerably longer and every new tile shape triggers recompilation. Compilation or first-forward failures fall back to the original module; the default path is untouched.
- **Adaptive VRAM advice**: at run time the plugin reads `torch.cuda.mem_get_info()` and logs recommendations (e.g. `tile_batch=1`, `vae_tile_size=512`, manual fp16/bf16) on low-VRAM GPUs or when settings are clearly mismatched. Your parameters are **never** rewritten; set `QG_VOSR2_NO_VRAM_ADVICE=1` to silence these logs.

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
├── checkpoints/ema_model.safetensors          # LightningDiT 1.4B (model.safetensors is also accepted)
├── Qwen-Image-vae-2d/{config.json, diffusion_pytorch_model.safetensors}
└── dinov2_vitl14.safetensors
```

`<models>` is searched via the `vosr2` folder registered in `folder_paths` (default `<ComfyUI>/models/vosr2`, configurable in `extra_model_paths.yaml`), plus the `vosr2` sibling of any `diffusion_models` / `vae` / `checkpoints` / `clip_vision` model directory (so a central `D:/comfyui/models/vosr2/` is picked up automatically).

> The bundle dropdown is enumerated when the node is defined (ComfyUI caches node info); after adding or renaming a bundle folder at runtime, refresh the page or restart ComfyUI for it to appear.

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
- Safer defaults (`tile_size=512`, `vae_tile_size=512`, `attention=sdpa`, automatic untiled fallback for small images).
- Node ids `QG_VOSR2Loader` / `QG_VOSR2Upscale`, custom type `QG_VOSR2_MODEL`, category `QG-VOSR2`, bundled Chinese locale.
- Progress bar on both paths, interrupt checks inside tile loops, 2-slot LRU runtime cache in the loader; the DiT weights accept both `ema_model.safetensors` and `model.safetensors`.
- Extra options: `strength` residual blend against the bicubic baseline, `tile_batch` tile batching (DiT + DINOv2, OOM fallback), `attention=auto` (SageAttention only under `--use-sage-attention`, fallback to SDPA on failure or NaN/Inf), `vae_encode_amp=bf16` / `vae_decode_amp=bf16`, experimental `torch_compile`, read-only adaptive VRAM advice, and cached position tables.

Real-weight verification against the reference implementation (same weights, input, seed and settings) shows max absolute error around 1e-6 in fp16 for both untiled and tiled paths. That comparison uses `tile_batch=1`, `attention=sdpa`, `vae_encode_amp=fp32`, `vae_decode_amp=fp32` and `torch_compile=off` (the defaults); `attention=auto` with `--use-sage-attention` on a supported GPU enables low-precision SageAttention (larger numerical difference), `tile_batch>1` introduces batch-level numerical differences of roughly 1e-4 mean absolute error, and `vae_encode_amp=bf16` introduces roughly 0.22% relative VAE latent error.

---

## Credits & license

- **Code**: self-written for the QG series, released under [GPL-3.0-or-later](LICENSE).
- **Model architecture / weight contract**: VOSR 2.0 (Rongyuan Wu et al., [cswry/VOSR](https://github.com/cswry/VOSR), Apache-2.0), DINOv2 (Meta AI, Apache-2.0) and Qwen-Image 2D VAE (Qwen / Wan teams). Weights are not redistributed.
- **Interface reference**: [ylchen333/ComfyUI-VOSR2](https://github.com/ylchen333/ComfyUI-VOSR2) (Apache-2.0) public documentation and behavior; this package is a separate implementation and does not copy its source in blocks.
