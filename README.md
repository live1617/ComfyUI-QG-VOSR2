<div align="center">

# ComfyUI-QG-VOSR2 🔍 QG VOSR 2.0 超分

**简体中文** | [English](README_EN.md)

</div>

---

> 一个独立的 ComfyUI 自定义节点包（QG 系列，与 ComfyUI-QG-tools / ComfyUI-QG-VideoTools 分开打包、分别发版）：
> 用 **VOSR 2.0**（一步 1.4B 参数的生成式超分模型：LightningDiT + Qwen-Image 2D VAE + DINOv2-L 条件）把一张图或一批图精确放大。

- **当前版本**：v0.2.0（V3 API，入口 `comfy_entrypoint`）
- **节点**：2 个（VOSR2 模型加载 / VOSR2 超分放大）
- **分类**：`QG-VOSR2`
- **依赖**：无额外 pip 包（只用 ComfyUI 自带的 torch / safetensors / folder_paths / comfy_api）
- **许可证**：[GPL-3.0-or-later](LICENSE)；模型权重与上游结构来源见「来源与许可」

---

## 节点

### VOSR2 模型加载（`QG_VOSR2Loader`）

读取 `models/vosr2/<模型包>/` 下的整套 VOSR 2.0 权重（DiT、配套 VAE、DINOv2-L），输出 `QG_VOSR2_MODEL` 对象给超分节点。
同一模型包 + 同一 `dtype`、权重文件未变时，后续排队直接复用已加载实例，不会重复读盘。

| 输入 | 默认 | 说明 |
|---|---|---|
| `model` | `VOSR2` | 模型包文件夹名（含 `args.json`）；下拉列出磁盘上找到的包，并始终保留 `VOSR2` |
| `dtype` | `default` | `default`（跟随 ComfyUI 的 unet 精度策略；部分显卡如 GTX 16 系会被判为 fp32，显存不足时请手动选 fp16/bf16）/ `fp16` / `bf16`。只作用于 DiT 与视觉编码器；VAE 始终 fp32 |

> VOSR 2.0 的三件套是**固定组合**：DiT 就在这套 Qwen VAE 的 latent 空间里工作，条件来自这套 DINOv2-L，不能单独替换，所以只暴露 `model` 与 `dtype` 两个参数。

### VOSR2 超分放大（`QG_VOSR2Upscale`）

先按倍率把输入双三次放大到目标尺寸，再做 VAE 编码 → DINOv2 条件 → 一步流匹配（t=1→0）→ VAE 解码 → 与双三次基准校色。支持批次，第 *i* 张使用 `seed + i` 的噪声。

| 输入 | 默认 | 范围 | 说明 |
|---|---:|---|---|
| `model` | — | `QG_VOSR2_MODEL` | 来自模型加载节点 |
| `image` | — | `IMAGE` | RGB 图像批次 |
| `upscale` | `4` | 1–16 | 精确倍率；输出尺寸 = 输入 × 倍率 |
| `seed` | `42` | ≥0 | latent 噪声种子，固定不随机递增 |
| `color_alignment` | `wavelet` | `wavelet` / `adain` / `none` | 与双三次基准校色：wavelet 替换低频颜色、保留生成高频；adain 对齐均值方差；none 不校色 |
| `tile_size` | `512` | 0–4096，步长 64 | DiT 分块边长（像素）；`0` 关闭 |
| `tile_overlap` | `64` | 0–512，步长 8 | DiT 分块重叠（像素） |
| `vae_tile_size` | `1024` | 0–8192，步长 64 | VAE 分块边长（像素）；`0` 关闭 |
| `vae_tile_overlap` | `128` | 0–512，步长 8 | VAE 分块重叠（像素） |
| `tile_batch` | `1` | 1–8 | DiT 瓦片批处理数：`1` 逐片推理（与旧版逐位一致）；`>1` 把相邻瓦片拼批送入 DiT，更快但更耗显存，结果与逐片有极小数值差异 |
| `strength` | `1.0` | 0–1 | 强度：`1` 完整 VOSR2；`0` 纯双三次基准（不跑模型）；中间值按 `base + strength × (sr − base)` 与双三次基准残差混合 |
| `attention` | `auto` | `auto` / `sdpa` | 注意力后端：`auto` 在显卡支持（Ampere 及以上、fp16/bf16）且 ComfyUI 的 SageAttention 可用时启用，否则回退 SDPA；`sdpa` 始终用 PyTorch SDPA（数值与参考实现更接近） |

**分块何时需要**

- VOSR 2.0 原生按 ≤512px 训练：输出超过 512px 时不切 DiT 分块，画质会下降（默认已开 `tile_size=512`）。
- 输出明显超过约 1024px 时整图 VAE 解码容易显存不足（默认已开 `vae_tile_size=1024`）。
- 整张 latent 能放进一片瓦片时会自动走不分块路径；分块走高斯加权融合，DiT 分块与 VAE 分块互相独立。
- 批量处理时基准图与推理都逐张进行（同一时刻只有一张图的大图常驻显存），批大小只影响结果数量与 `seed + i` 的取值。

### 性能与细节

- `tile_batch` 只作用于 DiT 瓦片；同一张图的 DINOv2 条件仍逐片计算。显存紧张时保持 `1`。
- 位置编码（DiT 的 RoPE 表、DINOv2 的 pos_embed 插值）在运行期间缓存，不会每个瓦片重复计算。
- `attention=auto` 启用 SageAttention 后属低精度注意力，输出与 `sdpa` 有极小数值差异（不是逐位一致）；需要严格对齐参考实现时选 `sdpa`。
- `strength=0` 不会加载模型；`strength` 在 `align_color` 校色之后做混合。

### 已知限制

以下为 VOSR 2.0 官方文档与 issue 中确认的模型层面限制（与分块参数无关）：

- **原生分辨率上限 512px**：训练分辨率 ≤512px，输出超过 512px 时应保持 `tile_size=512` 分块，否则画质明显下降；分块只能缓解，不能完全消除大图退化。
- **不是万能修复**：训练目标以 4× 左右放大为主；去模糊、1× 重建（`upscale=1` 纯降噪/保真）效果有限，与 4× 超分表现不一致。
- **分块边界伪影**：使用 DiT/VAE 分块时，瓦片边界处可能留下轻微接缝（融合权重只能减轻），可增大 `tile_overlap` / `vae_tile_overlap` 缓解。
- **视频逐帧处理会闪烁**：模型按单张图推理，逐帧直接套用会有帧间闪烁；视频超分权重（VSR）官方仍在训练中。

---

## 安装

> 需要支持 V3 扩展入口（`comfy_entrypoint`）的 ComfyUI（本机 0.50.0 实测通过）。

**方式一：手动 / git clone**

把本目录放到 `<ComfyUI>/custom_nodes/ComfyUI-QG-VOSR2` 后重启 ComfyUI。

**方式二：ComfyUI Manager**

插件发布到 [Comfy Registry](https://registry.comfy.org) 后可在 Manager 里搜索 `ComfyUI-QG-VOSR2` 安装。

---

## 模型文件

把 VOSR 2.0 权重按下面的布局放好（本包**不联网下载**权重，缺失时节点会报错并列出缺的文件）：

```text
<models>/vosr2/VOSR2/
├── args.json
├── checkpoints/
│   └── ema_model.safetensors                 # LightningDiT 1.4B
├── Qwen-Image-vae-2d/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors   # Qwen-Image 2D VAE
└── dinov2_vitl14.safetensors                 # DINOv2 ViT-L/14（safetensors）
```

`<models>` 按以下顺序查找，命中含 `args.json` 的子目录即用：

1. `folder_paths` 的 `vosr2` 目录（默认 `<ComfyUI>/models/vosr2`；也可在 `extra_model_paths.yaml` 里加 `vosr2: models/vosr2/`）；
2. 其他模型目录（`diffusion_models` / `vae` / `checkpoints` / `clip_vision` 等）的父目录下的 `vosr2`，例如 `extra_model_paths.yaml` 的 `base_path: D:/comfyui/` 时会自动找到 `D:/comfyui/models/vosr2/`。

**从 Hugging Face 下载**（仓库 `CSWRY/VOSR`，约 7GB）：

| 仓库文件 | 放到 |
|---|---|
| `VOSR2/args.json` | `vosr2/VOSR2/args.json` |
| `VOSR2/checkpoints/ema_model.safetensors` | `vosr2/VOSR2/checkpoints/ema_model.safetensors` |
| `Qwen-Image-vae-2d/config.json` | `vosr2/VOSR2/Qwen-Image-vae-2d/config.json` |
| `Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors` | `vosr2/VOSR2/Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors` |
| `torch_cache/checkpoints/dinov2_vitl14_pretrain.pth` | 转成 `vosr2/VOSR2/dinov2_vitl14.safetensors`（见下） |

DINOv2 官方发布的是 `.pth`，转成 safetensors（在能 `import torch` 的环境里执行）：

```python
import torch
from safetensors.torch import save_file

state = torch.load("dinov2_vitl14_pretrain.pth", map_location="cpu", weights_only=True)
save_file({k: v.contiguous() for k, v in state.items()}, "dinov2_vitl14.safetensors")
```

**国内备用：夸克网盘**（无需提取码，长期有效）：<https://pan.quark.cn/s/9775d7dc6fc8>

分享内的 `vosr2/VOSR2/` 已按上面的布局整理好（5 个文件，共约 6.5GB，DINOv2 已是转好的 `dinov2_vitl14.safetensors`），整目录下载后把 `vosr2` 文件夹放到 `<models>/` 下即可，无需再执行上面的转换。

---

## 用法建议

1. 添加 **VOSR2 模型加载**（`model=VOSR2`，需要省显存时选 `fp16` / `bf16`）和 **VOSR2 超分放大**，把前者输出接到后者 `model`。
2. 日常推荐：`upscale=4`、`seed=42`、`color_alignment=wavelet`，分块保持默认 `tile_size=512 / tile_overlap=64 / vae_tile_size=1024 / vae_tile_overlap=128`。
3. 小图（输出 ≤512px）可以把两个分块设 0；大图不要把 `tile_size` 设 0。
4. 显存紧张时先降 `tile_size`（如 384 / 256，仍为 64 的倍数）或 `vae_tile_size`（如 768 / 512）。

**显存参考（起点，不是保证）**：≤512px 输出可不开分块；约 2048px 输出用 `tile_size=512`；约 4096px 输出用 `tile_size=512 + vae_tile_size=1024`。

---

## 与参考插件的差异

本包是独立自写实现（结构、命名、加载与管线均为本项目所写），节点行为对齐 VOSR 2.0 的推理契约。与参考包 `ComfyUI-VOSR2` 的字面重合仅限标准 import 行及权重键名约束下的常规写法（逐文件比对：连续相同行最长 4 行、且为 import 语句；token 相似度 0.14–0.62，较高的是模块骨架与官方权重键名一一对应的 DINOv2 / VAE 文件）。工程层面差异：

- 模型文件**不自动联网下载**：已放好权重直接用；缺失时报错并给出需要放置的文件清单。
- 默认值更安全：`tile_size=512 / tile_overlap=64 / vae_tile_size=1024 / vae_tile_overlap=128`（小图会自动退化为不分块）。
- 节点 ID / 类型为 `QG_VOSR2Loader`、`QG_VOSR2Upscale`、`QG_VOSR2_MODEL`，分类 `QG-VOSR2`，带中文语言包。
- 整图与分块路径都有进度条，分块循环里响应取消中断。
- 加载器对同一模型包 + 精度做缓存（权重文件不变则复用）。
- 额外选项：`strength` 与双三次基准的残差混合、`tile_batch` DiT 瓦片批处理、`attention=auto` 在支持的显卡上启用 SageAttention（否则回退 SDPA）、位置编码表缓存。

推理数值与参考实现（同权重、同输入、同种子、同参数）实测一致：整图/分块输出最大绝对误差约 1e-6 量级（fp16 下）；小配置随机权重对照为零误差级。该对照条件是 `tile_batch=1` 且 `attention=sdpa`；`attention=auto` 在支持的显卡上启用 SageAttention 后会引入低精度注意力误差，`tile_batch>1` 也会有约 1e-4 平均量级的批内数值差异。

---

## 来源与许可

- **代码**：本插件全部代码为 QG 系列自写，以 [GPL-3.0-or-later](LICENSE) 发布。
- **模型结构 / 权重契约**：模型结构与权重取自 VOSR 2.0（Rongyuan Wu 等，[cswry/VOSR](https://github.com/cswry/VOSR)，Apache-2.0）、DINOv2（Meta AI，[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)，Apache-2.0）与 Qwen-Image 2D VAE（Qwen / Wan 团队）。本包仅按这些公开结构与发布权重命名重写推理所需模块，权重文件不随包分发，各自遵循原始许可。
- **接口参考**：节点拆分与推理契约参考了社区包 [ylchen333/ComfyUI-VOSR2](https://github.com/ylchen333/ComfyUI-VOSR2)（Apache-2.0）的公开文档与行为；本包代码为另写实现，未成段复制其源码。
