<div align="center">

# ComfyUI-QG-VOSR2 🔍 QG VOSR 2.0 超分

**简体中文** | [English](README_EN.md)

</div>

---

> 一个独立的 ComfyUI 自定义节点包（QG 系列，与 ComfyUI-QG-tools / ComfyUI-QG-VideoTools 分开打包、分别发版）：
> 用 **VOSR 2.0**（一步 1.4B 参数的生成式超分模型：LightningDiT + Qwen-Image 2D VAE + DINOv2-L 条件）把一张图或一批图精确放大。

- **当前版本**：v0.2.3（V3 API，入口 `comfy_entrypoint`）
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
| `image` | — | `IMAGE` | 图像批次（3 通道 RGB；1/2 通道按首通道补齐为 RGB；4 通道时第 4 通道作为 alpha 单独双三次放大并保留，输出 4 通道，3 通道输入输出 3 通道） |
| `upscale` | `4` | 1–16 | 精确倍率；输出尺寸 = 输入 × 倍率 |
| `seed` | `42` | ≥0 | latent 噪声种子，固定不随机递增 |
| `color_alignment` | `wavelet` | `wavelet` / `adain` / `none` | 与双三次基准校色：wavelet 替换低频颜色、保留生成高频；adain 对齐均值方差；none 不校色 |
| `tile_size` | `512` | 0–4096，步长 64 | DiT 分块边长（像素）；`0` 关闭 |
| `tile_overlap` | `64` | 0–512，步长 8 | DiT 分块重叠（像素） |
| `vae_tile_size` | `512` | 0–8192，步长 64 | VAE 分块边长（像素）；`0` 关闭（整图一次编解码，显存与耗时随尺寸平方增长） |
| `vae_tile_overlap` | `128` | 0–512，步长 8 | VAE 分块重叠（像素） |
| `tile_batch` | `1` | 1–8 | 瓦片批处理数（同时作用于 DiT 与 DINOv2 瓦片）：`1` 逐片推理（与旧版逐位一致）；`>1` 把相邻瓦片拼批送入，更快但更耗显存，结果与逐片有极小数值差异；显存不足时自动回退逐片 |
| `strength` | `1.0` | 0–1 | 强度：`1` 完整 VOSR2；`0` 纯双三次基准（不跑模型）；中间值按 `base + strength × (sr − base)` 与双三次基准残差混合 |
| `attention` | `sdpa` | `sdpa` / `auto` | 注意力后端：`sdpa`（默认）始终用 PyTorch SDPA，数值与参考实现最接近；`auto` 仅在 ComfyUI 以 `--use-sage-attention` 启动、显卡为 Ampere 及以上且为 fp16/bf16 时启用 SageAttention，调用失败或输出含 NaN/Inf 时自动回退 SDPA |
| `vae_encode_amp` | `fp32` | `fp32` / `bf16` | VAE 编码精度：`fp32`（默认，与参考实现一致）；`bf16` 用 autocast 编码（权重仍 fp32），在原生支持 bf16 的显卡（Ampere 及以上）上通常更快，但额外转换缓冲可能让显存峰值略升；输出非有限时自动回退 fp32（fp16 实测在 512px+ 产出 NaN，不提供） |
| `torch_compile` | `off` | `off` / `dit` / `vision` / `all` | 实验性 `torch.compile` 开关（默认关闭）；首次编译分钟级、每个新瓦片形状会重编译，编译或运行失败自动回退 |
| `vae_decode_amp` | `fp32` | `fp32` / `bf16` | VAE 解码精度：`fp32`（默认，与参考实现一致）；`bf16` 用 autocast 解码（权重仍 fp32），Ampere 及以上显卡通常更快，显存峰值可能略升；输出非有限时自动回退 fp32（先回退解码，保留编码的 bf16 加速） |

> 新输入追加在已有输入末尾，旧工作流里已保存的参数值不会错位。

**分块何时需要**

- VOSR 2.0 原生按 ≤512px 训练：输出超过 512px 时不切 DiT 分块，画质会下降（默认已开 `tile_size=512`）。
- VAE 分块默认 `vae_tile_size=512`：实测 1024×1024 输出整图 VAE 需约 2.6GB 峰值、约 44s，512 分块只需约 0.6GB、约 15s（GTX 1650 4GB）；想整图编解码可自行把 `vae_tile_size` 调大或设 0。
- 整张 latent 能放进一片瓦片时会自动走不分块路径；分块走高斯加权融合，DiT 分块与 VAE 分块互相独立。
- 批量处理按阶段执行（全部 VAE 编码 → 全部 DINOv2 条件 → 全部 DiT → 全部 VAE 解码），模型在显卡上的换入换出次数与批大小无关；基准图、latent 与条件等中间结果都暂存 CPU，整批大图不会同时常驻显存。

### 性能与细节

- `tile_batch` 同时作用于 DiT 瓦片与 DINOv2 瓦片（同一张图相邻瓦片一起送入）；显存不足时自动回退逐片。显存紧张时保持 `1`。
- 位置编码（DiT 的 RoPE 表、DINOv2 的 pos_embed 插值）在运行期间缓存（最近使用的 2 条，LRU），不会每个瓦片重复计算；分块高斯权重表与 VAE latent 统计量也做缓存复用。
- DINOv2 视觉编码器只构建/加载前 18 层（VOSR 2.0 只取第 17 层输出），权重文件里 `blocks.18–23` 不再读入：bf16 下省约 145MB 显存与约 25% 的权重加载时间，输出不变。
- `attention=auto` 启用 SageAttention 后属低精度注意力，输出与 `sdpa` 有极小数值差异（不是逐位一致）；需要严格对齐参考实现或不想额外依赖时保持默认 `sdpa`。`auto` 仅在显式开启 `--use-sage-attention` 时才会尝试；失败或最终输出含 NaN/Inf 会自动禁用并回退 SDPA 重跑。
- `strength=0` 不会加载模型；`strength` 在 `align_color` 校色之后做混合。
- 模型加载器按模型包 + dtype 缓存最近 2 个运行时；输入含 NaN/Inf 会直接报错而不是静默产出坏图。
- `vae_encode_amp=bf16` 仅影响 VAE 编码（DiT、DINOv2 仍按各自精度运行）：GTX 1650 实测 latent 相对 RMSE 约 0.23%，端到端输出平均绝对差约 2.2e-4～7.3e-4（无 NaN）；但 sm75 老卡无原生 bf16 加速，提速不明显（13.4s→11.6s / 41.7s→42.1s），Ampere 及以上显卡收益更明显。实测显存峰值 bf16 反而略高（512 整图编码 0.55→0.88GB，4GB 卡上需注意）。追求与参考实现严格一致时保持默认 `fp32`。
- `vae_decode_amp=bf16` 与编码同理只影响 VAE 解码；编码与解码可分别开启，输出非有限时先回退解码（保留编码加速），仍异常再回退编码。GTX 1650 实测（真实 VAE）：512 输出整图解码 1.06s→0.92s（1.15×）、1024 输出（512 瓦片 3×3）9.70s→8.45s（1.15×）；像素平均绝对差约 1.5e-3、最大约 4e-2（[-1,1] 范围）；整图端到端（64→128、wavelet 校色）输出相对默认平均绝对差 4.3e-4、最大 3.4e-3，无 NaN。峰值显存同样略升（0.65→1.40GB），显存非常紧时保持 `fp32`。
- `torch_compile` 是实验开关：本机（Windows + GTX 1650，sm75）小模型首次编译约 153s，真实 1.4B DiT 会更久，且每个新瓦片尺寸触发重编译；仅在愿意等待编译、且显存/算力充裕时尝试。编译或首次前向失败会自动回退原模块，不改变默认路径。
- **显存自适应提示**：运行时会读取 `torch.cuda.mem_get_info()`，在小显存卡或参数与显存明显不匹配时输出建议日志（如 `tile_batch=1`、`vae_tile_size=512`、手动选择 fp16/bf16），**不会自动改写你设置的任何参数**；设置环境变量 `QG_VOSR2_NO_VRAM_ADVICE=1` 可静默。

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
│   └── ema_model.safetensors                 # LightningDiT 1.4B（也接受 model.safetensors）
├── Qwen-Image-vae-2d/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors   # Qwen-Image 2D VAE
└── dinov2_vitl14.safetensors                 # DINOv2 ViT-L/14（safetensors）
```

`<models>` 按以下顺序查找，命中含 `args.json` 的子目录即用：

1. `folder_paths` 的 `vosr2` 目录（默认 `<ComfyUI>/models/vosr2`；也可在 `extra_model_paths.yaml` 里加 `vosr2: models/vosr2/`）；
2. 其他模型目录（`diffusion_models` / `vae` / `checkpoints` / `clip_vision` 等）的父目录下的 `vosr2`，例如 `extra_model_paths.yaml` 的 `base_path: D:/comfyui/` 时会自动找到 `D:/comfyui/models/vosr2/`。

> 模型包下拉在节点定义时枚举（ComfyUI 会缓存节点信息）；运行中新增或改名模型包文件夹后，需刷新页面或重启 ComfyUI 才会出现在下拉里。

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
2. 日常推荐：`upscale=4`、`seed=42`、`color_alignment=wavelet`，分块保持默认 `tile_size=512 / tile_overlap=64 / vae_tile_size=512 / vae_tile_overlap=128`。
3. 小图（输出 ≤512px）可以把两个分块设 0；大图不要把 `tile_size` 设 0。
4. 显存紧张时先降 `tile_size`（如 384 / 256，仍为 64 的倍数）或 `vae_tile_size`（如 384 / 256）。

**显存参考（起点，不是保证）**：≤512px 输出可不开分块；≥1024px 输出保持默认分块即可；约 4096px 输出可用 `tile_size=512 + vae_tile_size=1024`。1.4B DiT 的 fp16/bf16 权重约 2.8GB，加上 DINOv2（裁剪后约 0.44GB）与 VAE，建议 **8GB 及以上显存**；4GB/6GB 卡上三个组件无法同时常驻，会在各阶段反复换入换出、显存溢出时性能骤降（GTX 1650 4GB 实测单张 128→512 约 2 分钟，其中 DiT 占九成以上）。

---

## 与参考插件的差异

本包是独立自写实现（结构、命名、加载与管线均为本项目所写），节点行为对齐 VOSR 2.0 的推理契约。与参考包 `ComfyUI-VOSR2` 的字面重合仅限标准 import 行及权重键名约束下的常规写法（逐文件比对：连续相同行最长 4 行、且为 import 语句；token 相似度 0.14–0.62，较高的是模块骨架与官方权重键名一一对应的 DINOv2 / VAE 文件）。工程层面差异：

- 模型文件**不自动联网下载**：已放好权重直接用；缺失时报错并给出需要放置的文件清单。
- 默认值更安全：`tile_size=512 / tile_overlap=64 / vae_tile_size=512 / vae_tile_overlap=128`、`attention=sdpa`（小图会自动退化为不分块）。
- 节点 ID / 类型为 `QG_VOSR2Loader`、`QG_VOSR2Upscale`、`QG_VOSR2_MODEL`，分类 `QG-VOSR2`，带中文语言包。
- 整图与分块路径都有进度条，分块循环里响应取消中断。
- 加载器对同一模型包 + 精度做缓存（LRU 2 槽，权重文件不变则复用）；DiT 权重同时接受 `ema_model.safetensors` 与 `model.safetensors`。
- 额外选项：`strength` 与双三次基准的残差混合、`tile_batch` 瓦片批处理（DiT + DINOv2，显存不足自动回退）、`attention=auto` 在显式开启 `--use-sage-attention` 时尝试 SageAttention（失败或输出异常自动回退 SDPA）、`vae_encode_amp=bf16` / `vae_decode_amp=bf16` VAE 编解码加速、实验性 `torch_compile`、运行时只读显存自适应建议、位置编码表缓存。

推理数值与参考实现（同权重、同输入、同种子、同参数）实测一致：整图/分块输出最大绝对误差约 1e-6 量级（fp16 下）；小配置随机权重对照为零误差级。该对照条件是 `tile_batch=1`、`attention=sdpa`、`vae_encode_amp=fp32`、`vae_decode_amp=fp32`、`torch_compile=off`（均为默认值）；`attention=auto` 在开启 `--use-sage-attention` 且显卡支持时启用 SageAttention 会引入低精度注意力误差，`tile_batch>1` 也会有约 1e-4 平均量级的批内数值差异，`vae_encode_amp=bf16` 会引入约 0.22% 量级的 VAE latent 相对误差。

---

## 来源与许可

- **代码**：本插件全部代码为 QG 系列自写，以 [GPL-3.0-or-later](LICENSE) 发布。
- **模型结构 / 权重契约**：模型结构与权重取自 VOSR 2.0（Rongyuan Wu 等，[cswry/VOSR](https://github.com/cswry/VOSR)，Apache-2.0）、DINOv2（Meta AI，[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)，Apache-2.0）与 Qwen-Image 2D VAE（Qwen / Wan 团队）。本包仅按这些公开结构与发布权重命名重写推理所需模块，权重文件不随包分发，各自遵循原始许可。
- **接口参考**：节点拆分与推理契约参考了社区包 [ylchen333/ComfyUI-VOSR2](https://github.com/ylchen333/ComfyUI-VOSR2)（Apache-2.0）的公开文档与行为；本包代码为另写实现，未成段复制其源码。
