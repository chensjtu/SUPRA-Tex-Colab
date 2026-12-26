# SUPRA-Tex Colab Edition

Google Colab notebooks and lightweight runtime patches for running **[SUPRA-Tex](https://github.com/Supra-3D/SUPRA-Tex)** without a local GPU — with **Google Drive shared checkpoints/wheels** and **Sprint + low-RAM acceleration**.

为没有本地 GPU 的同学准备的 **SUPRA-Tex Colab 专用仓库**，包含免费 **T4 保底版** 与 **L4 / A100 完整加速版**，支持通过 Google Drive 一键共享权重与预编译 CUDA wheel。

---

## One-Click Launch / 一键打开 Colab

| 版本 / Edition | 适用 GPU | 功能 / Capability | 需登录/挂载 Drive？ | 启动链接 |
| --- | --- | --- | --- | --- |
| **Free T4 保底版** (`SUPRA_Tex_Colab_T4.ipynb`) | **免费 Colab T4** (15 GB VRAM / 12.7 GB RAM) | 已有 3D 网格 PBR 材质补全 (`texturing.py`) | **否（零认证直接 `Run all`）** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chensjtu/SUPRA-Tex-Colab/blob/main/notebooks/SUPRA_Tex_Colab_T4.ipynb) |
| **Full 加速版** (`SUPRA_Tex_Colab.ipynb`) | **Colab L4 / A100** (≥ 24 GB VRAM / ≥ 40 GB RAM) | 单图生成 4K PBR 3D GLB (`infer.py`) + 已有网格贴图 | **否（零认证直接 `Run all`）** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chensjtu/SUPRA-Tex-Colab/blob/main/notebooks/SUPRA_Tex_Colab.ipynb) |

> **Shared Google Drive Backup Bundle / 共享权重备份包 (`SUPRA-Tex-Colab`, 62.3 GB)**  
> 👉 https://drive.google.com/drive/folders/1ty0SdWarqvAjM-R5Je_skqNMbCtNcekP?usp=sharing  
> - **English**: Both notebooks now run with **zero Google Drive mount and zero Hugging Face login** out of the box (prebuilt wheels from GitHub Releases + public HF models to local NVMe SSD + shared DINOv3 fetched directly via `gdown` in ~12s). Mounting this folder via **Add shortcut to Drive** is only needed as a backup if anonymous Drive quota is temporarily busy.  
> - **中文**：两份 Notebook 现在默认**全部零挂载 Drive、零登录 HF、零弹窗开箱即用**（GitHub Releases 秒装预编译 wheel + 公开权重直拉本地 SSD + 共享 DINOv3 直接 `gdown` 12 秒免认证拉取）；仅在匿名下载撞到 Drive 临时限流时才需要添加快捷方式挂载备用。

---

## Included Speedups & T4 Compatibility (`patches/t4_speedup.patch`)

Colab Cell 3 automatically clones upstream `Supra-3D/SUPRA-Tex`, downloads prebuilt wheels from [GitHub Releases](https://github.com/chensjtu/SUPRA-Tex-Colab/releases) (both **Free T4 `sm_75`** and **L4/A100/H100 `all-gpus`** — cutting install from **~35 min → ~20–30s** even without Google Drive!), and applies [`patches/t4_speedup.patch`](patches/t4_speedup.patch):

1. **Fast Fixed FlexGEMM Sparse Kernels (`kernel_config.py`)**: Bypasses FlexGEMM's exhaustive nested Triton autotuning on uncached GPUs (T4 `sm_75` automatically, L4 `sm_89` via `SUPRATEX_FAST_FLEXGEMM=1`), eliminating 10–60+ minute cold-start autotune stalls.
2. **Turing T4 (`sm_75`) FP16 Autocast**: Auto-selects `float16` on pre-Ampere GPUs (`sm_<80`) so PyTorch SDPA runs Cutlass Memory-Efficient Attention instead of falling back to OOM-prone math SDPA, while keeping `bfloat16` unchanged on Ampere+ (L4 / 3090 / A100 / H800).
3. **Streaming Half-Precision Completion Load**: Streams the 60 Transformer block linear weights from safetensors directly into `fp16` (T4) or `bf16` (L4 via `SUPRATEX_COMPLETION_DTYPE=bf16`), cutting denoiser CPU RAM and GPU VRAM from **~8.4 GB → ~4.2 GB** (keeping norms, embeddings, input/output layers, and normalization buffers in `fp32`).
4. **Dynamic Low-VRAM Observation K/V Cache**: Automatically enables static-O K/V caching in `--low-vram` mode whenever ≥ 4 GiB VRAM headroom remains (~25–35% faster denoising).
5. **Sprint GPU Export & Fast Baking**: Exposes `--optimization sprint`, `--steps`, and `--resolution {512,1024}` on `texturing.py` and wires `fixed_bake_launch_config` into chunked low-VRAM baking (GPU UV atlas in ~0.22–0.44s + GPU pull-push fill + fast GLB writer).
6. **Sprint3D 4-Step Geometry Distillation & Local NVMe SSD Hybrid Staging (Full Edition)**: Integrates `configs/inference/sprint_*.yml` + the 4-step sparse-structure student, stages 4.1 GB small/gated files from Drive + 58 GB public HF weights onto local NVMe SSD (~3.3 min once) to eliminate DriveFS FUSE stalls (**~8× faster** on A100), and fixes `RMBG2`/`BiRefNet` FP16 input dtype mismatch for RGB photos.

### Measured End-to-End Free Colab T4 Benchmark / 免费 Colab T4 端到端实测 (`pitcher_plant`, 1024 / 15 steps / 2K atlas)

Verified verbatim on a fresh standard Free Colab **Tesla T4** (`14.6 GB VRAM`, `12.7 GB RAM`, `2 CPUs`, Python 3.13, PyTorch `2.14.1+cu130`) with **zero login and zero Google Drive mount**:
在全新空白标准免费版 **Tesla T4** 上一字不改直跑 Cell 1–7（**全程零登录、零挂载**）实测耗时：

| Stage / 阶段 | What happens / 内容 | Measured Time / 实测耗时 |
| --- | --- | ---: |
| Cell 1–2 | GPU check & zero-auth defaults / 环境检查（零弹窗） | **3.8s** |
| Cell 3 | Download 4 prebuilt `sm_75` wheels from GitHub Releases + patch + deps / 秒装 4 个预编译 wheel + 补丁 | **22.9s** |
| Cell 4 | Public Hugging Face download (~10.9 GB, no login) / 免登录拉取公开权重 | **95.7s** |
| Cell 5–6 | `texturing.py` Sprint inference (GPU UV `0.44s`, bake+GLB `3s`) / 贴图补全与烘焙导出 | **166.0s** |
| Cell 7 | 3D `<model-viewer>` + BaseColor & Metallic-Roughness atlas preview / 3D 交互预览与贴图检查 | **2.3s** |
| **Total / 合计** | **Blank T4 → 7.62 MB PBR GLB (`41,210` verts, `46,530` faces, Peak RAM `6.58 GB`, Peak VRAM `5.8 GiB`)** | **290.8s (~4.85 min)** |

### Measured End-to-End Colab A100 80GB Benchmark / Colab A100 80GB 端到端实测

Verified on **Colab A100-SXM4-80GB High-RAM** (`79 GB VRAM`, `167 GB RAM`, `12 CPUs`, Python 3.13, PyTorch `2.14.1+cu130`) using precompiled `all-gpus` wheels (**~1 min** install) + **Local NVMe SSD Hybrid Staging** (**200.7s / 3.3 min** one-time setup, **~8× faster** than streaming over DriveFS FUSE which took 1,221–1,388s):

| Preset / 预设 | Input Image / 测试图 | Frontend | Completion + Export | Total Time / 单图总耗时 | Output PBR GLB |
| --- | --- | ---: | ---: | ---: | --- |
| **Sprint Fast** (`512 / 512, 2K`) | `mechanical_beetle.png` | 117.6s | 23.9s | **145.8s (~2.43 min)** | `8.19 MB` (`10,150` v / `9,502` f, `2K`) |
| **Sprint Balanced** (`g512 / m1024, 4K`) | `pumpkin_wizard.png` (RGB) | 104.0s | 67.1s | **176.0s (~2.93 min)** | `22.29 MB` (`9,051` v / `9,822` f, `4K`) |
| **Sprint High** (`1024 / 1024, 4K`) | `peony_teapot.png` | 103.9s | 37.8s | **146.1s (~2.44 min)** | `16.00 MB` (`7,116` v / `9,434` f, `4K`) |

---

## Quick Start / 快速上手

### 1. Free T4 Edition (Zero Auth, Zero Drive Mount) / 免费 T4 保底版（零认证、零挂载）
- **English**:
  1. Click the **Free T4** **Open in Colab** badge above and select `Runtime → Change runtime type → T4 GPU`.
  2. Click **`Runtime → Run all`**. No Google Drive mount or Hugging Face login is required — prebuilt T4 wheels install from GitHub Releases in **~23s** and public weights (~10.9 GB) download automatically; total end-to-end time is **~4.85 min**.
- **中文**：
  1. 点击上方 **Free T4 保底版** 的 **Open in Colab** 徽章，确认 `Runtime → Change runtime type → T4 GPU`。
  2. 直接点击 **`Runtime → Run all`** 即可：无需挂载 Google Drive、无需登录 Hugging Face，自动从 GitHub Releases 秒装预编译 T4 wheel（约 **23 秒**）并免登录拉取公开权重（约 10.9 GB），全新 T4 端到端共约 **4.85 分钟**。

### 2. L4 / A100 Full Sprint Edition (Zero Auth, Zero Drive Mount) / L4 / A100 完整加速版（同样零认证、零挂载）
- **English**:
  1. Click the **Full** **Open in Colab** badge above and select `L4` or `A100` in `Runtime → Change runtime type`.
  2. Click **`Runtime → Run all`**. No Google Drive mount or Hugging Face login is required — Step 3 installs all 5 prebuilt wheels from GitHub Releases (~1 min), Step 4 fetches public weights to local NVMe SSD + shared DINOv3 via zero-auth `gdown` (~12s, ~3.2 min total once), and Step 6 generates a **4K PBR 3D GLB in ~2.4–2.9 min** on A100! *(If anonymous Drive quota is ever hit during heavy traffic, simply add a Drive shortcut to `MyDrive/SUPRA-Tex-Colab` and check `USE_GOOGLE_DRIVE = True` in Step 2.)*
- **中文**：
  1. 点击上方 **Full 加速版** 的 **Open in Colab** 徽章，在 `Runtime → Change runtime type` 中选择 `L4` 或 `A100`。
  2. 直接点击 **`Runtime → Run all`** 即可：无需挂载 Drive、无需登录 HF、无需申请 DINOv3 权限——第 3 步从 GitHub Releases 秒装 5 个预编译 wheel（~1 分钟），第 4 步直拉全部权重到本地 SSD（含免认证 `gdown` 12 秒拉取 DINOv3，一次性共 ~3.2 分钟），第 6 步在 A100 上每张图仅需 **2.4–2.9 分钟** 即可生成 **4K PBR 3D GLB**！*（如遇高峰期匿名限流，再勾选第 2 步 `USE_GOOGLE_DRIVE = True` 挂载快捷方式作为备份即可。）*

---

## Maintainer Guide: Build & Share One Unified Google Drive Folder / 维护者一键打包共享

两套版本共用同一个 `MyDrive/SUPRA-Tex-Colab/` 目录，权重零重复：

```text
SUPRA-Tex-Colab/
├── wheels/
│   ├── py313-torch2.14.1+cu130-sm75/      # T4 预编译 4 wheels (nvdiffrast, flex_gemm, cumesh, o_voxel)
│   └── py313-torch2.14.1+cu130-all-gpus/  # L4/A100/H100 通用预编译 5 wheels (+ natten)
└── ckpts/
    ├── t4_texturing/               # ~10.9 GB（T4 保底版与 L4/A100 完整版共用）
    │   ├── completion/
    │   └── vae/
    └── full_extra/                 # ~51.3 GB（仅 L4/A100 图生 3D 需要）
        ├── material/
        ├── qwen-base/
        ├── geometry/
        ├── moge2/
        ├── dino/
        ├── rmbg/
        ├── naf/naf_release.pth
        └── sprint3d_ss/
```

**打包步骤**：
1. 在 Colab T4 上跑完 `SUPRA_Tex_Colab_T4.ipynb` 第 1–4 步，再运行底部 `[Maintainer Only]` cell，即可生成 `wheels/*-sm75/` 与 `ckpts/t4_texturing/`。
2. （可选）在 Colab L4/A100 上跑完 `SUPRA_Tex_Colab.ipynb` 第 1–4 步，再运行底部 `[Maintainer Only]` cell，自动补充 `wheels/` 与 `ckpts/full_extra/`。
3. 在 Google Drive 中右键 `SUPRA-Tex-Colab` → **共享 (Share) → 知道链接的任何人（查看者）**，把链接发给同学即可。

---

## Repository Layout

- `notebooks/SUPRA_Tex_Colab_T4.ipynb` — Free Colab T4 texturing notebook
- `notebooks/SUPRA_Tex_Colab.ipynb` — Colab L4/A100 full Image-to-3D Sprint notebook
- `patches/t4_speedup.patch` — Patch applied on top of upstream `Supra-3D/SUPRA-Tex`
- `tests/test_t4_low_ram_completion.py` — Unit tests for T4 FP16 autocast, streaming weights, and CLI flags

## Licenses

The notebooks and patch code in this repository are MIT licensed (see [`LICENSE`](LICENSE)). Upstream [SUPRA-Tex](https://github.com/Supra-3D/SUPRA-Tex) weights and third-party models (Qwen-Image-2.1, TRELLIS.2, Pixal3D, MoGe-2, DINOv3, BiRefNet, Sprint3D CC BY-NC 4.0) remain governed by their respective upstream licenses.
