# SUPRA-Tex Colab Edition

Google Colab notebooks and lightweight runtime patches for running **[SUPRA-Tex](https://github.com/Supra-3D/SUPRA-Tex)** without a local GPU — with **Google Drive shared checkpoints/wheels** and **Sprint + low-RAM acceleration**.

为没有本地 GPU 的同学准备的 **SUPRA-Tex Colab 专用仓库**，包含免费 **T4 保底版** 与 **L4 / A100 完整加速版**，支持通过 Google Drive 一键共享权重与预编译 CUDA wheel。

---

## One-Click Launch / 一键打开 Colab

| 版本 / Edition | 适用 GPU | 功能 / Capability | 需 HF/DINOv3 权限？ | 启动链接 |
| --- | --- | --- | --- | --- |
| **Free T4 保底版** (`SUPRA_Tex_Colab_T4.ipynb`) | **免费 Colab T4** (15 GB VRAM / 12.7 GB RAM) | 已有 3D 网格 PBR 材质补全 (`texturing.py`) | **否**（免登录） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chensjtu/SUPRA-Tex-Colab/blob/main/notebooks/SUPRA_Tex_Colab_T4.ipynb) |
| **Full 加速版** (`SUPRA_Tex_Colab.ipynb`) | **Colab L4 / A100** (≥ 24 GB VRAM / ≥ 40 GB RAM) | 单图生成带 PBR 贴图的 3D GLB (`infer.py`) + 已有网格贴图 | 挂载共享 Drive 则**否**；否则需 DINOv3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chensjtu/SUPRA-Tex-Colab/blob/main/notebooks/SUPRA_Tex_Colab.ipynb) |

> **Shared Google Drive Checkpoints & Precompiled Wheels / 共享权重与预编译包 (`SUPRA-Tex-Colab`, 62.3 GB — T4 + L4/A100/H100)**  
> 👉 https://drive.google.com/drive/folders/1ty0SdWarqvAjM-R5Je_skqNMbCtNcekP?usp=sharing  
> - **English**: Click **Organize → Add shortcut to Drive** into your **My Drive** root (`MyDrive/SUPRA-Tex-Colab`) to skip HF login and Meta DINOv3 approval in the Full L4/A100 edition (optional for the Free T4 edition, which runs with zero login/auth out of the box!).  
> - **中文**：点击 **「整理 → 添加快捷方式到云端硬盘 (Add shortcut to Drive)」** 放到「我的云端硬盘」根目录（`MyDrive/SUPRA-Tex-Colab`），供 L4/A100 完整版免 HF 登录、免 DINOv3 权限直接运行（免费 T4 版默认零挂载、零认证开箱即用）。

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

### 2. L4 / A100 Full Sprint Edition (Shared Drive skips DINOv3 approval) / L4 / A100 完整加速版（挂载共享 Drive 免申请 DINOv3）
- **English**:
  1. Open the shared Google Drive folder [**`SUPRA-Tex-Colab`**](https://drive.google.com/drive/folders/1ty0SdWarqvAjM-R5Je_skqNMbCtNcekP?usp=sharing), click **Organize → Add shortcut to Drive**, and place it in your **My Drive** root (`MyDrive/SUPRA-Tex-Colab`). *(Using a Drive shortcut avoids public download rate limits and `gdown`'s 50-file folder cap, without consuming your Drive quota.)*
  2. Click the **Full** **Open in Colab** badge above, select `L4` or `A100` in `Runtime → Change runtime type`, and run sequentially (~30s wheel install).
- **中文**：
  1. 打开共享 Google Drive 文件夹：[**`SUPRA-Tex-Colab` 共享权重与预编译包**](https://drive.google.com/drive/folders/1ty0SdWarqvAjM-R5Je_skqNMbCtNcekP?usp=sharing)，点击右上角 **「整理 → 添加快捷方式到云端硬盘 (Add shortcut to Drive)」**，放到「我的云端硬盘」根目录（`MyDrive/SUPRA-Tex-Colab`）。*(使用快捷方式挂载可以避免触发 Google Drive 单日流量限额与 `gdown` 50 文件目录上限，且不占同学自己的 Drive 空间。)*
  2. 点击上方 **Full 加速版** 的 **Open in Colab** 徽章，确认 `Runtime → Change runtime type` 选了 `L4` 或 `A100`，按顺序运行即可（已有预编译 wheel 时环境安装仅需约 **30 秒**）。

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
