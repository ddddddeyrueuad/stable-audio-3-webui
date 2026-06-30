# Stable Audio 3 - Standalone WebUI / 独立 WebUI

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/downloads/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)]()
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A self-contained Gradio web interface for Stability AI's Stable Audio 3 Medium model. Generate music from text prompts — entirely on your own machine.

> 一个独立的 Gradio Web 界面，用于 Stability AI 的 Stable Audio 3 Medium 模型。通过文本描述在本地生成音乐。

---

## Features / 功能

| | |
|---|---|
| 🎹 Text-to-Audio / 文本生成音频 | Generate music from text descriptions |
| 🔄 Audio-to-Audio / 音频风格迁移 | Restyle existing audio with a prompt |
| 🎨 Inpainting / 音频修复 | Regenerate specific regions of audio |
| 🎛️ Full Control / 完整参数控制 | Steps, CFG, sampler, duration, seed, batch size |
| 📊 Spectrogram / 频谱图 | Real-time visual output |

---

## Quick Start / 快速开始

### Prerequisites / 前置条件

- **Python 3.10+** — [python.org](https://www.python.org/downloads/) (check "Add Python to PATH")
- **Git** — [git-scm.com](https://git-scm.com/download/win)
- **NVIDIA GPU** with 8GB+ VRAM and CUDA 12.x (required for Medium model)
- **Flash Attention 2** — prebuilt wheel is recommended (see below)

> **Python 3.10+** — [python.org](https://www.python.org/downloads/) (勾选"添加到 PATH")  
> **Git** — [git-scm.com](https://git-scm.com/download/win)  
> **NVIDIA 显卡** 8GB+ 显存 + CUDA 12.x（Medium 模型必需）  
> **Flash Attention 2** — 推荐使用预编译 wheel

### 1. Clone / 克隆仓库

```bash
git clone https://github.com/YOUR_USERNAME/stable-audio-3-webui.git
cd stable-audio-3-webui
```

### 2. Setup / 安装

**Windows:**
```cmd
setup.bat
```

**Linux / macOS:**
```bash
chmod +x setup.sh
./setup.sh
```

This creates an isolated `.venv` virtual environment and installs all dependencies.

> 这会创建独立的 `.venv` 虚拟环境并安装所有依赖。

### 3. Download Model / 下载模型

Choose one of the following methods:

> 选择以下方式之一：

#### Option A: From ModelScope / 从魔搭下载 (recommended for China users / 国内推荐)

```cmd
.venv\Scripts\activate
python download_models.py
```

Downloads model files from ModelScope into the local `models/` directory (~10 GB).

> 从魔搭下载模型文件到本地 `models/` 目录（约 10 GB）。

#### Option B: Automatic download via HF mirror / 通过 HF 镜像自动下载

The WebUI will automatically download models from `hf-mirror.com` on first use (requires HF access token for gated models).

> 首次使用时 WebUI 会自动从 `hf-mirror.com` 下载模型（需要 HF 访问令牌）。

#### Option C: Manual / 手动下载

Download from [ModelScope](https://modelscope.cn/models/stabilityai/stable-audio-3-medium/files) and place files in:

> 从[魔搭](https://modelscope.cn/models/stabilityai/stable-audio-3-medium/files)下载并放入：

```
models/
├── medium/
│   ├── model_config.json
│   └── model.safetensors
└── t5gemma-b-b-ul2/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── special_tokens_map.json
```

### 4. Install Flash Attention / 安装 Flash Attention

**Windows** (recommended / 推荐):

```cmd
.venv\Scripts\activate
pip install https://github.com/kingbri1/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu128torch2.7.0cxx11abiFALSE-cp311-cp311-win_amd64.whl
```

For other Python/CUDA versions, see [kingbri1/flash-attention releases](https://github.com/kingbri1/flash-attention/releases).

> 其他 Python/CUDA 版本请查看 [kingbri1/flash-attention releases](https://github.com/kingbri1/flash-attention/releases)。

**Linux:**
```bash
pip install https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.6.3+cu126torch2.7-cp310-cp310-linux_x86_64.whl
```

### 5. Run / 运行

**Windows:**
```cmd
run.bat
```

**Linux / macOS:**
```bash
./run.sh
```

Open **http://127.0.0.1:7860** in your browser.

> 在浏览器中打开 **http://127.0.0.1:7860**。

| Argument / 参数 | Description / 说明 |
|---|---|
| `run.bat --share` | Create public link / 创建公网链接 |
| `run.bat --lan` | Allow LAN access / 允许局域网访问 |
| `run.bat --port 8080` | Custom port / 自定义端口 |

---

## Directory Structure / 目录结构

```
stable-audio-3-webui/
├── setup.bat              # Windows one-click setup / 一键安装
├── run.bat                # Windows one-click launch / 一键启动
├── setup.sh               # Linux/macOS setup / 安装脚本
├── run.sh                 # Linux/macOS launch / 启动脚本
├── download_models.py     # ModelScope downloader / 魔搭下载工具
├── webui.py               # Main WebUI application / 主程序
├── README.md              # This file / 本文件
├── .venv/                 # Virtual environment (gitignored) / 虚拟环境
├── models/                # Downloaded models (gitignored) / 模型文件
└── outputs/               # Generated audio (gitignored) / 生成音频
```

---

## Usage Guide / 使用指南

### Text-to-Audio / 文本生成音频

1. Enter a descriptive prompt / 输入描述性提示词
2. Set duration (1-380 seconds) / 设置时长（1-380 秒）
3. Click **Generate** / 点击 **生成**

```
Prompt: "Lo-fi hip hop beat with warm piano chords, vinyl crackle, 85 BPM"
Duration: 30s | Steps: 8 | CFG: 1.0 | Sampler: pingpong
```

### Audio-to-Audio / 音频风格迁移

1. Switch mode to **"Audio-to-Audio"** / 切换模式到 "Audio-to-Audio"
2. Upload source audio / 上传源音频
3. Enter a style prompt / 输入风格提示词
4. Adjust **Init Noise Level** (0.9 = creative, 0.1 = preserve original)

### Inpainting / 音频修复

1. Switch mode to **"Inpainting"** / 切换模式到 "Inpainting"
2. Upload audio to inpaint / 上传待修复音频
3. Set mask start/end times (e.g., `4` to `8`) / 设置修复区间
4. Enter a prompt for the inpainted region / 输入修复描述

---

## Parameters Reference / 参数参考

| Parameter / 参数 | Range / 范围 | Default / 默认 | Description / 说明 |
|---|---|---|---|
| **Steps / 步数** | 1-100 | 8 | Higher = better quality, slower / 越高质量越好但越慢 |
| **CFG Scale** | 0-25 | 1.0 | Prompt adherence / 提示词遵循度 |
| **Seed** | -1 = random | -1 | Reproducible results / 可复现结果 |
| **Sampler / 采样器** | pingpong, euler, dpmpp, rk4 | pingpong | Sampling algorithm / 采样算法 |
| **Sigma Max** | 0-1 | 1.0 | Noise schedule / 噪声调度 |
| **Duration / 时长** | 1-380s | 30s | Audio length / 音频长度 |
| **Duration Padding** | 0-30s | 6s | Extra context / 额外上下文 |

---

## Portability / 移植说明

To move to another machine:

1. Copy the entire `stable-audio-3-webui/` folder (including `models/` if downloaded)
2. **Delete `.venv/`** — virtual environments are not portable
3. Run `setup.bat` on the new machine
4. Run `run.bat`

> 移植到其他电脑：  
> 1. 复制整个 `stable-audio-3-webui/` 文件夹（含 `models/`）  
> 2. **删除 `.venv/`** — 虚拟环境不能跨机使用  
> 3. 在新电脑上运行 `setup.bat`  
> 4. 运行 `run.bat`

---

## Troubleshooting / 常见问题

| Problem / 问题 | Solution / 解决 |
|---|---|
| `GatedRepoError: 403` | Medium model requires HF authorization. Use local models from ModelScope instead. / 需要 HF 授权，改用 ModelScope 本地模型。 |
| `Unknown sampler_type` | Use `pingpong` sampler (default). / 使用 `pingpong` 采样器。 |
| `Couldn't instantiate backend tokenizer` | `pip install sentencepiece` and re-download `models/t5gemma-b-b-ul2/tokenizer.json` |
| `flash_attn` not found | Install prebuilt wheel (see Quick Start step 4). / 安装预编译 wheel。 |
| Gradio 502 error | Close proxy/VPN, or `netsh winhttp reset proxy`. / 关闭代理或重置 WinHTTP 代理。 |
| CUDA out of memory | Reduce duration. / 减少时长。 |

---

## License / 许可

This WebUI wrapper is MIT licensed. Stable Audio 3 model weights use the [Stability AI Community License](https://stability.ai/license).

> 本 WebUI 包装器使用 MIT 许可。Stable Audio 3 模型权重使用 [Stability AI Community License](https://stability.ai/license)。

## Links / 链接

- [Stable Audio 3 GitHub](https://github.com/Stability-AI/stable-audio-3)
- [ModelScope Mirror / 魔搭镜像](https://modelscope.cn/models/stabilityai/stable-audio-3-medium/files)
- [Technical Report / 技术报告](https://arxiv.org/abs/2605.17991)
- [Flash-Attention Windows Wheels](https://github.com/kingbri1/flash-attention/releases)
