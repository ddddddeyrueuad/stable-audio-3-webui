#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║     Stable Audio 3 - WebUI Setup (Linux/Mac)        ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# ── Step 1: Check Python ──
echo "[1/6] Checking Python installation..."
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] python3 not found. Please install Python 3.10+."
    exit 1
fi
PYVER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "        Found Python $PYVER"

MAJOR=$(echo "$PYVER" | cut -d. -f1)
MINOR=$(echo "$PYVER" | cut -d. -f2)
if [ "$MAJOR" -lt 3 ] || { [ "$MAJOR" -eq 3 ] && [ "$MINOR" -lt 10 ]; }; then
    echo "[ERROR] Python 3.10+ required. Found: $PYVER"
    exit 1
fi

# ── Step 2: Detect CUDA ──
echo ""
echo "[2/6] Checking CUDA availability..."
CUDA_AVAILABLE=0
if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    CUDA_AVAILABLE=1
    echo "        GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
else
    echo "        No CUDA GPU detected. Installing CPU-only PyTorch."
    echo "        NOTE: Only 'small-music' and 'small-sfx' models will work."
fi

# ── Step 3: Create Virtual Environment ──
echo ""
echo "[3/6] Creating virtual environment '.venv'..."
if [ -d "$VENV_DIR" ]; then
    echo "        Virtual environment already exists."
    read -rp "        Recreate it? [y/N] " answer
    if [[ "$answer" =~ ^[Yy]$ ]]; then
        rm -rf "$VENV_DIR"
        python3 -m venv "$VENV_DIR"
    fi
else
    python3 -m venv "$VENV_DIR"
fi
echo "        Virtual environment ready."

# ── Step 4: Activate & Upgrade pip ──
echo ""
echo "[4/6] Activating environment and upgrading pip..."
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel --quiet
echo "        Done."

# ── Step 5: Install PyTorch ──
echo ""
echo "[5/6] Installing PyTorch (this may take a while)..."

if [ "$CUDA_AVAILABLE" -eq 1 ]; then
    echo "        Installing PyTorch with CUDA 12.6 support..."
    pip install torch==2.7.1 torchaudio==2.7.1 \
        --index-url https://download.pytorch.org/whl/cu126 --quiet || {
        echo "        Pinned version failed, trying latest..."
        pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
    }
else
    echo "        Installing CPU-only PyTorch..."
    pip install torch==2.7.1 torchaudio==2.7.1 \
        --index-url https://download.pytorch.org/whl/cpu --quiet || {
        echo "        Pinned version failed, trying latest..."
        pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    }
fi
echo "        PyTorch installed."

# ── Step 6: Install stable-audio-3 and deps ──
echo ""
echo "[6/6] Installing stable-audio-3 and WebUI dependencies..."

pip install \
    einops>=0.8.2 \
    einops-exts>=0.0.4 \
    numpy>=2.2.6 \
    packaging>=26.0 \
    safetensors>=0.7.0 \
    tqdm>=4.67.3 \
    huggingface-hub>=1.7.1 \
    transformers>=5.8.0 \
    soundfile>=0.13.1 \
    --quiet

pip install \
    gradio>=6.3.0 \
    matplotlib>=3.10.8 \
    accelerate>=1.13.0 \
    --quiet

echo "        Installing stable-audio-3 from GitHub..."
if ! pip install git+https://github.com/Stability-AI/stable-audio-3.git --quiet; then
    echo "        Direct GitHub install failed. Cloning and installing locally..."
    CLONE_DIR="/tmp/stable-audio-3-clone-$$"
    git clone https://github.com/Stability-AI/stable-audio-3.git "$CLONE_DIR" --depth 1
    pip install -e "$CLONE_DIR" --quiet
    rm -rf "$CLONE_DIR"
fi

# ── Verify ──
echo ""
echo "────────────────────────────────────────────"
echo "  Verifying installation..."
echo "────────────────────────────────────────────"

python -c 'import torch; print(f"  PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")'
python -c 'from stable_audio_3 import StableAudioModel; print("  stable-audio-3: OK")'
python -c 'import gradio; print(f"  Gradio: {gradio.__version__}")'

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║           Setup Complete!                           ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  Run the WebUI:                                     ║"
echo "║    ./run.sh                                         ║"
echo "║                                                     ║"
echo "║  Or manually:                                       ║"
echo "║    source .venv/bin/activate                        ║"
echo "║    python webui.py                                  ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""
