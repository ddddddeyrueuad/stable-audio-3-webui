#!/usr/bin/env python3
"""
Download Stable Audio 3 models from ModelScope to local models/ directory.

Usage:
    .venv\Scripts\activate
    python download_models.py              # download all 3 models
    python download_models.py --model medium   # download specific model
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve

# ModelScope API base
API_BASE = "https://modelscope.cn/api/v1/models"

MODELS = {
    "medium": "stabilityai/stable-audio-3-medium",
}

# Text encoder is shared, bundled with medium model on ModelScope
TEXT_ENCODER_REPO = "stabilityai/stable-audio-3-medium"
TEXT_ENCODER_DIR = "t5gemma-b-b-ul2"


class ProgressHook:
    """Simple download progress reporter."""
    def __init__(self, name):
        self.name = name
        self.last_pct = -1
        self.start = time.time()

    def __call__(self, block_num, block_size, total_size):
        if total_size <= 0:
            return
        pct = min(int(block_num * block_size * 100 / total_size), 100)
        if pct - self.last_pct >= 10:
            elapsed = time.time() - self.start
            speed = (block_num * block_size) / (1024 * 1024 * max(elapsed, 0.1))
            print(f"  {self.name}: {pct}% ({speed:.1f} MB/s)")
            self.last_pct = pct


def _http_get_json(url: str) -> dict:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _download_file(url: str, dest: Path, label: str = ""):
    """Download a file with progress."""
    if dest.exists():
        print(f"  [{label}] already exists, skipping")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [{label}] downloading...")
    try:
        urlretrieve(url, str(dest), ProgressHook(label))
        print(f"  [{label}] done ({dest.stat().st_size / 1024 / 1024:.0f} MB)")
    except Exception as e:
        print(f"  [{label}] FAILED: {e}")
        if dest.exists():
            dest.unlink()
        raise


def download_model(model_key: str, target_dir: Path):
    """Download a single model from ModelScope to target_dir."""
    repo = MODELS[model_key]
    print(f"\n{'='*50}")
    print(f"  Model: {model_key}  ({repo})")
    print(f"  Target: {target_dir}")
    print(f"{'='*50}")

    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Get file list from ModelScope API
    api_url = f"{API_BASE}/{repo}/repo/files"
    print(f"  Fetching file list...")
    data = _http_get_json(api_url)
    files = data["Data"]["Files"]

    # 2. Download each file
    for f in files:
        name = f["Name"]
        path = f["Path"]
        ftype = f["Type"]
        sha = f.get("Sha256", "")

        if ftype == "tree":
            # Directory - skip (handled by individual files)
            continue

        if not sha:
            print(f"  [{path}] no sha256, skipping")
            continue

        # ModelScope raw download URL
        dl_url = f"https://modelscope.cn/models/{repo}/resolve/master/{path}"
        dest = target_dir / path
        _download_file(dl_url, dest, path)

    # 3. Also download text encoder if not already present
    _download_text_encoder(target_dir.parent)


def _download_text_encoder(models_dir: Path):
    """Download shared text encoder to models/ directory."""
    enc_dir = models_dir / TEXT_ENCODER_DIR
    if enc_dir.exists():
        print(f"  Text encoder already at {enc_dir}, skipping")
        return

    print(f"\n  Downloading shared text encoder...")
    api_url = f"{API_BASE}/{TEXT_ENCODER_REPO}/repo/files"
    data = _http_get_json(api_url)
    files = data["Data"]["Files"]

    for f in files:
        path = f["Path"]
        ftype = f["Type"]
        sha = f.get("Sha256", "")

        if not path.startswith(TEXT_ENCODER_DIR + "/"):
            continue
        if ftype == "tree":
            continue
        if not sha:
            continue

        dl_url = f"https://modelscope.cn/models/{TEXT_ENCODER_REPO}/resolve/master/{path}"
        dest = models_dir / path
        _download_file(dl_url, dest, path)


def main():
    parser = argparse.ArgumentParser(description="Download Stable Audio 3 models from ModelScope")
    parser.add_argument(
        "--model", type=str, default=None,
        help="Download specific model (small-music, small-sfx, medium). Default: all",
    )
    parser.add_argument(
        "--dir", type=str, default=None,
        help="Target directory (default: models/ next to this script)",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    models_dir = Path(args.dir) if args.dir else (script_dir / "models")
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"""
==================================================
   Stable Audio 3 - Model Downloader
   Source: modelscope.cn
   Target: {str(models_dir)}
==================================================
    """)

    if args.model:
        if args.model not in MODELS:
            print(f"Unknown model '{args.model}'. Choices: {list(MODELS.keys())}")
            sys.exit(1)
        download_model(args.model, models_dir / args.model)
    else:
        for key in MODELS:
            download_model(key, models_dir / key)

    print(f"\n{'='*50}")
    print(f"  All downloads complete!")
    print(f"  Models saved to: {models_dir}")
    print(f"  Total size: check with: dir /s {models_dir}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
