#!/usr/bin/env python3
"""
Stable Audio 3 - Standalone WEBUI
=================================
A self-contained Gradio web interface for Stable Audio 3 models.

Supports:
  - Text-to-Audio generation
  - Audio-to-Audio style transfer
  - Inpainting / Continuation
  - LoRA personalization
  - Multiple model selection (small-music, small-sfx, medium)

Requirements are installed via the companion setup script.
"""

from __future__ import annotations

import gc
import math
import os
import re
import sys
import threading
import time
import warnings
from pathlib import Path

# ── early warning suppression ──────────────────────────────────────────────
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

# ── Hugging Face mirror for faster downloads in China ─────────────────
# Priority: MODELSCOPE (env) > HF_ENDPOINT (env) > hf-mirror.com (default)
_HF_SOURCE = os.environ.get("MODELSCOPE", "") or os.environ.get("HF_ENDPOINT", "")
if not _HF_SOURCE:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
import torchaudio
import gradio as gr

# ── check that stable_audio_3 is importable ───────────────────────────────
try:
    from stable_audio_3 import StableAudioModel
    from stable_audio_3.interface.aeiou import audio_spectrogram_image
    from stable_audio_3.verbose import set_verbose
except ImportError as e:
    print(f"\n[ERROR] Cannot import stable_audio_3: {e}")
    print("Please run the setup script first:")
    print("  Windows:   setup.bat")
    print("  Linux/Mac: ./setup.sh")
    print()
    input("Press Enter to exit...")
    sys.exit(1)

# ── helpers ────────────────────────────────────────────────────────────────
_PROMPT_CLEAN_RE = re.compile(r'[\\/:*?"<>|]')


def _condense_prompt(prompt: str) -> str:
    """Make a prompt safe for filenames."""
    prompt = _PROMPT_CLEAN_RE.sub("-", prompt)[:150]
    return prompt if prompt else "_"


def _parse_inpaint_regions(starts_csv: str, ends_csv: str):
    """Parse comma-separated inpaint start/end regions."""
    def _parse(value: str):
        values = [v.strip() for v in (value or "").split(",") if v.strip()]
        try:
            return [float(v) for v in values]
        except ValueError as exc:
            raise gr.Error("Inpaint regions must be comma-separated numbers.") from exc

    starts = _parse(starts_csv)
    ends = _parse(ends_csv)
    if not starts and not ends:
        return None, None
    if not starts or not ends:
        raise gr.Error("Inpaint starts and ends must both be provided.")
    if len(starts) != len(ends):
        raise gr.Error("Inpaint starts and ends must have the same number of regions.")
    if any(s < 0 or e <= s for s, e in zip(starts, ends)):
        raise gr.Error("Each inpaint region must have non-negative start before its end.")
    return (
        starts[0] if len(starts) == 1 else starts,
        ends[0] if len(ends) == 1 else ends,
    )


# ── constants ──────────────────────────────────────────────────────────────
MODEL_CHOICES = {
    "Medium - High Quality (CUDA required, 1.4B)": "medium",
}

SAMPLE_RATE = 44100
MAX_SAMPLE_SIZE = {
    "medium": 16773120,       # ~380s
}

# ── CSS ────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
:root {
    --bg: #0f0f0f;
    --panel: #1a1a1a;
    --border: #2a2a2a;
    --text: #e0e0e0;
    --accent: #6c5ce7;
    --accent-hover: #7d6ff0;
    --danger: #e74c3c;
    --success: #2ecc71;
    --radius: 8px;
}
body { background: var(--bg) !important; }
.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
}
.app-header {
    text-align: center;
    padding: 20px 0 10px;
}
.app-header h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6c5ce7, #a29bfe);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.app-header p {
    color: #888;
    font-size: 0.9rem;
    margin: 4px 0 0;
}
.status-ready { color: var(--success); }
.status-busy { color: #f39c12; }
.status-error { color: var(--danger); }

#generate-btn {
    background: linear-gradient(135deg, #6c5ce7, #a29bfe) !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 1.1rem !important;
    border: none !important;
    transition: all 0.2s !important;
}
#generate-btn:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(108,92,231,0.4);
}

footer { visibility: hidden; }
"""

# ── generation callback ────────────────────────────────────────────────────
def generate_audio(
    model_name: str,
    prompt: str,
    negative_prompt: str,
    duration: float,
    steps: int,
    cfg_scale: float,
    seed: int,
    sampler_type: str,
    sigma_max: float,
    init_audio_path: str | None,
    init_noise_level: float,
    inpaint_audio_path: str | None,
    inpaint_start: str,
    inpaint_end: str,
    batch_size: int,
    duration_padding: float,
    progress=gr.Progress(),
):
    """Main generation handler."""
    model_id = MODEL_CHOICES[model_name]

    # ── validation ──
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    max_dur = MAX_SAMPLE_SIZE[model_id] / SAMPLE_RATE
    if duration > max_dur:
        raise gr.Error(f"Maximum duration for '{model_id}' is {max_dur:.0f}s. Requested: {duration:.0f}s.")
    if duration < 1:
        raise gr.Error("Duration must be at least 1 second.")

    # ── load model ──
    progress(0.05, desc="Loading model...")
    model = _get_model(model_id, local_dir=_LOCAL_MODELS_DIR)

    # ── prepare init audio ──
    init_audio = None
    if init_audio_path:
        progress(0.08, desc="Loading init audio...")
        try:
            audio_tensor, in_sr = torchaudio.load(init_audio_path)
            init_audio = (in_sr, audio_tensor)
        except Exception as e:
            raise gr.Error(f"Failed to load init audio: {e}")

    # ── prepare inpaint audio ──
    inpaint_audio = None
    mask_start = None
    mask_end = None
    if inpaint_audio_path:
        progress(0.10, desc="Loading inpaint audio...")
        try:
            audio_tensor, in_sr = torchaudio.load(inpaint_audio_path)
            inpaint_audio = (in_sr, audio_tensor)
            mask_start, mask_end = _parse_inpaint_regions(inpaint_start, inpaint_end)
        except Exception as e:
            raise gr.Error(f"Failed to load inpaint audio: {e}")

    # ── generate ──
    progress(0.15, desc="Generating audio...")

    sample_size = _get_sample_size_for_duration(model_id, duration, duration_padding)
    seed_val = seed if seed != -1 else np.random.randint(0, 2**31 - 1)

    generate_kwargs = {
        "prompt": prompt.strip(),
        "negative_prompt": negative_prompt.strip() if negative_prompt else None,
        "duration": duration,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "seed": seed_val,
        "sampler_type": sampler_type,
        "sigma_max": sigma_max,
        "batch_size": int(batch_size),
        "sample_size": sample_size,
        "init_audio": init_audio,
        "init_noise_level": init_noise_level,
        "inpaint_audio": inpaint_audio,
        "inpaint_mask_start_seconds": mask_start,
        "inpaint_mask_end_seconds": mask_end,
        "duration_padding_sec": duration_padding,
        "truncate_output_to_duration": True,
    }

    result_audio = model.generate(**generate_kwargs)

    # ── process output ──
    progress(0.85, desc="Processing output...")
    from einops import rearrange
    audio = rearrange(result_audio, "b d n -> d (b n)")
    audio = audio.to(torch.float32).clamp(-1, 1).mul(32767).to(torch.int16).cpu()

    # Save temp file
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    safe_prompt = _condense_prompt(prompt)
    output_path = output_dir / f"{safe_prompt}_seed{seed_val}.wav"
    torchaudio.save(str(output_path), audio, SAMPLE_RATE)

    # Generate spectrogram
    spectrogram = audio_spectrogram_image(audio, sample_rate=SAMPLE_RATE)

    progress(1.0, desc="Done!")
    return str(output_path), spectrogram


# ── model cache ────────────────────────────────────────────────────────────
_model_cache: dict = {}
_LOCAL_MODELS_DIR = Path(__file__).resolve().parent / "models"


def _get_model(model_id: str, local_dir: str | None = None) -> StableAudioModel:
    """Lazy-load and cache model. Checks local models/ dir first."""
    if model_id not in _model_cache:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_half = model_id == "medium" and torch.cuda.is_available()
        if model_id == "medium" and not torch.cuda.is_available():
            print("[WARN] Medium model is designed for GPU. Performance may be poor on CPU.")

        # Resolve local model directory
        models_root = Path(local_dir) if local_dir else _LOCAL_MODELS_DIR
        local_model_dir = models_root / model_id
        local_cfg = local_model_dir / "model_config.json"
        local_ckpt = local_model_dir / "model.safetensors"

        print(f"[INFO] Local model dir: {local_model_dir}")
        print(f"[INFO]   config:  {'FOUND' if local_cfg.exists() else 'MISSING'} ({local_cfg})")
        print(f"[INFO]   weights: {'FOUND' if local_ckpt.exists() else 'MISSING'} ({local_ckpt})")

        if local_cfg.exists() and local_ckpt.exists():
            print(f"[INFO] Loading model '{model_id}' from local directory.")
            try:
                model = _load_local_model(model_id, local_model_dir, models_root, device, model_half)
            except Exception as e:
                err_msg = str(e)
                if "sentencepiece" in err_msg.lower() or "backend tokenizer" in err_msg.lower():
                    print(f"[ERROR] Tokenizer loading failed: {e}")
                    print("[FIX] Install sentencepiece:  .venv\\Scripts\\activate && pip install sentencepiece")
                    print("[FIX] Verify tokenizer files:  dir models\\t5gemma-b-b-ul2\\tokenizer*")
                raise
        else:
            print(f"[INFO] Local model incomplete, downloading from {os.environ.get('HF_ENDPOINT', 'HuggingFace')}...")
            model = StableAudioModel.from_pretrained(model_id, device=device, model_half=model_half)

        _model_cache[model_id] = model
        print("[INFO] Model loaded successfully.")
    return _model_cache[model_id]


def _load_local_model(
    model_id: str,
    model_dir: Path,
    models_root: Path,
    device: str,
    model_half: bool,
) -> StableAudioModel:
    """Load model from local directory, patching text_encoder paths if needed."""
    import json as _json
    from stable_audio_3.model_configs import all_models as _all_models
    from stable_audio_3.loading_utils import load_diffusion_cond as _load_diffusion_cond

    cfg_path = model_dir / "model_config.json"
    ckpt_path = model_dir / "model.safetensors"

    if not cfg_path.exists():
        raise FileNotFoundError(f"model_config.json not found at {cfg_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"model.safetensors not found at {ckpt_path}")

    with open(cfg_path, encoding="utf-8") as f:
        model_config = _json.load(f)

    # Patch text_encoder paths to point to local models/ directory if needed.
    # The config references text encoders by HF repo id; we remap them to
    # the shared t5gemma-b-b-ul2 in models/.
    _patch_text_encoder_paths(model_config, models_root)

    model = _load_diffusion_cond(
        model_config,
        str(ckpt_path),
        device=device,
        model_half=model_half,
    )

    return StableAudioModel(model, model_config, device, model_half)


def _patch_text_encoder_paths(model_config: dict, models_root: Path):
    """Replace HF repo references in text encoder config with local paths.

    The model_config.json references a T5-Gemma text encoder via HF repo_id.
    If we have it locally at models/t5gemma-b-b-ul2/, redirect to local path.
    """
    local_encoder = models_root / "t5gemma-b-b-ul2"
    # Only patch if the local encoder directory has real content
    if not local_encoder.is_dir() or not list(local_encoder.iterdir()):
        return

    def _patch(obj):
        if isinstance(obj, dict):
            # If this dict looks like a conditioner config with a text encoder ref
            if obj.get("type") == "t5gemma" and "config" in obj:
                cfg = obj["config"]
                # If we have a local copy and the config references an HF repo
                if local_encoder.is_dir():
                    if "repo_id" in cfg and "stabilityai/" in str(cfg.get("repo_id", "")):
                        cfg["model_path"] = str(local_encoder)
                        cfg["repo_id"] = None
                        cfg.pop("subfolder", None)  # clear subfolder so load path is exactly local_encoder
                        print(f"[INFO] Patched text encoder to local: {local_encoder}")
                    # Also handle subfolder reference
                    if "subfolder" in cfg:
                        # Keep subfolder if the local encoder dir contains it
                        pass

            # Walk into nested structures
            for _key, value in obj.items():
                _patch(value)
        elif isinstance(obj, list):
            for item in obj:
                _patch(item)

    _patch(model_config)


def _get_sample_size_for_duration(model_id: str, duration: float, padding: float) -> int:
    """Calculate appropriate sample size for the given duration."""
    max_size = MAX_SAMPLE_SIZE[model_id]
    target_samples = int((duration + padding) * SAMPLE_RATE)
    # Round up to common alignment
    align = 2048
    target_samples = ((target_samples + align - 1) // align) * align
    return min(target_samples, max_size)


# ── model info ─────────────────────────────────────────────────────────────
def get_model_info(model_name: str) -> str:
    """Return info about the selected model."""
    model_id = MODEL_CHOICES[model_name]
    info = {
        "medium": {
            "params": "1.4B",
            "max_duration": "380s",
            "hardware": "GPU (CUDA)",
            "autoencoder": "SAME-Large",
            "description": "High quality generation. Requires CUDA GPU with >=8GB VRAM and Flash Attention 2.",
        },
    }[model_id]

    return f"""**{model_name.split('(')[0].strip()}**  
Params: {info['params']} | Max Duration: {info['max_duration']} | Hardware: {info['hardware']}  
Autoencoder: {info['autoencoder']}  
*{info['description']}*"""


# ── UI builder ─────────────────────────────────────────────────────────────
def create_ui():
    """Build the Gradio interface."""

    with gr.Blocks(
        css=CUSTOM_CSS,
        title="Stable Audio 3 - WebUI",
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="slate",
            neutral_hue="slate",
        ),
    ) as demo:

        # ── Header ──
        gr.HTML("""
        <div class="app-header">
            <h1>🎵 Stable Audio 3</h1>
            <p>Generate music & sound effects from text prompts</p>
        </div>
        """)

        with gr.Row():
            with gr.Column(scale=1):
                # ── Model Selection ──
                gr.Markdown("### 🤖 Model")
                model_dropdown = gr.Dropdown(
                    choices=list(MODEL_CHOICES.keys()),
                    value="Medium - High Quality (CUDA required, 1.4B)",
                    label="Select Model",
                    interactive=True,
                )
                model_info = gr.Markdown(value=get_model_info("Medium - High Quality (CUDA required, 1.4B)"))
                model_dropdown.change(
                    fn=get_model_info,
                    inputs=[model_dropdown],
                    outputs=[model_info],
                )

                # ── Generation Mode ──
                gr.Markdown("### 🎛️ Mode")
                mode_radio = gr.Radio(
                    choices=["Text-to-Audio", "Audio-to-Audio", "Inpainting"],
                    value="Text-to-Audio",
                    label="Generation Mode",
                )

                # ── Prompt ──
                gr.Markdown("### 📝 Prompt")
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the audio you want to generate...",
                    lines=3,
                    info="Be descriptive: include genre, mood, tempo, instruments, etc.",
                )
                negative_prompt = gr.Textbox(
                    label="Negative Prompt (optional)",
                    placeholder="What to avoid...",
                    lines=1,
                    visible=True,
                )

                # ── Duration ──
                duration_slider = gr.Slider(
                    minimum=1,
                    maximum=380,
                    value=30,
                    step=1,
                    label="Duration (seconds)",
                )

                # ── Init Audio (visible in Audio-to-Audio mode) ──
                init_audio = gr.Audio(
                    label="Source Audio (for Audio-to-Audio)",
                    type="filepath",
                    visible=False,
                )
                init_noise = gr.Slider(
                    minimum=0.01,
                    maximum=1.0,
                    value=0.9,
                    step=0.01,
                    label="Init Noise Level (higher = more creative)",
                    visible=False,
                )

                # ── Inpaint Audio (visible in Inpainting mode) ──
                inpaint_audio = gr.Audio(
                    label="Audio to Inpaint",
                    type="filepath",
                    visible=False,
                )
                with gr.Row(visible=False) as inpaint_region_row:
                    inpaint_start = gr.Textbox(
                        label="Mask Start (seconds)",
                        placeholder="e.g. 4 or 4, 16",
                        value="",
                    )
                    inpaint_end = gr.Textbox(
                        label="Mask End (seconds)",
                        placeholder="e.g. 8 or 8, 20",
                        value="",
                    )

                def on_mode_change(mode):
                    return {
                        init_audio: gr.update(visible=(mode == "Audio-to-Audio")),
                        init_noise: gr.update(visible=(mode == "Audio-to-Audio")),
                        inpaint_audio: gr.update(visible=(mode == "Inpainting")),
                        inpaint_region_row: gr.update(visible=(mode == "Inpainting")),
                    }

                mode_radio.change(
                    fn=on_mode_change,
                    inputs=[mode_radio],
                    outputs=[init_audio, init_noise, inpaint_audio, inpaint_region_row],
                )

                # ── Generate Button ──
                generate_btn = gr.Button(
                    "⚡ Generate Audio",
                    variant="primary",
                    elem_id="generate-btn",
                    size="lg",
                )

            with gr.Column(scale=1):
                # ── Output ──
                gr.Markdown("### 🔊 Output")
                output_audio = gr.Audio(
                    label="Generated Audio",
                    type="filepath",
                    interactive=False,
                )
                output_spectrogram = gr.Image(
                    label="Spectrogram",
                    visible=True,
                )

                # ── Advanced Settings ──
                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    steps_slider = gr.Slider(
                        minimum=1, maximum=100, value=8, step=1,
                        label="Steps (8 recommended for medium)",
                    )
                    cfg_slider = gr.Slider(
                        minimum=0.0, maximum=25.0, value=1.0, step=0.1,
                        label="CFG Scale (1.0 recommended for medium)",
                    )
                    seed_input = gr.Number(
                        label="Seed (-1 = random)",
                        value=-1,
                        precision=0,
                    )
                    sampler_dropdown = gr.Dropdown(
                        choices=["pingpong", "euler", "dpmpp", "rk4"],
                        value="pingpong",
                        label="Sampler",
                    )
                    sigma_slider = gr.Slider(
                        minimum=0.0, maximum=1.0, value=1.0, step=0.01,
                        label="Sigma Max",
                    )
                    batch_size = gr.Number(
                        label="Batch Size",
                        value=1,
                        minimum=1,
                        maximum=4,
                        precision=0,
                    )
                    duration_padding = gr.Slider(
                        minimum=0.0, maximum=30.0, value=6.0, step=0.5,
                        label="Duration Padding (seconds)",
                    )

        # ── Footer ──
        gr.HTML("""
        <div style="text-align:center; color:#666; padding:20px; font-size:0.8rem;">
            Stable Audio 3 WebUI | Powered by Stability AI |
            <a href="https://github.com/Stability-AI/stable-audio-3" target="_blank" style="color:#a29bfe;">GitHub</a>
        </div>
        """)

        # ── Event binding ──
        generate_btn.click(
            fn=generate_audio,
            inputs=[
                model_dropdown,
                prompt,
                negative_prompt,
                duration_slider,
                steps_slider,
                cfg_slider,
                seed_input,
                sampler_dropdown,
                sigma_slider,
                init_audio,
                init_noise,
                inpaint_audio,
                inpaint_start,
                inpaint_end,
                batch_size,
                duration_padding,
            ],
            outputs=[output_audio, output_spectrogram],
        )

    return demo


# ── main ───────────────────────────────────────────────────────────────────
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Stable Audio 3 WebUI")
    parser.add_argument(
        "--share",
        action="store_true",
        default=False,
        help="Create a public shareable link",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to run the server on",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind to (use 0.0.0.0 for LAN access)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Verbose output",
    )
    parser.add_argument(
        "--modelscope",
        action="store_true",
        default=False,
        help="Download models from modelscope.cn instead of HuggingFace",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Override HF endpoint (e.g. https://hf-mirror.com or https://www.modelscope.cn)",
    )
    args = parser.parse_args()

    set_verbose(args.verbose)

    # Apply download source
    if args.source:
        os.environ["HF_ENDPOINT"] = args.source
    elif args.modelscope:
        os.environ["HF_ENDPOINT"] = "https://www.modelscope.cn"

    # Create outputs directory
    Path("outputs").mkdir(exist_ok=True)

    # Clear proxy env vars for localhost — Gradio 6 startup-events fails otherwise
    for _key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(_key, None)
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
    os.environ.setdefault("no_proxy", "localhost,127.0.0.1,::1")

    print(f"""
===========================================
       Stable Audio 3 - WebUI
-------------------------------------------
  Models: medium (1.4B, CUDA)
  Port:   {args.port}
  Host:   {args.host}
  Source: {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}
===========================================
    """)

    demo = create_ui()
    demo.queue(max_size=10)
    try:
        demo.launch(
            server_name=args.host,
            server_port=args.port,
            share=args.share,
            show_error=True,
        )
    except Exception as e:
        print(f"\n[ERROR] Failed to start WebUI: {e}")
        print("\nPossible fixes:")
        print("  1. Close any proxy/VPN software and try again")
        print("  2. Try a different port:  run.bat --port 8080")
        print("  3. Disable Windows firewall temporarily")
        print("  4. Check: netsh winhttp show proxy")
        print("     If a proxy is set, clear it: netsh winhttp reset proxy")
        print()
        input("Press Enter to exit...")
        sys.exit(1)


if __name__ == "__main__":
    main()
