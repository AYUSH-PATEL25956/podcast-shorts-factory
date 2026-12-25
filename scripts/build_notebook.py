"""Generate a self-contained Kaggle Dual-T4 notebook embedding the shorts_factory package."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "shorts_factory"
OUT_NB = ROOT / "notebooks" / "kaggle_dual_t4_shorts_factory.ipynb"

MODULE_ORDER = [
    "__init__.py",
    "config.py",
    "hinglish.py",
    "ingest.py",
    "transcribe.py",
    "viral_brain.py",
    "tracker.py",
    "subtitles.py",
    "thumbnails.py",
    "composer.py",
    "pipeline.py",
    "app.py",
]


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def _code(code: str) -> dict:
    lines = code.rstrip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def build_notebook() -> Path:
    cells = [
        _md(
            "# 🎬 Podcast-to-Viral-Shorts Factory (Kaggle Dual-T4)\n\n"
            "Turn any long-form podcast, interview, or YouTube video into ready-to-post **9:16 vertical Shorts / Reels / TikToks** using **both T4 GPUs (2 × 16 GB = 32 GB VRAM)**.\n\n"
            "**Before running:**\n"
            "1. Right sidebar → **Accelerator:** `GPU T4 x2`\n"
            "2. Right sidebar → **Internet:** `On`\n"
            "3. Run cells top-to-bottom!"
        ),
        _code(
            "# Cell 1 — Verify Dual T4 GPUs & NVENC availability\n"
            "import subprocess, torch\n"
            "print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())\n"
            "n_gpu = torch.cuda.device_count()\n"
            "print('Visible GPUs:', n_gpu)\n"
            "for i in range(n_gpu):\n"
            "    props = torch.cuda.get_device_properties(i)\n"
            "    print(f'  cuda:{i} -> {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)')\n"
            "if n_gpu < 2:\n"
            "    print('⚠️ Tip: Switch Kaggle Accelerator to \"GPU T4 x2\" for true dual-GPU execution!')\n"
            "print(subprocess.getoutput('nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv'))"
        ),
        _code(
            "# Cell 2 — Install Kaggle-safe dependencies, FFmpeg & Latin/Devanagari bold fonts\n"
            "!apt-get -qq update && apt-get -qq install -y ffmpeg fonts-dejavu-core fonts-noto-core > /dev/null\n"
            "!fc-cache -f > /dev/null\n"
            "!pip install -q --no-input -U 'yt-dlp[default]'\n"
            "!pip install -q --no-input faster-whisper transformers accelerate bitsandbytes gradio pillow opencv-python-headless sentencepiece scipy\n"
            "# Optional: uncomment below if you want SDXL-Turbo AI cover thumbnails on GPU 1\n"
            "# !pip install -q --no-input diffusers safetensors\n"
            "# Optional: MediaPipe active-speaker face detector (falls back to OpenCV Haar automatically if omitted)\n"
            "# !pip install -q --no-input mediapipe\n"
            "print('✅ Environment ready!')"
        ),
        _md(
            "## Write `shorts_factory` Package Into `/kaggle/working/shorts_factory`\n"
            "This cell makes the notebook 100% self-contained — no GitHub clone or dataset upload required."
        ),
    ]

    cells.append(_code("import os\nos.makedirs('/kaggle/working/shorts_factory', exist_ok=True)"))

    for filename in MODULE_ORDER:
        src = (PKG_DIR / filename).read_text(encoding="utf-8")
        cells.append(_code(f"%%writefile /kaggle/working/shorts_factory/{filename}\n{src}"))

    cells.append(
        _code(
            "# Cell 4 — Run Headless Batch Pipeline (Edit URL/Path & Settings)\n"
            "import sys\n"
            "sys.path.insert(0, '/kaggle/working')\n"
            "from shorts_factory.config import FactoryConfig\n"
            "from shorts_factory.pipeline import run_factory\n"
            "\n"
            "# Paste a YouTube URL OR a Kaggle dataset / uploaded video path:\n"
            "VIDEO_SOURCE = 'https://www.youtube.com/watch?v=REPLACE_WITH_PODCAST_URL'\n"
            "\n"
            "cfg = FactoryConfig(\n"
            "    asr_device='cuda:0',\n"
            "    llm_device='cuda:1' if __import__('torch').cuda.device_count() > 1 else 'cuda:0',\n"
            "    thumb_device='cuda:1' if __import__('torch').cuda.device_count() > 1 else 'cuda:0',\n"
            "    whisper_model='large-v3-turbo',          # FP16 on GPU 0 (~3-4 GB VRAM)\n"
            "    llm_model_id='Qwen/Qwen2.5-14B-Instruct', # 4-bit NF4 on GPU 1 (~9.5 GB VRAM)\n"
            "    language=None,                           # None = auto-detect ('en', 'hi', etc.)\n"
            "    num_clips=5,\n"
            "    min_clip_sec=28,\n"
            "    max_clip_sec=60,\n"
            "    layout_mode='auto',                      # 'auto' | 'track' | 'blur'\n"
            "    caption_preset='hormozi',                # 'hormozi' | 'neon' | 'fire' | 'clean' | 'hindi' | 'hinglish'\n"
            "    transliterate_mode='auto',               # 'auto' | 'hinglish' | 'off'\n"
            "    show_hook_banner=True,\n"
            "    enable_sdxl_thumbnails=False,            # Set True after installing diffusers\n"
            "    cookies_path=None,                       # Optional: '/kaggle/input/cookies/cookies.txt'\n"
            ")\n"
            "\n"
            "if 'REPLACE_WITH_PODCAST_URL' not in VIDEO_SOURCE:\n"
            "    manifest = run_factory(VIDEO_SOURCE, config=cfg)\n"
            "    print('\\n🎉 Zip ready for download:', manifest['zip_path'])\n"
            "    for c in manifest['clips']:\n"
            "        print(f\"  #{c['rank']} [{c['final_score']:.1f}] {c['start']:.1f}s-{c['end']:.1f}s | {c['title']}\")\n"
            "else:\n"
            "    print('Set VIDEO_SOURCE above to run batch mode, OR skip straight to Cell 5 to use the Gradio Web UI!')"
        )
    )

    cells.append(
        _code(
            "# Cell 5 — Launch Live Interactive Gradio Web UI (Public Share Link)\n"
            "import sys\n"
            "sys.path.insert(0, '/kaggle/working')\n"
            "from shorts_factory.app import launch_app\n"
            "\n"
            "launch_app(share=True)"
        )
    )

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return OUT_NB


if __name__ == "__main__":
    path = build_notebook()
    print(f"Generated notebook: {path}")
