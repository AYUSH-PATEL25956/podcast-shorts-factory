# Podcast-to-Viral-Shorts Factory (Kaggle Dual-T4)

Turn long-form podcasts, interviews, lectures, or YouTube videos into ready-to-post **9:16 vertical Shorts / Reels / TikToks** using **both Kaggle T4 GPUs (2 × 16 GB = 32 GB VRAM)**.

## Dual-GPU Architecture

```
Input (YouTube URL or Local Video / Podcast)
                │
                ▼
     [FFmpeg Ingest + Audio Energy Curve]
                │
       ┌────────┴────────┐
       ▼                 ▼
  GPU 0 (cuda:0)    GPU 1 (cuda:1)
  • Faster-Whisper  • Qwen2.5-14B-Instruct
    large-v3-turbo    (4-bit NF4, FP16 compute)
    (word timestamps) Scores hooks, picks top clips,
  • NVENC encoding    writes titles, hook banners,
    (auto-fallback    captions, hashtags & power words
    to libx264)     • Optional SDXL-Turbo thumbnails
       │                 │
       └────────┬────────┘
                ▼
 [Smart 9:16 Framing + Animated ASS Captions]
  • Active-speaker face tracking (MediaPipe + OpenCV fallback)
  • Instant reset on camera cuts + blurred dual-speaker split layout
  • Word-by-word karaoke pop subtitles (Hormozi / Neon / Minimal)
  • Top hook banner (first 3s) + -14 LUFS audio normalization
                │
                ▼
   output/
   ├── clip_01.mp4          (1080×1920 vertical video)
   ├── clip_01_thumb.png    (cover thumbnail)
   ├── clip_01_meta.json    (title, hook, score, caption, hashtags)
   ├── manifest.json        (full run summary)
   └── shorts_bundle.zip    (one-click download)
```

## Quick Start on Kaggle (5 minutes)

1. Create a new Kaggle Notebook.
2. In the right sidebar (**Session options**):
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On`
3. Upload [`notebooks/kaggle_dual_t4_shorts_factory.ipynb`](notebooks/kaggle_dual_t4_shorts_factory.ipynb) — or upload this entire folder as a private Kaggle Dataset (or clone from GitHub) and open the notebook.
4. Or pull directly from GitHub inside any Kaggle cell:
   ```bash
   !git clone https://github.com/AYUSH-PATEL25956/podcast-shorts-factory.git
   %cd podcast-shorts-factory
   ```
5. Run the cells in order:
   - Cell 1 verifies both T4 GPUs (`cuda:0` and `cuda:1`).
   - Cell 2 installs Kaggle-safe dependencies + FFmpeg + Noto/DejaVu fonts.
   - Cell 3–4 loads the pipeline and runs either **CLI/Batch mode** or launches the **interactive Gradio UI (`share=True`)** so you can paste links, tweak styles, preview, and download Shorts straight from your browser or phone.

## Features

- **Real Dual-GPU Assignment:** Whisper on `cuda:0`, Qwen2.5-14B-Instruct (4-bit) on `cuda:1`, optional SDXL-Turbo on `cuda:1` after LLM offload.
- **T4-Safe Math:** Strict `float16` / `INT4` everywhere (never slow emulated `bf16`).
- **Energy + Semantics Hook Scoring:** Combines Whisper transcript meaning with vocal energy peaks (`RMS` loudness curve) so clips catch *excited*, punchy moments—not monotone rambles.
- **Sentence-Boundary Snapping:** Clips never cut off mid-word or mid-sentence.
- **Smart Podcast Layouts:**
  - `auto`: Single-speaker active tracking; switches to stacked dual-speaker / blurred background when two faces sit far apart.
  - `track`: Smoothly follows the active speaker with exponential moving average smoothing and camera-cut snap resets.
  - `blur`: Full 16:9 video centered over a heavily blurred 9:16 vertical background.
- **Animated Word-by-Word Captions (`.ass`):** 6 presets (`hormozi`, `neon`, `fire`, `clean`, `hindi`, `hinglish`) with custom highlight color, power-word coloring, and support for English, Hindi/Devanagari, and **Roman Hinglish transliteration**.
- **Built-in Hinglish Mode:** Set `caption_preset="hinglish"` (or `transliterate_mode="hinglish"`) to convert Devanagari captions into natural Roman Hinglish word-by-word while keeping Whisper timestamps 100% locked and English words untouched — and Qwen2.5 writes titles, hooks, captions, and power words in Hinglish too.
- **Robust Fallbacks:** Auto-detects `h264_nvenc` vs `libx264`, MediaPipe vs OpenCV Haar face detection, and handles YouTube bot checks via optional `cookies.txt` or direct file upload.

## Local Development / Unit Tests

You can test all pure-Python logic (hook JSON parsing, sentence snapping, energy window scoring, crop trajectory smoothing, ASS subtitle generation, and notebook validity) without a GPU:

```bash
python3 -m unittest discover -s tests -v
```
