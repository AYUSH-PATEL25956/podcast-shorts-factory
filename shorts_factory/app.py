"""Interactive Gradio web UI for Kaggle Dual-T4 Podcast-to-Viral-Shorts Factory."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from .config import CAPTION_PRESETS, FactoryConfig
from .pipeline import run_factory


def build_ui(default_work_dir: str = "/kaggle/working/shorts_work", default_out_dir: str = "/kaggle/working/shorts_out"):
    import gradio as gr  # type: ignore

    def _run_job(
        youtube_url: str,
        uploaded_video,
        language: str,
        num_clips: int,
        min_sec: int,
        max_sec: int,
        layout_mode: str,
        caption_preset: str,
        transliterate_mode: str,
        show_hook: bool,
        enable_sdxl: bool,
        llm_model_id: str,
        whisper_model: str,
        cookies_file,
    ):
        source = (youtube_url or "").strip()
        if not source and uploaded_video:
            source = uploaded_video if isinstance(uploaded_video, str) else getattr(uploaded_video, "name", "")
        if not source:
            raise gr.Error("Paste a YouTube URL or upload a podcast video first.")

        gpu_count = 0
        try:
            import torch  # type: ignore
            gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception:
            gpu_count = 0
        second_dev = "cuda:1" if gpu_count > 1 else ("cuda:0" if gpu_count == 1 else "cpu")
        first_dev = "cuda:0" if gpu_count >= 1 else "cpu"

        run_id = str(int(time.time()))
        cfg = FactoryConfig(
            work_dir=str(Path(default_work_dir) / run_id),
            output_dir=str(Path(default_out_dir) / run_id),
            asr_device=first_dev,
            llm_device=second_dev,
            thumb_device=second_dev,
            cookies_path=cookies_file if isinstance(cookies_file, str) else (getattr(cookies_file, "name", None) if cookies_file else None),
            whisper_model=whisper_model,
            llm_model_id=llm_model_id,
            language=None if language == "auto" else language,
            num_clips=int(num_clips),
            min_clip_sec=float(min_sec),
            max_clip_sec=float(max_sec),
            layout_mode=layout_mode,
            caption_preset=caption_preset,
            transliterate_mode=transliterate_mode,
            show_hook_banner=bool(show_hook),
            enable_sdxl_thumbnails=bool(enable_sdxl),
        )

        logs = []
        def _log(msg: str):
            logs.append(msg)
            print(msg, flush=True)

        try:
            manifest = run_factory(source, config=cfg, progress_cb=_log)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        clips = manifest["clips"]

        rows = [
            [
                c["rank"],
                f"{c['start']:.1f}s – {c['end']:.1f}s",
                round(c["final_score"], 1),
                c["title"],
                " ".join(c["hashtags"]),
                c["reason"],
            ]
            for c in clips
        ]
        top_video = clips[0]["video_path"] if clips else None
        gallery = [(c["thumbnail_path"], f"#{c['rank']} — {c['title']} ({c['final_score']:.0f}/100)") for c in clips if Path(c["thumbnail_path"]).exists()]
        clip_files = [c["video_path"] for c in clips]
        summary = (
            f"**Done in {manifest['elapsed_sec']}s** · "
            f"Language: `{manifest['detected_language']}` · "
            f"Encoder: `{manifest['encoder']}` · "
            f"Clips: **{len(clips)}**"
        )
        return (
            summary,
            rows,
            top_video,
            gallery,
            manifest["zip_path"],
            clip_files,
            "\n".join(logs),
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )

    with gr.Blocks(title="Podcast-to-Viral-Shorts Factory (Dual-T4)") as demo:
        gr.Markdown(
            "# 🎬 Podcast-to-Viral-Shorts Factory\n"
            "**Kaggle Dual-T4 Engine:** Whisper (`cuda:0`) + Qwen2.5-14B 4-bit (`cuda:1`) "
            "+ Active-Speaker 9:16 Framing + Animated Word-by-Word Captions."
        )

        with gr.Row():
            with gr.Column(scale=1):
                youtube_url = gr.Textbox(
                    label="YouTube / Video URL",
                    placeholder="https://www.youtube.com/watch?v=...",
                )
                uploaded_video = gr.File(
                    label="Or Upload Local Podcast Video (.mp4/.mkv/.mov)",
                    file_types=["video"],
                )
                cookies_file = gr.File(
                    label="Optional YouTube cookies.txt (if Kaggle IP is blocked)",
                    file_types=[".txt"],
                )
                with gr.Row():
                    language = gr.Dropdown(
                        ["auto", "en", "hi", "es", "fr", "de", "pt", "ja"],
                        value="auto",
                        label="Language",
                    )
                    num_clips = gr.Slider(1, 10, value=5, step=1, label="Number of Shorts")
                with gr.Row():
                    min_sec = gr.Slider(15, 50, value=28, step=1, label="Min Seconds")
                    max_sec = gr.Slider(30, 90, value=60, step=1, label="Max Seconds")
                with gr.Row():
                    layout_mode = gr.Dropdown(
                        ["auto", "track", "blur"],
                        value="auto",
                        label="9:16 Framing Mode",
                    )
                    caption_preset = gr.Dropdown(
                        list(CAPTION_PRESETS.keys()),
                        value="hormozi",
                        label="Caption Style",
                    )
                    transliterate_mode = gr.Dropdown(
                        ["auto", "hinglish", "off"],
                        value="auto",
                        label="Script / Hinglish",
                    )
                with gr.Row():
                    show_hook = gr.Checkbox(value=True, label="Top Hook Banner (first 3s)")
                    enable_sdxl = gr.Checkbox(value=False, label="AI Covers (SDXL-Turbo on GPU 1)")
                with gr.Accordion("Advanced Models (Dual-T4 Settings)", open=False):
                    whisper_model = gr.Dropdown(
                        ["large-v3-turbo", "large-v3", "medium", "small"],
                        value="large-v3-turbo",
                        label="Whisper Model (GPU 0)",
                    )
                    llm_model_id = gr.Dropdown(
                        [
                            "Qwen/Qwen2.5-14B-Instruct",
                            "Qwen/Qwen2.5-7B-Instruct",
                            "Qwen/Qwen2.5-3B-Instruct",
                        ],
                        value="Qwen/Qwen2.5-14B-Instruct",
                        label="Viral Brain LLM (GPU 1, 4-bit)",
                    )
                run_btn = gr.Button("🚀 Generate Viral Shorts", variant="primary", size="lg")

            with gr.Column(scale=1):
                status_md = gr.Markdown("Ready. Paste a podcast link or upload a video.")
                preview_video = gr.Video(label="Top Clip Preview (#1)")
                zip_out = gr.File(label="Download All Shorts (shorts_bundle.zip)")
                clip_files_out = gr.File(label="Individual Clip MP4s", file_count="multiple")

        results_table = gr.Dataframe(
            headers=["Rank", "Window", "Score", "Title", "Hashtags", "Why It Pops"],
            label="Selected Viral Clips",
            interactive=False,
        )
        thumb_gallery = gr.Gallery(label="Generated Cover Thumbnails", columns=5, object_fit="contain")
        with gr.Accordion("Logs & Manifest JSON", open=False):
            logs_box = gr.Textbox(label="Pipeline Log", lines=10)
            manifest_box = gr.Code(label="manifest.json", language="json")

        run_btn.click(
            fn=_run_job,
            inputs=[
                youtube_url,
                uploaded_video,
                language,
                num_clips,
                min_sec,
                max_sec,
                layout_mode,
                caption_preset,
                transliterate_mode,
                show_hook,
                enable_sdxl,
                llm_model_id,
                whisper_model,
                cookies_file,
            ],
            outputs=[
                status_md,
                results_table,
                preview_video,
                thumb_gallery,
                zip_out,
                clip_files_out,
                logs_box,
                manifest_box,
            ],
        )
    return demo


def launch_app(share: bool = True, server_port: Optional[int] = None) -> None:
    """Launch the Gradio web app (use share=True on Kaggle)."""
    import inspect
    import gradio as gr  # type: ignore

    # Close any previously running Gradio server inside the same notebook kernel
    try:
        gr.close_all()
    except Exception:
        pass

    demo = build_ui()
    launch_kwargs = {
        "share": share,
        "server_name": "0.0.0.0",
        "server_port": server_port,  # None = auto-pick next free port (no 7860 conflict)
        "debug": False,
    }
    if "theme" in inspect.signature(demo.launch).parameters:
        launch_kwargs["theme"] = gr.themes.Soft()
    demo.queue().launch(**launch_kwargs)
