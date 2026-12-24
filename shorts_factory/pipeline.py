"""Dual-GPU end-to-end orchestrator for the Podcast-to-Viral-Shorts Factory."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .composer import bundle_outputs_zip, detect_video_encoder, render_vertical_clip
from .config import FactoryConfig
from .ingest import compute_rms_energy_from_wav, extract_audio_wav, ingest_source
from .subtitles import extract_clip_words, generate_ass_subtitles
from .thumbnails import create_frame_thumbnail, generate_sdxl_thumbnails
from .tracker import analyze_clip_framing
from .transcribe import transcribe_audio
from .viral_brain import ViralClip, find_viral_clips


def _upload_to_hf_if_configured(config: FactoryConfig, output_dir: str, progress_cb: Callable[[str], None]) -> None:
    if not config.hf_repo_id:
        return
    try:
        from huggingface_hub import HfApi  # type: ignore

        progress_cb(f"Backing up outputs to Hugging Face repo '{config.hf_repo_id}'...")
        api = HfApi(token=config.hf_token)
        api.create_repo(repo_id=config.hf_repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=output_dir,
            repo_id=config.hf_repo_id,
            repo_type="dataset",
            path_in_repo=f"runs/{int(time.time())}",
        )
        progress_cb("Hugging Face backup complete.")
    except Exception as exc:
        progress_cb(f"Hugging Face backup skipped ({exc})")


def run_factory(
    source: str,
    config: Optional[FactoryConfig] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    """Run the full Podcast -> Viral Shorts pipeline across GPU 0 and GPU 1."""
    cfg = config or FactoryConfig()
    cfg.ensure_dirs()
    log = progress_cb or (lambda msg: print(f"[ShortsFactory] {msg}", flush=True))

    t0 = time.time()
    work = Path(cfg.work_dir)
    out = Path(cfg.output_dir)

    # 1. Ingest video + audio energy curve
    log(f"Stage 1/5 — Ingesting source: {source}")
    video_info = ingest_source(source, str(work), cookies_path=cfg.cookies_path)
    log(
        f"Loaded '{video_info.title}' ({video_info.duration:.1f}s, "
        f"{video_info.width}x{video_info.height} @ {video_info.fps:.1f}fps)"
    )

    wav_path = str(work / "audio_16k.wav")
    extract_audio_wav(video_info.path, wav_path, sample_rate=16000)
    energies = compute_rms_energy_from_wav(wav_path, bin_sec=0.5)
    log(f"Extracted audio energy curve ({len(energies)} half-second bins).")

    # 2. GPU 0 — Faster-Whisper word-level transcription
    log(f"Stage 2/5 — Transcribing on {cfg.asr_device} with '{cfg.whisper_model}'...")
    transcript_cache = str(work / "transcript.json")
    transcript = transcribe_audio(
        wav_path=wav_path,
        model_name=cfg.whisper_model,
        device=cfg.asr_device,
        compute_type=cfg.whisper_compute_type,
        language=cfg.language,
        cache_path=transcript_cache,
        progress_cb=log,
    )
    log(f"Detected language: {transcript.language} ({len(transcript.segments)} segments).")

    # 3. GPU 1 — Viral clip discovery & copywriting with Qwen2.5-14B (4-bit NF4)
    log(f"Stage 3/5 — Scoring viral hooks on {cfg.llm_device} with '{cfg.llm_model_id}'...")
    clips: List[ViralClip] = find_viral_clips(
        transcript=transcript,
        energies=energies,
        config=cfg,
        bin_sec=0.5,
        progress_cb=log,
    )
    if not clips:
        raise RuntimeError("No usable clips could be identified from the transcript.")
    log(f"Selected {len(clips)} top viral clips!")

    caption_style = cfg.resolve_caption_style(transcript.language)
    use_hinglish = cfg.should_transliterate_hinglish(transcript.language)
    log(
        f"Caption preset: '{caption_style.name}' (font='{caption_style.font_name}', "
        f"hinglish={'on' if use_hinglish else 'off'})."
    )

    # 4. TRUE DUAL-GPU PARALLEL STAGE:
    #    Worker A (GPU 0 encoder + CPU tracking): Render 9:16 clips with active-speaker framing + ASS burn-in
    #    Worker B (GPU 1): Generate SDXL-Turbo AI thumbnails (if enabled) OR sharp poster frames
    gpu_idx = 0
    if ":" in cfg.asr_device:
        try:
            gpu_idx = int(cfg.asr_device.split(":", 1)[1])
        except ValueError:
            gpu_idx = 0
    enc_info = detect_video_encoder(cfg.use_nvenc_if_available, gpu_index=gpu_idx)
    log(f"Stage 4/5 — Rendering {len(clips)} vertical shorts (encoder={enc_info[0]})...")

    def _render_all_clips() -> List[Dict]:
        rendered_meta: List[Dict] = []
        for clip in clips:
            log(f"  → Tracking & rendering clip #{clip.rank}: '{clip.title}' ({clip.start:.1f}s–{clip.end:.1f}s)")
            clip_words = extract_clip_words(transcript.segments, clip.start, clip.end)
            ass_path = str(out / f"clip_{clip.rank:02d}.ass")
            generate_ass_subtitles(
                words=clip_words,
                style=caption_style,
                output_path=ass_path,
                hook_banner=clip.hook_banner if cfg.show_hook_banner else None,
                hook_banner_sec=cfg.hook_banner_sec,
                power_words=clip.power_words,
                play_res_x=cfg.output_width,
                play_res_y=cfg.output_height,
                transliterate_hinglish=use_hinglish,
            )

            decisions = analyze_clip_framing(
                video_path=video_info.path,
                start_sec=clip.start,
                end_sec=clip.end,
                layout_mode=cfg.layout_mode,
                detect_every_n=cfg.detect_every_n_frames,
                ema_alpha=cfg.ema_alpha,
                scene_cut_threshold=cfg.scene_cut_threshold,
                dual_speaker_min_sep=cfg.dual_speaker_min_sep,
            )
            mp4_path = str(out / f"clip_{clip.rank:02d}.mp4")
            render_vertical_clip(
                video_path=video_info.path,
                start_sec=clip.start,
                end_sec=clip.end,
                decisions=decisions,
                ass_path=ass_path,
                output_path=mp4_path,
                config=cfg,
                encoder_override=enc_info,
            )

            thumb_path = str(out / f"clip_{clip.rank:02d}_thumb.png")
            if not cfg.enable_sdxl_thumbnails:
                create_frame_thumbnail(
                    video_path=video_info.path,
                    clip=clip,
                    output_path=thumb_path,
                    out_w=cfg.output_width,
                    out_h=cfg.output_height,
                )

            item_meta = {
                **clip.to_dict(),
                "video_path": mp4_path,
                "ass_path": ass_path,
                "thumbnail_path": thumb_path,
            }
            meta_path = out / f"clip_{clip.rank:02d}_meta.json"
            meta_path.write_text(json.dumps(item_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            rendered_meta.append(item_meta)
        return rendered_meta

    if cfg.enable_sdxl_thumbnails:
        log(f"  → Running SDXL-Turbo cover art generation in parallel on {cfg.thumb_device}!")
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_render = pool.submit(_render_all_clips)
            fut_thumbs = pool.submit(generate_sdxl_thumbnails, clips, str(out), cfg, log)
            clip_items = fut_render.result()
            thumb_paths = fut_thumbs.result()
            for item, tpath in zip(clip_items, thumb_paths):
                item["thumbnail_path"] = tpath
                meta_path = out / f"clip_{item['rank']:02d}_meta.json"
                meta_path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        clip_items = _render_all_clips()

    # 5. Bundle manifest + zip
    log("Stage 5/5 — Writing manifest.json and creating shorts_bundle.zip...")
    elapsed = round(time.time() - t0, 1)
    manifest = {
        "source_title": video_info.title,
        "source_url": video_info.source_url,
        "source_duration_sec": round(video_info.duration, 2),
        "detected_language": transcript.language,
        "encoder": enc_info[0],
        "caption_preset": caption_style.name,
        "hinglish_enabled": use_hinglish,
        "layout_mode": cfg.layout_mode,
        "elapsed_sec": elapsed,
        "clips": clip_items,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    zip_path = bundle_outputs_zip(str(out))
    manifest["zip_path"] = zip_path

    _upload_to_hf_if_configured(cfg, str(out), log)
    log(f"Done! Created {len(clip_items)} viral Shorts in {elapsed:.1f}s -> {zip_path}")
    return manifest
