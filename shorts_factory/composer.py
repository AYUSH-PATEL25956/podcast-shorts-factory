"""FFmpeg composer: dynamic 9:16 crop, dual-speaker split, ASS burn-in, loudnorm, and zip export."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .config import FactoryConfig
from .tracker import CropDecision


def detect_video_encoder(prefer_nvenc: bool = True, gpu_index: int = 0) -> Tuple[str, List[str]]:
    """Probe whether FFmpeg supports h264_nvenc; seamlessly fall back to libx264."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed on PATH.")

    if prefer_nvenc:
        probe_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
            "-frames:v", "1",
            "-c:v", "h264_nvenc",
            "-gpu", str(gpu_index),
            "-f", "null", "-",
        ]
        res = subprocess.run(probe_cmd, capture_output=True, check=False)
        if res.returncode == 0:
            return "h264_nvenc", ["-c:v", "h264_nvenc", "-gpu", str(gpu_index), "-preset", "p4", "-cq", "22"]

    return "libx264", ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]


def _crop_window_x(src_w: int, crop_w: int, center_x_norm: float) -> int:
    cx = center_x_norm * src_w
    x0 = int(round(cx - crop_w / 2.0))
    return max(0, min(src_w - crop_w, x0))


def _compose_frame(frame, decision: CropDecision, out_w: int, out_h: int):
    """Turn one BGR landscape frame into an (out_h, out_w, 3) vertical BGR frame."""
    import cv2  # type: ignore

    sh, sw = frame.shape[:2]

    if decision.mode == "blur":
        # Blurred vertical background + crisp full-width foreground video
        bg_scale = max(out_w / sw, out_h / sh)
        bw, bh = int(round(sw * bg_scale)), int(round(sh * bg_scale))
        bg = cv2.resize(frame, (bw, bh), interpolation=cv2.INTER_LINEAR)
        x0 = (bw - out_w) // 2
        y0 = (bh - out_h) // 2
        bg = bg[y0:y0 + out_h, x0:x0 + out_w]
        bg = cv2.GaussianBlur(bg, (51, 51), 0)
        bg = cv2.convertScaleAbs(bg, alpha=0.68, beta=0)

        fg_h = int(round(sh * (out_w / sw)))
        fg = cv2.resize(frame, (out_w, fg_h), interpolation=cv2.INTER_AREA)
        fy = max(0, (out_h - fg_h) // 2)
        bg[fy:fy + fg_h, 0:out_w] = fg
        return bg

    if decision.mode == "dual":
        # Stacked top/bottom layout for two seated podcast speakers
        half_h = out_h // 2
        panel_ratio = out_w / half_h
        crop_w = min(sw, int(round(sh * panel_ratio)))
        x_top = _crop_window_x(sw, crop_w, decision.left_x)
        x_bot = _crop_window_x(sw, crop_w, decision.right_x)
        top = cv2.resize(frame[:, x_top:x_top + crop_w], (out_w, half_h), interpolation=cv2.INTER_AREA)
        bot = cv2.resize(frame[:, x_bot:x_bot + crop_w], (out_w, out_h - half_h), interpolation=cv2.INTER_AREA)
        stacked = cv2.vconcat([top, bot])
        # Subtle divider bar between speakers
        cv2.line(stacked, (0, half_h), (out_w, half_h), (20, 20, 20), 6)
        return stacked

    # Default: active-speaker single 9:16 crop
    target_ratio = out_w / out_h
    if sw / sh >= target_ratio:
        crop_h = sh
        crop_w = max(2, int(round(sh * target_ratio)))
        x0 = _crop_window_x(sw, crop_w, decision.center_x)
        cropped = frame[:, x0:x0 + crop_w]
    else:
        crop_w = sw
        crop_h = max(2, int(round(sw / target_ratio)))
        y0 = max(0, (sh - crop_h) // 2)
        cropped = frame[y0:y0 + crop_h, :]
    return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)


def render_vertical_clip(
    video_path: str,
    start_sec: float,
    end_sec: float,
    decisions: Sequence[CropDecision],
    ass_path: str,
    output_path: str,
    config: FactoryConfig,
    encoder_override: Optional[Tuple[str, List[str]]] = None,
) -> str:
    """Pipe dynamically framed BGR24 frames into FFmpeg with loudnorm audio + burned ASS subtitles."""
    import cv2  # type: ignore

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    ass_file = Path(ass_path).resolve()

    if encoder_override is None:
        gpu_idx = 0
        if ":" in config.asr_device:
            try:
                gpu_idx = int(config.asr_device.split(":", 1)[1])
            except ValueError:
                gpu_idx = 0
        enc_name, enc_args = detect_video_encoder(config.use_nvenc_if_available, gpu_index=gpu_idx)
    else:
        enc_name, enc_args = encoder_override

    # Copy/reference ASS by bare filename via cwd so FFmpeg filter parser never trips on colons/spaces
    if ass_file.parent != out_file.parent:
        local_ass = out_file.parent / ass_file.name
        shutil.copy2(ass_file, local_ass)
    else:
        local_ass = ass_file

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or float(config.output_fps)
    out_w, out_h = config.output_width, config.output_height
    duration = max(0.5, end_sec - start_sec)

    # Adjust CRF flag if caller chose libx264
    if enc_name == "libx264":
        enc_args = ["-c:v", "libx264", "-preset", "fast", "-crf", str(config.video_crf)]

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        # Raw video piped from OpenCV
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{src_fps:.4f}",
        "-i", "-",
        # Synchronized audio slice from original source
        "-ss", f"{start_sec:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(Path(video_path).resolve()),
        "-map", "0:v:0",
        "-map", "1:a:0?",
        # Burn animated word-by-word ASS subtitles
        "-vf", f"ass={local_ass.name}",
        # Normalize loudness for Shorts/Reels/TikTok (-14 LUFS)
        "-af", f"loudnorm=I={config.target_lufs}:TP=-1.5:LRA=11",
        *enc_args,
        "-pix_fmt", "yuv420p",
        "-r", str(config.output_fps),
        "-c:a", "aac",
        "-b:a", config.audio_bitrate,
        "-movflags", "+faststart",
        "-shortest",
        out_file.name,
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(out_file.parent))
    start_frame = int(round(start_sec * src_fps))
    total_frames = max(1, int(round(duration * src_fps)))

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        assert proc.stdin is not None
        last_dec = CropDecision(mode="single", center_x=0.5)
        for i in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                break
            dec = decisions[i] if i < len(decisions) else (decisions[-1] if decisions else last_dec)
            last_dec = dec
            composed = _compose_frame(frame, dec, out_w, out_h)
            try:
                proc.stdin.write(composed.tobytes())
            except BrokenPipeError:
                break
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg render failed (encoder={enc_name}, code={ret}):\n{stderr[-1500:]}")
    finally:
        cap.release()

    return str(out_file)


def bundle_outputs_zip(output_dir: str, zip_name: str = "shorts_bundle.zip") -> str:
    """Zip all rendered clips, thumbnails, metadata JSONs, and manifest for 1-click download."""
    out = Path(output_dir)
    zip_path = out / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.iterdir()):
            if p.name == zip_name or not p.is_file():
                continue
            if p.suffix.lower() in {".mp4", ".png", ".jpg", ".json", ".ass"}:
                zf.write(p, arcname=p.name)
    return str(zip_path)
