"""Video ingestion (YouTube URL or local file), metadata probe, and RMS audio energy."""

from __future__ import annotations

import array
import json
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class VideoInfo:
    path: str
    title: str
    duration: float
    width: int
    height: int
    fps: float
    source_url: Optional[str] = None


def is_url(source: str) -> bool:
    s = source.strip().lower()
    return s.startswith("http://") or s.startswith("https://")


def download_video(
    url: str,
    work_dir: str,
    cookies_path: Optional[str] = None,
    max_height: int = 1080,
) -> Tuple[str, str]:
    """Download video via yt-dlp as MP4 (up to 1080p) and return (video_path, title)."""
    if not shutil.which("yt-dlp"):
        raise RuntimeError("yt-dlp is not installed. Run: pip install -q yt-dlp")

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(out_dir / "source.%(ext)s")

    fmt = f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/best[height<={max_height}][ext=mp4]/best"
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f", fmt,
        "--merge-output-format", "mp4",
        "--print-json",
        "--no-warnings",
        "-o", out_tmpl,
    ]
    if cookies_path and Path(cookies_path).exists():
        cmd.extend(["--cookies", cookies_path])
    cmd.append(url)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            "yt-dlp download failed. If YouTube blocked the cloud IP, pass a cookies.txt "
            f"path or upload the video file directly.\nDetails:\n{proc.stderr.strip()[-1200:]}"
        )

    title = "Untitled Podcast"
    video_path: Optional[Path] = None
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            meta = json.loads(line)
            title = meta.get("title") or title
            candidate = meta.get("_filename") or meta.get("filename")
            if candidate and Path(candidate).exists():
                video_path = Path(candidate)
            break
        except json.JSONDecodeError:
            continue

    if video_path is None:
        mp4s = sorted(out_dir.glob("source.*"), key=lambda p: p.stat().st_mtime, reverse=True)
        mp4s = [p for p in mp4s if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
        if not mp4s:
            raise FileNotFoundError(f"Download succeeded but no video file found in {out_dir}")
        video_path = mp4s[0]

    return str(video_path), title


def probe_video(video_path: str, title: Optional[str] = None, source_url: Optional[str] = None) -> VideoInfo:
    """Inspect video metadata using ffprobe."""
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe is not installed. Install ffmpeg first.")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)

    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"No video stream found in {video_path}")

    width = int(vstream.get("width", 1920))
    height = int(vstream.get("height", 1080))
    duration = float(data.get("format", {}).get("duration") or vstream.get("duration") or 0.0)

    fps_raw = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "30/1"
    try:
        num, den = fps_raw.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 30.0
    except Exception:
        fps = 30.0

    # Account for display rotation metadata on phone-recorded videos
    rotation = 0
    tags = vstream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(tags["rotate"])
        except ValueError:
            rotation = 0
    for side in vstream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                rotation = int(side["rotation"])
            except (ValueError, TypeError):
                pass
    if abs(rotation) in (90, 270):
        width, height = height, width

    return VideoInfo(
        path=str(video_path),
        title=title or Path(video_path).stem,
        duration=duration,
        width=width,
        height=height,
        fps=max(1.0, fps),
        source_url=source_url,
    )


def ingest_source(
    source: str,
    work_dir: str,
    cookies_path: Optional[str] = None,
) -> VideoInfo:
    """Resolve either a YouTube URL or a local file into a VideoInfo."""
    if is_url(source):
        vpath, title = download_video(source.strip(), work_dir, cookies_path=cookies_path)
        return probe_video(vpath, title=title, source_url=source.strip())
    return probe_video(source.strip())


def extract_audio_wav(video_path: str, wav_path: str, sample_rate: int = 16000) -> str:
    """Extract 16 kHz mono PCM WAV for Whisper + RMS energy analysis."""
    Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        wav_path,
    ]
    subprocess.run(cmd, check=True)
    return wav_path


def compute_rms_energy_from_wav(wav_path: str, bin_sec: float = 0.5) -> List[float]:
    """Compute normalized [0, 1] RMS energy per time bin using Python stdlib only."""
    energies: List[float] = []
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")

        frames_per_bin = max(1, int(sr * bin_sec))
        while True:
            raw = wf.readframes(frames_per_bin)
            if not raw:
                break
            samples = array.array("h")
            samples.frombytes(raw)
            if n_channels > 1:
                samples = samples[::n_channels]
            if not samples:
                continue
            mean_sq = sum(s * s for s in samples) / len(samples)
            rms = math.sqrt(mean_sq) / 32768.0
            energies.append(rms)

    if not energies:
        return []

    # Normalize robustly against the 95th percentile so one mic bump doesn't squash everything
    sorted_e = sorted(energies)
    p95 = sorted_e[min(len(sorted_e) - 1, int(len(sorted_e) * 0.95))]
    scale = p95 if p95 > 1e-6 else max(energies)
    if scale <= 1e-6:
        return [0.0 for _ in energies]
    return [min(1.0, e / scale) for e in energies]


def window_energy_score(
    energies: List[float],
    start_sec: float,
    end_sec: float,
    bin_sec: float = 0.5,
) -> float:
    """Return 0-100 vocal energy score combining average intensity and peak punch."""
    if not energies or end_sec <= start_sec:
        return 50.0
    i0 = max(0, int(start_sec / bin_sec))
    i1 = min(len(energies), int(math.ceil(end_sec / bin_sec)))
    if i1 <= i0:
        return 50.0
    slice_e = energies[i0:i1]
    mean_e = sum(slice_e) / len(slice_e)
    top_k = max(1, int(len(slice_e) * 0.2))
    peak_e = sum(sorted(slice_e, reverse=True)[:top_k]) / top_k
    blended = 0.45 * mean_e + 0.55 * peak_e
    return round(max(0.0, min(100.0, blended * 100.0)), 1)
