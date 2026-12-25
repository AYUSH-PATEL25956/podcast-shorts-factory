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


def _ytdlp_supports_flag(flag: str) -> bool:
    """Check whether the installed yt-dlp CLI supports a given option flag."""
    try:
        res = subprocess.run(["yt-dlp", "--help"], capture_output=True, text=True, check=False, timeout=10)
        return flag in (res.stdout + res.stderr)
    except Exception:
        return False


def build_ytdlp_strategies(max_height: int = 1080) -> List[Tuple[str, str, List[str]]]:
    """Return ordered (label, format_selector, extra_args) strategies for 2026 yt-dlp YouTube resilience.

    Avoids hard-coding `tv` (triggers false DRM errors) and `ios` (missing formats).
    Lets yt-dlp pick automatically first, then tries known non-DRM fallbacks.
    """
    flex_fmt = (
        f"bv*[height<={max_height}]+ba/b[height<={max_height}]/bv*+ba/b"
    )
    return [
        # 1. Let latest yt-dlp pick its own best player clients (recommended by yt-dlp)
        ("auto-default", flex_fmt, []),
        # 2. web_embedded works on most embeddable podcasts and often avoids 403
        ("web_embedded", flex_fmt, ["--extractor-args", "youtube:player_client=web_embedded"]),
        # 3. web_creator works broadly even when web/android_vr hit 403 (may fall back to 360p)
        ("web_creator", flex_fmt, ["--extractor-args", "youtube:player_client=web_creator"]),
        # 4. android_vr without tv/ios
        ("android_vr", flex_fmt, ["--extractor-args", "youtube:player_client=android_vr"]),
    ]


def validate_source_url(url: str) -> None:
    """Reject YouTube search/channel/playlist pages immediately with a helpful error."""
    from urllib.parse import parse_qs, urlparse

    parsed = urlparse(url.strip())
    host = (parsed.netloc or "").lower().removeprefix("www.").removeprefix("m.")
    path = (parsed.path or "").rstrip("/").lower()
    qs = parse_qs(parsed.query)

    if host in {"youtube.com", "music.youtube.com"}:
        if path == "/results" or "search_query" in qs:
            raise ValueError(
                "That is a YouTube search results page, not a video link. "
                "Open a specific video and paste its URL "
                "(e.g. https://www.youtube.com/watch?v=VIDEO_ID or https://youtu.be/VIDEO_ID)."
            )
        if path == "/playlist" and "v" not in qs:
            raise ValueError(
                "Playlist URLs are not supported yet. Open one video from the playlist "
                "and paste its watch?v=... link instead."
            )
        if path in {"", "/feed/subscriptions", "/feed/trending"} or path.startswith(("/@", "/channel/", "/c/", "/user/")):
            raise ValueError(
                "That looks like a YouTube channel or homepage URL, not a video link. "
                "Paste a direct video link (https://www.youtube.com/watch?v=VIDEO_ID or https://youtu.be/VIDEO_ID)."
            )


def download_video(
    url: str,
    work_dir: str,
    cookies_path: Optional[str] = None,
    max_height: int = 1080,
) -> Tuple[str, str]:
    """Download video via yt-dlp as MP4 (up to 1080p) with multi-client 403 fallback."""
    validate_source_url(url)
    if not shutil.which("yt-dlp"):
        raise RuntimeError("yt-dlp is not installed. Run: pip install -q -U 'yt-dlp[default]'")

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(out_dir / "source.%(ext)s")

    has_js_flag = _ytdlp_supports_flag("--js-runtimes")
    has_remote_flag = _ytdlp_supports_flag("--remote-components")
    js_runtime = (
        "deno" if shutil.which("deno")
        else ("node" if shutil.which("node") else ("quickjs" if shutil.which("qjs") else None))
    )

    base_args = [
        "yt-dlp",
        "--no-playlist",
        "--force-ipv4",
        "--geo-bypass",
        "--retries", "5",
        "--fragment-retries", "5",
        "--merge-output-format", "mp4",
        "--print-json",
        "--no-warnings",
        "-o", out_tmpl,
    ]
    if has_js_flag and js_runtime:
        base_args.extend(["--js-runtimes", js_runtime])
    if has_remote_flag:
        base_args.extend(["--remote-components", "ejs:github"])
    if cookies_path and Path(cookies_path).exists():
        base_args.extend(["--cookies", cookies_path])

    is_youtube = "youtube.com" in url.lower() or "youtu.be" in url.lower()
    strategies = build_ytdlp_strategies(max_height=max_height) if is_youtube else [
        ("generic", f"bv*[height<={max_height}]+ba/b", [])
    ]

    proc = None
    attempt_errors: List[str] = []
    for label, fmt, extra_args in strategies:
        # Remove leftover partial fragments from any failed prior attempt
        for stale in out_dir.glob("source.*"):
            if stale.suffix.lower() in {".part", ".ytdl", ".temp"}:
                stale.unlink(missing_ok=True)

        cmd = [*base_args, "-f", fmt, *extra_args, url]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            break
        err_tail = (proc.stderr or proc.stdout).strip().splitlines()
        short_err = err_tail[-1] if err_tail else f"exit code {proc.returncode}"
        attempt_errors.append(f"[{label}] {short_err}")

    if proc is None or proc.returncode != 0:
        details = "\n".join(attempt_errors)
        raise RuntimeError(
            "YouTube blocked all yt-dlp download strategies (HTTP 403 / cloud IP check).\n"
            "Fix: 1) Update yt-dlp (`pip install -U yt-dlp`), "
            "2) Upload a fresh `cookies.txt` exported from your browser, OR "
            "3) Download the `.mp4` locally and upload it in Gradio.\n"
            f"Attempts:\n{details}"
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
