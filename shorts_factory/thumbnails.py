"""Thumbnail generator: sharp peak-frame poster (fast) or optional SDXL-Turbo cover on GPU 1."""

from __future__ import annotations

import gc
import textwrap
from pathlib import Path
from typing import Callable, List, Optional

from .config import FactoryConfig
from .viral_brain import ViralClip


def _load_bold_font(size: int):
    from PIL import ImageFont  # type: ignore

    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _overlay_title_card(image, title: str, badge: str = ""):
    """Draw a high-contrast Shorts/Reels cover gradient and bold title overlay."""
    from PIL import ImageDraw  # type: ignore

    w, h = image.size
    rgba = image.convert("RGBA")
    overlay = rgba.copy()
    draw_ov = ImageDraw.Draw(overlay)

    # Dark vignette at bottom for crisp typography readability
    band_top = int(h * 0.56)
    for y in range(band_top, h):
        ratio = (y - band_top) / max(1, h - band_top)
        alpha = int(215 * (ratio ** 1.35))
        draw_ov.line([(0, y), (w, y)], fill=(8, 10, 14, alpha))
    rgba = overlay

    draw = ImageDraw.Draw(rgba)
    if badge:
        badge_font = _load_bold_font(int(w * 0.042))
        bw_pad, bh_pad = 26, 12
        bbox = draw.textbbox((0, 0), badge, font=badge_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bx, by = 60, 72
        draw.rounded_rectangle(
            [bx, by, bx + tw + bw_pad * 2, by + th + bh_pad * 2],
            radius=18,
            fill=(255, 214, 0, 245),
        )
        draw.text((bx + bw_pad, by + bh_pad - 2), badge, font=badge_font, fill=(10, 10, 10, 255))

    title_font = _load_bold_font(int(w * 0.078))
    wrapped = textwrap.wrap(title.upper(), width=18)[:3]
    y_cursor = int(h * 0.68)
    for line in wrapped:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        lw = bbox[2] - bbox[0]
        lh = bbox[3] - bbox[1]
        x = (w - lw) // 2
        # Thick black stroke for punch
        draw.text(
            (x, y_cursor),
            line,
            font=title_font,
            fill=(255, 255, 255, 255),
            stroke_width=8,
            stroke_fill=(0, 0, 0, 255),
        )
        y_cursor += lh + 22

    return rgba.convert("RGB")


def create_frame_thumbnail(
    video_path: str,
    clip: ViralClip,
    output_path: str,
    out_w: int = 1080,
    out_h: int = 1920,
) -> str:
    """Grab the sharpest frame in the first 40% of a clip, crop to 9:16, and overlay title."""
    import cv2  # type: ignore
    from PIL import Image  # type: ignore

    cap = cv2.VideoCapture(video_path)
    best_frame = None
    best_sharpness = -1.0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_end = clip.start + min(12.0, clip.duration * 0.5)
        t = clip.start + 0.5
        while t <= sample_end:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, frame = cap.read()
            if ok and frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if sharp > best_sharpness:
                    best_sharpness = sharp
                    best_frame = frame
            t += 1.0
    finally:
        cap.release()

    if best_frame is None:
        img = Image.new("RGB", (out_w, out_h), color=(18, 22, 32))
    else:
        rgb = cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        # Center-crop to target aspect ratio
        target_ratio = out_w / out_h
        cur_w, cur_h = pil.size
        if cur_w / cur_h > target_ratio:
            new_w = int(cur_h * target_ratio)
            x0 = (cur_w - new_w) // 2
            pil = pil.crop((x0, 0, x0 + new_w, cur_h))
        else:
            new_h = int(cur_w / target_ratio)
            y0 = (cur_h - new_h) // 2
            pil = pil.crop((0, y0, cur_w, y0 + new_h))
        img = pil.resize((out_w, out_h), Image.Resampling.LANCZOS)

    badge = f"HOOK SCORE {int(round(clip.final_score))}"
    final_img = _overlay_title_card(img, clip.hook_banner or clip.title, badge=badge)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    final_img.save(output_path, quality=95)
    return output_path


def generate_sdxl_thumbnails(
    clips: List[ViralClip],
    output_dir: str,
    config: FactoryConfig,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[str]:
    """Generate bespoke vertical cover art with SDXL-Turbo on GPU 1 (after LLM VRAM is freed)."""
    import torch  # type: ignore
    from diffusers import AutoPipelineForText2Image  # type: ignore

    if progress_cb:
        progress_cb(f"Loading '{config.sdxl_model_id}' on {config.thumb_device} for AI thumbnails...")

    pipe = AutoPipelineForText2Image.from_pretrained(
        config.sdxl_model_id,
        torch_dtype=torch.float16,
        variant="fp16",
    ).to(config.thumb_device)

    out_paths: List[str] = []
    try:
        for clip in clips:
            out_path = str(Path(output_dir) / f"clip_{clip.rank:02d}_thumb.png")
            prompt = (
                f"dramatic podcast studio cover art representing '{clip.title}', "
                "cinematic rim lighting, bold moody contrast, editorial photography, "
                "no text, no watermark, ultra sharp"
            )
            img = pipe(
                prompt=prompt,
                width=576,
                height=1024,
                num_inference_steps=2,
                guidance_scale=0.0,
            ).images[0]
            img = img.resize((config.output_width, config.output_height))
            final_img = _overlay_title_card(
                img,
                clip.hook_banner or clip.title,
                badge=f"HOOK {int(round(clip.final_score))}",
            )
            final_img.save(out_path)
            out_paths.append(out_path)
            if progress_cb:
                progress_cb(f"Generated AI thumbnail for clip #{clip.rank}")
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_paths
