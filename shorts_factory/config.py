"""Configuration dataclasses, dual-GPU layout, and caption style presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


@dataclass(frozen=True)
class CaptionStyle:
    """Visual styling for word-by-word animated ASS subtitles."""

    name: str
    font_name: str = "DejaVu Sans"
    font_size: int = 86
    primary_color: str = "&H00FFFFFF"     # Unhighlighted word (ASS BGR hex)
    highlight_color: str = "&H0000FFFF"   # Active spoken word (Yellow)
    power_color: str = "&H0038FF70"       # LLM-flagged power/hook word (Lime)
    outline_color: str = "&H00000000"
    back_color: str = "&H80000000"
    outline: int = 6
    shadow: int = 3
    words_per_line: int = 4
    margin_v: int = 360                   # Bottom safe area above Shorts/Reels UI
    uppercase: bool = True
    bold: bool = True
    pop_scale: int = 114                  # Percent scale pop on active word
    hook_bg_color: str = "&HAA101010"
    hook_text_color: str = "&H00FFFFFF"
    hook_font_size: int = 64


# NOTE: ASS colors use &HAABBGGRR (alpha, blue, green, red).
CAPTION_PRESETS: Dict[str, CaptionStyle] = {
    "hormozi": CaptionStyle(
        name="hormozi",
        font_name="DejaVu Sans",
        font_size=88,
        primary_color="&H00FFFFFF",
        highlight_color="&H0000E5FF",  # Punchy yellow-gold
        power_color="&H0048FF58",      # Bright green
        outline=7,
        shadow=4,
        words_per_line=3,
        uppercase=True,
        pop_scale=118,
    ),
    "neon": CaptionStyle(
        name="neon",
        font_name="DejaVu Sans",
        font_size=84,
        primary_color="&H00F8F8F8",
        highlight_color="&H00FFFF00",  # Electric cyan
        power_color="&H00D44BFF",      # Magenta pop
        outline=6,
        shadow=4,
        words_per_line=4,
        uppercase=True,
        pop_scale=114,
    ),
    "fire": CaptionStyle(
        name="fire",
        font_name="DejaVu Sans",
        font_size=88,
        primary_color="&H00FFFFFF",
        highlight_color="&H002684FF",  # Vibrant orange
        power_color="&H003838FF",      # Hot red
        outline=7,
        shadow=4,
        words_per_line=3,
        uppercase=True,
        pop_scale=116,
    ),
    "clean": CaptionStyle(
        name="clean",
        font_name="DejaVu Sans",
        font_size=74,
        primary_color="&H00FFFFFF",
        highlight_color="&H009AE6FF",  # Soft warm yellow
        power_color="&H009AE6FF",
        outline=5,
        shadow=2,
        words_per_line=5,
        uppercase=False,
        pop_scale=106,
    ),
    "hindi": CaptionStyle(
        name="hindi",
        font_name="Noto Sans Devanagari",
        font_size=78,
        primary_color="&H00FFFFFF",
        highlight_color="&H0000E5FF",
        power_color="&H0048FF58",
        outline=6,
        shadow=3,
        words_per_line=4,
        uppercase=False,  # Never uppercase Devanagari
        pop_scale=112,
    ),
    "hinglish": CaptionStyle(
        name="hinglish",
        font_name="DejaVu Sans",
        font_size=86,
        primary_color="&H00FFFFFF",
        highlight_color="&H0000E5FF",  # Yellow-gold pop (classic Indian podcast Reels look)
        power_color="&H0048FF58",      # Bright lime power word
        outline=7,
        shadow=4,
        words_per_line=3,
        uppercase=True,
        pop_scale=116,
    ),
}


@dataclass
class FactoryConfig:
    """End-to-end runtime configuration tuned for Kaggle 2x T4 (32GB total)."""

    # Paths
    work_dir: str = "/kaggle/working/shorts_work"
    output_dir: str = "/kaggle/working/shorts_out"
    cookies_path: Optional[str] = None

    # Dual-GPU assignment
    asr_device: str = "cuda:0"
    llm_device: str = "cuda:1"
    thumb_device: str = "cuda:1"
    use_nvenc_if_available: bool = True

    # Models (T4-safe: FP16 / 4-bit NF4, no BF16)
    whisper_model: str = "large-v3-turbo"
    whisper_compute_type: str = "float16"
    llm_model_id: str = "Qwen/Qwen2.5-14B-Instruct"
    llm_fallback_model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_load_in_4bit: bool = True
    llm_max_new_tokens: int = 1600
    enable_sdxl_thumbnails: bool = False
    sdxl_model_id: str = "stabilityai/sdxl-turbo"

    # Clip selection
    language: Optional[str] = None      # None = auto-detect ("en", "hi", etc.)
    num_clips: int = 5
    min_clip_sec: float = 25.0
    max_clip_sec: float = 65.0
    window_sec: float = 240.0           # Chunk size sent to LLM
    window_overlap_sec: float = 45.0
    energy_weight: float = 0.25         # Blend of RMS loudness into viral score
    min_gap_sec: float = 10.0           # Minimum spacing between selected clips

    # Output video spec (9:16 Reels / Shorts / TikTok)
    output_width: int = 1080
    output_height: int = 1920
    output_fps: int = 30
    video_crf: int = 20
    audio_bitrate: str = "192k"
    target_lufs: float = -14.0
    layout_mode: str = "auto"           # "auto" | "track" | "blur"
    caption_preset: str = "hormozi"
    transliterate_mode: str = "auto"    # "auto" | "hinglish" | "off"
    show_hook_banner: bool = True
    hook_banner_sec: float = 3.2
    font_override: Optional[str] = None

    # Tracking parameters
    detect_every_n_frames: int = 4
    ema_alpha: float = 0.14
    scene_cut_threshold: float = 32.0
    dual_speaker_min_sep: float = 0.34  # Normalized horizontal separation threshold

    # Optional Hugging Face Hub backup
    hf_repo_id: Optional[str] = None
    hf_token: Optional[str] = None

    # Extra metadata passed through to manifest
    extra: Dict[str, str] = field(default_factory=dict)

    def should_transliterate_hinglish(self, detected_language: Optional[str] = None) -> bool:
        """Return True if Devanagari captions/hooks should be transliterated to Roman Hinglish."""
        mode = self.transliterate_mode.lower().strip()
        if mode == "hinglish":
            return True
        if mode == "off":
            return False
        # "auto": enable Hinglish transliteration when the user picked the hinglish preset
        return self.caption_preset.lower().strip() == "hinglish"

    def resolve_caption_style(self, detected_language: Optional[str] = None) -> CaptionStyle:
        """Pick the requested caption style, switching font safely for Devanagari unless Hinglish is enabled."""
        preset_key = self.caption_preset.lower().strip()
        style = CAPTION_PRESETS.get(preset_key, CAPTION_PRESETS["hormozi"])
        if self.font_override:
            return CaptionStyle(**{**style.__dict__, "font_name": self.font_override})
        if (
            (detected_language or "").lower() in {"hi", "mr", "ne", "sa"}
            and preset_key != "hindi"
            and not self.should_transliterate_hinglish(detected_language)
        ):
            return CaptionStyle(
                **{
                    **style.__dict__,
                    "font_name": "Noto Sans Devanagari",
                    "uppercase": False,
                }
            )
        return style

    def ensure_dirs(self) -> None:
        Path(self.work_dir).mkdir(parents=True, exist_ok=True)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
