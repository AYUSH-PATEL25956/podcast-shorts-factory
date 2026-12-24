"""Dynamic word-by-word ASS subtitle generator (Hormozi / Neon / Fire / Clean / Hindi)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set

from .config import CaptionStyle
from .hinglish import transliterate_to_hinglish
from .transcribe import TranscriptSegment, WordTiming


def _ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cc."""
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    cs = int(round((s - int(s)) * 100))
    if cs >= 100:
        cs = 0
        sec += 1
    if sec >= 60:
        sec = 0
        m += 1
    if m >= 60:
        m = 0
        h += 1
    return f"{h}:{m:02d}:{sec:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    """Escape characters that break ASS override tags or newlines."""
    return (
        text.replace("\\", "")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\r", " ")
        .replace("\n", " ")
        .strip()
    )


def _normalize_word(word: str) -> str:
    return re.sub(r"[^\w\u0900-\u097F]+", "", word.lower())


def extract_clip_words(
    segments: Sequence[TranscriptSegment],
    clip_start: float,
    clip_end: float,
) -> List[WordTiming]:
    """Slice transcript words into clip-relative timestamps, synthesizing evenly if missing."""
    words: List[WordTiming] = []
    for seg in segments:
        if seg.end < clip_start or seg.start > clip_end:
            continue
        if seg.words:
            for w in seg.words:
                if w.end <= clip_start or w.start >= clip_end:
                    continue
                rel_s = max(0.0, w.start - clip_start)
                rel_e = min(clip_end - clip_start, w.end - clip_start)
                if rel_e <= rel_s:
                    rel_e = rel_s + 0.08
                words.append(WordTiming(word=w.word, start=round(rel_s, 3), end=round(rel_e, 3), probability=w.probability))
        else:
            tokens = seg.text.split()
            if not tokens:
                continue
            s0 = max(clip_start, seg.start)
            e0 = min(clip_end, seg.end)
            dur = max(0.2, e0 - s0)
            step = dur / len(tokens)
            for idx, tok in enumerate(tokens):
                ws = (s0 - clip_start) + idx * step
                we = ws + step
                words.append(WordTiming(word=tok, start=round(ws, 3), end=round(we, 3)))
    return words


def chunk_words_into_lines(words: Sequence[WordTiming], words_per_line: int = 3, max_pause_sec: float = 0.55) -> List[List[WordTiming]]:
    """Group consecutive words into punchy short-form caption lines."""
    if not words:
        return []
    lines: List[List[WordTiming]] = []
    buf: List[WordTiming] = []
    for w in words:
        if buf:
            pause = w.start - buf[-1].end
            ends_sentence = buf[-1].word.endswith((".", "!", "?", "।"))
            if len(buf) >= max(1, words_per_line) or pause >= max_pause_sec or ends_sentence:
                lines.append(buf)
                buf = []
        buf.append(w)
    if buf:
        lines.append(buf)
    return lines


def _build_header(style: CaptionStyle, play_res_x: int = 1080, play_res_y: int = 1920) -> str:
    bold_flag = -1 if style.bold else 0
    return "\n".join(
        [
            "[Script Info]",
            "Title: Podcast Shorts Factory",
            "ScriptType: v4.00+",
            f"PlayResX: {play_res_x}",
            f"PlayResY: {play_res_y}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 0",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            # Main animated caption style (bottom-center safe zone)
            f"Style: Caption,{style.font_name},{style.font_size},{style.primary_color},{style.highlight_color},"
            f"{style.outline_color},{style.back_color},{bold_flag},0,0,0,100,100,0,0,1,{style.outline},"
            f"{style.shadow},2,70,70,{style.margin_v},1",
            # Top hook banner style (BorderStyle=3 draws a solid rounded box background)
            f"Style: HookBanner,{style.font_name},{style.hook_font_size},{style.hook_text_color},"
            f"{style.highlight_color},{style.hook_bg_color},{style.hook_bg_color},-1,0,0,0,100,100,1,0,3,22,0,"
            f"8,70,70,190,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )


def generate_ass_subtitles(
    words: Sequence[WordTiming],
    style: CaptionStyle,
    output_path: str,
    hook_banner: Optional[str] = None,
    hook_banner_sec: float = 3.2,
    power_words: Optional[Iterable[str]] = None,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    transliterate_hinglish: bool = False,
) -> str:
    """Write a complete animated word-by-word ASS subtitle file."""
    def _prep_text(raw: str) -> str:
        return transliterate_to_hinglish(raw) if transliterate_hinglish else raw

    power_set: Set[str] = set()
    for pw in power_words or []:
        norm_raw = _normalize_word(pw)
        if norm_raw:
            power_set.add(norm_raw)
        if transliterate_hinglish:
            norm_ro = _normalize_word(transliterate_to_hinglish(pw))
            if norm_ro:
                power_set.add(norm_ro)

    lines_out: List[str] = [_build_header(style, play_res_x=play_res_x, play_res_y=play_res_y)]

    # Optional top hook banner during opening seconds
    if hook_banner and hook_banner.strip() and hook_banner_sec > 0.2:
        banner_clean = _prep_text(hook_banner)
        banner_txt = _escape_ass(banner_clean.upper() if style.uppercase else banner_clean)
        lines_out.append(
            f"Dialogue: 2,{_ass_time(0.0)},{_ass_time(hook_banner_sec)},HookBanner,,0,0,0,,"
            f"{{\\fad(120,280)}}{banner_txt}"
        )

    caption_lines = chunk_words_into_lines(words, words_per_line=style.words_per_line)
    pop = max(100, min(140, style.pop_scale))

    for grp in caption_lines:
        for active_idx, active_word in enumerate(grp):
            ev_start = active_word.start
            # Hold active word highlight until next word begins (no flicker gap)
            if active_idx + 1 < len(grp):
                ev_end = max(active_word.end, grp[active_idx + 1].start)
            else:
                ev_end = max(ev_start + 0.12, active_word.end + 0.08)

            rendered_tokens: List[str] = []
            for j, w in enumerate(grp):
                prepped = _prep_text(w.word)
                raw_tok = _escape_ass(prepped)
                tok = raw_tok.upper() if style.uppercase else raw_tok
                is_power = _normalize_word(w.word) in power_set or _normalize_word(prepped) in power_set

                if j == active_idx:
                    color = style.power_color if is_power else style.highlight_color
                    rendered_tokens.append(
                        f"{{\\c{color}\\fscx{pop}\\fscy{pop}\\t(0,90,\\fscx100\\fscy100)}}{tok}{{\\rCaption}}"
                    )
                elif is_power:
                    rendered_tokens.append(f"{{\\c{style.power_color}}}{tok}{{\\rCaption}}")
                else:
                    rendered_tokens.append(tok)

            text = " ".join(rendered_tokens)
            lines_out.append(
                f"Dialogue: 1,{_ass_time(ev_start)},{_ass_time(ev_end)},Caption,,0,0,0,,{text}"
            )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return output_path
