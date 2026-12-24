"""GPU 1: Viral clip discovery using Qwen2.5-14B-Instruct (4-bit NF4 on T4 FP16)."""

from __future__ import annotations

import gc
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Tuple

from .config import FactoryConfig
from .hinglish import transliterate_to_hinglish
from .ingest import window_energy_score
from .transcribe import TranscriptResult, TranscriptSegment


@dataclass
class ViralClip:
    rank: int
    start: float
    end: float
    duration: float
    title: str
    hook_banner: str
    caption: str
    hashtags: List[str]
    reason: str
    llm_score: float
    energy_score: float
    final_score: float
    power_words: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def build_transcript_windows(
    segments: List[TranscriptSegment],
    window_sec: float = 240.0,
    overlap_sec: float = 45.0,
) -> List[Tuple[float, float, str]]:
    """Chunk timestamped transcript segments into overlapping windows for the LLM."""
    if not segments:
        return []

    total_end = segments[-1].end
    step = max(30.0, window_sec - overlap_sec)
    windows: List[Tuple[float, float, str]] = []

    cursor = max(0.0, segments[0].start)
    while cursor < total_end:
        w_end = min(total_end, cursor + window_sec)
        lines = [
            f"[{seg.start:06.1f} - {seg.end:06.1f}] {seg.text}"
            for seg in segments
            if seg.end >= cursor and seg.start <= w_end
        ]
        if lines:
            windows.append((round(cursor, 1), round(w_end, 1), "\n".join(lines)))
        if w_end >= total_end:
            break
        cursor += step

    return windows


def _build_prompt(
    transcript_block: str,
    window_start: float,
    window_end: float,
    min_sec: float,
    max_sec: float,
    max_candidates: int = 3,
    language: str = "en",
    hinglish: bool = False,
) -> str:
    lang_instruction = (
        "Write title, hook_banner, caption, and power_words in natural conversational Hinglish "
        "(Hindi written in Roman/English letters, e.g. 'Ye Galti Mat Karna'). Never output Devanagari script."
        if hinglish
        else "Write title and hook_banner in the same language as the transcript."
    )
    return (
        f"You are an elite short-form video editor (Reels / YouTube Shorts / TikTok).\n"
        f"Analyze the podcast transcript chunk below ({window_start:.1f}s to {window_end:.1f}s, "
        f"language code: {language}).\n"
        f"Find up to {max_candidates} standalone, high-retention viral moments.\n\n"
        f"Selection criteria:\n"
        f"- Strong opening hook in the first 3 seconds (bold claim, question, surprise, story turn, or laugh).\n"
        f"- Self-contained payoff — makes complete sense without seeing earlier parts.\n"
        f"- Exact duration between {min_sec:.0f} and {max_sec:.0f} seconds.\n"
        f"- Never start or end mid-thought.\n"
        f"- {lang_instruction}\n\n"
        f"Return ONLY a valid JSON array (no markdown prose outside the JSON). Each object must have:\n"
        f'- "start": float (seconds from the timestamps shown)\n'
        f'- "end": float (seconds from the timestamps shown)\n'
        f'- "score": number 0-100 (viral retention potential)\n'
        f'- "title": punchy 4-8 word title\n'
        f'- "hook_banner": 3-6 word on-screen banner hook shown during first 3s\n'
        f'- "caption": 1-2 sentence social caption with a curiosity gap\n'
        f'- "hashtags": array of 4-6 relevant hashtags (include # prefix)\n'
        f'- "power_words": array of 5-10 single impactful words spoken in the clip to highlight\n'
        f'- "reason": short explanation why this clip pops\n\n'
        f"TRANSCRIPT:\n{transcript_block}\n"
    )


def parse_llm_clips(raw_text: str) -> List[dict]:
    """Robustly extract a JSON list of candidate clips from raw LLM output."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    parsed = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Locate outermost JSON array [...]
        match = re.search(r"\[[\s\S]*\]", text)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                # Fix common trailing commas before ] or }
                cleaned = re.sub(r",\s*([}\]])", r"\1", match.group(0))
                try:
                    parsed = json.loads(cleaned)
                except json.JSONDecodeError:
                    return []

    if isinstance(parsed, dict):
        for key in ("clips", "candidates", "results"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
        else:
            parsed = [parsed]

    if not isinstance(parsed, list):
        return []

    out: List[dict] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        hashtags = item.get("hashtags") or []
        if isinstance(hashtags, str):
            hashtags = [h.strip() for h in hashtags.split() if h.strip()]
        hashtags = [h if h.startswith("#") else f"#{h}" for h in hashtags][:8]

        power_words = item.get("power_words") or []
        if isinstance(power_words, str):
            power_words = [w.strip() for w in power_words.split(",") if w.strip()]

        out.append(
            {
                "start": start,
                "end": end,
                "llm_score": max(0.0, min(100.0, float(item.get("score", 70.0)))),
                "title": str(item.get("title") or "Highlight Clip").strip(),
                "hook_banner": str(item.get("hook_banner") or item.get("title") or "").strip(),
                "caption": str(item.get("caption") or "").strip(),
                "hashtags": hashtags,
                "power_words": [str(w).strip() for w in power_words if str(w).strip()][:12],
                "reason": str(item.get("reason") or "").strip(),
            }
        )
    return out


def snap_clip_to_sentences(
    start: float,
    end: float,
    segments: List[TranscriptSegment],
    min_sec: float = 25.0,
    max_sec: float = 65.0,
    pad_tail: float = 0.25,
) -> Tuple[float, float]:
    """Snap proposed start/end times to clean Whisper segment/sentence boundaries."""
    if not segments:
        return round(max(0.0, start), 2), round(max(start + min_sec, end), 2)

    video_end = segments[-1].end
    start_seg_idx = min(range(len(segments)), key=lambda i: abs(segments[i].start - start))
    snapped_start = segments[start_seg_idx].start

    # Choose the end segment whose end is closest to `end` while respecting min/max duration
    best_end_idx = start_seg_idx
    best_dist = float("inf")
    for i in range(start_seg_idx, len(segments)):
        dur = segments[i].end - snapped_start
        if dur < min_sec and i < len(segments) - 1:
            continue
        if dur > max_sec + 5.0 and best_end_idx > start_seg_idx:
            break
        dist = abs(segments[i].end - end)
        if dist < best_dist:
            best_dist = dist
            best_end_idx = i

    snapped_end = min(video_end, segments[best_end_idx].end + pad_tail)
    # Hard clamp if single huge segment blew past max_sec
    if snapped_end - snapped_start > max_sec:
        snapped_end = snapped_start + max_sec
    return round(max(0.0, snapped_start), 2), round(max(snapped_start + 1.0, snapped_end), 2)


def _overlaps(a: Tuple[float, float], b: Tuple[float, float], min_gap: float = 0.0) -> bool:
    return not (a[1] + min_gap <= b[0] or b[1] + min_gap <= a[0])


def select_top_clips(
    candidates: List[dict],
    segments: List[TranscriptSegment],
    energies: List[float],
    config: FactoryConfig,
    bin_sec: float = 0.5,
) -> List[ViralClip]:
    """Snap, score-blend with vocal energy, deduplicate, and pick top N clips."""
    scored: List[dict] = []
    for cand in candidates:
        s, e = snap_clip_to_sentences(
            cand["start"],
            cand["end"],
            segments,
            min_sec=config.min_clip_sec,
            max_sec=config.max_clip_sec,
        )
        dur = round(e - s, 2)
        if dur < max(8.0, config.min_clip_sec * 0.6):
            continue
        e_score = window_energy_score(energies, s, e, bin_sec=bin_sec)
        w = max(0.0, min(0.8, config.energy_weight))
        final_score = round((1.0 - w) * cand["llm_score"] + w * e_score, 2)
        scored.append({**cand, "start": s, "end": e, "duration": dur, "energy_score": e_score, "final_score": final_score})

    scored.sort(key=lambda x: x["final_score"], reverse=True)

    selected: List[ViralClip] = []
    for item in scored:
        span = (item["start"], item["end"])
        if any(_overlaps(span, (c.start, c.end), min_gap=config.min_gap_sec) for c in selected):
            continue
        selected.append(
            ViralClip(
                rank=len(selected) + 1,
                start=item["start"],
                end=item["end"],
                duration=item["duration"],
                title=item["title"],
                hook_banner=item["hook_banner"],
                caption=item["caption"],
                hashtags=item["hashtags"],
                reason=item["reason"],
                llm_score=round(item["llm_score"], 1),
                energy_score=item["energy_score"],
                final_score=item["final_score"],
                power_words=item["power_words"],
            )
        )
        if len(selected) >= config.num_clips:
            break

    # Fallback: if LLM returned nothing usable, slice top-energy windows automatically
    if not selected and segments:
        return fallback_energy_clips(segments, energies, config, bin_sec=bin_sec)

    return selected


def fallback_energy_clips(
    segments: List[TranscriptSegment],
    energies: List[float],
    config: FactoryConfig,
    bin_sec: float = 0.5,
) -> List[ViralClip]:
    """Deterministic fallback picking highest vocal-energy windows if LLM output is empty."""
    target_dur = (config.min_clip_sec + config.max_clip_sec) / 2.0
    total_end = segments[-1].end
    raw_cands: List[dict] = []
    cursor = segments[0].start
    step = max(15.0, target_dur * 0.6)
    while cursor + config.min_clip_sec <= total_end:
        end = min(total_end, cursor + target_dur)
        e_score = window_energy_score(energies, cursor, end, bin_sec=bin_sec)
        snippet = " ".join(s.text for s in segments if s.end >= cursor and s.start <= end)[:120].strip()
        raw_cands.append(
            {
                "start": cursor,
                "end": end,
                "llm_score": e_score,
                "title": (snippet[:48] + "...") if len(snippet) > 48 else (snippet or "Peak Moment"),
                "hook_banner": "WAIT FOR THIS",
                "caption": snippet,
                "hashtags": ["#shorts", "#podcast", "#viral", "#clips"],
                "power_words": [],
                "reason": "Selected via audio energy peak fallback.",
            }
        )
        cursor += step

    # Avoid infinite recursion by deduplicating directly
    raw_cands.sort(key=lambda x: x["llm_score"], reverse=True)
    clips: List[ViralClip] = []
    for item in raw_cands:
        s, e = snap_clip_to_sentences(item["start"], item["end"], segments, config.min_clip_sec, config.max_clip_sec)
        if any(_overlaps((s, e), (c.start, c.end), min_gap=config.min_gap_sec) for c in clips):
            continue
        clips.append(
            ViralClip(
                rank=len(clips) + 1,
                start=s,
                end=e,
                duration=round(e - s, 2),
                title=item["title"],
                hook_banner=item["hook_banner"],
                caption=item["caption"],
                hashtags=item["hashtags"],
                reason=item["reason"],
                llm_score=round(item["llm_score"], 1),
                energy_score=round(item["llm_score"], 1),
                final_score=round(item["llm_score"], 1),
                power_words=[],
            )
        )
        if len(clips) >= config.num_clips:
            break
    return clips


def _parse_gpu_index(device_str: str) -> int:
    d = device_str.strip().lower()
    if ":" in d:
        return int(d.split(":", 1)[1])
    return 0


def find_viral_clips(
    transcript: TranscriptResult,
    energies: List[float],
    config: FactoryConfig,
    bin_sec: float = 0.5,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[ViralClip]:
    """Load Qwen2.5 (4-bit NF4, FP16 compute) on GPU 1, score all windows, and free VRAM."""
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore

    windows = build_transcript_windows(
        transcript.segments,
        window_sec=config.window_sec,
        overlap_sec=config.window_overlap_sec,
    )
    if not windows:
        return []

    gpu_idx = _parse_gpu_index(config.llm_device) if torch.cuda.is_available() else 0
    device_map = {"": gpu_idx} if torch.cuda.is_available() else "cpu"

    quant_cfg = None
    if config.llm_load_in_4bit and torch.cuda.is_available():
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            # T4 is Turing: FP16 is hardware-accelerated, BF16 is slow!
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = None
    tokenizer = None
    for model_id in (config.llm_model_id, config.llm_fallback_model_id):
        try:
            if progress_cb:
                progress_cb(f"Loading viral brain '{model_id}' on {config.llm_device}...")
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
            kwargs = {
                "device_map": device_map,
                "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
                "low_cpu_mem_usage": True,
            }
            if quant_cfg is not None:
                kwargs["quantization_config"] = quant_cfg
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
            model.eval()
            break
        except Exception as exc:
            if model_id == config.llm_fallback_model_id:
                raise
            if progress_cb:
                progress_cb(f"Failed loading {model_id} ({exc}); falling back to {config.llm_fallback_model_id}...")

    assert model is not None and tokenizer is not None
    use_hinglish = config.should_transliterate_hinglish(transcript.language)
    all_candidates: List[dict] = []
    try:
        max_per_win = max(2, min(4, config.num_clips))
        for idx, (w_start, w_end, block) in enumerate(windows, start=1):
            if progress_cb:
                progress_cb(f"Scoring transcript window {idx}/{len(windows)} ({w_start:.0f}s–{w_end:.0f}s)...")
            user_prompt = _build_prompt(
                transcript_block=block,
                window_start=w_start,
                window_end=w_end,
                min_sec=config.min_clip_sec,
                max_sec=config.max_clip_sec,
                max_candidates=max_per_win,
                language=transcript.language,
                hinglish=use_hinglish,
            )
            messages = [
                {"role": "system", "content": "You output only clean, valid JSON arrays."},
                {"role": "user", "content": user_prompt},
            ]
            chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([chat_text], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=config.llm_max_new_tokens,
                    do_sample=True,
                    temperature=0.35,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
            raw_reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
            parsed = parse_llm_clips(raw_reply)
            if use_hinglish:
                for item in parsed:
                    item["title"] = transliterate_to_hinglish(item["title"])
                    item["hook_banner"] = transliterate_to_hinglish(item["hook_banner"])
                    item["caption"] = transliterate_to_hinglish(item["caption"])
                    item["power_words"] = [transliterate_to_hinglish(w) for w in item["power_words"]]
            all_candidates.extend(parsed)
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    clips = select_top_clips(all_candidates, transcript.segments, energies, config, bin_sec=bin_sec)
    if use_hinglish:
        for clip in clips:
            clip.title = transliterate_to_hinglish(clip.title)
            clip.hook_banner = transliterate_to_hinglish(clip.hook_banner)
            clip.caption = transliterate_to_hinglish(clip.caption)
            clip.power_words = [transliterate_to_hinglish(w) for w in clip.power_words]
    return clips
