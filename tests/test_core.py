"""Pure-Python unit tests verifying core Shorts Factory logic without needing a GPU."""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shorts_factory.config import FactoryConfig
from shorts_factory.ingest import compute_rms_energy_from_wav, window_energy_score
from shorts_factory.subtitles import (
    _ass_time,
    chunk_words_into_lines,
    extract_clip_words,
    generate_ass_subtitles,
)
from shorts_factory.tracker import FaceBox, choose_active_face, smooth_crop_track
from shorts_factory.transcribe import TranscriptSegment, WordTiming
from shorts_factory.viral_brain import (
    build_transcript_windows,
    parse_llm_clips,
    select_top_clips,
    snap_clip_to_sentences,
)


def _make_sample_segments() -> list[TranscriptSegment]:
    segs = []
    t = 0.0
    texts = [
        "Most people waste ten years doing the exact wrong thing with AI.",
        "Here is the one shift that changed everything for our entire studio.",
        "First, stop chasing shiny demos and ship one real tool every week.",
        "Second, use dual GPUs so transcription and reasoning happen cleanly.",
        "When we finally did that, our output jumped five times in a month!",
        "And honestly, nobody talks about how huge audio energy is for hooks.",
        "People scroll in two seconds unless the opening hits with real conviction.",
        "That is the difference between fifty views and five hundred thousand.",
    ]
    for i, txt in enumerate(texts):
        words_raw = txt.split()
        step = 6.0 / len(words_raw)
        words = [
            WordTiming(word=w, start=round(t + j * step, 3), end=round(t + (j + 1) * step, 3))
            for j, w in enumerate(words_raw)
        ]
        segs.append(TranscriptSegment(id=i, start=round(t, 2), end=round(t + 6.0, 2), text=txt, words=words))
        t += 6.2
    return segs


class TestConfig(unittest.TestCase):
    def test_hindi_auto_switches_to_devanagari_font(self):
        cfg = FactoryConfig(caption_preset="hormozi")
        style = cfg.resolve_caption_style(detected_language="hi")
        self.assertEqual(style.font_name, "Noto Sans Devanagari")
        self.assertFalse(style.uppercase)

    def test_english_keeps_uppercase_hormozi(self):
        cfg = FactoryConfig(caption_preset="hormozi")
        style = cfg.resolve_caption_style(detected_language="en")
        self.assertTrue(style.uppercase)
        self.assertEqual(style.name, "hormozi")


class TestIngestEnergy(unittest.TestCase):
    def test_rms_energy_curve_detects_loud_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "test.wav"
            sr = 16000
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                frames = bytearray()
                # 2 seconds quiet, 2 seconds loud
                for i in range(sr * 4):
                    amp = 1000 if i < sr * 2 else 18000
                    val = int(amp * math.sin(2.0 * math.pi * 440.0 * i / sr))
                    frames.extend(struct.pack("<h", val))
                wf.writeframes(bytes(frames))

            energies = compute_rms_energy_from_wav(str(wav_path), bin_sec=0.5)
            self.assertEqual(len(energies), 8)
            quiet_score = window_energy_score(energies, 0.0, 2.0, bin_sec=0.5)
            loud_score = window_energy_score(energies, 2.0, 4.0, bin_sec=0.5)
            self.assertGreater(loud_score, quiet_score + 40.0)

    def test_ytdlp_fallback_strategies(self):
        from shorts_factory.ingest import build_ytdlp_strategies

        strategies = build_ytdlp_strategies(max_height=720)
        self.assertGreaterEqual(len(strategies), 4)
        labels = [s[0] for s in strategies]
        self.assertEqual(labels[0], "auto-default")
        self.assertIn("web_embedded", labels)
        self.assertIn("web_creator", labels)
        all_args = " ".join(" ".join(s[2]) for s in strategies)
        self.assertNotIn("=tv", all_args)
        self.assertNotIn("ios", all_args)
        self.assertTrue(all("720" in s[1] for s in strategies))

    def test_validate_source_url(self):
        from shorts_factory.ingest import validate_source_url

        # Valid video URLs pass without error
        validate_source_url("https://www.youtube.com/watch?v=BgeNDG5jD60")
        validate_source_url("https://youtu.be/BgeNDG5jD60")
        validate_source_url("https://www.youtube.com/live/abc123")

        # Search, channel, and playlist-only URLs raise ValueError immediately
        for bad_url in [
            "https://www.youtube.com/results?search_query=podcast",
            "https://www.youtube.com/@lexfridman",
            "https://www.youtube.com/playlist?list=PL123",
            "https://www.youtube.com/",
        ]:
            with self.assertRaises(ValueError):
                validate_source_url(bad_url)


class TestViralBrain(unittest.TestCase):
    def test_parse_llm_clips_handles_fences_and_trailing_comma(self):
        raw = """```json
        [
          {
            "start": 1.2,
            "end": 34.8,
            "score": 92,
            "title": "Why Most People Fail With AI",
            "hook_banner": "STOP DOING THIS",
            "caption": "The truth nobody says out loud.",
            "hashtags": ["ai", "#podcast", "shorts"],
            "power_words": ["waste", "wrong", "shift"],
            "reason": "Strong contrarian opener",
          },
        ]
        ```"""
        parsed = parse_llm_clips(raw)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["llm_score"], 92.0)
        self.assertEqual(parsed[0]["hashtags"], ["#ai", "#podcast", "#shorts"])

    def test_build_windows_and_snap_and_dedupe(self):
        segs = _make_sample_segments()
        windows = build_transcript_windows(segs, window_sec=30.0, overlap_sec=10.0)
        self.assertGreaterEqual(len(windows), 2)

        s, e = snap_clip_to_sentences(0.8, 29.0, segs, min_sec=20.0, max_sec=40.0)
        self.assertAlmostEqual(s, 0.0, places=2)
        self.assertGreaterEqual(e - s, 20.0)
        self.assertLessEqual(e - s, 40.0)

        cfg = FactoryConfig(num_clips=2, min_clip_sec=18.0, max_clip_sec=32.0, min_gap_sec=3.0)
        energies = [0.4] * 120
        cands = [
            {"start": 0.0, "end": 25.0, "llm_score": 90, "title": "A", "hook_banner": "A", "caption": "", "hashtags": [], "power_words": ["shift"], "reason": ""},
            {"start": 2.0, "end": 26.0, "llm_score": 88, "title": "Overlap", "hook_banner": "B", "caption": "", "hashtags": [], "power_words": [], "reason": ""},
            {"start": 28.0, "end": 49.0, "llm_score": 80, "title": "C", "hook_banner": "C", "caption": "", "hashtags": [], "power_words": [], "reason": ""},
        ]
        picked = select_top_clips(cands, segs, energies, cfg)
        self.assertEqual(len(picked), 2)
        self.assertEqual(picked[0].title, "A")
        self.assertEqual(picked[1].title, "C")

    def test_fallback_when_llm_returns_empty(self):
        segs = _make_sample_segments()
        cfg = FactoryConfig(num_clips=1, min_clip_sec=18.0, max_clip_sec=30.0)
        picked = select_top_clips([], segs, [0.8] * 100, cfg)
        self.assertEqual(len(picked), 1)
        self.assertEqual(picked[0].rank, 1)


class TestTracker(unittest.TestCase):
    def test_choose_active_face_and_dual_detection(self):
        f_left = FaceBox(cx=0.22, cy=0.45, w=0.14, h=0.22, motion=0.1)
        f_right = FaceBox(cx=0.78, cy=0.45, w=0.14, h=0.22, motion=0.9)
        active, is_dual, lx, rx = choose_active_face([f_left, f_right], prev_cx=0.25)
        self.assertTrue(is_dual)
        self.assertAlmostEqual(active.cx, 0.78, places=2)
        self.assertAlmostEqual(lx, 0.22, places=2)
        self.assertAlmostEqual(rx, 0.78, places=2)

    def test_smooth_crop_snaps_on_scene_cut(self):
        raw = [0.2, 0.2, 0.8, 0.8, 0.82]
        cuts = [False, False, True, False, False]
        sm = smooth_crop_track(raw, cuts, alpha=0.2)
        self.assertAlmostEqual(sm[2], 0.8, places=4)  # Instant snap on cut
        self.assertGreater(sm[4], 0.8)
        self.assertLess(sm[4], 0.82)


class TestSubtitles(unittest.TestCase):
    def test_ass_time_formatting(self):
        self.assertEqual(_ass_time(0.0), "0:00:00.00")
        self.assertEqual(_ass_time(65.34), "0:01:05.34")
        self.assertEqual(_ass_time(3661.999), "1:01:02.00")

    def test_generate_ass_with_hook_and_power_word(self):
        segs = _make_sample_segments()
        words = extract_clip_words(segs, 0.0, 12.0)
        self.assertGreater(len(words), 10)
        lines = chunk_words_into_lines(words, words_per_line=3)
        self.assertTrue(all(len(g) <= 3 for g in lines))

        style = FactoryConfig(caption_preset="hormozi").resolve_caption_style("en")
        with tempfile.TemporaryDirectory() as tmp:
            out_ass = str(Path(tmp) / "clip_01.ass")
            generate_ass_subtitles(
                words=words,
                style=style,
                output_path=out_ass,
                hook_banner="WAIT FOR THIS",
                hook_banner_sec=3.0,
                power_words=["waste", "shift"],
            )
            content = Path(out_ass).read_text(encoding="utf-8")
            self.assertIn("[V4+ Styles]", content)
            self.assertIn("HookBanner", content)
            self.assertIn("WAIT FOR THIS", content)
            self.assertIn(style.power_color, content)
            self.assertIn("\\fscx118\\fscy118", content)


class TestHinglish(unittest.TestCase):
    def test_mixed_hindi_and_english_transliteration(self):
        from shorts_factory.hinglish import transliterate_to_hinglish

        src = "आज हम AI और startup के बारे में बात करेंगे।"
        out = transliterate_to_hinglish(src)
        self.assertEqual(out, "aaj hum AI aur startup ke baare mein baat karenge.")

    def test_unknown_devanagari_word_schwa_deletion(self):
        from shorts_factory.hinglish import has_devanagari, transliterate_to_hinglish

        out = transliterate_to_hinglish("कमरा और घर")
        self.assertFalse(has_devanagari(out))
        self.assertIn("ghar", out)
        self.assertIn("aur", out)

    def test_hinglish_preset_keeps_dejavu_and_generates_roman_ass(self):
        cfg = FactoryConfig(caption_preset="hinglish")
        self.assertTrue(cfg.should_transliterate_hinglish("hi"))
        style = cfg.resolve_caption_style("hi")
        self.assertEqual(style.font_name, "DejaVu Sans")
        self.assertTrue(style.uppercase)

        words = [
            WordTiming(word="आज", start=0.0, end=0.3),
            WordTiming(word="हम", start=0.3, end=0.6),
            WordTiming(word="AI", start=0.6, end=0.9),
            WordTiming(word="सीखेंगे", start=0.9, end=1.4),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_ass = str(Path(tmp) / "hinglish.ass")
            generate_ass_subtitles(
                words=words,
                style=style,
                output_path=out_ass,
                hook_banner="ये गलती मत करना",
                power_words=["AI"],
                transliterate_hinglish=True,
            )
            content = Path(out_ass).read_text(encoding="utf-8")
            self.assertIn("AAJ", content)
            self.assertIn("HUM", content)
            self.assertIn("AI", content)
            self.assertIn("YE", content)
            self.assertIn("GALTI", content)
            self.assertNotIn("आज", content)


class TestNotebookSchema(unittest.TestCase):
    def test_generated_notebook_is_valid_json_nbformat_4(self):
        nb_path = ROOT / "notebooks" / "kaggle_dual_t4_shorts_factory.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook at {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 13)
        all_source = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("GPU T4 x2", all_source)
        self.assertIn("Qwen/Qwen2.5-14B-Instruct", all_source)
        self.assertIn("hinglish.py", all_source)
        self.assertIn("launch_app(share=True)", all_source)


if __name__ == "__main__":
    unittest.main()
