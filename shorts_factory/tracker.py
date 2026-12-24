"""Active-speaker face tracking, camera-cut detection, and 9:16 crop smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass
class FaceBox:
    """Normalized [0, 1] bounding box."""

    cx: float
    cy: float
    w: float
    h: float
    motion: float = 0.0  # Lower-face / mouth activity proxy


@dataclass
class CropDecision:
    """Per-frame framing decision."""

    mode: str                 # "single" | "dual" | "blur"
    center_x: float           # Normalized [0, 1] center for single crop
    left_x: float = 0.25      # Normalized [0, 1] left speaker center for dual split
    right_x: float = 0.75     # Normalized [0, 1] right speaker center for dual split


def choose_active_face(faces: Sequence[FaceBox], prev_cx: float) -> Tuple[FaceBox, bool, float, float]:
    """Pick the active speaker face and decide if two speakers warrant a split layout.

    Returns: (active_face, is_dual, left_cx, right_cx)
    """
    ordered = sorted(faces, key=lambda f: f.w * f.h * (1.0 + 1.8 * f.motion), reverse=True)
    primary = ordered[0]

    # Prefer continuity with previous speaker if motion difference is small
    if len(ordered) >= 2:
        f_a, f_b = ordered[0], ordered[1]
        sep = abs(f_a.cx - f_b.cx)
        # Check if both faces are reasonably large (real participants, not background poster)
        both_big = min(f_a.w * f_a.h, f_b.w * f_b.h) >= 0.35 * max(f_a.w * f_a.h, f_b.w * f_b.h)
        is_dual = sep >= 0.34 and both_big
        left_x, right_x = sorted((f_a.cx, f_b.cx))
        # Subtle stickiness so tracker doesn't ping-pong rapidly
        score_a = f_a.w * f_a.h * (1.0 + 2.2 * f_a.motion) - 0.02 * abs(f_a.cx - prev_cx)
        score_b = f_b.w * f_b.h * (1.0 + 2.2 * f_b.motion) - 0.02 * abs(f_b.cx - prev_cx)
        active = f_a if score_a >= score_b else f_b
        return active, is_dual, left_x, right_x

    return primary, False, 0.25, 0.75


def smooth_crop_track(
    raw_centers: Sequence[float],
    scene_cuts: Sequence[bool],
    alpha: float = 0.14,
) -> List[float]:
    """Apply exponential moving average smoothing with instant snap resets on camera cuts."""
    if not raw_centers:
        return []
    out: List[float] = [max(0.0, min(1.0, float(raw_centers[0])))]
    for i in range(1, len(raw_centers)):
        target = max(0.0, min(1.0, float(raw_centers[i])))
        is_cut = scene_cuts[i] if i < len(scene_cuts) else False
        if is_cut:
            out.append(target)
        else:
            prev = out[-1]
            # Deadzone suppresses micro-jitter from bounding box noise
            if abs(target - prev) < 0.015:
                out.append(prev)
            else:
                out.append(prev + alpha * (target - prev))
    return out


class FaceDetector:
    """Uses MediaPipe Face Detection with automatic fallback to OpenCV Haar Cascade."""

    def __init__(self) -> None:
        self._mp_detector = None
        self._haar = None
        self.backend = "none"

        try:
            import mediapipe as mp  # type: ignore

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                self._mp_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,  # Full-range model suited for wide podcast shots
                    min_detection_confidence=0.5,
                )
                self.backend = "mediapipe"
        except Exception:
            self._mp_detector = None

        if self._mp_detector is None:
            try:
                import cv2  # type: ignore

                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                det = cv2.CascadeClassifier(cascade_path)
                if not det.empty():
                    self._haar = det
                    self.backend = "opencv_haar"
            except Exception:
                self._haar = None

    def detect(self, bgr_frame) -> List[FaceBox]:
        import cv2  # type: ignore

        h, w = bgr_frame.shape[:2]
        boxes: List[FaceBox] = []

        if self._mp_detector is not None:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            res = self._mp_detector.process(rgb)
            if res and res.detections:
                for det in res.detections:
                    bb = det.location_data.relative_bounding_box
                    bw = max(0.01, float(bb.width))
                    bh = max(0.01, float(bb.height))
                    cx = max(0.0, min(1.0, float(bb.xmin) + bw / 2.0))
                    cy = max(0.0, min(1.0, float(bb.ymin) + bh / 2.0))
                    boxes.append(FaceBox(cx=cx, cy=cy, w=bw, h=bh))
        elif self._haar is not None:
            gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
            # Downscale for speed on HD podcasts
            scale = min(1.0, 640.0 / max(1, w))
            small = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray
            rects = self._haar.detectMultiScale(small, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28))
            sh, sw = small.shape[:2]
            for (x, y, rw, rh) in rects:
                boxes.append(
                    FaceBox(
                        cx=(x + rw / 2.0) / sw,
                        cy=(y + rh / 2.0) / sh,
                        w=rw / sw,
                        h=rh / sh,
                    )
                )

        return boxes

    def close(self) -> None:
        if self._mp_detector is not None:
            try:
                self._mp_detector.close()
            except Exception:
                pass


def _lower_face_motion(prev_gray, curr_gray, box: FaceBox) -> float:
    """Measure pixel delta in the lower half of a face box as a speech activity proxy."""
    if prev_gray is None or curr_gray is None:
        return 0.0
    h, w = curr_gray.shape[:2]
    x0 = max(0, int((box.cx - box.w * 0.35) * w))
    x1 = min(w, int((box.cx + box.w * 0.35) * w))
    y0 = max(0, int((box.cy + box.h * 0.05) * h))
    y1 = min(h, int((box.cy + box.h * 0.45) * h))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return 0.0
    import numpy as np  # type: ignore

    diff = np.abs(curr_gray[y0:y1, x0:x1].astype("float32") - prev_gray[y0:y1, x0:x1].astype("float32"))
    return float(min(1.0, diff.mean() / 25.0))


def analyze_clip_framing(
    video_path: str,
    start_sec: float,
    end_sec: float,
    layout_mode: str = "auto",
    detect_every_n: int = 4,
    ema_alpha: float = 0.14,
    scene_cut_threshold: float = 32.0,
    dual_speaker_min_sep: float = 0.34,
) -> List[CropDecision]:
    """Scan a clip segment and produce a smoothed per-frame CropDecision trajectory."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for tracking: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_frame = int(round(start_sec * fps))
    end_frame = int(round(end_sec * fps))
    total_frames = max(1, end_frame - start_frame)

    if layout_mode == "blur":
        cap.release()
        return [CropDecision(mode="blur", center_x=0.5) for _ in range(total_frames)]

    detector = FaceDetector()
    raw_cx: List[float] = []
    raw_mode: List[str] = []
    raw_left: List[float] = []
    raw_right: List[float] = []
    scene_cuts: List[bool] = []

    prev_gray_small = None
    last_cx = 0.5
    last_mode = "single"
    last_left = 0.25
    last_right = 0.75

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for i in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (160, 90))

            is_cut = False
            if prev_gray_small is not None:
                mad = float(np.mean(np.abs(gray_small.astype("float32") - prev_gray_small.astype("float32"))))
                is_cut = mad >= scene_cut_threshold
            scene_cuts.append(is_cut)

            if i % max(1, detect_every_n) == 0 or is_cut:
                faces = detector.detect(frame)
                if faces:
                    # Enrich with lower-face motion proxy for active-speaker selection
                    for f in faces:
                        if not is_cut and prev_gray_small is not None:
                            f.motion = _lower_face_motion(prev_gray_small, gray_small, f)
                    active, is_dual, lx, rx = choose_active_face(faces, last_cx)
                    last_cx = active.cx
                    if layout_mode == "auto" and is_dual and abs(rx - lx) >= dual_speaker_min_sep:
                        last_mode = "dual"
                        last_left, last_right = lx, rx
                    else:
                        last_mode = "single"
                elif layout_mode == "auto" and is_cut:
                    last_cx = 0.5
                    last_mode = "single"

            raw_cx.append(last_cx)
            raw_mode.append(last_mode)
            raw_left.append(last_left)
            raw_right.append(last_right)
            prev_gray_small = gray_small
    finally:
        detector.close()
        cap.release()

    if not raw_cx:
        return [CropDecision(mode="single", center_x=0.5)]

    smoothed = smooth_crop_track(raw_cx, scene_cuts, alpha=ema_alpha)

    # Majority-smooth mode flips over short sliding windows to prevent flicker
    decisions: List[CropDecision] = []
    half = 12
    for i in range(len(smoothed)):
        lo = max(0, i - half)
        hi = min(len(raw_mode), i + half + 1)
        dual_votes = sum(1 for m in raw_mode[lo:hi] if m == "dual")
        mode = "dual" if (layout_mode == "auto" and dual_votes > (hi - lo) * 0.65) else "single"
        decisions.append(
            CropDecision(
                mode=mode,
                center_x=smoothed[i],
                left_x=raw_left[i],
                right_x=raw_right[i],
            )
        )
    return decisions
