import math
import os
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Model & Fallback Cascade Setup
# ---------------------------------------------------------------------------
_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_FACE_LANDMARKER_PATH = os.path.join(_MODEL_DIR, "face_landmarker.task")
_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# OpenCV Haar Cascades (offline/fallback backend)
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
EYE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)
SMILE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml"
)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# MediaPipe 478-landmark indices
_LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)
_PNP_LANDMARK_IDX = (1, 152, 33, 263, 61, 291)
_CANONICAL_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, -330.0, -65.0),     # Chin (152)
        (-225.0, 170.0, -135.0),  # Left eye outer corner (33)
        (225.0, 170.0, -135.0),   # Right eye outer corner (263)
        (-150.0, -150.0, -125.0), # Left mouth corner (61)
        (150.0, -150.0, -125.0),  # Right mouth corner (291)
    ],
    dtype=np.float64,
)

_LANDMARKER_INSTANCE = None
_LANDMARKER_INIT_ATTEMPTED = False


def _ensure_landmarker_model() -> Optional[str]:
    """Return local path to face_landmarker.task, downloading once if missing."""
    if os.path.exists(_FACE_LANDMARKER_PATH) and os.path.getsize(_FACE_LANDMARKER_PATH) > 100_000:
        return _FACE_LANDMARKER_PATH
    try:
        os.makedirs(_MODEL_DIR, exist_ok=True)
        urllib.request.urlretrieve(_FACE_LANDMARKER_URL, _FACE_LANDMARKER_PATH)
        if os.path.exists(_FACE_LANDMARKER_PATH) and os.path.getsize(_FACE_LANDMARKER_PATH) > 100_000:
            return _FACE_LANDMARKER_PATH
    except Exception:
        pass
    return None


def _get_face_landmarker():
    """Lazily initialize and cache the MediaPipe FaceLandmarker instance."""
    global _LANDMARKER_INSTANCE, _LANDMARKER_INIT_ATTEMPTED
    if _LANDMARKER_INIT_ATTEMPTED:
        return _LANDMARKER_INSTANCE
    _LANDMARKER_INIT_ATTEMPTED = True

    model_path = _ensure_landmarker_model()
    if model_path is None:
        return None

    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        _LANDMARKER_INSTANCE = vision.FaceLandmarker.create_from_options(options)
    except Exception:
        _LANDMARKER_INSTANCE = None
    return _LANDMARKER_INSTANCE


# ---------------------------------------------------------------------------
# Filtering & Geometry Utilities
# ---------------------------------------------------------------------------
class _OneEuroFilter:
    """Adaptive low-pass filter: smooth at rest, responsive during fast motion."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def filter(self, x: float, t: Optional[float] = None) -> float:
        now = time.monotonic() if t is None else t
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._t_prev = now
            return x

        dt = max(1e-3, min(0.5, now - self._t_prev))
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = now
        return x_hat

    def reset(self):
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


def euclidean_dist(p1, p2) -> float:
    return float(np.linalg.norm(np.asarray(p1, dtype=np.float64) - np.asarray(p2, dtype=np.float64)))


def _dist3d(lm1, lm2, w: int, h: int) -> float:
    return math.sqrt(
        ((lm1.x - lm2.x) * w) ** 2
        + ((lm1.y - lm2.y) * h) ** 2
        + ((lm1.z - lm2.z) * w) ** 2
    )


def _calc_3d_ear(landmarks, indices: Tuple[int, ...], w: int, h: int) -> float:
    v1 = _dist3d(landmarks[indices[1]], landmarks[indices[5]], w, h)
    v2 = _dist3d(landmarks[indices[2]], landmarks[indices[4]], w, h)
    horiz = _dist3d(landmarks[indices[0]], landmarks[indices[3]], w, h)
    return (v1 + v2) / (2.0 * horiz + 1e-6)


def _euler_from_matrix(mat: np.ndarray) -> Tuple[float, float, float]:
    """Extract (yaw, pitch, roll) in degrees from MediaPipe 4x4 transformation matrix."""
    m = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    r02 = m[0, 2]
    r10, r11, r12 = m[1, 0], m[1, 1], m[1, 2]
    r22 = m[2, 2]
    pitch = math.degrees(math.atan2(-r12, math.hypot(r02, r22)))
    yaw = math.degrees(math.atan2(r02, r22))
    roll = math.degrees(math.atan2(r10, r11))
    return -yaw, -pitch, -roll


def _euler_from_pnp(landmarks, w: int, h: int) -> Tuple[float, float, float]:
    """Fallback 3D head pose via cv2.solvePnP on 6 canonical facial landmarks."""
    image_pts = np.array(
        [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in _PNP_LANDMARK_IDX],
        dtype=np.float64,
    )
    focal_length = float(w)
    cam_matrix = np.array(
        [[focal_length, 0.0, w / 2.0], [0.0, focal_length, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(
        _CANONICAL_3D_POINTS, image_pts, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = float(angles[0]), float(angles[1]), float(angles[2])
    return yaw, pitch, roll


def _enhance_low_light_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply adaptive CLAHE on LAB luminance for low-light robustness."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_luma = float(np.mean(l_chan))
    if mean_luma < 105.0:
        l_chan = _CLAHE.apply(l_chan)
        if mean_luma < 65.0:
            gamma = 0.72
            lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
            l_chan = cv2.LUT(l_chan, lut)
        enhanced_bgr = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        return cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Structured Telemetry & Stateful Vision Engine
# ---------------------------------------------------------------------------
@dataclass
class VisionTelemetry:
    frame_bgr: np.ndarray
    ear: float = 0.28
    mar: float = 0.22
    neck_angle: float = 166.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0
    smile_score: float = 0.15
    stress_score: float = 5.0
    is_nodding: bool = False
    gaze_on_screen: bool = True
    face_detected: bool = False
    bbox: Optional[Tuple[int, int, int, int]] = None
    jitter: float = 0.05
    perclos: float = 0.0
    blink_count: int = 0
    microsleep_count: int = 0
    yawn_count: int = 0
    nod_count: int = 0
    backend: str = "mediapipe"

    def as_legacy_tuple(self):
        return (
            self.frame_bgr,
            self.ear,
            self.mar,
            self.neck_angle,
            self.head_yaw,
            self.head_pitch,
            self.head_roll,
            self.smile_score,
            self.is_nodding,
            self.gaze_on_screen,
            self.face_detected,
            self.bbox,
            self.jitter,
        )


class VisionEngine:
    """
    Real-time 3D Computer Vision Engine for Prism.
    Uses MediaPipe FaceLandmarker (478 landmarks + blendshapes + 4x4 pose matrix)
    with adaptive One-Euro filtering, iris gaze tracking, PERCLOS/micro-sleep
    state machines, and an automatic OpenCV Haar fallback if offline.
    """

    def __init__(self):
        self._filters: Dict[str, _OneEuroFilter] = {
            "ear": _OneEuroFilter(min_cutoff=1.8, beta=0.08),
            "mar": _OneEuroFilter(min_cutoff=1.6, beta=0.06),
            "neck_angle": _OneEuroFilter(min_cutoff=1.0, beta=0.03),
            "head_yaw": _OneEuroFilter(min_cutoff=1.2, beta=0.04),
            "head_pitch": _OneEuroFilter(min_cutoff=1.2, beta=0.04),
            "head_roll": _OneEuroFilter(min_cutoff=1.2, beta=0.04),
            "smile": _OneEuroFilter(min_cutoff=1.1, beta=0.03),
            "stress": _OneEuroFilter(min_cutoff=0.8, beta=0.02),
        }
        self._baseline = {
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "ear_open": 0.29,
            "calibrated": False,
        }
        self._last_raw = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "ear": 0.29}

        # Event state machines
        self._eye_closed = False
        self._eye_closed_start: Optional[float] = None
        self._microsleep_latched = False
        self._perclos_window: deque = deque(maxlen=900)

        self._yawn_start: Optional[float] = None
        self._yawn_latched = False

        self._pitch_history: deque = deque(maxlen=24)
        self._last_nod_time: float = 0.0

        self.blink_count = 0
        self.microsleep_count = 0
        self.yawn_count = 0
        self.nod_count = 0

        self._prev_box: Optional[Tuple[int, int, int, int]] = None
        self._prev_pitch: float = 0.0

    def calibrate(self):
        """Lock current neutral head pose and open-eye EAR as baseline."""
        self._baseline["yaw"] = self._last_raw["yaw"]
        self._baseline["pitch"] = self._last_raw["pitch"]
        self._baseline["roll"] = self._last_raw["roll"]
        self._baseline["ear_open"] = max(0.21, self._last_raw["ear"])
        self._baseline["calibrated"] = True

    def reset(self):
        """Reset all temporal filters and event counters."""
        for f in self._filters.values():
            f.reset()
        self._eye_closed = False
        self._eye_closed_start = None
        self._microsleep_latched = False
        self._perclos_window.clear()
        self._yawn_start = None
        self._yawn_latched = False
        self._pitch_history.clear()
        self.blink_count = 0
        self.microsleep_count = 0
        self.yawn_count = 0
        self.nod_count = 0
        self._prev_box = None
        self._prev_pitch = 0.0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        ear_thresh: float = 0.21,
        mar_thresh: float = 0.58,
        posture_thresh: float = 156.0,
        prev_pitch: Optional[float] = None,
        prev_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> VisionTelemetry:
        now = time.monotonic()
        landmarker = _get_face_landmarker()
        if landmarker is not None:
            return self._process_mediapipe(
                landmarker, frame_bgr, ear_thresh, mar_thresh, posture_thresh, prev_box, now
            )
        return self._process_haar_fallback(
            frame_bgr, ear_thresh, mar_thresh, posture_thresh, prev_pitch, prev_box, now
        )

    def _process_mediapipe(
        self,
        landmarker,
        frame_bgr: np.ndarray,
        ear_thresh: float,
        mar_thresh: float,
        posture_thresh: float,
        prev_box: Optional[Tuple[int, int, int, int]],
        now: float,
    ) -> VisionTelemetry:
        import mediapipe as mp

        h, w, _ = frame_bgr.shape
        rgb_enhanced = _enhance_low_light_rgb(frame_bgr)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_enhanced)
        result = landmarker.detect(mp_image)

        telemetry = VisionTelemetry(frame_bgr=frame_bgr, backend="mediapipe")

        if not result.face_landmarks:
            self._draw_hud(frame_bgr, telemetry, ear_thresh, posture_thresh)
            return telemetry

        lms = result.face_landmarks[0]
        blends: Dict[str, float] = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                blends[cat.category_name] = float(cat.score)

        telemetry.face_detected = True

        # Bounding box from landmarks
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        fx = max(0, int(min(xs)))
        fy = max(0, int(min(ys)))
        fw = max(1, int(max(xs)) - fx)
        fh = max(1, int(max(ys)) - fy)
        cur_box = (fx, fy, fw, fh)
        telemetry.bbox = cur_box

        ref_prev_box = prev_box if prev_box is not None else self._prev_box
        if ref_prev_box is not None:
            pfx, pfy, _, _ = ref_prev_box
            disp = math.hypot(fx - pfx, fy - pfy) / max(1, fw)
            telemetry.jitter = float(np.clip(disp * 3.5, 0.02, 1.0))
        self._prev_box = cur_box

        inter_ocular = _dist3d(lms[33], lms[263], w, h) + 1e-6
        face_width = _dist3d(lms[234], lms[454], w, h) + 1e-6

        # 1. Smile & Stress (Duchenne Smile Lock)
        blend_smile = 0.5 * (blends.get("mouthSmileLeft", 0.0) + blends.get("mouthSmileRight", 0.0))
        mouth_w_ratio = _dist3d(lms[61], lms[291], w, h) / face_width
        mouth_cy = 0.5 * (lms[13].y + lms[14].y)
        corners_y = 0.5 * (lms[61].y + lms[291].y)
        corner_lift = max(0.0, (mouth_cy - corners_y) * 14.0)
        geom_smile = min(1.0, max(0.0, (mouth_w_ratio - 0.38) * 4.5 + corner_lift))
        raw_smile = min(1.0, max(blend_smile, 0.65 * blend_smile + 0.35 * geom_smile))
        smile_val = float(np.clip(self._filters["smile"].filter(raw_smile, now), 0.0, 1.0))
        telemetry.smile_score = round(smile_val, 2)

        is_smiling = smile_val > 0.18
        smile_damp = 0.0 if is_smiling else max(0.0, 1.0 - smile_val * 4.5)
        brow_down = 0.5 * (blends.get("browDownLeft", 0.0) + blends.get("browDownRight", 0.0))
        brow_pinch = min(1.0, max(0.0, (0.65 - _dist3d(lms[107], lms[336], w, h) / inter_ocular) * 6.5))
        jaw_press = (
            blends.get("mouthPressLeft", 0.0)
            + blends.get("mouthPressRight", 0.0)
            + blends.get("mouthShrugLower", 0.0)
        ) / 3.0
        frown = 0.5 * (blends.get("mouthFrownLeft", 0.0) + blends.get("mouthFrownRight", 0.0))
        raw_stress = (
            max(2.0, 5.0 - smile_val * 4.0)
            if is_smiling
            else ((0.65 * brow_down + 0.35 * brow_pinch) * 62.0 + jaw_press * 28.0 + frown * 22.0) * smile_damp
        )
        telemetry.stress_score = round(float(np.clip(self._filters["stress"].filter(raw_stress, now), 2.0, 100.0)), 1)

        # 2. True 3D Head Pose (4x4 Matrix with solvePnP fallback)
        if result.facial_transformation_matrixes:
            raw_yaw, raw_pitch, raw_roll = _euler_from_matrix(result.facial_transformation_matrixes[0])
        else:
            raw_yaw, raw_pitch, raw_roll = _euler_from_pnp(lms, w, h)

        self._last_raw["yaw"] = raw_yaw
        self._last_raw["pitch"] = raw_pitch
        self._last_raw["roll"] = raw_roll

        rel_yaw = raw_yaw - self._baseline["yaw"]
        rel_pitch = raw_pitch - self._baseline["pitch"]
        rel_roll = raw_roll - self._baseline["roll"]

        yaw = self._filters["head_yaw"].filter(rel_yaw, now)
        pitch = self._filters["head_pitch"].filter(rel_pitch, now)
        roll = self._filters["head_roll"].filter(rel_roll, now)

        telemetry.head_yaw = round(float(yaw), 1)
        telemetry.head_pitch = round(float(pitch), 1)
        telemetry.head_roll = round(float(roll), 1)

        # 3. Neck / Posture Angle from 3D pitch + cranial drop + forward lean
        face_cy = fy + fh * 0.5
        vertical_ratio = face_cy / max(1, h)
        pitch_drop = max(0.0, pitch) * 1.15
        slouch_drop = max(0.0, (vertical_ratio - 0.48) * 60.0)
        lean_drop = max(0.0, (fh / max(1, h) - 0.48) * 35.0)
        raw_neck = float(np.clip(176.0 - pitch_drop - slouch_drop - lean_drop, 120.0, 179.0))
        telemetry.neck_angle = round(self._filters["neck_angle"].filter(raw_neck, now), 1)

        # 4. Pitch- & Smile-Compensated 3D EAR + Neural Blink Fusion
        ear_l = _calc_3d_ear(lms, _LEFT_EYE_IDX, w, h)
        ear_r = _calc_3d_ear(lms, _RIGHT_EYE_IDX, w, h)
        raw_ear = 0.5 * (ear_l + ear_r)
        self._last_raw["ear"] = raw_ear

        pitch_comp = 1.0 + max(0.0, abs(pitch) - 8.0) * 0.012
        comp_ear = (raw_ear * pitch_comp) + (smile_val * 0.025)
        blink_l = max(0.0, blends.get("eyeBlinkRight", 0.0) - smile_val * 0.16)
        blink_r = max(0.0, blends.get("eyeBlinkLeft", 0.0) - smile_val * 0.16)
        max_blink = max(blink_l, blink_r)
        # Blend neural blink confidence into effective EAR so closed eyelids are unambiguous
        fused_ear = min(comp_ear, max(0.12, self._baseline["ear_open"] * (1.0 - max_blink * 0.65)))
        ear_val = float(np.clip(self._filters["ear"].filter(fused_ear, now), 0.12, 0.42))
        telemetry.ear = round(ear_val, 3)

        eyes_shut = ear_val < ear_thresh or max_blink >= 0.52
        self._perclos_window.append(1 if eyes_shut else 0)
        telemetry.perclos = round(100.0 * sum(self._perclos_window) / max(1, len(self._perclos_window)), 1)

        if eyes_shut:
            if not self._eye_closed:
                self._eye_closed = True
                self._eye_closed_start = now
                self._microsleep_latched = False
            elif self._eye_closed_start is not None and (now - self._eye_closed_start) >= 2.0 and not self._microsleep_latched:
                self.microsleep_count += 1
                self._microsleep_latched = True
        else:
            if self._eye_closed and self._eye_closed_start is not None:
                dur = now - self._eye_closed_start
                if 0.055 <= dur < 0.65:
                    self.blink_count += 1
            self._eye_closed = False
            self._eye_closed_start = None
            self._microsleep_latched = False

        # 5. True 3D MAR & Yawn State Machine
        inner_lip = _dist3d(lms[13], lms[14], w, h)
        outer_lip = _dist3d(lms[0], lms[17], w, h)
        mouth_w = _dist3d(lms[61], lms[291], w, h) + 1e-6
        geom_mar = ((0.65 * inner_lip) + (0.35 * outer_lip)) / mouth_w
        jaw_open = blends.get("jawOpen", 0.0)
        raw_mar = 0.21 if smile_val > 0.45 else max(geom_mar, 0.55 * jaw_open + 0.45 * geom_mar)
        mar_val = float(np.clip(self._filters["mar"].filter(raw_mar, now), 0.14, 0.95))
        telemetry.mar = round(mar_val, 3)

        if mar_val >= mar_thresh and smile_val < 0.40:
            if self._yawn_start is None:
                self._yawn_start = now
                self._yawn_latched = False
            elif (now - self._yawn_start) >= 0.80 and not self._yawn_latched:
                self.yawn_count += 1
                self._yawn_latched = True
        else:
            self._yawn_start = None
            self._yawn_latched = False

        # 6. Nodding Oscillation Detector
        self._pitch_history.append((now, pitch))
        if len(self._pitch_history) >= 8:
            p_vals = [p for t, p in self._pitch_history if now - t <= 1.2]
            if len(p_vals) >= 6 and (max(p_vals) - min(p_vals)) >= 5.5 and (now - self._last_nod_time) >= 1.2:
                telemetry.is_nodding = True
                self.nod_count += 1
                self._last_nod_time = now

        # 7. Iris Gaze + Head Pose Screen Attention
        iris_offset = 0.0
        if len(lms) > 473:
            # Horizontal iris ratio inside left & right eye corners
            l_ratio = (lms[468].x - lms[33].x) / max(1e-4, lms[133].x - lms[33].x)
            r_ratio = (lms[473].x - lms[362].x) / max(1e-4, lms[263].x - lms[362].x)
            iris_offset = abs(0.5 * (l_ratio + r_ratio) - 0.5)
        telemetry.gaze_on_screen = abs(yaw) < 18.0 and abs(pitch) < 20.0 and iris_offset < 0.28

        telemetry.blink_count = self.blink_count
        telemetry.microsleep_count = self.microsleep_count
        telemetry.yawn_count = self.yawn_count
        telemetry.nod_count = self.nod_count

        self._draw_mediapipe_overlay(frame_bgr, lms, w, h, telemetry, ear_thresh, posture_thresh)
        self._draw_hud(frame_bgr, telemetry, ear_thresh, posture_thresh)
        return telemetry

    def _process_haar_fallback(
        self,
        frame_bgr: np.ndarray,
        ear_thresh: float,
        mar_thresh: float,
        posture_thresh: float,
        prev_pitch: Optional[float],
        prev_box: Optional[Tuple[int, int, int, int]],
        now: float,
    ) -> VisionTelemetry:
        """Offline OpenCV Haar Cascade fallback when MediaPipe model is unavailable."""
        h, w, _ = frame_bgr.shape
        gray = _CLAHE.apply(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        telemetry = VisionTelemetry(frame_bgr=frame_bgr, backend="haar_fallback")

        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(90, 90))
        if len(faces) > 0:
            telemetry.face_detected = True
            faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
            fx, fy, fw, fh = (int(v) for v in faces[0])
            cur_box = (fx, fy, fw, fh)
            telemetry.bbox = cur_box

            ref_prev_box = prev_box if prev_box is not None else self._prev_box
            if ref_prev_box is not None:
                pfx, pfy, _, _ = ref_prev_box
                disp = math.hypot(fx - pfx, fy - pfy) / max(1, fw)
                telemetry.jitter = float(np.clip(disp * 3.5, 0.02, 1.0))
            self._prev_box = cur_box

            face_cx = fx + fw / 2.0
            face_cy = fy + fh / 2.0
            raw_yaw = ((face_cx - w / 2.0) / (w * 0.5)) * 35.0

            roi_eyes = gray[fy : fy + int(fh * 0.55), fx : fx + fw]
            eyes = sorted(
                EYE_CASCADE.detectMultiScale(roi_eyes, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20)),
                key=lambda e: e[0],
            )
            raw_roll = 0.0
            if len(eyes) >= 2:
                e1, e2 = eyes[0], eyes[1]
                c1 = (fx + int(e1[0] + e1[2] // 2), fy + int(e1[1] + e1[3] // 2))
                c2 = (fx + int(e2[0] + e2[2] // 2), fy + int(e2[1] + e2[3] // 2))
                raw_ear = float(np.clip((e1[3] / max(1, e1[2]) + e2[3] / max(1, e2[2])) * 0.28, 0.16, 0.34))
                raw_roll = math.degrees(math.atan2(c2[1] - c1[1], max(1, c2[0] - c1[0])))
                eye_col = (16, 245, 180) if raw_ear >= ear_thresh else (30, 60, 255)
                cv2.circle(frame_bgr, c1, 5, eye_col, -1)
                cv2.circle(frame_bgr, c2, 5, eye_col, -1)
            elif len(eyes) == 1:
                raw_ear = 0.23
            else:
                raw_ear = 0.17

            roi_mouth = gray[fy + int(fh * 0.55) : fy + fh, fx : fx + fw]
            smiles = SMILE_CASCADE.detectMultiScale(roi_mouth, scaleFactor=1.4, minNeighbors=7, minSize=(25, 20))
            if len(smiles) > 0:
                _, _, sw, sh = smiles[0]
                raw_mar = float(np.clip((sh / max(1, sw)) * 1.1, 0.18, 0.72))
                telemetry.smile_score = round(float(np.clip(sw / (fw * 0.5), 0.25, 0.95)), 2)
            else:
                raw_mar = 0.21
                telemetry.smile_score = 0.15

            vertical_ratio = face_cy / max(1, h)
            raw_pitch = (vertical_ratio - 0.45) * 50.0
            ref_prev_pitch = prev_pitch if prev_pitch is not None else self._prev_pitch
            if 2.5 <= abs(raw_pitch - ref_prev_pitch) <= 14.0:
                telemetry.is_nodding = True
            self._prev_pitch = raw_pitch

            neck_penalty = max(0.0, (vertical_ratio - 0.46) * 75.0) + max(0.0, (fh / max(1, h) - 0.45) * 40.0)
            raw_neck = float(np.clip(176.0 - neck_penalty, 128.0, 179.0))

            telemetry.ear = round(self._filters["ear"].filter(raw_ear, now), 3)
            telemetry.mar = round(self._filters["mar"].filter(raw_mar, now), 3)
            telemetry.neck_angle = round(self._filters["neck_angle"].filter(raw_neck, now), 1)
            telemetry.head_yaw = round(self._filters["head_yaw"].filter(raw_yaw, now), 1)
            telemetry.head_pitch = round(self._filters["head_pitch"].filter(raw_pitch, now), 1)
            telemetry.head_roll = round(self._filters["head_roll"].filter(raw_roll, now), 1)
            telemetry.gaze_on_screen = abs(telemetry.head_yaw) < 18.0

            box_col = (16, 245, 180) if telemetry.neck_angle >= posture_thresh else (0, 140, 255)
            self._draw_corner_box(frame_bgr, fx, fy, fw, fh, box_col)

        self._draw_hud(frame_bgr, telemetry, ear_thresh, posture_thresh)
        return telemetry

    @staticmethod
    def _draw_corner_box(frame_bgr: np.ndarray, fx: int, fy: int, fw: int, fh: int, color: Tuple[int, int, int]):
        c_len = min(22, max(8, fw // 4))
        t = 2
        cv2.line(frame_bgr, (fx, fy), (fx + c_len, fy), color, t)
        cv2.line(frame_bgr, (fx, fy), (fx, fy + c_len), color, t)
        cv2.line(frame_bgr, (fx + fw, fy), (fx + fw - c_len, fy), color, t)
        cv2.line(frame_bgr, (fx + fw, fy), (fx + fw, fy + c_len), color, t)
        cv2.line(frame_bgr, (fx, fy + fh), (fx + c_len, fy + fh), color, t)
        cv2.line(frame_bgr, (fx, fy + fh), (fx, fy + fh - c_len), color, t)
        cv2.line(frame_bgr, (fx + fw, fy + fh), (fx + fw - c_len, fy + fh), color, t)
        cv2.line(frame_bgr, (fx + fw, fy + fh), (fx + fw, fy + fh - c_len), color, t)

    def _draw_mediapipe_overlay(
        self,
        frame_bgr: np.ndarray,
        lms,
        w: int,
        h: int,
        telemetry: VisionTelemetry,
        ear_thresh: float,
        posture_thresh: float,
    ):
        fx, fy, fw, fh = telemetry.bbox
        box_col = (16, 245, 180) if telemetry.neck_angle >= posture_thresh else (0, 140, 255)
        self._draw_corner_box(frame_bgr, fx, fy, fw, fh, box_col)

        # Eye contours & iris centers
        eye_col = (16, 245, 180) if telemetry.ear >= ear_thresh else (30, 60, 255)
        for eye_idx in (_LEFT_EYE_IDX, _RIGHT_EYE_IDX):
            pts = np.array([(int(lms[i].x * w), int(lms[i].y * h)) for i in eye_idx], dtype=np.int32)
            cv2.polylines(frame_bgr, [pts], isClosed=True, color=eye_col, thickness=1, lineType=cv2.LINE_AA)
        if len(lms) > 473:
            for iris_idx in (468, 473):
                cx, cy = int(lms[iris_idx].x * w), int(lms[iris_idx].y * h)
                cv2.circle(frame_bgr, (cx, cy), 2, (255, 230, 120), -1, lineType=cv2.LINE_AA)

        # Mouth contour
        mouth_pts = np.array(
            [(int(lms[i].x * w), int(lms[i].y * h)) for i in (61, 13, 291, 14)],
            dtype=np.int32,
        )
        cv2.polylines(frame_bgr, [mouth_pts], isClosed=True, color=(255, 200, 0), thickness=1, lineType=cv2.LINE_AA)

        # Forehead-to-sternum posture vector
        nose_x, nose_y = int(lms[1].x * w), int(lms[1].y * h)
        cv2.line(frame_bgr, (nose_x, fy), (nose_x, min(h - 1, fy + fh + 20)), (110, 231, 150), 1, lineType=cv2.LINE_AA)

    @staticmethod
    def _draw_hud(frame_bgr: np.ndarray, telemetry: VisionTelemetry, ear_thresh: float, posture_thresh: float):
        _, w, _ = frame_bgr.shape
        hud_bg = (12, 26, 16)
        cv2.rectangle(frame_bgr, (8, 8), (w - 8, 76), hud_bg, -1)
        cv2.rectangle(frame_bgr, (8, 8), (w - 8, 76), (45, 110, 65), 1)

        engaged = telemetry.face_detected and telemetry.ear >= ear_thresh and telemetry.neck_angle >= posture_thresh
        status_tag = (
            "ACTIVE ENGAGEMENT"
            if engaged
            else ("NO FACE DETECTED" if not telemetry.face_detected else "ATTENTION/POSTURE DRIFT")
        )
        tag_col = (16, 245, 180) if engaged else (50, 160, 255)

        cv2.putText(
            frame_bgr,
            f"EAR: {telemetry.ear:.2f} | MAR: {telemetry.mar:.2f} | Neck: {telemetry.neck_angle:.1f}deg | Yaw: {telemetry.head_yaw:+.1f}deg",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            f"STATUS: {status_tag} | ENGINE: {telemetry.backend.upper()} | RAM-ONLY",
            (18, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            tag_col,
            1,
            cv2.LINE_AA,
        )


# Default singleton for functional API compatibility
_DEFAULT_ENGINE = VisionEngine()


def process_frame_cv(
    frame_bgr,
    ear_thresh=0.21,
    mar_thresh=0.58,
    posture_thresh=156.0,
    prev_pitch=0.0,
    prev_box=None,
):
    """
    Backward-compatible real-time CV entry point.
    Processes a BGR frame in volatile RAM and returns the annotated frame
    plus 12 geometric & cognitive telemetry values.
    """
    telemetry = _DEFAULT_ENGINE.process_frame(
        frame_bgr,
        ear_thresh=ear_thresh,
        mar_thresh=mar_thresh,
        posture_thresh=posture_thresh,
        prev_pitch=prev_pitch,
        prev_box=prev_box,
    )
    return telemetry.as_legacy_tuple()
