"""
PoseDetector - a thin, replaceable wrapper around MediaPipe Pose.

Responsibility: turn a camera frame into a `PoseFrame` (a handful of named
landmarks in normalised image coordinates).  Nothing else in the project
imports MediaPipe, so swapping this for another pose backend (or for the
Arduino gloves) touches exactly one file.

TWO MEDIAPIPE GENERATIONS ARE SUPPORTED
---------------------------------------
* **Legacy Solutions API** (`mediapipe 0.10.x`, `mp.solutions.pose`)
  - nothing to download, works out of the box.  This is what
    `requirements.txt` installs.
* **Tasks API** (`mediapipe >= 1.0`, `PoseLandmarker`) - the Solutions API was
  removed there, so this file falls back to the Tasks API.  It needs a model
  file; run `python download_model.py` once and it lands in
  `mirror_match/assets/models/`.

Whichever is present is picked automatically; if neither works the game
simply runs on the keyboard.

IMPORTANT - MIRRORING
---------------------
MediaPipe is trained on normal (non-mirrored) images.  If we fed it a
selfie-mirrored frame it would happily label the player's *left* hand as
"right".  So we always run detection on the RAW frame (labels stay
anatomically correct) and only mirror the image when we *draw* the preview.
The drawing code flips the x coordinate with `1 - x`.

Consequence for dodges: in a raw camera frame the player moving physically
to their own LEFT makes their body move to the *right* of the image
(x increases).  `MotionRecognizer` handles that conversion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import os
import time

# MediaPipe is optional: the game must still run without it.
try:  # pragma: no cover - depends on the local environment
    import mediapipe as mp

    MEDIAPIPE_AVAILABLE = True
    MEDIAPIPE_ERROR = ""
except Exception as exc:  # pragma: no cover
    mp = None
    MEDIAPIPE_AVAILABLE = False
    MEDIAPIPE_ERROR = str(exc)


# The landmarks we actually care about.  The indices are MediaPipe's standard
# 33-point body topology and are identical in both API generations.
LANDMARK_INDICES = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_index": 19,
    "right_index": 20,
    "left_hip": 23,
    "right_hip": 24,
}

# Bones drawn in the debug panel (pairs of landmark keys).
SKELETON_BONES = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_index"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_index"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
)

# Where `download_model.py` puts the Tasks API model.
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "models")
MODEL_FILENAMES = ("pose_landmarker_lite.task", "pose_landmarker_full.task",
                   "pose_landmarker_heavy.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")


def find_model_path() -> Optional[str]:
    """Locate a PoseLandmarker model file (env var wins, then assets/models)."""
    env_path = os.environ.get("MIRROR_MATCH_POSE_MODEL")
    if env_path and os.path.exists(env_path):
        return env_path
    for name in MODEL_FILENAMES:
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            return path
    return None


@dataclass
class Landmark:
    """One body point in normalised image space (0..1, origin top-left)."""

    x: float
    y: float
    z: float = 0.0
    visibility: float = 0.0


@dataclass
class PoseFrame:
    """A single detection result."""

    timestamp: float = field(default_factory=time.perf_counter)
    landmarks: Dict[str, Landmark] = field(default_factory=dict)
    detected: bool = False

    # -- convenience helpers used by the recognizer ------------------------
    def get(self, name: str) -> Optional[Landmark]:
        return self.landmarks.get(name)

    def has(self, *names: str, min_visibility: float = 0.5) -> bool:
        for name in names:
            lm = self.landmarks.get(name)
            if lm is None or lm.visibility < min_visibility:
                return False
        return True

    def midpoint(self, a: str, b: str) -> Optional[Tuple[float, float]]:
        la, lb = self.landmarks.get(a), self.landmarks.get(b)
        if la is None or lb is None:
            return None
        return ((la.x + lb.x) * 0.5, (la.y + lb.y) * 0.5)

    def shoulder_width(self) -> float:
        """Scale reference: everything is measured in shoulder widths."""
        ls, rs = self.landmarks.get("left_shoulder"), self.landmarks.get("right_shoulder")
        if ls is None or rs is None:
            return 0.0
        return max(abs(ls.x - rs.x), 1e-4)


class PoseDetector:
    """Runs MediaPipe pose estimation on RGB frames coming from OpenCV."""

    def __init__(self, model_complexity: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5) -> None:
        self.available = False
        self.error = ""
        self.api = "none"              # "solutions" | "tasks"
        self._pose = None              # legacy Solutions object
        self._landmarker = None        # Tasks API object
        self._frame_index = 0

        if not MEDIAPIPE_AVAILABLE:
            self.error = f"MediaPipe unavailable: {MEDIAPIPE_ERROR}"
            return

        if self._init_solutions(model_complexity, min_detection_confidence,
                                min_tracking_confidence):
            return
        self._init_tasks(min_detection_confidence, min_tracking_confidence)

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------
    def _init_solutions(self, model_complexity: int, detection_conf: float,
                        tracking_conf: float) -> bool:
        """MediaPipe 0.10.x - no model file needed."""
        solutions = getattr(mp, "solutions", None)
        if solutions is None or not hasattr(solutions, "pose"):
            return False
        try:
            self._pose = solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=model_complexity,
                smooth_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=detection_conf,
                min_tracking_confidence=tracking_conf,
            )
            self.api = "solutions"
            self.available = True
            return True
        except Exception as exc:  # pragma: no cover - library specific
            self.error = f"MediaPipe Solutions init failed: {exc}"
            self._pose = None
            return False

    def _init_tasks(self, detection_conf: float, tracking_conf: float) -> bool:
        """MediaPipe >= 1.0 - needs `pose_landmarker_*.task`."""
        model_path = find_model_path()
        if model_path is None:
            self.error = ("Pose model missing - run:  python download_model.py "
                          "(MediaPipe 1.x needs pose_landmarker_lite.task)")
            return False
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=detection_conf,
                min_pose_presence_confidence=detection_conf,
                min_tracking_confidence=tracking_conf,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
            self.api = "tasks"
            self.available = True
            return True
        except Exception as exc:  # pragma: no cover - library specific
            self.error = f"MediaPipe Tasks init failed: {exc}"
            self._landmarker = None
            return False

    # ------------------------------------------------------------------
    def process(self, rgb_frame) -> PoseFrame:
        """
        `rgb_frame` must be a RAW (not mirrored) RGB numpy array.
        Returns a PoseFrame - `detected` is False when nobody was found.
        """
        frame = PoseFrame()
        if not self.available or rgb_frame is None:
            return frame

        try:
            if self.api == "solutions":
                raw_landmarks = self._process_solutions(rgb_frame)
            else:
                raw_landmarks = self._process_tasks(rgb_frame)
        except Exception:  # pragma: no cover - never crash the worker thread
            return frame

        if not raw_landmarks:
            return frame

        for key, index in LANDMARK_INDICES.items():
            if index >= len(raw_landmarks):
                continue
            lm = raw_landmarks[index]
            # The Tasks API sometimes leaves `visibility` at 0; fall back to
            # `presence` (and finally to 1.0) so the gate below still works.
            visibility = float(getattr(lm, "visibility", 0.0) or 0.0)
            if visibility <= 0.0:
                visibility = float(getattr(lm, "presence", 0.0) or 0.0) or 1.0
            frame.landmarks[key] = Landmark(
                x=float(lm.x), y=float(lm.y), z=float(getattr(lm, "z", 0.0)),
                visibility=visibility,
            )
        frame.detected = bool(frame.landmarks)
        return frame

    def _process_solutions(self, rgb_frame):
        result = self._pose.process(rgb_frame)
        if not result or not result.pose_landmarks:
            return None
        return result.pose_landmarks.landmark

    def _process_tasks(self, rgb_frame):
        import numpy as np

        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=np.ascontiguousarray(rgb_frame))
        # VIDEO mode needs a monotonically increasing timestamp in ms.
        self._frame_index += 1
        timestamp_ms = int(self._frame_index * 1000 / 30)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result or not result.pose_landmarks:
            return None
        return result.pose_landmarks[0]

    # ------------------------------------------------------------------
    def close(self) -> None:
        for obj in (self._pose, self._landmarker):
            if obj is not None:
                try:
                    obj.close()
                except Exception:  # pragma: no cover
                    pass
        self._pose = None
        self._landmarker = None
        self.available = False
