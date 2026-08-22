"""
WebcamInput - camera backend.

    OpenCV capture (worker thread)
        -> PoseDetector (MediaPipe)
            -> MotionRecognizer
                -> ActionEvent queue  --(main thread)-->  InputManager -> Game

Why a thread?
-------------
Grabbing a frame and running pose estimation costs 15-30 ms.  Doing that in
the Pygame loop would drop the game to ~30 FPS.  The worker thread runs as
fast as the camera allows while the game keeps its 60 FPS and simply drains
a queue every frame.

Everything here degrades gracefully: no OpenCV, no camera, no MediaPipe or a
denied camera permission all result in `available = False` plus a readable
`status_message`, never an exception.
"""

from __future__ import annotations

from typing import Optional
import queue
import threading
import time

from .. import settings
from .actions import ActionEvent
from .base_input import BaseInput
from .motion_recognizer import MotionRecognizer
from .pose_detector import PoseDetector, SKELETON_BONES

try:  # OpenCV is optional
    import cv2

    CV2_AVAILABLE = True
    CV2_ERROR = ""
except Exception as exc:  # pragma: no cover
    cv2 = None
    CV2_AVAILABLE = False
    CV2_ERROR = str(exc)

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

# How long start() waits for the worker to report whether pose detection is up.
POSE_INIT_TIMEOUT = 4.0


class WebcamInput(BaseInput):
    name = "webcam"

    def __init__(self, camera_index: int = settings.WEBCAM_INDEX) -> None:
        super().__init__()
        self.camera_index = camera_index
        self.recognizer = MotionRecognizer()
        self.detector: Optional[PoseDetector] = None

        self._capture = None
        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()
        # Set by the worker once it has finished initialising pose detection.
        self._pose_ready = threading.Event()
        # NOTE: deliberately NOT called `_events` - that name belongs to
        # BaseInput's plain list, which `poll()` swaps out every frame.
        self._event_queue: "queue.Queue[ActionEvent]" = queue.Queue(maxsize=64)
        self._lock = threading.Lock()

        # Shared with the worker thread (guarded by _lock).
        self._latest_rgb = None          # small RGB frame for the preview
        self._latest_points = {}         # landmark name -> (x, y) in 0..1, mirrored
        self._frame_id = 0

        self._panel_surface = None
        self._panel_frame_id = -1
        self.pose_enabled = False
        self.worker_fps = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> bool:
        if not CV2_AVAILABLE:
            self.available = False
            self.status_message = "WEBCAM NOT FOUND (OpenCV missing)"
            return False

        try:
            # CAP_DSHOW opens much faster on Windows; ignored elsewhere.
            backend = getattr(cv2, "CAP_DSHOW", 0)
            self._capture = cv2.VideoCapture(self.camera_index, backend)
            if not self._capture or not self._capture.isOpened():
                self._capture = cv2.VideoCapture(self.camera_index)
            if not self._capture or not self._capture.isOpened():
                raise RuntimeError("camera could not be opened")

            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.WEBCAM_WIDTH)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.WEBCAM_HEIGHT)
            self._capture.set(cv2.CAP_PROP_FPS, settings.WEBCAM_TARGET_FPS)

            ok, _ = self._capture.read()
            if not ok:
                raise RuntimeError("camera opened but returned no frames")
        except Exception as exc:
            self.status_message = f"WEBCAM NOT FOUND ({exc})"
            self.available = False
            self._release_capture()
            return False

        # The pose detector is created *inside* the worker thread (see
        # `_worker`): MediaPipe graphs are not thread-safe, so the object is
        # created, used and destroyed by one thread only.
        self.available = True
        self.status_message = "starting pose detection..."
        self._running.set()
        self._thread = threading.Thread(target=self._worker, name="webcam", daemon=True)
        self._thread.start()
        # Give the worker a moment so the menu can report the real status.
        self._pose_ready.wait(POSE_INIT_TIMEOUT)
        return True

    def stop(self) -> None:
        """Ask the worker to finish; it closes the detector itself."""
        self._running.clear()
        worker_finished = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            worker_finished = not self._thread.is_alive()
            self._thread = None
        if worker_finished:
            self._release_capture()
        self.available = False

    def _release_capture(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:  # pragma: no cover
                pass
            self._capture = None

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------
    def _worker(self) -> None:
        # 1. Initialise pose detection (owned by this thread from here on).
        try:
            self.detector = PoseDetector()
        except Exception as exc:  # pragma: no cover - defensive
            self.detector = None
            self.status_message = f"pose init failed: {exc}"

        self.pose_enabled = bool(self.detector and self.detector.available)
        if self.pose_enabled:
            self.status_message = f"webcam ready ({self.detector.api})"
        elif self.detector is not None:
            # Camera works, pose estimation does not: still show the preview.
            self.status_message = self.detector.error or "MediaPipe unavailable"
        self._pose_ready.set()

        # 2. Capture / detect / recognise loop.
        frame_times = []
        while self._running.is_set():
            try:
                ok, frame_bgr = self._capture.read()
            except Exception:  # pragma: no cover - camera unplugged
                ok, frame_bgr = False, None

            if not ok or frame_bgr is None:
                time.sleep(0.02)
                continue

            # RAW (un-mirrored) RGB goes to MediaPipe so that its LEFT/RIGHT
            # labels match the player's real left/right hand.
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            pose_frame = None
            if self.pose_enabled and self.detector is not None:
                pose_frame = self.detector.process(rgb)
                for event in self.recognizer.update(pose_frame):
                    try:
                        self._event_queue.put_nowait(event)
                    except queue.Full:
                        pass

            # The preview is mirrored (selfie view) - only for display.
            preview = cv2.flip(rgb, 1)
            points = {}
            if pose_frame is not None and pose_frame.detected:
                for key, lm in pose_frame.landmarks.items():
                    # Mirror the x coordinate to match the flipped preview.
                    points[key] = (1.0 - lm.x, lm.y, lm.visibility)

            with self._lock:
                self._latest_rgb = preview
                self._latest_points = points
                self._frame_id += 1

            now = time.perf_counter()
            frame_times.append(now)
            if len(frame_times) > 30:
                frame_times.pop(0)
            if len(frame_times) > 1:
                span = frame_times[-1] - frame_times[0]
                self.worker_fps = (len(frame_times) - 1) / span if span > 0 else 0.0

        # 3. Shut pose detection down on the same thread that created it.
        if self.detector is not None:
            self.detector.close()
            self.detector = None
        self.pose_enabled = False

    # ------------------------------------------------------------------
    # Main thread
    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        """Drain the worker queue into this backend's event list."""
        if not self.available:
            return
        while True:
            try:
                self.emit(self._event_queue.get_nowait())
            except queue.Empty:
                break

    # -- calibration -------------------------------------------------------
    def needs_calibration(self) -> bool:
        return self.available and self.pose_enabled

    def start_calibration(self) -> None:
        self.recognizer.start_calibration()

    def calibration_progress(self) -> float:
        return self.recognizer.calibration_progress()

    def is_calibrated(self) -> bool:
        return self.recognizer.calibrated

    def calibration_hint(self) -> str:
        return self.recognizer.calibration_hint

    # -- debug -------------------------------------------------------------
    def last_action_text(self) -> str:
        return str(self.recognizer.last_action)

    def last_confidence(self) -> float:
        return self.recognizer.last_confidence

    def get_debug_info(self) -> dict:
        info = {
            "backend": self.name,
            "available": self.available,
            "pose": "on" if self.pose_enabled else "off",
            "cam fps": round(self.worker_fps, 1),
            "action": self.last_action_text(),
            "confidence": round(self.last_confidence(), 2),
        }
        info.update(self.recognizer.debug)
        return info

    def get_debug_surface(self):
        """
        Build (or reuse) a Pygame surface with the mirrored camera image and
        the detected skeleton drawn on top.  Only rebuilt when the worker
        produced a new frame, so it costs almost nothing per game frame.
        """
        import pygame  # local import keeps this module importable head-less

        with self._lock:
            frame = self._latest_rgb
            points = dict(self._latest_points)
            frame_id = self._frame_id

        if frame is None or np is None:
            return self._panel_surface

        if frame_id != self._panel_frame_id:
            self._panel_frame_id = frame_id
            try:
                # numpy array is (h, w, 3); Pygame wants (w, h, 3).
                surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
                surface = pygame.transform.smoothscale(
                    surface, (settings.WEBCAM_PANEL_WIDTH, settings.WEBCAM_PANEL_HEIGHT))
            except Exception:  # pragma: no cover - odd frame formats
                return self._panel_surface

            self._draw_skeleton(pygame, surface, points)
            self._panel_surface = surface

        return self._panel_surface

    @staticmethod
    def _draw_skeleton(pygame, surface, points) -> None:
        if not points:
            return
        w, h = surface.get_size()

        def to_px(key):
            p = points.get(key)
            if p is None or p[2] < 0.3:
                return None
            return int(p[0] * w), int(p[1] * h)

        for a, b in SKELETON_BONES:
            pa, pb = to_px(a), to_px(b)
            if pa and pb:
                pygame.draw.line(surface, (0, 255, 200), pa, pb, 2)

        for key in points:
            p = to_px(key)
            if p:
                colour = (255, 90, 140) if "wrist" in key else (255, 235, 120)
                pygame.draw.circle(surface, colour, p, 4)
