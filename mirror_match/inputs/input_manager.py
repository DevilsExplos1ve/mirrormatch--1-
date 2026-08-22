"""
InputManager - the single object the game talks to.

The game asks for events; it never knows (or cares) whether they came from a
keyboard, a webcam or a pair of Arduino gloves::

    manager = InputManager.build(mode="auto")
    manager.start()
    ...
    manager.update(dt)
    for event in manager.poll():
        handle(event.action)

The keyboard backend is always attached, so the game is playable even when
the camera or MediaPipe is missing.
"""

from __future__ import annotations

from typing import List, Optional

from .actions import Action, ActionEvent
from .base_input import BaseInput
from .keyboard_input import KeyboardInput


class InputManager:
    def __init__(self, backends: Optional[List[BaseInput]] = None) -> None:
        self.backends: List[BaseInput] = list(backends or [])
        self.last_event: Optional[ActionEvent] = None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def build(cls, mode: str = "auto", port: str = "COM5",
              camera_index: int = 0) -> "InputManager":
        """
        mode:
            "auto"     - keyboard + webcam if a camera is present
            "keyboard" - keyboard only (fastest start-up, great for testing)
            "webcam"   - keyboard + webcam (webcam required)
            "arduino"  - keyboard + Arduino gloves (future hardware)
        """
        backends: List[BaseInput] = [KeyboardInput()]

        if mode in ("auto", "webcam"):
            # Imported lazily so that a broken OpenCV/MediaPipe install can
            # never stop the game from starting.
            try:
                from .webcam_input import WebcamInput

                backends.append(WebcamInput(camera_index=camera_index))
            except Exception as exc:  # pragma: no cover
                print(f"[input] webcam backend unavailable: {exc}")
        elif mode == "arduino":
            try:
                from .arduino_input import ArduinoInput

                backends.append(ArduinoInput(port=port))
            except Exception as exc:  # pragma: no cover
                print(f"[input] arduino backend unavailable: {exc}")

        return cls(backends)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        for backend in self.backends:
            try:
                ok = backend.start()
            except Exception as exc:  # pragma: no cover - defensive
                ok = False
                backend.available = False
                backend.status_message = f"failed to start: {exc}"
            if not ok:
                print(f"[input] {backend.name}: {backend.status_message}")

    def stop(self) -> None:
        for backend in self.backends:
            try:
                backend.stop()
            except Exception:  # pragma: no cover
                pass

    # ------------------------------------------------------------------
    # Per frame
    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        for backend in self.backends:
            if backend.available:
                try:
                    backend.update(dt)
                except Exception as exc:  # pragma: no cover
                    backend.available = False
                    backend.status_message = f"error: {exc}"

    def poll(self) -> List[ActionEvent]:
        """Merged, time-ordered events from every active backend."""
        events: List[ActionEvent] = []
        for backend in self.backends:
            if backend.available:
                events.extend(backend.poll())
        events.sort(key=lambda e: e.timestamp)
        if events:
            self.last_event = events[-1]
        return events

    # ------------------------------------------------------------------
    # Backend queries
    # ------------------------------------------------------------------
    @property
    def motion_backend(self) -> Optional[BaseInput]:
        """The non-keyboard backend, if any (webcam or arduino)."""
        for backend in self.backends:
            if backend.name != "keyboard":
                return backend
        return None

    def get(self, name: str) -> Optional[BaseInput]:
        for backend in self.backends:
            if backend.name == name:
                return backend
        return None

    @property
    def motion_available(self) -> bool:
        backend = self.motion_backend
        return bool(backend and backend.available)

    @property
    def motion_status(self) -> str:
        backend = self.motion_backend
        if backend is None:
            return "KEYBOARD ONLY"
        if not backend.available:
            return backend.status_message or "WEBCAM NOT FOUND"
        return backend.status_message

    # ------------------------------------------------------------------
    # Calibration (delegated to the motion backend)
    # ------------------------------------------------------------------
    def needs_calibration(self) -> bool:
        backend = self.motion_backend
        return bool(backend and backend.available and backend.needs_calibration())

    def start_calibration(self) -> None:
        backend = self.motion_backend
        if backend and backend.available:
            backend.start_calibration()

    def calibration_progress(self) -> float:
        backend = self.motion_backend
        return backend.calibration_progress() if backend else 1.0

    def is_calibrated(self) -> bool:
        backend = self.motion_backend
        return backend.is_calibrated() if backend else True

    def calibration_hint(self) -> str:
        backend = self.motion_backend
        return backend.calibration_hint() if backend else ""

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------
    def get_debug_surface(self):
        backend = self.motion_backend
        return backend.get_debug_surface() if backend else None

    def get_debug_info(self) -> dict:
        info = {}
        for backend in self.backends:
            try:
                info[backend.name] = backend.get_debug_info()
            except Exception:  # pragma: no cover
                info[backend.name] = {"error": "debug failed"}
        return info

    def detected_action_text(self) -> str:
        backend = self.motion_backend
        if backend and backend.available:
            return backend.last_action_text()
        keyboard = self.get("keyboard")
        return keyboard.last_action_text() if keyboard else str(Action.IDLE)

    def detected_confidence(self) -> float:
        backend = self.motion_backend
        if backend and backend.available:
            return backend.last_confidence()
        keyboard = self.get("keyboard")
        return keyboard.last_confidence() if keyboard else 0.0
