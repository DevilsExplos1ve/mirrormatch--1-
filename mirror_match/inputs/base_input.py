"""
The input abstraction every backend implements.

    BaseInput
      |-- KeyboardInput   (always available, used as fallback)
      |-- WebcamInput     (OpenCV + MediaPipe pose -> MotionRecognizer)
      +-- ArduinoInput    (future: IMU gloves over USB serial)

The game never imports OpenCV, MediaPipe or pyserial - it only ever asks an
`InputManager` for a list of `ActionEvent`s.
"""

from __future__ import annotations

from typing import List

from .actions import ActionEvent


class BaseInput:
    """Interface for a source of standardised action events."""

    #: short identifier used in debug overlays and on events
    name: str = "base"

    def __init__(self) -> None:
        self.available: bool = False
        self.status_message: str = ""
        self._events: List[ActionEvent] = []

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> bool:
        """
        Initialise the device.  Must never raise: return False and set
        `status_message` when the hardware is missing so the game can fall
        back to the keyboard.
        """
        self.available = True
        return True

    def stop(self) -> None:
        """Release the device.  Must be safe to call more than once."""
        self.available = False

    # -- per frame ---------------------------------------------------------
    def update(self, dt: float) -> None:
        """Sample the device.  Called once per game frame."""

    def poll(self) -> List[ActionEvent]:
        """Return and clear the events produced since the last call."""
        events, self._events = self._events, []
        return events

    # -- helpers for subclasses -------------------------------------------
    def emit(self, event: ActionEvent) -> None:
        self._events.append(event)

    # -- optional extras ---------------------------------------------------
    def get_debug_info(self) -> dict:
        """Values shown by the F2 debug overlay."""
        return {"backend": self.name, "available": self.available}

    def get_debug_surface(self):
        """
        Optional pygame.Surface preview (the webcam panel).  Returning None
        simply means "this backend has nothing to show".
        """
        return None

    # -- calibration (only meaningful for motion backends) -----------------
    def needs_calibration(self) -> bool:
        return False

    def start_calibration(self) -> None:
        pass

    def calibration_progress(self) -> float:
        """0..1 - the game shows a progress bar during the CALIBRATION state."""
        return 1.0

    def is_calibrated(self) -> bool:
        return True

    def calibration_hint(self) -> str:
        return ""

    # -- niceties ----------------------------------------------------------
    def last_action_text(self) -> str:
        return ""

    def last_confidence(self) -> float:
        return 0.0

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<{self.__class__.__name__} name={self.name} available={self.available}>"


class NullInput(BaseInput):
    """A backend that does nothing - handy as a placeholder."""

    name = "null"

    def start(self) -> bool:
        self.available = False
        self.status_message = "no input backend"
        return False
