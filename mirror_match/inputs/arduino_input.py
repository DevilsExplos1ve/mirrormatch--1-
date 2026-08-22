"""
ArduinoInput - placeholder for the future sensor-glove hardware.

    MPU6050 / IMU gloves  ->  Arduino UNO Q  ->  USB serial  ->  this class

The class is fully wired into the InputManager already; it is only inactive
because there is no board attached yet.  Two integration levels are
supported so you can pick whichever fits your firmware:

1. **Firmware classifies the motion** (recommended for a first version).
   The board sends one line per gesture, e.g.::

       LEFT_PUNCH 0.93
       BLOCK 1.0
       DODGE_RIGHT 0.71

   `_parse_line()` already understands that format - nothing else to write.

2. **Firmware streams raw IMU samples**, e.g.::

       RAW,left,ax,ay,az,gx,gy,gz

   In that case convert the sample into the same normalised metrics the
   webcam pipeline produces and feed them to a recognizer, exactly like
   `MotionRecognizer` does for landmarks.  The game does not change.

Run the game with `--input arduino --port COM5` once the hardware exists.
"""

from __future__ import annotations

from typing import Optional

from .actions import Action, ActionEvent
from .base_input import BaseInput

try:  # pyserial is optional - the game must run without it
    import serial  # type: ignore

    SERIAL_AVAILABLE = True
    SERIAL_ERROR = ""
except Exception as exc:  # pragma: no cover
    serial = None
    SERIAL_AVAILABLE = False
    SERIAL_ERROR = str(exc)


# Text the firmware may send -> standardised action.
ACTION_BY_NAME = {
    "LEFT_PUNCH": Action.LEFT_PUNCH,
    "L_PUNCH": Action.LEFT_PUNCH,
    "RIGHT_PUNCH": Action.RIGHT_PUNCH,
    "R_PUNCH": Action.RIGHT_PUNCH,
    "BLOCK": Action.BLOCK,
    "DODGE_LEFT": Action.DODGE_LEFT,
    "DODGE_RIGHT": Action.DODGE_RIGHT,
    "IDLE": Action.IDLE,
    "NONE": Action.NONE,
}


class ArduinoInput(BaseInput):
    name = "arduino"

    def __init__(self, port: str = "COM5", baudrate: int = 115200) -> None:
        super().__init__()
        self.port = port
        self.baudrate = baudrate
        self._serial = None
        self._buffer = ""
        self._last_action = Action.IDLE
        self._last_confidence = 0.0

    # ------------------------------------------------------------------
    def start(self) -> bool:
        if not SERIAL_AVAILABLE:
            self.available = False
            self.status_message = f"pyserial missing ({SERIAL_ERROR})"
            return False
        try:
            self._serial = serial.Serial(self.port, self.baudrate, timeout=0)
        except Exception as exc:
            self.available = False
            self.status_message = f"ARDUINO NOT FOUND on {self.port} ({exc})"
            self._serial = None
            return False

        self.available = True
        self.status_message = f"arduino on {self.port}"
        return True

    def stop(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:  # pragma: no cover
                pass
            self._serial = None
        self.available = False

    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        """Non-blocking read; every complete line becomes an ActionEvent."""
        if not self.available or self._serial is None:
            return
        try:
            waiting = self._serial.in_waiting
            if waiting:
                self._buffer += self._serial.read(waiting).decode("utf-8", "ignore")
        except Exception:  # pragma: no cover - cable pulled out mid-game
            self.available = False
            self.status_message = "arduino disconnected"
            return

        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            event = self._parse_line(line.strip())
            if event is not None:
                self._last_action = event.action
                self._last_confidence = event.confidence
                self.emit(event)

    def _parse_line(self, line: str) -> Optional[ActionEvent]:
        """`"RIGHT_PUNCH 0.87"` -> ActionEvent(RIGHT_PUNCH, 0.87)."""
        if not line or line.startswith("#"):
            return None
        parts = line.replace(",", " ").split()
        action = ACTION_BY_NAME.get(parts[0].upper())
        if action is None or action in (Action.NONE, Action.IDLE):
            return None
        confidence = 1.0
        if len(parts) > 1:
            try:
                confidence = max(0.0, min(1.0, float(parts[1])))
            except ValueError:
                confidence = 1.0
        return ActionEvent(action, confidence, self.name, data={"raw": line})

    # ------------------------------------------------------------------
    def get_debug_info(self) -> dict:
        return {
            "backend": self.name,
            "available": self.available,
            "port": self.port,
            "action": str(self._last_action),
            "confidence": round(self._last_confidence, 2),
        }

    def last_action_text(self) -> str:
        return str(self._last_action)

    def last_confidence(self) -> float:
        return self._last_confidence
