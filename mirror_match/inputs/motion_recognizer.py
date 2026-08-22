"""
MotionRecognizer - turns a stream of PoseFrames into discrete action events.

Design notes
------------
* Everything is measured in **shoulder widths** so the detection is
  independent of how far the player stands from the camera.
* The recognizer keeps a short **history** (see MOTION_THRESHOLDS
  ["history_frames"]) and works with *velocities*, not with "is the hand
  currently over there?" tests.  That is what makes a punch a discrete
  event instead of a machine gun.
* Each hand runs a tiny **state machine**:

      READY ---(fast extension)---> FIRED ---> RECOVERY ---(retract)---> READY

  A punch can only fire from READY, so holding the arm out does nothing.

Coordinate conventions (see pose_detector.py for the full explanation):
* Landmarks come from the RAW (un-mirrored) camera image, therefore
  `left_wrist` really is the player's left hand.
* In that raw image the player moving to their own LEFT increases x,
  hence `x velocity > 0  ->  DODGE_LEFT`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional
import math
import time

from .. import settings
from .actions import Action, ActionEvent
from .pose_detector import PoseFrame


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass
class HandMetrics:
    """Normalised, per-frame description of one arm."""

    extension: float = 0.0      # 0 = fully retracted, ~1.4 = fully extended
    speed: float = 0.0          # planar hand speed (shoulder widths / s)
    rel_x: float = 0.0
    rel_y: float = 0.0
    visible: bool = False


@dataclass
class FrameMetrics:
    """Everything the recognizer needs from one pose frame."""

    t: float
    left: HandMetrics = field(default_factory=HandMetrics)
    right: HandMetrics = field(default_factory=HandMetrics)
    center_x: float = 0.0       # torso centre, in shoulder widths
    center_y: float = 0.0
    valid: bool = False


class HandState:
    READY = "READY"
    FIRED = "FIRED"
    RECOVERY = "RECOVERY"


class MotionRecognizer:
    """Landmarks in, `ActionEvent`s out."""

    def __init__(self, thresholds: Optional[dict] = None) -> None:
        self.th = dict(settings.MOTION_THRESHOLDS)
        if thresholds:
            self.th.update(thresholds)

        self.history: Deque[FrameMetrics] = deque(maxlen=int(self.th["history_frames"]))

        # --- per-hand punch state machines --------------------------------
        self.hand_state = {"left": HandState.READY, "right": HandState.READY}
        self.hand_state_since = {"left": 0.0, "right": 0.0}
        self.last_punch_time = {"left": -99.0, "right": -99.0}

        # --- block / dodge ------------------------------------------------
        self.block_pose_since: Optional[float] = None
        self.block_active = False
        self.last_dodge_time = -99.0

        # --- calibration --------------------------------------------------
        self.calibrating = False
        self.calibrated = False
        self.calibration_start = 0.0
        self._calib_samples: List[FrameMetrics] = []
        self.neutral_center_x = 0.0
        self.neutral_center_y = 0.0
        self.neutral_extension = {"left": 0.0, "right": 0.0}
        self.calibration_hint = "STAND IN FRONT OF CAMERA"

        # --- debug ---------------------------------------------------------
        self.last_action = Action.IDLE
        self.last_confidence = 0.0
        self.last_action_time = 0.0
        self.pose_visible = False
        self.debug: dict = {}

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def start_calibration(self) -> None:
        self.calibrating = True
        self.calibrated = False
        self.calibration_start = time.perf_counter()
        self._calib_samples.clear()
        self.calibration_hint = "STAND IN FRONT OF CAMERA"

    def calibration_progress(self) -> float:
        if self.calibrated:
            return 1.0
        if not self.calibrating:
            return 0.0
        elapsed = time.perf_counter() - self.calibration_start
        return _clamp(elapsed / max(settings.CALIBRATION_TIME, 0.1))

    def _finish_calibration(self) -> None:
        """Average the recorded neutral samples into a reference pose."""
        samples = [s for s in self._calib_samples if s.valid]
        if len(samples) < 5:
            # Not enough data - keep waiting, the game shows the hint.
            self.calibration_start = time.perf_counter()
            self._calib_samples.clear()
            self.calibration_hint = "STAND IN FRONT OF CAMERA"
            return

        self.neutral_center_x = sum(s.center_x for s in samples) / len(samples)
        self.neutral_center_y = sum(s.center_y for s in samples) / len(samples)
        self.neutral_extension["left"] = sum(s.left.extension for s in samples) / len(samples)
        self.neutral_extension["right"] = sum(s.right.extension for s in samples) / len(samples)

        self.calibrating = False
        self.calibrated = True
        self.calibration_hint = "READY!"

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def update(self, pose: PoseFrame) -> List[ActionEvent]:
        """Feed one pose frame, get back zero or more action events."""
        metrics = self._measure(pose)
        self.history.append(metrics)
        self.pose_visible = metrics.valid

        if self.calibrating:
            if metrics.valid:
                self._calib_samples.append(metrics)
                self.calibration_hint = "CALIBRATING..."
            if self.calibration_progress() >= 1.0:
                self._finish_calibration()
            return []

        if not metrics.valid:
            # Lost the player: drop the guard, keep the punch states as-is.
            self.block_pose_since = None
            self.block_active = False
            self._update_debug(metrics)
            return []

        events: List[ActionEvent] = []
        events.extend(self._detect_punches(metrics))
        events.extend(self._detect_block(metrics))
        events.extend(self._detect_dodge(metrics))

        for event in events:
            self.last_action = event.action
            self.last_confidence = event.confidence
            self.last_action_time = metrics.t

        # The action label fades back to IDLE after a moment so the debug
        # panel does not show a stale "RIGHT PUNCH" forever.
        if metrics.t - self.last_action_time > 0.6 and not self.block_active:
            self.last_action = Action.IDLE
            self.last_confidence = 0.0

        self._update_debug(metrics)
        return events

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------
    def _measure(self, pose: PoseFrame) -> FrameMetrics:
        """Convert raw landmarks into shoulder-width normalised metrics."""
        m = FrameMetrics(t=pose.timestamp)
        min_vis = self.th["min_visibility"]

        if not pose.detected or not pose.has("left_shoulder", "right_shoulder",
                                             min_visibility=min_vis):
            return m

        sw = pose.shoulder_width()
        if sw <= 1e-3:
            return m

        ls = pose.get("left_shoulder")
        rs = pose.get("right_shoulder")
        m.center_x = ((ls.x + rs.x) * 0.5) / sw
        m.center_y = ((ls.y + rs.y) * 0.5) / sw
        m.valid = True

        for side, shoulder in (("left", ls), ("right", rs)):
            wrist = pose.get(f"{side}_wrist")
            hand = getattr(m, side)
            if wrist is None or wrist.visibility < min_vis:
                continue

            hand.visible = True
            hand.rel_x = (wrist.x - shoulder.x) / sw
            hand.rel_y = (wrist.y - shoulder.y) / sw
            # MediaPipe's z is roughly in the same units as x; negative means
            # "closer to the camera", i.e. a punch coming towards us.
            rel_z = (wrist.z - shoulder.z) / sw
            forward = max(-rel_z, 0.0)

            # A hand hanging by the hip is far from the shoulder but is NOT
            # an extended punch, so low hands count as fully retracted.
            if hand.rel_y > 0.55:
                hand.extension = 0.0
            else:
                hand.extension = math.sqrt(hand.rel_x ** 2 + hand.rel_y ** 2
                                           + forward ** 2)

        # Hand speed needs the previous frame.
        if self.history:
            prev = self.history[-1]
            dt = max(m.t - prev.t, 1e-3)
            for side in ("left", "right"):
                cur, old = getattr(m, side), getattr(prev, side)
                if cur.visible and old.visible:
                    cur.speed = math.hypot(cur.rel_x - old.rel_x,
                                           cur.rel_y - old.rel_y) / dt
        return m

    def _sample_before(self, seconds: float) -> Optional[FrameMetrics]:
        """Oldest history sample that is at most `seconds` old."""
        if not self.history:
            return None
        now = self.history[-1].t
        chosen = None
        for sample in reversed(self.history):
            if not sample.valid:
                continue
            chosen = sample
            if now - sample.t >= seconds:
                break
        return chosen

    # ------------------------------------------------------------------
    # Punch detection
    # ------------------------------------------------------------------
    def _detect_punches(self, m: FrameMetrics) -> List[ActionEvent]:
        events: List[ActionEvent] = []
        window = self.th["velocity_window"]
        past = self._sample_before(window)

        for side in ("left", "right"):
            hand: HandMetrics = getattr(m, side)
            if not hand.visible:
                continue

            # Extension velocity over the sampling window.
            velocity = 0.0
            if past is not None and past is not m:
                dt = max(m.t - past.t, 1e-3)
                velocity = (hand.extension - getattr(past, side).extension) / dt

            state = self.hand_state[side]
            since = m.t - self.hand_state_since[side]
            cooled = (m.t - self.last_punch_time[side]) >= self.th["punch_cooldown"]

            if state == HandState.READY:
                armed = hand.extension <= self.th["punch_ready_extension"]
                fired = (hand.extension >= self.th["punch_fire_extension"]
                         and velocity >= self.th["punch_min_velocity"]
                         and cooled)
                if fired:
                    confidence = self._punch_confidence(hand.extension, velocity)
                    action = Action.LEFT_PUNCH if side == "left" else Action.RIGHT_PUNCH
                    events.append(ActionEvent(
                        action, confidence, "webcam",
                        data={"extension": round(hand.extension, 3),
                              "velocity": round(velocity, 3),
                              "hand": side},
                    ))
                    self.last_punch_time[side] = m.t
                    self._set_hand_state(side, HandState.FIRED, m.t)
                elif not armed and velocity < self.th["punch_min_velocity"]:
                    # The arm was extended *slowly* (reaching, adjusting the
                    # guard, scratching your nose...).  That is not a punch,
                    # and it must not be allowed to fire later without being
                    # retracted first.  A fast extension stays in READY so it
                    # can still cross the fire threshold on the next frame.
                    self._set_hand_state(side, HandState.RECOVERY, m.t)

            elif state == HandState.FIRED:
                # Very short "active" phase, then recovery.
                if since >= 0.08:
                    self._set_hand_state(side, HandState.RECOVERY, m.t)

            elif state == HandState.RECOVERY:
                retracted = hand.extension <= self.th["punch_ready_extension"]
                timed_out = since >= self.th["punch_max_hold"]
                if retracted or timed_out:
                    self._set_hand_state(side, HandState.READY, m.t)

        return events

    def _set_hand_state(self, side: str, state: str, t: float) -> None:
        self.hand_state[side] = state
        self.hand_state_since[side] = t

    def _punch_confidence(self, extension: float, velocity: float) -> float:
        ext_score = _clamp(extension / max(self.th["punch_fire_extension"], 1e-3))
        vel_score = _clamp(velocity / max(self.th["punch_min_velocity"] * 2.0, 1e-3))
        return round(_clamp(0.45 * ext_score + 0.55 * vel_score + 0.25), 2)

    # ------------------------------------------------------------------
    # Block detection
    # ------------------------------------------------------------------
    def _detect_block(self, m: FrameMetrics) -> List[ActionEvent]:
        """
        Guard pose: both hands up near the head, close to the body centre and
        reasonably still.  The pose must persist for `block_hold_time` before
        BLOCK is emitted, which stops single noisy frames from triggering it.
        """
        left, right = m.left, m.right
        if not (left.visible and right.visible):
            self.block_pose_since = None
            self.block_active = False
            return []

        # A hand that is mid-punch (FIRED / RECOVERY) can never be part of a
        # guard - this stops a punch and a block being reported together.
        if any(state != HandState.READY for state in self.hand_state.values()):
            self.block_pose_since = None
            self.block_active = False
            return []

        height_ok = (left.rel_y <= self.th["block_hand_height"]
                     and right.rel_y <= self.th["block_hand_height"])
        # Hands must be in front of the chest, not spread out wide.
        spread_ok = (abs(left.rel_x) <= self.th["block_hand_spread"]
                     and abs(right.rel_x) <= self.th["block_hand_spread"])
        still_ok = (left.speed <= self.th["block_max_motion"]
                    and right.speed <= self.th["block_max_motion"])

        if height_ok and spread_ok and still_ok:
            if self.block_pose_since is None:
                self.block_pose_since = m.t
            held = m.t - self.block_pose_since
            if held >= self.th["block_hold_time"]:
                self.block_active = True
                confidence = round(_clamp(0.6 + held), 2)
                return [ActionEvent(Action.BLOCK, confidence, "webcam",
                                    data={"held": round(held, 2)})]
        else:
            self.block_pose_since = None
            self.block_active = False
        return []

    # ------------------------------------------------------------------
    # Dodge detection
    # ------------------------------------------------------------------
    def _detect_dodge(self, m: FrameMetrics) -> List[ActionEvent]:
        if (m.t - self.last_dodge_time) < self.th["dodge_cooldown"]:
            return []

        past = self._sample_before(self.th["velocity_window"] * 1.5)
        if past is None or past is m:
            return []

        dt = max(m.t - past.t, 1e-3)
        velocity = (m.center_x - past.center_x) / dt
        shift = m.center_x - self.neutral_center_x

        if abs(velocity) < self.th["dodge_min_velocity"]:
            return []
        if abs(shift) < self.th["dodge_min_shift"]:
            return []
        # The torso must be moving the same way it is displaced, otherwise we
        # would fire a second dodge while the player returns to the centre.
        if shift * velocity < 0:
            return []

        # RAW camera image: player moves to their own left => x increases.
        action = Action.DODGE_LEFT if velocity > 0 else Action.DODGE_RIGHT
        confidence = round(_clamp(0.4 + abs(velocity) / (self.th["dodge_min_velocity"] * 3)), 2)
        self.last_dodge_time = m.t
        return [ActionEvent(action, confidence, "webcam",
                            data={"velocity": round(velocity, 2),
                                  "shift": round(shift, 2)})]

    # ------------------------------------------------------------------
    def _update_debug(self, m: FrameMetrics) -> None:
        self.debug = {
            "pose": "OK" if m.valid else "NO POSE",
            "L state": self.hand_state["left"],
            "R state": self.hand_state["right"],
            "L ext": round(m.left.extension, 2),
            "R ext": round(m.right.extension, 2),
            "centre dx": round(m.center_x - self.neutral_center_x, 2),
            "block": "YES" if self.block_active else "no",
        }

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Called between rounds - keeps the calibration, clears the motion."""
        self.history.clear()
        self.hand_state = {"left": HandState.READY, "right": HandState.READY}
        self.hand_state_since = {"left": 0.0, "right": 0.0}
        self.last_punch_time = {"left": -99.0, "right": -99.0}
        self.block_pose_since = None
        self.block_active = False
        self.last_dodge_time = -99.0
        self.last_action = Action.IDLE
        self.last_confidence = 0.0
