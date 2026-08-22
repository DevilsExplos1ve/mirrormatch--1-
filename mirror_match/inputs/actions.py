"""
The vocabulary that connects *any* input device to the game.

This module is deliberately tiny and dependency-free: the game only ever
speaks in terms of `Action` values and `ActionEvent` objects, so it never
needs to know whether the player used a keyboard, a webcam or (later) a
pair of Arduino sensor gloves.
"""

from dataclasses import dataclass, field
from enum import Enum
import time


class Action(Enum):
    """Standardised player/AI actions."""

    NONE = "NONE"
    IDLE = "IDLE"
    LEFT_PUNCH = "LEFT_PUNCH"
    RIGHT_PUNCH = "RIGHT_PUNCH"
    BLOCK = "BLOCK"
    DODGE_LEFT = "DODGE_LEFT"
    DODGE_RIGHT = "DODGE_RIGHT"

    def __str__(self) -> str:
        return self.value


# Convenient groupings used all over the game / AI code.
ATTACK_ACTIONS = (Action.LEFT_PUNCH, Action.RIGHT_PUNCH)
DODGE_ACTIONS = (Action.DODGE_LEFT, Action.DODGE_RIGHT)
DEFENSIVE_ACTIONS = (Action.BLOCK,) + DODGE_ACTIONS


@dataclass
class ActionEvent:
    """
    A single standardised input event.

    Attributes
    ----------
    action      : which action was recognised
    confidence  : 0..1, how sure the backend is (keyboard is always 1.0)
    source      : name of the backend that produced it ("keyboard", "webcam"...)
    timestamp   : wall clock time the event was produced
    data        : free-form extra info (velocity, raw sensor values, ...)
    """

    action: Action
    confidence: float = 1.0
    source: str = "unknown"
    timestamp: float = field(default_factory=time.time)
    data: dict = field(default_factory=dict)

    @property
    def is_attack(self) -> bool:
        return self.action in ATTACK_ACTIONS

    @property
    def is_dodge(self) -> bool:
        return self.action in DODGE_ACTIONS

    def __str__(self) -> str:
        return f"{self.action} ({self.confidence:.2f}) via {self.source}"
