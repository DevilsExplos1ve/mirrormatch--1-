"""
Keyboard backend - the always-available fallback.

Controls
    A : left punch      D : right punch
    S : block (hold)    Q : dodge left     E : dodge right

It produces exactly the same `ActionEvent`s as the webcam backend, which
makes it perfect for debugging the combat engine without a camera.
"""

from __future__ import annotations

import pygame

from .actions import Action, ActionEvent
from .base_input import BaseInput


class KeyboardInput(BaseInput):
    name = "keyboard"

    # key -> action.  Discrete keys fire once per press (edge triggered).
    DISCRETE_KEYS = {
        pygame.K_a: Action.LEFT_PUNCH,
        pygame.K_d: Action.RIGHT_PUNCH,
        pygame.K_q: Action.DODGE_LEFT,
        pygame.K_e: Action.DODGE_RIGHT,
    }
    # Held keys fire every frame while down (BLOCK is a *state*, not a hit).
    HELD_KEYS = {
        pygame.K_s: Action.BLOCK,
    }

    def __init__(self) -> None:
        super().__init__()
        self._was_down = {key: False for key in self.DISCRETE_KEYS}
        self._last_action = Action.IDLE

    def start(self) -> bool:
        self.available = True
        self.status_message = "keyboard ready"
        return True

    def update(self, dt: float) -> None:
        if not self.available:
            return
        keys = pygame.key.get_pressed()
        self._last_action = Action.IDLE

        # Edge detection: only emit on the frame the key goes down, so
        # holding A does not machine-gun punches.
        for key, action in self.DISCRETE_KEYS.items():
            down = bool(keys[key])
            if down and not self._was_down[key]:
                self.emit(ActionEvent(action, 1.0, self.name))
                self._last_action = action
            self._was_down[key] = down

        for key, action in self.HELD_KEYS.items():
            if keys[key]:
                self.emit(ActionEvent(action, 1.0, self.name))
                self._last_action = action

    def get_debug_info(self) -> dict:
        return {
            "backend": self.name,
            "available": self.available,
            "last": str(self._last_action),
        }

    def last_action_text(self) -> str:
        return str(self._last_action)

    def last_confidence(self) -> float:
        return 1.0 if self._last_action is not Action.IDLE else 0.0
