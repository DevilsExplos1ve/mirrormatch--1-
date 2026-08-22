"""
Game - the state machine and the main loop.

    MENU -> CALIBRATION -> COUNTDOWN -> PLAYING -> GAME_OVER
                                          ^  |
                                          |  v
                                        PAUSED

The loop is deliberately boring: poll standardised actions, feed them to the
fighters, let the combat system resolve the frame, draw.  Nothing in this
file knows what a webcam or a landmark is.
"""

from __future__ import annotations

from typing import List, Optional
import math

import pygame

from . import settings
from .ai_controller import AdaptiveAIController, SimpleAIController
from .audio import AudioManager
from .combat import CombatSystem
from .effects import EffectsManager
from .fighter import Fighter
from .inputs.actions import Action, ATTACK_ACTIONS, DODGE_ACTIONS
from .inputs.input_manager import InputManager
from .ui import UI


class GameState:
    MENU = "MENU"
    CALIBRATION = "CALIBRATION"
    COUNTDOWN = "COUNTDOWN"
    PLAYING = "PLAYING"
    PAUSED = "PAUSED"
    GAME_OVER = "GAME_OVER"


class Game:
    def __init__(self, input_mode: str = "auto", port: str = "COM5",
                 camera_index: int = settings.WEBCAM_INDEX,
                 ai_kind: str = "adaptive", ai_model: str = None,
                 learning: bool = None, reset_ai: bool = False) -> None:
        pygame.init()
        pygame.display.set_caption(settings.WINDOW_TITLE)
        self.screen = pygame.display.set_mode((settings.SCREEN_WIDTH, settings.SCREEN_HEIGHT))
        self.scene = pygame.Surface((settings.SCREEN_WIDTH, settings.SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.running = True

        # --- systems -----------------------------------------------------
        self.audio = AudioManager(settings.ENABLE_SOUND)
        self.effects = EffectsManager()
        self.combat = CombatSystem(self.effects, self.audio)
        self.ui = UI()

        self.input_manager = InputManager.build(mode=input_mode, port=port,
                                                camera_index=camera_index)
        self.input_manager.start()

        # --- fighters ----------------------------------------------------
        self.player = Fighter("PLAYER", settings.PLAYER_START_X, +1,
                              settings.PLAYER_COLORS, settings.PLAYER_MAX_HEALTH)
        self.ai_fighter = Fighter("AI", settings.AI_START_X, -1,
                                  settings.AI_COLORS, settings.AI_MAX_HEALTH)
        self.player.opponent = self.ai_fighter
        self.ai_fighter.opponent = self.player

        # The opponent's brain.  "adaptive" learns the player with the
        # scikit-learn model in ai_model.py; "simple" is pure heuristics.
        if ai_kind == "simple":
            self.ai = SimpleAIController()
        else:
            self.ai = AdaptiveAIController(model_kind=ai_model, learning=learning)
            if reset_ai:
                self.ai.forget_player()
                print("[ai] player model reset")
            elif self.ai.load_model():
                print(f"[ai] {self.ai.predictor.status}")

        # --- round state -------------------------------------------------
        self.state = GameState.MENU
        self.ai_handicap = 0
        self.time_left = settings.ROUND_TIME
        self.countdown_timer = 0.0
        self.winner: Optional[str] = None
        self.last_player_action = Action.IDLE

        # --- toggles -----------------------------------------------------
        self.show_webcam = settings.SHOW_WEBCAM_PANEL_DEFAULT
        self.show_debug = settings.SHOW_DEBUG_DEFAULT
        self.show_hitboxes = settings.SHOW_HITBOXES_DEFAULT

    # ==================================================================
    # Main loop
    # ==================================================================
    def run(self) -> None:
        try:
            while self.running:
                dt = min(self.clock.tick(settings.FPS) / 1000.0, 0.05)  # clamp lag spikes
                self.handle_system_events()
                self.update(dt)
                self.draw(dt)
                pygame.display.flip()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.save_ai_model()
        self.input_manager.stop()
        self.audio.stop()
        pygame.quit()

    # ==================================================================
    # Window / hotkey events
    # ==================================================================
    def handle_system_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                self.handle_keydown(event.key)

    def handle_keydown(self, key: int) -> None:
        # Global toggles.
        if key == pygame.K_F1:
            self.show_webcam = not self.show_webcam
        elif key == pygame.K_F2:
            self.show_debug = not self.show_debug
        elif key == pygame.K_F3:
            self.show_hitboxes = not self.show_hitboxes

        if self.state == GameState.MENU:
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.start_match()
            elif key == pygame.K_ESCAPE:
                self.running = False

        elif self.state == GameState.CALIBRATION:
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.begin_countdown()      # skip calibration
            elif key == pygame.K_ESCAPE:
                self.state = GameState.MENU

        elif self.state in (GameState.PLAYING, GameState.COUNTDOWN):
            if key == pygame.K_p:
                self.state = GameState.PAUSED
            elif key == pygame.K_r:
                self.start_match()
            elif key == pygame.K_ESCAPE:
                self.state = GameState.MENU

        elif self.state == GameState.PAUSED:
            if key == pygame.K_p:
                self.state = GameState.PLAYING
            elif key == pygame.K_r:
                self.start_match()
            elif key == pygame.K_ESCAPE:
                self.state = GameState.MENU

        elif self.state == GameState.GAME_OVER:
            if key == pygame.K_r:
                self.start_match()
            elif key == pygame.K_ESCAPE:
                self.state = GameState.MENU

    # ==================================================================
    # Round flow
    # ==================================================================
    def start_match(self) -> None:
        """Reset everything, then calibrate (webcam) or count down (keyboard)."""
        # The AI's health is set BEFORE the reset, because a fighter starts a
        # round at full health.  While the model still cannot read the player
        # it fights with a bonus; the bonus shrinks as its reads start landing.
        self.ai_handicap = self.ai.handicap_bonus()
        self.ai_fighter.max_health = settings.AI_MAX_HEALTH + self.ai_handicap

        self.player.reset()
        self.ai_fighter.reset()
        self.ai.reset()
        self.effects.clear()
        self.ui.ghost = {"player": 1.0, "ai": 1.0}
        self.time_left = settings.ROUND_TIME
        self.winner = None

        motion = self.input_manager.motion_backend
        if self.input_manager.needs_calibration() and not (motion and motion.is_calibrated()):
            self.input_manager.start_calibration()
            self.state = GameState.CALIBRATION
        else:
            self.begin_countdown()

    def begin_countdown(self) -> None:
        self.countdown_timer = settings.COUNTDOWN_TIME + 1.0   # +1 for "FIGHT!"
        self.state = GameState.COUNTDOWN

    # ==================================================================
    # Update
    # ==================================================================
    def update(self, dt: float) -> None:
        # Input backends are always sampled so the webcam panel stays live.
        self.input_manager.update(dt)
        events = self.input_manager.poll()

        if self.state == GameState.MENU:
            self.effects.update(dt)
            return

        if self.state == GameState.CALIBRATION:
            self.effects.update(dt)
            if self.input_manager.is_calibrated():
                self.begin_countdown()
            return

        if self.state == GameState.PAUSED:
            return

        if self.state == GameState.COUNTDOWN:
            previous = int(self.countdown_timer)
            self.countdown_timer -= dt
            if int(self.countdown_timer) != previous:
                self.audio.play("count")
            if self.countdown_timer <= 0:
                self.state = GameState.PLAYING
            # Fighters still breathe during the countdown.
            self.player.update(dt, self.effects)
            self.ai_fighter.update(dt, self.effects)
            self.effects.update(dt)
            return

        if self.state == GameState.GAME_OVER:
            self.player.update(dt, self.effects)
            self.ai_fighter.update(dt, self.effects)
            self.effects.update(dt)
            self.ui.update(dt, self.player, self.ai_fighter)
            return

        # ---------------- PLAYING ---------------------------------------
        self.apply_player_events(events)
        self.update_ai(dt)

        self.player.update(dt, self.effects)
        self.ai_fighter.update(dt, self.effects)

        for result in self.combat.update(self.player, self.ai_fighter):
            self.ai.observe_result(result)
            if result.outcome == "hit" and result.defender == "PLAYER":
                self.effects.flash((255, 60, 60), 60)

        self.effects.update(dt)
        self.ui.update(dt, self.player, self.ai_fighter)

        self.time_left = max(0.0, self.time_left - dt)
        winner = self.combat.winner(self.player, self.ai_fighter, self.time_left)
        if winner is not None:
            self.winner = winner
            self.state = GameState.GAME_OVER
            self.effects.add_shake(18)
            self.audio.play("ko")
            # Keep what the AI learned about this player for the next session.
            self.save_ai_model()

    # ------------------------------------------------------------------
    def apply_player_events(self, events: List) -> None:
        """
        Translate standardised action events into fighter commands.

        This is the ONLY place where input meets gameplay - which is exactly
        why swapping WebcamInput for ArduinoInput changes nothing here.
        """
        # Attacks and dodges are handled first: if the motion recognizer
        # reports a block in the same frame as a punch (hands are up for
        # both), the punch wins instead of being swallowed by the guard.
        blocked_requested = False
        acted = False

        for event in events:
            action = event.action
            if action in (Action.NONE, Action.IDLE):
                continue
            if action is Action.BLOCK:
                blocked_requested = True
                continue

            accepted = False
            if action in ATTACK_ACTIONS:
                accepted = self.player.try_attack(action)
                if accepted:
                    self.audio.play("punch")
            elif action in DODGE_ACTIONS:
                accepted = self.player.try_dodge(action, self.effects)

            if accepted:
                acted = True
                self.last_player_action = action
                # The AI learns from what the player actually did.
                self.ai.observe_player_action(action)

        if blocked_requested and not acted:
            self.player.set_block()
            if self.player.is_blocking and self.last_player_action is not Action.BLOCK:
                self.last_player_action = Action.BLOCK
                self.ai.observe_player_action(Action.BLOCK)

    def update_ai(self, dt: float) -> None:
        action = self.ai.update(dt, self.ai_fighter, self.player)
        if action is None:
            return
        if action in ATTACK_ACTIONS:
            self.ai_fighter.try_attack(action)
        elif action is Action.BLOCK:
            self.ai_fighter.set_block()
        elif action in DODGE_ACTIONS:
            self.ai_fighter.try_dodge(action, self.effects)

    # ==================================================================
    # Draw
    # ==================================================================
    def draw(self, dt: float) -> None:
        scene = self.scene
        self.ui.draw_arena(scene, dt)

        # The menu shows the empty arena so nothing competes with the text.
        if self.state != GameState.MENU:
            # Dodge ghosts sit behind the fighters.
            self.effects.draw_behind(scene)
            self.ai_fighter.draw(scene, self.show_hitboxes)
            self.player.draw(scene, self.show_hitboxes)
            self.effects.draw(scene)

        # Screen shake: the whole scene is offset, the HUD is not.
        shake_x, shake_y = self.effects.shake_offset
        self.screen.fill((0, 0, 0))
        self.screen.blit(scene, (shake_x, shake_y))

        if self.state in (GameState.PLAYING, GameState.COUNTDOWN,
                          GameState.PAUSED, GameState.GAME_OVER):
            self.ui.draw_hud(self.screen, self.player, self.ai_fighter, self.time_left,
                             ai_skill=self.ai.skill, ai_handicap=self.ai_handicap)
            # "The AI has read you" indicator - shows the learning at work.
            self.ui.draw_ai_read(self.screen, getattr(self.ai, "read_action", None),
                                 getattr(self.ai, "read_confidence", 0.0))

        if self.state == GameState.MENU:
            self.ui.draw_menu(self.screen, self.input_manager)
        elif self.state == GameState.CALIBRATION:
            self.ui.draw_calibration(self.screen, self.input_manager.calibration_hint(),
                                     self.input_manager.calibration_progress())
        elif self.state == GameState.COUNTDOWN:
            self.draw_countdown()
        elif self.state == GameState.PAUSED:
            self.ui.draw_paused(self.screen)
        elif self.state == GameState.GAME_OVER:
            self.ui.draw_game_over(self.screen, self.winner or "DRAW",
                                   self.player, self.ai_fighter)

        if self.show_webcam:
            self.ui.draw_webcam_panel(self.screen, self.input_manager)
        if self.show_debug:
            self.ui.draw_debug(self.screen, self.debug_lines())

        self.effects.draw_flash(self.screen)

    def draw_countdown(self) -> None:
        # The timer runs from COUNTDOWN_TIME + 1 down to 0: the last second
        # is "FIGHT!", the seconds before it are 3, 2, 1.
        remaining = self.countdown_timer
        if remaining <= 1.0:
            value = "FIGHT!"
            fraction = remaining
        else:
            number = int(math.ceil(remaining - 1.0))
            value = str(number)
            fraction = (remaining - 1.0) - (number - 1)
        scale = 1.0 + 0.6 * (1.0 - fraction)    # pops in, then settles
        self.ui.draw_countdown(self.screen, value, scale)

    def save_ai_model(self) -> None:
        """Persist the learned player model (no-op for the simple AI)."""
        saver = getattr(self.ai, "save_model", None)
        if saver is None:
            return
        try:
            if saver():
                print(f"[ai] player model saved ({self.ai.predictor.n_samples} samples)")
        except Exception as exc:  # pragma: no cover - never block quitting
            print(f"[ai] could not save player model: {exc}")

    # ==================================================================
    # Debug overlay (F2)
    # ==================================================================
    def debug_lines(self) -> List[str]:
        player, ai = self.player, self.ai_fighter
        lines = [
            f"FPS          {self.clock.get_fps():5.1f}   state {self.state}",
            f"INPUT        {self.input_manager.motion_status[:24]}",
            f"ACTION       {self.input_manager.detected_action_text()}"
            f"  conf {self.input_manager.detected_confidence():.2f}",
            f"LAST APPLIED {self.last_player_action}",
            "-" * 34,
            f"PLAYER  state {player.state:8s} hp {player.health:5.1f} combo {player.combo}",
            f"        x {player.x:6.1f} atkcd {player.attack_cooldown:.2f}"
            f" dodgecd {player.dodge_cooldown:.2f}",
            f"        phase {player.attack_phase:8s} block {player.block_timer:.2f}"
            f" stun {player.stun_timer:.2f}",
            f"AI      state {ai.state:8s} hp {ai.health:5.1f} combo {ai.combo}",
            f"        x {ai.x:6.1f} atkcd {ai.attack_cooldown:.2f}"
            f" dodgecd {ai.dodge_cooldown:.2f}",
            f"        phase {ai.attack_phase:8s} block {ai.block_timer:.2f}",
            "-" * 34,
        ]
        for key, value in self.ai.debug_info().items():
            lines.append(f"AI {key:10s} {value}")

        motion = self.input_manager.motion_backend
        if motion is not None:
            for key, value in motion.get_debug_info().items():
                lines.append(f"IN {key:10s} {value}")
        return lines
