"""
All the drawing that is not a fighter: arena background, HUD, webcam debug
panel, debug overlay and the full-screen state messages.

The static parts of the arena are rendered once into a cached surface, so
the per-frame cost stays tiny and the game holds 60 FPS.
"""

from __future__ import annotations

from typing import Dict, Optional
import math

import pygame

from . import settings


class UI:
    def __init__(self) -> None:
        self.fonts: Dict[int, pygame.font.Font] = {}
        self.background: Optional[pygame.Surface] = None
        self.time = 0.0
        # Health bars drain instantly but a "ghost" bar follows slowly - a
        # classic fighting-game readability trick.
        self.ghost = {"player": 1.0, "ai": 1.0}

    # ------------------------------------------------------------------
    def font(self, size: int, bold: bool = True) -> pygame.font.Font:
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = pygame.font.SysFont("consolas,couriernew,arial", size, bold=bold)
        return self.fonts[key]

    def text(self, surface, message: str, x: int, y: int, size: int = 22,
             color=settings.COLOR_TEXT, center: bool = False, bold: bool = True,
             shadow: bool = True) -> pygame.Rect:
        label = self.font(size, bold).render(message, True, color)
        rect = label.get_rect()
        if center:
            rect.center = (x, y)
        else:
            rect.topleft = (x, y)
        if shadow:
            shade = self.font(size, bold).render(message, True, (0, 0, 0))
            shade.set_alpha(150)
            surface.blit(shade, (rect.x + 2, rect.y + 2))
        surface.blit(label, rect)
        return rect

    # ------------------------------------------------------------------
    # Arena
    # ------------------------------------------------------------------
    def build_background(self) -> pygame.Surface:
        """Dark futuristic arena: gradient sky, neon grid floor, pillars."""
        width, height = settings.SCREEN_WIDTH, settings.SCREEN_HEIGHT
        surface = pygame.Surface((width, height))

        # Vertical gradient.
        top, bottom = settings.COLOR_BG_TOP, settings.COLOR_BG_BOTTOM
        for y in range(height):
            t = y / height
            color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
            pygame.draw.line(surface, color, (0, y), (width, y))

        horizon = settings.GROUND_Y - 90

        # Back wall grid.
        for x in range(0, width + 1, 80):
            pygame.draw.line(surface, settings.COLOR_GRID, (x, 90), (x, horizon), 1)
        for y in range(90, horizon, 40):
            pygame.draw.line(surface, settings.COLOR_GRID, (0, y), (width, y), 1)

        # Glowing pillars.
        for x in (150, width - 150, width // 2):
            pillar = pygame.Surface((60, horizon - 90), pygame.SRCALPHA)
            for i in range(pillar.get_height()):
                alpha = int(70 * (1 - i / pillar.get_height()))
                pygame.draw.line(pillar, (*settings.COLOR_ACCENT, alpha),
                                 (0, i), (60, i))
            surface.blit(pillar, (x - 30, 90))

        # Floor.
        pygame.draw.rect(surface, settings.COLOR_FLOOR,
                         (0, horizon, width, height - horizon))
        pygame.draw.line(surface, settings.COLOR_FLOOR_LINE,
                         (0, horizon), (width, horizon), 3)

        # Perspective floor lines converging towards the horizon centre.
        centre_x = width // 2
        for i in range(-14, 15):
            start = (centre_x + i * 46, horizon)
            end = (centre_x + i * 200, height)
            pygame.draw.line(surface, settings.COLOR_FLOOR_LINE, start, end, 1)
        for i in range(1, 7):
            y = horizon + int((height - horizon) * (i / 6) ** 1.7)
            pygame.draw.line(surface, settings.COLOR_FLOOR_LINE, (0, y), (width, y), 1)

        # Vignette.
        vignette = pygame.Surface((width, height), pygame.SRCALPHA)
        pygame.draw.rect(vignette, (0, 0, 0, 120), vignette.get_rect(), 140)
        surface.blit(vignette, (0, 0))
        return surface

    def draw_arena(self, surface: pygame.Surface, dt: float) -> None:
        self.time += dt
        if self.background is None:
            self.background = self.build_background()
        surface.blit(self.background, (0, 0))

        # Slow pulsing spotlight behind the fighters.
        pulse = (math.sin(self.time * 1.4) + 1) * 0.5
        glow = pygame.Surface((520, 260), pygame.SRCALPHA)
        pygame.draw.ellipse(glow, (90, 120, 255, int(28 + 22 * pulse)), glow.get_rect())
        surface.blit(glow, (settings.SCREEN_WIDTH // 2 - 260, settings.GROUND_Y - 210))

    # ------------------------------------------------------------------
    # HUD
    # ------------------------------------------------------------------
    def update(self, dt: float, player, ai) -> None:
        for key, fighter in (("player", player), ("ai", ai)):
            target = fighter.health_ratio
            current = self.ghost[key]
            if target < current:
                self.ghost[key] = max(target, current - 0.55 * dt)
            else:
                self.ghost[key] = target

    def draw_health_bar(self, surface, x: int, y: int, width: int, height: int,
                        ratio: float, ghost: float, color, flip: bool = False) -> None:
        frame = pygame.Rect(x, y, width, height)
        pygame.draw.rect(surface, (8, 10, 20), frame, border_radius=6)

        def bar_rect(value: float) -> pygame.Rect:
            w = max(0, int(width * max(0.0, min(1.0, value))) - 6)
            if flip:
                return pygame.Rect(x + width - 3 - w, y + 3, w, height - 6)
            return pygame.Rect(x + 3, y + 3, w, height - 6)

        # Ghost (recent damage) in warm orange, then the real health.
        pygame.draw.rect(surface, (255, 140, 60), bar_rect(ghost), border_radius=4)
        pygame.draw.rect(surface, color, bar_rect(ratio), border_radius=4)
        pygame.draw.rect(surface, settings.COLOR_PANEL_EDGE, frame, 2, border_radius=6)

        # Tick marks every 25 HP.
        for i in range(1, 4):
            tick_x = x + int(width * i / 4)
            pygame.draw.line(surface, (0, 0, 0), (tick_x, y + 4), (tick_x, y + height - 4), 1)

    def draw_hud(self, surface, player, ai, time_left: float,
                 ai_skill: float = None, ai_handicap: int = 0) -> None:
        bar_w, bar_h = 430, 30

        # ---- player (top-left) -----------------------------------------
        self.text(surface, "PLAYER", 30, 22, 24, settings.COLOR_ACCENT)
        self.draw_health_bar(surface, 30, 50, bar_w, bar_h, player.health_ratio,
                             self.ghost["player"], settings.COLOR_ACCENT)
        self.text(surface, f"{int(player.health)}/{player.max_health}", 30 + bar_w - 90,
                  54, 18, settings.COLOR_TEXT)
        self.text(surface, f"SCORE {player.score}", 30, 88, 20, settings.COLOR_TEXT_DIM)

        # Combo counter (pulses while it is alive).
        if player.combo > 1:
            pulse = 1.0 + 0.12 * math.sin(self.time * 14)
            size = int(30 * pulse)
            self.text(surface, f"COMBO x{player.combo}", 30, 112, size, settings.COLOR_WARN)
            # Combo timer bar.
            fraction = player.combo_timer / settings.COMBO_WINDOW
            pygame.draw.rect(surface, (60, 60, 80), (30, 148, 180, 6), border_radius=3)
            pygame.draw.rect(surface, settings.COLOR_WARN,
                             (30, 148, int(180 * fraction), 6), border_radius=3)

        # ---- AI (top-right) --------------------------------------------
        right = settings.SCREEN_WIDTH - 30
        label = self.font(24).render("AI", True, settings.COLOR_ACCENT_2)
        surface.blit(label, (right - label.get_width(), 22))
        self.draw_health_bar(surface, right - bar_w, 50, bar_w, bar_h, ai.health_ratio,
                             self.ghost["ai"], settings.COLOR_ACCENT_2, flip=True)
        hp_text = f"{int(ai.health)}/{ai.max_health}"
        self.text(surface, hp_text, right - bar_w + 20, 54, 18, settings.COLOR_TEXT)
        if ai_skill is not None:
            self.draw_read_skill(surface, right, 86, ai_skill, ai_handicap)

        score_label = self.font(20).render(f"SCORE {ai.score}", True, settings.COLOR_TEXT_DIM)
        surface.blit(score_label, (right - score_label.get_width(), 120))
        if ai.combo > 1:
            combo_label = self.font(24).render(f"COMBO x{ai.combo}", True, settings.COLOR_ACCENT_2)
            surface.blit(combo_label, (right - combo_label.get_width(), 146))

        # ---- timer (top-centre) ----------------------------------------
        centre = settings.SCREEN_WIDTH // 2
        panel = pygame.Rect(centre - 60, 18, 120, 62)
        pygame.draw.rect(surface, settings.COLOR_PANEL, panel, border_radius=8)
        pygame.draw.rect(surface, settings.COLOR_PANEL_EDGE, panel, 2, border_radius=8)
        color = settings.COLOR_TEXT if time_left > 10 else (255, 90, 90)
        self.text(surface, f"{int(math.ceil(max(0.0, time_left)))}", centre, 49, 40,
                  color, center=True)

        # ---- dodge cooldown indicator ----------------------------------
        self.draw_dodge_indicator(surface, 30, 190, player)

    def draw_read_skill(self, surface, right: int, y: int, skill: float,
                        handicap: int) -> None:
        """
        How well the AI is reading the player, plus the health handicap that
        shrinks as that read improves:

            READ SKILL 42%   +35 HP
            [=====------------]

        Seeing the bar fill up is the feedback that says "stop repeating
        yourself" - and the moment it fills, the AI loses its bonus health.
        """
        width, height = 180, 7
        skill = max(0.0, min(1.0, skill))

        # Right-aligned pair, measured so the two never overlap.
        cursor = right
        if handicap > 0:
            # The bonus is temporary, so it is flagged in "still learning" amber.
            bonus = self.font(15).render(f"+{handicap} HP", True, settings.COLOR_WARN)
            surface.blit(bonus, (cursor - bonus.get_width(), y))
            cursor -= bonus.get_width() + 12

        text = self.font(15).render(f"READ {skill * 100:.0f}%", True, settings.COLOR_TEXT_DIM)
        surface.blit(text, (cursor - text.get_width(), y))

        bar = pygame.Rect(right - width, y + 18, width, height)
        pygame.draw.rect(surface, (30, 34, 52), bar, border_radius=4)
        fill = int(width * skill)
        if fill > 0:
            pygame.draw.rect(surface, settings.COLOR_ACCENT_2,
                             (bar.x, bar.y, fill, height), border_radius=4)
        pygame.draw.rect(surface, settings.COLOR_PANEL_EDGE, bar, 1, border_radius=4)

    def draw_ai_read(self, surface, action, confidence: float) -> None:
        """
        Shows when the learning model has committed to a prediction:

            AI READ: RIGHT PUNCH  72%

        Drawn under the AI health bar so the player can see the opponent
        adapting to their habits (and knows to change them).
        """
        if action is None or confidence <= 0.0:
            return
        right = settings.SCREEN_WIDTH - 30
        label = f"AI READ: {str(action).replace('_', ' ')}  {confidence * 100:.0f}%"
        text = self.font(18).render(label, True, settings.COLOR_ACCENT_2)

        panel = pygame.Rect(0, 0, text.get_width() + 20, 28)
        panel.topright = (right, 172)
        backdrop = pygame.Surface(panel.size, pygame.SRCALPHA)
        # The stronger the read, the more solid the chip looks.
        backdrop.fill((40, 8, 24, int(120 + 100 * min(1.0, confidence))))
        surface.blit(backdrop, panel.topleft)
        pygame.draw.rect(surface, settings.COLOR_ACCENT_2, panel, 1, border_radius=4)
        surface.blit(text, (panel.x + 10, panel.y + 5))

    def draw_dodge_indicator(self, surface, x: int, y: int, player) -> None:
        width, height = 150, 12
        ready = player.dodge_ready_ratio >= 1.0
        self.text(surface, "DODGE", x, y - 20, 16,
                  settings.COLOR_OK if ready else settings.COLOR_TEXT_DIM)
        pygame.draw.rect(surface, (30, 34, 52), (x, y, width, height), border_radius=6)
        fill = int(width * min(1.0, player.dodge_ready_ratio))
        pygame.draw.rect(surface, settings.COLOR_OK if ready else settings.COLOR_WARN,
                         (x, y, fill, height), border_radius=6)
        pygame.draw.rect(surface, settings.COLOR_PANEL_EDGE, (x, y, width, height), 1,
                         border_radius=6)

    # ------------------------------------------------------------------
    # Webcam debug panel (F1)
    # ------------------------------------------------------------------
    def draw_webcam_panel(self, surface, input_manager) -> None:
        w, h = settings.WEBCAM_PANEL_WIDTH, settings.WEBCAM_PANEL_HEIGHT
        margin = settings.WEBCAM_PANEL_MARGIN
        x = settings.SCREEN_WIDTH - w - margin
        y = settings.SCREEN_HEIGHT - h - margin - 54

        panel = pygame.Rect(x - 6, y - 26, w + 12, h + 84)
        backdrop = pygame.Surface(panel.size, pygame.SRCALPHA)
        backdrop.fill((10, 14, 28, 220))
        surface.blit(backdrop, panel.topleft)
        pygame.draw.rect(surface, settings.COLOR_PANEL_EDGE, panel, 2, border_radius=6)
        self.text(surface, "WEBCAM", x, y - 24, 18, settings.COLOR_ACCENT)

        frame = input_manager.get_debug_surface()
        if frame is not None:
            surface.blit(frame, (x, y))
        else:
            pygame.draw.rect(surface, (20, 22, 40), (x, y, w, h))
            message = input_manager.motion_status or "WEBCAM NOT FOUND"
            self.text(surface, "NO VIDEO", x + w // 2, y + h // 2 - 12, 22,
                      (255, 110, 110), center=True)
            self.text(surface, message[:34], x + w // 2, y + h // 2 + 14, 14,
                      settings.COLOR_TEXT_DIM, center=True)

        action = input_manager.detected_action_text()
        confidence = input_manager.detected_confidence()
        self.text(surface, f"ACTION: {action}", x, y + h + 6, 17, settings.COLOR_TEXT)
        self.text(surface, f"CONFIDENCE: {confidence:.2f}", x, y + h + 28, 17,
                  settings.COLOR_OK if confidence > 0.6 else settings.COLOR_TEXT_DIM)

    # ------------------------------------------------------------------
    # Debug overlay (F2)
    # ------------------------------------------------------------------
    def draw_debug(self, surface, lines) -> None:
        x, y = 16, 220
        panel_height = len(lines) * 18 + 16
        backdrop = pygame.Surface((330, panel_height), pygame.SRCALPHA)
        backdrop.fill((0, 0, 0, 170))
        surface.blit(backdrop, (x - 8, y - 8))
        for i, line in enumerate(lines):
            self.text(surface, line, x, y + i * 18, 15, (180, 255, 210), shadow=False)

    # ------------------------------------------------------------------
    # Full screen messages
    # ------------------------------------------------------------------
    def dim(self, surface, alpha: int = 170) -> None:
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, alpha))
        surface.blit(overlay, (0, 0))

    def draw_menu(self, surface, input_manager) -> None:
        cx = settings.SCREEN_WIDTH // 2
        self.dim(surface, 185)
        self.text(surface, "MIRROR MATCH", cx, 140, 92, settings.COLOR_ACCENT, center=True)
        self.text(surface, "Motion-Controlled Fighting", cx, 208, 30,
                  settings.COLOR_TEXT_DIM, center=True)

        self.text(surface, "PRESS ENTER TO START", cx, 290, 34, settings.COLOR_TEXT, center=True)
        self.text(surface, "PRESS ESC TO QUIT", cx, 330, 24, settings.COLOR_TEXT_DIM, center=True)

        # Kept narrow on purpose so the lines never run under the webcam panel.
        controls = [
            "A = LEFT PUNCH     D = RIGHT PUNCH     S = BLOCK (hold)",
            "Q = DODGE LEFT     E = DODGE RIGHT     P = PAUSE",
            "R = RESTART     F1 = WEBCAM     F2 = DEBUG     F3 = HITBOXES",
        ]
        for i, line in enumerate(controls):
            # Nudged left so the longest line clears the webcam panel.
            self.text(surface, line, cx - 26, 400 + i * 26, 17,
                      settings.COLOR_TEXT_DIM, center=True)

        status = input_manager.motion_status
        if input_manager.motion_available:
            self.text(surface, f"WEBCAM: {status}", cx, 500, 20, settings.COLOR_OK, center=True)
        else:
            self.text(surface, status.upper()[:52], cx, 500, 20, (255, 120, 120), center=True)
            self.text(surface, "Keyboard controls are enabled", cx, 528, 18,
                      settings.COLOR_TEXT_DIM, center=True)

    def draw_calibration(self, surface, hint: str, progress: float) -> None:
        cx = settings.SCREEN_WIDTH // 2
        self.dim(surface, 180)
        self.text(surface, hint, cx, 280, 54, settings.COLOR_ACCENT, center=True)
        self.text(surface, "Stand upright, arms relaxed, upper body in frame",
                  cx, 340, 22, settings.COLOR_TEXT_DIM, center=True)

        bar = pygame.Rect(cx - 220, 390, 440, 22)
        pygame.draw.rect(surface, (25, 28, 48), bar, border_radius=10)
        pygame.draw.rect(surface, settings.COLOR_ACCENT,
                         (bar.x, bar.y, int(bar.width * progress), bar.height),
                         border_radius=10)
        pygame.draw.rect(surface, settings.COLOR_PANEL_EDGE, bar, 2, border_radius=10)
        self.text(surface, "Press ENTER to skip (keyboard only)", cx, 450, 18,
                  settings.COLOR_TEXT_DIM, center=True)

    def draw_countdown(self, surface, value: str, scale: float = 1.0) -> None:
        cx, cy = settings.SCREEN_WIDTH // 2, settings.SCREEN_HEIGHT // 2 - 40
        size = int(120 * scale)
        color = settings.COLOR_WARN if value != "FIGHT!" else settings.COLOR_OK
        self.text(surface, value, cx, cy, max(size, 10), color, center=True)

    def draw_paused(self, surface) -> None:
        cx = settings.SCREEN_WIDTH // 2
        self.dim(surface, 160)
        self.text(surface, "PAUSED", cx, 300, 76, settings.COLOR_TEXT, center=True)
        self.text(surface, "P = resume     R = restart     ESC = menu", cx, 380, 24,
                  settings.COLOR_TEXT_DIM, center=True)

    def draw_game_over(self, surface, winner: str, player, ai) -> None:
        cx = settings.SCREEN_WIDTH // 2
        self.dim(surface, 190)
        if winner == "PLAYER":
            title, color = "PLAYER WINS", settings.COLOR_ACCENT
        elif winner == "AI":
            title, color = "AI WINS", settings.COLOR_ACCENT_2
        else:
            title, color = "DRAW", settings.COLOR_WARN

        self.text(surface, title, cx, 230, 88, color, center=True)
        self.text(surface, f"PLAYER SCORE {player.score}", cx, 330, 30,
                  settings.COLOR_TEXT, center=True)
        self.text(surface, f"AI SCORE {ai.score}", cx, 372, 30,
                  settings.COLOR_TEXT_DIM, center=True)
        self.text(surface, "PRESS R TO RESTART", cx, 460, 36, settings.COLOR_TEXT, center=True)
        self.text(surface, "ESC = MENU", cx, 505, 22, settings.COLOR_TEXT_DIM, center=True)
