"""
Visual juice: particles, floating damage numbers, impact rings, dodge
trails, hit flashes and screen shake.

Everything is drawn with Pygame primitives, so the game needs no external
art assets and can never crash because a file is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import math
import random

import pygame

from . import settings


# ---------------------------------------------------------------------------
# Small data holders
# ---------------------------------------------------------------------------
@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: Tuple[int, int, int]
    size: float
    gravity: float = 900.0


@dataclass
class FloatingText:
    x: float
    y: float
    text: str
    color: Tuple[int, int, int]
    life: float
    max_life: float
    size: int = 30
    vy: float = -60.0


@dataclass
class Ring:
    x: float
    y: float
    radius: float
    max_radius: float
    color: Tuple[int, int, int]
    life: float
    max_life: float
    width: int = 4


@dataclass
class Ghost:
    """One frame of a dodge motion trail."""

    rect: pygame.Rect
    color: Tuple[int, int, int]
    life: float
    max_life: float


class EffectsManager:
    """Owns every transient visual effect plus the camera shake."""

    def __init__(self) -> None:
        self.particles: List[Particle] = []
        self.texts: List[FloatingText] = []
        self.rings: List[Ring] = []
        self.ghosts: List[Ghost] = []

        self._shake_amount = 0.0
        self._shake_offset = (0, 0)
        self._flash_color = (255, 255, 255)
        self._flash_alpha = 0.0

        self._fonts = {}

    # ------------------------------------------------------------------
    # Font helper (created lazily so importing this module is cheap)
    # ------------------------------------------------------------------
    def _font(self, size: int) -> pygame.font.Font:
        if size not in self._fonts:
            self._fonts[size] = pygame.font.SysFont("consolas,arial", size, bold=True)
        return self._fonts[size]

    # ------------------------------------------------------------------
    # Spawning
    # ------------------------------------------------------------------
    def spawn_hit(self, x: float, y: float, color, count: int = None) -> None:
        """Impact burst: fast bright sparks plus an expanding ring."""
        count = settings.PARTICLES_ON_HIT if count is None else count
        for _ in range(count):
            angle = random.uniform(0, math.tau)
            speed = random.uniform(120, 420)
            self.particles.append(Particle(
                x=x, y=y,
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed - random.uniform(0, 120),
                life=random.uniform(0.25, 0.55),
                max_life=0.55,
                color=color,
                size=random.uniform(2, 5),
            ))
        self.rings.append(Ring(x, y, 6, 60, color, 0.28, 0.28))

    def spawn_block(self, x: float, y: float, color=(120, 200, 255)) -> None:
        """Softer, bluish sparks used when an attack was blocked."""
        for _ in range(settings.PARTICLES_ON_BLOCK):
            angle = random.uniform(-math.pi * 0.75, -math.pi * 0.25)
            speed = random.uniform(60, 220)
            self.particles.append(Particle(
                x=x, y=y,
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed,
                life=random.uniform(0.2, 0.4),
                max_life=0.4,
                color=color,
                size=random.uniform(2, 4),
                gravity=500.0,
            ))
        self.rings.append(Ring(x, y, 10, 44, color, 0.25, 0.25, width=3))

    def spawn_damage_number(self, x: float, y: float, amount: float,
                            color=(255, 235, 120)) -> None:
        text = f"-{amount:.0f}" if float(amount).is_integer() else f"-{amount:.1f}"
        self.texts.append(FloatingText(x, y, text, color, 0.9, 0.9, size=34))

    def spawn_text(self, x: float, y: float, text: str, color=(255, 255, 255),
                   size: int = 28, life: float = 0.8) -> None:
        self.texts.append(FloatingText(x, y, text, color, life, life, size=size))

    def spawn_ghost(self, rect: pygame.Rect, color) -> None:
        self.ghosts.append(Ghost(rect.copy(), color, 0.28, 0.28))

    def spawn_trail(self, x: float, y: float, color, count: int = 4) -> None:
        """Short-lived sparks that follow a moving fist."""
        for _ in range(count):
            self.particles.append(Particle(
                x=x + random.uniform(-4, 4), y=y + random.uniform(-4, 4),
                vx=random.uniform(-40, 40), vy=random.uniform(-40, 40),
                life=random.uniform(0.1, 0.22), max_life=0.22,
                color=color, size=random.uniform(2, 4), gravity=0.0,
            ))

    # ------------------------------------------------------------------
    # Screen level effects
    # ------------------------------------------------------------------
    def add_shake(self, amount: float) -> None:
        self._shake_amount = min(self._shake_amount + amount, 40.0)

    def flash(self, color=(255, 255, 255), alpha: float = 90.0) -> None:
        self._flash_color = color
        self._flash_alpha = max(self._flash_alpha, alpha)

    @property
    def shake_offset(self) -> Tuple[int, int]:
        return self._shake_offset

    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        for p in self.particles:
            p.life -= dt
            p.vy += p.gravity * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
        self.particles = [p for p in self.particles if p.life > 0]

        for t in self.texts:
            t.life -= dt
            t.y += t.vy * dt
            t.vy *= 0.94
        self.texts = [t for t in self.texts if t.life > 0]

        for r in self.rings:
            r.life -= dt
            progress = 1.0 - max(r.life, 0.0) / r.max_life
            r.radius = 6 + (r.max_radius - 6) * progress
        self.rings = [r for r in self.rings if r.life > 0]

        for g in self.ghosts:
            g.life -= dt
        self.ghosts = [g for g in self.ghosts if g.life > 0]

        # Screen shake decays exponentially and is re-randomised every frame.
        if self._shake_amount > 0.2:
            self._shake_amount *= math.pow(0.02, dt)  # ~98% decay per second
            self._shake_offset = (
                int(random.uniform(-self._shake_amount, self._shake_amount)),
                int(random.uniform(-self._shake_amount, self._shake_amount) * 0.6),
            )
        else:
            self._shake_amount = 0.0
            self._shake_offset = (0, 0)

        if self._flash_alpha > 0:
            self._flash_alpha = max(0.0, self._flash_alpha - 320 * dt)

    # ------------------------------------------------------------------
    def draw_behind(self, surface: pygame.Surface) -> None:
        """Ghost trails are drawn *under* the fighters."""
        for g in self.ghosts:
            alpha = int(140 * (g.life / g.max_life))
            ghost_surface = pygame.Surface(g.rect.size, pygame.SRCALPHA)
            ghost_surface.fill((*g.color, alpha))
            surface.blit(ghost_surface, g.rect.topleft)

    def draw(self, surface: pygame.Surface) -> None:
        """Particles, rings and floating text are drawn on top of everything."""
        for r in self.rings:
            alpha = max(r.life / r.max_life, 0.0)
            radius = int(r.radius)
            if radius <= 0:
                continue
            ring_surface = pygame.Surface((radius * 2 + 4, radius * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(ring_surface, (*r.color, int(220 * alpha)),
                               (radius + 2, radius + 2), radius, r.width)
            surface.blit(ring_surface, (r.x - radius - 2, r.y - radius - 2))

        for p in self.particles:
            alpha = max(p.life / p.max_life, 0.0)
            size = max(int(p.size * (0.4 + alpha)), 1)
            particle_surface = pygame.Surface((size * 2, size * 2), pygame.SRCALPHA)
            pygame.draw.circle(particle_surface, (*p.color, int(255 * alpha)),
                               (size, size), size)
            surface.blit(particle_surface, (p.x - size, p.y - size))

        for t in self.texts:
            alpha = max(t.life / t.max_life, 0.0)
            font = self._font(t.size)
            label = font.render(t.text, True, t.color)
            label.set_alpha(int(255 * alpha))
            surface.blit(label, (t.x - label.get_width() // 2, t.y))

    def draw_flash(self, surface: pygame.Surface) -> None:
        """Full-screen hit flash - call last, after the HUD."""
        if self._flash_alpha <= 0:
            return
        flash = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        flash.fill((*self._flash_color, int(self._flash_alpha)))
        surface.blit(flash, (0, 0))

    # ------------------------------------------------------------------
    def clear(self) -> None:
        self.particles.clear()
        self.texts.clear()
        self.rings.clear()
        self.ghosts.clear()
        self._shake_amount = 0.0
        self._shake_offset = (0, 0)
        self._flash_alpha = 0.0
