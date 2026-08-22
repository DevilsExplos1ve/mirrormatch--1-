"""
Fighter - state machine + stylised vector character.

A fighter owns:
    health / max health, score, combo,
    an attack state machine (startup -> active -> recovery),
    a block state, a dodge state (with cooldown and invulnerability),
    a stun timer and hurt/idle/attack animations,
    and the four hitboxes used by the combat system
    (body, head, left fist, right fist).

The class is completely input-agnostic: `Game` translates standardised
`Action`s into `try_attack()` / `set_block()` / `try_dodge()` calls, so the
same code serves the player, the AI and (later) the Arduino gloves.
"""

from __future__ import annotations

from typing import Optional, Tuple
import math

import pygame

from . import settings
from .inputs.actions import Action


# ---------------------------------------------------------------------------
# Body proportions (pixels, relative to the fighter's feet position)
# ---------------------------------------------------------------------------
HEAD_RADIUS = 26
HEAD_Y = -236            # centre of the head above the feet
TORSO_TOP = -212
TORSO_BOTTOM = -96
TORSO_HALF_W = 38
SHOULDER_Y = -196
SHOULDER_DX = 30
HIP_Y = -100

FIST_RADIUS = 16
FIST_GUARD_DIST = 44     # idle fist distance from the body centre
FIST_REACH = 175         # fist distance at full punch extension
FIST_IDLE_Y = -165
FIST_PUNCH_Y = -185
FIST_BLOCK_Y = -206

LUNGE_DISTANCE = 30      # body shift forward during the active punch frames
DRIFT_SPEED = 110.0      # px/s the fighter walks back into punching range


class FighterState:
    """High level animation / behaviour state (used by the debug overlay)."""

    IDLE = "IDLE"
    ATTACK = "ATTACK"
    BLOCK = "BLOCK"
    DODGE = "DODGE"
    HURT = "HURT"
    DEFEATED = "DEFEATED"


class AttackPhase:
    NONE = "none"
    STARTUP = "startup"
    ACTIVE = "active"
    RECOVERY = "recovery"


def _mix(color_a, color_b, t: float):
    """Linear colour blend, used for hit flashes."""
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(color_a, color_b))


class Fighter:
    def __init__(self, name: str, x: float, facing: int, colors: dict,
                 max_health: int) -> None:
        self.name = name
        self.home_x = float(x)
        self.x = float(x)
        self.y = float(settings.GROUND_Y)
        self.facing = facing              # +1 faces right, -1 faces left
        self.colors = colors

        self.max_health = max_health
        self.health = float(max_health)
        self.score = 0
        self.combo = 0
        self.combo_timer = 0.0

        # --- attack ------------------------------------------------------
        self.attack_action: Optional[Action] = None
        self.attack_timer = 0.0
        self.attack_cooldown = 0.0
        self.hit_registered = False       # one damage event per attack

        # --- defence -----------------------------------------------------
        self.block_timer = 0.0            # >0 => guard is up
        self.blocked_recently = 0.0       # for the shield flash
        self.dodge_timer = 0.0
        self.dodge_cooldown = 0.0
        self.dodge_dir = 0
        self.dodge_from = self.x
        self.dodge_to = self.x

        # --- reactions ---------------------------------------------------
        self.stun_timer = 0.0
        self.hurt_timer = 0.0
        self.defeated = False

        # --- animation ---------------------------------------------------
        self.anim_time = 0.0
        self._trail_timer = 0.0

        # Set by Game - used only for spacing (never for input or damage).
        self.opponent: Optional["Fighter"] = None

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    @property
    def is_attacking(self) -> bool:
        return self.attack_action is not None

    @property
    def attack_phase(self) -> str:
        if not self.is_attacking:
            return AttackPhase.NONE
        t = self.attack_timer
        if t < settings.ATTACK_STARTUP:
            return AttackPhase.STARTUP
        if t < settings.ATTACK_STARTUP + settings.ATTACK_ACTIVE:
            return AttackPhase.ACTIVE
        return AttackPhase.RECOVERY

    @property
    def is_blocking(self) -> bool:
        return self.block_timer > 0 and not self.is_attacking and not self.defeated

    @property
    def is_dodging(self) -> bool:
        return self.dodge_timer > 0

    @property
    def is_invulnerable(self) -> bool:
        return self.dodge_timer > (1.0 - settings.DODGE_INVULN_RATIO) * settings.DODGE_DURATION \
            and self.dodge_timer > 0

    @property
    def is_stunned(self) -> bool:
        return self.stun_timer > 0

    @property
    def can_act(self) -> bool:
        return not (self.defeated or self.is_stunned or self.is_attacking or self.is_dodging)

    @property
    def state(self) -> str:
        if self.defeated:
            return FighterState.DEFEATED
        if self.is_dodging:
            return FighterState.DODGE
        if self.is_attacking:
            return FighterState.ATTACK
        if self.hurt_timer > 0:
            return FighterState.HURT
        if self.is_blocking:
            return FighterState.BLOCK
        return FighterState.IDLE

    @property
    def health_ratio(self) -> float:
        return max(0.0, self.health / self.max_health)

    @property
    def dodge_ready_ratio(self) -> float:
        """1.0 = dodge available, used by the cooldown indicator."""
        if settings.DODGE_COOLDOWN <= 0:
            return 1.0
        return 1.0 - max(0.0, self.dodge_cooldown) / settings.DODGE_COOLDOWN

    # ------------------------------------------------------------------
    # Actions (called by Game for both the player and the AI)
    # ------------------------------------------------------------------
    def try_attack(self, action: Action) -> bool:
        """Start a punch.  Returns False when the fighter is busy."""
        if action not in (Action.LEFT_PUNCH, Action.RIGHT_PUNCH):
            return False
        if not self.can_act or self.attack_cooldown > 0 or self.is_blocking:
            return False
        self.attack_action = action
        self.attack_timer = 0.0
        self.hit_registered = False
        self.block_timer = 0.0        # attacking drops the guard
        return True

    def set_block(self) -> None:
        """
        Refresh the guard.  Blocking is a *state*: every BLOCK event tops up
        a short grace timer, so a held key or a held pose keeps the guard up
        while a single stray frame does not.
        """
        if self.defeated or self.is_attacking or self.is_dodging:
            return
        self.block_timer = settings.BLOCK_HOLD_GRACE

    def try_dodge(self, action: Action, effects=None) -> bool:
        if action not in (Action.DODGE_LEFT, Action.DODGE_RIGHT):
            return False
        if not self.can_act or self.dodge_cooldown > 0:
            return False

        direction = -1 if action is Action.DODGE_LEFT else 1
        self.dodge_dir = direction
        self.dodge_timer = settings.DODGE_DURATION
        self.dodge_cooldown = settings.DODGE_COOLDOWN
        self.dodge_from = self.x
        low, high = settings.MOVE_BOUNDS
        self.dodge_to = max(low, min(high, self.x + direction * settings.DODGE_DISTANCE))
        self.block_timer = 0.0
        return True

    def push_back(self, amount: float) -> None:
        """Knock the fighter away from the opponent (used on a blocked hit)."""
        low, high = settings.MOVE_BOUNDS
        self.x = max(low, min(high, self.x - self.facing * amount))

    def apply_stun(self, duration: float) -> None:
        self.stun_timer = max(self.stun_timer, duration)
        self.attack_action = None      # being hit interrupts the punch
        self.attack_timer = 0.0

    def flash_hurt(self) -> None:
        self.hurt_timer = settings.HURT_FLASH_TIME

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------
    def update(self, dt: float, effects=None) -> None:
        self.anim_time += dt

        # timers ---------------------------------------------------------
        self.attack_cooldown = max(0.0, self.attack_cooldown - dt)
        self.dodge_cooldown = max(0.0, self.dodge_cooldown - dt)
        self.stun_timer = max(0.0, self.stun_timer - dt)
        self.hurt_timer = max(0.0, self.hurt_timer - dt)
        self.block_timer = max(0.0, self.block_timer - dt)
        self.blocked_recently = max(0.0, self.blocked_recently - dt)

        if self.combo_timer > 0:
            self.combo_timer = max(0.0, self.combo_timer - dt)
            if self.combo_timer == 0.0:
                self.combo = 0

        # attack state machine -------------------------------------------
        if self.is_attacking:
            self.attack_timer += dt
            if effects is not None and self.attack_phase == AttackPhase.ACTIVE:
                fist = self.fist_position(self.attacking_hand)
                effects.spawn_trail(fist[0], fist[1], self.colors["trim"], 2)
            if self.attack_timer >= settings.ATTACK_DURATION:
                self.attack_action = None
                self.attack_timer = 0.0
                self.attack_cooldown = settings.ATTACK_COOLDOWN

        # dodge movement --------------------------------------------------
        if self.dodge_timer > 0:
            self.dodge_timer = max(0.0, self.dodge_timer - dt)
            progress = 1.0 - self.dodge_timer / settings.DODGE_DURATION
            eased = 1.0 - (1.0 - progress) ** 3      # ease-out cubic
            self.x = self.dodge_from + (self.dodge_to - self.dodge_from) * eased
            if effects is not None:
                self._trail_timer -= dt
                if self._trail_timer <= 0:
                    self._trail_timer = 0.04
                    effects.spawn_ghost(self.body_rect, self.colors["body_dark"])
        else:
            # Slowly walk back into punching range so a few dodges can never
            # leave the two fighters stranded on opposite sides of the arena.
            target = self._spacing_target()
            if self.can_act and abs(self.x - target) > 2.0:
                direction = 1 if target > self.x else -1
                self.x += direction * DRIFT_SPEED * dt
                if (direction > 0 and self.x > target) or \
                   (direction < 0 and self.x < target):
                    self.x = target

        self._clamp_position()

        if self.health <= 0:
            self.health = 0
            self.defeated = True

    # ------------------------------------------------------------------
    def _spacing_target(self) -> float:
        """Resting position: PREFERRED_GAP pixels in front of the opponent."""
        low, high = settings.MOVE_BOUNDS
        if self.opponent is None:
            return max(low, min(high, self.home_x))
        # Mostly "stay in punching range", with a gentle pull back towards the
        # starting spot so a long dodge war does not migrate the whole fight
        # into a corner of the arena.
        target = self.opponent.x - self.facing * settings.PREFERRED_GAP
        target = 0.75 * target + 0.25 * self.home_x
        return max(low, min(high, target))

    def _clamp_position(self) -> None:
        """Keep the fighter inside the arena and at a sane distance."""
        low, high = settings.MOVE_BOUNDS
        self.x = max(low, min(high, self.x))
        if self.opponent is None:
            return
        # `gap` is positive when the opponent is in front of us.
        gap = (self.opponent.x - self.x) * self.facing
        if gap > settings.MAX_FIGHT_GAP:
            self.x = self.opponent.x - self.facing * settings.MAX_FIGHT_GAP
        elif gap < settings.MIN_FIGHT_GAP:
            self.x = self.opponent.x - self.facing * settings.MIN_FIGHT_GAP
        self.x = max(low, min(high, self.x))

    # ------------------------------------------------------------------
    # Geometry / hitboxes
    # ------------------------------------------------------------------
    @property
    def attacking_hand(self) -> str:
        return "left" if self.attack_action is Action.LEFT_PUNCH else "right"

    @property
    def lunge(self) -> float:
        """Forward body shift during the punch (adds weight to the animation)."""
        phase = self.attack_phase
        if phase == AttackPhase.STARTUP:
            return -6.0 * (self.attack_timer / max(settings.ATTACK_STARTUP, 1e-3))
        if phase == AttackPhase.ACTIVE:
            t = (self.attack_timer - settings.ATTACK_STARTUP) / max(settings.ATTACK_ACTIVE, 1e-3)
            return LUNGE_DISTANCE * min(1.0, t * 1.6)
        if phase == AttackPhase.RECOVERY:
            t = (self.attack_timer - settings.ATTACK_STARTUP - settings.ATTACK_ACTIVE) \
                / max(settings.ATTACK_RECOVERY, 1e-3)
            return LUNGE_DISTANCE * max(0.0, 1.0 - t)
        return 0.0

    @property
    def render_x(self) -> float:
        """Body centre actually drawn (includes the punch lunge)."""
        return self.x + self.facing * self.lunge

    def punch_extension(self) -> float:
        """
        0 = guard, 1 = fully extended.  Slight negative during startup so the
        fist visibly winds up before snapping forward.
        """
        phase = self.attack_phase
        if phase == AttackPhase.NONE:
            return 0.0
        if phase == AttackPhase.STARTUP:
            t = self.attack_timer / max(settings.ATTACK_STARTUP, 1e-3)
            return -0.25 * t
        if phase == AttackPhase.ACTIVE:
            t = (self.attack_timer - settings.ATTACK_STARTUP) / max(settings.ATTACK_ACTIVE, 1e-3)
            return -0.25 + 1.25 * min(1.0, t * 1.8)
        t = (self.attack_timer - settings.ATTACK_STARTUP - settings.ATTACK_ACTIVE) \
            / max(settings.ATTACK_RECOVERY, 1e-3)
        return max(0.0, 1.0 - t)

    def fist_position(self, hand: str) -> Tuple[float, float]:
        """Where the given fist is drawn right now (also used for hitboxes)."""
        cx = self.render_x
        feet = self.y
        breathe = math.sin(self.anim_time * 2.4) * 2.0

        # Defeated: arms hang down.
        if self.defeated:
            return (cx + self.facing * 18, feet + FIST_IDLE_Y + 70)

        # Blocking: both fists up in front of the face.
        if self.is_blocking:
            offset = 42 if hand == "right" else 24
            drop = 0 if hand == "right" else 12
            return (cx + self.facing * offset, feet + FIST_BLOCK_Y + drop + breathe * 0.5)

        # The idle/guard offsets differ a little per hand so the two arms do
        # not overlap perfectly.
        base = FIST_GUARD_DIST + (6 if hand == "right" else -6)
        base_y = feet + FIST_IDLE_Y + (8 if hand == "right" else 0) + breathe

        if self.is_attacking and self.attacking_hand == hand:
            ext = self.punch_extension()
            dist = base + (FIST_REACH - base) * ext
            punch_y = feet + FIST_PUNCH_Y
            y = base_y + (punch_y - base_y) * max(0.0, ext)
            return (cx + self.facing * dist, y)

        if self.is_dodging:
            return (cx + self.facing * (base * 0.7), base_y - 6)

        return (cx + self.facing * base, base_y)

    @property
    def body_rect(self) -> pygame.Rect:
        cx = self.render_x
        return pygame.Rect(int(cx - TORSO_HALF_W), int(self.y + TORSO_TOP),
                           TORSO_HALF_W * 2, int(TORSO_BOTTOM - TORSO_TOP))

    @property
    def head_rect(self) -> pygame.Rect:
        cx = self.render_x
        return pygame.Rect(int(cx - HEAD_RADIUS), int(self.y + HEAD_Y - HEAD_RADIUS),
                           HEAD_RADIUS * 2, HEAD_RADIUS * 2)

    def fist_rect(self, hand: str) -> pygame.Rect:
        fx, fy = self.fist_position(hand)
        return pygame.Rect(int(fx - FIST_RADIUS), int(fy - FIST_RADIUS),
                           FIST_RADIUS * 2, FIST_RADIUS * 2)

    @property
    def active_fist_rect(self) -> Optional[pygame.Rect]:
        """The hitbox that can deal damage this frame (None outside ACTIVE)."""
        if self.attack_phase != AttackPhase.ACTIVE:
            return None
        return self.fist_rect(self.attacking_hand)

    def hurt_rects(self):
        """Everything an opponent's fist can connect with."""
        return (self.body_rect, self.head_rect)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface, show_hitboxes: bool = False) -> None:
        cx = self.render_x
        feet = self.y
        hurt = self.hurt_timer / settings.HURT_FLASH_TIME if self.hurt_timer > 0 else 0.0

        body = _mix(self.colors["body"], (255, 255, 255), hurt * 0.8)
        body_dark = _mix(self.colors["body_dark"], (255, 255, 255), hurt * 0.6)
        trim = self.colors["trim"]
        fist_color = _mix(self.colors["fist"], (255, 120, 120), hurt)
        if self.defeated:
            # Knocked out: everything goes dull and the fighter slumps.
            body = _mix(body, (0, 0, 0), 0.45)
            body_dark = _mix(body_dark, (0, 0, 0), 0.45)
            trim = _mix(trim, (0, 0, 0), 0.5)
            fist_color = _mix(fist_color, (0, 0, 0), 0.45)

        # Ground shadow --------------------------------------------------
        shadow = pygame.Surface((110, 26), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 120), shadow.get_rect())
        surface.blit(shadow, (cx - 55, feet - 12))

        # A hit / dodge tilts the whole body slightly.
        lean = 0.0
        head_drop = 0
        if self.defeated:
            lean = -self.facing * 20
            head_drop = 26
        elif hurt > 0:
            lean = -self.facing * 10 * hurt
        elif self.is_dodging:
            lean = self.dodge_dir * 8

        # Legs -----------------------------------------------------------
        stance = math.sin(self.anim_time * 2.0) * 1.5
        hip_y = feet + HIP_Y
        pygame.draw.line(surface, body_dark, (cx - 14 + lean * 0.3, hip_y),
                         (cx - 26 + stance, feet), 14)
        pygame.draw.line(surface, body_dark, (cx + 14 + lean * 0.3, hip_y),
                         (cx + 26 - stance, feet), 14)
        pygame.draw.line(surface, trim, (cx - 26 + stance, feet - 6),
                         (cx - 26 + stance, feet), 6)
        pygame.draw.line(surface, trim, (cx + 26 - stance, feet - 6),
                         (cx + 26 - stance, feet), 6)

        # Far arm (drawn behind the torso) -------------------------------
        far_hand = "left" if self.facing > 0 else "right"
        near_hand = "right" if self.facing > 0 else "left"
        self._draw_arm(surface, far_hand, body_dark, _mix(fist_color, (0, 0, 0), 0.25),
                       lean, behind=True)

        # Torso ----------------------------------------------------------
        top_y = feet + TORSO_TOP
        bottom_y = feet + TORSO_BOTTOM
        torso_points = [
            (cx - TORSO_HALF_W + lean, top_y),
            (cx + TORSO_HALF_W + lean, top_y),
            (cx + TORSO_HALF_W - 10, bottom_y),
            (cx - TORSO_HALF_W + 10, bottom_y),
        ]
        pygame.draw.polygon(surface, body, torso_points)
        pygame.draw.polygon(surface, trim, torso_points, 3)
        # Chest light strip - a bit of "futuristic armour" flavour.
        pygame.draw.line(surface, trim,
                         (cx + self.facing * 8 + lean, top_y + 16),
                         (cx + self.facing * 8, bottom_y - 18), 4)
        # Belt and shoulder pads.
        pygame.draw.line(surface, body_dark, (cx - TORSO_HALF_W + 8, bottom_y - 14),
                         (cx + TORSO_HALF_W - 8, bottom_y - 14), 8)
        for side in (-1, 1):
            pygame.draw.circle(surface, body_dark,
                               (int(cx + side * (TORSO_HALF_W - 6) + lean), int(top_y + 8)), 12)
            pygame.draw.circle(surface, trim,
                               (int(cx + side * (TORSO_HALF_W - 6) + lean), int(top_y + 8)), 12, 2)

        # Head -----------------------------------------------------------
        head_y = feet + HEAD_Y + head_drop
        pygame.draw.circle(surface, body, (int(cx + lean * 1.4), int(head_y)), HEAD_RADIUS)
        pygame.draw.circle(surface, trim, (int(cx + lean * 1.4), int(head_y)), HEAD_RADIUS, 3)
        visor = pygame.Rect(0, 0, 30, 10)
        visor.center = (cx + lean * 1.4 + self.facing * 8, head_y - 2)
        pygame.draw.rect(surface, trim, visor, border_radius=4)

        # Near arm (in front of the torso) -------------------------------
        self._draw_arm(surface, near_hand, body, fist_color, lean, behind=False)

        # Block shield ---------------------------------------------------
        if self.is_blocking:
            self._draw_shield(surface, cx, feet)

        if show_hitboxes:
            self._draw_hitboxes(surface)

    # ------------------------------------------------------------------
    def _draw_arm(self, surface, hand: str, arm_color, fist_color,
                  lean: float, behind: bool) -> None:
        cx = self.render_x
        feet = self.y
        shoulder = (cx + self.facing * (SHOULDER_DX if not behind else SHOULDER_DX * 0.4) + lean,
                    feet + SHOULDER_Y + (0 if not behind else -6))
        fist = self.fist_position(hand)

        # Elbow: midpoint pushed outwards; the bend disappears as the arm
        # extends, which reads as a proper punch.
        extension = 0.0
        if self.is_attacking and self.attacking_hand == hand:
            extension = max(0.0, self.punch_extension())
        bend = (1.0 - extension) * 26
        mid = ((shoulder[0] + fist[0]) * 0.5, (shoulder[1] + fist[1]) * 0.5)
        elbow = (mid[0] - self.facing * bend * 0.3, mid[1] + bend)

        width = 13 if not behind else 11
        pygame.draw.line(surface, arm_color, shoulder, elbow, width)
        pygame.draw.line(surface, arm_color, elbow, fist, width - 2)
        pygame.draw.circle(surface, arm_color, (int(elbow[0]), int(elbow[1])), width // 2)

        radius = FIST_RADIUS if not behind else FIST_RADIUS - 3
        pygame.draw.circle(surface, fist_color, (int(fist[0]), int(fist[1])), radius)
        pygame.draw.circle(surface, self.colors["trim"], (int(fist[0]), int(fist[1])), radius, 2)

        # Glow on the fist while it is live.
        if self.attack_phase == AttackPhase.ACTIVE and self.attacking_hand == hand:
            glow = pygame.Surface((radius * 6, radius * 6), pygame.SRCALPHA)
            pygame.draw.circle(glow, (*self.colors["trim"], 90),
                               (radius * 3, radius * 3), radius * 2)
            surface.blit(glow, (fist[0] - radius * 3, fist[1] - radius * 3))

    def _draw_shield(self, surface, cx: float, feet: float) -> None:
        """Translucent energy shield in front of a blocking fighter."""
        flash = 1.0 if self.blocked_recently > 0 else 0.55
        width, height = 70, 170
        shield = pygame.Surface((width, height), pygame.SRCALPHA)
        color = self.colors["trim"]
        pygame.draw.ellipse(shield, (*color, int(70 * flash)), shield.get_rect())
        pygame.draw.ellipse(shield, (*color, int(200 * flash)), shield.get_rect(), 4)
        x = cx + self.facing * 52 - width / 2
        surface.blit(shield, (x, feet - 250))

    def _draw_hitboxes(self, surface) -> None:
        pygame.draw.rect(surface, (0, 255, 0), self.body_rect, 1)
        pygame.draw.rect(surface, (0, 200, 255), self.head_rect, 1)
        for hand in ("left", "right"):
            live = (self.attack_phase == AttackPhase.ACTIVE and self.attacking_hand == hand)
            pygame.draw.rect(surface, (255, 40, 40) if live else (120, 120, 120),
                             self.fist_rect(hand), 2 if live else 1)

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Full reset between rounds."""
        self.x = self.home_x
        self.health = float(self.max_health)
        self.score = 0
        self.combo = 0
        self.combo_timer = 0.0
        self.attack_action = None
        self.attack_timer = 0.0
        self.attack_cooldown = 0.0
        self.hit_registered = False
        self.block_timer = 0.0
        self.blocked_recently = 0.0
        self.dodge_timer = 0.0
        self.dodge_cooldown = 0.0
        self.stun_timer = 0.0
        self.hurt_timer = 0.0
        self.defeated = False
