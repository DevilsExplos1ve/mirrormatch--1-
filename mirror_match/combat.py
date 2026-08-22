"""
CombatSystem - all the fighting rules in one place.

Every frame the game asks the combat system to resolve the two fighters
against each other.  The system decides whether an active fist connects and
what happens: clean hit, blocked hit or a whiffed attack against a dodging
opponent.  It also owns damage, combos, scoring and the hit feedback.

Key rule: an attack can only ever deal damage **once**
(`Fighter.hit_registered`), no matter how many frames the hitboxes overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from . import settings
from .fighter import Fighter
from .inputs.actions import Action


# Damage table - single source of truth for attack strength.
DAMAGE_BY_ACTION = {
    Action.LEFT_PUNCH: settings.LEFT_PUNCH_DAMAGE,
    Action.RIGHT_PUNCH: settings.RIGHT_PUNCH_DAMAGE,
}


@dataclass
class HitResult:
    """What happened when an attack was resolved (also fed to the AI)."""

    attacker: str
    defender: str
    action: Action
    outcome: str            # "hit" | "blocked" | "dodged"
    damage: float = 0.0
    headshot: bool = False


class CombatSystem:
    def __init__(self, effects, audio=None) -> None:
        self.effects = effects
        self.audio = audio
        self.last_result: Optional[HitResult] = None

    # ------------------------------------------------------------------
    def update(self, fighter_a: Fighter, fighter_b: Fighter) -> list:
        """Resolve both directions of attack for this frame."""
        results = []
        for attacker, defender in ((fighter_a, fighter_b), (fighter_b, fighter_a)):
            result = self._resolve_attack(attacker, defender)
            if result is not None:
                results.append(result)
                self.last_result = result
        return results

    # ------------------------------------------------------------------
    def _resolve_attack(self, attacker: Fighter, defender: Fighter) -> Optional[HitResult]:
        # Only during the ACTIVE window, and only once per attack.
        fist = attacker.active_fist_rect
        if fist is None or attacker.hit_registered or defender.defeated:
            return None

        body, head = defender.hurt_rects()
        hit_head = fist.colliderect(head)
        hit_body = fist.colliderect(body)
        if not (hit_head or hit_body):
            return None

        attacker.hit_registered = True     # this attack is spent
        action = attacker.attack_action
        base_damage = DAMAGE_BY_ACTION.get(action, settings.LEFT_PUNCH_DAMAGE)
        impact = fist.center

        # ---- 1. dodged -------------------------------------------------
        if defender.is_invulnerable:
            self._on_dodged(attacker, defender, impact)
            return HitResult(attacker.name, defender.name, action, "dodged")

        # ---- 2. blocked ------------------------------------------------
        if defender.is_blocking:
            damage = round(base_damage * settings.BLOCK_DAMAGE_MULTIPLIER, 1)
            self._on_blocked(attacker, defender, impact, damage)
            return HitResult(attacker.name, defender.name, action, "blocked", damage)

        # ---- 3. clean hit ----------------------------------------------
        damage = base_damage
        headshot = hit_head and not hit_body
        if headshot:
            damage = round(damage * settings.HEAD_DAMAGE_MULTIPLIER, 1)
        self._on_hit(attacker, defender, impact, damage, headshot)
        return HitResult(attacker.name, defender.name, action, "hit", damage, headshot)

    # ------------------------------------------------------------------
    # Outcomes
    # ------------------------------------------------------------------
    def _on_hit(self, attacker: Fighter, defender: Fighter, impact, damage: float,
                headshot: bool) -> None:
        defender.health = max(0.0, defender.health - damage)
        defender.flash_hurt()
        defender.apply_stun(settings.HIT_STUN)
        defender.combo = 0                 # getting hit breaks your combo
        defender.combo_timer = 0.0

        # Combo + score for the attacker.
        attacker.combo = min(attacker.combo + 1, settings.MAX_COMBO_DISPLAY)
        attacker.combo_timer = settings.COMBO_WINDOW
        gained = settings.SCORE_PUNCH
        if attacker.combo > 1:
            gained += settings.SCORE_COMBO_BONUS * attacker.combo
        attacker.score += int(gained)

        # Feedback.
        self.effects.spawn_hit(impact[0], impact[1], attacker.colors["trim"])
        self.effects.spawn_damage_number(impact[0], impact[1] - 30, damage,
                                         (255, 235, 120) if not headshot else (255, 120, 90))
        if headshot:
            self.effects.spawn_text(impact[0], impact[1] - 70, "HEAD!", (255, 150, 90), 24, 0.7)
        if attacker.combo > 1:
            self.effects.spawn_text(attacker.render_x, attacker.y - 300,
                                    f"COMBO x{attacker.combo}", attacker.colors["trim"], 26, 0.7)
        self.effects.add_shake(settings.SHAKE_ON_HIT)
        self.effects.flash((255, 255, 255), 70)
        self._play("hit")

    def _on_blocked(self, attacker: Fighter, defender: Fighter, impact,
                    damage: float) -> None:
        defender.health = max(0.0, defender.health - damage)
        defender.apply_stun(settings.BLOCK_STUN)
        defender.blocked_recently = 0.25
        defender.score += settings.SCORE_BLOCK
        defender.set_block()               # keep the guard up through the hit

        # A solid block pushes the attacker back, recoils them (a short stun
        # that gives the blocker a real punish window) and kills their combo.
        attacker.push_back(settings.BLOCK_PUSHBACK)
        attacker.apply_stun(settings.BLOCK_RECOIL_STUN)
        attacker.combo = 0
        attacker.combo_timer = 0.0

        self.effects.spawn_block(impact[0], impact[1], defender.colors["trim"])
        self.effects.spawn_text(impact[0], impact[1] - 62, "BLOCKED", (150, 210, 255), 24, 0.7)
        self.effects.spawn_damage_number(impact[0], impact[1] - 18, damage, (180, 200, 230))
        self.effects.add_shake(settings.SHAKE_ON_BLOCK)
        self._play("block")

    def _on_dodged(self, attacker: Fighter, defender: Fighter, impact) -> None:
        defender.score += settings.SCORE_DODGE
        attacker.combo = 0                 # a whiff resets the combo
        attacker.combo_timer = 0.0

        self.effects.spawn_text(impact[0], impact[1] - 50, "MISS", (255, 240, 160), 30, 0.8)
        self.effects.spawn_trail(impact[0], impact[1], (200, 220, 255), 6)
        self._play("miss")

    # ------------------------------------------------------------------
    def _play(self, name: str) -> None:
        """Sound is entirely optional - never let it break the game."""
        if self.audio is None:
            return
        try:
            self.audio.play(name)
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------
    @staticmethod
    def winner(player: Fighter, ai: Fighter, time_left: float) -> Optional[str]:
        """
        Returns "PLAYER", "AI", "DRAW" or None while the round is running.
        """
        if player.health <= 0 and ai.health <= 0:
            return "DRAW"
        if ai.health <= 0:
            return "PLAYER"
        if player.health <= 0:
            return "AI"
        if time_left <= 0:
            # Compare *fractions* of max health: the AI's learning handicap
            # gives it a bigger pool, so raw HP would decide the round unfairly.
            player_left = player.health_ratio
            ai_left = ai.health_ratio
            if player_left > ai_left:
                return "PLAYER"
            if ai_left > player_left:
                return "AI"
            return "DRAW"
        return None
