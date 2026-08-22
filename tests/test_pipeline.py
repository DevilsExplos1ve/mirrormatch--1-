"""
Offline tests - no camera, no display, no pytest required.

    python tests/test_pipeline.py

They cover the two parts that are awkward to test by hand:
  1. the motion recogniser (fed with synthetic landmarks)
  2. the combat rules (damage, one hit per attack, block, dodge, combo)
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame

from mirror_match import settings
from mirror_match.ai_controller import (AdaptiveAIController, AIContext,
                                        SimpleAIController)
from mirror_match.ai_model import (ObservationContext, OnlinePlayerPredictor,
                                   SKLEARN_AVAILABLE, create_predictor)
from mirror_match.combat import CombatSystem
from mirror_match.effects import EffectsManager
from mirror_match.fighter import Fighter
from mirror_match.inputs.actions import Action
from mirror_match.inputs.input_manager import InputManager
from mirror_match.inputs.motion_recognizer import MotionRecognizer
from mirror_match.inputs.pose_detector import Landmark, PoseFrame

SHOULDER_WIDTH = 0.24          # normalised units, like a real camera frame
FRAME_TIME = 1.0 / 30.0
GUARD_LEFT = (-0.25, -0.30)    # wrist offset from its shoulder, shoulder widths
GUARD_RIGHT = (0.25, -0.30)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_frame(t, center=0.5, left=GUARD_LEFT, right=GUARD_RIGHT,
               left_z=0.0, right_z=0.0) -> PoseFrame:
    """Build a synthetic RAW-camera pose (player's left hand at higher x)."""
    frame = PoseFrame(timestamp=t)
    left_shoulder_x = center + SHOULDER_WIDTH / 2
    right_shoulder_x = center - SHOULDER_WIDTH / 2
    shoulder_y = 0.40

    def landmark(x, y, z=0.0):
        return Landmark(x, y, z, 1.0)

    frame.landmarks = {
        "nose": landmark(center, shoulder_y - 0.12),
        "left_shoulder": landmark(left_shoulder_x, shoulder_y),
        "right_shoulder": landmark(right_shoulder_x, shoulder_y),
        "left_elbow": landmark(left_shoulder_x, shoulder_y + 0.10),
        "right_elbow": landmark(right_shoulder_x, shoulder_y + 0.10),
        "left_hip": landmark(left_shoulder_x, shoulder_y + 0.25),
        "right_hip": landmark(right_shoulder_x, shoulder_y + 0.25),
        "left_wrist": landmark(left_shoulder_x + left[0] * SHOULDER_WIDTH,
                               shoulder_y + left[1] * SHOULDER_WIDTH,
                               left_z * SHOULDER_WIDTH),
        "right_wrist": landmark(right_shoulder_x + right[0] * SHOULDER_WIDTH,
                                shoulder_y + right[1] * SHOULDER_WIDTH,
                                right_z * SHOULDER_WIDTH),
    }
    frame.landmarks["left_index"] = frame.landmarks["left_wrist"]
    frame.landmarks["right_index"] = frame.landmarks["right_wrist"]
    frame.detected = True
    return frame


def calibrate(recognizer: MotionRecognizer, t: float) -> float:
    recognizer.start_calibration()
    for _ in range(40):
        recognizer.update(make_frame(t))
        t += FRAME_TIME
    recognizer.calibration_start -= 10          # pretend the 2 seconds elapsed
    recognizer.update(make_frame(t))
    assert recognizer.calibrated, "calibration should finish with a visible pose"
    return t + FRAME_TIME


def feed(recognizer, t, frames, **kwargs):
    events = []
    for _ in range(frames):
        events += recognizer.update(make_frame(t, **kwargs))
        t += FRAME_TIME
    return t, events


def throw_punch(recognizer, t, hand="right", frames=6):
    """Animate one arm shooting forward (towards the camera)."""
    events = []
    for i in range(frames):
        progress = (i + 1) / frames
        if hand == "right":
            kwargs = dict(left=GUARD_LEFT,
                          right=(0.25 + 0.5 * progress, -0.30),
                          right_z=-1.3 * progress)
        else:
            kwargs = dict(right=GUARD_RIGHT,
                          left=(-0.25 - 0.5 * progress, -0.30),
                          left_z=-1.3 * progress)
        events += recognizer.update(make_frame(t, **kwargs))
        t += FRAME_TIME
    return t, events


def actions(events):
    return [event.action for event in events]


# ---------------------------------------------------------------------------
# Motion recogniser
# ---------------------------------------------------------------------------
def test_punch_is_a_single_discrete_event():
    recognizer = MotionRecognizer()
    t = calibrate(recognizer, 0.0)

    t, events = throw_punch(recognizer, t, "right")
    assert actions(events).count(Action.RIGHT_PUNCH) == 1, actions(events)

    # Holding the arm out must NOT keep firing punches.
    t, held = feed(recognizer, t, 20, left=GUARD_LEFT, right=(0.75, -0.30), right_z=-1.3)
    assert Action.RIGHT_PUNCH not in actions(held)

    # After retracting, the hand is armed again.
    t, _ = feed(recognizer, t, 10)
    t, again = throw_punch(recognizer, t, "right")
    assert Action.RIGHT_PUNCH in actions(again)


def test_left_and_right_hands_are_distinguished():
    recognizer = MotionRecognizer()
    t = calibrate(recognizer, 0.0)
    t, right_events = throw_punch(recognizer, t, "right")
    t, _ = feed(recognizer, t, 20)
    t, left_events = throw_punch(recognizer, t, "left")

    assert Action.RIGHT_PUNCH in actions(right_events)
    assert Action.LEFT_PUNCH in actions(left_events)


def test_block_needs_a_held_guard_pose():
    recognizer = MotionRecognizer()
    t = calibrate(recognizer, 0.0)

    # A single guard frame is not enough...
    _, one_frame = feed(recognizer, t, 1, left=GUARD_LEFT, right=GUARD_RIGHT)
    assert Action.BLOCK not in actions(one_frame)

    # ...but holding it is.
    t, held = feed(recognizer, t, 12, left=GUARD_LEFT, right=GUARD_RIGHT)
    assert Action.BLOCK in actions(held)


def test_dodge_direction_matches_the_players_own_left():
    recognizer = MotionRecognizer()
    t = calibrate(recognizer, 0.0)
    t, _ = feed(recognizer, t, 10, left=GUARD_LEFT, right=GUARD_RIGHT)

    # RAW camera image: the player stepping to their own LEFT increases x.
    events = []
    for i in range(8):
        progress = (i + 1) / 8
        events += recognizer.update(make_frame(t, center=0.5 + 0.10 * progress,
                                               left=GUARD_LEFT, right=GUARD_RIGHT))
        t += FRAME_TIME
    assert Action.DODGE_LEFT in actions(events), actions(events)


# ---------------------------------------------------------------------------
# Combat
# ---------------------------------------------------------------------------
def build_fight():
    player = Fighter("PLAYER", settings.PLAYER_START_X, +1,
                     settings.PLAYER_COLORS, settings.PLAYER_MAX_HEALTH)
    ai = Fighter("AI", settings.AI_START_X, -1, settings.AI_COLORS, settings.AI_MAX_HEALTH)
    player.opponent, ai.opponent = ai, player
    effects = EffectsManager()
    return player, ai, effects, CombatSystem(effects)


def run_attack(player, ai, combat, effects, frames=32, ai_blocks=False):
    results = []
    for _ in range(frames):
        if ai_blocks:
            # Blocking is a held state: the game refreshes it every frame from
            # the BLOCK events the input backend keeps producing.
            ai.set_block()
        player.update(FRAME_TIME, effects)
        ai.update(FRAME_TIME, effects)
        results += combat.update(player, ai)
    return results


def test_clean_hit_damages_once_and_builds_a_combo():
    player, ai, effects, combat = build_fight()
    player.try_attack(Action.RIGHT_PUNCH)
    results = run_attack(player, ai, combat, effects)

    assert len(results) == 1, results          # one attack -> one damage event
    assert results[0].outcome == "hit"
    assert ai.health == settings.AI_MAX_HEALTH - settings.RIGHT_PUNCH_DAMAGE
    assert player.combo == 1
    assert player.score == settings.SCORE_PUNCH


def test_block_reduces_damage_and_scores_for_the_defender():
    player, ai, effects, combat = build_fight()
    player.try_attack(Action.RIGHT_PUNCH)
    results = run_attack(player, ai, combat, effects, frames=12, ai_blocks=True)

    assert results and results[0].outcome == "blocked"
    expected = round(settings.RIGHT_PUNCH_DAMAGE * settings.BLOCK_DAMAGE_MULTIPLIER, 1)
    assert abs((settings.AI_MAX_HEALTH - ai.health) - expected) < 0.01
    assert ai.score == settings.SCORE_BLOCK
    assert player.combo == 0                   # a blocked hit breaks the combo


def test_dodge_makes_the_attack_miss():
    player, ai, effects, combat = build_fight()
    ai.try_dodge(Action.DODGE_RIGHT, effects)
    player.try_attack(Action.RIGHT_PUNCH)
    results = run_attack(player, ai, combat, effects, frames=12)

    assert not results or results[0].outcome == "dodged"
    assert ai.health == settings.AI_MAX_HEALTH
    assert player.combo == 0


def test_attacks_cannot_be_spammed_every_frame():
    player, ai, effects, combat = build_fight()
    assert player.try_attack(Action.LEFT_PUNCH) is True
    assert player.try_attack(Action.RIGHT_PUNCH) is False   # still busy


# ---------------------------------------------------------------------------
# Learning AI - the player model
# ---------------------------------------------------------------------------
HABIT = [Action.LEFT_PUNCH, Action.RIGHT_PUNCH, Action.BLOCK]
NEW_HABIT = [Action.RIGHT_PUNCH, Action.DODGE_LEFT, Action.LEFT_PUNCH, Action.BLOCK]


def train(predictor, pattern, repeats):
    context = ObservationContext()
    for i in range(repeats):
        predictor.observe(pattern[i % len(pattern)], context)


def accuracy_on(predictor, pattern):
    """Feed each phase of the loop and check the predicted next action."""
    context = ObservationContext()
    correct = 0
    for phase, action in enumerate(pattern):
        predictor.observe(action, context)
        prediction = predictor.predict(context)
        if not prediction:
            continue
        best = max(prediction.items(), key=lambda kv: kv[1])[0]
        if best == pattern[(phase + 1) % len(pattern)]:
            correct += 1
    return correct / len(pattern)


def test_model_learns_the_players_habit():
    predictor = create_predictor("auto")
    train(predictor, HABIT, 60)
    assert predictor.ready
    assert accuracy_on(predictor, HABIT) == 1.0, "should predict every phase of the loop"


def test_model_adapts_when_the_player_changes_habit():
    predictor = create_predictor("auto")
    train(predictor, HABIT, 60)
    train(predictor, NEW_HABIT, 40)          # player switches tactics
    assert accuracy_on(predictor, NEW_HABIT) >= 0.75, "should re-learn the new pattern"


def test_model_survives_a_save_load_round_trip():
    if not SKLEARN_AVAILABLE:
        return                                # Markov fallback has no on-disk format
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_model.joblib")
    predictor = OnlinePlayerPredictor()
    train(predictor, HABIT, 60)
    try:
        assert predictor.save(path), "saving the trained model should work"
        reloaded = OnlinePlayerPredictor()
        assert reloaded.load(path)
        assert reloaded.n_samples == predictor.n_samples
        assert accuracy_on(reloaded, HABIT) == 1.0, "a reloaded model still knows the player"
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_markov_fallback_works_without_sklearn():
    predictor = create_predictor("markov")
    train(predictor, HABIT, 40)
    prediction = predictor.predict(ObservationContext())
    assert prediction, "the fallback must still predict something"
    assert max(prediction.items(), key=lambda kv: kv[1])[0] in HABIT


# ---------------------------------------------------------------------------
# Learning AI - the controller
# ---------------------------------------------------------------------------
def make_context(**overrides):
    base = dict(distance=225.0, self_health=1.0, player_health=1.0,
                player_attacking=False, player_attack_phase="none",
                player_blocking=False, player_dodging=False,
                player_attack_rate=0.5, time_since_own_attack=2.0, can_attack=True)
    base.update(overrides)
    return AIContext(**base)


def test_ai_counters_a_predicted_punch():
    """After learning "this player always punches", the AI should answer it."""
    ai = AdaptiveAIController()
    train(ai.predictor, [Action.LEFT_PUNCH], 40)
    ai.observation = ObservationContext()

    answers = [ai.choose_action(make_context()) for _ in range(200)]
    assert ai.counters_used > 0, "the AI never used what it learned"
    # Answers to a punch: strike first, guard, or evade - never just idle.
    useful = sum(1 for a in answers if a is not None)
    assert useful > len(answers) * 0.6, f"AI mostly idled: {useful}/{len(answers)}"
    # With the default mix the AI mostly beats a predicted punch to the punch.
    strikes = sum(1 for a in answers if a in (Action.LEFT_PUNCH, Action.RIGHT_PUNCH))
    assert strikes > len(answers) * 0.35, f"expected counter-attacks, got {strikes}/200"


def test_ai_ignores_a_prediction_when_a_real_opening_exists():
    """A stunned player is a fact; the model is only a guess."""
    ai = AdaptiveAIController()
    train(ai.predictor, [Action.LEFT_PUNCH], 40)
    ai.observation = ObservationContext()

    context = make_context(player_stunned=True, can_attack=True)
    attacks = sum(1 for _ in range(200)
                  if ai.choose_action(context) in (Action.LEFT_PUNCH, Action.RIGHT_PUNCH))
    assert attacks > 100, f"should punish the opening, only attacked {attacks}/200"


def test_learning_can_be_switched_off():
    ai = AdaptiveAIController(learning=False)
    train(ai.predictor, [Action.LEFT_PUNCH], 40)
    assert ai.choose_action(make_context()) in (None, Action.LEFT_PUNCH, Action.RIGHT_PUNCH,
                                                Action.BLOCK, Action.DODGE_LEFT,
                                                Action.DODGE_RIGHT)
    assert ai.read_action is None, "a frozen AI must not use reads"


# ---------------------------------------------------------------------------
# Learning handicap - bonus health while the AI is still cold
# ---------------------------------------------------------------------------
def test_cold_ai_starts_with_the_full_handicap():
    ai = AdaptiveAIController()
    assert ai.skill == 0.0
    assert ai.handicap_bonus() == settings.AI_HANDICAP_MAX_BONUS


def test_handicap_shrinks_once_the_ai_reads_the_player():
    ai = AdaptiveAIController()
    cold = ai.handicap_bonus()
    train(ai.predictor, HABIT, 30)            # a habit it can actually learn
    assert ai.skill > 0.5, f"should be reading the player, skill={ai.skill}"
    assert ai.handicap_bonus() < cold


def test_handicap_expires_even_against_an_unpredictable_player():
    """A player who never repeats himself must not fund the AI forever."""
    ai = AdaptiveAIController()
    context = ObservationContext()
    shuffled = [Action.LEFT_PUNCH, Action.BLOCK, Action.DODGE_RIGHT,
                Action.RIGHT_PUNCH, Action.DODGE_LEFT, Action.BLOCK,
                Action.DODGE_LEFT, Action.LEFT_PUNCH, Action.RIGHT_PUNCH]
    for i in range(settings.AI_HANDICAP_WARMUP_SAMPLES + 5):
        ai.predictor.observe(shuffled[(i * 7) % len(shuffled)], context)
    assert ai.handicap_bonus() == settings.AI_HANDICAP_MIN_BONUS


def test_handicap_is_capped_at_both_ends():
    ai = AdaptiveAIController()
    for samples in (0, 5, 20, 60, 500):
        ai.predictor.n_samples = samples
        bonus = ai.handicap_bonus()
        assert settings.AI_HANDICAP_MIN_BONUS <= bonus <= settings.AI_HANDICAP_MAX_BONUS


def test_no_handicap_without_learning():
    assert SimpleAIController().handicap_bonus() == 0
    assert AdaptiveAIController(learning=False).handicap_bonus() == 0


def test_timeout_is_decided_on_health_fractions():
    """With a bonus-health AI, raw HP would hand it every timeout."""
    player, ai, effects, combat = build_fight()
    ai.max_health = settings.AI_MAX_HEALTH + 60
    ai.health = 70.0          # 44% of its pool
    player.health = 60.0      # 60% of its pool
    assert combat.winner(player, ai, time_left=0.0) == "PLAYER"


# ---------------------------------------------------------------------------
# Input abstraction
# ---------------------------------------------------------------------------
def test_input_manager_always_has_a_keyboard_fallback():
    for mode in ("auto", "keyboard", "webcam", "arduino"):
        manager = InputManager.build(mode=mode)
        manager.start()
        try:
            assert manager.get("keyboard") is not None
            assert manager.get("keyboard").available
            manager.update(FRAME_TIME)
            assert isinstance(manager.poll(), list)
        finally:
            manager.stop()


# ---------------------------------------------------------------------------
def main() -> int:
    pygame.init()
    pygame.display.set_mode((320, 240))

    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL  {test.__name__}: {exc}")
        except Exception as exc:  # pragma: no cover
            failures += 1
            print(f"  ERROR {test.__name__}: {exc!r}")

    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    pygame.quit()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
