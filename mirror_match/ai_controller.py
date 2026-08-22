"""
AI opponent.

    BaseAIController            <- the interface the game talks to
      |-- SimpleAIController    <- context-aware heuristics (the "instincts")
      +-- AdaptiveAIController  <- heuristics + a learning player model

`AdaptiveAIController` is the default opponent.  It keeps the heuristics as
a base behaviour and blends in counters to whatever the learned model
(`ai_model.OnlinePlayerPredictor`, a scikit-learn classifier trained live)
expects the player to do next:

    final weights = (1 - AI_ADAPT_STRENGTH) * instincts
                  +      AI_ADAPT_STRENGTH  * counters(prediction)

The game still only calls four methods, so the brain can be swapped again
without touching gameplay code::

    ai.observe_player_action(action)   # training data
    ai.observe_result(hit_result)      # what the exchange produced
    ai.update(dt, ai_fighter, player)  # returns an Action or None
    ai.choose_action(context)          # the policy itself
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple
import random

from . import settings
from .ai_model import ObservationContext, PlayerPredictor, create_predictor
from .inputs.actions import Action, ATTACK_ACTIONS


@dataclass
class AIContext:
    """Everything the policy is allowed to look at (no Pygame types)."""

    distance: float                 # horizontal distance between fighters
    self_health: float              # 0..1
    player_health: float            # 0..1
    player_attacking: bool
    player_attack_phase: str
    player_blocking: bool
    player_dodging: bool
    player_attack_rate: float       # attacks per second, recent average
    time_since_own_attack: float
    can_attack: bool
    player_recovering: bool = False # player is stuck in attack recovery
    player_stunned: bool = False    # player just got hit - free punish window


class BaseAIController:
    """Interface for every AI brain."""

    name = "base"

    def observe_player_action(self, action: Action) -> None:
        """Called for every standardised player action (the training data)."""

    def observe_result(self, result) -> None:
        """Called with each `HitResult` so the AI can learn what worked."""

    def choose_action(self, context: AIContext) -> Optional[Action]:
        """The policy.  Return None to stay idle."""
        return None

    def update(self, dt: float, me, opponent) -> Optional[Action]:
        """Called every frame; returns the action to perform right now."""
        return None

    def reset(self) -> None:
        pass

    # -- difficulty scaling --------------------------------------------
    @property
    def skill(self) -> float:
        """0..1 - how well this brain currently reads the player."""
        return 1.0

    def handicap_bonus(self) -> int:
        """Bonus HP the AI starts the round with (0 = no handicap)."""
        return 0

    def debug_info(self) -> dict:
        return {"ai": self.name}


def weighted_choice(weights: Dict[Action, float]) -> Action:
    """Pick an action proportionally to its weight."""
    total = sum(max(0.0, w) for w in weights.values())
    if total <= 0:
        return Action.IDLE
    roll = random.uniform(0, total)
    upto = 0.0
    for action, weight in weights.items():
        weight = max(0.0, weight)
        if upto + weight >= roll:
            return action
        upto += weight
    return Action.IDLE


def normalise(weights: Dict[Action, float]) -> Dict[Action, float]:
    total = sum(max(0.0, w) for w in weights.values())
    if total <= 0:
        return {action: 0.0 for action in weights}
    return {action: max(0.0, weight) / total for action, weight in weights.items()}


# ---------------------------------------------------------------------------
# Heuristic opponent - the AI's "instincts"
# ---------------------------------------------------------------------------
class SimpleAIController(BaseAIController):
    """
    Context aware but beatable, and completely deterministic in its rules:

    * reacts with a human-like delay (AI_REACTION_TIME)
    * blocks more when the player attacks a lot
    * dodges when the player is *spamming* attacks
    * punishes a blocking player by waiting, then attacking
    * takes a breather after its own attacks
    * gets slightly more defensive when its health is low
    """

    name = "simple"

    def __init__(self, difficulty: float = 1.0) -> None:
        self.difficulty = difficulty

        self.time = 0.0
        self.decision_timer = 0.0
        self.block_until = 0.0
        self.last_attack_time = -99.0
        self.player_attacks: Deque[float] = deque(maxlen=12)
        self.pending: List[Tuple[float, Action]] = []   # delayed perception
        self.perceived_player_action: Optional[Action] = None
        self.last_decision: Optional[Action] = None

    # ------------------------------------------------------------------
    def observe_player_action(self, action: Action) -> None:
        if action in (Action.NONE, Action.IDLE):
            return
        # The AI does not see the action instantly - it "reacts".
        self.pending.append((self.time + settings.AI_REACTION_TIME, action))
        if action in ATTACK_ACTIONS:
            self.player_attacks.append(self.time)

    def observe_result(self, result) -> None:
        pass

    # ------------------------------------------------------------------
    def update(self, dt: float, me, opponent) -> Optional[Action]:
        self.time += dt

        # Deliver delayed perceptions.
        ready = [item for item in self.pending if item[0] <= self.time]
        self.pending = [item for item in self.pending if item[0] > self.time]
        if ready:
            self.perceived_player_action = ready[-1][1]

        if me.defeated or opponent.defeated:
            return None

        # An opening: the player is stunned or stuck in the recovery frames of
        # an attack the AI just blocked or dodged.  This is where a fighting
        # game is won, so the AI is allowed to interrupt what it was doing -
        # but only on a probabilistic roll, so it never punishes perfectly.
        opening = ((opponent.is_stunned or opponent.attack_phase == "recovery")
                   and me.attack_cooldown <= 0)

        # Keep the guard up for the whole blocking window...
        if self.time < self.block_until:
            if opening and self._punish_roll(dt):
                self.block_until = 0.0      # ...unless there is a whiff to punish
                self.decision_timer = 0.0
            else:
                return Action.BLOCK

        if not me.can_act:
            return None

        self.decision_timer -= dt
        if self.decision_timer > 0.06 and opening and self._punish_roll(dt):
            self.decision_timer = 0.05
        if self.decision_timer > 0:
            return None

        context = self.build_context(me, opponent)
        action = self.choose_action(context)
        self.last_decision = action

        low, high = settings.AI_DECISION_INTERVAL
        self.decision_timer = random.uniform(low, high)

        if action is Action.BLOCK:
            # Hold the block for a while instead of a single frame.
            self.block_until = self.time + self.block_duration()
        elif action in ATTACK_ACTIONS:
            self.last_attack_time = self.time
        return action

    def block_duration(self) -> float:
        """How long one BLOCK decision keeps the guard up."""
        return random.uniform(0.35, 0.8)

    @staticmethod
    def _punish_roll(dt: float) -> bool:
        """
        Frame-rate independent reaction roll.  AI_PUNISH_ALERTNESS is roughly
        "how much of a 1/6 s window does it notice", so the AI reacts to an
        opening in a couple of frames on average instead of instantly.
        """
        chance = max(0.0, min(1.0, settings.AI_PUNISH_ALERTNESS * dt * 6.0))
        return random.random() < chance

    # ------------------------------------------------------------------
    def build_context(self, me, opponent) -> AIContext:
        recent = [t for t in self.player_attacks if self.time - t <= 4.0]
        return AIContext(
            distance=abs(me.x - opponent.x),
            self_health=me.health_ratio,
            player_health=opponent.health_ratio,
            player_attacking=opponent.is_attacking,
            player_attack_phase=opponent.attack_phase,
            player_blocking=opponent.is_blocking,
            player_dodging=opponent.is_dodging,
            player_attack_rate=len(recent) / 4.0,
            time_since_own_attack=self.time - self.last_attack_time,
            can_attack=me.attack_cooldown <= 0 and me.can_act,
            player_recovering=opponent.attack_phase == "recovery",
            player_stunned=opponent.is_stunned,
        )

    # ------------------------------------------------------------------
    def instinct_weights(self, context: AIContext) -> Dict[Action, float]:
        """Situational weights - the AI's reflexes, before any learning."""
        weights = {
            Action.LEFT_PUNCH: settings.AI_AGGRESSION * 0.5,
            Action.RIGHT_PUNCH: settings.AI_AGGRESSION * 0.5,
            Action.BLOCK: settings.AI_BLOCK_BIAS,
            Action.DODGE_LEFT: settings.AI_DODGE_BIAS * 0.5,
            Action.DODGE_RIGHT: settings.AI_DODGE_BIAS * 0.5,
            Action.IDLE: 0.20,
        }

        # 1. The player is throwing a punch right now -> defend.
        if context.player_attacking and context.player_attack_phase in ("startup", "active"):
            weights[Action.BLOCK] += 0.55 * self.difficulty
            weights[Action.DODGE_LEFT] += 0.15 * self.difficulty
            weights[Action.DODGE_RIGHT] += 0.15 * self.difficulty
            weights[Action.LEFT_PUNCH] *= 0.4
            weights[Action.RIGHT_PUNCH] *= 0.4

        # 2. The player attacks constantly -> start dodging out of the way.
        if context.player_attack_rate > 0.8:
            weights[Action.DODGE_LEFT] += 0.25
            weights[Action.DODGE_RIGHT] += 0.25
            weights[Action.BLOCK] += 0.2

        # 3. The player is turtling -> wait, then punish when the guard drops.
        if context.player_blocking:
            weights[Action.LEFT_PUNCH] *= 0.35
            weights[Action.RIGHT_PUNCH] *= 0.35
            weights[Action.IDLE] += 0.45
            weights[Action.BLOCK] *= 0.4

        # 4. The player just dodged away -> close in with an attack.
        if context.player_dodging:
            weights[Action.IDLE] += 0.3
            weights[Action.BLOCK] *= 0.5

        # 4b. PUNISH: the player is stunned or stuck in the recovery frames of
        #     a whiffed/blocked punch - that is the moment to hit back.
        if (context.player_stunned or context.player_recovering) and context.can_attack:
            weights[Action.LEFT_PUNCH] += settings.AI_PUNISH_BIAS
            weights[Action.RIGHT_PUNCH] += settings.AI_PUNISH_BIAS
            weights[Action.IDLE] *= 0.35
            weights[Action.BLOCK] *= 0.45

        # 5. Recovery time after its own attacks (do not be a spam machine).
        if context.time_since_own_attack < 0.8:
            weights[Action.LEFT_PUNCH] *= 0.3
            weights[Action.RIGHT_PUNCH] *= 0.3
            weights[Action.IDLE] += 0.3

        # 6. Out of punching range -> no point swinging.
        if context.distance > 260:
            weights[Action.LEFT_PUNCH] *= 0.2
            weights[Action.RIGHT_PUNCH] *= 0.2
            weights[Action.IDLE] += 0.2

        # 7. Hurt -> play safer.
        if context.self_health < 0.35:
            weights[Action.BLOCK] += 0.2
            weights[Action.DODGE_LEFT] += 0.1
            weights[Action.DODGE_RIGHT] += 0.1

        return self.apply_constraints(weights, context)

    @staticmethod
    def apply_constraints(weights: Dict[Action, float], context: AIContext) -> Dict[Action, float]:
        """Hard rules that override any policy (learned or not)."""
        if not context.can_attack:
            weights[Action.LEFT_PUNCH] = 0.0
            weights[Action.RIGHT_PUNCH] = 0.0
        return weights

    def choose_action(self, context: AIContext) -> Optional[Action]:
        action = weighted_choice(self.instinct_weights(context))
        return None if action is Action.IDLE else action

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.decision_timer = 0.0
        self.block_until = 0.0
        self.last_attack_time = -99.0
        self.player_attacks.clear()
        self.pending.clear()
        self.perceived_player_action = None

    def debug_info(self) -> dict:
        return {
            "ai": self.name,
            "decision": str(self.last_decision) if self.last_decision else "IDLE",
            "sees": str(self.perceived_player_action or Action.IDLE),
            "atk rate": round(len([t for t in self.player_attacks
                                   if self.time - t <= 4.0]) / 4.0, 2),
        }


# ---------------------------------------------------------------------------
# Adaptive opponent - learns the player and counters them
# ---------------------------------------------------------------------------
class AdaptiveAIController(SimpleAIController):
    """
    The heuristic fighter above, plus a learned model of the player.

    Loop, every exchange:
      1. `observe_player_action()` turns the action into a training sample
         (state before the action -> the action) and updates the model.
      2. `choose_action()` asks the model what the player will do next.
      3. If the model is confident enough, its probability distribution is
         turned into counter-weights and blended into the instincts.

    Deliberate limits so the fight stays fun: the model must have seen
    `AI_MIN_SAMPLES` actions, the read must beat `AI_PREDICT_MIN_CONFIDENCE`,
    the counter only gets `AI_ADAPT_STRENGTH` of the vote, and
    `AI_EXPLORATION` of all decisions ignore the read entirely.
    """

    name = "adaptive"

    # What answers what.  Weighted, not a single hard counter, so the AI
    # does not become a robot the moment it reads you.
    COUNTERS: Dict[Action, Dict[Action, float]] = {
        # Answers to a predicted punch are built from
        # settings.AI_COUNTER_PUNCH_MIX (see `counter_weights`), because the
        # right balance of "beat them to it / guard / step aside" is the main
        # thing to tune.  The two entries below are the fallback shape.
        Action.LEFT_PUNCH: {Action.BLOCK: 0.62, Action.DODGE_LEFT: 0.13,
                            Action.DODGE_RIGHT: 0.13, Action.RIGHT_PUNCH: 0.12},
        Action.RIGHT_PUNCH: {Action.BLOCK: 0.62, Action.DODGE_RIGHT: 0.13,
                             Action.DODGE_LEFT: 0.13, Action.LEFT_PUNCH: 0.12},
        # A raised guard cannot be punched through profitably - wait it out,
        # then hit the moment it drops.
        Action.BLOCK: {Action.IDLE: 0.50, Action.LEFT_PUNCH: 0.20,
                       Action.RIGHT_PUNCH: 0.20, Action.DODGE_LEFT: 0.05,
                       Action.DODGE_RIGHT: 0.05},
        Action.DODGE_LEFT: {Action.RIGHT_PUNCH: 0.40, Action.LEFT_PUNCH: 0.40,
                            Action.IDLE: 0.20},
        Action.DODGE_RIGHT: {Action.LEFT_PUNCH: 0.40, Action.RIGHT_PUNCH: 0.40,
                             Action.IDLE: 0.20},
    }

    def __init__(self, difficulty: float = 1.0, model_kind: str = None,
                 learning: bool = None) -> None:
        super().__init__(difficulty)
        self.learning = settings.AI_LEARNING_ENABLED if learning is None else learning
        kind = settings.AI_MODEL_KIND if model_kind is None else model_kind
        self.predictor: PlayerPredictor = create_predictor(kind if self.learning else "none")

        self.observation = ObservationContext()
        self.last_player_action_time = 0.0
        self.last_outcome = "none"
        self.read_action: Optional[Action] = None
        self.read_confidence = 0.0
        self.counters_used = 0

    # ------------------------------------------------------------------
    # Learning hooks
    # ------------------------------------------------------------------
    def observe_player_action(self, action: Action) -> None:
        super().observe_player_action(action)
        if self.learning and action not in (Action.NONE, Action.IDLE):
            # The observation snapshot describes the fight *before* this
            # action, which is exactly the situation we want to learn from.
            self.predictor.observe(action, self.observation)
        self.last_player_action_time = self.time

    def observe_result(self, result) -> None:
        """Remember how the player's last attack ended - a strong predictor."""
        if getattr(result, "attacker", None) == "PLAYER":
            self.last_outcome = result.outcome

    # ------------------------------------------------------------------
    def update(self, dt: float, me, opponent) -> Optional[Action]:
        # Refresh the model's view of the fight every frame (cheap: floats).
        self.observation = self._build_observation(me, opponent)
        return super().update(dt, me, opponent)

    def _build_observation(self, me, opponent) -> ObservationContext:
        recent = [t for t in self.player_attacks if self.time - t <= 4.0]
        return ObservationContext(
            player_health=opponent.health_ratio,
            ai_health=me.health_ratio,
            distance=min(1.0, abs(me.x - opponent.x) / 400.0),
            player_attack_rate=min(1.0, (len(recent) / 4.0) / 3.0),
            player_combo=min(1.0, opponent.combo / 5.0),
            ai_attacking=me.is_attacking,
            ai_blocking=me.is_blocking,
            time_since_last_action=min(2.0, self.time - self.last_player_action_time),
            last_outcome=self.last_outcome,
        )

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------
    def choose_action(self, context: AIContext) -> Optional[Action]:
        weights = self.instinct_weights(context)
        self.read_action, self.read_confidence = None, 0.0

        # An open punish window is a *fact*; a prediction is only a guess.
        # Without this rule the AI would read "another punch is coming",
        # block again, and never cash in the opening its read just created.
        open_punish = ((context.player_stunned or context.player_recovering)
                       and context.can_attack)

        if self.learning and self.predictor.ready and not open_punish:
            prediction = self.predictor.predict(self.observation)
            if prediction:
                best_action, confidence = max(prediction.items(), key=lambda kv: kv[1])
                explore = random.random() < settings.AI_EXPLORATION
                if confidence >= settings.AI_PREDICT_MIN_CONFIDENCE and not explore:
                    self.read_action = best_action
                    self.read_confidence = confidence
                    self.counters_used += 1
                    counter = self.counter_weights(prediction)
                    # If the player is *already* punching, the AI can see it -
                    # observation beats prediction, so the model only nudges.
                    strength = settings.AI_ADAPT_STRENGTH
                    if context.player_attacking:
                        strength *= 0.35
                    weights = self.blend(weights, counter, strength)
                    weights = self.apply_constraints(weights, context)

        action = weighted_choice(weights)
        return None if action is Action.IDLE else action

    @staticmethod
    def punch_counter(predicted: Action) -> Dict[Action, float]:
        """
        How to answer a predicted punch, from AI_COUNTER_PUNCH_MIX
        (strike, guard, evade):

        * **strike** - beat them to it.  The AI's punch lands during the
          player's start-up, which interrupts their attack outright: the
          strongest possible use of a read, but it whiffs if the timing is off.
        * **guard** - safe but not free: a blocked hit still chips 20 %, so an
          AI that only blocks slowly loses the damage race.
        * **evade** - zero damage, needs precise timing and has a cooldown.
        """
        strike, guard, evade = settings.AI_COUNTER_PUNCH_MIX
        # Step away from the incoming hand, mostly.
        near, far = ((Action.DODGE_LEFT, Action.DODGE_RIGHT)
                     if predicted is Action.LEFT_PUNCH
                     else (Action.DODGE_RIGHT, Action.DODGE_LEFT))
        return {
            Action.LEFT_PUNCH: strike * 0.5,
            Action.RIGHT_PUNCH: strike * 0.5,
            Action.BLOCK: guard,
            near: evade * 0.6,
            far: evade * 0.4,
        }

    def counter_weights(self, prediction: Dict[Action, float]) -> Dict[Action, float]:
        """Turn 'what the player will do' into 'what I should do about it'."""
        weights = {action: 0.0 for action in
                   (Action.LEFT_PUNCH, Action.RIGHT_PUNCH, Action.BLOCK,
                    Action.DODGE_LEFT, Action.DODGE_RIGHT, Action.IDLE)}
        for predicted_action, probability in prediction.items():
            if predicted_action in ATTACK_ACTIONS:
                answers = self.punch_counter(predicted_action)
            else:
                answers = self.COUNTERS.get(predicted_action)
            if not answers:
                continue
            for answer, share in answers.items():
                weights[answer] = weights.get(answer, 0.0) + probability * share
        return weights

    @staticmethod
    def blend(instincts: Dict[Action, float], counters: Dict[Action, float],
              strength: float) -> Dict[Action, float]:
        """Mix the two normalised distributions."""
        instincts = normalise(instincts)
        counters = normalise(counters)
        blended = {}
        for action in set(instincts) | set(counters):
            blended[action] = ((1.0 - strength) * instincts.get(action, 0.0)
                               + strength * counters.get(action, 0.0))
        return blended

    def block_duration(self) -> float:
        """
        A guard raised because the model predicted a punch is held longer:
        the prediction cannot say *when* the punch arrives, so the AI has to
        keep the guard up until it does (the punish logic in `update()` still
        lets it drop the guard early to counter-attack).
        """
        if self.read_action in ATTACK_ACTIONS:
            return random.uniform(0.7, 1.25)
        return super().block_duration()

    # ------------------------------------------------------------------
    # Difficulty scaling
    # ------------------------------------------------------------------
    @property
    def skill(self) -> float:
        """
        How well the model is reading this player right now (0..1), measured
        from graded predictions - not from how much data it has swallowed.
        """
        if not self.learning:
            return 1.0
        return self.predictor.skill

    def handicap_progress(self) -> float:
        """
        0..1 - how far the AI is through its "cold start", by whichever of two
        measures is further along:

        * **read skill** - it already has the player figured out, or
        * **warm-up**    - it has simply seen enough actions to have had a
          fair chance (AI_HANDICAP_WARMUP_SAMPLES).

        The warm-up half matters: against a player who never repeats himself
        the read accuracy stays at chance level forever, and without it the
        AI would keep its bonus health for the rest of time - punishing
        exactly the player who is doing it right.
        """
        if not self.learning:
            return 1.0
        warmup = self.predictor.n_samples / max(settings.AI_HANDICAP_WARMUP_SAMPLES, 1)
        return max(0.0, min(1.0, max(self.skill, warmup)))

    def handicap_bonus(self) -> int:
        """
        Bonus HP for the coming round.

        A cold model fights *worse* than plain heuristics - it has nothing to
        counter with yet - so it starts with up to AI_HANDICAP_MAX_BONUS extra
        health.  The bonus fades as `handicap_progress()` rises and is hard
        capped at both ends, so the fight never turns into a slog against a
        health sponge.  It is recalculated once per round, never mid-fight.
        """
        if not settings.AI_HANDICAP_ENABLED or not self.learning:
            return 0
        low = settings.AI_HANDICAP_MIN_BONUS
        high = settings.AI_HANDICAP_MAX_BONUS
        bonus = low + (high - low) * (1.0 - self.handicap_progress())
        return int(round(max(min(bonus, high), low)))

    # ------------------------------------------------------------------
    # Persistence / lifecycle
    # ------------------------------------------------------------------
    def load_model(self, path: str = None) -> bool:
        if not self.learning or not settings.AI_SAVE_MODEL:
            return False
        return self.predictor.load(path or settings.AI_MODEL_PATH)

    def save_model(self, path: str = None) -> bool:
        if not self.learning or not settings.AI_SAVE_MODEL:
            return False
        return self.predictor.save(path or settings.AI_MODEL_PATH)

    def forget_player(self) -> None:
        """Wipe everything learned about this player."""
        self.predictor.reset_learning()
        self.counters_used = 0

    def reset(self) -> None:
        """New round: keep the learned model, clear the sequence state."""
        super().reset()
        self.predictor.reset_round()
        self.last_outcome = "none"
        self.last_player_action_time = 0.0
        self.read_action = None
        self.read_confidence = 0.0

    # ------------------------------------------------------------------
    def debug_info(self) -> dict:
        info = super().debug_info()
        info["ai"] = self.name
        info["learning"] = "on" if self.learning else "off"
        info["read"] = (f"{self.read_action} {self.read_confidence:.2f}"
                        if self.read_action else "-")
        info["counters"] = self.counters_used
        info["skill"] = round(self.skill, 2)
        info["warmed up"] = f"{self.handicap_progress():.0%}"
        info["next bonus"] = f"{self.handicap_bonus()} hp"
        info.update(self.predictor.debug_info())
        return info
