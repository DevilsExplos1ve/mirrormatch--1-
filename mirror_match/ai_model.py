"""
Player modelling - the learning brain behind the AI opponent.

The prototype's hand-written Markov chain has been replaced by a real
**online-learning model from an open-source library (scikit-learn, BSD)**:

    scikit-learn SGDClassifier (multinomial logistic regression)
        trained incrementally with partial_fit() while you fight

Every action you perform becomes one training sample:

    features(what happened before)  ->  label(the action you just did)

so the model learns *your* habits ("after a blocked right punch this player
usually dodges left") and the AI counters the move it expects next.  Learning
happens live during the round - no offline training step - and the model is
saved to disk so the opponent keeps improving across sessions.

Design
------
* `PlayerPredictor`      - interface used by the AI controller.
* `OnlinePlayerPredictor`- scikit-learn implementation (the default).
* `MarkovPredictor`      - dependency-free fallback used only when
                           scikit-learn is not installed.  Same interface.

Nothing here imports Pygame, so the model can be trained/tested head-less.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple
import os
import random

from . import settings
from .inputs.actions import Action

# scikit-learn and NumPy are optional: the game must run without them.
try:  # pragma: no cover - depends on the local environment
    import numpy as np
    from sklearn.linear_model import SGDClassifier

    SKLEARN_AVAILABLE = True
    SKLEARN_ERROR = ""
except Exception as exc:  # pragma: no cover
    np = None
    SGDClassifier = None
    SKLEARN_AVAILABLE = False
    SKLEARN_ERROR = str(exc)

try:  # joblib ships with scikit-learn; used for saving the trained model
    import joblib

    JOBLIB_AVAILABLE = True
except Exception:  # pragma: no cover
    joblib = None
    JOBLIB_AVAILABLE = False


# The actions the model predicts (IDLE is never an explicit player action).
PREDICTABLE_ACTIONS: Tuple[Action, ...] = (
    Action.LEFT_PUNCH,
    Action.RIGHT_PUNCH,
    Action.BLOCK,
    Action.DODGE_LEFT,
    Action.DODGE_RIGHT,
)
ACTION_INDEX = {action: i for i, action in enumerate(PREDICTABLE_ACTIONS)}
OUTCOMES = ("hit", "blocked", "dodged", "none")

# Bumped whenever the feature layout changes - stops the game from loading a
# saved model that was trained on a different set of inputs.
FEATURE_VERSION = 1


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else float(value))


@dataclass
class ObservationContext:
    """
    Bounded snapshot of the fight, used as model input.

    Everything is already normalised to roughly 0..1 so the linear model
    needs no feature scaling.
    """

    player_health: float = 1.0
    ai_health: float = 1.0
    distance: float = 0.5              # normalised horizontal distance
    player_attack_rate: float = 0.0    # attacks per second / 3
    player_combo: float = 0.0          # combo / 5
    ai_attacking: bool = False
    ai_blocking: bool = False
    time_since_last_action: float = 1.0   # seconds, clipped to 2 s
    last_outcome: str = "none"            # what happened on the last exchange

    def as_features(self) -> List[float]:
        outcome = [1.0 if self.last_outcome == name else 0.0 for name in OUTCOMES]
        return [
            _clamp01(self.player_health),
            _clamp01(self.ai_health),
            _clamp01(self.distance),
            _clamp01(self.player_attack_rate),
            _clamp01(self.player_combo),
            1.0 if self.ai_attacking else 0.0,
            1.0 if self.ai_blocking else 0.0,
            _clamp01(self.time_since_last_action / 2.0),
        ] + outcome


# History length (how many past actions the model sees) and the resulting
# feature vector size.
HISTORY_LENGTH = settings.AI_HISTORY_LENGTH
FEATURE_SIZE = HISTORY_LENGTH * len(PREDICTABLE_ACTIONS) + 12


def build_features(history: List[Action], context: ObservationContext) -> List[float]:
    """
    Turn "the last N actions + the state of the fight" into a flat vector.

    The most recent action comes first, so the model can weight it strongest.
    Missing history (start of a round) is simply all zeros.
    """
    features: List[float] = []
    recent = list(history)[-HISTORY_LENGTH:][::-1]     # newest first
    for slot in range(HISTORY_LENGTH):
        one_hot = [0.0] * len(PREDICTABLE_ACTIONS)
        if slot < len(recent):
            index = ACTION_INDEX.get(recent[slot])
            if index is not None:
                one_hot[index] = 1.0
        features.extend(one_hot)
    features.extend(context.as_features())
    return features


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
class PlayerPredictor:
    """Learns the player's habits and predicts their next action."""

    name = "none"
    kind = "none"

    def __init__(self) -> None:
        self.history: Deque[Action] = deque(maxlen=max(HISTORY_LENGTH, 4))
        self.n_samples = 0
        self.last_prediction: Dict[Action, float] = {}
        self.status = ""
        # Rolling record of "did the model call the last action correctly?".
        # Scored *before* training on it, so it measures real predictive
        # skill, not memorisation (standard prequential evaluation).
        self.recent_hits: Deque[bool] = deque(maxlen=settings.AI_ACCURACY_WINDOW)

    # -- training ------------------------------------------------------
    def observe(self, action: Action, context: ObservationContext) -> None:
        """
        One exchange: first score the model's standing prediction against
        what the player actually did (test), then learn from it (train).
        """
        if action not in PREDICTABLE_ACTIONS:
            return
        self._score_prediction(action, context)
        self._train(action, context)
        self.history.append(action)
        self.n_samples += 1

    def _train(self, action: Action, context: ObservationContext) -> None:
        """Subclass hook: learn from one sample."""

    def _score_prediction(self, action: Action, context: ObservationContext) -> None:
        prediction = self.predict(context)
        if not prediction:
            return
        best = max(prediction.items(), key=lambda kv: kv[1])[0]
        self.recent_hits.append(best == action)

    # -- how well is it reading the player? ----------------------------
    @property
    def scored(self) -> int:
        """How many predictions have been graded so far."""
        return len(self.recent_hits)

    @property
    def read_accuracy(self) -> float:
        """Share of correctly predicted actions over the recent window."""
        if not self.recent_hits:
            return 0.0
        return sum(self.recent_hits) / len(self.recent_hits)

    @property
    def skill(self) -> float:
        """
        0..1 - how well the model currently reads this player.

        0 means "no better than guessing" (or not enough data yet), 1 means it
        hits `AI_SKILL_TARGET_ACCURACY`.  Early on the score is also scaled by
        how many predictions have actually been graded, so a fresh model is
        never credited with skill it has not demonstrated.
        """
        if not self.recent_hits:
            return 0.0
        floor = settings.AI_SKILL_FLOOR_ACCURACY
        target = settings.AI_SKILL_TARGET_ACCURACY
        raw = (self.read_accuracy - floor) / max(target - floor, 1e-6)
        maturity = min(1.0, self.scored / max(settings.AI_ACCURACY_WINDOW, 1))
        return max(0.0, min(1.0, raw)) * maturity

    # -- inference -----------------------------------------------------
    def predict(self, context: ObservationContext) -> Dict[Action, float]:
        return {}

    @property
    def ready(self) -> bool:
        return self.n_samples >= settings.AI_MIN_SAMPLES

    # -- persistence ---------------------------------------------------
    def save(self, path: str) -> bool:
        return False

    def load(self, path: str) -> bool:
        return False

    def reset_round(self) -> None:
        """New round: forget the action sequence, keep what was learned."""
        self.history.clear()

    def reset_learning(self) -> None:
        """Wipe everything the model has learned about this player."""
        self.history.clear()
        self.n_samples = 0
        self.last_prediction = {}
        self.recent_hits.clear()

    # -- debug ---------------------------------------------------------
    def top_prediction(self) -> Tuple[Optional[Action], float]:
        if not self.last_prediction:
            return None, 0.0
        action, probability = max(self.last_prediction.items(), key=lambda kv: kv[1])
        return action, probability

    def debug_info(self) -> dict:
        action, probability = self.top_prediction()
        return {
            "model": self.name,
            "samples": self.n_samples,
            "predicts": str(action) if action else "-",
            "p": round(probability, 2),
            "read acc": f"{self.read_accuracy:.0%} ({self.scored})",
            "skill": round(self.skill, 2),
        }


# ---------------------------------------------------------------------------
# scikit-learn implementation (the default)
# ---------------------------------------------------------------------------
class OnlinePlayerPredictor(PlayerPredictor):
    """
    Multinomial logistic regression trained online with `partial_fit`.

    Why this model:
    * `SGDClassifier(loss="log_loss")` gives **calibrated probabilities**, so
      the AI can decide *how much* to trust a read instead of blindly
      countering.
    * `partial_fit` learns from a single sample at a time - perfect for a
      60-second round where the player changes tactics mid-fight.
    * A constant learning rate (instead of a decaying schedule) keeps the
      model adapting forever, so switching your habits fools it again.
    * A small **rehearsal buffer** replays recent samples after every new
      one, which makes the model pick up a new pattern within a handful of
      exchanges instead of a hundred.
    """

    name = "sklearn-sgd"
    kind = "sklearn"

    def __init__(self, learning_rate: float = settings.AI_LEARNING_RATE) -> None:
        super().__init__()
        self.model = SGDClassifier(
            loss="log_loss",              # -> predict_proba()
            penalty="l2",
            alpha=settings.AI_L2_PENALTY,
            learning_rate="constant",     # never stops adapting
            eta0=learning_rate,
            fit_intercept=True,
            random_state=0,
        )
        self.classes = np.array(range(len(PREDICTABLE_ACTIONS)))
        self.fitted = False
        # Recent samples replayed after each update (fast adaptation).
        self.buffer: Deque[Tuple[List[float], int]] = deque(
            maxlen=settings.AI_REPLAY_BUFFER)
        self.status = "learning"

    # ------------------------------------------------------------------
    def _train(self, action: Action, context: ObservationContext) -> None:
        # Features describe the situation BEFORE this action was taken.
        features = build_features(list(self.history), context)
        label = ACTION_INDEX[action]

        try:
            x = np.asarray([features], dtype=np.float64)
            y = np.asarray([label], dtype=np.int64)
            self.model.partial_fit(x, y, classes=self.classes)
            self.fitted = True

            self.buffer.append((features, label))
            self._rehearse()
        except Exception as exc:  # pragma: no cover - never break the game
            self.status = f"learning failed: {exc}"

    def _rehearse(self) -> None:
        """Replay a few recent samples so new habits are learned quickly."""
        batch_size = min(settings.AI_REHEARSAL_BATCH, len(self.buffer))
        if batch_size <= 0:
            return
        batch = random.sample(list(self.buffer), batch_size)
        x = np.asarray([item[0] for item in batch], dtype=np.float64)
        y = np.asarray([item[1] for item in batch], dtype=np.int64)
        self.model.partial_fit(x, y, classes=self.classes)

    # ------------------------------------------------------------------
    def predict(self, context: ObservationContext) -> Dict[Action, float]:
        if not self.fitted:
            self.last_prediction = {}
            return {}
        try:
            features = np.asarray([build_features(list(self.history), context)],
                                  dtype=np.float64)
            probabilities = self.model.predict_proba(features)[0]
            prediction = {}
            for class_index, probability in zip(self.model.classes_, probabilities):
                prediction[PREDICTABLE_ACTIONS[int(class_index)]] = float(probability)
            self.last_prediction = prediction
            return prediction
        except Exception:  # pragma: no cover
            self.last_prediction = {}
            return {}

    # ------------------------------------------------------------------
    def save(self, path: str) -> bool:
        if not JOBLIB_AVAILABLE or not self.fitted:
            return False
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            joblib.dump({
                "feature_version": FEATURE_VERSION,
                "feature_size": FEATURE_SIZE,
                "history_length": HISTORY_LENGTH,
                "n_samples": self.n_samples,
                "recent_hits": list(self.recent_hits),
                "model": self.model,
            }, path)
            return True
        except Exception as exc:  # pragma: no cover
            self.status = f"save failed: {exc}"
            return False

    def load(self, path: str) -> bool:
        if not JOBLIB_AVAILABLE or not os.path.exists(path):
            return False
        try:
            data = joblib.load(path)
            # Refuse models trained on a different feature layout.
            if data.get("feature_version") != FEATURE_VERSION or \
                    data.get("feature_size") != FEATURE_SIZE:
                self.status = "saved model ignored (different feature layout)"
                return False
            self.model = data["model"]
            self.n_samples = int(data.get("n_samples", 0))
            self.recent_hits = deque(data.get("recent_hits", []),
                                     maxlen=settings.AI_ACCURACY_WINDOW)
            self.fitted = True
            self.status = (f"loaded {self.n_samples} past samples "
                           f"(read accuracy {self.read_accuracy:.0%})")
            return True
        except Exception as exc:  # pragma: no cover
            self.status = f"load failed: {exc}"
            return False

    def reset_learning(self) -> None:
        super().reset_learning()
        self.__init__()   # fresh, untrained model


# ---------------------------------------------------------------------------
# Fallback: the old Markov counting, kept only for machines without sklearn
# ---------------------------------------------------------------------------
class MarkovPredictor(PlayerPredictor):
    """
    Variable-order Markov chain over the player's action sequence.

    This is no longer the AI's brain - it only stands in when scikit-learn
    is unavailable, so the opponent still adapts (just more crudely: it sees
    action sequences only, not the state of the fight).
    """

    name = "markov-fallback"
    kind = "markov"

    def __init__(self, order: int = max(1, HISTORY_LENGTH)) -> None:
        super().__init__()
        self.order = order
        self.counts: Dict[Tuple[Action, ...], Dict[Action, int]] = defaultdict(
            lambda: defaultdict(int))
        self.status = "scikit-learn not installed - using Markov fallback"

    def _train(self, action: Action, context: ObservationContext) -> None:
        for n in range(1, self.order + 1):
            if len(self.history) >= n:
                key = tuple(list(self.history)[-n:])
                self.counts[key][action] += 1

    def predict(self, context: ObservationContext) -> Dict[Action, float]:
        history = list(self.history)
        for n in range(min(self.order, len(history)), 0, -1):
            table = self.counts.get(tuple(history[-n:]))
            if table:
                total = sum(table.values())
                if total >= settings.AI_MIN_SAMPLES // 2:
                    prediction = {action: count / total for action, count in table.items()}
                    self.last_prediction = prediction
                    return prediction
        self.last_prediction = {}
        return {}

    def reset_learning(self) -> None:
        super().reset_learning()
        self.counts.clear()


# ---------------------------------------------------------------------------
def create_predictor(kind: str = "auto") -> PlayerPredictor:
    """
    Build the best available player model.

    kind: "auto" (sklearn, else Markov), "sklearn", "markov" or "none".
    """
    if kind == "none":
        return PlayerPredictor()
    if kind in ("auto", "sklearn") and SKLEARN_AVAILABLE:
        return OnlinePlayerPredictor()
    if kind == "sklearn" and not SKLEARN_AVAILABLE:
        print(f"[ai] scikit-learn unavailable ({SKLEARN_ERROR}) - using Markov fallback")
    return MarkovPredictor()
