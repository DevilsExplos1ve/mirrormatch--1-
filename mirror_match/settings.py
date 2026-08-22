"""
Central configuration for Mirror Match.

Every tunable number lives here so that gameplay balance and, more
importantly, the motion-recognition thresholds can be tweaked without
digging through the game code.
"""

import os
# ---------------------------------------------------------------------------
# Display / timing
# ---------------------------------------------------------------------------
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
FPS = 60
WINDOW_TITLE = "MIRROR MATCH - Motion-Controlled Fighting"

# ---------------------------------------------------------------------------
# Round rules
# ---------------------------------------------------------------------------
ROUND_TIME = 60.0            # seconds
COUNTDOWN_TIME = 3           # "3, 2, 1, FIGHT!"
CALIBRATION_TIME = 2.0       # seconds of neutral pose recording

# ---------------------------------------------------------------------------
# Fighters
# ---------------------------------------------------------------------------
PLAYER_MAX_HEALTH = 100
AI_MAX_HEALTH = 100

PLAYER_START_X = 530         # centre x of the player fighter
AI_START_X = 755             # centre x of the AI fighter
GROUND_Y = 600               # y coordinate of the fighters' feet

FIGHTER_SCALE = 1.0          # global size multiplier for the drawn fighters

# ---------------------------------------------------------------------------
# Damage
# ---------------------------------------------------------------------------
LEFT_PUNCH_DAMAGE = 10
RIGHT_PUNCH_DAMAGE = 12
BLOCK_DAMAGE_MULTIPLIER = 0.2    # blocked hits deal 20% damage
BLOCK_PUSHBACK = 26              # pixels the attacker is pushed back on a block
HEAD_DAMAGE_MULTIPLIER = 1.25    # bonus for connecting with the head hitbox

# ---------------------------------------------------------------------------
# Attack timing (seconds).  A real fighting game feel needs three phases:
#   startup  -> the punch is winding up, no damage yet
#   active   -> the fist hitbox is live, damage can be dealt (once!)
#   recovery -> the fighter is committed and cannot act
# ---------------------------------------------------------------------------
ATTACK_STARTUP = 0.10
ATTACK_ACTIVE = 0.10
ATTACK_RECOVERY = 0.20
ATTACK_DURATION = ATTACK_STARTUP + ATTACK_ACTIVE + ATTACK_RECOVERY  # 0.40 s
ATTACK_COOLDOWN = 0.12       # extra delay after recovery before a new attack

HIT_STUN = 0.28              # seconds the victim is stunned after being hit
BLOCK_STUN = 0.05            # the blocker recovers almost immediately...
BLOCK_RECOIL_STUN = 0.22     # ...while the ATTACKER recoils off the guard.
                             # That difference ("frame advantage on block") is
                             # what turns a good read into a punish window.
HURT_FLASH_TIME = 0.18

# ---------------------------------------------------------------------------
# Blocking / dodging
# ---------------------------------------------------------------------------
BLOCK_HOLD_GRACE = 0.15      # how long a BLOCK event keeps the guard up
DODGE_DISTANCE = 130         # pixels moved sideways during a dodge
DODGE_DURATION = 0.30        # seconds
DODGE_COOLDOWN = 1.0         # seconds before another dodge is allowed
DODGE_INVULN_RATIO = 1.0     # fraction of the dodge that is invulnerable

MOVE_BOUNDS = (140, SCREEN_WIDTH - 140)   # fighters cannot leave this range

# Spacing: fighters slowly walk back to PREFERRED_GAP when they are idle so a
# few dodges can never leave them permanently out of punching range.
PREFERRED_GAP = 225          # pixels between the two body centres
MIN_FIGHT_GAP = 165          # they never walk through each other
MAX_FIGHT_GAP = 420          # hard cap, even right after a dodge

# ---------------------------------------------------------------------------
# Combo / score
# ---------------------------------------------------------------------------
COMBO_WINDOW = 2.0           # seconds between hits before the combo resets
MAX_COMBO_DISPLAY = 99
SCORE_PUNCH = 100
SCORE_COMBO_BONUS = 50       # multiplied by the current combo count
SCORE_DODGE = 25
SCORE_BLOCK = 25

# ---------------------------------------------------------------------------
# Webcam capture (processed small, game still renders at 1280x720)
# ---------------------------------------------------------------------------
WEBCAM_INDEX = 0
WEBCAM_WIDTH = 640
WEBCAM_HEIGHT = 480
WEBCAM_TARGET_FPS = 30
WEBCAM_PANEL_WIDTH = 320     # size of the on-screen debug panel
WEBCAM_PANEL_HEIGHT = 240
WEBCAM_PANEL_MARGIN = 16

# ---------------------------------------------------------------------------
# MOTION THRESHOLDS
# ---------------------------------------------------------------------------
# All spatial values are expressed in "shoulder widths" so that the detection
# works the same whether the player stands close to or far from the camera.
# All velocities are in shoulder widths per second.
#
# Lower the *_MIN values if your punches are not being detected;
# raise them if the game triggers actions when you are standing still.
# ---------------------------------------------------------------------------
MOTION_THRESHOLDS = {
    # --- punches -----------------------------------------------------------
    "punch_ready_extension": 0.85,   # arm must be this retracted to re-arm
    "punch_fire_extension": 1.05,    # arm extension that counts as "extended"
    "punch_min_velocity": 1.6,       # extension speed needed to fire a punch
    "punch_cooldown": 0.45,          # seconds between punches of the same hand
    "punch_max_hold": 0.60,          # forced reset if the arm stays extended

    # --- block -------------------------------------------------------------
    "block_hand_height": 0.10,       # wrists must be at/above shoulder line
    "block_hand_spread": 0.75,       # wrists must stay this close to centre
    "block_max_motion": 1.1,         # hands must be reasonably still
    "block_hold_time": 0.18,         # pose must persist before BLOCK fires

    # --- dodge -------------------------------------------------------------
    "dodge_min_velocity": 1.3,       # torso sideways speed
    "dodge_min_shift": 0.22,         # torso displacement from the neutral pose
    "dodge_cooldown": 0.8,

    # --- general -----------------------------------------------------------
    "min_visibility": 0.5,           # landmark confidence required
    "history_frames": 20,            # rolling window kept by the recognizer
    "velocity_window": 0.12,         # seconds used to compute velocities
}

# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------
AI_REACTION_TIME = 0.22          # seconds before the AI reacts to what it sees
AI_DECISION_INTERVAL = (0.28, 0.62)   # random think time between decisions
AI_AGGRESSION = 0.52             # base probability of attacking
AI_BLOCK_BIAS = 0.34
AI_DODGE_BIAS = 0.15
AI_PUNISH_BIAS = 0.55            # extra attack weight when the player is open
AI_PUNISH_ALERTNESS = 0.7        # chance of reacting fast to that opening

# ---------------------------------------------------------------------------
# Adaptive AI - the learning player model (see ai_model.py)
# ---------------------------------------------------------------------------
# The opponent trains a scikit-learn classifier on your actions *while you
# play* and counters the move it expects next.  These knobs decide how fast
# it learns and how hard it leans on what it has learned.
AI_LEARNING_ENABLED = True       # False = pure heuristics, no learning
AI_MODEL_KIND = "auto"           # "auto" | "sklearn" | "markov" | "none"
AI_HISTORY_LENGTH = 3            # how many past player actions the model sees
AI_MIN_SAMPLES = 12              # actions to watch before trusting a read
AI_PREDICT_MIN_CONFIDENCE = 0.35 # ignore predictions weaker than this
                                 # (random guessing would be 0.20)
AI_ADAPT_STRENGTH = 0.65         # 0 = ignore the model, 1 = always counter
AI_COUNTER_PUNCH_MIX = (0.60, 0.25, 0.15)   # answer to a predicted punch:
                                 # (strike first, guard, evade)
AI_EXPLORATION = 0.15            # chance of ignoring a read (stays beatable)
AI_LEARNING_RATE = 0.08          # SGD step size (constant: never stops adapting)
AI_L2_PENALTY = 1e-4             # regularisation
AI_REPLAY_BUFFER = 240           # recent samples kept for rehearsal
AI_REHEARSAL_BATCH = 8           # samples replayed after each new action
AI_SAVE_MODEL = True             # keep learning across sessions

# --- how well is the AI reading you? ---------------------------------------
# Every prediction is graded against what you actually did next (before the
# model trains on it), giving an honest "read accuracy" over a rolling window.
AI_ACCURACY_WINDOW = 25          # actions the rolling accuracy is measured over
AI_SKILL_FLOOR_ACCURACY = 0.20   # pure guessing with 5 possible actions
AI_SKILL_TARGET_ACCURACY = 0.55  # "it has your number" -> skill 1.0

# --- learning handicap ------------------------------------------------------
# A model that has not learned you yet fights worse than the plain heuristics,
# so the AI starts a round with bonus health that shrinks as its read skill
# grows.  Both ends are hard-capped: the bonus never exceeds MAX and never
# drops below MIN, and it is recalculated once per round (never mid-fight).
AI_HANDICAP_ENABLED = True
AI_HANDICAP_MAX_BONUS = 60       # extra HP while it cannot read you at all
AI_HANDICAP_MIN_BONUS = 0        # extra HP once it reads you well
AI_HANDICAP_WARMUP_SAMPLES = 40  # ...and it expires after this many observed
                                 # actions even if the reads never landed, so
                                 # an unpredictable player is not permanently
                                 # handing the AI bonus health.
AI_MODEL_PATH = os.path.join(os.path.dirname(__file__), "assets", "models",
                             "player_model.joblib")

# ---------------------------------------------------------------------------
# Feel / effects
# ---------------------------------------------------------------------------
SHAKE_ON_HIT = 12
SHAKE_ON_BLOCK = 5
PARTICLES_ON_HIT = 18
PARTICLES_ON_BLOCK = 10
ENABLE_SOUND = True

# ---------------------------------------------------------------------------
# Colours (dark futuristic arena)
# ---------------------------------------------------------------------------
COLOR_BG_TOP = (10, 12, 26)
COLOR_BG_BOTTOM = (26, 16, 44)
COLOR_GRID = (48, 62, 110)
COLOR_FLOOR = (18, 20, 38)
COLOR_FLOOR_LINE = (70, 90, 160)

COLOR_TEXT = (235, 240, 255)
COLOR_TEXT_DIM = (150, 160, 190)
COLOR_ACCENT = (0, 229, 255)      # player cyan
COLOR_ACCENT_2 = (255, 60, 120)   # AI magenta
COLOR_WARN = (255, 200, 60)
COLOR_OK = (80, 240, 160)
COLOR_PANEL = (14, 18, 34)
COLOR_PANEL_EDGE = (60, 80, 140)

PLAYER_COLORS = {
    "body": (0, 170, 210),
    "body_dark": (0, 110, 150),
    "trim": (120, 245, 255),
    "fist": (230, 250, 255),
}
AI_COLORS = {
    "body": (200, 40, 90),
    "body_dark": (140, 20, 60),
    "trim": (255, 140, 180),
    "fist": (255, 235, 240),
}

# ---------------------------------------------------------------------------
# Debug
# ---------------------------------------------------------------------------
SHOW_WEBCAM_PANEL_DEFAULT = True   # F1 toggles
SHOW_DEBUG_DEFAULT = False         # F2 toggles
SHOW_HITBOXES_DEFAULT = False      # shown together with F2
