# MIRROR MATCH

A motion-controlled 2D fighting game prototype in Python + Pygame.
You punch, block and dodge in front of your webcam; a stylised fighter on
screen does the same and trades blows with an AI opponent.

**Version 1 uses a webcam only - no Arduino, no MPU6050, no gloves.**
The whole input layer is an abstraction (`BaseInput`), so the planned
Arduino UNO Q sensor gloves can be plugged in later without touching a
single line of gameplay code.

```
python main.py
```

Works immediately with the keyboard even if the camera, OpenCV or MediaPipe
are missing or broken.

---

## 1. Architecture

```
        WebcamInput            KeyboardInput          ArduinoInput (future)
             |                       |                        |
      PoseDetector (MediaPipe)       |               USB serial / IMU gloves
             |                       |                        |
      MotionRecognizer               |                        |
             |                       |                        |
             +-----------+-----------+------------------------+
                         |
                    InputManager          <-- merges every backend
                         |
                 standardised ActionEvents
        LEFT_PUNCH  RIGHT_PUNCH  BLOCK  DODGE_LEFT  DODGE_RIGHT  IDLE
                         |
                       Game            <-- state machine + main loop
                    /    |     \
             Fighter  CombatSystem  AdaptiveAIController
                         |               |
                         |         PlayerPredictor  <-- scikit-learn model,
                         |         (ai_model.py)        trained while you play
              EffectsManager + UI (HUD, webcam panel, debug)
```

Rules the architecture enforces:

* **The game never imports MediaPipe, OpenCV or pyserial.** Only
  `mirror_match/inputs/*` does. `game.py` deals with `Action` values.
* **Every backend produces the same events.** Keyboard and webcam are
  interchangeable, which makes debugging the combat engine trivial.
* **One class, one responsibility.** Pose estimation, motion classification,
  input merging, fighter state, combat rules, AI, effects and UI are all
  separate files.

| File | Responsibility |
|---|---|
| `main.py` | entry point, command-line flags |
| `mirror_match/settings.py` | every tunable constant (balance + motion thresholds) |
| `mirror_match/game.py` | state machine, main loop, input -> fighter translation |
| `mirror_match/fighter.py` | fighter state machine, hitboxes, vector character art |
| `mirror_match/combat.py` | damage, blocking, dodging, combos, scoring |
| `mirror_match/ai_controller.py` | AI interface, heuristic instincts, adaptive (learning) opponent |
| `mirror_match/ai_model.py` | the learning player model (scikit-learn, online) |
| `mirror_match/effects.py` | particles, damage numbers, trails, screen shake |
| `mirror_match/ui.py` | arena, HUD, webcam panel, debug overlay, menus |
| `mirror_match/audio.py` | optional sound (generated if no files exist) |
| `mirror_match/inputs/actions.py` | `Action` / `ActionEvent` - the shared vocabulary |
| `mirror_match/inputs/base_input.py` | `BaseInput` interface |
| `mirror_match/inputs/input_manager.py` | merges backends, exposes them to the game |
| `mirror_match/inputs/keyboard_input.py` | keyboard fallback |
| `mirror_match/inputs/webcam_input.py` | threaded camera capture + event queue |
| `mirror_match/inputs/pose_detector.py` | MediaPipe wrapper (both API generations) |
| `mirror_match/inputs/motion_recognizer.py` | landmarks -> punches / block / dodge |
| `mirror_match/inputs/arduino_input.py` | future glove backend (ready, inactive) |
| `tests/test_pipeline.py` | offline tests, no camera needed |

---

## 2. Folder structure

```
ArduinoGame/
├── main.py                       # run this
├── download_model.py             # only needed for MediaPipe >= 1.0
├── requirements.txt
├── run.bat                       # Windows double-click launcher
├── README.md
├── tests/
│   └── test_pipeline.py
└── mirror_match/
    ├── __init__.py
    ├── settings.py
    ├── game.py
    ├── fighter.py
    ├── combat.py
    ├── ai_controller.py
    ├── ai_model.py
    ├── effects.py
    ├── ui.py
    ├── audio.py
    ├── inputs/
    │   ├── __init__.py
    │   ├── actions.py
    │   ├── base_input.py
    │   ├── input_manager.py
    │   ├── keyboard_input.py
    │   ├── webcam_input.py
    │   ├── pose_detector.py
    │   ├── motion_recognizer.py
    │   └── arduino_input.py
    └── assets/
        ├── models/               # pose model + the learned player_model.joblib
        └── sounds/               # drop hit.wav / block.wav ... here (optional)
```

No copyrighted assets are used or required - the fighters, the arena and
the effects are all drawn with Pygame primitives, and the sounds are
synthesised at runtime.

---

## 3. Installation (Windows)

```bat
cd path\to\ArduinoGame

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

Minimum (keyboard only):

```bat
pip install pygame
```

Full motion control **and** the learning AI:

```bat
pip install pygame opencv-python "mediapipe>=0.10.9,<1.0" "numpy<2" scikit-learn
```

`scikit-learn` powers the adaptive opponent (section 9).  Without it the game
still runs - the AI falls back to a simpler counting model.

> **MediaPipe 1.0 note.** MediaPipe 1.x removed the old `mp.solutions.pose`
> API and uses the Tasks API instead, which needs a model file.
> The game supports **both**. If you end up on MediaPipe 1.x, run once:
>
> ```bat
> python download_model.py
> ```
>
> That downloads `pose_landmarker_lite.task` (~6 MB, published by Google)
> into `mirror_match/assets/models/`. Pinning `mediapipe<1.0` avoids the
> download entirely.

Python 3.9 - 3.12 recommended.

---

## 4. How to run

```bat
python main.py                      # keyboard + webcam if one is found
python main.py --input keyboard     # skip the camera completely
python main.py --input webcam       # keyboard + webcam
python main.py --camera 1           # second camera
python main.py --no-sound
python main.py --ai simple          # heuristics only, no learning
python main.py --ai-model markov    # force the no-dependency fallback model
python main.py --no-learn           # freeze the AI (no training, no saving)
python main.py --reset-ai           # forget everything it learned about you
python main.py --input arduino --port COM5    # future gloves
```

Offline tests (no camera, no display):

```bat
python tests\test_pipeline.py
```

### Game flow

`MENU` → `CALIBRATION` (webcam only) → `COUNTDOWN` (3, 2, 1, FIGHT!) →
`PLAYING` → `GAME_OVER`, with `PAUSED` available at any time.

* Round timer: 60 s. When it runs out, the fighter with the larger *share*
  of their health remaining wins (the AI's learning handicap can give it a
  bigger pool - see section 9).
* Both fighters start at 100 HP, except that a freshly-trained AI gets
  temporary bonus health while it learns you (section 9). Left punch = 10, right punch = 12,
  head hits = ×1.25, blocked hits = ×0.2, dodged hits = 0.
* Score: punch +100, combo bonus +50 × combo, successful dodge +25,
  successful block +25.
* `PLAYER WINS` / `AI WINS` / `DRAW`, then **R** to restart.

---

## 5. Controls

### Keyboard (always available)

| Key | Action |
|---|---|
| `A` | left punch |
| `D` | right punch |
| `S` | block (hold) |
| `Q` | dodge left |
| `E` | dodge right |
| `P` | pause |
| `R` | restart |
| `ENTER` | start / skip calibration |
| `ESC` | back to menu, quit from the menu |
| `F1` | toggle the webcam debug panel |
| `F2` | toggle the debug overlay (FPS, states, cooldowns, confidence) |
| `F3` | toggle hitbox display |

### Webcam

| Motion | Action |
|---|---|
| left hand punches forward | `LEFT PUNCH` |
| right hand punches forward | `RIGHT PUNCH` |
| both hands up beside the head, held still | `BLOCK` |
| torso steps quickly to your left | `DODGE LEFT` |
| torso steps quickly to your right | `DODGE RIGHT` |

The keyboard stays active while the webcam runs, so you can mix both.

---

## 6. Calibration

When a camera is available the game calibrates before every match:

1. `STAND IN FRONT OF CAMERA` - step back until your head, shoulders,
   elbows and hands are all inside the frame (about 1.5 - 2 m away).
2. `CALIBRATING...` - stand upright with relaxed arms for ~2 seconds.
3. `READY!` - the countdown starts.

The neutral pose records your **shoulder width** (used as the unit of
measurement for everything else), your **body centre** and your resting
**arm extension**. Because all thresholds are expressed in shoulder widths,
detection keeps working whether you are near or far from the camera.

Press `ENTER` to skip calibration and play on the keyboard.
If the recogniser sees nobody, the progress bar restarts and the hint stays
on `STAND IN FRONT OF CAMERA` - it will never start a match with a
calibration built from an empty room.

---

## 7. How the motion recognition works

```
camera frame (640x480, worker thread)
    |
    |  RAW frame (never mirrored!)  ->  PoseDetector (MediaPipe)
    v
33 body landmarks  ->  we keep 11 (shoulders, elbows, wrists, hands, hips, nose)
    |
    v
MotionRecognizer
    - normalises everything by shoulder width
    - keeps a 20-frame history
    - computes velocities over a ~0.12 s window
    - runs one state machine per hand
    v
ActionEvent(LEFT_PUNCH, confidence=0.87, source="webcam")
    |
    v
queue -> InputManager -> Game
```

### Punch detection (why it is not `if wrist.x > threshold`)

Each hand has its own state machine:

```
READY --(extension > fire threshold AND extension speed > threshold)--> FIRED
FIRED --(~80 ms)--> RECOVERY --(arm retracted again, or timeout)--> READY
```

* **Extension** is a 3D measure: how far the wrist is from its shoulder in
  the image *plus* how far it has come towards the camera (MediaPipe's `z`),
  all divided by shoulder width. A hand hanging by your hip counts as
  *retracted*, not extended, so resting arms never look like a punch.
* **Velocity** is the change of that extension over ~0.12 s. A slow reach
  (adjusting your guard, scratching your nose) never fires: it moves the
  hand to `RECOVERY` instead, and the hand has to come back to the guard
  position before it can punch again.
* A **cooldown** (`punch_cooldown`, 0.45 s) plus the `FIRED`/`RECOVERY`
  states guarantee one discrete event per punch - holding your arm out does
  nothing at all.
* **Confidence** blends how far and how fast the arm went (shown in the
  webcam panel as `CONFIDENCE: 0.91`).

### Block detection

Both wrists at or above shoulder height, close to the body centre, moving
slowly, **held for 0.18 s** before `BLOCK` is emitted. While a hand is
mid-punch the guard is ignored, so a punch and a block can never be
reported in the same frame.

### Dodge detection

The shoulder-centre x position is tracked over time. If it moves faster
than `dodge_min_velocity` **and** has shifted more than `dodge_min_shift`
away from the calibrated centre **in the same direction**, a dodge fires,
followed by a 0.8 s cooldown. Returning to the centre does not trigger a
second dodge.

### Left / right and mirroring (important)

* The preview panel is **mirrored** (selfie view) because that is what
  people expect.
* Detection runs on the **raw, un-mirrored** frame. MediaPipe is trained on
  normal images, so feeding it a mirrored frame would swap the `LEFT_*` and
  `RIGHT_*` labels. Running on the raw frame means `left_wrist` really is
  **your left hand**, so `LEFT PUNCH` in the game is your left fist.
* The debug skeleton is drawn with `x -> 1 - x` to match the mirrored
  preview.
* Same logic for dodges: in a raw frame, stepping to *your* left moves your
  body towards higher x, so `x velocity > 0` means `DODGE_LEFT`.

### Performance

Capture + pose estimation run in a **worker thread** at 640×480 and push
events into a queue; the Pygame loop drains that queue and keeps rendering
at 1280×720 / 60 FPS. The preview surface is only rebuilt when a new camera
frame actually arrives.

### Tuning

Everything lives in `settings.MOTION_THRESHOLDS`. Turn on `F1` + `F2` and
watch `L ext` / `R ext` / `L state` / `R state` while you move:

| Symptom | Fix |
|---|---|
| punches not detected | lower `punch_fire_extension` (e.g. 0.95) and/or `punch_min_velocity` (e.g. 1.2) |
| random punches while idle | raise `punch_min_velocity`, raise `punch_ready_extension` |
| double punches | raise `punch_cooldown` |
| block never triggers | raise `block_hand_height` (e.g. 0.20), raise `block_max_motion` |
| block triggers while punching | lower `block_max_motion` |
| dodges too sensitive | raise `dodge_min_velocity` / `dodge_min_shift` |

---

## 8. Combat system

* **Attack phases** - every punch is 400 ms: 100 ms startup, 100 ms active,
  200 ms recovery, then a 120 ms cooldown. Damage happens only during the
  active window.
* **Hitboxes** - each fighter has a body box, a head box and a fist box per
  hand. The fist box is live only during the active phase, and a single
  attack can deal damage only once (`hit_registered`), no matter how many
  frames overlap.
* **Blocking** - damage × 0.2, the attacker is pushed back 26 px, the
  attacker's combo resets, the defender scores +25 and a shield effect
  flashes.  The attacker also *recoils* off the guard (0.22 s) while the
  blocker recovers almost instantly (0.05 s): that difference is **frame
  advantage on block**, and it is what lets a good read be converted into a
  counter-attack instead of just surviving.
* **Dodging** - 130 px sideways over 300 ms, fully invulnerable, 1 s
  cooldown shown by the `DODGE` bar under the health bar. A dodged attack
  deals 0 damage, prints `MISS` and breaks the attacker's combo.
* **Combos** - consecutive clean hits within 2 s: `COMBO x3` with a timer
  bar; combo breaks on a miss, on a block or when you get hit.
* **Feel** - screen shake, hit flash, impact particles, floating damage
  numbers, fist trails, dodge ghosts and optional sound.
* **Spacing** - both fighters drift back to punching range when idle, so a
  dodge war can never leave them stranded out of reach.

---

## 9. AI opponent - it learns you and counters

The opponent is `AdaptiveAIController`: fighting-game instincts plus a
**machine-learning model of you** that is trained live, mid-round.

### The model

`mirror_match/ai_model.py` uses **scikit-learn** (BSD-licensed, open source):

```python
SGDClassifier(loss="log_loss",        # multinomial logistic regression
              learning_rate="constant", eta0=0.08)
```

* **Online.** Every action you take is one training sample, fed with
  `partial_fit()` - there is no offline training step and no dataset to ship.
* **Probabilistic.** `predict_proba()` gives calibrated odds over your five
  actions, so the AI knows *how much* to trust a read instead of blindly
  countering.
* **Never stops adapting.** A constant learning rate (instead of the usual
  decaying schedule) means changing your habits fools it again.
* **Fast to learn.** A small rehearsal buffer replays recent samples after
  each new one, so a new pattern is picked up within a handful of exchanges.

What one training sample looks like:

```
features(state BEFORE the action)                       ->  label
  last 3 actions (one-hot)                                  the action
  your health, AI health, distance                          you just
  your recent attack rate, your combo                       performed
  is the AI attacking / blocking right now
  time since your last action
  how your last attack ended (hit / blocked / dodged)
```

That is 27 numbers, all normalised to 0..1, so the model learns things like
*"after a blocked right punch, at close range, this player dodges left."*

### Turning a prediction into a counter

```
predicted next player action  ->  weighted answer
  LEFT / RIGHT PUNCH          ->  60% strike first, 25% guard, 15% evade
  BLOCK                       ->  50% wait it out, 40% attack, 10% reposition
  DODGE LEFT / RIGHT          ->  80% attack, 20% hold position
```

Striking first is the strongest answer to a read: the AI's punch lands during
your start-up frames, which interrupts your attack outright (a *counter-hit*).
The mix lives in `settings.AI_COUNTER_PUNCH_MIX` if you prefer a more
defensive opponent.

The answer is then **blended** with the AI's instincts rather than replacing
them:

```
final = (1 - AI_ADAPT_STRENGTH) * instincts + AI_ADAPT_STRENGTH * counters
```

Two rules keep the learning honest:

* **Observation beats prediction.** While you are visibly mid-punch, the
  model's vote is cut to 35% - the AI can *see* the attack, it does not need
  to guess.
* **A real opening beats any read.** If you are stunned or stuck in recovery
  frames, the AI ignores the prediction entirely and punishes.

### Cold-start handicap - bonus health that fades as it learns you

A model that has not met you yet fights *worse* than plain heuristics: it has
nothing to counter with, so the first round used to be a free win.  The AI
therefore starts each round with bonus health that scales with how well it is
actually reading you:

```
bonus HP = 60 x (1 - progress)          progress = max(read skill, warm-up)
```

* **read skill** - graded predictions, not sample count.  Every prediction is
  scored against what you actually did next *before* the model trains on it
  (prequential evaluation), giving an honest rolling accuracy.  Chance level
  is 20% (five actions); 55% counts as "it has your number" and the bonus is
  gone.
* **warm-up** - the bonus also expires after `AI_HANDICAP_WARMUP_SAMPLES`
  (40) observed actions *even if the reads never landed*.  Without this, a
  player who never repeats himself would be handing the AI +60 HP forever -
  punishing exactly the person who is playing well.

Both ends are hard capped (`AI_HANDICAP_MIN_BONUS` .. `AI_HANDICAP_MAX_BONUS`),
the value is recalculated once per round and never changes mid-fight, and the
round timer compares **health fractions**, so the bigger pool cannot win a
timeout on raw HP alone.

Typical progression against a habitual player (measured, model persisted
between rounds):

| Round | Bonus | AI max HP | Read accuracy |
|---|---|---|---|
| 1 | +60 | 160 | - (cold) |
| 2 | +14 | 114 | 76% |
| 3 | +0 | 100 | 64%+ |

The HUD shows it live under the AI's health bar: `READ 56%  +60 HP` with a
bar that fills as the model gets your number - and empties the bonus as it
does.  `--ai simple` and `--no-learn` never get a handicap; set
`AI_HANDICAP_ENABLED = False` to turn it off entirely.

### Guardrails (it must stay beatable)

| Setting | Default | Effect |
|---|---|---|
| `AI_MIN_SAMPLES` | 12 | actions it must see before using a read |
| `AI_PREDICT_MIN_CONFIDENCE` | 0.35 | ignores weak reads (chance = 0.20) |
| `AI_ADAPT_STRENGTH` | 0.65 | how much of the decision the model gets |
| `AI_EXPLORATION` | 0.15 | share of decisions that ignore the read |
| `AI_LEARNING_ENABLED` | True | `--no-learn` freezes the opponent |
| `AI_HANDICAP_MAX_BONUS` | 60 | bonus HP at a cold start, 0 once warmed up |
| `AI_HANDICAP_WARMUP_SAMPLES` | 40 | actions after which the bonus expires anyway |

### Memory between sessions

The trained model is saved to
`mirror_match/assets/models/player_model.joblib` when a round ends and when
you quit, and loaded at start-up - so the AI walks into the next session
already knowing your habits.  `python main.py --reset-ai` wipes it.

You can watch all of this live: the HUD shows **`AI READ: RIGHT PUNCH 72%`**
whenever the model commits to a prediction, and `F2` adds the model name,
sample count, current prediction and how many counters it has used.

### Does it actually work?

Measured head-to-head over 8 full rounds per configuration, same RNG seeds,
against scripted players (`AI HP - player HP` at the end of the round):

| Opponent | vs habit player | vs unpredictable player |
|---|---|---|
| heuristics only (`--ai simple`) | +14.8 HP, 4/8 wins | +49.3 HP, 7/8 wins |
| adaptive, trained | **+29.5 HP, 6/8 wins** | +60.2 HP, 8/8 wins |

Against a player with a habit it blocks or interrupts far more attacks
(50-65% vs ~42% before) - and against someone who mixes up their moves it
plays like the ordinary heuristic AI, which is exactly the point: **change
your patterns and you take the advantage back.**  A fast, varied human still
beats it; a metronome does not.

### If scikit-learn is missing

`create_predictor()` falls back to `MarkovPredictor`, a variable-order Markov
chain over your action sequence.  Same interface, no dependencies, cruder
predictions (it sees the action sequence only, not the state of the fight).
Force it with `--ai-model markov`.

### Plugging in a different model

Anything that implements `PlayerPredictor` works - `observe()`, `predict()`,
`save()`, `load()`.  A small PyTorch GRU over the action sequence, an
`sklearn.neural_network.MLPClassifier` (it also has `partial_fit`), or a
bandit over counter-strategies can all drop in without touching the game,
the fighters or the input layer.

## 10. Swapping WebcamInput for ArduinoInput later

`mirror_match/inputs/arduino_input.py` is already written and already wired
into `InputManager`. When the gloves exist:

```
MPU6050 / IMU glove -> Arduino UNO Q -> USB serial -> ArduinoInput
   -> InputManager -> Game
```

1. **Firmware sends classified gestures** (simplest). One line per gesture:

   ```
   LEFT_PUNCH 0.93
   BLOCK 1.0
   DODGE_RIGHT 0.71
   ```

   `ArduinoInput._parse_line()` already understands that. Then:

   ```bat
   pip install pyserial
   python main.py --input arduino --port COM5
   ```

2. **Firmware streams raw IMU samples.** Send e.g.
   `RAW,left,ax,ay,az,gx,gy,gz`, convert the samples into the same kind of
   normalised metrics the webcam pipeline produces and run them through a
   recognizer built like `MotionRecognizer` (a state machine per hand plus a
   cooldown). The `Action` vocabulary, the game, the fighters and the AI do
   not change at all.

Note that `BLOCK` is a *held state*: send it repeatedly (every ~30 ms) while
the guard is up, exactly like the webcam backend does. Punches and dodges
are one-shot events.

---

## 11. Error handling

The game is built to never die on a missing dependency:

| Situation | Behaviour |
|---|---|
| no camera / permission denied | menu shows `WEBCAM NOT FOUND ...`, keyboard enabled, no crash |
| OpenCV not installed | same as above |
| MediaPipe missing or failing | camera preview still shown, motion detection off, keyboard enabled |
| MediaPipe 1.x model missing | clear message pointing at `python download_model.py` |
| scikit-learn missing | AI falls back to the Markov predictor, still adapts |
| saved player model from an older version | ignored, a fresh model is trained |
| audio device missing | sound silently disabled |
| sound files missing | short tones are synthesised instead |
| camera unplugged mid-game | backend marks itself unavailable, game keeps running |

---

## 12. Troubleshooting

**`WEBCAM NOT FOUND`**
Close Zoom / Teams / OBS (Windows gives the camera to one app at a time),
check *Settings → Privacy → Camera → Allow desktop apps*, and try
`--camera 1`, `--camera 2`.

**The camera opens but nothing is detected**
Check the `WEBCAM` panel (`F1`). No skeleton means MediaPipe is not
running - see the next entries. A skeleton but no actions means you are
probably too close: your elbows and hips must be in frame.

**`MediaPipe unavailable` / `no module named mediapipe`**
`pip install "mediapipe>=0.10.9,<1.0"`. On Python 3.13 there may be no
wheel yet - use Python 3.11 or 3.12.

**`Pose model missing - run: python download_model.py`**
You have MediaPipe 1.x. Run that command once, or downgrade with
`pip install "mediapipe<1.0"`.

**MediaPipe import error about NumPy 2**
`pip install "numpy<2"`.

**Punches only register sometimes**
Punch *towards the camera* from a guard position and bring the hand back
each time. Then tune `punch_fire_extension` / `punch_min_velocity` as
described in section 7.

**Block triggers by itself**
Your hands rest too high. Lower `block_hand_height` (e.g. 0.0) so the pose
has to be a real guard.

**Low FPS**
Press `F2` and read the `cam fps` line. Set `WEBCAM_WIDTH/HEIGHT` to
320×240 in `settings.py`, or use `model_complexity=0` in
`PoseDetector.__init__`. Good lighting also speeds detection up a lot.

**The AI never shows `AI READ` / `model: markov-fallback` in F2**
scikit-learn is not installed: `pip install scikit-learn`.  The game works
either way, but the fallback model is much weaker.

**The AI has more health than me (`125/160`)**
That is the cold-start handicap: it cannot read you yet, so it gets bonus HP
that disappears within a round or two of learning (section 9).  Turn it off
with `AI_HANDICAP_ENABLED = False` in `settings.py`.

**The AI feels too smart / too predictable**
It has learned your habits - mix up your moves, or tune `AI_ADAPT_STRENGTH`,
`AI_EXPLORATION` and `AI_COUNTER_PUNCH_MIX` in `settings.py`.
`python main.py --reset-ai` gives it amnesia, `--ai simple` disables learning
entirely.

**Everything is broken and I just want to play**
`python main.py --input keyboard`

---

## 13. Roadmap

* per-player profiles so the AI keeps a separate model per fighter
* reward-driven learning (bandit over counter-strategies) on top of the
  action prediction
* `ArduinoInput` + IMU glove firmware for the UNO Q - the glove data becomes
  extra model features for free
* rounds (best of 3), more attacks (hooks, uppercuts), a second player
