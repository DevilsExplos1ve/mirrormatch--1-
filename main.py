"""
Mirror Match - entry point.

    python main.py                 # keyboard + webcam if one is available
    python main.py --input keyboard
    python main.py --input webcam --camera 1
    python main.py --input arduino --port COM5     (future glove hardware)

The game always starts, even without a camera: the keyboard backend is a
first-class citizen, not an afterthought.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mirror Match - motion-controlled fighting game")
    parser.add_argument("--input", default="auto",
                        choices=["auto", "keyboard", "webcam", "arduino"],
                        help="input backend (default: auto = keyboard + webcam if present)")
    parser.add_argument("--camera", type=int, default=0, help="webcam device index")
    parser.add_argument("--port", default="COM5", help="serial port for the Arduino gloves")
    parser.add_argument("--ai", default="adaptive", choices=["adaptive", "simple"],
                        help="adaptive = learns your habits and counters them "
                             "(default); simple = heuristics only")
    parser.add_argument("--ai-model", default="auto",
                        choices=["auto", "sklearn", "markov", "none"],
                        help="player model used by the adaptive AI "
                             "(auto = scikit-learn if installed)")
    parser.add_argument("--no-learn", action="store_true",
                        help="freeze the AI: no learning, no model saving")
    parser.add_argument("--reset-ai", action="store_true",
                        help="forget everything the AI learned about you")
    parser.add_argument("--no-sound", action="store_true", help="disable all audio")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    # Friendly error instead of a traceback when the dependencies are missing.
    if importlib.util.find_spec("pygame") is None:
        print("Pygame is not installed.  Run:  pip install -r requirements.txt")
        return 1

    from mirror_match import settings

    if args.no_sound:
        settings.ENABLE_SOUND = False

    from mirror_match.game import Game

    game = Game(input_mode=args.input, port=args.port, camera_index=args.camera,
                ai_kind=args.ai, ai_model=args.ai_model,
                learning=not args.no_learn, reset_ai=args.reset_ai)
    game.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
