"""
One-off helper: download the MediaPipe PoseLandmarker model.

You only need this if you have **MediaPipe 1.0 or newer**, where the old
`mp.solutions.pose` API (which needed no model file) was removed.

    python download_model.py

The file (~6 MB, Apache-2.0 licensed, published by Google) is saved to
`mirror_match/assets/models/pose_landmarker_lite.task` and picked up
automatically the next time you start the game.
"""

from __future__ import annotations

import os
import sys
import urllib.request

from mirror_match.inputs.pose_detector import MODEL_DIR, MODEL_URL


def download(url: str = MODEL_URL, directory: str = MODEL_DIR) -> int:
    os.makedirs(directory, exist_ok=True)
    target = os.path.join(directory, os.path.basename(url))

    if os.path.exists(target):
        print(f"Model already present: {target}")
        return 0

    print(f"Downloading {url}\n         -> {target}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, \
                open(target, "wb") as out_file:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = downloaded * 100 // total
                    print(f"\r  {percent:3d}%  ({downloaded // 1024} KB)", end="")
        print("\nDone.  Start the game with:  python main.py")
        return 0
    except Exception as exc:
        # Clean up a half-written file so the game does not try to load it.
        if os.path.exists(target):
            try:
                os.remove(target)
            except OSError:
                pass
        print(f"\nDownload failed: {exc}")
        print("You can also download the file manually and place it in "
              f"{directory}")
        return 1


if __name__ == "__main__":
    sys.exit(download())
