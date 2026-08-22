"""
Optional sound support.

Rules of the house: sound is never mandatory.  If the mixer cannot start,
if there are no sound files and if NumPy is missing, every call here turns
into a no-op and the game keeps running.

Drop your own `hit.wav`, `block.wav`, `miss.wav`, `punch.wav`, `ko.wav` or
`count.wav` into `mirror_match/assets/sounds/` and they are used instead of
the generated beeps.
"""

from __future__ import annotations

import os

import pygame

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

SOUND_DIR = os.path.join(os.path.dirname(__file__), "assets", "sounds")

# name -> (frequency Hz, duration s, volume, "noise" or "tone")
GENERATED_SOUNDS = {
    "hit": (180.0, 0.12, 0.45, "noise"),
    "block": (420.0, 0.10, 0.30, "tone"),
    "miss": (720.0, 0.08, 0.18, "tone"),
    "punch": (300.0, 0.07, 0.20, "tone"),
    "ko": (110.0, 0.45, 0.50, "noise"),
    "count": (880.0, 0.12, 0.25, "tone"),
}


class AudioManager:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.sounds = {}
        self.error = ""

        if not enabled:
            return
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        except Exception as exc:  # pragma: no cover - head-less machines
            self.enabled = False
            self.error = f"audio disabled ({exc})"
            return

        self._load_all()

    # ------------------------------------------------------------------
    def _load_all(self) -> None:
        for name in GENERATED_SOUNDS:
            sound = self._load_file(name) or self._generate(name)
            if sound is not None:
                self.sounds[name] = sound

    def _load_file(self, name: str):
        for extension in (".wav", ".ogg"):
            path = os.path.join(SOUND_DIR, name + extension)
            if os.path.exists(path):
                try:
                    return pygame.mixer.Sound(path)
                except Exception:  # pragma: no cover - broken file, ignore
                    return None
        return None

    def _generate(self, name: str):
        """Synthesise a short placeholder sound so the game still has feedback."""
        if np is None:
            return None
        try:
            frequency, duration, volume, kind = GENERATED_SOUNDS[name]
            mixer_info = pygame.mixer.get_init()
            if not mixer_info:
                return None
            sample_rate, _, channels = mixer_info

            samples = int(sample_rate * duration)
            t = np.linspace(0.0, duration, samples, endpoint=False)
            if kind == "noise":
                wave = np.random.uniform(-1.0, 1.0, samples)
                wave *= np.sin(2 * np.pi * frequency * t) * 0.6 + 0.4
            else:
                wave = np.sin(2 * np.pi * frequency * t)
            # Quick exponential fade-out - avoids clicks and sounds punchy.
            wave *= np.exp(-5.0 * t / max(duration, 1e-3)) * volume

            audio = np.int16(np.clip(wave, -1.0, 1.0) * 32767)
            if channels > 1:
                audio = np.repeat(audio.reshape(-1, 1), channels, axis=1)
            return pygame.sndarray.make_sound(np.ascontiguousarray(audio))
        except Exception:  # pragma: no cover
            return None

    # ------------------------------------------------------------------
    def play(self, name: str, volume: float = 1.0) -> None:
        if not self.enabled:
            return
        sound = self.sounds.get(name)
        if sound is None:
            return
        try:
            sound.set_volume(volume)
            sound.play()
        except Exception:  # pragma: no cover
            pass

    def stop(self) -> None:
        if not self.enabled:
            return
        try:
            pygame.mixer.quit()
        except Exception:  # pragma: no cover
            pass
