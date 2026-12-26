"""Free voices that run on this computer (Kokoro-82M, Apache 2.0). No key, no quota.

Used when VOICE_ENGINE=kokoro. Needs models/kokoro-v1.0.onnx and models/voices-v1.0.bin,
and:  pip install -r requirements-local.txt
"""
import os
import threading

import numpy as np

SR = 24000
MODEL_DIR = os.environ.get("KOKORO_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# name shown on the site -> (Kokoro voice id, gender). The first man and woman are the defaults.
_VOICES = {
    "en-US-Michael": ("am_michael", "Male"), "en-US-Heart": ("af_heart", "Female"),
    "en-US-Fenrir": ("am_fenrir", "Male"), "en-US-Bella": ("af_bella", "Female"),
    "en-US-Puck": ("am_puck", "Male"), "en-US-Nicole": ("af_nicole", "Female"),
    "en-US-Sarah": ("af_sarah", "Female"),
    "en-GB-George": ("bm_george", "Male"), "en-GB-Emma": ("bf_emma", "Female"),
    "en-GB-Fable": ("bm_fable", "Male"), "en-GB-Isabella": ("bf_isabella", "Female"),
}
DEFAULTS = ["en-US-Michael", "en-US-Heart"]

_model = None
_lock = threading.Lock()      # one sentence at a time: the model already uses every core


def load():
    global _model
    with _lock:
        if _model is None:
            from kokoro_onnx import Kokoro
            _model = Kokoro(os.path.join(MODEL_DIR, "kokoro-v1.0.onnx"), os.path.join(MODEL_DIR, "voices-v1.0.bin"))
    return _model


def voices():
    return [{"name": n, "gender": g, "locale": n[:5]} for n, (_, g) in _VOICES.items()]


def synth(text, voice, rate, pitch, volume):
    """rate and volume in percent, pitch in Hz -> 24 kHz mono int16 samples."""
    voice_id, gender = _VOICES[voice]
    # Pitch: make the speech slower or faster, then resample it back to the wanted length.
    shift = 1 + pitch / (120 if gender == "Male" else 200)
    speed = max(0.5, min(2.0, (1 + rate / 100) / shift))
    model = load()
    with _lock:
        audio, sr = model.create(text, voice=voice_id, speed=speed, lang="en-gb" if voice_id[0] == "b" else "en-us")
    if sr != SR:
        raise RuntimeError(f"Unexpected sample rate {sr}")
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if pitch:
        audio = np.interp(np.arange(0, len(audio) - 1, shift), np.arange(len(audio)), audio)
    return (np.clip(audio * (1 + volume / 100), -1, 1) * 32767).astype(np.int16)
