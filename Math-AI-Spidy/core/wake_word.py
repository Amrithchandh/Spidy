"""
Local wake-word detection for SPIDY ("Hey Spidy").

Engine: Vosk (small English model, ~40 MB) running fully offline on the CPU.
openwakeword was dropped because it only ships a pretrained "Hey Jarvis" model and
there is no pretrained "Hey Spidy" one. Vosk transcribes the microphone locally and
this module looks for the phrase in the transcript, tolerating the ways a speech
model mishears an unusual word ("spidey", "spidi", "speedy", "spy dee" ...).

Design goals (unchanged from the original):
  • ZERO cost when the feature is off — vosk is imported ONLY inside start() /
    install helpers, never at module load.
  • ZERO latency on the audio path — the mic callback only does a non-blocking
    queue push (feed()); recognition runs in this module's own thread.
  • Fully local — audio never leaves the machine. The only network call is the
    one-time model download the user triggers from the UI.
"""
from __future__ import annotations

import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

WAKE_PHRASE = "Hey Spidy"
MODEL_NAME  = "vosk-model-small-en-us-0.15"
MODEL_URL   = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
MODEL_DIR   = Path(__file__).resolve().parent.parent / "config" / "wake_model"
SAMPLE_RATE = 16000          # mic frames arrive at 16 kHz int16
COOLDOWN_S  = 2.5            # ignore repeat detections of the same utterance

# Kept for backward compatibility with callers that pass a threshold.
DEFAULT_THRESHOLD = 0.5

# ── Phrase matching ──────────────────────────────────────────────────────────
_GREETINGS = {"hey", "hay", "hi", "hei", "hate", "a", "ay", "eh", "okay", "ok", "oh"}
_TARGET    = "spidy"
_ALIASES   = {"spidy", "spidey", "spidi", "spidie", "spiddy", "spidee", "spydee",
              "spydy", "spidie", "spiti", "spidey's"}
_LOOSE     = {"speedy", "speedi", "spidi", "spiky", "spooky", "spy", "spied",
              "spidly", "spitty", "spidery", "spider"}   # accepted only after "hey"


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def matches_wake(text: str) -> bool:
    """True if `text` (a speech-to-text transcript) contains 'Hey Spidy'."""
    if not text:
        return False
    toks = re.findall(r"[a-z']+", text.lower())
    if not toks:
        return False
    # "spy dee" / "spy d" -> glue neighbouring tiny tokens into one word
    glued = toks + [toks[i] + toks[i + 1] for i in range(len(toks) - 1)]
    for t in glued:
        if t in _ALIASES or _sim(t, _TARGET) >= 0.8:
            return True                              # "spidy" alone is distinctive
    for i, t in enumerate(toks[:-1]):
        if t in _GREETINGS:
            nxt = toks[i + 1]
            if nxt in _LOOSE or _sim(nxt, _TARGET) >= 0.65:
                return True
            if i + 2 < len(toks) and (nxt + toks[i + 2]) in _ALIASES | _LOOSE:
                return True
    return False


# ── Install / readiness ──────────────────────────────────────────────────────
def is_installed() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("vosk") is not None
    except Exception:
        return False


def _model_path() -> Path | None:
    try:
        if not MODEL_DIR.is_dir():
            return None
        for p in MODEL_DIR.iterdir():
            if p.is_dir() and (p / "am").is_dir():
                return p
    except Exception:
        pass
    return None


def is_ready() -> bool:
    """vosk importable AND model files on disk. Cheap file check; never raises."""
    return is_installed() and _model_path() is not None


def install_and_download(logger: Callable[[str], None] = print,
                         notify: Callable[[str], None] | None = None) -> tuple[bool, str]:
    """One-click setup: pip install vosk, then download + unpack the small model."""
    _tell = notify or (lambda _m: None)
    try:
        if not is_installed():
            logger("Wake word: installing vosk (one-time)…")
            _tell("Wake word: installing vosk (one-time)…")
            r = subprocess.run([sys.executable, "-m", "pip", "install", "vosk"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                tail = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or [""]
                return False, f"pip install failed: {tail[0][:160]}"
        if _model_path() is None:
            logger("Wake word: downloading speech model (~40 MB)…")
            _tell("Wake word: downloading speech model (~40 MB)…")
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            zpath = MODEL_DIR / f"{MODEL_NAME}.zip"
            try:
                urllib.request.urlretrieve(MODEL_URL, zpath)
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(MODEL_DIR)
            finally:
                try:
                    zpath.unlink()
                except Exception:
                    pass
        if not is_ready():
            return False, "installed, but the wake model could not be found."
        logger("Wake word: ready.")
        return True, "Wake word installed and ready."
    except Exception as e:
        return False, f"setup error: {e}"


# ── Detector ─────────────────────────────────────────────────────────────────
class WakeWordDetector:
    """Runs the recogniser in a dedicated thread. The mic thread calls feed() with
    raw int16 frames; detections invoke on_detect() from this thread."""

    def __init__(self, on_detect: Callable[[], None],
                 threshold: float = DEFAULT_THRESHOLD,
                 logger: Callable[[str], None] = print,
                 notify: Callable[[str], None] | None = None):
        self._on_detect = on_detect
        self._logger    = logger
        self._notify    = notify or (lambda _m: None)
        self._queue: queue.Queue = queue.Queue(maxsize=100)
        self._thread: threading.Thread | None = None
        self._running = False
        self._model = None
        self._rec = None
        self._ready = False
        self._last_fire = 0.0

    def _new_recognizer(self):
        from vosk import KaldiRecognizer
        return KaldiRecognizer(self._model, SAMPLE_RATE)

    def start(self) -> bool:
        if self._running:
            return True
        try:
            from vosk import Model, SetLogLevel
            SetLogLevel(-1)
            mp = _model_path()
            if mp is None:
                raise RuntimeError("speech model not downloaded")
            self._model = Model(str(mp))
            self._rec = self._new_recognizer()
        except Exception as e:
            self._logger(f"Wake word: could not load model — {e}")
            self._notify("Wake word unavailable — use the WAKE NOW button.")
            self._model = self._rec = None
            return False
        self._running = True
        self._ready = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="WakeWordThread")
        self._thread.start()
        self._logger(f"Wake word: listening for '{WAKE_PHRASE}'.")
        return True

    def stop(self) -> None:
        self._running = False
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def feed(self, frame_int16) -> None:
        """Mic callback (real-time thread): cheap, never blocks."""
        if not self._running:
            return
        try:
            data = frame_int16[:, 0] if getattr(frame_int16, "ndim", 1) > 1 else frame_int16
            self._queue.put_nowait(data.tobytes())
        except queue.Full:
            pass
        except Exception:
            pass

    def _loop(self) -> None:
        import json
        while self._running:
            try:
                chunk = self._queue.get()
                if chunk is None or not self._running:
                    break
                rec = self._rec
                if rec.AcceptWaveform(chunk):
                    text = json.loads(rec.Result()).get("text", "")
                else:
                    text = json.loads(rec.PartialResult()).get("partial", "")
                if text and matches_wake(text):
                    now = time.monotonic()
                    self._rec = self._new_recognizer()      # forget this utterance
                    self._drain()
                    if now - self._last_fire >= COOLDOWN_S:
                        self._last_fire = now
                        self._logger(f"Wake word: heard '{text}'")
                        try:
                            self._on_detect()
                        except Exception as e:
                            self._logger(f"Wake word: on_detect error — {e}")
            except Exception as e:
                self._logger(f"Wake word: inference error — {e}")

    def _drain(self) -> None:
        try:
            while True:
                self._queue.get_nowait()
        except Exception:
            pass
