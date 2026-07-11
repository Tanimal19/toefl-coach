"""TTS (Kokoro), STT (faster-whisper), recording, and speech metrics."""
import difflib
import os
import re
import select
import sys
import time

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
FILLERS = {"um", "uh", "er", "erm", "hmm", "mm"}

_tts = None
_stt = None
_mic = None


def _get_mic():
    # One stream for the whole session: rapid open/close cycles (e.g. stopping
    # a recording early, then immediately recording again) can wedge the input
    # device on macOS, leaving stream.read() blocked forever.
    global _mic
    if _mic is None:
        _mic = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        _mic.start()
    return _mic


def _drain_stdin():
    while select.select([sys.stdin], [], [], 0)[0]:
        if not os.read(sys.stdin.fileno(), 4096):
            break


def _get_tts():
    global _tts
    if _tts is None:
        from kokoro import KPipeline

        print("loading TTS model...", file=sys.stderr)
        _tts = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    return _tts


def _get_stt():
    global _stt
    if _stt is None:
        from faster_whisper import WhisperModel

        print("loading STT model...", file=sys.stderr)
        _stt = WhisperModel("base", compute_type="int8")
    return _stt


def speak(text: str) -> None:
    for _, _, audio in _get_tts()(text, voice="af_heart"):
        sd.play(audio, samplerate=24000, blocking=True)


def record(max_sec: float, wav_path: str) -> float:
    """Record from mic up to max_sec; Enter stops early. Returns duration."""
    stream = _get_mic()
    if stream.read_available:  # discard audio captured while the prompt played
        stream.read(stream.read_available)
    _drain_stdin()  # an Enter pressed early must not instantly stop THIS recording
    print(f"🔴 Recording (max {max_sec:.0f}s, press Enter to stop)...")
    chunks = []
    start = time.time()
    while time.time() - start < max_sec:
        chunks.append(stream.read(int(SAMPLE_RATE * 0.1))[0])
        if select.select([sys.stdin], [], [], 0)[0]:
            os.read(sys.stdin.fileno(), 4096)  # never blocks, unlike readline
            break
    audio = np.concatenate(chunks)
    sf.write(wav_path, audio, SAMPLE_RATE)
    return len(audio) / SAMPLE_RATE


def transcribe(wav_path: str) -> dict:
    """Returns {text, wpm, long_pauses, hesitations, confidence, duration}."""
    segments, _ = _get_stt().transcribe(wav_path, word_timestamps=True, language="en")
    words = [w for seg in segments for w in seg.words]
    if not words:
        return {"text": "", "wpm": 0, "long_pauses": 0, "hesitations": 0,
                "confidence": 0.0, "duration": 0}
    text = "".join(w.word for w in words).strip()
    duration = words[-1].end - words[0].start
    return {
        "text": text,
        "wpm": round(len(words) / duration * 60) if duration > 0 else 0,
        "long_pauses": sum(1 for a, b in zip(words, words[1:]) if b.start - a.end > 1.5),
        "hesitations": sum(1 for w in words if _norm_word(w.word) in FILLERS),
        # ponytail: ASR word probability as pronunciation-clarity proxy,
        # real intelligibility scoring needs a pronunciation model
        "confidence": round(float(np.mean([w.probability for w in words])), 2),
        "duration": round(duration, 1),
    }


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z']", "", w.lower())


def _norm_words(text: str) -> list:
    return [w for w in (_norm_word(t) for t in text.split()) if w]


def repeat_accuracy(prompt: str, transcript: str) -> float:
    """Word-level similarity 0-1 between the prompt sentence and what was said."""
    return difflib.SequenceMatcher(
        None, _norm_words(prompt), _norm_words(transcript)
    ).ratio()


def type_token_ratio(texts: list) -> float:
    words = [w for t in texts for w in _norm_words(t)]
    return round(len(set(words)) / len(words), 2) if words else 0.0


def beep():
    t = np.linspace(0, 0.3, int(0.3 * 44100), dtype=np.float32)
    sd.play(0.3 * np.sin(2 * np.pi * 880 * t), samplerate=44100, blocking=True)
