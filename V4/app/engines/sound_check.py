"""Find a broken original sound: a long steady tone (a beep) where the
video's speech should be.

Found 8 Dec 2026: a 5 h 38 min YouTube download had a steady ~1,290 Hz tone
at -9 dB from 3:01:13 to its end. Nothing could be heard under it, so the
dub had no lines there and its last episodes were mostly beep. The dub now
stops at Prepare when it finds this and asks (Go on anyway / Cancel).

The check reads the extracted WAV once, one second at a time: a second is
"tone" when it is loud enough and nearly all its energy sits in one narrow
frequency band. Speech, music and noise spread their energy; a held musical
note changes within seconds. A run of tone seconds at the same pitch for
MIN_SECONDS or more is reported.
"""
from __future__ import annotations

import wave

import numpy as np

MIN_SECONDS = 30.0        # shorter beeps (a censor bleep, an alarm) are fine
_LOUD_DB = -35.0          # quieter than this is not worth stopping for
_PEAK_SHARE = 0.6         # share of the energy in the strongest band
_FFT = 8192
_GAP = 2                  # tone seconds may be broken by this many others


def _second_is_tone(x: np.ndarray) -> tuple[bool, int]:
    """(is a steady tone, the band it sits in) for one second of mono."""
    if x.size < _FFT:
        return False, -1
    rms = float(np.sqrt(np.mean(x * x)))
    if rms <= 0 or 20 * np.log10(rms) < _LOUD_DB:
        return False, -1
    seg = x[:_FFT] * np.hanning(_FFT)
    power = np.abs(np.fft.rfft(seg)) ** 2
    power[0] = 0.0
    total = float(power.sum())
    if total <= 0:
        return False, -1
    k = int(np.argmax(power))
    share = float(power[max(0, k - 3):k + 4].sum()) / total
    return share >= _PEAK_SHARE, k


def find_steady_tones(wav_path: str, min_seconds: float = MIN_SECONDS,
                      cancel=None) -> list[tuple[float, float, float]]:
    """[(start s, end s, pitch Hz)] of every steady tone of `min_seconds` or
    longer in a 16-bit PCM WAV. Reads one second at a time (a 5-hour file is
    about 3 GB): memory stays small."""
    out: list[tuple[float, float, float]] = []
    with wave.open(wav_path, "rb") as w:
        if w.getsampwidth() != 2:
            return out
        rate, ch = w.getframerate(), w.getnchannels()
        run_start, run_band, last_tone, sec = -1, -1, -1, 0

        def close_run(end: int) -> None:
            if run_start >= 0 and end - run_start >= min_seconds:
                out.append((float(run_start), float(end), run_band * rate / _FFT))

        while True:
            if cancel is not None and sec % 60 == 0 and cancel.is_set():
                from app.core.errors import CancelledError
                raise CancelledError("cancelled")
            raw = w.readframes(rate)
            if not raw:
                break
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if ch > 1:
                x = x[: x.size - x.size % ch].reshape(-1, ch).mean(axis=1)
            tone, band = _second_is_tone(x)
            if tone and run_start >= 0 and abs(band - run_band) <= 2 \
                    and sec - last_tone <= _GAP + 1:
                last_tone = sec
            elif tone:
                close_run(last_tone + 1)
                run_start, run_band, last_tone = sec, band, sec
            elif run_start >= 0 and sec - last_tone > _GAP:
                close_run(last_tone + 1)
                run_start = -1
            sec += 1
        close_run(last_tone + 1)
    return out


def clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 \
        else f"{s // 60}:{s % 60:02d}"


def describe(tones: list[tuple[float, float, float]]) -> tuple[str, str]:
    """("3:01:13–5:38:18, …", same) for the messages."""
    parts = [f"{clock(a)}–{clock(b)}" for a, b, _hz in tones[:4]]
    if len(tones) > 4:
        parts.append(f"+{len(tones) - 4}")
    text = ", ".join(parts)
    return text, text
