"""Man, woman or child: whose voice says each line, and which lines are the
same person's.

Pitch alone takes a shouting man for a woman (80 % of the lines of a drama
right). Two small public models listen to every line instead; they are wrong
in different places (the first takes some calm men for women, the second
hears those right, and shouting men too), so both count:

1. listen()  the answers of the two models per line. A: a speaker network
   taught to tell men from women on 5,994 people (JaesungHuh's
   voice-gender-classifier, MIT). B: a sound tagger that knows "man",
   "woman" and "child speaking" (CED, Apache-2.0).
2. weigh()   both answers and the pitch as one number: > 0 a woman's (or a
   child's) voice, < 0 a man's, the size how sure. The weights were fitted
   on public recordings only (AISHELL-3, CREMA-D, FLEURS), never on a drama.
3. settle()  a one-word line says little: the lines whose voices sound like
   it (CAM++ voice prints) vote, and the lines before and after count a bit.
4. group()   the people: men's and women's lines each grouped by likeness.

Measured on 2,840 lines of a drama checked by hand (24 Dec 2026): pitch
79.7 % right, A 97.6 %, B 97.8 %, weigh() 98.7 %, settle() 99.6 %; what is
left are one-word lines. In clips of 15-300 lines 99.2-99.5 %. On seven other
dramas 117 of the 142 lines hardest to tell came out right.

onnxruntime + numpy only: A's sums are written out in numpy (the same answers
as in PyTorch to 5 decimals, twice as fast on a 32-thread PC). No Qt imports."""
from __future__ import annotations

import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from app.core.errors import CancelledError
from app.core.logger import get_logger
from app.core.paths import models_dir

log = get_logger("voice_judge")

MODEL_ID = "voice-judges"
_DIR = "voice"
_A = "voice_gender_ecapa.safetensors"
_B = "sound_tagger_ced_small.onnx"
FILES: dict[str, tuple] = {
    _A: (61907512, "2d8e0be1fdf159d60d5087416e6f6277c5e30ce9e33a61c767a9a409e6c503c5", [
        "https://huggingface.co/JaesungHuh/voice-gender-classifier/resolve/main/"
        "model.safetensors"]),
    _B: (22626947, "ccb9f661014c047e5878a140eda1d816b5579a9ac32a196f062240872e32f489", [
        "https://huggingface.co/k2-fsa/sherpa-onnx-ced-small-audio-tagging-2024-04-19/"
        "resolve/main/model.int8.onnx"]),
}
SIZE_MB = 85
SR = 16000


def model_dir() -> Path:
    return models_dir() / _DIR


def model_present() -> bool:
    return all((model_dir() / n).is_file() and (model_dir() / n).stat().st_size == size
               for n, (size, _sha, _urls) in FILES.items())


# ---------------------------------------------------------------------------
# features: the log-mel pictures each model was trained on
# ---------------------------------------------------------------------------

def _bank(bins: int, lo: float, hi: float) -> np.ndarray:
    """(257, bins) triangular mel filters (HTK scale, 512-point spectrum)."""
    def mel(f: float) -> float:
        return 2595.0 * np.log10(1.0 + f / 700.0)
    f = 700.0 * (10.0 ** (np.linspace(mel(lo), mel(hi), bins + 2) / 2595.0) - 1.0)
    d = np.diff(f)
    s = f[None] - np.linspace(0.0, SR / 2, 257)[:, None]
    return np.maximum(0.0, np.minimum(-s[:, :-2] / d[:-1], s[:, 2:] / d[1:])).astype(np.float32)


_BANK_A, _BANK_B = _bank(80, 20.0, 7600.0), _bank(64, 0.0, 8000.0)
_WIN_A = np.zeros(512, np.float32)
_WIN_A[56:456] = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(400) / 400)
_WIN_B = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512)).astype(np.float32)


def _power(x: np.ndarray, win: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """(frames, bins) mel power, a frame every 10 ms, centred."""
    x = np.pad(x, 256, mode="reflect")
    n = 1 + (x.size - 512) // 160
    fr = x[np.arange(512)[None] + 160 * np.arange(n)[:, None]] * win
    return np.abs(np.fft.rfft(fr, axis=1)) ** 2 @ bank


def _picture_a(x: np.ndarray) -> np.ndarray:
    x = np.concatenate((x[1:2], x))
    m = np.log(_power(x[1:] - 0.97 * x[:-1], _WIN_A, _BANK_A) + 1e-6)
    return (m - m.mean(axis=0, keepdims=True)).T.astype(np.float32)


def _picture_b(x: np.ndarray) -> np.ndarray:
    m = 10.0 * np.log10(np.maximum(_power(x, _WIN_B, _BANK_B), 1e-10))
    return np.maximum(m, m.max() - 120.0).T.astype(np.float32)


# ---------------------------------------------------------------------------
# judge A in numpy (ECAPA-TDNN, 1024 channels, 2 answers)
# ---------------------------------------------------------------------------

class _GenderNet:
    def __init__(self, path: str | Path):
        raw = Path(path).read_bytes()
        n = int.from_bytes(raw[:8], "little")
        self.w: dict[str, np.ndarray] = {}
        for k, v in json.loads(raw[8:8 + n]).items():
            if k != "__metadata__" and v["dtype"] == "F32":
                a, b = v["data_offsets"]
                self.w[k] = np.frombuffer(raw[8 + n + a:8 + n + b],
                                          np.float32).reshape(v["shape"])
        # batch norm as one scale and one shift per channel
        self.bn: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for k in [k[:-13] for k in self.w if k.endswith(".running_mean")]:
            s = self.w[k + ".weight"] / np.sqrt(self.w[k + ".running_var"] + 1e-5)
            self.bn[k] = s, self.w[k + ".bias"] - self.w[k + ".running_mean"] * s

    def _norm(self, name: str, x: np.ndarray) -> np.ndarray:
        s, b = self.bn[name]
        return x * s[:, None] + b[:, None] if x.ndim == 2 else x * s + b

    def _conv(self, name: str, x: np.ndarray, dilation: int = 1) -> np.ndarray:
        w = self.w[name + ".weight"]
        k = w.shape[2]
        if k > 1:                      # the k frames each output looks at, stacked
            t = x.shape[1]
            y = np.zeros((x.shape[0], k, t), np.float32)
            for j in range(k):
                o = (j - k // 2) * dilation
                if abs(o) >= t:
                    continue
                if o < 0:
                    y[:, j, -o:] = x[:, :t + o]
                elif o > 0:
                    y[:, j, :t - o] = x[:, o:]
                else:
                    y[:, j] = x
            x = y.reshape(-1, t)
        return w.reshape(w.shape[0], -1) @ x + self.w[name + ".bias"][:, None]

    def _block(self, name: str, x: np.ndarray, dilation: int) -> np.ndarray:
        o = self._norm(f"{name}.bn1", np.maximum(self._conv(f"{name}.conv1", x), 0))
        parts, q = [], None
        for i in range(7):
            p = o[i * 128:(i + 1) * 128]
            q = self._norm(f"{name}.bns.{i}", np.maximum(
                self._conv(f"{name}.convs.{i}", p if q is None else q + p, dilation), 0))
            parts.append(q)
        o = self._norm(f"{name}.bn3", np.maximum(
            self._conv(f"{name}.conv3", np.concatenate(parts + [o[896:]])), 0))
        w = self.w
        g = np.maximum(w[f"{name}.se.se.1.weight"][:, :, 0] @ o.mean(axis=1)
                       + w[f"{name}.se.se.1.bias"], 0)
        g = w[f"{name}.se.se.3.weight"][:, :, 0] @ g + w[f"{name}.se.se.3.bias"]
        return o * (1.0 / (1.0 + np.exp(-g)))[:, None] + x

    def __call__(self, mel: np.ndarray) -> float:
        """A woman's voice minus a man's (log odds) of one mel picture."""
        w = self.w
        x = self._norm("bn1", np.maximum(self._conv("conv1", mel), 0))
        a = self._block("layer1", x, 2)
        b = self._block("layer2", x + a, 3)
        c = self._block("layer3", x + a + b, 4)
        x = np.maximum(self._conv("layer4", np.concatenate((a, b, c))), 0)
        mu = x.mean(axis=1)
        sd = np.sqrt(np.maximum(x.var(axis=1, ddof=1) if x.shape[1] > 1
                                else np.zeros_like(mu), 1e-4))
        # which frames count: the attention sees each frame and the whole line
        k = w["attention.0.weight"][:, :, 0]
        n = x.shape[0]
        g = k[:, :n] @ x + (k[:, n:2 * n] @ mu + k[:, 2 * n:] @ sd
                            + w["attention.0.bias"])[:, None]
        g = self._conv("attention.4", np.tanh(self._norm("attention.2", np.maximum(g, 0))))
        g = np.exp(g - g.max(axis=1, keepdims=True))
        g /= g.sum(axis=1, keepdims=True)
        mu = (x * g).sum(axis=1)
        sd = np.sqrt(np.maximum((x * x * g).sum(axis=1) - mu * mu, 1e-4))
        e = self._norm("bn6", w["fc6.weight"] @ self._norm("bn5", np.concatenate((mu, sd)))
                       + w["fc6.bias"])
        o = w["fc7.weight"] @ np.maximum(e, 0) + w["fc7.bias"]
        return float(o[1] - o[0])


# ---------------------------------------------------------------------------
# 1. listen
# ---------------------------------------------------------------------------

_MAN, _WOMAN, _CHILD = 1, 2, 3        # the tagger's classes (of 527)
_MAX_S = 8.0                          # this much of a line is enough


def _judge_b(session, x: np.ndarray) -> tuple[float, float, float]:
    if x.size < SR // 2:               # the tagger wants half a second
        x = np.tile(x, SR // 2 // x.size + 1)[:SR // 2]
    p = session.run(None, {session.get_inputs()[0].name: _picture_b(x)[None]})[0][0]
    p = np.clip(p[[_MAN, _WOMAN, _CHILD]].astype(np.float64), 1e-7, 1 - 1e-7)
    return tuple(float(v) for v in np.log(p / (1 - p)))


def listen(wav: str, spans: list[tuple[float, float]],
           cancel: threading.Event | None = None,
           progress: Callable[[float, str], None] | None = None,
           workers: int = 4) -> np.ndarray:
    """(lines, 4) what the two models hear in each (start, end) of `wav`:
    A's woman-minus-man, B's man, woman and child (log odds); nan = no answer
    (silence, or too short for that model). Raises when a model cannot run."""
    from app.engines import audio_pipeline as ap
    import onnxruntime as ort
    net = _GenderNet(model_dir() / _A)
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 4))
    so.log_severity_level = 3
    tagger = ort.InferenceSession(str(model_dir() / _B), so,
                                  providers=["CPUExecutionProvider"])
    out = np.full((len(spans), 4), np.nan)
    done = [0]

    def one(i: int) -> None:
        if cancel is not None and cancel.is_set():
            return
        s, e = spans[i]
        # half a sample more: the length must not round down (a frame less
        # moves the answer about a short word)
        x, sr = ap._read_wav_slice(wav, s, min(e, s + _MAX_S) + 0.5 / SR, max_seconds=_MAX_S)
        x = np.asarray(x, np.float32).reshape(-1)
        if sr != SR and x.size:
            t = np.linspace(0.0, x.size / sr, int(round(x.size * SR / sr)), endpoint=False)
            x = np.interp(t, np.arange(x.size) / sr, x).astype(np.float32)
        if x.size >= 800 and float(np.max(np.abs(x))) > 1e-4:
            if x.size >= SR // 4:      # under a quarter second A only guesses
                out[i, 0] = net(_picture_a(x))
            out[i, 1:] = _judge_b(tagger, x)
        done[0] += 1
        if progress is not None and done[0] % 25 == 0:
            progress(done[0] / len(spans), f"{done[0]}/{len(spans)}")

    workers = max(1, min(workers, os.cpu_count() or 1, len(spans) or 1))
    if workers == 1:
        for i in range(len(spans)):
            one(i)
    else:
        with ThreadPoolExecutor(workers) as pool:
            for _ in pool.map(one, range(len(spans))):
                pass
    if cancel is not None and cancel.is_set():
        raise CancelledError("cancelled")
    return out


# ---------------------------------------------------------------------------
# 2. weigh
# ---------------------------------------------------------------------------

def weigh(heard: np.ndarray, f0) -> np.ndarray:
    """What listen() heard and the lines' pitch (Hz, 0 = none) as one number
    per line: the log odds of a woman's or child's voice against a man's. A
    pitch under 165 Hz speaks for a man, one over 200 Hz a little for a woman
    (men shout as high)."""
    h = np.asarray(heard, dtype=float).reshape(-1, 4)
    f = np.asarray(f0, dtype=float)
    a = np.nan_to_num(h[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
    with np.errstate(invalid="ignore"):
        b = np.nan_to_num(np.logaddexp(h[:, 2], h[:, 3]) - h[:, 1],
                          nan=0.0, posinf=0.0, neginf=0.0)
    octave = np.log2(np.maximum(f, 40.0))
    low = np.where(f > 0, np.clip(octave - np.log2(165.0), -0.6, 0.0), 0.0)
    high = np.where(f > 0, np.clip(octave - np.log2(200.0), 0.0, 0.5), 0.0)
    e = (_W_A * np.clip(a, -7, 7) + _W_B * np.clip(b, -8, 8)
         + _W_LOW * low + _W_HIGH * high + _W_0)
    return np.where((a == 0) & (b == 0), 0.0, e)       # nothing heard: no answer


_W_A, _W_B, _W_LOW, _W_HIGH, _W_0 = 0.7516, 0.5982, 4.0142, 2.172, -0.3289

# a character whose lines are on average this much more like a child's than a
# woman's is a child
CHILD = 1.0


def childlike(heard: np.ndarray) -> np.ndarray:
    """Per line how much more like a child than like a woman it sounds (B;
    the means of real children in four dramas: +1.2 to +4.5, of women
    -5.5 to -0.1)."""
    h = np.asarray(heard, dtype=float).reshape(-1, 4)
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(h[:, 3] - h[:, 2], nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# 3. settle
# ---------------------------------------------------------------------------

_ALIKE = 0.4          # voice prints less alike than this do not vote
_ALIKE_WIDTH = 0.1    # a print 0.1 less alike counts 2.7 times less
_OWN = 0.4            # what the line itself counts besides those votes
# how often the next line is the same side's, by the pause between them (s),
# beyond chance: measured on seven dramas (89 % of the pairs without a pause)
_PAUSE = (0.0, 0.05, 0.3, 0.6, 1.0, 2.0, 4.0)
_STAYS = (0.72, 0.62, 0.58, 0.50, 0.32, 0.18, 0.12)


def _votes(e: np.ndarray, X: np.ndarray, dur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the mean evidence of the lines that sound alike, whether there are any)."""
    n = len(e)
    X = X.astype(np.float32)
    w = np.minimum(dur, 2.0).astype(np.float32)
    ev = np.clip(e, -8, 8).astype(np.float32)
    out, some = np.zeros(n), np.zeros(n, bool)
    for a in range(0, n, 1000):                   # a long video: 1,000 lines at a time
        S = X[a:a + 1000] @ X.T
        S[np.arange(len(S)), np.arange(a, a + len(S))] = -1.0
        W = np.where(S >= _ALIKE, np.exp((S - 1.0) / _ALIKE_WIDTH), 0.0) * w[None]
        t = W.sum(axis=1)
        some[a:a + 1000] = t > 0
        out[a:a + 1000] = (W @ ev) / np.maximum(t, 1e-12)
    return out, some


def settle(e, prints: list[np.ndarray | None], starts, ends) -> np.ndarray:
    """The final number per line (log odds, > 0 a woman's or child's voice):
    the evidence of the lines whose voices sound alike, 0.4 times its own,
    then the lines before and after it in a two-state chain (a line without
    a pause after a man's is a man's more often than chance)."""
    e = np.asarray(e, dtype=float)
    n = len(e)
    if not n:
        return e
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    dur = np.maximum(0.0, ends - starts)
    size = next((len(v) for v in prints if v is not None), 1)
    X = np.vstack([np.zeros(size) if v is None else np.asarray(v, dtype=float) for v in prints])
    vote, some = _votes(e, X, dur)
    L = np.where(some, vote + _OWN * e, e)
    women = float(np.clip(np.mean(L > 0), 0.1, 0.9))
    return _chain(L - 0.5 * np.log(women / (1 - women)), starts, ends, women)


def _chain(L: np.ndarray, starts: np.ndarray, ends: np.ndarray, women: float) -> np.ndarray:
    """Posterior log odds of each line, given all lines (forward-backward)."""
    n = len(L)
    pi = np.array([1.0 - women, women])
    E = np.stack([np.zeros(n), np.clip(L, -25, 25)], axis=1)
    E = np.exp(E - E.max(axis=1, keepdims=True))
    stay = np.interp(np.maximum(0.0, starts[1:] - ends[:-1]), _PAUSE, _STAYS)
    f, b = np.zeros((n, 2)), np.ones((n, 2))
    f[0] = pi * E[0] / (pi @ E[0])
    for i in range(1, n):
        q = (stay[i - 1] * f[i - 1] + (1 - stay[i - 1]) * pi) * E[i]
        f[i] = q / q.sum()
    for i in range(n - 2, -1, -1):
        m = E[i + 1] * b[i + 1]
        q = stay[i] * m + (1 - stay[i]) * (pi @ m)
        b[i] = q / q.sum()
    p = f * b
    return np.log(np.maximum(p[:, 1], 1e-300)) - np.log(np.maximum(p[:, 0], 1e-300))


def lean(number: float, women: float) -> float:
    """A line's number with what its character's other lines say (`women`:
    the share of their talk time that sounds like a woman's). Half a vote:
    a line follows its character unless its voice clearly says otherwise."""
    share = min(0.95, max(0.05, women))
    return number + 0.5 * math.log(share / (1.0 - share))


def confidence(number: float) -> float:
    """How sure a number is, 0..1 (0 = a coin toss, SURE = 0.64, 4 = 0.91).
    Counted on the drama checked by hand: about 80 % of the lines between 2
    and 4 were right, 98 % between 4 and 6, all 2,670 beyond 6."""
    return round(math.tanh(0.375 * abs(number)), 3)


# ---------------------------------------------------------------------------
# 4. group
# ---------------------------------------------------------------------------

SURE = 2.0            # |number| from which a line is filed by its side only
# the man-like and the woman-like lines of one character: mean voices this
# alike are one person's (a squeaky voice 0.75, two people 0.44-0.64)
ONE_PERSON = 0.70
_GROUP_SIM = 0.4      # average likeness that joins two groups
_GROUP_ONE = 0.75     # mean voices this alike are one person
_GROUP_MANY = 100     # this many steady lines on a side: stricter (below)
_GROUP_CAP = 20
_GROUP_MAX = 6000     # lines per side the grouping looks at (its memory)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def group(prints: list[np.ndarray | None], dur, ev, num: int = 0,
          cap: int = _GROUP_CAP) -> np.ndarray:
    """A person's number per line. The men's and the women's lines (`ev`, the
    numbers of settle()) are grouped apart, by average-linkage likeness of
    their steady voice prints; every line then joins the nearest voice, a
    sure one only on its own side. On a side with 100 steady lines (1.5 s)
    a group needs three of them, on a smaller side two of 1 s. At most `cap`
    people stay; with `num` that many (the most alike are joined).

    Clear pairs of neighbouring lines filed wrong (the same person split,
    two people joined) on eight dramas: 1.6-5.6 % by length, against 17-18 %
    with the recogniser's own speaker labels, which file most men of a long
    drama under one name."""
    from scipy.cluster.hierarchy import fcluster, linkage
    if not len(prints):
        return np.zeros(0, int)
    dur, ev = np.asarray(dur, dtype=float), np.asarray(ev, dtype=float)
    size = next((len(v) for v in prints if v is not None), 1)
    X = np.vstack([np.zeros(size) if v is None else _unit(np.asarray(v, dtype=float))
                   for v in prints])
    has = np.array([v is not None for v in prints], bool)
    side = np.where(ev > 0, 1, -1)
    C: list[np.ndarray] = []
    W: list[float] = []
    at: list[int] = []
    for s in (-1, 1):
        mine = has & (side == s)
        i, least = np.flatnonzero(mine & (np.abs(ev) >= SURE) & (dur >= 1.5)), 3
        if len(i) < _GROUP_MANY:
            i, least = np.flatnonzero(mine & (np.abs(ev) >= SURE) & (dur >= 1.0)), 2
        if len(i) < 2:
            i, least = np.flatnonzero(mine), 1
        if not len(i):
            continue
        if len(i) > _GROUP_MAX:
            i = np.sort(i[np.argsort(-dur[i])[:_GROUP_MAX]])
        lab = (fcluster(linkage(X[i], "average", metric="cosine"), 1.0 - _GROUP_SIM, "distance")
               if len(i) > 1 else np.ones(1, int))
        found = [i[lab == g] for g in np.unique(lab) if (lab == g).sum() >= least] or [i]
        for m in found:
            C.append(_unit(X[m].mean(axis=0)))
            W.append(float(len(m)))
            at.append(s)
    if not C:
        return np.zeros(len(prints), int)
    want = max(1, num) if num else cap
    while len(C) > 1:                  # one voice in two groups, or too many people
        M, sd = np.vstack(C), np.array(at)
        Q = M @ M.T
        # a man's and a woman's group are joined only to reach a wished number
        Q[sd[:, None] != sd[None]] -= 2.0 if num and len(C) > want else 9.0
        np.fill_diagonal(Q, -99.0)
        a, b = np.unravel_index(int(np.argmax(Q)), Q.shape)
        if Q[a, b] < -8.0 or len(C) <= want and (num or Q[a, b] < _GROUP_ONE):
            break
        C[a] = _unit(W[a] * C[a] + W[b] * C[b])
        W[a] += W[b]
        if at[a] != at[b]:
            at[a] = 0                  # both: any line may join it
        del C[b], W[b], at[b]
    M, sd = np.vstack(C), np.array(at)
    S = X @ M.T
    # a sure line joins its own side's people only (when that side has any)
    off = (side[:, None] == -sd[None]) & (np.abs(ev)[:, None] >= SURE)
    S = np.where(off & ~off.all(axis=1, keepdims=True), S - 9.0, S)
    lab = S.argmax(axis=1)
    # lines without a print: the line before them
    for i in np.flatnonzero(~has):
        lab[i] = lab[i - 1] if i else (lab[np.flatnonzero(has)[0]] if has.any() else 0)
    return np.unique(lab, return_inverse=True)[1].astype(int)


# ---------------------------------------------------------------------------
# Offline self-test (made-up voices; the real models too when they are here:
# python -m app.engines.voice_judge [a man's wav] [a woman's wav])
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    failures: list[str] = []

    def expect(cond: bool, label: str) -> None:
        print(("ok:   " if cond else "FAIL: ") + label)
        if not cond:
            failures.append(label)

    nan = float("nan")
    # weigh: both judges and the pitch
    e = weigh([[-5, -1, -6, -9], [5, -6, -1, -5], [nan, -9, -2, 0], [nan] * 4,
               [1.5, -1, -4, -6]], [120, 230, 300, 0, 110])
    expect(e[0] < -SURE and e[1] > SURE and e[2] > SURE and e[3] == 0.0 and e[4] < 0,
           f"weigh: man, woman, child, nothing heard, a deep voice taken for a woman's ({e})")
    expect(np.allclose(weigh([[float("inf"), -1, -6, -9]], [0]), weigh([[0, -1, -6, -9]], [0])),
           "weigh: an endless answer counts as none")

    # four people, 12 lines each, their one-word replies judged wrong
    rng = np.random.default_rng(5)
    people = rng.normal(size=(4, 192))
    who = np.array([0, 1, 2, 3] * 12)
    dur = np.where(np.arange(48) % 8 == 5, 0.4, 2.0)
    prints: list = [_unit(people[w] + (0.9 if d > 1 else 1.2) * rng.normal(size=192))
                    for w, d in zip(who, dur)]
    truth = np.where(who < 2, -1, 1)
    ev = truth * np.where(dur < 1, -0.8, 5.0)
    starts = np.arange(48) * 3.0
    L = settle(ev, prints, starts, starts + dur)
    expect((np.sign(L) == truth).all(), "settle: short lines follow the voices they sound like")
    lab = group(prints, dur, L)
    expect(len(set(lab.tolist())) == 4 and all(len(set(lab[who == w].tolist())) == 1
                                               for w in range(4)),
           f"group: four people found ({sorted(set(lab.tolist()))})")
    expect(len(set(group(prints, dur, L, num=2).tolist())) == 2
           and len(set(group(prints, dur, L, num=1).tolist())) == 1,
           "group: the wished number of people")
    prints[7] = None
    lab = group(prints, dur, L)
    expect(lab[7] == lab[6], "group: a line without a print goes with the line before it")
    for n in (0, 1, 2, 3):
        s, d = np.arange(n) * 2.0, np.full(n, 1.2)
        x = settle(ev[:n], prints[:n], s, s + d)
        expect(len(x) == n and len(group(prints[:n], d, x)) == n, f"{n} lines work")
    expect(len(group([None, None], [1, 1], [-3, 3])) == 2, "no voice prints at all work")
    # a pause-free reply between two sure lines of one side leans to them
    S = settle([-6, 0.2, -6], [None] * 3, [0, 2, 3], [2, 3, 5])
    expect(S[1] < 0, f"settle: the neighbours count ({S.round(1)})")
    expect(lean(1.0, 0.0) < 0 < lean(2.0, 0.0) and lean(1.0, 0.5) == 1.0,
           "lean: a character's other lines weigh about 1.5")
    expect(confidence(0) == 0.0 and 0.63 < confidence(-SURE) < 0.65 and confidence(9) > 0.99,
           "confidence: 0 = a coin toss")
    x = np.random.default_rng(1).normal(size=SR).astype(np.float32) * 0.1
    expect(_picture_a(x).shape == (80, 101) and _picture_b(x).shape == (64, 101)
           and np.isfinite(_picture_a(x[:900])).all(), "pictures: 80 / 64 bands, 10 ms frames")
    if model_present():
        for path, side in zip(sys.argv[1:3], (-1, 1)):
            from app.engines import audio_pipeline as ap
            y, sr = ap._read_wav_slice(path, 0.0, 8.0)
            h = listen(path, [(0.0, len(y) / sr), (0.0, 0.05)])
            v = weigh(h, [ap.voice_gender(path, 0.0, len(y) / sr)[2], 0])
            expect(v[0] * side > SURE and v[1] == 0.0, f"{Path(path).name}: {v[0]:.1f}")
    else:
        print("(models not on this PC: listen() not tried)")
    print("PASS" if not failures else f"FAILED: {failures}")
    raise SystemExit(1 if failures else 0)
