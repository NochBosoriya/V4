"""Burned-in (hard) subtitles: find the subtitle row of a video, read every
subtitle with its time on screen, and correct a speech-recognition
transcript from them.

Chinese short dramas nearly always carry their script as hard subtitles.
Speech recognition mishears homophones and near-homophones there (摩迪 for
摩的, 他 for 她, 领配 for 顶配, 静哥 for 镜头); the subtitles have the words
the actors say, so the transcribe step takes the words from them and keeps
the recogniser's timing.

OCR: PP-OCRv5 mobile (text detection + recognition; simplified and
traditional Chinese, Japanese, Latin letters) as ONNX on the CPU —
onnxruntime + OpenCV + numpy only. PaddleOCR's own package pulls in
scikit-learn, which Windows Smart App Control blocks on some PCs.

No Qt imports."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.core.errors import CancelledError
from app.core.logger import get_logger
from app.core.paths import ffmpeg_path, models_dir

log = get_logger("subtitle_ocr")

ProgressFn = Callable[[float, str], None]

# source languages whose subtitles this reader handles (the recogniser reads
# Chinese characters and kana; the transcript alignment is per character)
LANGS = {"zh", "ja"}

MODEL_ID = "subtitle-ocr"
_DIR = "subtitle_ocr"
# name: (bytes, sha256, mirrors)
FILES: dict[str, tuple[int, str, list[str]]] = {
    "det.onnx": (4819576, "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae", [
        "https://huggingface.co/breezedeus/cnstd-ppocr-ch_PP-OCRv5_det/resolve/main/"
        "ch_PP-OCRv5_det_infer.onnx",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/onnx/PP-OCRv5/"
        "det/ch_PP-OCRv5_mobile_det.onnx"]),
    "rec.onnx": (16631306, "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5", [
        "https://huggingface.co/breezedeus/cnocr-ppocr-ch_PP-OCRv5/resolve/main/"
        "ch_PP-OCRv5_rec_infer.onnx",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/onnx/PP-OCRv5/"
        "rec/ch_PP-OCRv5_rec_mobile_infer.onnx"]),
    "dict.txt": (74012, "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b", [
        "https://huggingface.co/webnn/PP-OCRv5-ONNX/resolve/main/ch_PP-OCRv5_dict.txt",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/paddle/PP-OCRv5/"
        "rec/ch_PP-OCRv5_rec_mobile_infer/ppocrv5_dict.txt"]),
}
SIZE_MB = 21
# bump when reading changes: cached subtitle lists of an older version are read again
# (2: subtitles that change their height during the video; `off` and `size`)
_READ_VERSION = 2


def model_dir() -> Path:
    return models_dir() / _DIR


def models_present() -> bool:
    d = model_dir()
    return all((d / n).is_file() and (d / n).stat().st_size == size
               for n, (size, _h, _u) in FILES.items())


def available() -> bool:
    """The reader can run: models downloaded and OpenCV + onnxruntime load."""
    if not models_present():
        return False
    try:
        import cv2  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class SubEvent:
    start: float
    end: float
    text: str
    conf: float = 1.0
    # its lettering against the subtitles before and after it: how far above
    # (−) or below their line it stands, in letter heights, and how tall it is
    off: float = 0.0
    size: float = 1.0
    # 0 = where most of the video's subtitles stand; else the number of the
    # part of the video whose text stands at another height or is of another
    # size (it must be what is said there, else it is no subtitle)
    part: int = 0

    @property
    def odd(self) -> bool:
        """Lettering unlike the dialogue's subtitles: a caption ("nine weeks
        later"), a sign or a phone's text that happens to stand near their
        line. In a 2½-hour drama every line of dialogue stood within 0.05
        letter heights of the same place and measured 0.9-1.1; one or two
        characters alone may be lower (天, 呵, 3年: down to 0.70)."""
        low = 0.75 if len(_norm(self.text)) > 2 else 0.6
        return abs(self.off) > 0.2 or not low <= self.size <= 1.3


# ---------------------------------------------------------------------------
# OCR (PP-OCRv5: DB text detection + CTC recognition)
# ---------------------------------------------------------------------------

_OCR: "_Ocr | None" = None
_OCR_LOCK = threading.Lock()


class _Ocr:
    def __init__(self, threads: int = 0) -> None:
        import onnxruntime as ort
        d = model_dir()
        so = ort.SessionOptions()
        # more threads per reader did not help (12 read slower than 4 on a
        # 32-thread CPU); several readers side by side do (read_subtitles)
        so.intra_op_num_threads = threads or max(1, min(4, (os.cpu_count() or 2) // 2))
        so.log_severity_level = 3
        self.det = ort.InferenceSession(str(d / "det.onnx"), so,
                                        providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(str(d / "rec.onnx"), so,
                                        providers=["CPUExecutionProvider"])
        with open(d / "dict.txt", encoding="utf-8") as f:
            self.chars = ["<blank>"] + [ln.rstrip("\r\n") for ln in f] + [" "]
        self.lock = threading.Lock()

    def detect(self, img: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """Text boxes (x0, y0, x1, y1, score) in `img` (BGR uint8)."""
        import cv2
        hh, ww = img.shape[:2]
        H, W = max(32, (hh + 31) // 32 * 32), max(32, (ww + 31) // 32 * 32)
        x = cv2.resize(img, (W, H)).astype(np.float32) / 255.0
        x = (x - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        with self.lock:
            prob = self.det.run(None, {self.det.get_inputs()[0].name:
                                       x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
        bm = (prob > 0.3).astype(np.uint8)
        cnts, _ = cv2.findContours(bm, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        sx, sy = ww / W, hh / H
        out = []
        for c in cnts:
            x0, y0, bw, bh = cv2.boundingRect(c)
            if bw < 4 or bh < 4:
                continue
            region = bm[y0:y0 + bh, x0:x0 + bw] > 0
            score = float(prob[y0:y0 + bh, x0:x0 + bw][region].mean())
            if score < 0.6:
                continue
            # DB "unclip": the map marks a shrunk text core
            dd = bw * bh * 1.5 / (2.0 * (bw + bh))
            out.append((int(max(0, x0 - dd) * sx), int(max(0, y0 - dd) * sy),
                        int(min(W, x0 + bw + dd) * sx), int(min(H, y0 + bh + dd) * sy), score))
        return out

    def recognize(self, crop: np.ndarray) -> tuple[str, float]:
        import cv2
        hh, ww = crop.shape[:2]
        if hh < 4 or ww < 4:
            return "", 0.0
        nw = max(16, min(1600, int(round(ww * 48.0 / hh))))
        x = cv2.resize(crop, (nw, 48)).astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        with self.lock:
            out = self.rec.run(None, {self.rec.get_inputs()[0].name:
                                      x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        idx = out.argmax(1)
        best = out.max(1)
        text, probs, last = [], [], 0
        for k, pr in zip(idx.tolist(), best.tolist()):
            if k != last and k != 0 and k < len(self.chars):
                text.append(self.chars[k])
                probs.append(pr)
            last = k
        return "".join(text), (float(np.mean(probs)) if probs else 0.0)

    def read_line(self, crop: np.ndarray) -> tuple[str, float]:
        """recognize(), and once more when the letters are far wider than
        tall — a clip of another shape stretched to this picture: squeezed
        to a normal width 三日后 was read at 0.98, as it stood 三昌后 at 0.77."""
        import cv2
        text, conf = self.recognize(crop)
        hh, ww = crop.shape[:2]
        wide = ww / max(1, len(_norm(text))) / max(1, hh)
        if text and wide > 1.4:
            again = self.recognize(cv2.resize(crop, (max(8, int(ww * 0.95 / wide)), hh),
                                              interpolation=cv2.INTER_AREA))
            if again[0] and again[1] > conf:
                return again
        return text, conf


def _ocr() -> _Ocr:
    global _OCR
    with _OCR_LOCK:
        if _OCR is None:
            _OCR = _Ocr()
        return _OCR


def read_image(img: np.ndarray, min_conf: float = 0.5,
               max_side: int = 1280) -> list[tuple[int, int, int, int, str, float]]:
    """Every text box in a picture (BGR uint8), anywhere in it: (x0, y0, x1,
    y1, text, conf) in the picture's own pixels, the surest first. The
    posters' "Detect text" uses it when PaddleOCR cannot run (its package
    can be blocked by Smart App Control); this reader only needs
    onnxruntime + OpenCV. Text is found on a copy at most `max_side` px
    and read from the full-size picture."""
    import cv2
    hh, ww = img.shape[:2]
    s = min(1.0, max_side / float(max(hh, ww)))
    small = img if s >= 1.0 else cv2.resize(img, (max(32, int(ww * s)), max(32, int(hh * s))),
                                            interpolation=cv2.INTER_AREA)
    ocr = _ocr()
    out = []
    for x0, y0, x1, y1, _score in ocr.detect(small):
        X0, Y0 = max(0, int(x0 / s)), max(0, int(y0 / s))
        X1, Y1 = min(ww, int(round(x1 / s))), min(hh, int(round(y1 / s)))
        if X1 - X0 < 6 or Y1 - Y0 < 6:
            continue
        crop = img[Y0:Y1, X0:X1]
        if crop.shape[0] >= 1.5 * crop.shape[1]:
            # a vertical column of text (CJK posters): read it turned, as
            # PaddleOCR does
            crop = np.ascontiguousarray(np.rot90(crop))
        txt, conf = ocr.recognize(crop)
        txt = txt.strip()
        if txt and conf >= min_conf:
            out.append((X0, Y0, X1, Y1, txt, conf))
    out.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]) * b[5], reverse=True)
    return out


# ---------------------------------------------------------------------------
# reading a video
# ---------------------------------------------------------------------------

_BAND_TOP = 0.5          # the subtitle search band: the lower half of the picture
_BAND_W = 960            # band width the OCR sees


def _probe_size(video: str) -> tuple[int, int]:
    from app.core.paths import ffprobe_path
    r = subprocess.run([ffprobe_path(), "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height", "-of", "csv=p=0", video],
                       capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    w, h = (int(v) for v in r.stdout.strip().split(",")[:2])
    return w, h


def _frames(video: str, fps: float, bw: int, bh: int, cancel,
            start: float = 0.0, length: float = 0.0):
    """Yield (time, BGR band image) for the lower half of the picture; from
    `start` s for `length` s (0 = to the end)."""
    span = ((["-ss", f"{start:.3f}"] if start > 0 else [])
            + (["-t", f"{length:.3f}"] if length > 0 else []))
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", *span, "-i", video, "-an", "-sn", "-dn",
           "-vf", f"fps={fps},crop=iw:ih*{1 - _BAND_TOP:.3f}:0:ih*{_BAND_TOP:.3f},"
                  f"scale={bw}:{bh}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    size = bw * bh * 3
    k = 0
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise CancelledError("cancelled")
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield start + k / fps, np.frombuffer(buf, np.uint8).reshape(bh, bw, 3)
            k += 1
    finally:
        try:
            proc.kill()
        except Exception:
            pass
        proc.wait()


@dataclass
class _Box:
    x0: int
    y0: int
    x1: int
    y1: int
    text: str
    conf: float


def _line_text(boxes: list[_Box], bw: int) -> str:
    """Boxes of one text line, left to right; a wide gap becomes a space."""
    boxes = sorted(boxes, key=lambda b: b.x0)
    out = boxes[0].text
    for a, b in zip(boxes, boxes[1:]):
        gap = b.x0 - a.x1
        out += (" " if gap > 0.8 * (a.y1 - a.y0) else "") + b.text
    return out


def _rows(boxes: list[_Box]) -> list[list[_Box]]:
    """Group boxes into text lines (vertical overlap)."""
    rows: list[list[_Box]] = []
    for b in sorted(boxes, key=lambda b: (b.y0 + b.y1) / 2):
        cy = (b.y0 + b.y1) / 2
        for r in rows:
            r0 = min(x.y0 for x in r)
            r1 = max(x.y1 for x in r)
            if r0 <= cy <= r1:
                r.append(b)
                break
        else:
            rows.append([b])
    return rows


_CALIB_S = 90.0          # s of video used to find the subtitle row
_SURVEY = 10             # every so many frames (2 s) the whole band is read, not only the row
_ROW_WIN = 40.0          # s of video searched at a time for subtitles at another height
_ROW_KEEP = 12.0         # s of subtitles more than the old height has: then it takes over
_PARALLEL_MIN_S = 240.0  # a shorter video is read by one reader
_PART_MIN_S = 60.0       # each reader of a long video gets at least this much


def _readers() -> int:
    """Readers working side by side on a long video (each with 2 threads).
    60 s of a drama on a 32-thread CPU: one reader 17.5 s, 4 readers 8.4 s,
    8 readers 6.1 s."""
    return max(1, min(8, (os.cpu_count() or 4) // 4))


class _AnyOf:
    """Set when any of the events is: the caller's Cancel, or a reader that
    failed (the others stop instead of reading on for nothing)."""

    def __init__(self, *events) -> None:
        self.events = [e for e in events if e is not None]

    def is_set(self) -> bool:
        return any(e.is_set() for e in self.events)


def _part_spans(duration: float, fps: float, readers: int) -> list[tuple[float, float]]:
    """(start, length) of the parts read side by side after the first
    _CALIB_S, on the frame grid (no frame read twice or left out); the last
    part runs to the end (length 0). [] = one reader for the whole video."""
    if readers < 2 or duration < _PARALLEL_MIN_S:
        return []
    rest = duration - _CALIB_S
    n = int(min(readers, rest // _PART_MIN_S))
    if n < 2:
        return []
    frames = int(round(rest * fps))
    per = frames // n
    head = int(round(_CALIB_S * fps))
    spans = [((head + k * per) / fps, per / fps) for k in range(n)]
    spans[-1] = (spans[-1][0], 0.0)
    return spans


def _survey(t: float, fps: float) -> bool:
    """A frame whose whole band is read even when the row is known."""
    return int(round(t * fps)) % _SURVEY == 0


def _same_picture(a: np.ndarray, b: np.ndarray | None) -> bool:
    """Two (reduced) pictures of the subtitle area show the same text: little
    changed on the whole, and nowhere much — four small letters over a still
    picture change its mean by less than the noise of a moving one."""
    if b is None or a.shape != b.shape:
        return False
    d = np.abs(a - b).mean(axis=2)
    if float(d.mean()) >= 1.5:
        return False
    h, w = d.shape[0] // 4 * 4, d.shape[1] // 4 * 4
    return not h or not w or float(
        d[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3)).max()) < 20.0


def _strip(row: tuple[float, float], bh: int) -> tuple[int, int]:
    """The rows of the band to read for the subtitle row (y centre, height)."""
    cy, rh = row
    return max(0, int(cy - 2.6 * rh)), min(bh, int(cy + 1.4 * rh))


def _scan(frames, ocr: "_Ocr", bw: int, bh: int,
          strip: tuple[int, int] | None = None, end: float = 0.0, tick=None,
          fps: float = 5.0):
    """Read the subtitle band of each frame: (found, strip). found: per frame
    the centred text lines (y centre, height, text, conf) in band px; strip:
    the band rows of the subtitle row once known (found from the first
    _CALIB_S of video, then only that part of the band is read, and the whole
    of it every _SURVEY frames: the subtitles may move). `end` > 0: frames
    from there on belong to the next reader."""
    found: list[tuple[float, list[tuple[float, float, str, float]]]] = []
    prev_small = None
    prev_lines: list[tuple[float, float, str, float]] = []
    for t, img in frames:
        if end and t >= end - 1e-6:
            break
        if tick is not None:
            tick(t)
        area = img if strip is None else img[strip[0]:strip[1]]
        whole = strip is not None and _survey(t, fps)
        # unchanged picture in the subtitle area: same text as before
        small = area[:, ::4][::4].astype(np.int16)
        if not whole and _same_picture(small, prev_small):
            found.append((t, prev_lines))
            continue
        prev_small = small
        view, y_off = (img, 0) if whole or strip is None else (area, strip[0])
        boxes = []
        for x0, y0, x1, y1, _s in ocr.detect(view):
            if y1 - y0 < 8 or (x1 - x0) < (y1 - y0) * 0.8:
                continue
            txt, conf = ocr.read_line(view[y0:y1, x0:x1])
            txt = txt.strip()
            if txt and conf >= 0.6:
                boxes.append(_Box(x0, y0 + y_off, x1, y1 + y_off, txt, conf))
        lines = []
        for r in _rows(boxes):
            x0 = min(b.x0 for b in r)
            x1 = max(b.x1 for b in r)
            cx = (x0 + x1) / 2 / bw
            if abs(cx - 0.5) > 0.12:          # subtitles are centred
                continue
            y0 = min(b.y0 for b in r)
            y1 = max(b.y1 for b in r)
            conf = min(b.conf for b in r)
            lines.append(((y0 + y1) / 2, float(y1 - y0), _line_text(r, bw), conf))
        found.append((t, lines))
        prev_lines = lines
        if strip is None and t >= _CALIB_S:
            row = _subtitle_row(found)
            if row is not None:
                strip = _strip(row, bh)
                prev_small = None
    return found, strip


def read_subtitles(video: str, progress: ProgressFn | None = None,
                   cancel: threading.Event | None = None,
                   fps: float = 5.0, duration: float = 0.0,
                   readers: int = 0) -> list[SubEvent]:
    """Every hard subtitle of `video` with its time on screen; [] when the
    video has none (no steady text row near the bottom of the picture).

    A video of _PARALLEL_MIN_S or more (its `duration` given) is read by
    several readers at once (`readers`, 0 = _readers()): the first _CALIB_S
    by one, which finds the subtitle row, then the rest in parts side by
    side, each with its own OCR model; the frames come out the same.

    Subtitles may stand at another height for a part of the video
    (_rows_over_time): where the row read was the wrong one, that part is
    read again."""
    w, h = _probe_size(video)
    bw = _BAND_W if w >= _BAND_W else w - w % 2
    bh = max(32, int(round(h * (1 - _BAND_TOP) * bw / w / 2)) * 2)
    spans = _part_spans(duration, fps, readers or _readers())
    lock = threading.Lock()
    read = [0]

    def tick(t: float) -> None:
        if progress is None or duration <= 0:
            return
        with lock:
            read[0] += 1
            n = read[0]
        if n % 25 == 0:
            done = n / fps if spans else t
            progress(min(0.99, done / duration),
                     f"Reading on-screen subtitles {done:.0f}/{duration:.0f} s")

    def side_by_side(parts: list[tuple[float, float, tuple[int, int] | None]]) -> list[list]:
        """What is found in each part (start, length, strip), read at once by
        up to `readers` readers with their own OCR model."""
        stop = threading.Event()
        either = _AnyOf(cancel, stop)

        def one(part: tuple[float, float, tuple[int, int] | None]):
            start, length, strip = part
            try:
                got, _s = _scan(_frames(video, fps, bw, bh, either, start,
                                        length + 1.0 if length else 0.0),
                                _Ocr(threads=2), bw, bh, strip=strip,
                                end=start + length if length else 0.0, tick=tick, fps=fps)
                return got
            except BaseException:
                stop.set()
                raise

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, min(len(parts), readers or _readers()))) as ex:
            futures = [ex.submit(one, x) for x in parts]
        errors = [f.exception() for f in futures if f.exception() is not None]
        if errors:
            # the reader that failed, not the ones it stopped
            raise next((e for e in errors if not isinstance(e, CancelledError)), errors[0])
        return [f.result() for f in futures]

    if not spans:
        found, strip = _scan(_frames(video, fps, bw, bh, cancel), _ocr(), bw, bh, tick=tick,
                             fps=fps)
    else:
        head = spans[0][0]
        found, strip = _scan(_frames(video, fps, bw, bh, cancel, 0.0, head + 1.0), _ocr(),
                             bw, bh, end=head, tick=tick, fps=fps)
        if strip is None:
            # one reader finds the row at its first frame after _CALIB_S, from
            # the frames before it: the same frames, so the same row
            row = _subtitle_row(found)
            if row is not None:
                strip = _strip(row, bh)
        for got in side_by_side([(start, length, strip) for start, length in spans]):
            found.extend(got)
        log.info("on-screen subtitles: %d readers side by side after the first %.0f s",
                 len(spans), head)
    rows = _rows_over_time(found, fps)
    if not rows:
        log.info("no hard subtitles found in %s", os.path.basename(video))
        return []
    if strip is not None:
        again = _missed_parts(rows, strip, found[-1][0], bh, fps)
        if again:
            log.info("on-screen subtitles at another height: %s read again",
                     ", ".join(f"{a:.0f}-{a + n:.0f} s" for a, n, _s in again))
            fresh = {round(t * fps): _seen(t, lines, new, fps)
                     for (_a, _n, new), got in zip(again, side_by_side(again)) for t, lines in got}
            found = [(t, _both(_seen(t, lines, strip, fps), fresh[round(t * fps)])
                      if round(t * fps) in fresh else lines) for t, lines in found]
            rows = _rows_over_time(found, fps)
    # the first part with the same row stands for each part
    first = [next(j for j, (_t, q) in enumerate(rows) if q == r) for _t, r in rows]
    per_frame: list[tuple[float, str, float, tuple[float, float, int] | None]] = []
    for t, lines in found:
        k = at = _row_at(rows, t)
        keep = [ln for ln in lines if _on_row(ln, rows[k][1])]
        for j in (k - 1, k + 1):                      # around a change of height: either row
            if not keep and 0 <= j < len(rows) and abs(t - rows[max(j, k)][0]) <= 5.0:
                at, keep = j, [ln for ln in lines if _on_row(ln, rows[j][1])]
        if len(keep) > 1:
            # with a line at the usual place, text of another size next to it
            # (a phone, a sign, a caption) is not its second line
            cy, rh = rows[at][1]
            if any(abs(ln[0] - cy) <= 0.3 * rh and 0.75 <= ln[1] / rh <= 1.3 for ln in keep):
                keep = [ln for ln in keep if 0.75 <= ln[1] / rh <= 1.3]
            keep = _once(sorted(keep, key=lambda ln: _unlike(ln, rows[at][1])))
        keep.sort(key=lambda ln: ln[0])               # a two-line subtitle: top line first
        text = "".join(ln[2] for ln in keep)
        conf = min((ln[3] for ln in keep), default=0.0)
        per_frame.append((t, text, conf,
                          (keep[0][0], keep[0][1], first[at]) if len(keep) == 1 else None))
    shown = _events(per_frame, fps)
    # which part of the video each belongs to; the row most of them are on is 0
    of = [_row_at(rows, (e.start + e.end) / 2) for e, _at in shown]
    of = [next((j for j in (k, k - 1, k + 1) if 0 <= j < len(rows) and first[j] == at[2]), k)
          if at is not None else k for k, (_e, at) in zip(of, shown)]
    usual = Counter(first[k] for k in of).most_common(1)[0][0] if of else 0
    for k, (e, _at) in zip(of, shown):
        e.part = 0 if first[k] == usual else k + 1
    # a sign or a caption read on the row by chance reads less sure than
    # subtitle lettering
    events = [e for e in _lettering(shown) if e.conf >= 0.8]
    # a channel name / watermark sitting on the subtitle row the whole time
    on = sum(e.end - e.start for e in events)
    stay = Counter()
    for e in events:
        stay[e.text] += e.end - e.start
    events = [e for e in events if not (on > 60 and stay[e.text] > 0.3 * on)]

    def high(row: tuple[float, float]) -> str:
        return f"{100 * (_BAND_TOP + (1 - _BAND_TOP) * row[0] / bh):.0f}%"
    log.info("%d hard subtitles read (row at %s of the picture height), %d in other lettering",
             len(events), high(rows[0][1]) + "".join(
                 f", from {t:.0f} s at {high(r)}" for t, r in rows[1:]), sum(e.odd for e in events))
    return events


def _on_row(ln: tuple, row: tuple[float, float]) -> bool:
    """A text line (y centre, height, …) on the subtitle row (its upper line
    of two counts too)."""
    cy, rh = row
    return cy - 1.6 * rh <= ln[0] <= cy + 0.7 * rh and 0.6 * rh <= ln[1] <= 1.6 * rh


def _seen(t: float, lines: list[tuple], strip: tuple[int, int], fps: float) -> list[tuple]:
    """Of a frame's lines (from _scan with this strip) those really looked at
    in it. A frame whose strip did not change repeats the lines of the one
    before, also those outside the strip, seen up to 2 s ago in the last frame
    read as a whole: with them a subtitle at another height stayed up to 1.3 s
    after it was gone (8-12 of 79 in a test video, #127)."""
    if _survey(t, fps):
        return lines
    return [ln for ln in lines if strip[0] <= ln[0] <= strip[1]]


def _both(a: list[tuple], b: list[tuple]) -> list[tuple]:
    """The lines of two readings of one frame, `b` the later one. Of two at
    the same place the taller one: the other was cut by the edge of the strip
    it was read in, and may be read right but looks small and too low."""
    out = list(b)
    for ln in a:
        k = next((k for k, q in enumerate(out) if abs(ln[0] - q[0]) <= 0.5 * max(ln[1], q[1])), None)
        if k is None:
            out.append(ln)
        elif ln[1] > 1.1 * out[k][1]:
            out[k] = ln
    return out


def _once(lines: list[tuple]) -> list[tuple]:
    """Without a line that is drawn into another one before it and has (most
    of) its characters: the same subtitle twice in the picture, in two sizes."""
    out: list[tuple] = []
    for ln in lines:
        text = _norm(ln[2])
        for q in out:
            same = SequenceMatcher(None, text, _norm(q[2]), autojunk=False).get_matching_blocks()
            if (abs(ln[0] - q[0]) < 0.95 * max(ln[1], q[1])
                    and sum(b.size for b in same) >= 0.6 * len(text)):
                break
        else:
            out.append(ln)
    return out


def _unlike(ln: tuple, row: tuple[float, float]) -> float:
    """How far a line is from a row's place and lettering."""
    return abs(ln[0] - row[0]) / row[1] + abs(float(np.log(ln[1] / row[1])))


def _row_at(rows: list[tuple[float, tuple[float, float]]], t: float) -> int:
    """Which of _rows_over_time's rows holds at `t` s."""
    k = 0
    while k + 1 < len(rows) and rows[k + 1][0] <= t:
        k += 1
    return k


def _rows_over_time(found, fps: float) -> list[tuple[float, tuple[float, float]]]:
    """Where the subtitles stand: [(from s, (y centre, height)), …], [] when
    the video has none. Many videos have one row; but in a 63-minute tall
    compilation they stood at 91 % of the picture for 28 minutes and at 80 %
    after that, and a 2-hour drama had 74 s of another drama in it, with its
    subtitles higher up, and three minutes with letters 1.6 times as big —
    with one row for the whole video those were not read, or only in part.
    Another row (or size) found in some _ROW_WIN s takes over from the one
    before it only when it has _ROW_KEEP s of subtitles more: a caption or a
    phone's text does not."""
    main = _subtitle_row(found)
    look = [(t, lines) for t, lines in found if _survey(t, fps)]
    count = Counter(x for _t, lines in look for x in {ln[2] for ln in lines})
    fixed = {x for x, n in count.items() if n > 0.2 * len(look)}     # a logo, a channel name
    look = [(t, [ln for ln in lines if ln[2] not in fixed]) for t, lines in look]
    rows = [main] if main is not None else []
    size = max(2, int(_ROW_WIN * fps / _SURVEY))
    for k in range(0, max(1, len(look) - size // 2), size // 2):
        r = _subtitle_row(look[k:k + size])
        if r is not None and not any(_on_row(r, q) and 1 / 1.35 <= r[1] / q[1] <= 1.35 for q in rows):
            rows.append(r)
    if len(rows) < 2:
        return [(0.0, r) for r in rows]
    # who is on screen when: a line counts for the row it is most like, and
    # text at the main row's height for the row(s) there alone (a second
    # language under the subtitles is there all the time too)
    level = [main is not None and abs(r[0] - main[0]) <= 0.7 * main[1] for r in rows]
    hits = []
    for _t, lines in look:
        on = [False] * len(rows)
        for ln in lines:
            fit = [s for s, r in enumerate(rows) if _on_row(ln, r)]
            if fit:
                on[min(fit, key=lambda s: _unlike(ln, rows[s]))] = True
        if any(x and y for x, y in zip(on, level)):
            on = [x and y for x, y in zip(on, level)]
        hits.append(on)
    keep = _ROW_KEEP * fps / _SURVEY
    score, came = [0.0] * len(rows), []
    for on in hits:
        top = max(range(len(rows)), key=lambda s: score[s])
        came.append([s if score[s] >= score[top] - keep else top for s in range(len(rows))])
        score = [score[c] - (keep if c != s else 0.0) + on[s] for s, c in enumerate(came[-1])]
    path = [max(range(len(rows)), key=lambda s: score[s])]
    for prev in reversed(came[1:]):
        path.append(prev[path[-1]])
    path.reverse()
    out = [(0.0, rows[path[0]])]
    for k in range(1, len(path)):
        a, b = path[k - 1], path[k]
        if a != b:
            # between the last text on the old row and the first on the new
            last = next((look[j][0] for j in range(k - 1, -1, -1) if hits[j][a]), look[k - 1][0])
            first = next((look[j][0] for j in range(k, len(look)) if hits[j][b]), look[k][0])
            out.append((round((last + first) / 2, 2), rows[b]))
    return out


def _missed_parts(rows: list[tuple[float, tuple[float, float]]], strip: tuple[int, int],
                  end: float, bh: int, fps: float
                  ) -> list[tuple[float, float, tuple[int, int]]]:
    """The parts of the video (start, length, strip; on the frame grid) whose
    subtitle row lies outside the strip that was read (the strip has 0.6-0.7
    letter heights to spare), with 5 s of what comes before and after."""
    out = []
    for k, (t0, row) in enumerate(rows):
        cy, rh = row
        if strip[0] <= max(0.0, cy - 1.9 * rh) and min(float(bh), cy + 0.8 * rh) <= strip[1]:
            continue
        a = max(0, int(round((t0 - 5.0) * fps)))
        b = int(round((min(end, rows[k + 1][0] + 5.0) if k + 1 < len(rows) else end) * fps)) + 1
        n = max(1, min(_readers(), int((b - a) / fps // _PART_MIN_S)))
        cut = [a + (b - a) * j // n for j in range(n + 1)]
        out += [(x / fps, (y - x) / fps, _strip(row, bh)) for x, y in zip(cut, cut[1:])]
    return out


def _lettering(shown: list[tuple[SubEvent, tuple[float, float, int] | None]]) -> list[SubEvent]:
    """The subtitles with their `off` and `size`: a one-line subtitle against
    the ten one-line ones before it and the ten after it, whichever it is
    more like (the lettering may change with the episode)."""
    from bisect import bisect_left, bisect_right
    plain = [k for k, (e, at) in enumerate(shown) if at is not None and len(_norm(e.text)) >= 2]
    for k, (e, at) in enumerate(shown):
        if at is None:
            continue
        best = None
        a, b = bisect_left(plain, k), bisect_right(plain, k)
        for near in (plain[max(0, a - 10):a], plain[b:b + 10]):
            spots = [shown[j][1] for j in near if shown[j][1][2] == at[2]]     # the same row
            if len(spots) >= 4:
                y, h = (float(np.median([s[i] for s in spots])) for i in (0, 1))
                off, size = (at[0] - y) / h, at[1] / h
                odd = abs(off) + abs(float(np.log(size)))
                if best is None or odd < best[0]:
                    best = (odd, off, size)
        if best is not None:
            e.off, e.size = round(best[1], 2), round(best[2], 2)
    return [e for e, _at in shown]


def _subtitle_row(found) -> tuple[float, float] | None:
    """(y centre, height) in band px of the row where changing, centred text
    keeps appearing; None when there is no such row."""
    items = [(ln[0], ln[1], ln[2]) for _t, lines in found for ln in lines
             if len(re.sub(r"\s", "", ln[2])) >= 2]
    if len(items) < 8:
        return None
    count = Counter(it[2] for it in items)
    frames = max(1, len(found))
    # text that never changes (a logo, a channel name) is not a subtitle
    items = [it for it in items if count[it[2]] < 0.5 * frames]
    if len(items) < 8:
        return None
    hs = np.array([it[1] for it in items])
    ys = np.array([it[0] for it in items])
    step = max(2.0, float(np.median(hs)) * 0.5)
    best, best_n = None, 0
    for y in ys:
        near = np.abs(ys - y) <= step
        if near.sum() > best_n:
            best, best_n = y, int(near.sum())
    near = np.abs(ys - best) <= step
    texts = {items[k][2] for k in np.nonzero(near)[0]}
    if len(texts) < 4 or best_n < 0.05 * frames:
        return None
    return float(np.median(ys[near])), float(np.median(hs[near]))


def _events(per_frame: list[tuple[float, str, float, tuple[float, float, int] | None]],
            fps: float) -> list[tuple[SubEvent, tuple[float, float, int] | None]]:
    """Frames (t, text, conf, place) showing (nearly) the same text become one
    subtitle; its text is the reading seen most (OCR flickers by a character
    now and then). With each its place (y centre, height, row number), None
    for a subtitle of two lines."""
    half = 0.5 / fps
    out: list[tuple[SubEvent, tuple[float, float, int] | None]] = []
    run: list[tuple[float, str, float, tuple[float, float, int] | None]] = []

    def close() -> None:
        if not run:
            return
        votes: Counter = Counter()
        for _t, txt, c, _at in run:
            votes[txt] += c
        text = votes.most_common(1)[0][0]
        start, end = run[0][0] - half, run[-1][0] + half
        if end - start >= 0.25 or len(run) >= 2:
            at = [x for _t, txt, _c, x in run if txt == text]
            place = None if None in at else (
                float(np.median([x[0] for x in at])), float(np.median([x[1] for x in at])), at[0][2])
            out.append((SubEvent(round(max(0.0, start), 2), round(end, 2), text,
                                 round(max(c for _t, txt, c, _at in run if txt == text), 3)), place))
        run.clear()

    for t, text, conf, at in per_frame:
        norm = _norm(text)
        if not norm:
            close()
            continue
        if run:
            last = _norm(run[-1][1])
            if SequenceMatcher(None, last, norm, autojunk=False).ratio() < 0.7:
                close()
        run.append((t, text, conf, at))
    close()
    return out


def _norm(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "", flags=re.UNICODE).lower()


def cached_read(video: str, cache_path: str, progress: ProgressFn | None = None,
                cancel: threading.Event | None = None,
                duration: float = 0.0) -> list[SubEvent]:
    """read_subtitles, kept in `cache_path` for the same video file."""
    st = os.stat(video)
    key = hashlib.sha1(f"{os.path.abspath(video).lower()}|{st.st_size}|{int(st.st_mtime)}|"
                       f"{_READ_VERSION}".encode("utf-8")).hexdigest()
    try:
        with open(cache_path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("key") == key:
            return [SubEvent(**e) for e in d.get("events") or []]
    except (OSError, ValueError, TypeError):
        pass
    events = read_subtitles(video, progress, cancel, duration=duration)
    tmp = cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"key": key, "events": [asdict(e) for e in events]}, f,
                  ensure_ascii=False, indent=0)
    os.replace(tmp, cache_path)
    return events


# ---------------------------------------------------------------------------
# correcting a transcript from the subtitles
# ---------------------------------------------------------------------------

_PUNCT = re.compile(r"[\s\W_]", flags=re.UNICODE)


def _units(text: str) -> list[str]:
    """Characters of `text` with trailing punctuation attached (\"的？\");
    a Latin word or number stays one unit (\"H2\")."""
    out: list[str] = []
    for m in re.finditer(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text or ""):
        tok = m.group(0)
        if _PUNCT.fullmatch(tok):
            if out:
                out[-1] += tok
            continue
        out.append(tok)
    return out


# The reader takes the numeral 一 (one flat stroke) at the start of a
# subtitle for a dash ("-个小时前" for 一个小时前, "-瓶30万"); it counts as 一
# only where the speech has one (a dash inside a line is punctuation:
# "我靠-你怎么全区第一了").
_LEAD_DASH = re.compile(r"^\s*[-－—–](?![-－—–])(?=[一-鿿])")


def _ocr_text(text: str, lang: str) -> tuple[str, bool]:
    """(text to align, whether its first character is a dash read as 一)."""
    m = _LEAD_DASH.match(text or "") if lang == "zh" else None
    return ("一" + text[m.end():], True) if m else (text or "", False)


def word_cap(text: str) -> float:
    """The longest time one recognised word can take, seconds."""
    return 0.8 + 0.3 * len(text.strip())


def _capped(start: float, end: float, text: str, late: bool) -> tuple[float, float]:
    """A recognised word's time without a stretch across silence or music
    (Deepgram gave one 了 7.7 s, too far from its subtitle to be matched):
    the first word_cap() seconds of it, or (`late`) the last."""
    cap = word_cap(text)
    if end - start > cap:
        return (end - cap, end) if late else (start, start + cap)
    return start, end


def _side(events: list[SubEvent], sounds: Callable[[int], list[str]], start: float, end: float,
          cap: float, mine: list[str]) -> bool | None:
    """Whether a stretched word was said at the end of its time (True) or at
    its start (False): where the only subtitle around that has it is shown.
    None when no subtitle tells."""
    hits = [e for k, e in enumerate(events) if e.start < end + 0.5 and e.end > start - 0.5
            and any(sounds(k)[n:n + len(mine)] == mine for n in range(len(sounds(k))))]
    if len(hits) != 1:
        return None
    e = hits[0]

    def shown(a: float, b: float) -> float:
        return max(0.0, min(b, e.end + 0.2) - max(a, e.start - 0.3))
    early, late = shown(start, start + cap), shown(end - cap, end)
    return None if early == late else late > early


_PY_CACHE: dict[str, str] = {}


def _sound(u: str, lang: str) -> str:
    """Pinyin without tone for a Chinese character (traditional too); the
    lower-case unit otherwise."""
    core = _PUNCT.sub("", u).lower()
    if lang != "zh" or not core or not ("一" <= core[0] <= "鿿"):
        return core
    if core in _PY_CACHE:
        return _PY_CACHE[core]
    try:
        from pypinyin import lazy_pinyin
        s = "".join(lazy_pinyin(core))
    except Exception:
        s = core
    _PY_CACHE[core] = s
    return s


def _initial_final(py: str) -> tuple[str, str]:
    for ini in ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
                "j", "q", "x", "r", "z", "c", "s", "y", "w"):
        if py.startswith(ini):
            return ini, py[len(ini):]
    return "", py


def _sub_cost(a: str, b: str, lang: str) -> float:
    ca, cb = _PUNCT.sub("", a).lower(), _PUNCT.sub("", b).lower()
    if ca == cb:
        return 0.0
    sa, sb = _sound(a, lang), _sound(b, lang)
    if sa and sa == sb:
        return 0.15                    # homophone (他/她, 迪/的) or the same char written another way
    if lang == "zh" and sa and sb:
        ia, fa = _initial_final(sa)
        ib, fb = _initial_final(sb)
        flat = {"zh": "z", "ch": "c", "sh": "s"}
        if fa == fb or flat.get(ia, ia) == flat.get(ib, ib) and \
                fa.rstrip("g") == fb.rstrip("g"):
            return 0.55                # near-homophone (领/顶, 开/拍)
    return 0.85


_GAP = 0.6
_BAND = 2.5        # s: an OCR character is matched only with speech this close in time


@dataclass
class _U:
    text: str
    start: float
    end: float
    seg: int = -1          # ASR segment
    ev: int = -1           # subtitle event
    speaker: Any = None
    dash: bool = False     # a subtitle's leading dash, maybe the numeral 一
    word: int = -1         # the recogniser's word it is part of ("剪。我" is two)


def _align(asr: list[_U], ocr: list[_U], lang: str) -> list[tuple[int | None, int | None]]:
    """Banded edit-distance alignment of recognised characters with
    subtitle characters (times within _BAND seconds). Returns pairs
    (asr index | None, ocr index | None) in order."""
    n, m = len(asr), len(ocr)
    to = [(u.start + u.end) / 2 for u in ocr]
    ta = [(u.start + u.end) / 2 for u in asr]
    import bisect
    # row i = the first i recognised characters done: subtitle characters
    # well before the last of them must be done too, and any up to the next
    # one (plus the band) may be
    lo = [0] * (n + 1)
    hi = [0] * (n + 1)
    for i in range(n + 1):
        lo[i] = bisect.bisect_left(to, ta[i - 1] - _BAND) if i > 0 else 0
        hi[i] = bisect.bisect_right(to, ta[i] + _BAND) if i < n else m
    for i in range(1, n + 1):
        hi[i] = max(hi[i], hi[i - 1])
        lo[i] = min(max(lo[i], lo[i - 1]), hi[i - 1])
    INF = float("inf")
    cost: list[dict[int, float]] = []
    back: list[dict[int, int]] = []           # 0 diag, 1 up (asr only), 2 left (ocr only)
    for i in range(n + 1):
        row: dict[int, float] = {}
        bk: dict[int, int] = {}
        prev = cost[i - 1] if i > 0 else None
        for j in range(lo[i], hi[i] + 1):
            best, how = INF, -1
            if i == 0 and j == 0:
                best, how = 0.0, 0
            if i > 0 and j > 0 and prev is not None and (j - 1) in prev:
                dt = abs(ta[i - 1] - to[j - 1])
                if dt <= _BAND:
                    # far apart in time: rather not the same character
                    c = prev[j - 1] + _sub_cost(asr[i - 1].text, ocr[j - 1].text, lang) \
                        + 0.3 * max(0.0, dt - 0.6)
                    if c < best:
                        best, how = c, 0
            if i > 0 and prev is not None and j in prev:
                c = prev[j] + _GAP
                if c < best:
                    best, how = c, 1
            if j > 0 and (j - 1) in row:
                c = row[j - 1] + _GAP
                if c < best:
                    best, how = c, 2
            if how >= 0:
                row[j] = best
                bk[j] = how
        cost.append(row)
        back.append(bk)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    if j not in back[i]:
        j = max(back[i])
        pairs.extend((None, k) for k in range(m - 1, j - 1, -1))
    while i > 0 or j > 0:
        how = back[i].get(j, 1 if i > 0 else 2)
        if how == 0 and i > 0 and j > 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif how == 1 and i > 0:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


@dataclass
class ApplyStats:
    matched: int = 0           # recognised characters confirmed by the subtitles
    changed: int = 0           # recognised characters replaced by the subtitle's
    added: int = 0             # subtitle characters the recogniser missed
    dropped: int = 0           # recognised characters not in the subtitles
    coverage: float = 0.0      # share of subtitle characters matched with speech
    used: bool = False         # the subtitles were applied
    examples: list[str] | None = None
    # SubEvents nobody says: captions, signs (other lettering, not heard)
    captions: list | None = None


def apply_to_segments(segments: list, events: list[SubEvent], lang: str,
                      voiced: Callable[[float, float], float] | None = None,
                      word_cls: Any = None, seg_cls: Any = None,
                      _under: list[SubEvent] | None = None) -> tuple[list, ApplyStats]:
    """Segments whose words carry the subtitle text and the recogniser's
    timing; a segment also ends where one subtitle gives way to the next
    (a turn of speakers nearly always does). Unchanged when the subtitles do
    not transcribe this speech (too little of them matches).

    A subtitle nobody was heard saying becomes a line of its own at its
    on-screen time when `voiced(start, end)` (the share of that time with a
    voice in it) says someone speaks there — the recogniser missed it; a
    title card or a caption over silence is left out.

    The text of a part of the video at another height or size
    (SubEvent.part) is left out when it is not what is said there.

    One in other lettering than the dialogue's (SubEvent.odd) whose words
    were not heard is a caption (`_under`, for the second pass): where it
    would have become a line its segment is marked `caption`. Words heard
    only under it are left out as under any subtitle that has other words:
    over a "days later" with music the recogniser heard "tango"."""
    lang = (lang or "").split("-")[0].lower()
    st = ApplyStats(examples=[])
    if not events or not segments:
        return segments, st
    if word_cls is None or seg_cls is None:
        from app.engines.audio_pipeline import Segment, Word
        word_cls, seg_cls = word_cls or Word, seg_cls or Segment
    heard_as: dict[int, list[str]] = {}

    def sounds(k: int) -> list[str]:
        if k not in heard_as:
            heard_as[k] = [_sound(u, lang) for u in _units(_ocr_text(events[k].text, lang)[0])]
        return heard_as[k]

    asr: list[_U] = []
    n_word = 0
    for si, seg in enumerate(segments):
        words = [w for w in (getattr(seg, "words", None) or []) if str(w.text).strip()]
        if not words:
            us = _units(str(seg.text))
            dur = (float(seg.end) - float(seg.start)) / max(1, len(us))
            asr += [_U(u, float(seg.start) + k * dur, float(seg.start) + (k + 1) * dur, si,
                       speaker=getattr(seg, "speaker", None)) for k, u in enumerate(us)]
            continue
        for wi, w in enumerate(words):
            us = _units(str(w.text))
            if not us:
                if asr and asr[-1].seg == si:      # punctuation word: onto the last unit
                    asr[-1].text += str(w.text).strip()
                continue
            ws, we, cap = float(w.start), float(w.end), word_cap(str(w.text))
            if we - ws > cap:
                late = _side(events, sounds, ws, we, cap, [_sound(u, lang) for u in us])
                if late is None:            # Whisper's first words: see _unstretch
                    late = wi == 0 and not getattr(w, "speaker", None)
                ws, we = _capped(ws, we, str(w.text), late)
            dur = (we - ws) / len(us)
            for k, u in enumerate(us):
                n_word += k == 0 or bool(_PUNCT.search(us[k - 1]))
                asr.append(_U(u, ws + k * dur, ws + (k + 1) * dur, si, word=n_word,
                              speaker=getattr(w, "speaker", None)))
    ocr: list[_U] = []
    for ei, e in enumerate(events):
        text, dash = _ocr_text(e.text, lang)
        us = _units(text)
        dur = (e.end - e.start) / max(1, len(us))
        ocr += [_U(u, e.start + k * dur, e.start + (k + 1) * dur, ev=ei, dash=dash and k == 0)
                for k, u in enumerate(us)]
    if not asr or not ocr:
        return segments, st
    pairs = _align(asr, ocr, lang)
    other = _unsaid_parts(events, asr, ocr, pairs, lang)
    if other:
        log.info("text at another height that nobody says (%s): no subtitles", ", ".join(
            f"{min(e.start for e in events if e.part == k):.0f}-"
            f"{max(e.end for e in events if e.part == k):.0f} s" for k in sorted(other)))
        return apply_to_segments(segments, [e for e in events if e.part not in other],
                                 lang, voiced, word_cls, seg_cls, _under)
    caps = _captions(events, asr, ocr, pairs, lang)
    if caps:
        # nobody's words: the speech is matched without them
        heard = {ocr[o].ev for a, o in pairs if a is not None and o is not None}
        segs, st = apply_to_segments(segments, [e for ei, e in enumerate(events) if ei not in caps],
                                     lang, voiced, word_cls, seg_cls,
                                     (_under or []) + [events[ei] for ei in sorted(caps)])
        st.captions = sorted([events[ei] for ei in caps] + (st.captions or []),
                             key=lambda e: e.start)
        if st.used:
            shown: list[SubEvent] = []
            for ei in sorted(caps):
                e = events[ei]
                if ei not in heard and voiced is not None and voiced(e.start, e.end) < 0.35:
                    continue
                if shown and shown[-1].text == e.text and e.start - shown[-1].end <= 0.6:
                    shown[-1].end = e.end           # one caption, not read in a frame or two
                else:
                    shown.append(SubEvent(e.start, e.end, e.text))
            segs += [seg_cls(start=e.start, end=e.end, text=e.text, speaker=None,
                             words=[word_cls(start=e.start, end=e.end, text=e.text, speaker=None)],
                             subtitle=True, caption=True) for e in shown]
            segs.sort(key=lambda s: (s.start, s.end))
        return segs, st
    good = sum(1 for a, o in pairs if a is not None and o is not None
               and _sub_cost(asr[a].text, ocr[o].text, lang) <= 0.15)
    st.coverage = round(good / max(1, len(ocr)), 3)
    if st.coverage < 0.45:
        log.info("subtitles do not transcribe the speech (%.0f%% match); transcript kept",
                 100 * st.coverage)
        return segments, st
    # which subtitle events have speech matched to them at all; one nobody
    # was heard saying counts only with a voice under it
    ev_spoken = Counter(ocr[o].ev for a, o in pairs if a is not None and o is not None)
    silent = {ei for ei, e in enumerate(events) if not ev_spoken.get(ei)
              and (voiced is None or voiced(e.start, e.end) < 0.35)}
    # nobody said the copy of a subtitle read twice: it is no line of its own
    for ei, e in enumerate(events):
        if ev_spoken.get(ei) or ei in silent:
            continue
        for nj in (ei - 1, ei + 1):
            if ev_spoken.get(nj) and _read_again(events, ei, nj, lang):
                silent.add(ei)
                log.info("subtitle %r read again as %r: the copy is left out",
                         events[nj].text, e.text)
                break
    if silent:
        pairs = [(a, o) for a, o in pairs if o is None or ocr[o].ev not in silent]
    out: list[_U] = []
    pending: list[_U] = []                   # subtitle characters waiting for a time

    def on_screen(u: _U) -> bool:
        t = (u.start + u.end) / 2
        k = _event_at(events, t)
        return k is not None and k not in silent or _event_at(_under or [], t) is not None

    # heard words the subtitle there has in its own way, or has elsewhere
    left_out = {a for a, o in pairs if a is not None and o is None and on_screen(asr[a])}
    astray, joins = _astray(events, asr, ocr, pairs, left_out, lang)
    left_out = (left_out | astray) - joins.keys()
    for a, o in pairs:
        if o is not None and ocr[o].dash and (a is None or _sound(asr[a].text, lang) != "yi"):
            # the leading dash was punctuation (nobody said 一 there); a word
            # heard in its place is under the subtitle: dropped like others
            if a is not None:
                st.dropped += 1
            continue
        if a is not None and o is not None:
            ua, uo = asr[a], ocr[o]
            u = _U(uo.text, ua.start, ua.end, ua.seg, uo.ev, ua.speaker)
            if _PUNCT.sub("", ua.text).lower() == _PUNCT.sub("", uo.text).lower():
                st.matched += 1
            else:
                st.changed += 1
                if len(st.examples) < 8:
                    st.examples.append(f"{_PUNCT.sub('', ua.text)}→{_PUNCT.sub('', uo.text)}")
            if pending:
                _place(pending, out, u, lang)
                pending = []
            out.append(u)
        elif a is not None:
            ua = asr[a]
            if a in left_out:
                st.dropped += 1
                continue
            u = _U(ua.text, ua.start, ua.end, ua.seg, joins.get(a, -1), ua.speaker)
            if pending:
                _place(pending, out, u, lang)
                pending = []
            out.append(u)
        else:
            uo = ocr[o]
            st.added += 1
            pending.append(_U(uo.text, uo.start, uo.end, -1, uo.ev, None))
    if pending:
        _place(pending, out, None, lang)
    # a subtitle nobody was heard saying keeps its on-screen time
    for ei, e in enumerate(events):
        if not ev_spoken.get(ei):
            for u in out:
                if u.ev == ei and u.seg < 0:
                    u.seg = -2 - ei
    st.used = True
    _pull_together(out, events)
    segs = _rebuild(out, word_cls, seg_cls)
    if lang == "zh":
        segs = _drop_lone_particles(segs)
    return segs, st


_NUMERAL = re.compile(r"[\d零〇一二两三四五六七八九十百千万亿点]")


def _astray(events: list[SubEvent], asr: list[_U], ocr: list[_U],
            pairs: list[tuple[int | None, int | None]], inside: set[int],
            lang: str) -> tuple[set[int], dict[int, int]]:
    """Words heard outside the subtitles (by unit number; `inside`: those
    within one) that are no lines of their own: said again by the dub they
    were one senseless word alone in a pause ("small.", 7 s before "Little
    Mimi's food"). Returns those to leave out and those that belong to a
    subtitle's line (unit number -> subtitle number).

    Left out, up to four characters: what sounds like the start of the next
    subtitle or the end of the last one while the recogniser has nothing
    else for those characters — it put the word on the wrong side of a
    pause, too far away to be matched.

    One or two characters: a stammer right beside the subtitle's own word
    (你，你小子), the next subtitle's first word heard once more right behind
    the last one, and the rest of a word the subtitle has the other part of.
    When that part is the subtitle's last (or first) character, said as
    written, the reader has lost the rest over something bright: it completes
    the line (您现在很生 + 气)."""
    size: Counter = Counter(u.ev for u in ocr)
    first: dict[int, int] = {}
    for j, u in enumerate(ocr):
        first.setdefault(u.ev, j)

    def head(ev: int, n: int) -> range:
        return range(first[ev], first[ev] + n) if n <= size[ev] else range(0)

    def tail(ev: int, n: int) -> range:
        return range(first[ev] + size[ev] - n, first[ev] + size[ev]) if n <= size[ev] else range(0)

    def sounds(us: list[_U], at) -> list[str]:
        return [_sound(us[k].text, lang) for k in at]

    out: set[int] = set()
    joins: dict[int, int] = {}
    run: list[tuple[int | None, int | None]] = []
    last: tuple | None = None                  # the matched pair before this run
    for pair in [*pairs, None]:
        if pair is not None and (pair[0] is None or pair[1] is None):
            run.append(pair)
            continue
        lost = {o for _a, o in run if o is not None}
        pieces: list[list[int]] = []
        for a, _o in run:
            if a is None or a in inside:
                continue
            if pieces and a == pieces[-1][-1] + 1 and asr[a].start - asr[a - 1].end <= 0.6:
                pieces[-1].append(a)
            else:
                pieces.append([a])
        for piece in pieces:
            n, p0, p1 = len(piece), asr[piece[0]], asr[piece[-1]]
            if n > 4:
                continue
            mine, why = sounds(asr, piece), ""
            for ev in sorted({ocr[o].ev for o in lost}):
                at = (head(ev, n) if p1.end <= events[ev].start else
                      tail(ev, n) if p0.start >= events[ev].end else range(0))
                if at and lost.issuperset(at) and sounds(ocr, at) == mine:
                    why = f"in the subtitle at {events[ev].start:.1f} s"
                    lost.difference_update(at)
                    break
            ahead = [ocr[o].ev for o in lost if events[ocr[o].ev].start >= p1.end - 0.3]
            ahead += [ocr[pair[1]].ev] if pair else []
            if not why and n <= 2 and ahead and last and p0.start - asr[last[0]].end <= 0.6 \
                    and sounds(ocr, head(min(ahead), n)) == mine:
                why = f"starts the subtitle at {events[min(ahead)].start:.1f} s"
            # beside a word of a subtitle: after the last one, before the next
            for by, edge, gap in ((last, tail, last and p0.start - asr[last[0]].end),
                                  (pair, head, pair and asr[pair[0]].start - p1.end)):
                if why or n > 2 or by is None or gap > 0.6:
                    continue
                ev = ocr[by[1]].ev
                part = asr[by[0]].word == (p0 if by is last else p1).word >= 0
                if by[1] in edge(ev, n) and sounds(ocr, edge(ev, n)) == mine or by is last \
                        and _norm(events[ev].text).endswith(_norm("".join(
                            asr[a].text for a in piece))):       # "23" and a 3 after it
                    why = "a stammer"
                elif part and all(_NUMERAL.match(asr[a].text) for a in piece) \
                        and re.search(r"\d", events[ev].text):
                    why = "a number the subtitle writes in digits"
                elif part and (sounds(asr, by[:1]) != sounds(ocr, by[1:])
                               or all(_PUNCT.sub("", asr[a].text) in _LONE for a in piece)):
                    why = "part of a word the subtitle has in its own way"
                elif part and [by[1]] == list(edge(ev, 1)):
                    rest = [a for a, _o in run if a is not None
                            and asr[a].word == asr[by[0]].word]
                    joins.update(dict.fromkeys(rest, ev))
                    log.info("subtitle at %.1f s completed with what was heard: %r + %r",
                             events[ev].start, events[ev].text,
                             "".join(asr[a].text for a in rest))
                    break
            if why:
                out.update(piece)
                log.info("heard outside the subtitles at %.1f s: %r, %s: no line of its own",
                         p0.start, "".join(asr[a].text for a in piece), why)
        run, last = [], pair
    return out, joins


def _pull_together(units: list[_U], events: list[SubEvent]) -> None:
    """The first characters of a subtitle heard before it was shown, and then
    a pause: the recogniser put them on the wrong side of the pause, near
    enough to be matched (各 | 2.5 s | 位乡亲). They go to the rest, or the line
    would start too early; the same with its last ones after it is gone."""
    i = 0
    while i < len(units):
        j = i + 1
        while j < len(units) and units[j].ev == units[i].ev:
            j += 1
        if units[i].ev >= 0:
            line, e = units[i:j], events[units[i].ev]
            for k in range(1, len(line)):
                gap = line[k].start - line[k - 1].end
                if gap <= 0.8:
                    continue
                if line[k - 1].end < e.start - 0.3 and line[k].end > e.start - 0.3:
                    for u in line[:k]:
                        u.start, u.end = u.start + gap, u.end + gap
                elif line[k].start > e.end + 0.3 and line[k - 1].start < e.end + 0.3:
                    for u in line[k:]:
                        u.start, u.end = u.start - gap, u.end - gap
        i = j


def _read_again(events: list[SubEvent], ei: int, nj: int, lang: str) -> bool:
    """Subtitle ei is its neighbour nj (at most 0.3 s away) read again: 下注
    then 下註, or half of it while it fades in or lies over something bright."""
    if not 0 <= nj < len(events):
        return False
    e, o = events[ei], events[nj]
    if max(o.start, e.start) - min(o.end, e.end) > 0.3:
        return False
    part, whole = ([_sound(u, lang) for u in _units(_ocr_text(x.text, lang)[0])] for x in (e, o))
    n = len(part)
    return 0 < n <= len(whole) and any(whole[k:k + n] == part for k in range(len(whole) - n + 1))


def _unsaid_parts(events: list[SubEvent], asr: list[_U], ocr: list[_U],
                  pairs: list[tuple[int | None, int | None]], lang: str) -> set[int]:
    """The parts of the video with text at another height or size
    (SubEvent.part) that is not what is said there — a page, a chat on a
    phone. Measured as the whole video is, and the other way round too: of a
    chat that is read out only the messages at one height were read, and as
    subtitles they would take the place of the other ones."""
    from bisect import bisect_right
    shown = sorted((e.start, e.end, e.part) for e in events if e.part)
    if not shown:
        return set()
    units: Counter = Counter(events[u.ev].part for u in ocr)
    said: Counter = Counter(events[ocr[o].ev].part for a, o in pairs if a is not None
                            and o is not None and _sub_cost(asr[a].text, ocr[o].text, lang) <= 0.15)
    heard: Counter = Counter()
    starts = [s for s, _e, _k in shown]
    for u in asr:
        t = (u.start + u.end) / 2
        k = bisect_right(starts, t) - 1
        if k >= 0 and t <= shown[k][1]:
            heard[shown[k][2]] += 1
    return {k for k in units if k and said[k] < 0.45 * max(units[k], heard[k])}


def _captions(events: list[SubEvent], asr: list[_U], ocr: list[_U],
              pairs: list[tuple[int | None, int | None]], lang: str) -> set[int]:
    """The subtitles (by number) nobody says: lettering unlike the dialogue's
    — or a text of 16 characters or more shown too short to be said, over 20
    a second: a contract, a pop-up — and words that were not heard, less than
    0.4 of them, a homophone counting nearly whole and a near-homophone a
    third. Neither sign is enough alone: a child's or a shouted line is often
    not heard, a storyteller's words may stand elsewhere, and a line of
    dialogue may be read in one frame only. A subtitle that pops up enlarged
    is often read twice, the first time only half of it (传上, 传上去); that
    half is no caption."""
    units: Counter = Counter(u.ev for u in ocr)
    odd = {ei for ei, e in enumerate(events) if e.odd or
           units[ei] >= 16 and units[ei] > 20.0 * max(0.2, e.end - e.start)}
    if not odd:
        return set()
    said: Counter = Counter()
    for a, o in pairs:
        if a is not None and o is not None and ocr[o].ev in odd:
            said[ocr[o].ev] += max(0.0, 1.0 - _sub_cost(asr[a].text, ocr[o].text, lang) / 0.85)
    caps = {ei for ei in odd if units.get(ei) and said[ei] < 0.4 * units[ei]}
    return {ei for ei in caps if not any(nj not in caps and _read_again(events, ei, nj, lang)
                                         for nj in (ei - 1, ei + 1))}


# sentence-final particles that are never a line by themselves
_LONE = set("了吗呢吧嘛呗咯嘞啦")


def _drop_lone_particles(segs: list) -> list:
    """Recognised words outside the subtitles that are only a particle,
    next to a subtitle (≤ 0.5 s): that subtitle's sentence end heard again
    (傻了吧 heard as 傻了罢了 left a line "了")."""
    subs = [s for s in segs if getattr(s, "subtitle", False)]
    out = []
    for s in segs:
        core = _PUNCT.sub("", str(s.text))
        if (not getattr(s, "subtitle", False) and core and all(c in _LONE for c in core)
                and any(max(t.start - s.end, s.start - t.end) <= 0.5 for t in subs)):
            log.info("lone particle %r at %.1f s next to a subtitle: left out", s.text, s.start)
            continue
        out.append(s)
    return out


def _event_at(events: list[SubEvent], t: float) -> int | None:
    for k, e in enumerate(events):
        if e.start - 0.15 <= t <= e.end + 0.15:
            return k
    return None


_CHAR_S = 0.18      # s a character the recogniser missed is given, when there is room


_JOIN = {"zh": "，", "ja": "、"}
_ENDS_PUNCT = re.compile(r"[\s\W_]$", flags=re.UNICODE)


def _place(pending: list[_U], out: list[_U], nxt: _U | None, lang: str = "") -> None:
    """Give subtitle characters the recogniser missed a time. Those of the
    subtitle just said go right after it (into the pause when there is one,
    else sharing that character's time); those of the subtitle about to be
    said go right before it. A subtitle the recogniser missed altogether
    keeps its on-screen time; a short one (≤ 4 characters) with no time of
    its own there joins the words its on-screen time overlaps most ("呵",
    sorted by time alone, had landed between 当 and 然; "肖少" + "何必这么大的
    火气": one line, "肖少，何必这么大的火气")."""
    groups: list[list[_U]] = []
    for u in pending:
        if groups and groups[-1][0].ev == u.ev:
            groups[-1].append(u)
        else:
            groups.append([u])
    for g in groups:
        prev = out[-1] if out else None
        k = len(g)
        if prev is not None and prev.ev == g[0].ev and prev.seg >= 0:
            room_end = nxt.start if nxt is not None else prev.end + k * _CHAR_S
            if room_end - prev.end >= k * _CHAR_S * 0.6:
                t0 = prev.end
                dur = min(_CHAR_S, (room_end - prev.end) / k)
            else:                               # share the last character's time
                dur = (prev.end - prev.start) / (k + 1)
                t0 = prev.start + dur
                prev.end = t0
            for n_, u in enumerate(g):
                u.start, u.end = t0 + n_ * dur, t0 + (n_ + 1) * dur
                u.seg, u.speaker = prev.seg, prev.speaker
        elif nxt is not None and nxt.ev == g[0].ev and nxt.seg >= 0:
            room_start = prev.end if prev is not None else nxt.start - k * _CHAR_S
            if nxt.start - room_start >= k * _CHAR_S * 0.6:
                dur = min(_CHAR_S, (nxt.start - room_start) / k)
                t0 = nxt.start - k * dur
            else:                               # share the next character's time
                dur = (nxt.end - nxt.start) / (k + 1)
                t0 = nxt.start
                nxt.start = t0 + k * dur
            for n_, u in enumerate(g):
                u.start, u.end = t0 + n_ * dur, t0 + (n_ + 1) * dur
                u.seg, u.speaker = nxt.seg, nxt.speaker
        else:
            os_, oe_ = g[0].start, g[-1].end            # its on-screen time
            # the words heard around it (unless reading order put them on
            # the other side of it in time)
            lo = prev.end if prev is not None and prev.start < oe_ else 0.0
            hi = nxt.start if nxt is not None and nxt.end > os_ else float("inf")

            def overlap(v: _U | None) -> float:
                return -1.0 if v is None else min(oe_, v.end) - max(os_, v.start)

            joint = _JOIN.get(lang, " ")
            # with room of its own it keeps its on-screen time (a little
            # overlap is harmless: a subtitle's characters stay together)
            free = min(oe_, hi) - max(os_, lo)
            if free < k * _CHAR_S * 0.6 and k <= 4 and max(overlap(prev), overlap(nxt)) > 0:
                # a short one (a name, "呵") said over the words next to it
                if nxt is not None and overlap(nxt) >= overlap(prev):
                    # said with the next words: shares their first character's time
                    t0 = max(lo, nxt.start - k * _CHAR_S)
                    dur = max(0.01, (nxt.end - t0) / (k + 1))
                    for n_, u in enumerate(g):
                        u.start, u.end = t0 + n_ * dur, t0 + (n_ + 1) * dur
                        u.ev, u.seg, u.speaker = nxt.ev, nxt.seg, nxt.speaker
                    nxt.start = t0 + k * dur
                    if not _ENDS_PUNCT.search(g[-1].text):
                        g[-1].text += joint
                elif prev is not None:
                    # said with the words before: shares their last character's time
                    t1 = min(hi, prev.end + k * _CHAR_S)
                    dur = max(0.01, (t1 - prev.start) / (k + 1))
                    prev.end = prev.start + dur
                    for n_, u in enumerate(g):
                        u.start, u.end = prev.end + n_ * dur, prev.end + (n_ + 1) * dur
                        u.ev, u.seg, u.speaker = prev.ev, prev.seg, prev.speaker
                    if not _ENDS_PUNCT.search(prev.text):
                        prev.text += joint
        out.extend(g)


def _rebuild(units: list[_U], word_cls: Any, seg_cls: Any) -> list:
    """Units (in reading order) → segments: one segment per subtitle — a
    drama's subtitle is one speaker's words (the recogniser cut "阿姨" |
    "坐我这" apart and the halves went to two people), its characters kept
    together in their order and marked `subtitle` — and, outside subtitles,
    the recogniser's own segments. Segments are in time order."""
    groups: list[list[_U]] = []
    by_ev: dict[int, list[_U]] = {}
    for u in units:
        if not u.text:
            continue
        if u.ev >= 0:
            if u.ev not in by_ev:
                by_ev[u.ev] = []
                groups.append(by_ev[u.ev])
            by_ev[u.ev].append(u)
        elif groups and groups[-1][0].ev < 0 and groups[-1][-1].seg == u.seg:
            groups[-1].append(u)
        else:
            groups.append([u])
    groups.sort(key=lambda g: (min(u.start for u in g), max(u.end for u in g)))
    segs = []
    for g in groups:
        words = [word_cls(start=round(u.start, 3), end=round(max(u.end, u.start + 0.01), 3),
                          text=u.text, speaker=u.speaker) for u in g]
        spk = next((u.speaker for u in g if u.speaker), None)
        segs.append(seg_cls(start=min(w.start for w in words), end=max(w.end for w in words),
                            text="".join(u.text for u in g), words=words, speaker=spk,
                            subtitle=g[0].ev >= 0))
    return segs
