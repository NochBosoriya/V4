"""Moving the projects folder to another drive (Settings → Application
settings → Projects folder). A dub keeps its sound files, voices and
translations in its project: a 3 h 40 min drama takes about 7 GB, and the
app data folder is on C: (98 % full on the user's PC, 27 Nov 2026).

Nothing is deleted before every file is copied and its size checked; the
new folder is then the one projects go to (paths.set_projects_dir), and only
after that are the old copies removed. A project opened from its new place
finds its files there (dub_engine.DubProject.load rebases its paths).

No Qt imports.
"""
from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path
from typing import Callable

from app.core.errors import AppError, CancelledError
from app.core.logger import get_logger
from app.core.paths import set_projects_dir

log = get_logger("projects_folder")

ProgressFn = Callable[[float, str], None]
_SPARE = 1024 ** 3          # left free on the new drive besides the projects


def folder_size(path: Path) -> int:
    """Bytes of every file under `path` (0 when it is not there)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _inside(a: Path, b: Path) -> bool:
    """`a` is `b` or a folder inside it."""
    a, b = os.path.normcase(str(a.resolve())), os.path.normcase(str(b.resolve()))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def move_projects(src: Path, dst: Path, progress: ProgressFn | None = None,
                  cancel: threading.Event | None = None) -> int:
    """Move everything in projects folder `src` into `dst` and make `dst`
    the projects folder. Returns the bytes moved."""
    src, dst = Path(src), Path(dst)
    if _inside(dst, src) or _inside(src, dst):
        raise AppError("Choose a folder that is not inside the projects folder (and does "
                       "not contain it).",
                       "សូមជ្រើសថតដែលមិននៅក្នុងថតគម្រោង (ហើយមិនមានថតគម្រោងនៅខាងក្នុង)។")
    dst.mkdir(parents=True, exist_ok=True)
    files = []
    for root, _dirs, names in os.walk(src):
        for n in names:
            p = Path(root) / n
            try:
                files.append((p, p.stat().st_size))
            except OSError:
                pass
    total = sum(sz for _p, sz in files)
    free = shutil.disk_usage(dst).free
    if total + _SPARE > free:
        need, have = (total + _SPARE) / 1024 ** 3, free / 1024 ** 3
        raise AppError(f"Not enough room on that drive: the projects need {need:.1f} GB, "
                       f"it has {have:.1f} GB free.",
                       f"ថាសនោះមិនមានទំហំគ្រប់គ្រាន់ទេ៖ គម្រោងត្រូវការ {need:.1f} GB "
                       f"តែមានទំនេរ {have:.1f} GB។")
    done = 0
    for p, sz in files:
        if cancel is not None and cancel.is_set():
            raise CancelledError("Operation cancelled")
        q = dst / p.relative_to(src)
        if not (q.is_file() and q.stat().st_size == sz):     # a retry: already there
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
        done += sz
        if progress:
            progress(0.95 * done / max(1, total),
                     f"Copying the projects… {done / 1024 ** 3:.1f} of "
                     f"{total / 1024 ** 3:.1f} GB")
    bad = [p for p, sz in files
           if not ((dst / p.relative_to(src)).is_file()
                   and (dst / p.relative_to(src)).stat().st_size == sz)]
    if bad:
        raise AppError(f"{len(bad)} file(s) were not copied whole; nothing was deleted.",
                       f"ឯកសារ {len(bad)} មិនត្រូវបានចម្លងពេញលេញទេ។ គ្មានអ្វីត្រូវបានលុបទេ។")
    set_projects_dir(str(dst))
    log.info("projects folder moved: %s -> %s (%.1f GB)", src, dst, total / 1024 ** 3)
    if progress:
        progress(0.97, "Removing the old copies…")
    left = 0
    for item in list(src.iterdir()):
        try:
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        except OSError as exc:            # e.g. a file still open: the copy is used anyway
            left += 1
            log.warning("old copy not removed: %s (%s)", item, exc)
    if left:
        log.warning("%d old item(s) left in %s (in use); the moved copies are used", left, src)
    if progress:
        progress(1.0, "Projects moved")
    return total


if __name__ == "__main__":
    import json
    import tempfile
    from unittest import mock

    from app.core import paths

    base = Path(tempfile.mkdtemp())
    paths.app_data_dir = lambda: base / "data"          # never the user's own
    (base / "data").mkdir()
    src = paths.projects_dir()
    assert src == base / "data" / "projects", src
    pj = src / "dub" / "drama_ab12" / "project.json"
    pj.parent.mkdir(parents=True)
    (pj.parent / "audio").mkdir()
    (pj.parent / "audio" / "original.wav").write_bytes(b"x" * 5000)
    pj.write_text(json.dumps({"work_dir": str(pj.parent),
                              "audio_wav": str(pj.parent / "audio" / "original.wav")}),
                  encoding="utf-8")
    (src / "ep1.recap.km.json").write_text("{}", encoding="utf-8")
    dst = base / "D" / "RecapStudio projects"
    said = []
    moved = move_projects(src, dst, progress=lambda f, t: said.append(f))
    assert moved > 5000 and said[-1] == 1.0, (moved, said[-3:])
    assert paths.projects_dir() == dst, paths.projects_dir()
    assert (dst / "dub" / "drama_ab12" / "audio" / "original.wav").stat().st_size == 5000
    assert not (src / "dub").exists() and (dst / "ep1.recap.km.json").is_file()
    assert paths.project_file("ep1.recap.km.json") == dst / "ep1.recap.km.json"
    from app.engines.dub_engine import DubProject
    p = DubProject.load(str(dst / "dub" / "drama_ab12" / "project.json"))
    assert p.work_dir == str(dst / "dub" / "drama_ab12") and \
        p.audio_wav == str(dst / "dub" / "drama_ab12" / "audio" / "original.wav"), p.audio_wav
    # only new projects: the old folder's projects are still found
    paths.set_projects_dir(str(base / "E"))
    assert paths.projects_dir() == base / "E"
    assert dst in paths.project_roots(), paths.project_roots()
    assert paths.project_file("ep1.recap.km.json") == dst / "ep1.recap.km.json"
    # a folder inside the projects folder, and a drive without room: refused
    for bad_dst in (base / "E" / "sub",):
        try:
            move_projects(base / "E", bad_dst)
            raise AssertionError("inside: must be refused")
        except AppError as exc:
            assert "not inside" in exc.en
    with mock.patch("shutil.disk_usage", lambda p: mock.Mock(free=10)):
        try:
            move_projects(dst, base / "F")
            raise AssertionError("no room: must be refused")
        except AppError as exc:
            assert "Not enough room" in exc.en and (dst / "dub").is_dir(), exc.en
    print("PASS")
