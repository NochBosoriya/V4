"""Application error types with bilingual (English/Khmer) messages."""
from __future__ import annotations


class AppError(Exception):
    """Base error carrying an English and a Khmer message."""

    def __init__(self, en: str, km: str = ""):
        super().__init__(en)
        self.en = en
        self.km = km or en

    def __str__(self) -> str:
        return self.en


class CancelledError(RuntimeError):
    """Raised by long operations when their cancel event is set."""


class EngineNotAvailable(AppError):
    """A required engine/package/model is not installed or not found."""


class ProviderError(AppError):
    """An AI provider call failed."""

    def __init__(self, en: str, km: str = "", provider: str = "",
                 status_code: int | None = None, retryable: bool = False):
        super().__init__(en, km)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


# ---------------------------------------------------------------------------
# a full disk
# ---------------------------------------------------------------------------

_DISK_FULL_MARKS = ("no space left on device", "not enough space on the disk",
                    "disk full", "errno 28", "winerror 112", "error 112")


def is_disk_full(exc: BaseException | str | None) -> bool:
    """True when `exc` (or its text, or an error it came from) says the disk
    is full: errno 28 (ENOSPC), Windows error 112, or ffmpeg's / Python's
    words for it."""
    seen = 0
    while exc is not None and seen < 6:
        seen += 1
        if isinstance(exc, OSError) and (exc.errno == 28
                                         or getattr(exc, "winerror", None) == 112):
            return True
        if getattr(exc, "fail_kind", "") == "disk_full":
            return True
        text = (getattr(exc, "en", "") or str(exc)).lower()
        if any(m in text for m in _DISK_FULL_MARKS):
            return True
        if isinstance(exc, str):
            return False
        exc = exc.__cause__ or exc.__context__
    return False


def _free_gb(folder: str) -> float | None:
    import os
    import shutil
    path = os.path.abspath(folder or ".")
    while path and not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return None


def disk_full_error(folder: str = "") -> AppError:
    """The plain message for a full disk: which drive, how much is free, and
    what to do (free space, or move the projects folder). `.fail_kind` =
    "disk_full": a series run stops there instead of failing every episode
    the same way."""
    import os
    drive = os.path.splitdrive(os.path.abspath(folder))[0] if folder else ""
    free = _free_gb(folder) if folder else None
    where_en = f" on drive {drive}" if drive else ""
    where_km = f" នៅលើថាស {drive}" if drive else ""
    free_en = f" ({free:.1f} GB free)" if free is not None else ""
    free_km = f" (នៅសល់ {free:.1f} GB)" if free is not None else ""
    err = AppError(
        f"The disk is full{where_en}{free_en}: the work could not be saved. Free some space "
        "(for example delete finished dub projects you do not need), or move the projects "
        "folder to a drive with room (Settings → Projects folder → Change…), then press "
        "Continue. Everything finished so far is saved.",
        f"ថាសពេញហើយ{where_km}{free_km}៖ មិនអាចរក្សាទុកការងារបានទេ។ សូមបង្កើនទំហំទំនេរ "
        "(ឧទាហរណ៍ លុបគម្រោងបញ្ចូលសំឡេងដែលរួចហើយ ហើយលែងត្រូវការ) ឬប្ដូរថតគម្រោងទៅថាសដែលមាន"
        "ទំហំទំនេរ (ការកំណត់ → ថតគម្រោង → ប្ដូរ…) រួចចុច «បន្ត»។ ការងារដែលធ្វើរួចត្រូវបានរក្សាទុក។")
    err.fail_kind = "disk_full"
    return err
