"""Reusable UI widgets: console dock, video preview, timeline grid,
drag-and-drop area and progress rows.

Only this layer touches PySide6. Engine modules are imported lazily inside
methods so a missing heavy dependency degrades gracefully instead of killing
the UI at import time.
"""
from __future__ import annotations

import os
import threading

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.i18n import pick, tr, tr_text
from app.core.logger import LOG_BUS, get_logger
from app.ui import theme

log = get_logger("ui.widgets")

WARN_BG = "#f8514966"  # translucent red for overlong timeline rows


def scroll_page(page: QWidget) -> QVBoxLayout:
    """Give `page` a frameless body that scrolls up and down, and return the
    body's layout: in a short window the page scrolls instead of squeezing
    its fields until they overlap (Export, Publish at 1100x700)."""
    from PySide6.QtWidgets import QFrame, QScrollArea
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    scroll = QScrollArea(page)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    body = QWidget()
    scroll.setWidget(body)
    outer.addWidget(scroll)
    return QVBoxLayout(body)


class FlowLayout(QLayout):
    """Widgets in a row that wraps onto the next row when there is no room
    (Qt's flow layout example), right-aligned on request. A row of buttons
    then never runs off a narrow panel: in Khmer at a 1100 px window the
    Dub tab's error panel cut off its Continue / Cancel (2026-11-27)."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 8,
                 right: bool = False):
        super().__init__(parent)
        self._items: list = []
        self._space = spacing
        self._right = right
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._place(QRect(0, 0, width, 0), only_measure=True)

    def setGeometry(self, rect) -> None:
        super().setGeometry(rect)
        self._place(rect, only_measure=False)

    def sizeHint(self) -> QSize:
        """One row of everything shown (what it would like)."""
        shown = [it for it in self._items if not it.isEmpty()]
        if not shown:
            return QSize(0, 0)
        w = sum(it.sizeHint().width() for it in shown) + self._space * (len(shown) - 1)
        h = max(it.sizeHint().height() for it in shown)
        return QSize(w, h)

    def minimumSize(self) -> QSize:
        """The widest single widget: everything else can wrap."""
        size = QSize(0, 0)
        for it in self._items:
            if not it.isEmpty():
                size = size.expandedTo(it.minimumSize())
        return size

    def _place(self, rect, only_measure: bool) -> int:
        rows: list[list] = [[]]
        width = 0
        for it in self._items:
            if it.isEmpty():
                continue
            w = it.sizeHint().width()
            if rows[-1] and width + self._space + w > rect.width():
                rows.append([])
                width = 0
            width += (self._space if rows[-1] else 0) + w
            rows[-1].append(it)
        y = rect.y()
        for row in rows:
            if not row:
                continue
            h = max(it.sizeHint().height() for it in row)
            used = sum(it.sizeHint().width() for it in row) + self._space * (len(row) - 1)
            x = rect.x() + (rect.width() - used if self._right else 0)
            if not only_measure:
                for it in row:
                    sh = it.sizeHint()
                    it.setGeometry(QRect(QPoint(x, y), sh))
                    x += sh.width() + self._space
            y += h + self._space
        return max(0, y - rect.y() - self._space)


# ---------------------------------------------------------------------------
# time helpers
# ---------------------------------------------------------------------------

def fmt_mmss(seconds: float) -> str:
    """Format seconds as mm:ss (rounded down)."""
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def fmt_mmss_d(seconds: float) -> str:
    """Format seconds as mm:ss.d (one decimal)."""
    seconds = max(0.0, float(seconds))
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m:02d}:{s:04.1f}"


def parse_mmss_d(text: str) -> float:
    """Parse 'mm:ss', 'mm:ss.d', 'h:mm:ss' or plain seconds into seconds.

    Raises ValueError on garbage.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("empty time")
    parts = text.split(":")
    if len(parts) == 1:
        return max(0.0, float(parts[0].replace(",", ".")))
    total = 0.0
    for p in parts:
        total = total * 60.0 + float(p.strip().replace(",", ".") or 0.0)
    return max(0.0, total)


# ---------------------------------------------------------------------------
# ConsoleDock
# ---------------------------------------------------------------------------

class ConsoleDock(QDockWidget):
    """Bottom dock showing LOG_BUS lines. LOG_BUS publishes from arbitrary
    threads, so lines are bridged through a queued Signal to the UI thread.
    Lines that arrive together (a task's progress, a burst of AI notes) are
    added in one go: one by one, each was laid out and scrolled to on its
    own (3,000 lines: 0.88 s of a frozen window)."""

    _line_received = Signal(str)
    _flush_due = Signal()

    MAX_BLOCKS = 5000

    def __init__(self, parent: QWidget | None = None):
        super().__init__(tr("console.title", "Console"), parent)
        self.setObjectName("ConsoleDock")
        self.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea
            | Qt.DockWidgetArea.TopDockWidgetArea
        )

        body = QWidget(self)
        # the log, with Clear and Auto-scroll in a column beside it: as a row
        # above it they took 34 px of a small laptop's height (30 Nov)
        lay = QHBoxLayout(body)
        lay.setContentsMargins(4, 2, 4, 4)
        lay.setSpacing(6)

        bar = QVBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(4)
        self._clear_btn = QPushButton(tr("console.clear", "Clear"), body)
        self._clear_btn.setMaximumWidth(90)
        self._autoscroll = QCheckBox(tr("console.autoscroll", "Auto-scroll"), body)
        self._autoscroll.setChecked(True)
        bar.addWidget(self._clear_btn)
        bar.addWidget(self._autoscroll)
        bar.addStretch(1)

        self._text = QPlainTextEdit(body)
        self._text.setReadOnly(True)
        self._text.setMaximumBlockCount(self.MAX_BLOCKS)
        self._text.setMinimumHeight(40)     # the dock can start small (MainWindow)
        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(9)
        self._text.setFont(font)
        self._text.setStyleSheet(
            "QPlainTextEdit { background-color: #0d1117; color: #e6edf3;"
            " border: 1px solid #30363d; border-radius: 6px; }"
        )
        lay.addWidget(self._text, 1)
        lay.addLayout(bar)
        self.setWidget(body)

        self._clear_btn.clicked.connect(self._text.clear)
        # Queued connection: publisher may be any thread.
        self._line_received.connect(self._append_line,
                                    Qt.ConnectionType.QueuedConnection)
        self._pending: list[str] = []
        self._pending_lock = threading.Lock()
        self._flush_due.connect(self._flush, Qt.ConnectionType.QueuedConnection)
        LOG_BUS.subscribe(self._on_bus_line)
        earlier = LOG_BUS.tail(500)
        if earlier:
            self._text.appendPlainText("\n".join(earlier))
        self.destroyed.connect(lambda *_: LOG_BUS.unsubscribe(self._on_bus_line))

    # called from arbitrary threads: kept until the UI thread's next turn,
    # then every line that came meanwhile is added at once
    def _on_bus_line(self, line: str) -> None:
        with self._pending_lock:
            first = not self._pending
            self._pending.append(line)
        if first:
            self._flush_due.emit()

    @Slot()
    def _flush(self) -> None:
        with self._pending_lock:
            lines, self._pending = self._pending, []
        if lines:
            self._append_line("\n".join(lines[-self.MAX_BLOCKS:]))

    @Slot(str)
    def _append_line(self, line: str) -> None:
        self._text.appendPlainText(line)
        if self._autoscroll.isChecked():
            sb = self._text.verticalScrollBar()
            sb.setValue(sb.maximum())

    # No closeEvent unsubscribe: the dock's X only hides it (Ctrl+` shows it
    # again), so it must keep receiving lines; `destroyed` unsubscribes.


# ---------------------------------------------------------------------------
# VideoPreview
# ---------------------------------------------------------------------------

class VideoPreview(QWidget):
    """Small embedded media player: video widget, play/pause, seek slider,
    duration label (mm:ss / mm:ss)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        from PySide6.QtMultimediaWidgets import QVideoWidget

        self._player = QMediaPlayer(self)
        self._audio = QAudioOutput(self)
        self._audio.setVolume(0.8)
        self._player.setAudioOutput(self._audio)

        self._video = QVideoWidget(self)
        self._video.setMinimumHeight(180)
        self._player.setVideoOutput(self._video)

        self._play_btn = QPushButton(tr("preview.play", "Play"), self)
        self._play_btn.setMaximumWidth(80)
        self._play_btn.setEnabled(False)

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setRange(0, 0)
        self._slider.setEnabled(False)

        self._time_lbl = QLabel("00:00 / 00:00", self)
        self._time_lbl.setMinimumWidth(96)
        self._time_lbl.setAlignment(Qt.AlignmentFlag.AlignRight
                                    | Qt.AlignmentFlag.AlignVCenter)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self._video, 1)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._play_btn)
        row.addWidget(self._slider, 1)
        row.addWidget(self._time_lbl)
        lay.addLayout(row)

        self._play_btn.clicked.connect(self.toggle_play)
        self._slider.sliderMoved.connect(self._player.setPosition)
        self._player.positionChanged.connect(self._on_position)
        self._player.durationChanged.connect(self._on_duration)
        self._player.playbackStateChanged.connect(self._on_state)
        self._player.errorOccurred.connect(self._on_error)

    # ------------------------------------------------------------------
    def open(self, path: str) -> None:
        """Load a media file and show its first frame."""
        if not path:
            return
        if not os.path.exists(path):
            log.warning("preview: file not found: %s", path)
            QMessageBox.warning(
                self, tr("preview.title", "Preview"),
                tr("preview.not_found", "File not found:") + f"\n{path}")
            return
        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(path))
        self._play_btn.setEnabled(True)
        self._slider.setEnabled(True)
        self._player.pause()  # decode first frame

    def toggle_play(self) -> None:
        from PySide6.QtMultimedia import QMediaPlayer
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self._player.play()

    def stop(self) -> None:
        self._player.stop()

    def current_path(self) -> str:
        return self._player.source().toLocalFile()

    def seek(self, seconds: float, play: bool = False) -> None:
        """Jump to `seconds`; optionally start playback."""
        self._player.setPosition(max(0, int(float(seconds) * 1000)))
        if play:
            self._player.play()

    # ------------------------------------------------------------------
    def _on_state(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self._play_btn.setText(tr("preview.pause", "Pause") if playing
                               else tr("preview.play", "Play"))

    def _on_position(self, pos_ms: int) -> None:
        if not self._slider.isSliderDown():
            self._slider.setValue(pos_ms)
        self._update_time(pos_ms, self._player.duration())

    def _on_duration(self, dur_ms: int) -> None:
        self._slider.setRange(0, max(0, dur_ms))
        self._update_time(self._player.position(), dur_ms)

    def _update_time(self, pos_ms: int, dur_ms: int) -> None:
        self._time_lbl.setText(
            f"{fmt_mmss(pos_ms / 1000.0)} / {fmt_mmss(max(0, dur_ms) / 1000.0)}")

    def _on_error(self, _error, error_string: str) -> None:
        if error_string:
            log.error("media player error: %s", error_string)
            LOG_BUS.publish(f"[preview] {error_string}")


# ---------------------------------------------------------------------------
# TimelineGrid
# ---------------------------------------------------------------------------

class TimelineGrid(QTableWidget):
    """Editable table of recap TimelineRows.

    Columns: Start | End | Title | Narration | Visual Plan | On-screen text.
    Start/End render as mm:ss.d and stay editable. After any edit the speech
    timing is re-checked via recap_engine.check_row_timing and overlong rows
    get a translucent red background + tooltip.
    """

    rowsChanged = Signal()

    COL_START, COL_END, COL_TITLE, COL_NARR, COL_VISUAL, COL_ONSCREEN = range(6)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(0, 6, parent)
        self.setHorizontalHeaderLabels([
            tr("timeline.start", "Start"),
            tr("timeline.end", "End"),
            tr("timeline.title", "Title"),
            tr("timeline.narration", "Narration"),
            tr("timeline.visual_plan", "Visual Plan"),
            tr("timeline.onscreen", "On-screen text"),
        ])
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        self.setWordWrap(True)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(self.COL_NARR, QHeaderView.ResizeMode.Stretch)
        self.setColumnWidth(self.COL_START, 80)
        self.setColumnWidth(self.COL_END, 80)
        self.setColumnWidth(self.COL_TITLE, 160)
        self.setColumnWidth(self.COL_VISUAL, 200)
        self.setColumnWidth(self.COL_ONSCREEN, 160)
        self.verticalHeader().setDefaultSectionSize(28)

        self._loading = False
        self.itemChanged.connect(self._on_item_changed)

    # ------------------------------------------------------------------
    def set_rows(self, rows: list) -> None:
        """Populate from list[app.engines.recap_engine.TimelineRow]."""
        self._loading = True
        try:
            self.setRowCount(0)
            self.setRowCount(len(rows))
            for i, row in enumerate(rows):
                self._set_cell(i, self.COL_START, fmt_mmss_d(getattr(row, "start", 0.0)))
                self._set_cell(i, self.COL_END, fmt_mmss_d(getattr(row, "end", 0.0)))
                self._set_cell(i, self.COL_TITLE, getattr(row, "title", ""))
                self._set_cell(i, self.COL_NARR, getattr(row, "narration", ""))
                self._set_cell(i, self.COL_VISUAL, getattr(row, "visual_plan", ""))
                self._set_cell(i, self.COL_ONSCREEN, getattr(row, "onscreen_text", ""))
            for i in range(self.rowCount()):
                self._recheck_row(i)
        finally:
            self._loading = False
        self.rowsChanged.emit()

    def _set_cell(self, row: int, col: int, text: str) -> None:
        item = QTableWidgetItem(str(text))
        self.setItem(row, col, item)

    def rows(self) -> list:
        """Convert the table contents back to list[TimelineRow]."""
        from app.engines.recap_engine import TimelineRow
        out: list = []
        for i in range(self.rowCount()):
            out.append(TimelineRow(
                start=self._cell_seconds(i, self.COL_START),
                end=self._cell_seconds(i, self.COL_END),
                title=self._cell_text(i, self.COL_TITLE),
                narration=self._cell_text(i, self.COL_NARR),
                visual_plan=self._cell_text(i, self.COL_VISUAL),
                onscreen_text=self._cell_text(i, self.COL_ONSCREEN),
            ))
        return out

    def _cell_text(self, row: int, col: int) -> str:
        item = self.item(row, col)
        return item.text() if item is not None else ""

    def _cell_seconds(self, row: int, col: int) -> float:
        try:
            return parse_mmss_d(self._cell_text(row, col))
        except (ValueError, TypeError):
            return 0.0

    # ------------------------------------------------------------------
    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        row = item.row()
        col = item.column()
        if col in (self.COL_START, self.COL_END):
            # normalize the time text back to mm:ss.d
            try:
                secs = parse_mmss_d(item.text())
            except (ValueError, TypeError):
                secs = 0.0
            self._loading = True
            try:
                item.setText(fmt_mmss_d(secs))
            finally:
                self._loading = False
        self._recheck_row(row)
        self.rowsChanged.emit()

    def _recheck_row(self, row: int) -> None:
        """Recompute speech timing for a row; paint warning bg if overlong."""
        fits, needed = True, 0.0
        try:
            from app.core.i18n import get_language
            from app.engines.recap_engine import TimelineRow, check_row_timing
            tl_row = TimelineRow(
                start=self._cell_seconds(row, self.COL_START),
                end=self._cell_seconds(row, self.COL_END),
                title=self._cell_text(row, self.COL_TITLE),
                narration=self._cell_text(row, self.COL_NARR),
                visual_plan=self._cell_text(row, self.COL_VISUAL),
                onscreen_text=self._cell_text(row, self.COL_ONSCREEN),
            )
            fits, needed = check_row_timing(tl_row, get_language())
        except Exception as e:  # engine not built / import issue: no warning paint
            log.debug("timing check unavailable: %r", e)
            return

        slot = max(0.0, self._cell_seconds(row, self.COL_END)
                   - self._cell_seconds(row, self.COL_START))
        warn = not fits
        brush = QBrush(theme.rgba(WARN_BG)) if warn else QBrush(Qt.BrushStyle.NoBrush)
        tip = ""
        if warn:
            tip = (tr("timeline.overlong",
                      "Narration too long: needs {needed}s, slot is {slot}s")
                   .replace("{needed}", f"{needed:.1f}")
                   .replace("{slot}", f"{slot:.1f}"))
        self._loading = True
        try:
            for col in range(self.columnCount()):
                item = self.item(row, col)
                if item is None:
                    item = QTableWidgetItem("")
                    self.setItem(row, col, item)
                item.setBackground(brush)
                item.setToolTip(tip)
        finally:
            self._loading = False


# ---------------------------------------------------------------------------
# DropArea
# ---------------------------------------------------------------------------

class DropArea(QWidget):
    """Widget that accepts file drops filtered by extension.

    Use directly, subclass, or embed. Emits filesDropped(list[str]).
    ``extensions`` like [".mp4", ".mkv"]; empty list accepts any file.
    """

    filesDropped = Signal(list)

    def __init__(self, extensions: list[str] | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.extensions = [e.lower() if e.startswith(".") else "." + e.lower()
                           for e in (extensions or [])]
        self.setAcceptDrops(True)

    def set_extensions(self, extensions: list[str]) -> None:
        self.extensions = [e.lower() if e.startswith(".") else "." + e.lower()
                           for e in (extensions or [])]

    def _accepted_paths(self, mime) -> list[str]:
        if not mime.hasUrls():
            return []
        paths: list[str] = []
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            p = url.toLocalFile()
            if not p:
                continue
            if os.path.isdir(p):
                paths.append(p)
                continue
            if not self.extensions or os.path.splitext(p)[1].lower() in self.extensions:
                paths.append(p)
        return paths

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._accepted_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if self._accepted_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = self._accepted_paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.filesDropped.emit(paths)
        else:
            event.ignore()


# ---------------------------------------------------------------------------
# ProgressRow
# ---------------------------------------------------------------------------

class ProgressRow(QWidget):
    """A single running task: label + progress bar + cancel button.

    Call set_worker(FnWorker) BEFORE starting it (or right after); the row
    auto-connects to progress/finished_ok/failed/cancelled, hides itself when
    done and pops a QMessageBox (in the UI language) on failure.
    """

    done = Signal()

    def __init__(self, label: str = "", parent: QWidget | None = None,
                 hide_on_done: bool = True):
        super().__init__(parent)
        self._hide_on_done = hide_on_done
        self._worker = None

        self._label = QLabel(label, self)
        self._label.setMinimumWidth(120)
        self._bar = QProgressBar(self)
        self._bar.setRange(0, 1000)
        self._bar.setValue(0)
        self._bar.setTextVisible(True)
        self._status = QLabel("", self)
        self._status.setStyleSheet("color: #8b949e;")
        self._cancel_btn = QPushButton(tr("common.cancel", "Cancel"), self)
        self._cancel_btn.setMaximumWidth(90)
        self._cancel_btn.setEnabled(False)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(8)
        lay.addWidget(self._label)
        lay.addWidget(self._bar, 2)
        lay.addWidget(self._status, 1)
        lay.addWidget(self._cancel_btn)

        self._cancel_btn.clicked.connect(self._on_cancel_clicked)

    # ------------------------------------------------------------------
    def set_label(self, text: str) -> None:
        self._label.setText(text)

    def set_worker(self, worker) -> None:
        """Wire an FnWorker's signals to this row."""
        self._worker = worker
        self._cancel_btn.setEnabled(True)
        self._bar.setValue(0)
        self._status.setText("")
        self.show()
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_finished_ok)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)

    def worker(self):
        return self._worker

    # ------------------------------------------------------------------
    def _on_cancel_clicked(self) -> None:
        if self._worker is not None:
            self._cancel_btn.setEnabled(False)
            self._status.setText(tr("common.cancelling", "Cancelling..."))
            try:
                self._worker.cancel()
            except Exception:
                pass

    @Slot(float, str)
    def _on_progress(self, fraction: float, text: str) -> None:
        self._bar.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
        if text:
            self._status.setText(tr_text(text))   # engine messages in the UI language

    @Slot(object)
    def _on_finished_ok(self, _result) -> None:
        self._bar.setValue(1000)
        self._finish(tr("common.done", "Done"))

    @Slot()
    def _on_cancelled(self) -> None:
        self._finish(tr("common.cancelled", "Cancelled"))

    @Slot(str, str)
    def _on_failed(self, en: str, km: str) -> None:
        self._finish(tr("common.failed", "Failed"))
        text = pick(en, km)              # the UI language only, not both
        QMessageBox.critical(
            self.window() if self.window() is not None else self,
            tr("common.error", "Error"), text)

    def _finish(self, status: str) -> None:
        self._status.setText(status)
        self._cancel_btn.setEnabled(False)
        self._worker = None
        if self._hide_on_done:
            self.hide()
        self.done.emit()


# ---------------------------------------------------------------------------
# fitting small screens (30 Nov)
# ---------------------------------------------------------------------------
class _PopupWidth(QObject):
    """Before a dropdown opens: its list as wide as its longest choice (the
    closed dropdown may be narrower than that, see fit_combos)."""

    def eventFilter(self, obj, event):  # noqa: N802 (Qt override)
        if isinstance(obj, QComboBox) and event.type() in (
                QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress):
            view = obj.view()
            need = view.sizeHintForColumn(0) + 32
            view.setMinimumWidth(max(obj.width(), need))
        return False


_POPUP_WIDTH = None


def fit_combos(root: QWidget, max_px: int = 240, chars: int = 16) -> int:
    """Dropdowns under `root` that would be wider than `max_px` to show their
    longest choice stop sizing themselves to it: in Dubbing settings
    "Balanced: AI review, meaning check of changed lines" and the voice
    choices made one row need 1,356 px, wider than a laptop screen. They keep
    `chars` characters and take the room a layout gives them; the open list
    still shows every choice in full. Returns how many changed."""
    global _POPUP_WIDTH
    if _POPUP_WIDTH is None:
        _POPUP_WIDTH = _PopupWidth()
    n = 0
    for cb in root.findChildren(QComboBox):
        if cb.property("fit_done"):
            continue
        if cb.minimumSizeHint().width() <= max_px and not cb.isEditable():
            continue
        cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(chars)
        cb.installEventFilter(_POPUP_WIDTH)
        cb.setProperty("fit_done", True)
        n += 1
    return n


def fit_page(root: QWidget) -> None:
    """A tab page made to fit small screens: long dropdowns stop widening it
    (fit_combos), and a form whose field has no room puts its label above the
    field instead of beside it (wide windows look as before)."""
    fit_combos(root)
    for form in root.findChildren(QFormLayout):
        if form.rowWrapPolicy() == QFormLayout.RowWrapPolicy.DontWrapRows:
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)


class ReflowGrid(QObject):
    """Label + field pairs in a QGridLayout that re-flow on a narrow window:
    4 pairs a row, then 3, 2, 1 (Dubbing settings put 4 in a row whatever the
    width). `items`: (label or None, field, pairs it spans). Follows the
    window's width: the grid itself never gets narrower than its own rows
    (a page in a scroll area keeps at least its minimum width), so its own
    width would never ask for fewer pairs."""

    def __init__(self, host: QWidget, grid: QGridLayout, items: list,
                 steps: tuple = ((1250, 4), (940, 3), (800, 2))):
        super().__init__(host)
        self._host, self._grid, self._items, self._steps = host, grid, items, steps
        self._cols = 0
        self._window: QWidget | None = None
        host.installEventFilter(self)
        self.place(self._pairs_for(1400))

    def _pairs_for(self, width: int) -> int:
        for min_w, pairs in self._steps:
            if width >= min_w:
                return pairs
        return 1

    def _width(self) -> int:
        win = self._host.window()
        if win is not self._window and win is not self._host:
            if self._window is not None:
                self._window.removeEventFilter(self)
            self._window = win
            win.installEventFilter(self)
        return win.width() if win is not self._host else self._host.width()

    def eventFilter(self, obj, event):  # noqa: N802 (Qt override)
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show) and (
                obj is self._host or obj is self._window):
            pairs = self._pairs_for(self._width())
            if pairs != self._cols:
                self.place(pairs)
        return False

    def place(self, pairs: int) -> None:
        g = self._grid
        for label, field, _span in self._items:
            for w in (label, field):
                if w is not None:
                    g.removeWidget(w)
        for c in range(g.columnCount()):
            g.setColumnStretch(c, 0)
        row = slot = 0
        for label, field, span in self._items:
            span = max(1, min(span, pairs))
            if slot + span > pairs:
                row, slot = row + 1, 0
            col = slot * 2
            if label is not None:
                g.addWidget(label, row, col)
                g.addWidget(field, row, col + 1, 1, span * 2 - 1)
            else:
                g.addWidget(field, row, col, 1, span * 2)
            slot += span
            if slot >= pairs:
                row, slot = row + 1, 0
        for p in range(pairs):
            g.setColumnStretch(p * 2 + 1, 1)
        self._cols = pairs


# ---------------------------------------------------------------------------
# the mouse wheel never changes a choice (20 Dec 2026)
# ---------------------------------------------------------------------------
class _NoWheelChange(QObject):
    """Rolling the mouse wheel over a choice list (QComboBox), a number
    box (spin box, time box) or a slider (24 Dec: opacity, size, the place in
    a video) while scrolling a page changed it without the user meaning to
    (Settings → Routing, the dubbing settings…). Now the wheel scrolls the
    page under it; a choice changes only when the user opens its list and
    picks, types, drags, uses its arrows or the keyboard. Scroll bars are
    no sliders: they still turn with the wheel."""

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt override)
        t = ev.type()
        if t == QEvent.Type.Wheel:
            if isinstance(obj, _NO_WHEEL):
                ev.ignore()          # not taken: Qt hands it on to the page
                return True
        elif t == QEvent.Type.Polish:
            # the wheel also gave these boxes the keyboard focus (WheelFocus)
            # as it rolled past: only a click or Tab does now
            if isinstance(obj, _NO_WHEEL) and \
                    obj.focusPolicy() == Qt.FocusPolicy.WheelFocus:
                obj.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        return False


def _no_wheel_types():
    from PySide6.QtWidgets import QAbstractSpinBox, QComboBox
    return (QComboBox, QAbstractSpinBox, QSlider)


_NO_WHEEL = _no_wheel_types()


def install_no_wheel_change(app) -> QObject:
    """Once, at start-up: for every choice list, number box and slider of
    the app, dialogs included."""
    f = getattr(app, "_rs_no_wheel", None)
    if f is None:
        f = _NoWheelChange(app)
        app.installEventFilter(f)
        app._rs_no_wheel = f
    return f
