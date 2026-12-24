"""Settings tab: providers/keys, routing, usage, TTS extras, app settings,
model manager, and settings export/import. No licensing/activation UI."""
from __future__ import annotations

import os
import shutil
import threading
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.core import i18n
from app.core.config_manager import (
    FEATURES,
    PROVIDER_NAMES,
    PROVIDERS,
    Route,
    key_out_of_credit,
)
from app.core.i18n import get_language, tr, tr_text
from app.core.logger import get_logger
from app.core.paths import models_dir, projects_dir


def de_batches(config) -> int:
    """The "AI batches at once" setting (dub_engine reads the same)."""
    from app.engines.dub_engine import ai_batches_at_once
    return ai_batches_at_once(config)


def de_batches_max() -> int:
    from app.engines.dub_engine import _AI_WORKERS_MAX
    return _AI_WORKERS_MAX

if TYPE_CHECKING:
    from app.ui.context import AppContext

log = get_logger("ui.settings_tab")

_DEFAULT_BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "custom": "",
}
_PROVIDER_TITLES = {"deepseek": "DeepSeek", "openai": "OpenAI", "openrouter": "OpenRouter",
                    "gemini": "Gemini", "anthropic": "Anthropic", "custom": "Custom"}

_FEATURE_LABELS = {
    "translate_draft": ("settings.route.draft", "Draft translation"),
    "translate_polish": ("settings.route.polish", "Polish pass"),
    "recap": ("settings.route.recap", "Recap scripting"),
    "poster": ("settings.route.poster", "Poster title design"),
}

_STATUS_COLORS = {
    "valid": "#3fb950",
    "invalid": "#f85149",
    "cooldown": "#d29922",
    "exhausted": "#8b949e",
    "unknown": "#8b949e",
}


def _mask_key(key: str) -> str:
    key = key or ""
    if len(key) <= 12:
        return key[:4] + "…" if len(key) > 4 else key
    return f"{key[:6]}…{key[-4:]}"


def _err_text(exc_or_en, km: str = "") -> str:
    if isinstance(exc_or_en, Exception):
        en = getattr(exc_or_en, "en", str(exc_or_en))
        km = getattr(exc_or_en, "km", "")
    else:
        en = str(exc_or_en)
    return km if (get_language() == "km" and km) else en


class _DownloadRow(QWidget):
    """One model-manager entry: name, size, installed flag, download w/ progress."""

    def __init__(self, tab: "SettingsTab", model_id: str, label: str,
                 size_mb: float | None, installed: bool):
        super().__init__()
        self._tab = tab
        self._id = model_id
        self._label = label
        self._size_mb = size_mb
        self._installed = False
        self._worker = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        size_txt = f"{size_mb:.0f} MB" if size_mb else "?"
        self.name_lbl = QLabel(f"{label}  ({size_txt})", self)
        lay.addWidget(self.name_lbl, 2)
        self.state_lbl = QLabel("", self)
        lay.addWidget(self.state_lbl, 1)
        self.bar = QProgressBar(self)
        self.bar.setRange(0, 1000)
        self.bar.setVisible(False)
        lay.addWidget(self.bar, 2)
        self.btn = QPushButton("", self)
        self.btn.clicked.connect(self._download)
        lay.addWidget(self.btn)
        self.btn_cancel = QToolButton(self)
        self.btn_cancel.setText("X")
        self.btn_cancel.setToolTip(tr("settings.cancel", "Cancel"))
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel)
        lay.addWidget(self.btn_cancel)
        self.set_installed(installed)

    def set_installed(self, installed: bool) -> None:
        self._installed = bool(installed)
        if installed:
            self.state_lbl.setText(tr("settings.model.installed", "Installed"))
            self.state_lbl.setStyleSheet("color: #3fb950;")
            self.btn.setText(tr("settings.model.redownload", "Re-download"))
        else:
            self.state_lbl.setText(tr("settings.model.missing", "Not installed"))
            self.state_lbl.setStyleSheet("color: #d29922;")
            self.btn.setText(tr("settings.model.download", "Download"))

    def _download(self) -> None:
        if self._worker is not None and getattr(self._worker, "isRunning", lambda: False)():
            return
        if self._installed and not self._ask_again():
            return

        model_id = self._id

        def job(progress=None, cancel: threading.Event | None = None):
            from app.core.model_manager import download_model
            download_model(model_id, progress=progress, cancel=cancel)
            return True

        from app.ui.workers import FnWorker
        worker = FnWorker(job)
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        self._worker = worker
        self.bar.setVisible(True)
        self.bar.setValue(0)
        self.btn.setEnabled(False)
        self.btn_cancel.setVisible(True)
        self._tab._start_worker(worker)

    def _ask_again(self) -> bool:
        """The model is here already: one wrong click must not fetch up to
        several GB again (#102)."""
        size = self._size_mb or 0.0
        size_txt = (f"{size / 1024:.1f} GB" if size >= 1024 else f"{size:.0f} MB" if size
                    else tr("settings.model.size_unknown", "size not known"))
        return QMessageBox.question(
            self, tr("settings.model.redownload", "Re-download"),
            tr("settings.model.redownload_ask",
               "{name} is already installed. Download it again ({size})?\n\n"
               "That is only needed when it does not work or its files are damaged.")
            .replace("{name}", self._label).replace("{size}", size_txt),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _cancel(self) -> None:
        if self._worker is not None:
            try:
                self._worker.cancel()
            except Exception as exc:
                log.warning("model download cancel failed: %s", exc)

    def _on_progress(self, fraction: float, text: str) -> None:
        self.bar.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
        if text:
            self.state_lbl.setText(text)
            self.state_lbl.setStyleSheet("")

    def _on_done(self, _result=None) -> None:
        self.bar.setVisible(False)
        self.btn.setEnabled(True)
        self.btn_cancel.setVisible(False)
        self.set_installed(True)

    def _on_failed(self, en: str, km: str) -> None:
        self.bar.setVisible(False)
        self.btn.setEnabled(True)
        self.btn_cancel.setVisible(False)
        self._installed = False              # trying again needs no question
        self.state_lbl.setText(tr("settings.model.failed", "Failed"))
        self.state_lbl.setStyleSheet("color: #f85149;")
        QMessageBox.warning(self, tr("settings.model.download", "Download"),
                            km if (get_language() == "km" and km) else en)


class _KeysEdit(QPlainTextEdit):
    """The keys box; it says when you leave it, so the keys save by
    themselves (#92: no "Save keys" button)."""
    left = Signal()

    def focusOutEvent(self, ev) -> None:  # noqa: N802 - Qt override
        super().focusOutEvent(ev)
        self.left.emit()


class _ProviderCard(QGroupBox):
    """Card for a single AI provider: enable, base URL, keys, live checks."""

    def __init__(self, tab: "SettingsTab", provider: str):
        super().__init__(_PROVIDER_TITLES.get(provider, provider.capitalize()), tab)
        self._tab = tab
        self.provider = provider
        cfg = tab.ctx.config
        lay = QVBoxLayout(self)
        self._outer = lay
        self._margins = lay.contentsMargins()

        top = QHBoxLayout()
        # a provider with no keys folds into this one line (#92)
        self.fold_btn = QToolButton(self)
        self.fold_btn.setAutoRaise(True)
        self.fold_btn.setCheckable(True)
        self.fold_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.fold_btn.setToolTip(tr("settings.keys.fold_tip", "Show or hide this provider"))
        self.fold_btn.toggled.connect(self._set_open)
        top.addWidget(self.fold_btn)
        top.addStretch(0)                   # takes the line only while folded
        self._top = top
        self.chk_enabled = QCheckBox(tr("settings.provider.enabled", "Enabled"), self)
        self.chk_enabled.setChecked(bool(cfg.get(f"provider.{provider}.enabled", True)))
        self.chk_enabled.toggled.connect(
            lambda on: cfg.set(f"provider.{provider}.enabled", bool(on)))
        top.addWidget(self.chk_enabled)
        self.base_lbl = QLabel(tr("settings.provider.base_url", "Base URL"))
        top.addWidget(self.base_lbl)
        self.base_url = QLineEdit(self)
        self.base_url.setText(str(cfg.get(f"provider.{provider}.base_url",
                                          _DEFAULT_BASE_URLS.get(provider, "")) or ""))
        self.base_url.setPlaceholderText(_DEFAULT_BASE_URLS.get(provider, "https://..."))
        self.base_url.editingFinished.connect(
            lambda: cfg.set(f"provider.{provider}.base_url", self.base_url.text().strip()))
        top.addWidget(self.base_url, 1)
        lay.addLayout(top)
        self.body = QWidget(self)
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.body)
        lay = body                          # the rest folds away

        if provider == "custom":
            hint_row = QHBoxLayout()
            hint_row.addWidget(QLabel(tr("settings.provider.model_hint", "Model hint")))
            self.model_hint = QLineEdit(self)
            self.model_hint.setText(str(cfg.get("provider.custom.model_hint", "") or ""))
            self.model_hint.setPlaceholderText("e.g. qwen2.5-72b-instruct")
            self.model_hint.editingFinished.connect(
                lambda: cfg.set("provider.custom.model_hint", self.model_hint.text().strip()))
            hint_row.addWidget(self.model_hint, 1)
            lay.addLayout(hint_row)

        self.keys_edit = _KeysEdit(self)
        self.keys_edit.setPlaceholderText(tr(
            "settings.keys.ph2", "One API key per line — saved when you leave the box"))
        self.keys_edit.setMaximumHeight(84)
        self.keys_edit.left.connect(self.save_if_changed)
        # saved a moment after you stop typing too (closing the window right
        # after a paste keeps the key)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(1500)
        # (adds only: a box emptied for a moment while you paste over it
        # never removes your keys — that waits until you leave the box)
        self._save_timer.timeout.connect(
            lambda: self.save_if_changed(keep_text=True, add_only=True))
        self.keys_edit.textChanged.connect(self._save_timer.start)
        lay.addWidget(self.keys_edit)

        btns = QHBoxLayout()
        b_import = QPushButton(tr("settings.import_keys", "Import Keys (.txt)"), self)
        b_import.clicked.connect(self.import_keys)
        btns.addWidget(b_import)
        self.b_check = QPushButton(tr("settings.check_keys", "Check Keys (Live)"), self)
        self.b_check.clicked.connect(self.check_keys)
        btns.addWidget(self.b_check)
        b_models = QPushButton(tr("settings.fetch_models", "Fetch Models"), self)
        b_models.clicked.connect(self.fetch_models)
        btns.addWidget(b_models)
        btns.addStretch(1)
        self.check_bar = QProgressBar(self)
        self.check_bar.setRange(0, 1000)
        self.check_bar.setVisible(False)
        self.check_bar.setMaximumWidth(180)
        btns.addWidget(self.check_bar)
        lay.addLayout(btns)

        self.keys_table = QTableWidget(0, 4, self)
        self.keys_table.setHorizontalHeaderLabels([
            tr("settings.keys.key", "Key"),
            tr("settings.keys.status", "Status"),
            tr("settings.keys.latency", "Latency"),
            tr("settings.keys.message", "Message"),
        ])
        kh = self.keys_table.horizontalHeader()
        kh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        kh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        kh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        kh.setSectionResizeMode(3, QHeaderView.Stretch)
        self.keys_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.keys_table.verticalHeader().setVisible(False)
        self.keys_table.setMaximumHeight(140)
        lay.addWidget(self.keys_table)

        self.reload_keys()
        self.fold_btn.setChecked(bool(self._saved_lines))
        self._set_open(self.fold_btn.isChecked())

    def _set_open(self, on: bool) -> None:
        self.fold_btn.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.fold_btn.setText("" if on else tr("settings.keys.none",
                                               "No keys yet — click to add some"))
        self.body.setVisible(on)
        for w in (self.chk_enabled, self.base_lbl, self.base_url):
            w.setVisible(on)
        self._top.setStretch(1, 0 if on else 1)
        m = self._margins
        self._outer.setContentsMargins(m.left(), m.top() if on else 0, m.right(),
                                       m.bottom() if on else 0)

    # -- keys ------------------------------------------------------------
    def _current_keys(self) -> list:
        try:
            return self._tab.ctx.config.get_keys(self.provider)
        except Exception as exc:
            log.warning("get_keys(%s) failed: %s", self.provider, exc)
            return []

    def reload_keys(self, keep_text: bool = False) -> None:
        infos = self._current_keys()
        self._saved_lines = [k.key for k in infos]
        if not keep_text:
            self.keys_edit.blockSignals(True)
            self.keys_edit.setPlainText("\n".join(self._saved_lines))
            self.keys_edit.blockSignals(False)
        self.keys_table.setRowCount(0)
        exhausted = ""              # "credit" (no money left) / "quota" (resets) / ""
        for info in infos:
            row = self.keys_table.rowCount()
            self.keys_table.insertRow(row)
            self.keys_table.setItem(row, 0, QTableWidgetItem(_mask_key(info.key)))
            status = getattr(info, "status", "unknown") or "unknown"
            err_l = (getattr(info, "last_error", "") or "").lower()
            if (status == "exhausted" and "http 429" in err_l
                    and ("per minute" in err_l or "perminute" in err_l)
                    and "per day" not in err_l and "perday" not in err_l):
                # #108: an older check saved a per-minute refusal as "out of
                # quota"; it passed within a minute and the key works
                status = "cooldown"
            shown = status
            if status == "exhausted":
                if key_out_of_credit(info):
                    shown, exhausted = tr("settings.key.no_credit", "out of credit"), "credit"
                else:
                    shown = tr("settings.key.no_quota", "out of quota")
                    exhausted = exhausted or "quota"
            st = QTableWidgetItem(shown)
            st.setForeground(QColor(_STATUS_COLORS.get(status, "#8b949e")))
            self.keys_table.setItem(row, 1, st)
            lat = getattr(info, "latency_ms", None)
            self.keys_table.setItem(row, 2, QTableWidgetItem(f"{lat} ms" if lat else "-"))
            self.keys_table.setItem(row, 3, QTableWidgetItem(getattr(info, "last_error", "") or ""))
        self._tab.update_quota_banner(self.provider, exhausted)
        self._tab.refresh_default_provider_combo()

    def _box_lines(self) -> list[str]:
        lines: list[str] = []
        for ln in self.keys_edit.toPlainText().splitlines():
            ln = ln.strip()
            if ln and ln not in lines:
                lines.append(ln)
        return lines

    def save_if_changed(self, keep_text: bool = False, add_only: bool = False) -> None:
        """Save the box when its keys differ from the saved ones (leaving the
        box, a pause in typing, leaving the tab, closing the app). add_only
        (the pause in typing): new keys are saved, none is removed."""
        if not add_only:
            self._save_timer.stop()
        box = set(self._box_lines())
        saved = set(getattr(self, "_saved_lines", []))
        if (box - saved) if add_only else (box != saved):
            self.save_keys(keep_text=keep_text, add_only=add_only)

    def save_keys(self, keep_text: bool = False, add_only: bool = False) -> None:
        lines = self._box_lines()
        cfg = self._tab.ctx.config
        try:
            existing = {k.key for k in self._current_keys()}
            wanted = set(lines)
            for key in (set() if add_only else existing - wanted):
                cfg.remove_key(self.provider, key)
            if lines:
                cfg.add_keys(self.provider, lines)
        except Exception as exc:
            QMessageBox.warning(self, tr("settings.keys.save_failed", "Keys not saved"),
                                _err_text(exc))
            return
        self.reload_keys(keep_text=keep_text)

    def import_keys(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("settings.import_keys", "Import Keys (.txt)"), "",
            "Text (*.txt);;All files (*.*)")
        if not path:
            return
        try:
            added = self._tab.ctx.config.import_keys_txt(self.provider, path)
        except Exception as exc:
            QMessageBox.warning(self, tr("settings.import_keys", "Import Keys (.txt)"),
                                _err_text(exc))
            return
        QMessageBox.information(
            self, tr("settings.import_keys", "Import Keys (.txt)"),
            tr("settings.keys.imported", "Imported {n} new key(s).").replace("{n}", str(added)))
        self.reload_keys()

    def check_keys(self) -> None:
        self.save_if_changed()                 # check what is in the box
        provider = self.provider
        ai = self._tab.ctx.ai

        def job(progress=None, cancel: threading.Event | None = None):
            return ai.check_keys_live(provider, progress=progress, cancel=cancel)

        from app.ui.workers import FnWorker
        worker = FnWorker(job)
        self.b_check.setEnabled(False)
        self.check_bar.setVisible(True)
        self.check_bar.setValue(0)
        worker.progress.connect(
            lambda f, t: self.check_bar.setValue(int(max(0.0, min(1.0, f)) * 1000)))

        def done(_results) -> None:
            self.b_check.setEnabled(True)
            self.check_bar.setVisible(False)
            self.reload_keys()

        def failed(en: str, km: str) -> None:
            self.b_check.setEnabled(True)
            self.check_bar.setVisible(False)
            QMessageBox.warning(self, tr("settings.check_keys", "Check Keys (Live)"),
                                km if (get_language() == "km" and km) else en)
            self.reload_keys()

        worker.finished_ok.connect(done)
        worker.failed.connect(failed)
        self._tab._start_worker(worker)

    def fetch_models(self) -> None:
        self.save_if_changed()
        provider = self.provider
        ai = self._tab.ctx.ai

        def job(progress=None, cancel: threading.Event | None = None):
            return ai.list_models(provider)

        from app.ui.workers import FnWorker
        worker = FnWorker(job)

        def done(models) -> None:
            models = [str(m) for m in (models or [])]
            if not models:
                QMessageBox.information(
                    self, tr("settings.fetch_models", "Fetch Models"),
                    tr("settings.models.none", "No models returned."))
                return
            self._tab.ctx.config.set(f"provider.{provider}.models", models)
            self._tab.apply_models_to_routes(provider, models)

        worker.finished_ok.connect(done)
        worker.failed.connect(
            lambda en, km: QMessageBox.warning(
                self, tr("settings.fetch_models", "Fetch Models"),
                km if (get_language() == "km" and km) else en))
        self._tab._start_worker(worker)


class SettingsTab(QWidget):
    def __init__(self, ctx: "AppContext"):
        super().__init__()
        self.ctx = ctx
        self._workers: list = []
        self._exhausted: dict[str, str] = {}   # provider -> "credit" / "quota" / ""
        self._route_widgets: dict[str, dict] = {}
        self._loading_routes = False
        self._usage_baseline: dict[tuple[str, str], tuple[int, int, float]] = {}
        self._model_rows: dict[str, _DownloadRow] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        root = QVBoxLayout(content)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # quota warning banner
        self.quota_banner = QLabel("", content)
        self.quota_banner.setWordWrap(True)
        self.quota_banner.setStyleSheet(
            "background:#3a2d12; color:#d29922; border:1px solid #d29922;"
            "border-radius:6px; padding:6px;")
        self.quota_banner.setVisible(False)
        root.addWidget(self.quota_banner)

        # (0) global default provider
        root.addWidget(self._section_label(
            tr("settings.default_ai", "Default AI")))
        root.addWidget(self._build_default_provider_card(content))

        # (1) provider cards
        root.addWidget(self._section_label(tr("settings.providers", "AI Providers")))
        self.cards: dict[str, _ProviderCard] = {}
        for p in PROVIDERS:
            card = _ProviderCard(self, p)
            self.cards[p] = card
            root.addWidget(card)

        # (2) routing grid
        root.addWidget(self._section_label(tr("settings.routing", "Per-feature routing")))
        root.addWidget(self._build_routing_grid(content))

        # (3) usage & cost
        root.addWidget(self._section_label(tr("settings.usage", "Usage & cost")))
        root.addWidget(self._build_usage_card(content))

        # (4) TTS / API extras
        root.addWidget(self._section_label(tr("settings.tts", "TTS / API extras")))
        root.addWidget(self._build_tts_card(content))

        # (5) app settings + model manager
        root.addWidget(self._section_label(tr("settings.app", "Application")))
        root.addWidget(self._build_app_card(content))
        root.addWidget(self._section_label(tr("settings.models", "Model manager")))
        root.addWidget(self._build_models_card(content))

        # (6) export / import settings
        root.addWidget(self._section_label(tr("settings.transfer", "Settings transfer")))
        root.addWidget(self._build_transfer_card(content))
        root.addStretch(1)

        self._load_routes()
        self._snapshot_usage_baseline()
        self.refresh_usage()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _section_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-weight: bold; font-size: 14px; color: #58a6ff;"
                          "margin-top: 6px;")
        return lbl

    # ------------------------------------------------------------------
    # (0) global default provider
    # ------------------------------------------------------------------
    def _build_default_provider_card(self, parent: QWidget) -> QWidget:
        box = QGroupBox(tr("settings.default_ai.box", "Default AI provider"), parent)
        lay = QVBoxLayout(box)

        row = QHBoxLayout()
        row.addWidget(QLabel(tr("settings.default_ai.label",
                                "AI used by every feature")))
        self.default_provider_combo = QComboBox(box)
        self.default_provider_combo.setMinimumWidth(240)
        row.addWidget(self.default_provider_combo, 1)
        self.b_apply_default = QPushButton(
            tr("settings.default_ai.apply", "Apply to all features"), box)
        self.b_apply_default.clicked.connect(self._apply_default_to_all)
        row.addWidget(self.b_apply_default)
        lay.addLayout(row)

        self.default_provider_hint = QLabel("", box)
        self.default_provider_hint.setWordWrap(True)
        self.default_provider_hint.setStyleSheet("color:#8b949e;")
        lay.addWidget(self.default_provider_hint)

        self.refresh_default_provider_combo()
        self.default_provider_combo.currentIndexChanged.connect(
            self._default_provider_changed)
        return box

    def retranslate(self) -> None:
        """The interface language changed (no restart): texts built from
        data are built again (app.ui.retranslate converted the rest)."""
        self.refresh_default_provider_combo()
        self._update_month_label()

    def refresh_default_provider_combo(self) -> None:
        """Rebuild the provider list, annotating how many keys each one holds."""
        combo = getattr(self, "default_provider_combo", None)
        if combo is None:
            return
        try:
            current = self.ctx.config.get("ai.default_provider") or None
        except Exception:
            current = None
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(tr("settings.default_ai.auto",
                         "Auto (first provider with keys)"), None)
        for p in PROVIDERS:
            try:
                n = len(self.ctx.config.get_keys(p))
            except Exception:
                n = 0
            if n:
                label = f"{p.capitalize()}  ({n} key{'s' if n != 1 else ''})"
            else:
                label = f"{p.capitalize()}  " + tr("settings.default_ai.no_keys",
                                                   "(no keys)")
            combo.addItem(label, p)
            if not n:
                combo.setItemData(combo.count() - 1, QColor("#8b949e"),
                                  Qt.ForegroundRole)
        idx = combo.findData(current) if current else 0
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)
        self._update_default_provider_hint()

    def _default_provider(self) -> str:
        """Provider the app would pick for a feature with no explicit routing."""
        try:
            return self.ctx.config._default_route().provider
        except Exception as exc:
            log.warning("default provider probe failed: %s", exc)
            return PROVIDERS[0]

    def _update_default_provider_hint(self) -> None:
        lbl = getattr(self, "default_provider_hint", None)
        if lbl is None:
            return
        try:
            route = self.ctx.config._default_route()
            has_keys = bool(self.ctx.config.get_keys(route.provider))
        except Exception as exc:
            log.warning("default route probe failed: %s", exc)
            lbl.setText("")
            return
        if has_keys:
            en = ("Features without their own routing will use "
                  f"{route.provider} / {route.model}.")
            km = ("មុខងារដែលមិនបានកំណត់ដោយខ្លួនឯង នឹងប្រើ "
                  f"{route.provider} / {route.model}។")
            lbl.setStyleSheet("color:#8b949e;")
        else:
            en = (f"{route.provider} has no API keys yet. Add keys below, "
                  "or choose a provider that already has them.")
            km = (f"{route.provider} មិនទាន់មាន API key ទេ។ "
                  "សូមបញ្ចូល key ខាងក្រោម ឬជ្រើសរើសក្រុមហ៊ុនផ្សេង។")
            lbl.setStyleSheet("color:#d29922;")
        lbl.setText(km if get_language() == "km" else en)

    def _default_provider_changed(self, _idx: int) -> None:
        prov = self.default_provider_combo.currentData()
        try:
            self.ctx.config.set("ai.default_provider", prov or "")
        except Exception as exc:
            log.warning("set ai.default_provider failed: %s", exc)
        self._update_default_provider_hint()
        self._load_routes()

    def _apply_default_to_all(self) -> None:
        title = tr("settings.default_ai.apply", "Apply to all features")
        en = ("Clear per-feature routing so every feature follows the default AI?\n"
              "Existing per-feature choices will be lost.")
        km = ("លុបការកំណត់ AI តាមមុខងារ ដើម្បីឱ្យមុខងារទាំងអស់ប្រើ AI លំនាំដើម?\n"
              "ការជ្រើសរើសតាមមុខងារនឹងត្រូវបាត់បង់។")
        msg = km if get_language() == "km" else en
        if QMessageBox.question(self, title, msg) != QMessageBox.Yes:
            return
        try:
            self.ctx.config.clear_routes()
        except Exception as exc:
            QMessageBox.warning(self, title, _err_text(exc))
            return
        self._load_routes()
        self._update_default_provider_hint()

    def _start_worker(self, worker) -> None:
        started = False
        for meth in ("start",):
            fn = getattr(self.ctx.pool, meth, None)
            if callable(fn):
                try:
                    fn(worker)
                    started = True
                    break
                except TypeError:
                    break
                except Exception:
                    break
        if not started:
            worker.start()
        for meth in ("add", "keep", "track"):
            fn = getattr(self.ctx.pool, meth, None)
            if callable(fn):
                try:
                    fn(worker)
                    break
                except Exception:
                    continue
        self._workers.append(worker)
        self._workers = [w for w in self._workers
                         if getattr(w, "isRunning", lambda: True)() or w is worker]

    def update_quota_banner(self, provider: str, exhausted: str) -> None:
        """`exhausted`: "credit" (the account has no money left), "quota"
        (a limit that resets by itself) or "" for `provider`'s keys."""
        self._exhausted[provider] = exhausted

        def names(kind: str) -> str:
            return ", ".join(PROVIDER_NAMES.get(p, p)
                             for p, e in sorted(self._exhausted.items()) if e == kind)

        lines = []
        if names("credit"):
            lines.append(tr("settings.no_credit_warning",
                            "Out of credit: {names}. Add credit on the provider's website, "
                            "or pick another provider in Per-feature routing.")
                         .replace("{names}", names("credit")))
        if names("quota"):
            lines.append(tr("settings.quota_warning",
                            "Quota used up for now: {names}. It resets by itself, or pick "
                            "another provider in Per-feature routing.")
                         .replace("{names}", names("quota")))
        self.quota_banner.setText("\n".join(lines))
        self.quota_banner.setVisible(bool(lines))

    # ------------------------------------------------------------------
    # (2) routing
    # ------------------------------------------------------------------
    def _build_routing_grid(self, parent: QWidget) -> QWidget:
        box = QGroupBox(tr("settings.routing.box", "Feature routing"), parent)
        grid = QGridLayout(box)
        grid.addWidget(QLabel(tr("settings.route.feature", "Feature")), 0, 0)
        grid.addWidget(QLabel(tr("settings.route.provider", "Provider")), 0, 1)
        grid.addWidget(QLabel(tr("settings.route.model", "Model")), 0, 2)
        grid.addWidget(QLabel(tr("settings.route.fb_provider", "Fallback provider")), 0, 3)
        grid.addWidget(QLabel(tr("settings.route.fb_model", "Fallback model")), 0, 4)

        for i, feature in enumerate(FEATURES, start=1):
            key, default = _FEATURE_LABELS.get(feature, ("", feature))
            grid.addWidget(QLabel(tr(key, default)), i, 0)

            prov = QComboBox(box)
            prov.addItems(PROVIDERS)
            grid.addWidget(prov, i, 1)

            model = QComboBox(box)
            model.setEditable(True)
            grid.addWidget(model, i, 2)

            fb_prov = QComboBox(box)
            fb_prov.addItem(tr("settings.route.none", "None"), None)
            for p in PROVIDERS:
                fb_prov.addItem(p, p)
            grid.addWidget(fb_prov, i, 3)

            fb_model = QComboBox(box)
            fb_model.setEditable(True)
            grid.addWidget(fb_model, i, 4)

            self._route_widgets[feature] = {
                "provider": prov, "model": model,
                "fb_provider": fb_prov, "fb_model": fb_model,
            }
            prov.currentIndexChanged.connect(
                lambda _i, f=feature: self._route_provider_changed(f, primary=True))
            fb_prov.currentIndexChanged.connect(
                lambda _i, f=feature: self._route_provider_changed(f, primary=False))
            model.currentTextChanged.connect(lambda _t, f=feature: self._route_changed(f))
            fb_model.currentTextChanged.connect(lambda _t, f=feature: self._route_changed(f))

        # how many AI batches a dub sends at once (translation, checks,
        # rewording): faster with paid keys, no gain on the free plan
        row = len(FEATURES) + 1
        grid.addWidget(QLabel(tr("settings.batches.label", "AI batches at once")), row, 0)
        self.batches_spin = QSpinBox(box)
        self.batches_spin.setRange(1, de_batches_max())
        self.batches_spin.setValue(de_batches(self.ctx.config))
        self.batches_spin.setToolTip(tr(
            "settings.batches.tip",
            "How many groups of lines a dub sends to the AI at the same time "
            "(translating, checking the meaning, rewording long lines)."))
        grid.addWidget(self.batches_spin, row, 1)
        note = QLabel(tr(
            "settings.batches.note",
            "3 is right for free keys: free Gemini allows 15 requests a minute for all "
            "your keys together, and 3 at once already reach that. With paid keys, "
            "6–10 makes the AI part of a long dub up to about 3× faster."), box)
        note.setWordWrap(True)
        note.setStyleSheet("color:#8b949e;")
        grid.addWidget(note, row, 2, 1, 3)
        self.batches_spin.valueChanged.connect(
            lambda v: self.ctx.config.set("ai.batches_at_once", int(v)))

        # Google's free per-minute limits, kept for the whole app (#51)
        self.pace_check = QCheckBox(tr("settings.pace.label",
                                       "Keep to Google's free per-minute limits (Gemini)"), box)
        on = self.ctx.config.get("ai.gemini_pace", True)
        self.pace_check.setChecked(not (on is False or str(on).lower() in ("0", "false", "off")))
        grid.addWidget(self.pace_check, row + 1, 0, 1, 2)
        pace_note = QLabel(tr(
            "settings.pace.note",
            "Free Gemini allows 15 requests a minute on Flash-Lite and 5 on Flash, for all the "
            "keys of a Google project together; going over gets requests refused. The app "
            "sends at most 12 and 4 a minute. Turn this off only with paid keys (billing on)."),
            box)
        pace_note.setWordWrap(True)
        pace_note.setStyleSheet("color:#8b949e;")
        grid.addWidget(pace_note, row + 1, 2, 1, 3)
        self.pace_check.toggled.connect(
            lambda v: self.ctx.config.set("ai.gemini_pace", bool(v)))
        return box

    def _cached_models(self, provider: str) -> list[str]:
        try:
            models = self.ctx.config.get(f"provider.{provider}.models") or []
            return [str(m) for m in models]
        except Exception:
            return []

    def _fill_model_combo(self, combo: QComboBox, provider: str | None,
                          keep_text: bool = True) -> None:
        text = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        if provider:
            combo.addItems(self._cached_models(provider))
        if keep_text and text:
            combo.setCurrentText(text)
        combo.blockSignals(False)

    def _route_provider_changed(self, feature: str, primary: bool) -> None:
        w = self._route_widgets[feature]
        if primary:
            self._fill_model_combo(w["model"], w["provider"].currentText(), keep_text=False)
        else:
            self._fill_model_combo(w["fb_model"], w["fb_provider"].currentData(), keep_text=False)
        self._route_changed(feature)

    def _route_changed(self, feature: str) -> None:
        if self._loading_routes:
            return
        w = self._route_widgets[feature]
        fb_provider = w["fb_provider"].currentData()
        fb_model = w["fb_model"].currentText().strip() or None
        route = Route(
            provider=w["provider"].currentText(),
            model=w["model"].currentText().strip(),
            fallback_provider=fb_provider,
            fallback_model=fb_model if fb_provider else None,
        )
        try:
            self.ctx.config.set_route(feature, route)
        except Exception as exc:
            log.warning("set_route(%s) failed: %s", feature, exc)

    def _load_routes(self) -> None:
        self._loading_routes = True
        try:
            for feature, w in self._route_widgets.items():
                try:
                    route = self.ctx.config.get_route(feature)
                except Exception as exc:
                    log.warning("get_route(%s) failed: %s", feature, exc)
                    continue
                if route is None:
                    continue
                provider = getattr(route, "provider", "") or self._default_provider()
                idx = w["provider"].findText(provider)
                if idx >= 0:
                    w["provider"].setCurrentIndex(idx)
                self._fill_model_combo(w["model"], provider, keep_text=False)
                w["model"].setCurrentText(getattr(route, "model", "") or "")
                fbp = getattr(route, "fallback_provider", None)
                fidx = w["fb_provider"].findData(fbp)
                w["fb_provider"].setCurrentIndex(fidx if fidx >= 0 else 0)
                self._fill_model_combo(w["fb_model"], fbp, keep_text=False)
                w["fb_model"].setCurrentText(getattr(route, "fallback_model", "") or "")
        finally:
            self._loading_routes = False

    def apply_models_to_routes(self, provider: str, models: list[str]) -> None:
        """Called after Fetch Models: refresh combos where this provider is chosen."""
        for w in self._route_widgets.values():
            if w["provider"].currentText() == provider:
                self._fill_model_combo(w["model"], provider, keep_text=True)
            if w["fb_provider"].currentData() == provider:
                self._fill_model_combo(w["fb_model"], provider, keep_text=True)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._load_routes()
        self.refresh_usage()

    # ------------------------------------------------------------------
    # (3) usage & cost
    # ------------------------------------------------------------------
    def _build_usage_card(self, parent: QWidget) -> QWidget:
        box = QGroupBox(tr("settings.usage.box", "Token usage"), parent)
        lay = QVBoxLayout(box)
        row = QHBoxLayout()
        b_refresh = QPushButton(tr("settings.usage.refresh", "Refresh"), box)
        b_refresh.clicked.connect(self.refresh_usage)
        row.addWidget(b_refresh)
        b_reset = QPushButton(tr("settings.usage.reset", "Reset session"), box)
        b_reset.clicked.connect(self._reset_session)
        row.addWidget(b_reset)
        row.addStretch(1)
        lay.addLayout(row)

        self.usage_table = QTableWidget(0, 5, box)
        self.usage_table.setHorizontalHeaderLabels([
            tr("settings.usage.provider", "Provider"),
            tr("settings.usage.model", "Model"),
            tr("settings.usage.in", "In tokens"),
            tr("settings.usage.out", "Out tokens"),
            tr("settings.usage.cost", "Est. cost"),
        ])
        uh = self.usage_table.horizontalHeader()
        uh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        uh.setSectionResizeMode(1, QHeaderView.Stretch)
        for c in (2, 3, 4):
            uh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.usage_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.usage_table.verticalHeader().setVisible(False)
        self.usage_table.setMaximumHeight(220)
        lay.addWidget(self.usage_table)

        brow = QHBoxLayout()
        brow.addWidget(QLabel(tr("settings.budget.limit", "Monthly AI budget:"), box))
        self.budget_spin = QDoubleSpinBox(box)
        self.budget_spin.setRange(0.0, 100000.0)
        self.budget_spin.setDecimals(2)
        self.budget_spin.setPrefix("$")
        self.budget_spin.setSpecialValueText(tr("settings.budget.none", "No limit"))
        limit, warn = self.ctx.config.get_budget()
        self.budget_spin.setValue(limit)
        self.budget_spin.setToolTip(tr(
            "settings.budget.tip",
            "AI calls stop once this month's estimated cost reaches the limit. "
            "A warning appears in the console at the warning level."))
        brow.addWidget(self.budget_spin)
        brow.addWidget(QLabel(tr("settings.budget.warn", "Warn at:"), box))
        self.budget_warn = QDoubleSpinBox(box)
        self.budget_warn.setRange(10, 100)
        self.budget_warn.setDecimals(0)
        self.budget_warn.setSuffix(" %")
        self.budget_warn.setValue(round(warn * 100))
        brow.addWidget(self.budget_warn)
        self.month_label = QLabel("", box)
        self.month_label.setStyleSheet("color: #8b949e;")
        brow.addWidget(self.month_label, 1)
        self.budget_spin.valueChanged.connect(self._save_budget)
        self.budget_warn.valueChanged.connect(self._save_budget)
        lay.addLayout(brow)
        self._update_month_label()
        return box

    def _save_budget(self, *_a) -> None:
        self.ctx.config.set("budget.monthly_usd", float(self.budget_spin.value()))
        self.ctx.config.set("budget.warn_fraction", float(self.budget_warn.value()) / 100.0)
        self._update_month_label()

    def _update_month_label(self) -> None:
        try:
            spent = self.ctx.config.month_cost()
        except Exception:
            return
        limit, _w = self.ctx.config.get_budget()
        text = tr("settings.budget.month", "This month") + f": ${spent:,.2f}"
        if limit > 0:
            text += f" / ${limit:,.2f} ({spent / limit:.0%})"
            color = "#f85149" if spent >= limit else (
                "#d29922" if spent >= limit * self.budget_warn.value() / 100 else "#8b949e")
            self.month_label.setStyleSheet(f"color: {color};")
        try:
            from app.core.translation_memory import get_tm
            st = get_tm().stats()
            text += ("   ·   " + tr("settings.tm.stats", "Translation memory")
                     + f": {st['entries']:,} ({st['human']:,} "
                     + tr("settings.tm.human", "your fixes") + f", {st['reused']:,} "
                     + tr("settings.tm.reused", "reused") + ")")
        except Exception:
            pass
        self.month_label.setText(text)

    def _usage_rows(self) -> list[dict]:
        try:
            return self.ctx.config.get_usage() or []
        except Exception as exc:
            log.warning("get_usage failed: %s", exc)
            return []

    def _snapshot_usage_baseline(self) -> None:
        self._usage_baseline = {}
        for r in self._usage_rows():
            key = (str(r.get("provider", "")), str(r.get("model", "")))
            self._usage_baseline[key] = (
                int(r.get("in_tokens", 0) or 0),
                int(r.get("out_tokens", 0) or 0),
                float(r.get("est_cost", 0.0) or 0.0),
            )

    def _reset_session(self) -> None:
        self._snapshot_usage_baseline()
        self.refresh_usage()

    def refresh_usage(self) -> None:
        rows = self._usage_rows()
        self.usage_table.setRowCount(0)
        sess_in = sess_out = 0
        sess_cost = 0.0
        for r in rows:
            row = self.usage_table.rowCount()
            self.usage_table.insertRow(row)
            self.usage_table.setItem(row, 0, QTableWidgetItem(str(r.get("provider", ""))))
            self.usage_table.setItem(row, 1, QTableWidgetItem(str(r.get("model", ""))))
            in_t = int(r.get("in_tokens", 0) or 0)
            out_t = int(r.get("out_tokens", 0) or 0)
            cost = float(r.get("est_cost", 0.0) or 0.0)
            self.usage_table.setItem(row, 2, QTableWidgetItem(f"{in_t:,}"))
            self.usage_table.setItem(row, 3, QTableWidgetItem(f"{out_t:,}"))
            self.usage_table.setItem(row, 4, QTableWidgetItem(f"${cost:,.4f}"))
            base = self._usage_baseline.get(
                (str(r.get("provider", "")), str(r.get("model", ""))), (0, 0, 0.0))
            sess_in += max(0, in_t - base[0])
            sess_out += max(0, out_t - base[1])
            sess_cost += max(0.0, cost - base[2])
        # session total row
        row = self.usage_table.rowCount()
        self.usage_table.insertRow(row)
        total_item = QTableWidgetItem(tr("settings.usage.session", "Session total"))
        total_item.setForeground(QColor("#58a6ff"))
        self.usage_table.setItem(row, 0, total_item)
        self.usage_table.setItem(row, 1, QTableWidgetItem(""))
        self.usage_table.setItem(row, 2, QTableWidgetItem(f"{sess_in:,}"))
        self.usage_table.setItem(row, 3, QTableWidgetItem(f"{sess_out:,}"))
        self.usage_table.setItem(row, 4, QTableWidgetItem(f"${sess_cost:,.4f}"))
        for c in range(2, 5):
            it = self.usage_table.item(row, c)
            if it:
                it.setForeground(QColor("#58a6ff"))
        if hasattr(self, "month_label"):
            self._update_month_label()

    # ------------------------------------------------------------------
    # (4) TTS extras
    # ------------------------------------------------------------------
    def _build_tts_card(self, parent: QWidget) -> QWidget:
        cfg = self.ctx.config
        box = QGroupBox(tr("settings.speech.box", "Speech services"), parent)
        grid = QGridLayout(box)

        grid.addWidget(QLabel(tr("settings.stt", "Speech-to-text")), 0, 0)
        self.stt_combo = QComboBox(box)
        self.stt_combo.addItem(tr("settings.stt.whisper", "Whisper — on this PC, free"), "whisper")
        self.stt_combo.addItem(tr("settings.stt.deepgram",
                                  "Deepgram — online, fast, also tells who speaks"), "deepgram")
        i = self.stt_combo.findData(str(cfg.get("stt.engine") or "whisper"))
        self.stt_combo.setCurrentIndex(max(0, i))
        self.stt_combo.setToolTip(tr(
            "settings.stt.tip", "Used by Full Dub, Recap and transcription. Deepgram "
            "hears Chinese, Thai, Vietnamese, Korean, Japanese, English and more, but not "
            "Khmer (Whisper is used then). It is billed per audio minute."))
        self.stt_combo.currentIndexChanged.connect(
            lambda _i: cfg.set("stt.engine", self.stt_combo.currentData()))
        grid.addWidget(self.stt_combo, 0, 1, 1, 3)

        grid.addWidget(QLabel(tr("settings.deepgram", "Deepgram API key")), 1, 0)
        self.deepgram_edit = QLineEdit(box)
        self.deepgram_edit.setEchoMode(QLineEdit.Password)
        self.deepgram_edit.setText(cfg.get_secret("deepgram.api_key"))
        self.deepgram_edit.setPlaceholderText(tr("settings.key.autosave",
                                                 "Saved when you leave the box"))
        self.deepgram_edit.editingFinished.connect(
            lambda: self._save_secret("deepgram.api_key", self.deepgram_edit))
        grid.addWidget(self.deepgram_edit, 1, 1)
        self.b_check_dg = QPushButton(tr("settings.check", "Check"), box)
        self.b_check_dg.clicked.connect(self._check_deepgram)
        grid.addWidget(self.b_check_dg, 1, 2)

        grid.addWidget(QLabel(tr("settings.tts.eleven", "ElevenLabs API key")), 2, 0)
        self.eleven_edit = QLineEdit(box)
        self.eleven_edit.setEchoMode(QLineEdit.Password)
        self.eleven_edit.setText(cfg.get_secret("elevenlabs.api_key"))
        self.eleven_edit.setPlaceholderText(tr("settings.key.autosave",
                                               "Saved when you leave the box"))
        self.eleven_edit.editingFinished.connect(
            lambda: self._save_secret("elevenlabs.api_key", self.eleven_edit))
        grid.addWidget(self.eleven_edit, 2, 1)
        # a key saved by an older version is plain text: store it encrypted now
        if self.eleven_edit.text() and not str(cfg.get("elevenlabs.api_key") or "").startswith(
                ("dpapi:", "b64:")):
            cfg.set_secret("elevenlabs.api_key", self.eleven_edit.text())

        self.speech_status = QLabel("", box)
        self.speech_status.setWordWrap(True)
        grid.addWidget(self.speech_status, 3, 0, 1, 4)
        note = QLabel(tr("settings.tts.openai_note",
                         "OpenAI TTS uses the OpenAI key pool configured above."), box)
        note.setStyleSheet("color: #8b949e;")
        grid.addWidget(note, 4, 0, 1, 4)
        return box

    def _save_secret(self, key: str, edit: QLineEdit) -> None:
        text = edit.text().strip()
        if text == (self.ctx.config.get_secret(key) or "").strip():
            return                              # unchanged: say nothing
        self.ctx.config.set_secret(key, text)
        self.speech_status.setStyleSheet("color: #3fb950;")
        self.speech_status.setText(tr("settings.saved_enc", "Saved (encrypted on this PC)."))

    def _check_deepgram(self) -> None:
        key = self.deepgram_edit.text().strip()
        self.b_check_dg.setEnabled(False)
        self.speech_status.setStyleSheet("color: #8b949e;")
        self.speech_status.setText(tr("settings.checking", "Checking…"))

        def job():
            from app.engines.deepgram_stt import check_key
            return check_key(key)

        def ok(msg) -> None:
            self.b_check_dg.setEnabled(True)
            self.speech_status.setStyleSheet("color: #3fb950;")
            self.speech_status.setText(str(msg))

        def bad(en: str, km: str) -> None:
            self.b_check_dg.setEnabled(True)
            self.speech_status.setStyleSheet("color: #f85149;")
            self.speech_status.setText(km if i18n.get_language() == "km" and km else en)

        from app.ui.workers import FnWorker
        w = FnWorker(job)
        w.finished_ok.connect(ok)
        w.failed.connect(bad)
        self.ctx.pool.start(w)

    # ------------------------------------------------------------------
    # (5) app settings + model manager
    # ------------------------------------------------------------------
    def _build_app_card(self, parent: QWidget) -> QWidget:
        box = QGroupBox(tr("settings.app.box", "Application settings"), parent)
        grid = QGridLayout(box)
        cfg = self.ctx.config

        grid.addWidget(QLabel(tr("settings.language", "UI language")), 0, 0)
        self.lang_combo = QComboBox(box)
        self.lang_combo.addItem("English", "en")
        self.lang_combo.addItem("ខ្មែរ", "km")
        cur = i18n.get_language()
        self.lang_combo.setCurrentIndex(1 if cur == "km" else 0)
        self.lang_combo.currentIndexChanged.connect(self._language_changed)
        grid.addWidget(self.lang_combo, 0, 1)

        self.chk_hw = QCheckBox(tr("settings.hw", "Prefer hardware encoding (NVENC/QSV)"), box)
        self.chk_hw.setChecked(bool(cfg.get("export.hw", True)))
        self.chk_hw.toggled.connect(lambda on: cfg.set("export.hw", bool(on)))
        grid.addWidget(self.chk_hw, 1, 0, 1, 2)

        grid.addWidget(QLabel(tr("settings.duck", "Default ducking (dB)")), 2, 0)
        self.duck_spin = QDoubleSpinBox(box)
        self.duck_spin.setRange(-60.0, 0.0)
        self.duck_spin.setSingleStep(1.0)
        self.duck_spin.setValue(float(cfg.get("duck.db", -18.0) or -18.0))
        self.duck_spin.valueChanged.connect(lambda v: cfg.set("duck.db", float(v)))
        grid.addWidget(self.duck_spin, 2, 1)

        grid.addWidget(QLabel(tr("settings.dl_dir", "Downloads folder")), 3, 0)
        dl_row = QHBoxLayout()
        self.dl_dir_edit = QLineEdit(box)
        self.dl_dir_edit.setText(str(cfg.get("downloads.dir", "") or ""))
        self.dl_dir_edit.editingFinished.connect(
            lambda: self._set_dl_dir(self.dl_dir_edit.text().strip()))
        dl_row.addWidget(self.dl_dir_edit, 1)
        b_pick = QPushButton(tr("settings.browse", "Browse..."), box)
        b_pick.clicked.connect(self._pick_dl_dir)
        dl_row.addWidget(b_pick)
        grid.addLayout(dl_row, 3, 1)

        # where dubs keep their sound files (TODO #41: C: was 98 % full)
        grid.addWidget(QLabel(tr("settings.proj_dir", "Projects folder")), 4, 0)
        pr = QHBoxLayout()
        self.proj_dir_edit = QLineEdit(box)
        self.proj_dir_edit.setReadOnly(True)
        self.proj_dir_edit.setToolTip(tr(
            "settings.proj_dir.tip", "Dubs keep their sound files, voices and translations "
            "here: a long video takes several GB. Choose a folder on a drive with room."))
        pr.addWidget(self.proj_dir_edit, 1)
        b_proj = QPushButton(tr("settings.proj_dir.change", "Change…"), box)
        b_proj.clicked.connect(self._change_projects_dir)
        pr.addWidget(b_proj)
        b_open = QPushButton(tr("settings.proj_dir.open", "Open"), box)
        b_open.clicked.connect(lambda: os.startfile(str(projects_dir())))  # noqa: S606
        pr.addWidget(b_open)
        grid.addLayout(pr, 4, 1)
        self.proj_dir_note = QLabel("", box)
        self.proj_dir_note.setStyleSheet("color: #8b949e;")
        self.proj_dir_note.setWordWrap(True)
        grid.addWidget(self.proj_dir_note, 5, 1)
        self._show_projects_dir()

        misc = QHBoxLayout()
        b_models_dir = QPushButton(tr("settings.open_models", "Open models folder"), box)
        b_models_dir.clicked.connect(self._open_models_dir)
        misc.addWidget(b_models_dir)
        # one check of this PC, in Translate & Dub (#94: it was the same list twice)
        b_env = QPushButton(tr("settings.check_pc", "Check this PC…"), box)
        b_env.setToolTip(tr("settings.check_pc.tip",
                            "Opens Translate & Dub → System Readiness Check: graphics card, "
                            "CUDA, memory, FFmpeg, models, disk space — with a Fix button "
                            "on each row that needs one."))
        b_env.clicked.connect(self._check_environment)
        misc.addWidget(b_env)
        misc.addStretch(1)
        grid.addLayout(misc, 6, 0, 1, 2)
        return box

    # -- projects folder ----------------------------------------------------
    def _show_projects_dir(self) -> None:
        """The folder, and the room left on its drive."""
        d = projects_dir()
        self.proj_dir_edit.setText(str(d))
        try:
            free = shutil.disk_usage(d).free / 1024 ** 3
            self.proj_dir_note.setText(tr("settings.proj_dir.free", "{gb} GB free on that drive")
                                       .replace("{gb}", f"{free:.0f}"))
        except OSError:
            self.proj_dir_note.setText("")

    def _busy_now(self) -> str:
        """What is running (a dub…), "" = nothing: the projects must not move then."""
        main = getattr(self.ctx, "main", None)
        tabs = getattr(main, "tabs", None)
        for i in range(tabs.count() if tabs is not None else 0):
            page = getattr(tabs.widget(i), "tab_page", tabs.widget(i))
            busy = getattr(page, "busy_reason", None)
            reason = busy() if callable(busy) else ""
            if reason:
                return reason
        try:
            if self.ctx.pool.active_count():
                return tr("settings.proj_dir.working", "A task is running.")
        except Exception:
            pass
        return ""

    def _change_projects_dir(self) -> None:
        from pathlib import Path

        from app.core.projects_folder import folder_size, move_projects
        title = tr("settings.proj_dir", "Projects folder")
        cur = projects_dir()
        d = QFileDialog.getExistingDirectory(self, title, str(cur))
        if not d or os.path.normcase(os.path.abspath(d)) == os.path.normcase(str(cur)):
            return
        busy = self._busy_now()
        if busy:
            QMessageBox.information(self, title, busy + "\n\n" + tr(
                "settings.proj_dir.wait", "Change the projects folder when it has finished "
                "(or after pressing Cancel on it)."))
            return
        size = folder_size(cur) / 1024 ** 3
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(title)
        box.setText(tr("settings.proj_dir.ask", "New projects will go to:\n{new}\n\n"
                       "Move the projects you have now ({gb} GB) there too? That frees the "
                       "space where they are now. Nothing is deleted until everything is "
                       "copied.").replace("{new}", d).replace("{gb}", f"{size:.1f}"))
        move_b = box.addButton(tr("settings.proj_dir.move", "Move them"),
                               QMessageBox.ButtonRole.AcceptRole)
        new_b = box.addButton(tr("settings.proj_dir.only_new", "Only new projects"),
                              QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(move_b)
        box.exec()
        if box.clickedButton() is new_b:
            from app.core.paths import set_projects_dir
            set_projects_dir(d)
            self._show_projects_dir()
            return
        if box.clickedButton() is not move_b:
            return
        from PySide6.QtWidgets import QProgressDialog

        from app.ui.workers import FnWorker
        dlg = QProgressDialog(tr("settings.proj_dir.moving", "Moving the projects…"),
                              tr("common.cancel", "Cancel"), 0, 1000, self)
        dlg.setWindowTitle(title)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        worker = FnWorker(move_projects, cur, Path(d))
        worker.progress.connect(lambda f, t: (dlg.setValue(int(f * 1000)),
                                              dlg.setLabelText(tr_text(t))))
        dlg.canceled.connect(worker.cancel)

        def finished(msg: str = "") -> None:
            dlg.close()
            self._show_projects_dir()
            if msg:
                QMessageBox.information(self, title, msg)

        worker.finished_ok.connect(lambda _n: finished(tr(
            "settings.proj_dir.moved", "The projects are now in:\n{new}").replace("{new}", d)))
        worker.failed.connect(lambda en, km: (finished(), QMessageBox.warning(
            self, title, km if (get_language() == "km" and km) else en)))
        worker.cancelled.connect(lambda: finished(tr(
            "settings.proj_dir.cancelled", "Stopped: the projects stay where they were.")))
        self._start_worker(worker)

    def _language_changed(self, _idx: int) -> None:
        code = self.lang_combo.currentData() or "en"
        try:
            i18n.set_language(code)
            i18n.reload_catalogs()
        except Exception as exc:
            log.warning("set_language failed: %s", exc)
        en = "Language saved. Please restart the app to apply the new language."
        km = "បានរក្សាទុកភាសា។ សូមចាប់ផ្តើមកម្មវិធីឡើងវិញ ដើម្បីអនុវត្តភាសាថ្មី។"
        QMessageBox.information(self, tr("settings.language", "UI language"),
                                km if code == "km" else tr("settings.restart", en))

    def _pick_dl_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(
            self, tr("settings.dl_dir", "Downloads folder"),
            self.dl_dir_edit.text().strip() or os.path.expanduser("~"))
        if d:
            self.dl_dir_edit.setText(d)
            self._set_dl_dir(d)

    def _set_dl_dir(self, d: str) -> None:
        """Save the folder and point the running download queue at it."""
        self.ctx.config.set("downloads.dir", d)
        try:
            self.ctx.downloads.set_out_dir(d or None)
        except Exception as exc:
            log.warning("could not use downloads folder %r: %s", d, exc)
            QMessageBox.warning(self, tr("settings.dl_dir", "Downloads folder"), str(exc))

    def _open_models_dir(self) -> None:
        try:
            os.startfile(str(models_dir()))  # noqa: S606
        except Exception as exc:
            log.warning("open models dir failed: %s", exc)

    def _check_environment(self) -> None:
        """Translate & Dub with its System Readiness Check open and run again."""
        main = getattr(self.ctx, "main", None)
        try:
            if main is None or not main.select_tab_by_key("dub"):
                return
            page = main.tab_widget_by_key("dub")
            if page is not None:
                if hasattr(page, "show_section"):
                    page.show_section("monitor")      # it may be hidden
                page._set_ready_open(True, user=True)
                page._run_readiness()
        except Exception as exc:
            log.warning("open the readiness check failed: %s", exc)

    # -- unsaved edits ------------------------------------------------------
    def flush_edits(self) -> None:
        """Keys typed but not saved yet (closing the app, leaving the tab)."""
        for card in getattr(self, "cards", {}).values():
            try:
                card.save_if_changed(keep_text=True)
            except Exception as exc:
                log.warning("save keys (%s) failed: %s", card.provider, exc)
        for key, edit in (("deepgram.api_key", getattr(self, "deepgram_edit", None)),
                          ("elevenlabs.api_key", getattr(self, "eleven_edit", None))):
            if edit is not None:
                self._save_secret(key, edit)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.flush_edits()
        super().hideEvent(event)

    def _build_models_card(self, parent: QWidget) -> QWidget:
        box = QGroupBox(tr("settings.models.box", "AI model downloads"), parent)
        lay = QVBoxLayout(box)
        try:
            from app.core.model_manager import MODELS
            entries = dict(MODELS)
        except Exception as exc:
            log.warning("model_manager MODELS unavailable: %s", exc)
            entries = {}
        if not entries:
            lay.addWidget(QLabel(tr("settings.models.empty",
                                    "Model manager is not available.")))
            return box
        for model_id, meta in entries.items():
            meta = meta or {}
            label = str(meta.get("label", model_id))
            size_mb = meta.get("size_mb")
            installed = False
            check = meta.get("check")
            if callable(check):
                try:
                    installed = bool(check())
                except Exception:
                    installed = False
            row = _DownloadRow(self, model_id, label,
                               float(size_mb) if size_mb else None, installed)
            self._model_rows[model_id] = row
            lay.addWidget(row)
        return box

    # ------------------------------------------------------------------
    # (6) export / import settings
    # ------------------------------------------------------------------
    def _build_transfer_card(self, parent: QWidget) -> QWidget:
        box = QGroupBox(tr("settings.transfer.box", "Backup / restore settings"), parent)
        row = QHBoxLayout(box)
        b_export = QPushButton(tr("settings.export", "Export Settings"), box)
        b_export.clicked.connect(self._export_settings)
        row.addWidget(b_export)
        b_import = QPushButton(tr("settings.import", "Import Settings"), box)
        b_import.clicked.connect(self._import_settings)
        row.addWidget(b_import)
        row.addStretch(1)
        return box

    def _export_settings(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("settings.export", "Export Settings"))
        lay = QVBoxLayout(dlg)
        chk = QCheckBox(tr("settings.export.include_keys",
                           "Include API keys (plaintext) / បញ្ចូល API keys"), dlg)
        lay.addWidget(chk)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec() != QDialog.Accepted:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("settings.export", "Export Settings"),
            "recapstudio_settings.json", "JSON (*.json);;All files (*.*)")
        if not path:
            return
        try:
            self.ctx.config.export_settings(path, include_keys=chk.isChecked())
        except Exception as exc:
            QMessageBox.warning(self, tr("settings.export", "Export Settings"),
                                _err_text(exc))
            return
        QMessageBox.information(self, tr("settings.export", "Export Settings"),
                                tr("settings.export.done", "Settings exported."))

    def _import_settings(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("settings.import", "Import Settings"), "",
            "JSON (*.json);;All files (*.*)")
        if not path:
            return
        try:
            left_out = self.ctx.config.import_settings(path)
        except Exception as exc:
            QMessageBox.warning(self, tr("settings.import", "Import Settings"),
                                _err_text(exc))
            return
        text = tr("settings.import.restart",
                  "Settings imported. Please restart the app to apply them.")
        if left_out:
            text += "\n\n" + tr(
                "settings.import.left_out", "Not on this PC, so left out (your own folders "
                "stay):") + "\n" + "\n".join(left_out)
        QMessageBox.information(self, tr("settings.import", "Import Settings"), text)
        for card in self.cards.values():
            card.reload_keys()
        self._load_routes()
        self.refresh_usage()
