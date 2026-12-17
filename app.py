"""ArduPlane Fixed-Wing Log Tuner — Clean Cross-Platform Native UI (PySide6 + PyQtGraph)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from analyzers.attitude_pid import analyze_attitude_pid
from analyzers.common import (
    FullLogBundle,
    StageResult,
    airborne_mask,
    load_full_bundle,
    mode_mask,
    populate_log_diffs,
)
from analyzers.tecs_nav import analyze_tecs_and_l1
from analyzers.vibe_notch import analyze_vibe_notch
from tecs_analyzer import (
    AnalysisReport,
    ParamRecommendation,
    _normalize_throttle,
    export_param_file,
)

MODE_NAMES = {
    0: ("MANUAL", "#64748b"),
    1: ("CIRCLE", "#0ea5e9"),
    2: ("STAB", "#3b82f6"),
    3: ("TRAIN", "#6366f1"),
    4: ("ACRO", "#8b5cf6"),
    5: ("FBWA", "#22c55e"),
    6: ("FBWB", "#10b981"),
    7: ("CRUISE", "#14b8a6"),
    8: ("AUTOTUNE", "#f59e0b"),
    10: ("AUTO", "#eab308"),
    11: ("RTL", "#f97316"),
    12: ("LOITER", "#06b6d4"),
    14: ("LAND", "#ef4444"),
    15: ("GUIDED", "#a855f7"),
}

SEG_OPTIONS = [
    ("vibe", "Vibe", "#94a3b8"),
    ("pid", "PIDs", "#f59e0b"),
    ("cruise", "Cruise", "#10b981"),
    ("climb", "Climb", "#3b82f6"),
    ("sink", "Glide", "#06b6d4"),
    ("turn", "Turns", "#a855f7"),
    ("l1", "Auto/L1", "#eab308"),
    ("land", "Land", "#ef4444"),
]
SEG_COLORS = {k: (lbl, col) for k, lbl, col in SEG_OPTIONS}

CHANNELS = {
    "ATT": ["ATT.Roll", "ATT.Pitch", "ATT.DesRoll", "ATT.DesPitch"],
    "CTUN": ["CTUN.ThO"],
    "PIDP": ["PIDP.Tar", "PIDP.Act", "PIDP.P", "PIDP.I"],
    "PIDR": ["PIDR.Tar", "PIDR.Act", "PIDR.P"],
    "TECS": ["TECS.h", "TECS.hdem", "TECS.dh", "TECS.sp", "TECS.spdem"],
    "VIBE": ["VIBE.VibeX", "VIBE.VibeY", "VIBE.VibeZ"],
    "RCOU": ["RCOU.C1", "RCOU.C2"],
}


def _calc_param_metric(b: FullLogBundle, param_name: str) -> Tuple[np.ndarray, np.ndarray, float, str]:
    if param_name.startswith("INS_"):
        m = airborne_mask(b, b.vibe_t)
        t = b.vibe_t[m] if np.any(m) else b.vibe_t
        dev = np.maximum(b.vibe_x[m], np.maximum(b.vibe_y[m], b.vibe_z[m])) if np.any(m) else b.vibe_z
        return t, dev, float(np.percentile(dev, 95)) if dev.size else 0.0, "Vibe p95 (m/s^2)"
    if param_name.startswith("RLL_RATE_") and b.pidr_t.size > 0:
        m = airborne_mask(b, b.pidr_t) & (~mode_mask(b, b.pidr_t, {0}))
        t = b.pidr_t[m] if np.any(m) else b.pidr_t
        dev = (b.pidr_act[m] - b.pidr_tar[m]) if np.any(m) else (b.pidr_act - b.pidr_tar)
        if param_name == "RLL_RATE_FF" and np.any(m):
            act_m = (np.abs(b.pidr_tar[m]) > 15.0) & ((b.pidr_tar[m] * b.pidr_act[m]) > 0.0)
            if np.sum(act_m) >= 5:
                return t, dev, float(np.median(b.pidr_act[m][act_m] / b.pidr_tar[m][act_m])), "Act/Tar"
        return t, dev, float(np.sqrt(np.mean(dev ** 2))), "RollRate RMS (deg/s)"
    if param_name.startswith("PTCH_RATE_") and b.pidp_t.size > 0:
        m = airborne_mask(b, b.pidp_t) & (~mode_mask(b, b.pidp_t, {0}))
        t = b.pidp_t[m] if np.any(m) else b.pidp_t
        dev = (b.pidp_act[m] - b.pidp_tar[m]) if np.any(m) else (b.pidp_act - b.pidp_tar)
        if param_name == "PTCH_RATE_FF" and np.any(m):
            act_m = (np.abs(b.pidp_tar[m]) > 10.0) & ((b.pidp_tar[m] * b.pidp_act[m]) > 0.0)
            if np.sum(act_m) >= 5:
                return t, dev, float(np.median(b.pidp_act[m][act_m] / b.pidp_tar[m][act_m])), "Act/Tar"
        return t, dev, float(np.sqrt(np.mean(dev ** 2))), "PitchRate RMS (deg/s)"
    if param_name == "PTCH_TRIM_DEG" and b.att_t.size > 0:
        m = airborne_mask(b, b.att_t) & (np.abs(b.roll) < 8.0)
        t = b.att_t[m] if np.any(m) else b.att_t
        dev = (b.des_pitch[m] - b.pitch[m]) if np.any(m) else (b.des_pitch - b.pitch)
        return t, dev, float(np.median(dev)), "PitchGap (deg)"
    if param_name == "CG_TRIM_CHECK" and b.pidp_t.size > 0:
        m = airborne_mask(b, b.pidp_t) & mode_mask(b, b.pidp_t, {5, 6, 7, 10, 11, 12})
        t = b.pidp_t[m] if np.any(m) else b.pidp_t
        dev = b.pidp_i[m] if np.any(m) else b.pidp_i
        return t, dev, float(np.median(dev)), "PIDP.I"
    if param_name == "CG_RCOU_CHECK" and b.rcou_t.size > 0:
        t = b.rcou_t
        dev = b.rcou_c[:, 1] - b.params.get("SERVO2_TRIM", 1500.0)
        return t, dev, float(np.median(dev)), "PWM Offset (us)"
    if param_name.startswith("NAVL1_") and b.ntun_t.size > 0:
        return b.ntun_t, b.xtrack, float(np.sqrt(np.mean(b.xtrack ** 2))), "Xtrack RMS (m)"
    if b.tecs_t.size > 0:
        t = b.tecs_t
        if param_name in ("TECS_CLMB_MAX", "TECS_SINK_MAX", "TECS_SINK_MIN"):
            dev = b.dh - b.dhdem
            return t, dev, float(np.sqrt(np.mean(dev ** 2))), "dh RMS (m/s)"
        if param_name in ("TECS_RLL2THR", "ARSPD_FBW_MIN", "ARSPD_FBW_MAX", "AIRSPEED_CRUISE", "ARSPD_RATIO"):
            dev = b.sp - b.spdem
            return t, dev, float(np.sqrt(np.mean(dev ** 2))), "Spd RMS (m/s)"
        dev = b.h - b.hdem
        return t, dev, float(np.sqrt(np.mean(dev ** 2))), "Alt RMS (m)"
    return np.array([]), np.array([]), 0.0, ""


class TaggedParam:
    def __init__(self, category: str, rec: ParamRecommendation) -> None:
        self.category = category
        self.rec = rec


class LogLoaderThread(QThread):
    finished_ok = Signal(object, list, dict, list, list)
    failed = Signal(str)

    def __init__(self, paths: List[str]) -> None:
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        try:
            bundle = load_full_bundle(self.paths)
            per_log_bundles: List[Tuple[str, FullLogBundle]] = []
            per_log_measured: Dict[str, str] = {}
            perf_lines: List[str] = []

            if len(self.paths) > 1:
                all_names = set()
                for idx, p in enumerate(self.paths):
                    sb = load_full_bundle([p])
                    per_log_bundles.append((Path(p).name, sb))
                    r1 = analyze_vibe_notch(sb)
                    r2 = analyze_attitude_pid(sb)
                    r3, _ = analyze_tecs_and_l1(sb)
                    all_names.update(r.name for r in (r1.recommendations + r2.recommendations + r3.recommendations))
                    v_max = max(
                        r1.metrics.get("vibe_x_p95", float("nan")),
                        r1.metrics.get("vibe_y_p95", float("nan")),
                        r1.metrics.get("vibe_z_p95", float("nan")),
                    )
                    perf_lines.append(
                        f"F{idx + 1} ({Path(p).name}): Vibe={v_max:.1f} | "
                        f"RollRMS={r2.metrics.get('roll_rms_deg', float('nan')):.1f}deg | "
                        f"PitchRMS={r2.metrics.get('pitch_rms_deg', float('nan')):.1f}deg | "
                        f"AltRMS={r3.metrics.get('h_rms_m', float('nan')):.2f}m | "
                        f"XT_RMS={r3.metrics.get('xtrack_rms_m', float('nan')):.1f}m"
                    )
                for nm in all_names:
                    parts, vals, lbl_name = [], [], ""
                    for li, (_ln, sb) in enumerate(per_log_bundles):
                        dt, _dv, val, lbl = _calc_param_metric(sb, nm)
                        if dt.size > 0:
                            parts.append(f"F{li + 1}:{val:.2f}")
                            vals.append(val)
                            lbl_name = lbl.split(" ")[0]
                    if len(vals) >= 2:
                        per_log_measured[nm] = f"{lbl_name}: {' -> '.join(parts)} ({vals[-1] - vals[0]:+.2f})"
                    elif parts:
                        per_log_measured[nm] = f"{lbl_name}: {parts[0]}"

            self.finished_ok.emit(bundle, per_log_bundles, per_log_measured, perf_lines, self.paths)
        except Exception as exc:
            self.failed.emit(str(exc))


def _apply_theme(qt_app: QApplication, dark: bool = True) -> None:
    qt_app.setStyle("Fusion")
    pal = QPalette()
    if dark:
        pal.setColor(QPalette.Window, QColor("#16181d"))
        pal.setColor(QPalette.WindowText, QColor("#e5e7eb"))
        pal.setColor(QPalette.Base, QColor("#111317"))
        pal.setColor(QPalette.AlternateBase, QColor("#1a1d24"))
        pal.setColor(QPalette.ToolTipBase, QColor("#1e2128"))
        pal.setColor(QPalette.ToolTipText, QColor("#f3f4f6"))
        pal.setColor(QPalette.Text, QColor("#e5e7eb"))
        pal.setColor(QPalette.Button, QColor("#232730"))
        pal.setColor(QPalette.ButtonText, QColor("#e5e7eb"))
        pal.setColor(QPalette.Highlight, QColor("#2563eb"))
        pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
        qt_app.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #16181d; color: #e5e7eb; }
            QLabel { background-color: transparent; color: #e5e7eb; }
            QCheckBox { background-color: transparent; color: #e5e7eb; spacing: 6px; }
            QPushButton { background-color: #232730; border: 1px solid #353b48; border-radius: 6px; padding: 5px 12px; font-weight: 600; color: #e5e7eb; }
            QPushButton:hover { border-color: #38bdf8; background-color: #2a2f3a; }
            QPushButton:disabled { color: #6b7280; background-color: #1a1d24; }
            QPushButton#primary { background-color: #2563eb; border-color: #2563eb; color: #ffffff; }
            QPushButton#primary:hover { background-color: #1d4ed8; }
            QPushButton#catActive { background-color: #2563eb; border-color: #2563eb; color: #ffffff; }
            QTabWidget::pane { border: 1px solid #2b303b; border-radius: 6px; background-color: #16181d; }
            QTabBar::tab { background-color: #1d2027; color: #9ca3af; padding: 8px 16px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 3px; font-weight: 600; }
            QTabBar::tab:selected { background-color: #2563eb; color: #ffffff; }
            QComboBox, QDoubleSpinBox { background-color: #111317; border: 1px solid #353b48; border-radius: 5px; padding: 4px 8px; color: #e5e7eb; }
            QComboBox QAbstractItemView { background-color: #1d2027; color: #e5e7eb; selection-background-color: #2563eb; selection-color: #ffffff; }
            QTableWidget, QTreeWidget { background-color: #111317; alternate-background-color: #1a1d24; color: #e5e7eb; gridline-color: #2b303b; border: 1px solid #2b303b; }
            QHeaderView::section { background-color: #1d2027; color: #cbd5e1; padding: 6px; border: 1px solid #2b303b; font-weight: 600; }
            QSplitter::handle { background-color: #2b303b; }
            """
        )
        pg.setConfigOption("background", "#111317")
        pg.setConfigOption("foreground", "#cbd5e1")
    else:
        pal.setColor(QPalette.Window, QColor("#f4f6f9"))
        pal.setColor(QPalette.WindowText, QColor("#0f172a"))
        pal.setColor(QPalette.Base, QColor("#ffffff"))
        pal.setColor(QPalette.AlternateBase, QColor("#f8fafc"))
        pal.setColor(QPalette.ToolTipBase, QColor("#ffffff"))
        pal.setColor(QPalette.ToolTipText, QColor("#0f172a"))
        pal.setColor(QPalette.Text, QColor("#0f172a"))
        pal.setColor(QPalette.Button, QColor("#e2e8f0"))
        pal.setColor(QPalette.ButtonText, QColor("#0f172a"))
        pal.setColor(QPalette.Highlight, QColor("#2563eb"))
        pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
        qt_app.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #f4f6f9; color: #0f172a; }
            QLabel { background-color: transparent; color: #0f172a; }
            QCheckBox { background-color: transparent; color: #0f172a; spacing: 6px; }
            QPushButton { background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 5px 12px; font-weight: 600; color: #0f172a; }
            QPushButton:hover { border-color: #2563eb; background-color: #eff6ff; }
            QPushButton:disabled { color: #94a3b8; background-color: #f1f5f9; }
            QPushButton#primary { background-color: #2563eb; border-color: #2563eb; color: #ffffff; }
            QPushButton#primary:hover { background-color: #1d4ed8; }
            QPushButton#catActive { background-color: #2563eb; border-color: #2563eb; color: #ffffff; }
            QTabWidget::pane { border: 1px solid #cbd5e1; border-radius: 6px; background-color: #ffffff; }
            QTabBar::tab { background-color: #e2e8f0; color: #475569; padding: 8px 16px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 3px; font-weight: 600; }
            QTabBar::tab:selected { background-color: #2563eb; color: #ffffff; }
            QComboBox, QDoubleSpinBox { background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 5px; padding: 4px 8px; color: #0f172a; }
            QComboBox QAbstractItemView { background-color: #ffffff; color: #0f172a; selection-background-color: #2563eb; selection-color: #ffffff; }
            QTableWidget, QTreeWidget { background-color: #ffffff; alternate-background-color: #f8fafc; color: #0f172a; gridline-color: #e2e8f0; border: 1px solid #cbd5e1; }
            QHeaderView::section { background-color: #f1f5f9; color: #0f172a; padding: 6px; border: 1px solid #cbd5e1; font-weight: 600; }
            QSplitter::handle { background-color: #cbd5e1; }
            """
        )
        pg.setConfigOption("background", "#ffffff")
        pg.setConfigOption("foreground", "#0f172a")
    qt_app.setPalette(pal)
    pg.setConfigOptions(antialias=False)


class TimelineViewBox(pg.ViewBox):
    """Left-drag selects a time range when Select mode is active."""

    def __init__(self, on_select, is_select_mode, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._on_select = on_select
        self._is_select_mode = is_select_mode

    def mouseDragEvent(self, ev, axis=None) -> None:
        if ev.button() == Qt.LeftButton and self._is_select_mode():
            ev.accept()
            x0 = self.mapSceneToView(ev.buttonDownScenePos()).x()
            x1 = self.mapSceneToView(ev.scenePos()).x()
            self._on_select(min(x0, x1), max(x0, x1))
            return
        super().mouseDragEvent(ev, axis=axis)


class FlightTestTunerWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ArduPlane Flight-Test Log Tuner")
        self.resize(1380, 860)

        self._paths: List[str] = []
        self._bundle: Optional[FullLogBundle] = None
        self._per_log_bundles: List[Tuple[str, FullLogBundle]] = []
        self._stages: Dict[str, StageResult] = {}
        self._tecs_report: Optional[AnalysisReport] = None
        self._tagged_params: List[TaggedParam] = []
        self._per_log_measured: Dict[str, str] = {}
        self._visible_params: List[TaggedParam] = []
        self._selected_param_name: Optional[str] = None
        self._filter_cat: str = "All"
        self._seg_overrides: Dict[Tuple[int, str], Tuple[float, float]] = {}
        self._phase_list: List[Tuple[float, float, str]] = []
        self._plotted_channels: List[str] = []
        self._loader: Optional[LogLoaderThread] = None
        self._dark_mode: bool = True
        self._tl_regions: List[pg.LinearRegionItem] = []
        self._syncing_region: bool = False

        self._build_ui()
        self._apply_widget_styles()

    def _tc(self) -> Dict[str, str]:
        if self._dark_mode:
            return {
                "text": "#e5e7eb", "muted": "#94a3b8", "accent": "#38bdf8",
                "good": "#22c55e", "warn": "#f59e0b", "bad": "#ef4444",
                "card": "#1d2027", "border": "#353b48", "plot_bg": "#111317",
                "plot_fg": "#cbd5e1", "leg_bg": "#1d2027", "leg_border": "#353b48",
            }
        return {
            "text": "#0f172a", "muted": "#475569", "accent": "#2563eb",
            "good": "#15803d", "warn": "#b45309", "bad": "#b91c1c",
            "card": "#ffffff", "border": "#cbd5e1", "plot_bg": "#ffffff",
            "plot_fg": "#0f172a", "leg_bg": "#f8fafc", "leg_border": "#cbd5e1",
        }

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Clean Top Bar
        top = QHBoxLayout()
        top.setSpacing(8)
        self.open_btn = QPushButton("Open .bin Logs")
        self.open_btn.setObjectName("primary")
        self.open_btn.clicked.connect(lambda: self._on_open(False))
        top.addWidget(self.open_btn)

        self.add_btn = QPushButton("Add Logs")
        self.add_btn.setEnabled(False)
        self.add_btn.clicked.connect(lambda: self._on_open(True))
        top.addWidget(self.add_btn)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setEnabled(False)
        self.clear_btn.clicked.connect(self._on_clear)
        top.addWidget(self.clear_btn)

        self.path_lbl = QLabel("No logs loaded")
        top.addWidget(self.path_lbl, 1)

        self.theme_btn = QPushButton("Light Mode")
        self.theme_btn.clicked.connect(self._toggle_theme)
        top.addWidget(self.theme_btn)

        self.export_btn = QPushButton("Export .param")
        self.export_btn.setObjectName("primary")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._on_export)
        top.addWidget(self.export_btn)
        root.addLayout(top)

        # Gate Status Strip
        gates = QHBoxLayout()
        gates.setSpacing(8)
        self._gate_lbls: Dict[str, QLabel] = {}
        for sid, title in (("vibe", "1. Vibe"), ("pid", "2. PIDs & CG"), ("tecs", "3. L1 & TECS")):
            lbl = QLabel(f"{title}: --")
            gates.addWidget(lbl)
            self._gate_lbls[sid] = lbl
        self.verdict_lbl = QLabel("Open one or more .bin logs to inspect timeline, parameters, and auto-land.")
        gates.addWidget(self.verdict_lbl, 1)
        root.addLayout(gates)

        # 3 Clean Tabs
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self._build_timeline_tab()
        self._build_params_tab()
        self._build_autoland_tab()

    def _build_timeline_tab(self) -> None:
        page = QWidget()
        self.tabs.addTab(page, "1. Timeline & Channels")
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(6)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        ctrl.addWidget(QLabel("Log:"))
        self.log_combo = QComboBox()
        self.log_combo.addItem("All Logs (Combined)")
        self.log_combo.setMinimumWidth(200)
        self.log_combo.currentIndexChanged.connect(self._draw_timeline)
        ctrl.addWidget(self.log_combo)

        ctrl.addWidget(QLabel("Phase:"))
        self.phase_combo = QComboBox()
        self.phase_combo.setMinimumWidth(190)
        self.phase_combo.currentIndexChanged.connect(self._on_phase_combo)
        ctrl.addWidget(self.phase_combo)

        self.sel_mode_btn = QPushButton("Select: ON")
        self.sel_mode_btn.setCheckable(True)
        self.sel_mode_btn.setChecked(True)
        self.sel_mode_btn.setObjectName("primary")
        self.sel_mode_btn.clicked.connect(self._on_sel_mode_toggle)
        ctrl.addWidget(self.sel_mode_btn)

        ctrl.addWidget(QLabel("Tag as:"))
        self.seg_combo = QComboBox()
        for key, lbl, _ in SEG_OPTIONS:
            self.seg_combo.addItem(lbl, key)
        ctrl.addWidget(self.seg_combo)

        tag_b = QPushButton("Apply Tag")
        tag_b.clicked.connect(lambda: self._tag_segment(self.seg_combo.currentData()))
        ctrl.addWidget(tag_b)

        reset_b = QPushButton("Reset Tags")
        reset_b.clicked.connect(self._reset_segments)
        ctrl.addWidget(reset_b)

        zoom_b = QPushButton("Reset Zoom")
        zoom_b.clicked.connect(self._reset_timeline_zoom)
        ctrl.addWidget(zoom_b)
        ctrl.addStretch(1)
        v.addLayout(ctrl)

        info_row = QHBoxLayout()
        self.span_lbl = QLabel("Selection: --")
        info_row.addWidget(self.span_lbl)
        self.tl_cursor_lbl = QLabel("Left-drag on graph to select range | Scroll to zoom")
        info_row.addWidget(self.tl_cursor_lbl, 1)
        v.addLayout(info_row)

        split = QSplitter(Qt.Horizontal)
        v.addWidget(split, 1)

        self.tl_glw = pg.GraphicsLayoutWidget()
        split.addWidget(self.tl_glw)

        side = QWidget()
        side.setMaximumWidth(230)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(6, 0, 0, 0)
        sv.addWidget(QLabel("Log Channels"))
        self.ch_tree = QTreeWidget()
        self.ch_tree.setHeaderHidden(True)
        for grp, items in CHANNELS.items():
            parent = QTreeWidgetItem([grp])
            parent.setExpanded(grp in ("ATT", "TECS", "PIDP"))
            for ch in items:
                child = QTreeWidgetItem([ch.split(".")[1]])
                child.setData(0, Qt.UserRole, ch)
                child.setCheckState(0, Qt.Unchecked)
                parent.addChild(child)
            self.ch_tree.addTopLevelItem(parent)
        self.ch_tree.itemChanged.connect(self._on_channel_toggle)
        sv.addWidget(self.ch_tree)
        split.addWidget(side)
        split.setSizes([1120, 210])

    def _build_params_tab(self) -> None:
        page = QWidget()
        self.tabs.addTab(page, "2. Parameter Audit & 1-by-1")
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(6)

        self.perf_lbl = QLabel("")
        v.addWidget(self.perf_lbl)

        split = QSplitter(Qt.Horizontal)
        v.addWidget(split, 1)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)

        fbar = QHBoxLayout()
        self._cat_btns: Dict[str, QPushButton] = {}
        for cat in ("All", "Vibe", "PIDs & CG", "Airspeed", "TECS", "L1 Nav", "Land"):
            b = QPushButton(cat)
            if cat == "All":
                b.setObjectName("catActive")
            b.clicked.connect(lambda _chk=False, c=cat: self._set_cat(c))
            fbar.addWidget(b)
            self._cat_btns[cat] = b
        self.only_issues_chk = QCheckBox("Only Adjust / Check")
        self.only_issues_chk.stateChanged.connect(self._refresh_table)
        fbar.addWidget(self.only_issues_chk)
        fbar.addStretch(1)
        lv.addLayout(fbar)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Apply", "Parameter", "Status", "Curr", "Rec", "Param Diff", "Measured", "Evidence"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.Interactive)
        hdr.setStretchLastSection(True)
        for col, w in ((0, 48), (1, 130), (2, 68), (3, 62), (4, 62), (5, 100), (6, 125)):
            self.table.setColumnWidth(col, w)
        self.table.cellClicked.connect(self._on_table_click)
        lv.addWidget(self.table)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 0, 0, 0)

        nav = QHBoxLayout()
        prev_b = QPushButton("< Prev")
        prev_b.clicked.connect(lambda: self._step_param(-1))
        nav.addWidget(prev_b)
        next_b = QPushButton("Next >")
        next_b.clicked.connect(lambda: self._step_param(1))
        nav.addWidget(next_b)
        self.param_idx_lbl = QLabel("0 / 0")
        nav.addWidget(self.param_idx_lbl)
        self.param_title_lbl = QLabel("Select a parameter on the left.")
        nav.addWidget(self.param_title_lbl, 1)
        rv.addLayout(nav)

        self.param_guide_lbl = QLabel("")
        self.param_guide_lbl.setWordWrap(True)
        rv.addWidget(self.param_guide_lbl)

        self.p_glw = pg.GraphicsLayoutWidget()
        rv.addWidget(self.p_glw, 1)
        split.addWidget(right)
        split.setSizes([690, 650])

    def _build_autoland_tab(self) -> None:
        page = QWidget()
        self.tabs.addTab(page, "3. Auto-Land & Pseudo-Land")
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(6)

        calc = QHBoxLayout()
        self.land_dh = QDoubleSpinBox()
        self.land_dh.setRange(5, 500)
        self.land_dh.setValue(50.0)
        self.land_arspd = QDoubleSpinBox()
        self.land_arspd.setRange(5, 60)
        self.land_arspd.setValue(16.0)
        self.land_smax = QDoubleSpinBox()
        self.land_smax.setRange(0.2, 20)
        self.land_smax.setValue(3.0)
        self.land_base = QDoubleSpinBox()
        self.land_base.setRange(0, 1000)
        self.land_base.setValue(80.0)

        for lbl, sp in (
            ("Delta H (m):", self.land_dh),
            ("TECS_LAND_ARSPD (m/s):", self.land_arspd),
            ("TECS_SINK_MAX (m/s):", self.land_smax),
            ("Pseudo-Land Base (m):", self.land_base),
        ):
            calc.addWidget(QLabel(lbl))
            sp.valueChanged.connect(self._update_autoland_calc)
            calc.addWidget(sp)
        calc.addStretch(1)
        v.addLayout(calc)

        self.land_calc_lbl = QLabel("")
        v.addWidget(self.land_calc_lbl)
        self._update_autoland_calc()

        self.land_status_lbl = QLabel("Load a log with LAND mode (or tag Land on Tab 1) to inspect Auto-Land telemetry.")
        v.addWidget(self.land_status_lbl)

        self.land_glw = pg.GraphicsLayoutWidget()
        v.addWidget(self.land_glw, 1)

    def _apply_widget_styles(self) -> None:
        c = self._tc()
        self.path_lbl.setStyleSheet(f"color: {c['muted']}; font-family: Consolas, monospace;")
        self.verdict_lbl.setStyleSheet(f"color: {c['text']}; font-weight: 600; margin-left: 8px;")
        self.span_lbl.setStyleSheet(f"color: {c['accent']}; font-weight: 600;")
        self.tl_cursor_lbl.setStyleSheet(f"color: {c['muted']}; font-family: Consolas, monospace; font-size: 11px;")
        self.perf_lbl.setStyleSheet(f"color: {c['accent']}; font-family: Consolas, monospace;")
        self.param_title_lbl.setStyleSheet(f"color: {c['good']}; font-weight: 700; margin-left: 8px;")
        self.param_guide_lbl.setStyleSheet(
            f"background: {c['card']}; border-left: 3px solid {c['accent']}; padding: 6px 8px; color: {c['text']};"
        )
        self.land_calc_lbl.setStyleSheet(f"color: {c['good']}; font-family: Consolas, monospace;")
        self.land_status_lbl.setStyleSheet(f"color: {c['accent']}; font-weight: 600;")
        for glw in (self.tl_glw, self.p_glw, self.land_glw):
            glw.setBackground(c["plot_bg"])
        if self._stages:
            self._update_verdict()
        else:
            for lbl in self._gate_lbls.values():
                lbl.setStyleSheet(
                    f"background: {c['card']}; border: 1px solid {c['border']}; color: {c['text']}; "
                    "border-radius: 10px; padding: 3px 10px; font-weight: 700;"
                )
        if self._visible_params:
            self._refresh_table()

    def _style_plot(self, plot, title: str = "", y_label: str = "", x_label: str = "", legend: bool = True) -> None:
        c = self._tc()
        tick_font = QFont("Segoe UI", 9)
        lbl_style = {"color": c["plot_fg"], "font-size": "9pt", "font-family": "Segoe UI"}
        if title:
            plot.setTitle(title, color=c["plot_fg"], size="10pt")
        if y_label:
            plot.setLabel("left", y_label, **lbl_style)
        if x_label:
            plot.setLabel("bottom", x_label, **lbl_style)
        for ax_name in ("bottom", "left"):
            ax = plot.getAxis(ax_name)
            ax.setTickFont(tick_font)
            ax.setPen(pg.mkPen(c["border"], width=1))
            ax.setTextPen(pg.mkPen(c["plot_fg"]))
        plot.showGrid(x=True, y=True, alpha=0.22 if self._dark_mode else 0.30)
        plot.setClipToView(True)
        plot.setDownsampling(auto=True, mode="peak")
        if legend:
            leg = plot.addLegend(offset=(10, 10), brush=pg.mkBrush(c["leg_bg"]), pen=pg.mkPen(c["leg_border"]), labelTextColor=c["plot_fg"])
            leg.setLabelTextSize("9pt")

    def _update_autoland_calc(self) -> None:
        dh = self.land_dh.value()
        arspd = self.land_arspd.value()
        smax = self.land_smax.value()
        base = self.land_base.value()
        target_sink = 0.70 * smax
        glide = arspd / target_sink
        dist = dh * glide
        slope_deg = float(np.degrees(np.arctan2(target_sink, arspd)))
        entry = base + dh
        self.land_calc_lbl.setText(
            f"Target Sink={target_sink:.2f} m/s | Glide={glide:.2f}:1 (~{slope_deg:.1f} deg) | "
            f"Approach D={dist:.0f} m  ||  Pseudo-Land: LOITER_TO_ALT({entry:.0f}m) -> WP({entry:.0f}m, {dist:.0f}m out) -> LAND({base:.0f}m)"
        )

    def _on_open(self, append: bool) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Select ArduPlane .bin Logs", "", "DataFlash Logs (*.bin *.BIN);;All Files (*)")
        if paths:
            self.load_paths(paths, append=append)

    def load_paths(self, new_paths: List[str], append: bool = False) -> None:
        target = list(dict.fromkeys(self._paths + new_paths)) if append else list(new_paths)
        self.open_btn.setEnabled(False)
        self.add_btn.setEnabled(False)
        self.clear_btn.setEnabled(False)
        self.verdict_lbl.setText(f"Parsing {len(target)} log(s)...")
        self._loader = LogLoaderThread(target)
        self._loader.finished_ok.connect(self._on_loaded)
        self._loader.failed.connect(self._on_load_failed)
        self._loader.start()

    def _on_load_failed(self, err: str) -> None:
        self.open_btn.setEnabled(True)
        self.verdict_lbl.setText("Load failed.")
        QMessageBox.critical(self, "Log Load Error", err)

    def _on_loaded(self, bundle: FullLogBundle, per_log_bundles: list, per_log_measured: dict, perf_lines: list, paths: list) -> None:
        self._paths = paths
        self._bundle = bundle
        self._per_log_bundles = per_log_bundles
        self._per_log_measured = per_log_measured
        self.perf_lbl.setText("   ||   ".join(perf_lines))
        self.path_lbl.setText(" | ".join(Path(p).name for p in paths))

        self.log_combo.blockSignals(True)
        self.log_combo.clear()
        self.log_combo.addItem("All Logs (Combined)")
        for idx, p in enumerate(paths):
            self.log_combo.addItem(f"Log {idx + 1}: {Path(p).name}")
        self.log_combo.blockSignals(False)

        self.open_btn.setEnabled(True)
        self.add_btn.setEnabled(True)
        self.clear_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self._run_all_stages()

    def _on_clear(self) -> None:
        self._paths.clear()
        self._bundle = None
        self._per_log_bundles.clear()
        self._stages.clear()
        self._tagged_params.clear()
        self._per_log_measured.clear()
        self._visible_params.clear()
        self._selected_param_name = None
        self._seg_overrides.clear()
        self._tl_regions.clear()
        self.path_lbl.setText("No logs loaded")
        self.perf_lbl.setText("")
        self.log_combo.clear()
        self.log_combo.addItem("All Logs (Combined)")
        self.phase_combo.clear()
        self.table.setRowCount(0)
        self.tl_glw.clear()
        self.p_glw.clear()
        self.land_glw.clear()
        self.add_btn.setEnabled(False)
        self.clear_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.verdict_lbl.setText("Open one or more .bin logs to inspect timeline, parameters, and auto-land.")

    def _merged_seg_overrides(self) -> Dict[str, List[Tuple[float, float]]]:
        merged: Dict[str, List[Tuple[float, float]]] = {}
        for (_lidx, seg_key), span in self._seg_overrides.items():
            merged.setdefault(seg_key, []).append(span)
        return merged

    def _run_all_stages(self) -> None:
        if self._bundle is None:
            return
        ov = self._merged_seg_overrides()
        s1 = analyze_vibe_notch(self._bundle, ov.get("vibe"))
        s2 = analyze_attitude_pid(self._bundle, ov.get("pid"))
        s3, report = analyze_tecs_and_l1(self._bundle, ov)
        self._stages = {"vibe": s1, "pid": s2, "tecs": s3}
        self._tecs_report = report

        tagged: List[TaggedParam] = []
        for r in s1.recommendations:
            tagged.append(TaggedParam("Vibe", r))
        for r in s2.recommendations:
            tagged.append(TaggedParam("Airspeed" if r.name.startswith("ARSPD_") else "PIDs & CG", r))
        for r in s3.recommendations:
            cat = "L1 Nav" if r.name.startswith("NAVL1_") else "Airspeed" if r.name.startswith("AIRSPEED_") else "Land" if r.name.startswith("TECS_LAND_") else "TECS"
            tagged.append(TaggedParam(cat, r))
        self._tagged_params = tagged
        populate_log_diffs([tp.rec for tp in self._tagged_params], self._bundle.per_log_params)
        for tp in self._tagged_params:
            if tp.rec.name not in self._per_log_measured:
                dt, _dv, val, lbl = _calc_param_metric(self._bundle, tp.rec.name)
                if dt.size > 0:
                    self._per_log_measured[tp.rec.name] = f"{lbl}={val:.2f}"

        self._update_verdict()
        self._draw_timeline()
        self._refresh_table()
        self._draw_autoland_tab()
        if self._selected_param_name:
            self._draw_param_graph(self._selected_param_name)
        elif self._visible_params:
            self._selected_param_name = self._visible_params[0].rec.name
            self._draw_param_graph(self._selected_param_name)

    def _update_verdict(self) -> None:
        c = self._tc()
        colors = {"PASS": c["good"], "WARN": c["warn"], "FAIL": c["bad"], "NO_DATA": c["muted"]}
        names = {"vibe": "1. Vibe", "pid": "2. PIDs & CG", "tecs": "3. L1 & TECS"}
        for sid, lbl in self._gate_lbls.items():
            st = self._stages[sid].gate_status
            col = colors.get(st, c["text"])
            lbl.setText(f"{names[sid]}: {st}")
            lbl.setStyleSheet(f"background: {c['card']}; border: 1px solid {col}; color: {col}; border-radius: 10px; padding: 3px 10px; font-weight: 700;")

        blocker = next((self._stages[s] for s in ("vibe", "pid", "tecs") if self._stages[s].gate_status == "FAIL"), None)
        warn = next((self._stages[s] for s in ("vibe", "pid", "tecs") if self._stages[s].gate_status == "WARN"), None)
        if blocker:
            self.verdict_lbl.setText(f"STOP AT {blocker.title.upper()}: {blocker.headline} -> {blocker.next_action}")
        elif warn:
            self.verdict_lbl.setText(f"{warn.title}: {warn.headline} -> {warn.next_action}")
        else:
            self.verdict_lbl.setText("ALL STAGES PASS — Aircraft tune looks clean.")

    def _on_channel_toggle(self, item: QTreeWidgetItem) -> None:
        ch = item.data(0, Qt.UserRole)
        if not ch:
            return
        if item.checkState(0) == Qt.Checked:
            if ch not in self._plotted_channels:
                self._plotted_channels.append(ch)
        elif ch in self._plotted_channels:
            self._plotted_channels.remove(ch)
        if self._bundle is not None:
            self._draw_timeline()

    def _get_channel_series(self, b: FullLogBundle, key: str) -> Tuple[np.ndarray, np.ndarray]:
        mapping = {
            "ATT.Roll": (b.att_t, b.roll), "ATT.Pitch": (b.att_t, b.pitch),
            "ATT.DesRoll": (b.att_t, b.des_roll), "ATT.DesPitch": (b.att_t, b.des_pitch),
            "CTUN.ThO": (b.ctun_t, b.ctun_tho * 100.0),
            "PIDP.Tar": (b.pidp_t, b.pidp_tar), "PIDP.Act": (b.pidp_t, b.pidp_act),
            "PIDP.P": (b.pidp_t, b.pidp_p), "PIDP.I": (b.pidp_t, b.pidp_i),
            "PIDR.Tar": (b.pidr_t, b.pidr_tar), "PIDR.Act": (b.pidr_t, b.pidr_act), "PIDR.P": (b.pidr_t, b.pidr_p),
            "TECS.h": (b.tecs_t, b.h), "TECS.hdem": (b.tecs_t, b.hdem),
            "TECS.dh": (b.tecs_t, b.dh), "TECS.sp": (b.tecs_t, b.sp), "TECS.spdem": (b.tecs_t, b.spdem),
            "VIBE.VibeX": (b.vibe_t, b.vibe_x), "VIBE.VibeY": (b.vibe_t, b.vibe_y), "VIBE.VibeZ": (b.vibe_t, b.vibe_z),
            "RCOU.C1": (b.rcou_t, b.rcou_c[:, 0] if b.rcou_c.size else np.array([])),
            "RCOU.C2": (b.rcou_t, b.rcou_c[:, 1] if b.rcou_c.size else np.array([])),
        }
        return mapping.get(key, (np.array([]), np.array([])))

    def _draw_timeline(self) -> None:
        self.tl_glw.clear()
        b = self._bundle
        if b is None:
            return

        sel_idx = self.log_combo.currentIndex() - 1
        if 0 <= sel_idx < len(b.log_ranges):
            t_win_start, t_win_end, _ = b.log_ranges[sel_idx]
            t_shift = t_win_start
        else:
            t_win_start = 0.0
            t_win_end = float(b.log_ranges[-1][1]) if b.log_ranges else (float(b.tecs_t[-1]) if b.tecs_t.size else 1.0)
            t_shift = 0.0

        is_sel = lambda: self.sel_mode_btn.isChecked()
        p1 = self.tl_glw.addPlot(row=0, col=0, viewBox=TimelineViewBox(self._set_tl_selection, is_sel))
        p2 = self.tl_glw.addPlot(row=1, col=0, viewBox=TimelineViewBox(self._set_tl_selection, is_sel))
        p3 = self.tl_glw.addPlot(row=2, col=0, viewBox=TimelineViewBox(self._set_tl_selection, is_sel))
        p2.setXLink(p1)
        p3.setXLink(p1)
        self._tl_p1 = p1
        self._style_plot(p1, title="Altitude & Flight Modes", y_label="Alt (m)")
        self._style_plot(p2, title="Airspeed", y_label="Airspeed (m/s)")
        self._style_plot(p3, title="Throttle", y_label="Throttle (%)", x_label="" if self._plotted_channels else "Flight Time (s)")

        if b.baro_t.size > 0:
            bm = (b.baro_t >= t_win_start) & (b.baro_t <= t_win_end)
            p1.plot(b.baro_t[bm] - t_shift, b.baro_alt[bm], pen=pg.mkPen("#38bdf8", width=1.5), name="Baro Alt (m)")
        elif b.tecs_t.size > 0:
            tm = (b.tecs_t >= t_win_start) & (b.tecs_t <= t_win_end)
            p1.plot(b.tecs_t[tm] - t_shift, b.h[tm], pen=pg.mkPen("#38bdf8", width=1.5), name="TECS h (m)")

        if b.arsp_t.size > 0:
            am = (b.arsp_t >= t_win_start) & (b.arsp_t <= t_win_end)
            p2.plot(b.arsp_t[am] - t_shift, b.airspeed[am], pen=pg.mkPen("#8b5cf6", width=1.5), name="Airspeed (m/s)")
        elif b.tecs_t.size > 0:
            tm = (b.tecs_t >= t_win_start) & (b.tecs_t <= t_win_end)
            p2.plot(b.tecs_t[tm] - t_shift, b.sp[tm], pen=pg.mkPen("#8b5cf6", width=1.5), name="TECS sp (m/s)")

        if b.ctun_t.size > 0:
            cm = (b.ctun_t >= t_win_start) & (b.ctun_t <= t_win_end)
            p3.plot(b.ctun_t[cm] - t_shift, b.ctun_tho[cm] * 100.0, pen=pg.mkPen("#22c55e", width=1.3), name="Throttle (%)")
        elif b.tecs_t.size > 0:
            tm = (b.tecs_t >= t_win_start) & (b.tecs_t <= t_win_end)
            p3.plot(b.tecs_t[tm] - t_shift, _normalize_throttle(b.th[tm]), pen=pg.mkPen("#22c55e", width=1.3), name="Throttle (%)")

        if self._plotted_channels:
            p4 = self.tl_glw.addPlot(row=3, col=0)
            p4.setXLink(p1)
            self._style_plot(p4, title="Selected Log Channels", y_label="Value", x_label="Flight Time (s)")
            cols = ["#38bdf8", "#f59e0b", "#22c55e", "#f472b6", "#a78bfa", "#ef4444"]
            for ci, ch in enumerate(self._plotted_channels):
                ct, cv = self._get_channel_series(b, ch)
                if ct.size > 0:
                    cm = (ct >= t_win_start) & (ct <= t_win_end)
                    if np.any(cm):
                        p4.plot(ct[cm] - t_shift, cv[cm], pen=pg.mkPen(cols[ci % len(cols)], width=1.4), name=ch)

        self._phase_list = []
        self.phase_combo.blockSignals(True)
        self.phase_combo.clear()
        y_top = float(np.max(b.baro_alt)) if b.baro_alt.size else (float(np.max(b.h)) if b.h.size else 100.0)
        win_len = max(1.0, t_win_end - t_win_start)
        if b.mode_t.size > 0:
            for i in range(b.mode_t.size):
                ms = max(t_win_start, float(b.mode_t[i]))
                me = min(t_win_end, float(b.mode_t[i + 1]) if i + 1 < b.mode_t.size else t_win_end)
                if me <= ms:
                    continue
                mnum = int(b.mode_nums[i])
                mname, mcol = MODE_NAMES.get(mnum, (f"M{mnum}", "#64748b"))
                self._phase_list.append((ms, me, mname))
                self.phase_combo.addItem(f"{mname} ({ms - t_shift:.1f}-{me - t_shift:.1f}s)")
                qc = QColor(mcol)
                qc.setAlpha(28)
                p1.addItem(pg.LinearRegionItem([ms - t_shift, me - t_shift], movable=False, brush=pg.mkBrush(qc), pen=pg.mkPen(None)))
                if (me - ms) > win_len * 0.025:
                    lbl_item = pg.TextItem(mname, color=mcol, anchor=(0.5, 0.0))
                    lbl_item.setFont(QFont("Segoe UI", 8, QFont.Bold))
                    lbl_item.setPos(((ms + me) / 2.0) - t_shift, y_top)
                    p1.addItem(lbl_item)
        self.phase_combo.blockSignals(False)

        spd_top = float(np.max(b.airspeed)) if b.airspeed.size else (float(np.max(b.sp)) if b.sp.size else 25.0)
        for (_lidx, seg_key), (s0, s1) in self._seg_overrides.items():
            if s1 < t_win_start or s0 > t_win_end:
                continue
            ds0, ds1 = max(s0, t_win_start) - t_shift, min(s1, t_win_end) - t_shift
            slbl, scol = SEG_COLORS.get(seg_key, (seg_key, "#22c55e"))
            qc = QColor(scol)
            qc.setAlpha(45)
            p2.addItem(pg.LinearRegionItem([ds0, ds1], movable=False, brush=pg.mkBrush(qc), pen=pg.mkPen(scol, width=1)))
            stxt = pg.TextItem(f"[{slbl}]", color=scol, anchor=(0.5, 0.0))
            stxt.setFont(QFont("Segoe UI", 8, QFont.Bold))
            stxt.setPos((ds0 + ds1) / 2.0, spd_top)
            p2.addItem(stxt)

        c = self._tc()
        if sel_idx < 0 and len(b.log_ranges) > 1:
            for l_idx, (ls, _, lname) in enumerate(b.log_ranges):
                if l_idx > 0:
                    p1.addItem(pg.InfiniteLine(pos=ls, angle=90, pen=pg.mkPen(c["muted"], style=Qt.DashLine, width=1)))
                ltxt = pg.TextItem(f"Log {l_idx + 1}: {lname}", color=c["text"], anchor=(0.0, 1.0))
                ltxt.setFont(QFont("Segoe UI", 8, QFont.Bold))
                ltxt.setPos(ls + 1.5, y_top * 0.85)
                p1.addItem(ltxt)

        self._tl_regions = []
        span_end = min(t_win_end - t_shift, max(5.0, win_len * 0.15))
        for p in (p1, p2, p3):
            reg = pg.LinearRegionItem([0.0, span_end], brush=pg.mkBrush(56, 189, 248, 38), pen=pg.mkPen("#38bdf8", width=1.6))
            reg.sigRegionChanged.connect(lambda _r, src=reg: self._on_region_moved(src))
            p.addItem(reg)
            self._tl_regions.append(reg)
        self.span_lbl.setText(f"Selection: 0.0s - {span_end:.1f}s")

        self._tl_vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(c["muted"], style=Qt.DotLine, width=1))
        p1.addItem(self._tl_vline, ignoreBounds=True)
        self._tl_proxy = pg.SignalProxy(p1.scene().sigMouseMoved, rateLimit=20, slot=self._on_tl_mouse_move)

    def _toggle_theme(self) -> None:
        self._dark_mode = not self._dark_mode
        qt_app = QApplication.instance()
        if qt_app is not None:
            _apply_theme(qt_app, dark=self._dark_mode)
            for w in qt_app.allWidgets():
                w.style().unpolish(w)
                w.style().polish(w)
                w.update()
        self.theme_btn.setText("Light Mode" if self._dark_mode else "Dark Mode")
        self._apply_widget_styles()
        if self._bundle is not None:
            self._draw_timeline()
            if self._selected_param_name:
                self._draw_param_graph(self._selected_param_name)
            self._draw_autoland_tab()

    def _reset_timeline_zoom(self) -> None:
        if hasattr(self, "_tl_p1") and self._tl_p1 is not None:
            self._tl_p1.autoRange()

    def _on_tl_mouse_move(self, evt) -> None:
        pos = evt[0]
        if hasattr(self, "_tl_p1") and self._tl_p1 is not None and self._tl_p1.sceneBoundingRect().contains(pos):
            mp = self._tl_p1.vb.mapSceneToView(pos)
            self._tl_vline.setPos(mp.x())
            self.tl_cursor_lbl.setText(f"Cursor: t = {mp.x():.2f} s  |  y = {mp.y():.2f}")

    def _on_sel_mode_toggle(self) -> None:
        on = self.sel_mode_btn.isChecked()
        self.sel_mode_btn.setText("Select: ON" if on else "Pan / Zoom")
        self.sel_mode_btn.setObjectName("primary" if on else "")
        self.sel_mode_btn.style().unpolish(self.sel_mode_btn)
        self.sel_mode_btn.style().polish(self.sel_mode_btn)

    def _set_tl_selection(self, x0: float, x1: float) -> None:
        if not self._tl_regions or self._syncing_region:
            return
        self._syncing_region = True
        try:
            for reg in self._tl_regions:
                reg.setRegion([x0, x1])
            self.span_lbl.setText(f"Selection: {x0:.1f}s - {x1:.1f}s")
        finally:
            self._syncing_region = False

    def _on_region_moved(self, src_reg: pg.LinearRegionItem) -> None:
        if self._syncing_region:
            return
        r0, r1 = src_reg.getRegion()
        self._set_tl_selection(r0, r1)

    def _on_phase_combo(self, idx: int) -> None:
        if 0 <= idx < len(self._phase_list) and self._tl_regions:
            ms, me, mname = self._phase_list[idx]
            sel_idx = self.log_combo.currentIndex() - 1
            t_shift = self._bundle.log_ranges[sel_idx][0] if (self._bundle and 0 <= sel_idx < len(self._bundle.log_ranges)) else 0.0
            self._set_tl_selection(ms - t_shift, me - t_shift)
            self.span_lbl.setText(f"Phase [{mname}]: {ms - t_shift:.1f}s - {me - t_shift:.1f}s")

    def _tag_segment(self, key: str) -> None:
        if self._bundle is None or not self._tl_regions:
            return
        r0, r1 = self._tl_regions[0].getRegion()
        sel_idx = self.log_combo.currentIndex() - 1
        t_shift = self._bundle.log_ranges[sel_idx][0] if 0 <= sel_idx < len(self._bundle.log_ranges) else 0.0
        self._seg_overrides[(sel_idx, key)] = (r0 + t_shift, r1 + t_shift)
        self._run_all_stages()

    def _reset_segments(self) -> None:
        sel_idx = self.log_combo.currentIndex() - 1
        if sel_idx < 0:
            self._seg_overrides.clear()
        else:
            for k in [k for k in self._seg_overrides if k[0] == sel_idx]:
                del self._seg_overrides[k]
        if self._bundle is not None:
            self._run_all_stages()

    def _set_cat(self, cat: str) -> None:
        self._filter_cat = cat
        for k, b in self._cat_btns.items():
            b.setObjectName("catActive" if k == cat else "")
            b.style().unpolish(b)
            b.style().polish(b)
        self._refresh_table()

    def _refresh_table(self) -> None:
        c = self._tc()
        only_issues = self.only_issues_chk.isChecked()
        self._visible_params = [
            tp for tp in self._tagged_params
            if (self._filter_cat == "All" or tp.category == self._filter_cat)
            and (not only_issues or tp.rec.status in ("Adjust", "Check", "CHANGE", "WARN", "CRITICAL", "FAIL"))
        ]
        self.table.setRowCount(len(self._visible_params))
        st_colors = {"OK": c["good"], "Adjust": c["warn"], "Check": c["warn"], "CHANGE": c["warn"], "WARN": c["warn"], "CRITICAL": c["bad"], "FAIL": c["bad"], "No Data": c["muted"]}
        for idx, tp in enumerate(self._visible_params):
            r = tp.rec
            chk = QTableWidgetItem("[x]" if r.apply else "[ ]")
            chk.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(idx, 0, chk)
            self.table.setItem(idx, 1, QTableWidgetItem(r.name))
            st_it = QTableWidgetItem(r.status)
            st_it.setTextAlignment(Qt.AlignCenter)
            st_it.setForeground(QColor(st_colors.get(r.status, c["text"])))
            self.table.setItem(idx, 2, st_it)
            self.table.setItem(idx, 3, QTableWidgetItem(f"{r.current:.3g}" if r.current is not None else "N/A"))
            self.table.setItem(idx, 4, QTableWidgetItem(f"{r.recommended:.3g}" if r.recommended is not None else "N/A"))
            self.table.setItem(idx, 5, QTableWidgetItem(r.log_diff))
            self.table.setItem(idx, 6, QTableWidgetItem(self._per_log_measured.get(r.name, "-")))
            self.table.setItem(idx, 7, QTableWidgetItem(r.reason))

    def _on_table_click(self, row: int, col: int) -> None:
        if not (0 <= row < len(self._visible_params)):
            return
        tp = self._visible_params[row]
        if col == 0:
            tp.rec.apply = not tp.rec.apply
            self.table.item(row, 0).setText("[x]" if tp.rec.apply else "[ ]")
        self._selected_param_name = tp.rec.name
        self._draw_param_graph(tp.rec.name)

    def _step_param(self, delta: int) -> None:
        if not self._visible_params:
            return
        cur_idx = next((i for i, tp in enumerate(self._visible_params) if tp.rec.name == self._selected_param_name), 0)
        new_idx = (cur_idx + delta) % len(self._visible_params)
        self.table.selectRow(new_idx)
        self._selected_param_name = self._visible_params[new_idx].rec.name
        self._draw_param_graph(self._selected_param_name)

    def _param_guide(self, param_name: str) -> Tuple[Optional[Tuple[float, float]], str]:
        if param_name.startswith("INS_"):
            return (0.0, 30.0), "GOOD: < 30 m/s^2, 0 clips | If > 30: balance props/motors or enable INS_HNTCH_ENABLE=1."
        if param_name in ("RLL_RATE_FF", "PTCH_RATE_FF"):
            return (-10.0, 10.0), "GOOD: Act/Tar ~ 0.90-1.10 | Sluggish (Act < Tar): INCREASE FF | Overshoot: DECREASE FF."
        if param_name.endswith("_D"):
            return (-5.0, 5.0), "GOOD: D-term std < 15 | Buzzing/noisy: DECREASE D or lower FLTD cutoff."
        if param_name == "PTCH_TRIM_DEG":
            return (-1.0, 1.0), "GOOD: DesPitch - Pitch gap within +-1 deg | Set PTCH_TRIM_DEG = actual level cruise Pitch."
        if param_name == "CG_TRIM_CHECK":
            return (-0.08, 0.08), "GOOD: Steady PIDP.I within +-0.08 | > +0.08 = Nose-heavy | < -0.08 = Tail-heavy."
        if param_name == "CG_RCOU_CHECK":
            return (-40.0, 40.0), "GOOD: Elevator within +-40 us of SERVO_TRIM | > +40 = Nose-heavy | < -40 = Tail-heavy."
        if param_name.endswith("_P"):
            return None, "GOOD: P smooth, Dmod=1.0 | Steady sine/sawtooth on P or Dmod < 0.95 -> DECREASE *_RATE_P by 15-20%."
        if param_name.startswith("NAVL1_"):
            return (-10.0, 10.0), "GOOD: Xtrack RMS < 10-12m | Wide turns: DECREASE NAVL1_PERIOD | S-turns: INCREASE NAVL1_PERIOD."
        if param_name in ("THR_CRUISE", "TECS_THR_DAMP"):
            return None, "GOOD: Steady throttle std < 8% | Hunting: INCREASE TECS_THR_DAMP | Set THR_CRUISE = level median."
        if param_name in ("TECS_CLMB_MAX", "TECS_SINK_MAX", "TECS_SINK_MIN"):
            return (-0.8, 0.8), "GOOD: dh tracks dhdem | CLMB_MAX = 85% full-thr climb; SINK_MAX = 90% idle sink."
        if param_name in ("TECS_PTCH_DAMP", "TECS_PITCH_MAX", "TECS_PITCH_MIN"):
            return (-3.0, 3.0), "GOOD: Smooth pitch demand | Phugoid wave: INCREASE TECS_PTCH_DAMP (+0.10-0.15)."
        if param_name == "TECS_RLL2THR":
            return (-1.5, 1.5), "GOOD: Turn Spd Err within +-1.5 m/s | Speed drops in turns: INCREASE TECS_RLL2THR."
        if param_name.startswith("ARSPD_") or param_name.startswith("AIRSPEED_"):
            return (-1.5, 1.5), "GOOD: Spd Err within +-1.5 m/s | Off from GPS circles: run ARSPD_AUTOCAL=1."
        return (-2.5, 2.5), "GOOD: Alt Err within +-2.5m | Sluggish: DECREASE TECS_TIME_CONST | Wavy: INCREASE PTCH_DAMP."

    def _draw_param_graph(self, param_name: str) -> None:
        self.p_glw.clear()
        b = self._bundle
        if b is None:
            return
        c = self._tc()
        tp = next((x for x in self._visible_params if x.rec.name == param_name), None)
        if tp is not None:
            idx = self._visible_params.index(tp)
            self.param_idx_lbl.setText(f"{idx + 1} / {len(self._visible_params)}")
            cur = f"{tp.rec.current:.3g}" if tp.rec.current is not None else "N/A"
            rv = f"{tp.rec.recommended:.3g}" if tp.rec.recommended is not None else "N/A"
            self.param_title_lbl.setText(f"{tp.rec.name} [{tp.rec.status}]  Curr={cur} -> Rec={rv}")
        good_band, guide = self._param_guide(param_name)
        self.param_guide_lbl.setText(guide)
        meas_str = self._per_log_measured.get(param_name, "")

        p1 = self.p_glw.addPlot(row=0, col=0)
        p2 = self.p_glw.addPlot(row=1, col=0)
        p2.setXLink(p1)
        self._style_plot(p1, title=f"{param_name} — Signal vs Target", y_label="Value")

        if param_name.startswith("INS_") and b.vibe_t.size > 0:
            m = airborne_mask(b, b.vibe_t)
            p1.plot(b.vibe_t[m], b.vibe_x[m], pen=pg.mkPen("#38bdf8", width=1.2), name="VibeX")
            p1.plot(b.vibe_t[m], b.vibe_y[m], pen=pg.mkPen("#a78bfa", width=1.2), name="VibeY")
            p1.plot(b.vibe_t[m], b.vibe_z[m], pen=pg.mkPen("#f59e0b", width=1.2), name="VibeZ")
        elif param_name.startswith("RLL_RATE_") and b.pidr_t.size > 0:
            m = airborne_mask(b, b.pidr_t) & (~mode_mask(b, b.pidr_t, {0}))
            if param_name.endswith("_P"):
                p1.plot(b.pidr_t[m], b.pidr_p[m], pen=pg.mkPen("#22c55e", width=1.3), name="PIDR.P")
                p1.plot(b.pidr_t[m], b.pidr_d[m], pen=pg.mkPen("#ef4444", width=1.2), name="PIDR.D")
            else:
                p1.plot(b.pidr_t[m], b.pidr_tar[m], pen=pg.mkPen(c["muted"], width=1.3, style=Qt.DashLine), name="PIDR.Tar")
                p1.plot(b.pidr_t[m], b.pidr_act[m], pen=pg.mkPen("#38bdf8", width=1.4), name="PIDR.Act")
        elif param_name.startswith("PTCH_RATE_") and b.pidp_t.size > 0:
            m = airborne_mask(b, b.pidp_t) & (~mode_mask(b, b.pidp_t, {0}))
            if param_name.endswith("_P"):
                p1.plot(b.pidp_t[m], b.pidp_p[m], pen=pg.mkPen("#22c55e", width=1.3), name="PIDP.P")
                p1.plot(b.pidp_t[m], b.pidp_d[m], pen=pg.mkPen("#ef4444", width=1.2), name="PIDP.D")
            else:
                p1.plot(b.pidp_t[m], b.pidp_tar[m], pen=pg.mkPen(c["muted"], width=1.3, style=Qt.DashLine), name="PIDP.Tar")
                p1.plot(b.pidp_t[m], b.pidp_act[m], pen=pg.mkPen("#38bdf8", width=1.4), name="PIDP.Act")
        elif param_name in ("PTCH_TRIM_DEG", "CG_TRIM_CHECK") and b.att_t.size > 0:
            m = airborne_mask(b, b.att_t) & (np.abs(b.roll) < 8.0)
            p1.plot(b.att_t[m], b.des_pitch[m], pen=pg.mkPen(c["muted"], width=1.3, style=Qt.DashLine), name="DesPitch")
            p1.plot(b.att_t[m], b.pitch[m], pen=pg.mkPen("#38bdf8", width=1.4), name="Pitch")
        elif param_name == "CG_RCOU_CHECK" and b.rcou_t.size > 0:
            p1.plot(b.rcou_t, b.rcou_c[:, 1], pen=pg.mkPen("#38bdf8", width=1.4), name="RCOU.C2")
            p1.plot(b.rcou_t, b.rcou_c[:, 3], pen=pg.mkPen("#f59e0b", width=1.2), name="RCOU.C4")
        elif param_name.startswith("NAVL1_") and b.ntun_t.size > 0:
            p1.plot(b.ntun_t, b.xtrack, pen=pg.mkPen("#38bdf8", width=1.4), name="Xtrack (m)")
        elif b.tecs_t.size > 0:
            if param_name in ("TECS_CLMB_MAX", "TECS_SINK_MAX", "TECS_SINK_MIN"):
                p1.plot(b.tecs_t, b.dhdem, pen=pg.mkPen(c["muted"], width=1.3, style=Qt.DashLine), name="dhdem")
                p1.plot(b.tecs_t, b.dh, pen=pg.mkPen("#22c55e", width=1.4), name="dh")
            elif param_name in ("TECS_RLL2THR", "ARSPD_FBW_MIN", "ARSPD_FBW_MAX", "AIRSPEED_CRUISE", "ARSPD_RATIO"):
                p1.plot(b.tecs_t, b.spdem, pen=pg.mkPen(c["muted"], width=1.3, style=Qt.DashLine), name="spdem")
                p1.plot(b.tecs_t, b.sp, pen=pg.mkPen("#8b5cf6", width=1.4), name="sp")
            elif param_name in ("THR_CRUISE", "TECS_THR_DAMP"):
                p1.plot(b.tecs_t, _normalize_throttle(b.th), pen=pg.mkPen("#22c55e", width=1.4), name="Throttle (%)")
            else:
                p1.plot(b.tecs_t, b.hdem, pen=pg.mkPen(c["muted"], width=1.3, style=Qt.DashLine), name="hdem")
                p1.plot(b.tecs_t, b.h, pen=pg.mkPen("#38bdf8", width=1.4), name="h")

        dt, dev, val, lbl = _calc_param_metric(b, param_name)
        self._style_plot(
            p2,
            title=f"Deviation / Error  |  {meas_str}" if meas_str else "Deviation / Error",
            y_label=f"{lbl}: {val:.3g}" if lbl else "Deviation",
            x_label="Time (s)",
            legend=False,
        )
        if dt.size > 0:
            p2.plot(dt, dev, pen=pg.mkPen(c["warn"], width=1.3))
            if good_band is not None:
                p2.addItem(pg.LinearRegionItem(good_band, orientation="horizontal", movable=False, brush=pg.mkBrush(34, 197, 94, 30), pen=pg.mkPen(c["good"], style=Qt.DotLine, width=1)))
                gtxt = pg.TextItem(f"GOOD [{good_band[0]:g}, {good_band[1]:g}]", color=c["good"], anchor=(0.0, 1.0))
                gtxt.setFont(QFont("Segoe UI", 8, QFont.Bold))
                gtxt.setPos(float(dt[0]), float(good_band[1]))
                p2.addItem(gtxt)

    def _draw_autoland_tab(self) -> None:
        self.land_glw.clear()
        b = self._bundle
        if b is None or b.tecs_t.size == 0:
            return
        arspd_land = b.params.get("TECS_LAND_ARSPD", -1.0)
        if arspd_land <= 0:
            arspd_land = b.params.get("AIRSPEED_CRUISE", 16.0)
        smax = b.params.get("TECS_SINK_MAX", 3.0)
        self.land_arspd.setValue(float(arspd_land))
        self.land_smax.setValue(float(smax))

        ov = self._merged_seg_overrides()
        if ov.get("land"):
            lmask = np.zeros(b.tecs_t.shape, dtype=bool)
            for t0, t1 in ov["land"]:
                lmask |= (b.tecs_t >= t0) & (b.tecs_t <= t1)
            src_lbl = "Tagged Land Segment"
        elif b.mode_t.size > 0:
            idx = np.clip(np.searchsorted(b.mode_t, b.tecs_t, side="right") - 1, 0, b.mode_nums.size - 1)
            lmask = b.mode_nums[idx] == 14.0
            src_lbl = "LAND Mode (14)" if np.any(lmask) else "No LAND segment (showing full TECS)"
        else:
            lmask = np.zeros(b.tecs_t.shape, dtype=bool)
            src_lbl = "No LAND segment (showing full TECS)"

        use_mask = lmask if np.sum(lmask) >= 5 else np.ones(b.tecs_t.shape, dtype=bool)
        t = b.tecs_t[use_mask]
        h, hdem = b.h[use_mask], b.hdem[use_mask]
        sp, spdem = b.sp[use_mask], b.spdem[use_mask]
        dh = b.dh[use_mask]
        th = _normalize_throttle(b.th[use_mask])

        self.land_status_lbl.setText(
            f"{src_lbl} ({int(np.sum(use_mask))} samples) | Alt RMS={float(np.sqrt(np.mean((h - hdem) ** 2))):.2f}m | "
            f"Spd RMS={float(np.sqrt(np.mean((sp - spdem) ** 2))):.2f}m/s | Median Sink={float(np.median(-dh)):.2f}m/s"
        )

        c = self._tc()
        p1 = self.land_glw.addPlot(row=0, col=0)
        p2 = self.land_glw.addPlot(row=1, col=0)
        p3 = self.land_glw.addPlot(row=2, col=0)
        p2.setXLink(p1)
        p3.setXLink(p1)
        self._style_plot(p1, title="Auto-Land Altitude (h vs hdem)", y_label="Alt (m)")
        self._style_plot(p2, title="Auto-Land Airspeed (sp vs spdem)", y_label="Airspeed (m/s)")
        self._style_plot(p3, title="Sink Rate (dh) & Throttle", y_label="Sink (m/s)", x_label="Time (s)")

        p1.plot(t, hdem, pen=pg.mkPen(c["muted"], width=1.3, style=Qt.DashLine), name="hdem")
        p1.plot(t, h, pen=pg.mkPen(c["accent"], width=1.5), name="Alt (m)")
        p2.plot(t, spdem, pen=pg.mkPen(c["muted"], width=1.3, style=Qt.DashLine), name="spdem")
        p2.plot(t, sp, pen=pg.mkPen("#8b5cf6", width=1.5), name="Airspeed")
        air_min = b.params.get("AIRSPEED_MIN", 10.0)
        p2.addItem(pg.InfiniteLine(pos=arspd_land, angle=0, pen=pg.mkPen(c["good"], style=Qt.DashDotLine, width=1.2), label=f"TECS_LAND_ARSPD={arspd_land:.1f}", labelOpts={"color": c["good"], "position": 0.9}))
        p2.addItem(pg.InfiniteLine(pos=air_min, angle=0, pen=pg.mkPen(c["bad"], style=Qt.DotLine, width=1.2), label=f"AIRSPEED_MIN={air_min:.1f}", labelOpts={"color": c["bad"], "position": 0.1}))
        p3.plot(t, dh, pen=pg.mkPen(c["good"], width=1.4), name="dh (m/s)")
        p3.plot(t, th / 10.0, pen=pg.mkPen("#3b82f6", width=1.2), name="Thr (%/10)")
        p3.addItem(pg.InfiniteLine(pos=-0.70 * smax, angle=0, pen=pg.mkPen(c["good"], style=Qt.DashDotLine, width=1.2), label=f"Target Sink={-0.70 * smax:.2f}", labelOpts={"color": c["good"], "position": 0.9}))

    def _on_export(self) -> None:
        if not self._tagged_params:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save Mission Planner .param File", "fixed_wing_recommended.param", "Mission Planner Param (*.param);;All Files (*)")
        if not out:
            return
        exportable = [tp.rec for tp in self._tagged_params if tp.rec.name not in ("CG_TRIM_CHECK", "CG_RCOU_CHECK")]
        count = export_param_file(exportable, out)
        QMessageBox.information(self, "Export Complete", f"Saved {count} selected parameters to:\n{out}")


def main() -> None:
    qt_app = QApplication(sys.argv)
    _apply_theme(qt_app, dark=True)
    win = FlightTestTunerWindow()
    win.show()
    if len(sys.argv) > 1:
        valid = [p for p in sys.argv[1:] if Path(p).is_file()]
        if valid:
            win.load_paths(valid, append=False)
    sys.exit(qt_app.exec())


if __name__ == "__main__":
    main()
