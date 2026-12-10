#!/usr/bin/env python3
"""Interactive ROOT plotting GUI — histograms, graphs, and 2D histograms."""

from __future__ import annotations

import contextlib
import copy
import csv
import json
import os
import re
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass, field, fields as dc_fields
from typing import List, Optional, Tuple

# ROOT batch mode MUST be set before any PyQt5 import
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gROOT.ProcessLine("gErrorIgnoreLevel = kWarning;")

from PyQt5.QtCore import Qt, QPointF, QRectF, QSize, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QCursor, QKeySequence, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QShortcut,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 700
DEBOUNCE_MS = 400

PLOT_TYPES = [
    "TH1F (1D Histogram)",
    "TGraph (Scatter/Line)",
    "TH2F (2D Histogram)",
]

ROOT_COLORS: List[Tuple[str, int, str]] = [
    ("Black",   ROOT.kBlack,        "#000000"),
    ("Red",     ROOT.kRed,          "#ff0000"),
    ("Blue",    ROOT.kBlue,         "#0000ff"),
    ("Green",   ROOT.kGreen + 2,    "#00aa00"),
    ("Magenta", ROOT.kMagenta,      "#ff00ff"),
    ("Cyan",    ROOT.kCyan + 1,     "#00cccc"),
    ("Orange",  ROOT.kOrange,       "#ffaa00"),
    ("Violet",  ROOT.kViolet,       "#7700ff"),
]

ROOT_MARKERS: List[Tuple[str, int]] = [
    ("Full Circle",        ROOT.kFullCircle),
    ("Full Square",        ROOT.kFullSquare),
    ("Full Triangle Up",   ROOT.kFullTriangleUp),
    ("Full Triangle Down", ROOT.kFullTriangleDown),
    ("Open Circle",        ROOT.kOpenCircle),
    ("Open Square",        ROOT.kOpenSquare),
]

TH1F_DRAW_STYLES: List[Tuple[str, str]] = [
    ("Histogram (line)",  "HIST"),
    ("Error bars",        "E1"),
    ("Points",            "P"),
    ("Filled histogram",  "HIST F"),
    ("Bar chart",         "BAR"),
]

TGRAPH_DRAW_STYLES: List[Tuple[str, str]] = [
    ("Points only",     "P"),
    ("Line only",       "L"),
    ("Line + Points",   "LP"),
    ("Smooth curve",    "C"),
    ("Smooth + Points", "CP"),
]

TH2F_DRAW_OPTIONS: List[str] = ["COLZ", "LEGO", "SURF1", "SURF2", "CONT4Z"]

FIT_FUNCTIONS: List[str] = [
    "gaus", "expo", "pol0", "pol1", "pol2", "pol3", "landau", "Custom...",
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SeriesData:
    name: str = "Series 1"
    raw_text: str = ""
    csv_path: str = ""
    use_csv: bool = False
    color_index: int = ROOT.kBlue
    color_hex: str = "#0000ff"
    marker_style: int = ROOT.kFullCircle
    draw_style: str = "HIST"
    line_width: int = 2
    marker_size: float = 1.2
    fill_style: int = 0
    fit_enabled:  bool  = False
    fit_function: str   = "gaus"
    fit_x_min:    float = 0.0
    fit_x_max:    float = 0.0
    fit_show_eq:  bool  = False
    root_path:      str  = ""
    root_object:    str  = ""
    root_x_branch:  str  = ""
    root_y_branch:  str  = ""
    root_w_branch:  str  = ""
    use_root:       bool = False


@dataclass
class AxisStyle:
    title_size: float = 0.048
    label_size: float = 0.042
    label_offset: float = 0.005
    tick_length: float = 0.03
    ndivisions: int = 510
    center_title: bool = False


@dataclass
class StyleOptions:
    """Internal attributes of drawn objects, edited from the Style dialog."""
    font: int = 42
    right_margin: float = 0.10
    top_margin: float = 0.10
    frame_line_width: int = 1
    ticks_opposite: bool = True
    max_digits: int = 5
    axis_x: AxisStyle = field(default_factory=AxisStyle)
    axis_y: AxisStyle = field(default_factory=AxisStyle)
    axis_z: AxisStyle = field(default_factory=AxisStyle)
    title_size: float = 0.052
    title_align: str = "center"
    legend_text_size: float = 0.038
    legend_width: float = 0.27
    legend_row_height: float = 0.07
    legend_symbol_width: float = 0.2
    legend_columns: int = 1
    legend_border: int = 0
    legend_fill: bool = False
    legend_header_size: float = 0.0    # 0 = same as entries
    legend_header_bold: bool = False
    legend_header_align: str = "center"
    legend_header_gap: float = 0.005
    fit_eq_text_size: float = 0.035
    fit_eq_border: int = 1
    fit_eq_fill: bool = True
    latex_text_size: float = 0.040
    latex_border: int = 0
    latex_fill: bool = False
    fit_line_style: int = 2
    fit_line_width: int = 0            # 0 = series width + 1


@dataclass
class PlotConfig:
    plot_type: str = "TH1F (1D Histogram)"
    title: str = ""
    x_title: str = ""
    y_title: str = ""
    z_title: str = ""
    n_bins_x: int = 50
    n_bins_y: int = 50
    rebin_x:  int = 1
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    log_x: bool = False
    log_y: bool = False
    log_z: bool = False
    grid_x: bool = False
    grid_y: bool = False
    show_legend:   bool  = True
    legend_title:  str   = ""
    legend_x: float = 0.65   # NDC x1 (left edge)
    legend_y: float = 0.92   # NDC y2 (top edge)
    fit_eq_x: float = 0.65   # NDC x1 of fit-equation box
    fit_eq_y: float = 0.75   # NDC y2 (top edge) of fit-equation box
    pad_left:       float = 0.13
    pad_bottom:     float = 0.12
    x_title_offset: float = 1.0
    y_title_offset: float = 1.5
    latex_text: str = ""
    latex_x: float = 0.13
    latex_y: float = 0.88
    series: List[SeriesData] = field(default_factory=lambda: [SeriesData()])
    th2f_draw_option: str = "COLZ"
    style: StyleOptions = field(default_factory=StyleOptions)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PlotError(ValueError):
    """Raised when data cannot be parsed or ROOT rendering fails."""


# ---------------------------------------------------------------------------
# Data parsing (pure functions, no GUI)
# ---------------------------------------------------------------------------

def _split_tokens(text: str) -> List[str]:
    return [t for t in re.split(r"[,\s]+", text.strip()) if t]


def parse_1d_values(text: str) -> List[Tuple[float, float]]:
    """Parse 1D values. Returns (value, weight) pairs.

    Supports two formats:
    - 1-column: flat tokens → weight=1.0 for each
    - 2-column: 'value weight' per line (used when loading a macro)
    """
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines and all(len(_split_tokens(ln)) >= 2 for ln in lines):
        result = []
        for i, line in enumerate(lines, 1):
            cols = _split_tokens(line)
            try:
                result.append((float(cols[0]), float(cols[1])))
            except ValueError as exc:
                raise PlotError(f"Non-numeric value on line {i}: {exc}") from exc
        return result
    tokens = _split_tokens(text)
    if not tokens:
        raise PlotError("No data found. Enter numbers separated by spaces, commas, or newlines.")
    try:
        return [(float(t), 1.0) for t in tokens]
    except ValueError as exc:
        raise PlotError(f"Non-numeric value: {exc}") from exc


def parse_2col_values(text: str) -> List[Tuple[float, float, float, float]]:
    """Parse x y [ex ey] rows. ex/ey default to 0 if omitted."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise PlotError("No data found. Enter x y pairs (one per line).")
    result = []
    for i, line in enumerate(lines, 1):
        cols = _split_tokens(line)
        if len(cols) < 2:
            continue  # single value treated as x-only, skip
        try:
            x, y = float(cols[0]), float(cols[1])
            ex = float(cols[2]) if len(cols) > 2 else 0.0
            ey = float(cols[3]) if len(cols) > 3 else 0.0
            result.append((x, y, ex, ey))
        except ValueError as exc:
            raise PlotError(f"Non-numeric value on line {i}: {exc}") from exc
    return result


def parse_3col_values(text: str) -> List[Tuple[float, float, float]]:
    """Parse x y [z] rows. z defaults to 1.0 (unweighted fill)."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise PlotError("No data found for 2D histogram.")
    result = []
    for i, line in enumerate(lines, 1):
        cols = _split_tokens(line)
        if len(cols) < 2:
            continue  # single value treated as x-only, skip
        try:
            x, y = float(cols[0]), float(cols[1])
            z = float(cols[2]) if len(cols) > 2 else 1.0
            result.append((x, y, z))
        except ValueError as exc:
            raise PlotError(f"Non-numeric value on line {i}: {exc}") from exc
    return result


def _open_csv(path: str):
    return open(path, newline="", encoding="utf-8-sig")


def load_csv_1d(path: str) -> List[Tuple[float, float]]:
    """Load 1D data from CSV. Returns (value, weight) pairs; weight from 2nd column or 1.0."""
    with _open_csv(path) as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        raise PlotError(f"CSV file is empty: {path}")
    start = 0
    try:
        float(rows[0][0])
    except (ValueError, IndexError):
        start = 1
    result = []
    for i, row in enumerate(rows[start:], start + 1):
        if not row or not row[0].strip():
            continue
        try:
            v = float(row[0])
            w = float(row[1]) if len(row) > 1 and row[1].strip() else 1.0
            result.append((v, w))
        except ValueError as exc:
            raise PlotError(f"Non-numeric value on CSV row {i}: {exc}") from exc
    if not result:
        raise PlotError("No numeric data found in CSV.")
    return result


def load_csv_2col(path: str) -> List[Tuple[float, float, float, float]]:
    with _open_csv(path) as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        raise PlotError(f"CSV file is empty: {path}")
    start = 0
    try:
        float(rows[0][0])
    except (ValueError, IndexError):
        start = 1
    result = []
    for i, row in enumerate(rows[start:], start + 1):
        row = [c for c in row if c.strip()]
        if len(row) < 2:
            continue
        try:
            x, y = float(row[0]), float(row[1])
            ex = float(row[2]) if len(row) > 2 else 0.0
            ey = float(row[3]) if len(row) > 3 else 0.0
            result.append((x, y, ex, ey))
        except ValueError as exc:
            raise PlotError(f"Non-numeric value on CSV row {i}: {exc}") from exc
    if not result:
        raise PlotError("No numeric data found in CSV.")
    return result


def load_csv_3col(path: str) -> List[Tuple[float, float, float]]:
    with _open_csv(path) as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        raise PlotError(f"CSV file is empty: {path}")
    start = 0
    try:
        float(rows[0][0])
    except (ValueError, IndexError):
        start = 1
    result = []
    for i, row in enumerate(rows[start:], start + 1):
        row = [c for c in row if c.strip()]
        if len(row) < 2:
            continue
        try:
            x, y = float(row[0]), float(row[1])
            z = float(row[2]) if len(row) > 2 else 1.0
            result.append((x, y, z))
        except ValueError as exc:
            raise PlotError(f"Non-numeric value on CSV row {i}: {exc}") from exc
    if not result:
        raise PlotError("No numeric data found in CSV.")
    return result


# ---------------------------------------------------------------------------
# ROOT rendering engine (pure functions, no GUI)
# ---------------------------------------------------------------------------

def _apply_style() -> None:
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetOptTitle(1)
    ROOT.gStyle.SetTitleFont(42, "")
    ROOT.gStyle.SetTitleSize(0.052, "")
    ROOT.gStyle.SetLabelFont(42, "xyz")
    ROOT.gStyle.SetTitleFont(42, "xyz")
    ROOT.gStyle.SetTitleSize(0.048, "xyz")
    ROOT.gStyle.SetLabelSize(0.042, "xyz")
    ROOT.gStyle.SetPadTickX(1)
    ROOT.gStyle.SetPadTickY(1)
    ROOT.gStyle.SetFrameLineWidth(1)
    ROOT.gStyle.SetPadLeftMargin(0.13)
    ROOT.gStyle.SetPadBottomMargin(0.12)


@contextlib.contextmanager
def _suppress_root_output():
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        os.close(devnull)


def _c_esc(s: str) -> str:
    """Escape a Python string for embedding in a C double-quoted literal."""
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "")


def _fix_multiline_strings(code: str) -> str:
    """Replace literal newlines inside C string literals with the \\n escape sequence.

    Handles already-exported .C files that accidentally contain a raw newline
    inside a string (e.g. mg->SetTitle("...\n...")).
    """
    result: list = []
    in_string = False
    i = 0
    while i < len(code):
        c = code[i]
        if c == "\\" and in_string:
            result.append(c)
            i += 1
            if i < len(code):
                result.append(code[i])
                i += 1
        elif c == '"':
            in_string = not in_string
            result.append(c)
            i += 1
        elif c == "\n" and in_string:
            result.append("\\n")
            i += 1
        else:
            result.append(c)
            i += 1
    return "".join(result)


def _format_fit_result(tf1) -> str:
    """Return a human-readable summary of a fitted TF1 (chi2/ndf + parameters)."""
    chi2 = tf1.GetChisquare()
    ndf  = tf1.GetNDF()
    lines = [f"χ²/ndf = {chi2:.3g} / {ndf}"]
    for i in range(tf1.GetNpar()):
        lines.append(
            f"  {tf1.GetParName(i)} = {tf1.GetParameter(i):.4g}"
            f" ± {tf1.GetParError(i):.4g}"
        )
    return "\n".join(lines)


def _latex_num(v: float) -> str:
    """Format a number for TLatex, rendering exponents as #times10^{n}."""
    s = f"{v:.4g}"
    if "e" in s:
        mant, exp = s.split("e")
        return f"{mant}#times10^{{{int(exp)}}}"
    return s


def _latex_term(v: float, suffix: str = "") -> str:
    """Return ' + |v|suffix' or ' - |v|suffix' for appending after a previous term."""
    sign = "-" if v < 0 else "+"
    return f" {sign} {_latex_num(abs(v))}{suffix}"


def _format_fit_equation(tf1, formula: str) -> str:
    """Return a TLatex string for the fitted function, with parameter values substituted."""
    p = [tf1.GetParameter(i) for i in range(tf1.GetNpar())]
    f = formula.strip().lower().replace(" ", "")
    n = _latex_num

    if f == "gaus" and len(p) >= 3:
        return (f"f(x) = {n(p[0])} #upoint exp#(){{-#frac{{(x{_latex_term(-p[1])})^{{2}}}}"
                f"{{2 #upoint {n(abs(p[2]))}^{{2}}}}}}")
    if f == "expo" and len(p) >= 2:
        return f"f(x) = e^{{{n(p[0])}{_latex_term(p[1], 'x')}}}"
    if f == "landau" and len(p) >= 3:
        return f"f(x) = {n(p[0])} #upoint Landau(x; #mu = {n(p[1])}, #sigma = {n(p[2])})"
    m = re.fullmatch(r"pol(\d)", f)
    if m and len(p) >= int(m.group(1)) + 1:
        eq = n(p[0])
        for i in range(1, len(p)):
            eq += _latex_term(p[i], "x" if i == 1 else f"x^{{{i}}}")
        return f"f(x) = {eq}"

    def _sub(mm):
        idx = int(mm.group(1))
        if idx >= len(p):
            return mm.group(0)
        return f"({n(p[idx])})" if p[idx] < 0 else n(p[idx])
    expr = re.sub(r"\[(\d+)\]", _sub, formula.strip())
    expr = re.sub(r"\+\s*\(-([^()]+)\)", r"-\1", expr)
    expr = re.sub(r"-\s*\(-([^()]+)\)", r"+\1", expr)
    expr = re.sub(r"(?<=[\w).])\s*([+-])\s*(?=[\w(.#])", r" \1 ", expr)
    expr = re.sub(r"\s*\*\s*", " #upoint ", expr)
    return f"f(x) = {expr}"


def _apply_frame(pave, border: int, fill: bool) -> None:
    """Frame line width (0 = no frame) and white-vs-transparent fill for a TPave."""
    pave.SetBorderSize(1 if border > 0 else 0)
    pave.SetLineWidth(max(1, border))
    pave.SetFillColor(ROOT.kWhite)
    pave.SetFillStyle(1001 if fill else 0)


def _build_fit_eq_pave(eq_lines: list, x1: float, y2: float, style: StyleOptions):
    """Create a TPaveText with one equation per (name, eq, color) entry, sized to fit."""
    import ctypes
    size = style.fit_eq_text_size
    multi = len(eq_lines) > 1
    texts = [f"{name}:  {eq}" if multi else eq for name, eq, _c in eq_lines]

    max_w, line_h = 0.0, 0.0
    for t in texts:
        lat = ROOT.TLatex(0, 0, t)
        lat.SetTextFont(style.font)
        lat.SetTextSize(size)
        w, h = ctypes.c_uint(0), ctypes.c_uint(0)
        try:
            lat.GetBoundingBox(w, h)
            max_w = max(max_w, w.value / CANVAS_WIDTH)
            line_h = max(line_h, h.value / CANVAS_HEIGHT)
        except Exception:
            max_w = max(max_w, 0.55 * size * len(t))
            line_h = max(line_h, 1.6 * size)
    line_h = max(line_h, size)

    x2 = min(0.99, x1 + max_w + 0.04)
    y1 = max(0.01, y2 - len(texts) * line_h * 1.5 - 0.015)
    pave = ROOT.TPaveText(x1, y1, x2, y2, "NDC")
    _apply_frame(pave, style.fit_eq_border, style.fit_eq_fill)
    pave.SetTextAlign(12 if multi else 22)
    pave.SetTextFont(style.font)
    pave.SetTextSize(size)
    pave.SetMargin(0.03)
    pave.SetName("fit_eq")
    for t, (name, _eq, color) in zip(texts, eq_lines):
        line = pave.AddText(t)
        line.SetTextColor(color)
        line.SetName(name)   # lets load_macro tell which series show their equation
    return pave


def _color_to_hex(color_index: int) -> str:
    """Convert a ROOT color index to '#rrggbb'."""
    tc = ROOT.gROOT.GetColor(int(color_index))
    if not tc:
        return "#000000"
    return "#{:02x}{:02x}{:02x}".format(
        int(tc.GetRed() * 255), int(tc.GetGreen() * 255), int(tc.GetBlue() * 255)
    )


_MAX_TREE_ROWS = 500_000


def _browse_root_file(path: str) -> List[Tuple[str, str]]:
    """Return [(key_name, class_name), ...] for all browsable top-level objects."""
    BROWSABLE = ("TH1", "TH2", "TGraph", "TMultiGraph", "TTree", "TNtuple")
    results: List[Tuple[str, str]] = []
    f = ROOT.TFile.Open(path, "READ")
    if not f or f.IsZombie():
        return results
    for key in f.GetListOfKeys():
        cls = key.GetClassName()
        if any(cls.startswith(p) for p in BROWSABLE):
            results.append((key.GetName(), cls))
    f.Close()
    return results


def _get_tree_branches(path: str, tree_key: str) -> List[Tuple[str, str]]:
    """Return [(branch_name, type_name), ...] for all scalar leaves of a TTree."""
    f = ROOT.TFile.Open(path, "READ")
    tree = f.Get(tree_key)
    result = [(leaf.GetName(), leaf.GetTypeName()) for leaf in tree.GetListOfLeaves()]
    f.Close()
    return result


def _load_root_1d(series: "SeriesData") -> List[Tuple[float, float]]:
    """(value, weight) pairs — for TH1F mode."""
    f = ROOT.TFile.Open(series.root_path, "READ")
    obj = f.Get(series.root_object)
    if not obj:
        f.Close()
        raise PlotError(f"Object '{series.root_object}' not found in {series.root_path}")
    cls = obj.ClassName()
    result: List[Tuple[float, float]] = []
    if cls.startswith("TH1"):
        for b in range(1, obj.GetNbinsX() + 1):
            c = obj.GetBinContent(b)
            if c != 0.0:
                result.append((obj.GetXaxis().GetBinCenter(b), c))
    elif cls in ("TTree", "TNtuple"):
        xb = series.root_x_branch
        wb = series.root_w_branch
        for i in range(min(obj.GetEntries(), _MAX_TREE_ROWS)):
            obj.GetEntry(i)
            w = float(getattr(obj, wb)) if wb else 1.0
            result.append((float(getattr(obj, xb)), w))
    f.Close()
    return result


def _load_root_2col(series: "SeriesData") -> List[Tuple[float, float, float, float]]:
    """(x, y, ex, ey) — for TGraph mode."""
    f = ROOT.TFile.Open(series.root_path, "READ")
    obj = f.Get(series.root_object)
    if not obj:
        f.Close()
        raise PlotError(f"Object '{series.root_object}' not found in {series.root_path}")
    cls = obj.ClassName()
    result: List[Tuple[float, float, float, float]] = []
    if cls.startswith("TGraphErrors"):
        xs, ys, exs, eys = obj.GetX(), obj.GetY(), obj.GetEX(), obj.GetEY()
        for j in range(obj.GetN()):
            result.append((xs[j], ys[j], exs[j], eys[j]))
    elif cls.startswith("TGraph"):
        xs, ys = obj.GetX(), obj.GetY()
        for j in range(obj.GetN()):
            result.append((xs[j], ys[j], 0.0, 0.0))
    elif cls.startswith("TMultiGraph"):
        for g in obj.GetListOfGraphs():
            gxs, gys = g.GetX(), g.GetY()
            has_e = "Errors" in g.ClassName()
            gexs = g.GetEX() if has_e else None
            geys = g.GetEY() if has_e else None
            for j in range(g.GetN()):
                ex = gexs[j] if gexs else 0.0
                ey = geys[j] if geys else 0.0
                result.append((gxs[j], gys[j], ex, ey))
    elif cls.startswith("TH1"):
        for b in range(1, obj.GetNbinsX() + 1):
            c = obj.GetBinContent(b)
            if c != 0.0:
                result.append((obj.GetXaxis().GetBinCenter(b), c, 0.0, 0.0))
    elif cls in ("TTree", "TNtuple"):
        xb, yb = series.root_x_branch, series.root_y_branch
        for i in range(min(obj.GetEntries(), _MAX_TREE_ROWS)):
            obj.GetEntry(i)
            result.append((float(getattr(obj, xb)), float(getattr(obj, yb)), 0.0, 0.0))
    f.Close()
    return result


def _load_root_3col(series: "SeriesData") -> List[Tuple[float, float, float]]:
    """(x, y, z) — for TH2F mode."""
    f = ROOT.TFile.Open(series.root_path, "READ")
    obj = f.Get(series.root_object)
    if not obj:
        f.Close()
        raise PlotError(f"Object '{series.root_object}' not found in {series.root_path}")
    result: List[Tuple[float, float, float]] = []
    if obj.ClassName().startswith("TH2"):
        for ix in range(1, obj.GetNbinsX() + 1):
            for iy in range(1, obj.GetNbinsY() + 1):
                result.append((
                    obj.GetXaxis().GetBinCenter(ix),
                    obj.GetYaxis().GetBinCenter(iy),
                    obj.GetBinContent(ix, iy),
                ))
    elif obj.ClassName() in ("TTree", "TNtuple"):
        xb, yb, wb = series.root_x_branch, series.root_y_branch, series.root_w_branch
        for i in range(min(obj.GetEntries(), _MAX_TREE_ROWS)):
            obj.GetEntry(i)
            z = float(getattr(obj, wb)) if wb else 1.0
            result.append((float(getattr(obj, xb)), float(getattr(obj, yb)), z))
    f.Close()
    return result


def _save_config_json(config: "PlotConfig", path: str) -> None:
    with open(path, "w") as fp:
        json.dump(asdict(config), fp, indent=2)


def _style_from_dict(data: dict) -> StyleOptions:
    """Build StyleOptions from a JSON dict, ignoring unknown keys."""
    known = {fi.name for fi in dc_fields(StyleOptions)}
    known_a = {fi.name for fi in dc_fields(AxisStyle)}
    kw = {k: v for k, v in data.items() if k in known}
    for ax in ("axis_x", "axis_y", "axis_z"):
        if isinstance(kw.get(ax), dict):
            kw[ax] = AxisStyle(**{k: v for k, v in kw[ax].items() if k in known_a})
        else:
            kw.pop(ax, None)
    return StyleOptions(**kw)


def _load_config_json(path: str) -> Tuple["PlotConfig", List[str]]:
    warnings: List[str] = []
    with open(path) as fp:
        data = json.load(fp)
    known_s = {fi.name for fi in dc_fields(SeriesData)}
    series_list = []
    for s in data.pop("series", []):
        filtered = {k: v for k, v in s.items() if k in known_s}
        series_list.append(SeriesData(**filtered))
    style = _style_from_dict(data.pop("style", None) or {})
    known_c = {fi.name for fi in dc_fields(PlotConfig)}
    filtered_data = {k: v for k, v in data.items() if k in known_c}
    return PlotConfig(**filtered_data, series=series_list, style=style), warnings


def _get_1d_data(series: SeriesData) -> List[Tuple[float, float]]:
    if series.use_root:
        return _load_root_1d(series)
    if series.use_csv:
        if not series.csv_path:
            raise PlotError("No CSV file selected.")
        return load_csv_1d(series.csv_path)
    return parse_1d_values(series.raw_text)


def _get_2col_data(series: SeriesData) -> List[Tuple[float, float, float, float]]:
    if series.use_root:
        return _load_root_2col(series)
    if series.use_csv:
        if not series.csv_path:
            raise PlotError("No CSV file selected.")
        return load_csv_2col(series.csv_path)
    return parse_2col_values(series.raw_text)


def _get_3col_data(series: SeriesData) -> List[Tuple[float, float, float]]:
    if series.use_root:
        return _load_root_3col(series)
    if series.use_csv:
        if not series.csv_path:
            raise PlotError("No CSV file selected.")
        return load_csv_3col(series.csv_path)
    return parse_3col_values(series.raw_text)


_BOLD_FONT = {42: 62, 132: 22, 82: 102}
_ALIGN_H = {"left": 1, "center": 2, "right": 3}


def _legend_geometry(config: "PlotConfig", n_entries: int) -> Tuple[float, float, float, float, float]:
    """Return (x1, y1, x2, y2, entries_top) in NDC; the header (if any) sits above entries_top."""
    st = config.style
    x1, y2 = config.legend_x, config.legend_y
    x2 = min(1.0, x1 + st.legend_width)
    entries_top = y2
    if config.legend_title.strip():
        hsize = st.legend_header_size or st.legend_text_size
        entries_top = y2 - 1.3 * hsize - st.legend_header_gap
    rows = -(-max(1, n_entries) // max(1, st.legend_columns))
    y1 = max(0.0, entries_top - rows * st.legend_row_height)
    return x1, y1, x2, y2, entries_top


def _draw_legend(drawn: list, items: list, mode: str, config: "PlotConfig") -> None:
    st = config.style
    x1, y1, x2, y2, entries_top = _legend_geometry(config, len(items))
    leg = ROOT.TLegend(x1, y1, x2, entries_top)
    _apply_frame(leg, st.legend_border, st.legend_fill)
    leg.SetTextFont(st.font)
    leg.SetTextSize(st.legend_text_size)
    leg.SetMargin(st.legend_symbol_width)
    leg.SetNColumns(max(1, st.legend_columns))
    for obj, series in items:
        if mode == "h":
            entry_style = "f" if series.fill_style > 0 else "l"
        else:
            entry_style = "lp"
        leg.AddEntry(obj, series.name, entry_style)
    leg.Draw()
    drawn.append(leg)

    if config.legend_title.strip():
        h = _ALIGN_H.get(st.legend_header_align, 2)
        hx = {1: x1 + 0.01, 2: (x1 + x2) / 2, 3: x2 - 0.01}[h]
        hy = (y2 + entries_top + st.legend_header_gap) / 2
        lat = ROOT.TLatex(hx, hy, config.legend_title)
        lat.SetName("legend_header")
        lat.SetNDC()
        lat.SetTextAlign(h * 10 + 2)
        lat.SetTextFont(_BOLD_FONT.get(st.font, st.font) if st.legend_header_bold else st.font)
        lat.SetTextSize(st.legend_header_size or st.legend_text_size)
        lat.Draw()
        drawn.append(lat)


def _apply_axis_style(axis, a: AxisStyle, font: int) -> None:
    axis.SetTitleSize(a.title_size)
    axis.SetLabelSize(a.label_size)
    axis.SetLabelOffset(a.label_offset)
    axis.SetTickLength(a.tick_length)
    axis.SetNdivisions(a.ndivisions)
    axis.CenterTitle(a.center_title)
    axis.SetTitleFont(font)
    axis.SetLabelFont(font)


_measure_canvas = None


def _latex_box_geometry(config: PlotConfig) -> Tuple[float, float, float, float, float]:
    """Return (x1, y1, x2, y2, margin) for the LaTeX text box, sized to its text."""
    import ctypes
    global _measure_canvas
    st = config.style
    if not ROOT.gPad:
        _measure_canvas = ROOT.TCanvas("rp_measure", "", CANVAS_WIDTH, CANVAS_HEIGHT)
    lat = ROOT.TLatex(0, 0, config.latex_text)
    lat.SetTextFont(st.font)
    lat.SetTextSize(st.latex_text_size)
    pad = 0.025
    w, h = ctypes.c_uint(0), ctypes.c_uint(0)
    try:
        lat.GetBoundingBox(w, h)
        width = w.value / CANVAS_WIDTH + 2 * pad
    except Exception:
        width = 0.50
    x1, y1 = config.latex_x, config.latex_y
    x2 = min(0.99, x1 + width)
    return x1, y1, x2, y1 + st.latex_text_size * 1.625, pad / (x2 - x1)


def _add_latex_overlay(drawn: list, config: PlotConfig) -> None:
    if not config.latex_text.strip():
        return
    st = config.style
    x1, y1, x2, y2, margin = _latex_box_geometry(config)
    pave = ROOT.TPaveText(x1, y1, x2, y2, "NDC")
    _apply_frame(pave, st.latex_border, st.latex_fill)
    pave.SetTextAlign(12)
    pave.SetTextFont(st.font)
    pave.SetTextSize(st.latex_text_size)
    pave.SetMargin(margin)
    pave.AddText(config.latex_text)
    pave.Draw()
    drawn.append(pave)


def _th1f_x_range(config: PlotConfig, value_lists: list) -> Tuple[float, float]:
    """Common x range for all histograms: the user's range, or one that covers every series."""
    if not (config.x_min == config.x_max == 0.0):
        return config.x_min, config.x_max
    vmin = min(v for values in value_lists for v, _ in values)
    vmax = max(v for values in value_lists for v, _ in values)
    margin = (vmax - vmin) * 0.05 if vmax > vmin else 1.0
    return vmin - margin, vmax + margin


def _th1f_y_range(config: PlotConfig, hists: list) -> Tuple[float, float, List[str]]:
    """y range for the histogram frame, shared by the app and the .C export.

    A log axis cannot start at 0, so on log Y the automatic minimum is half the
    smallest non-empty bin and the top gets a decade of headroom for legend/fit box.
    """
    warnings: List[str] = []
    auto_y = (config.y_min == config.y_max == 0.0)
    global_max = max(h.GetMaximum() for h in hists)
    if not config.log_y:
        if auto_y:
            return 0.0, global_max * 1.20, warnings
        return config.y_min, config.y_max, warnings

    positive = [h.GetBinContent(b) for h in hists for b in range(1, h.GetNbinsX() + 1)
                if h.GetBinContent(b) > 0]
    if positive:
        log_min, log_max = 0.5 * min(positive), 10.0 * global_max
    else:
        log_min, log_max = 0.1, 10.0
        warnings.append("no positive bins for log Y")
    if auto_y:
        return log_min, log_max, warnings
    y_min, y_max = config.y_min, config.y_max
    if y_min <= 0:
        y_min = log_min
        warnings.append("y min ≤ 0 ignored on log Y")
    return y_min, y_max, warnings


def _draw_th1f(canvas: ROOT.TCanvas, config: PlotConfig, uid: str) -> Tuple[list, List[str], dict]:
    drawn: list = []
    hists: list = []
    hist_idxs: list = []
    warnings: List[str] = []
    fit_results: dict = {}

    valid: list = []
    for i, series in enumerate(config.series):
        try:
            values = _get_1d_data(series)
        except PlotError as exc:
            warnings.append(f"'{series.name}': {exc}")
            continue
        if not values:
            warnings.append(f"'{series.name}': no data")
            continue
        valid.append((i, series, values))

    if not valid:
        raise PlotError("No valid data to plot.")
    vmin, vmax = _th1f_x_range(config, [values for _, _, values in valid])

    for i, series, values in valid:
        h = ROOT.TH1F(f"rph1f_{uid}_{i}", "", config.n_bins_x, vmin, vmax)
        h.SetDirectory(0)
        for v, w in values:
            h.Fill(v, w)
        if config.rebin_x > 1:
            h.Rebin(config.rebin_x)

        h.SetLineColor(series.color_index)
        h.SetLineWidth(series.line_width)
        if series.fill_style > 0:
            h.SetFillColor(series.color_index)
            h.SetFillStyle(series.fill_style)

        hists.append((h, series))
        hist_idxs.append(i)

    if not hists:
        raise PlotError("No valid data to plot.")

    y_min, y_max, y_warnings = _th1f_y_range(config, [h for h, _ in hists])
    warnings.extend(y_warnings)

    h0, s0 = hists[0]
    h0.SetTitle(f"{config.title};{config.x_title};{config.y_title}")
    h0.GetYaxis().SetRangeUser(y_min, y_max)
    h0.Draw(s0.draw_style)
    h0.GetXaxis().SetTitleOffset(config.x_title_offset)
    h0.GetYaxis().SetTitleOffset(config.y_title_offset)
    _apply_axis_style(h0.GetXaxis(), config.style.axis_x, config.style.font)
    _apply_axis_style(h0.GetYaxis(), config.style.axis_y, config.style.font)
    drawn.append(h0)

    for h, s in hists[1:]:
        h.Draw(f"{s.draw_style} SAME")
        drawn.append(h)

    eq_lines = []
    for orig_i, (h, series) in zip(hist_idxs, hists):
        if not series.fit_enabled:
            continue
        try:
            use_range = (series.fit_x_min != series.fit_x_max)
            x_lo = series.fit_x_min if use_range else h.GetXaxis().GetXmin()
            x_hi = series.fit_x_max if use_range else h.GetXaxis().GetXmax()
            tf1 = ROOT.TF1(f"fitf_{uid}_{orig_i}", series.fit_function, x_lo, x_hi)
            tf1.SetLineColor(series.color_index)
            tf1.SetLineStyle(config.style.fit_line_style)
            tf1.SetLineWidth(config.style.fit_line_width or series.line_width + 1)
            h.Fit(tf1, "Q0R")
            tf1.Draw("SAME")
            drawn.append(tf1)
            fit_results[orig_i] = _format_fit_result(tf1)
            if series.fit_show_eq:
                eq_lines.append((series.name, _format_fit_equation(tf1, series.fit_function), series.color_index))
        except Exception as exc:
            warnings.append(f"'{series.name}' fit failed: {exc}")

    fit_eq_ndc = None
    if eq_lines:
        pave = _build_fit_eq_pave(eq_lines, config.fit_eq_x, config.fit_eq_y, config.style)
        pave.Draw()
        drawn.append(pave)
        canvas.Update()
        fit_eq_ndc = (pave.GetX1NDC(), pave.GetY1NDC(), pave.GetX2NDC(), pave.GetY2NDC())

    if config.show_legend:
        _draw_legend(drawn, hists, "h", config)

    _add_latex_overlay(drawn, config)
    canvas.Modified()
    canvas.Update()
    return drawn, warnings, fit_results, fit_eq_ndc


def _draw_tgraph(canvas: ROOT.TCanvas, config: PlotConfig, uid: str) -> Tuple[list, List[str], dict]:
    drawn: list = []
    mg = ROOT.TMultiGraph()
    mg.SetTitle(f"{config.title};{config.x_title};{config.y_title}")
    graphs: list = []
    graph_idxs: list = []
    warnings: List[str] = []
    fit_results: dict = {}

    for i, series in enumerate(config.series):
        try:
            rows = _get_2col_data(series)
        except PlotError as exc:
            warnings.append(f"'{series.name}': {exc}")
            continue
        if not rows:
            warnings.append(f"'{series.name}': no data")
            continue

        if config.log_y:
            skipped = sum(1 for _, y, _, _ in rows if y <= 0)
            rows = [(x, y, ex, ey) for x, y, ex, ey in rows if y > 0]
            if skipped:
                warnings.append(
                    f"'{series.name}': {skipped} point(s) with y ≤ 0 hidden (log Y)"
                )
        if config.log_x:
            skipped = sum(1 for x, _, _, _ in rows if x <= 0)
            rows = [(x, y, ex, ey) for x, y, ex, ey in rows if x > 0]
            if skipped:
                warnings.append(
                    f"'{series.name}': {skipped} point(s) with x ≤ 0 hidden (log X)"
                )
        if not rows:
            warnings.append(f"'{series.name}': no valid data after log-scale filtering")
            continue

        has_errors = any(ex != 0.0 or ey != 0.0 for _, _, ex, ey in rows)

        n = len(rows)
        if has_errors:
            g = ROOT.TGraphErrors(n)
        else:
            g = ROOT.TGraph(n)

        for j, (x, y, ex, ey) in enumerate(rows):
            g.SetPoint(j, x, y)
            if has_errors:
                g.SetPointError(j, ex, ey)

        g.SetTitle(series.name)
        g.SetMarkerStyle(series.marker_style)
        g.SetMarkerColor(series.color_index)
        g.SetMarkerSize(series.marker_size)
        g.SetLineColor(series.color_index)
        g.SetLineWidth(series.line_width)

        ROOT.SetOwnership(g, False)
        mg.Add(g, series.draw_style)
        graphs.append((g, series))
        graph_idxs.append(i)

    if not graphs:
        raise PlotError("No valid data to plot.")

    if config.log_y:
        canvas.SetLogy(1)
    if config.log_x:
        canvas.SetLogx(1)
    mg.Draw("A")

    mg.GetXaxis().SetTitleOffset(config.x_title_offset)
    mg.GetYaxis().SetTitleOffset(config.y_title_offset)
    _apply_axis_style(mg.GetXaxis(), config.style.axis_x, config.style.font)
    _apply_axis_style(mg.GetYaxis(), config.style.axis_y, config.style.font)

    auto_x = (config.x_min == config.x_max == 0.0)
    auto_y = (config.y_min == config.y_max == 0.0)
    if not auto_x:
        mg.GetXaxis().SetLimits(config.x_min, config.x_max)
    if not auto_y:
        mg.GetYaxis().SetRangeUser(config.y_min, config.y_max)

    drawn.append(mg)

    eq_lines = []
    for orig_i, (g, series) in zip(graph_idxs, graphs):
        if not series.fit_enabled:
            continue
        try:
            use_range = (series.fit_x_min != series.fit_x_max)
            if use_range:
                x_lo, x_hi = series.fit_x_min, series.fit_x_max
            else:
                _gxs = [g.GetPointX(j) for j in range(g.GetN())]
                x_lo, x_hi = min(_gxs), max(_gxs)
            tf1 = ROOT.TF1(f"fitf_{uid}_{orig_i}", series.fit_function, x_lo, x_hi)
            tf1.SetLineColor(series.color_index)
            tf1.SetLineStyle(config.style.fit_line_style)
            tf1.SetLineWidth(config.style.fit_line_width or series.line_width + 1)
            g.Fit(tf1, "Q0R")
            tf1.Draw("SAME")
            drawn.append(tf1)
            fit_results[orig_i] = _format_fit_result(tf1)
            if series.fit_show_eq:
                eq_lines.append((series.name, _format_fit_equation(tf1, series.fit_function), series.color_index))
        except Exception as exc:
            warnings.append(f"'{series.name}' fit failed: {exc}")

    fit_eq_ndc = None
    if eq_lines:
        pave = _build_fit_eq_pave(eq_lines, config.fit_eq_x, config.fit_eq_y, config.style)
        pave.Draw()
        drawn.append(pave)
        canvas.Update()
        fit_eq_ndc = (pave.GetX1NDC(), pave.GetY1NDC(), pave.GetX2NDC(), pave.GetY2NDC())

    if config.show_legend:
        _draw_legend(drawn, graphs, "g", config)

    _add_latex_overlay(drawn, config)
    canvas.Modified()
    canvas.Update()
    return drawn, warnings, fit_results, fit_eq_ndc


def _draw_th2f(canvas: ROOT.TCanvas, config: PlotConfig, uid: str) -> Tuple[list, List[str], dict]:
    drawn: list = []
    series = config.series[0]

    rows = _get_3col_data(series)
    if not rows:
        raise PlotError("No valid data to plot.")

    xs = [r[0] for r in rows]
    ys = [r[1] for r in rows]

    auto_x = (config.x_min == config.x_max == 0.0)
    auto_y = (config.y_min == config.y_max == 0.0)

    if auto_x:
        span_x = max(xs) - min(xs) if max(xs) > min(xs) else 1.0
        xmin = min(xs) - span_x * 0.05
        xmax = max(xs) + span_x * 0.05
    else:
        xmin, xmax = config.x_min, config.x_max

    if auto_y:
        span_y = max(ys) - min(ys) if max(ys) > min(ys) else 1.0
        ymin = min(ys) - span_y * 0.05
        ymax = max(ys) + span_y * 0.05
    else:
        ymin, ymax = config.y_min, config.y_max

    if "COLZ" in config.th2f_draw_option or "CONT" in config.th2f_draw_option:
        canvas.SetRightMargin(max(0.15, config.style.right_margin))

    h2 = ROOT.TH2F(
        f"rph2f_{uid}",
        f"{config.title};{config.x_title};{config.y_title};{config.z_title}",
        config.n_bins_x, xmin, xmax,
        config.n_bins_y, ymin, ymax,
    )
    h2.SetDirectory(0)
    for x, y, z in rows:
        h2.Fill(x, y, z)

    h2.Draw(config.th2f_draw_option)
    for axis, a in ((h2.GetXaxis(), config.style.axis_x), (h2.GetYaxis(), config.style.axis_y),
                    (h2.GetZaxis(), config.style.axis_z)):
        _apply_axis_style(axis, a, config.style.font)
    drawn.append(h2)

    _add_latex_overlay(drawn, config)
    canvas.Modified()
    canvas.Update()
    return drawn, [], {}, None


def _render_to_canvas(config: PlotConfig, uid: str):
    st = config.style
    # The plot title pave is built from gStyle at draw time; reset it on every render.
    h_align = _ALIGN_H.get(st.title_align, 2)
    ROOT.gStyle.SetTitleFont(st.font, "")
    ROOT.gStyle.SetTitleSize(st.title_size, "")
    ROOT.gStyle.SetTitleAlign(h_align * 10 + 3)
    ROOT.gStyle.SetTitleX({1: config.pad_left, 2: 0.5, 3: 1.0 - st.right_margin}[h_align])
    ROOT.TGaxis.SetMaxDigits(st.max_digits)

    canvas = ROOT.TCanvas(f"rp_canvas_{uid}", "", CANVAS_WIDTH, CANVAS_HEIGHT)
    canvas.SetLeftMargin(config.pad_left)
    canvas.SetBottomMargin(config.pad_bottom)
    canvas.SetRightMargin(st.right_margin)
    canvas.SetTopMargin(st.top_margin)
    canvas.SetTickx(1 if st.ticks_opposite else 0)
    canvas.SetTicky(1 if st.ticks_opposite else 0)
    canvas.SetFrameLineWidth(st.frame_line_width)
    if config.plot_type.startswith("TH1F"):
        drawn, warnings, fit_results, fit_eq_ndc = _draw_th1f(canvas, config, uid)
    elif config.plot_type.startswith("TGraph"):
        drawn, warnings, fit_results, fit_eq_ndc = _draw_tgraph(canvas, config, uid)
    elif config.plot_type.startswith("TH2F"):
        drawn, warnings, fit_results, fit_eq_ndc = _draw_th2f(canvas, config, uid)
    else:
        raise PlotError(f"Unknown plot type: {config.plot_type}")

    if config.log_x:
        canvas.SetLogx(1)
    if config.log_y:
        canvas.SetLogy(1)
    if config.log_z and config.plot_type.startswith("TH2F"):
        canvas.SetLogz(1)
    if config.grid_x:
        canvas.SetGridx(1)
    if config.grid_y:
        canvas.SetGridy(1)

    canvas.Modified()
    canvas.Update()
    return canvas, drawn, warnings, fit_results, fit_eq_ndc


def render_plot(config: PlotConfig) -> Tuple[str, List[str], dict, object]:
    """Render config to a temp PNG. Returns (path, warnings, fit_results, fit_eq_ndc)."""
    uid = uuid.uuid4().hex[:8]
    canvas, drawn, warnings, fit_results, fit_eq_ndc = _render_to_canvas(config, uid)
    tmpf = tempfile.NamedTemporaryFile(suffix=".png", prefix="rootplot_", delete=False)
    tmpf.close()
    with _suppress_root_output():
        canvas.SaveAs(tmpf.name)
    return tmpf.name, warnings, fit_results, fit_eq_ndc


def export_pdf(config: PlotConfig, output_path: str) -> None:
    uid = uuid.uuid4().hex[:8]
    canvas, drawn, _warnings, _fit, _fit_eq = _render_to_canvas(config, uid)
    with _suppress_root_output():
        canvas.SaveAs(output_path)
    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise PlotError(f"ROOT failed to write PDF: {output_path}")


# ---------------------------------------------------------------------------
# C macro generation helpers
# ---------------------------------------------------------------------------

def _macro_gstyle(L: list, config: "PlotConfig") -> None:
    st = config.style
    h_align = _ALIGN_H.get(st.title_align, 2)
    title_x = {1: config.pad_left, 2: 0.5, 3: 1.0 - st.right_margin}[h_align]
    tick = 1 if st.ticks_opposite else 0
    L += [
        "  gStyle->SetOptStat(0);",
        "  gStyle->SetOptTitle(1);",
        f'  gStyle->SetTitleFont({st.font}, "");',
        f'  gStyle->SetTitleSize({st.title_size:.4g}, "");',
        f"  gStyle->SetTitleAlign({h_align * 10 + 3});",
        f"  gStyle->SetTitleX({title_x:.4f});",
        f"  gStyle->SetPadTickX({tick});",
        f"  gStyle->SetPadTickY({tick});",
        f"  gStyle->SetPadLeftMargin({config.pad_left:.3f});",
        f"  gStyle->SetPadBottomMargin({config.pad_bottom:.3f});",
        f"  gStyle->SetPadRightMargin({st.right_margin:.3f});",
        f"  gStyle->SetPadTopMargin({st.top_margin:.3f});",
        f"  gStyle->SetFrameLineWidth({st.frame_line_width});",
        f"  TGaxis::SetMaxDigits({st.max_digits});",
        "",
    ]


def _macro_axis(L: list, axis_expr: str, a: AxisStyle, font: int) -> None:
    L += [
        f"  {axis_expr}->SetTitleSize({a.title_size:.4g}); {axis_expr}->SetLabelSize({a.label_size:.4g});",
        f"  {axis_expr}->SetLabelOffset({a.label_offset:.4g}); {axis_expr}->SetTickLength({a.tick_length:.4g});",
        f"  {axis_expr}->SetNdivisions({a.ndivisions}); {axis_expr}->CenterTitle({str(a.center_title).lower()});",
        f"  {axis_expr}->SetTitleFont({font}); {axis_expr}->SetLabelFont({font});",
    ]


def _macro_frame(L: list, var: str, border: int, fill: bool) -> None:
    L.append(f"  {var}->SetBorderSize({1 if border > 0 else 0}); {var}->SetLineWidth({max(1, border)});")
    L.append(f"  {var}->SetFillColor(kWhite); {var}->SetFillStyle({1001 if fill else 0});")


def _macro_fit_eq_box(L: list, config: "PlotConfig") -> None:
    """Emit the fit-equation box exactly as the app draws it (text comes from the same fit)."""
    if config.plot_type.startswith("TH2F"):
        return
    if not any(s.fit_enabled and s.fit_show_eq for s in config.series):
        return
    _canvas, drawn, _w, _f, _ndc = _render_to_canvas(config, uuid.uuid4().hex[:8])
    pave = next((o for o in drawn if o.ClassName() == "TPaveText" and o.GetName() == "fit_eq"), None)
    if pave is None:
        return
    st = config.style
    L += [
        "",
        "  // Fit equations",
        f"  TPaveText *fit_eq = new TPaveText({pave.GetX1NDC():.4f}, {pave.GetY1NDC():.4f},"
        f' {pave.GetX2NDC():.4f}, {pave.GetY2NDC():.4f}, "NDC");',
        '  fit_eq->SetName("fit_eq");',
    ]
    _macro_frame(L, "fit_eq", st.fit_eq_border, st.fit_eq_fill)
    L.append(f"  fit_eq->SetTextAlign({pave.GetTextAlign()}); fit_eq->SetTextFont({st.font});"
             f" fit_eq->SetTextSize({st.fit_eq_text_size:.4g}); fit_eq->SetMargin(0.03);")
    lines = pave.GetListOfLines()
    for j in range(lines.GetSize()):
        t = lines.At(j)
        L.append(f'  {{ TText *t = fit_eq->AddText("{_c_esc(t.GetTitle())}");'
                 f' t->SetTextColor(TColor::GetColor("{_color_to_hex(t.GetTextColor())}"));'
                 f' t->SetName("{_c_esc(t.GetName())}"); }}')
    L.append("  fit_eq->Draw();")


def _macro_legend(L: list, var_names: list, mode: str, config: "PlotConfig") -> None:
    st = config.style
    x1, y1, x2, y2, entries_top = _legend_geometry(config, len(var_names))
    L.append(f"  TLegend *leg = new TLegend({x1:.4f}, {y1:.4f}, {x2:.4f}, {entries_top:.4f});")
    _macro_frame(L, "leg", st.legend_border, st.legend_fill)
    L.append(f"  leg->SetTextFont({st.font}); leg->SetTextSize({st.legend_text_size:.4g});")
    L.append(f"  leg->SetMargin({st.legend_symbol_width:.4g}); leg->SetNColumns({max(1, st.legend_columns)});")
    for vname, series in var_names:
        entry = "f" if (mode == "h" and series.fill_style > 0) else ("l" if mode == "h" else "lp")
        L.append(f'  leg->AddEntry({vname}, "{_c_esc(series.name)}", "{entry}");')
    L.append("  leg->Draw();")
    if config.legend_title.strip():
        h = _ALIGN_H.get(st.legend_header_align, 2)
        hx = {1: x1 + 0.01, 2: (x1 + x2) / 2, 3: x2 - 0.01}[h]
        hy = (y2 + entries_top + st.legend_header_gap) / 2
        font = _BOLD_FONT.get(st.font, st.font) if st.legend_header_bold else st.font
        L += [
            f'  TLatex *leg_header = new TLatex({hx:.4f}, {hy:.4f}, "{_c_esc(config.legend_title)}");',
            f"  leg_header->SetNDC(); leg_header->SetTextAlign({h * 10 + 2});",
            f"  leg_header->SetTextFont({font}); "
            f"leg_header->SetTextSize({st.legend_header_size or st.legend_text_size:.4g});",
            '  leg_header->SetName("legend_header"); leg_header->Draw();',
        ]


def _macro_th1f(L: list, config: PlotConfig) -> None:
    valid: list = []
    for i, series in enumerate(config.series):
        try:
            values = _get_1d_data(series)
        except PlotError:
            continue
        if values:
            valid.append((i, series, values))

    if not valid:
        L.append("  // No valid series data")
        return

    nbins = config.n_bins_x
    title_str = f"{_c_esc(config.title)};{_c_esc(config.x_title)};{_c_esc(config.y_title)}"
    # Same binning as _draw_th1f, so the macro's fits match the app's.
    xmin, xmax = _th1f_x_range(config, [values for _, _, values in valid])

    var_names = []
    for i, series, values in valid:
        n = len(values)
        vals_s = ", ".join(f"{v:.6g}" for v, _ in values)
        wgts_s = ", ".join(f"{w:.6g}" for _, w in values)
        vn = f"h_{i}"
        L += [
            f"  // Series: {series.name}",
            f"  const int N_{i} = {n};",
            f"  Double_t vals_{i}[] = {{{vals_s}}};",
            f"  Double_t wgts_{i}[] = {{{wgts_s}}};",
            f'  TH1F *{vn} = new TH1F("{_c_esc(series.name)}", "{title_str}",'
            f" {nbins}, {xmin:.6g}, {xmax:.6g});",
            f"  {vn}->SetDirectory(0);",
            f"  for (int j = 0; j < N_{i}; j++) {vn}->Fill(vals_{i}[j], wgts_{i}[j]);",
        ]
        if config.rebin_x > 1:
            L.append(f"  {vn}->Rebin({config.rebin_x});")
        L += [
            f'  {vn}->SetLineColor(TColor::GetColor("{series.color_hex}"));',
            f"  {vn}->SetLineWidth({series.line_width});",
        ]
        if series.fill_style > 0:
            L.append(f'  {vn}->SetFillColor(TColor::GetColor("{series.color_hex}"));')
            L.append(f"  {vn}->SetFillStyle({series.fill_style});")
        draw_opt = series.draw_style if not var_names else f"{series.draw_style} SAME"
        L.append(f'  {vn}->Draw("{draw_opt}");')
        if series.fit_enabled:
            use_range = (series.fit_x_min != series.fit_x_max)
            f_lo = series.fit_x_min if use_range else xmin
            f_hi = series.fit_x_max if use_range else xmax
            opt = "Q0R"
            fn = f"f_{i}"
            L += [
                f"  // Fit: {series.name}",
                f'  TF1 *{fn} = new TF1("{fn}", "{_c_esc(series.fit_function)}",'
                f" {f_lo:.6g}, {f_hi:.6g});",
                f'  {fn}->SetLineColor(TColor::GetColor("{series.color_hex}"));',
                f"  {fn}->SetLineStyle({config.style.fit_line_style});",
                f"  {fn}->SetLineWidth({config.style.fit_line_width or series.line_width + 1});",
                f'  {vn}->Fit({fn}, "{opt}");',
                f'  {fn}->Draw("SAME");',
            ]
        L.append("")
        var_names.append((vn, series))

    if config.log_y:
        # Bin contents decide the log range: build the same histograms here so the
        # macro gets exactly the app's numbers.
        tmp = []
        for k, (i, series, values) in enumerate(valid):
            h = ROOT.TH1F(f"rp_macro_ytmp_{k}", "", nbins, xmin, xmax)
            h.SetDirectory(0)
            for v, w in values:
                h.Fill(v, w)
            if config.rebin_x > 1:
                h.Rebin(config.rebin_x)
            tmp.append(h)
        y_lo, y_hi, _w = _th1f_y_range(config, tmp)
        L.append(f"  {var_names[0][0]}->GetYaxis()->SetRangeUser({y_lo:.6g}, {y_hi:.6g});")
    elif not (config.y_min == config.y_max == 0.0):
        L.append(f"  {var_names[0][0]}->GetYaxis()->SetRangeUser({config.y_min:.6g}, {config.y_max:.6g});")
    else:
        top = f"{var_names[0][0]}->GetMaximum()"
        for vn, _s in var_names[1:]:
            top = f"TMath::Max({top}, {vn}->GetMaximum())"
        L.append(f"  {var_names[0][0]}->GetYaxis()->SetRangeUser(0, 1.2 * {top});")

    L.append(f"  {var_names[0][0]}->GetXaxis()->SetTitleOffset({config.x_title_offset:.2f});")
    L.append(f"  {var_names[0][0]}->GetYaxis()->SetTitleOffset({config.y_title_offset:.2f});")
    _macro_axis(L, f"{var_names[0][0]}->GetXaxis()", config.style.axis_x, config.style.font)
    _macro_axis(L, f"{var_names[0][0]}->GetYaxis()", config.style.axis_y, config.style.font)

    if config.show_legend:
        _macro_legend(L, var_names, "h", config)


def _macro_tgraph(L: list, config: PlotConfig) -> None:
    L.append("  TMultiGraph *mg = new TMultiGraph();")
    L.append(f'  mg->SetTitle("{_c_esc(config.title)};{_c_esc(config.x_title)};{_c_esc(config.y_title)}");')
    L.append("")

    var_names = []
    fit_specs: list = []   # (vn, series, f_lo, f_hi, use_range)
    for i, series in enumerate(config.series):
        try:
            rows = _get_2col_data(series)
        except PlotError:
            continue
        if not rows:
            continue
        n = len(rows)
        xs_s = ", ".join(f"{x:.6g}" for x, _, _, _ in rows)
        ys_s = ", ".join(f"{y:.6g}" for _, y, _, _ in rows)
        exs_s = ", ".join(f"{ex:.6g}" for _, _, ex, _ in rows)
        eys_s = ", ".join(f"{ey:.6g}" for _, _, _, ey in rows)
        vn = f"g_{i}"
        L += [
            f"  // Series: {series.name}",
            f"  const int N_{i} = {n};",
            f"  Double_t x_{i}[] = {{{xs_s}}};",
            f"  Double_t y_{i}[] = {{{ys_s}}};",
            f"  Double_t ex_{i}[] = {{{exs_s}}};",
            f"  Double_t ey_{i}[] = {{{eys_s}}};",
            f"  TGraphErrors *{vn} = new TGraphErrors(N_{i}, x_{i}, y_{i}, ex_{i}, ey_{i});",
            f'  {vn}->SetTitle("{_c_esc(series.name)}");',
            f"  {vn}->SetMarkerStyle({series.marker_style});",
            f'  {vn}->SetMarkerColor(TColor::GetColor("{series.color_hex}"));',
            f"  {vn}->SetMarkerSize({series.marker_size:.2g});",
            f'  {vn}->SetLineColor(TColor::GetColor("{series.color_hex}"));',
            f"  {vn}->SetLineWidth({series.line_width});",
            f'  mg->Add({vn}, "{series.draw_style}");',
            "",
        ]
        var_names.append((vn, series))
        if series.fit_enabled:
            use_range = (series.fit_x_min != series.fit_x_max)
            if use_range:
                f_lo, f_hi = series.fit_x_min, series.fit_x_max
            else:
                xs = [x for x, _, _, _ in rows]
                f_lo, f_hi = min(xs), max(xs)
            fit_specs.append((vn, series, f_lo, f_hi, use_range))

    if not var_names:
        L.append("  // No valid series data")
        return

    L.append('  mg->Draw("A");')
    L.append(f"  mg->GetXaxis()->SetTitleOffset({config.x_title_offset:.2f});")
    L.append(f"  mg->GetYaxis()->SetTitleOffset({config.y_title_offset:.2f});")
    _macro_axis(L, "mg->GetXaxis()", config.style.axis_x, config.style.font)
    _macro_axis(L, "mg->GetYaxis()", config.style.axis_y, config.style.font)
    if not (config.x_min == config.x_max == 0.0):
        L.append(f"  mg->GetXaxis()->SetLimits({config.x_min:.6g}, {config.x_max:.6g});")
    if not (config.y_min == config.y_max == 0.0):
        L.append(f"  mg->GetYaxis()->SetRangeUser({config.y_min:.6g}, {config.y_max:.6g});")

    for vn, series, f_lo, f_hi, use_range in fit_specs:
        fn = f"f_{vn}"
        opt = "Q0R"
        L += [
            f"  // Fit: {series.name}",
            f'  TF1 *{fn} = new TF1("{fn}", "{_c_esc(series.fit_function)}",'
            f" {f_lo:.6g}, {f_hi:.6g});",
            f'  {fn}->SetLineColor(TColor::GetColor("{series.color_hex}"));',
            f"  {fn}->SetLineStyle({config.style.fit_line_style});",
            f"  {fn}->SetLineWidth({config.style.fit_line_width or series.line_width + 1});",
            f'  {vn}->Fit({fn}, "{opt}");',
            f'  {fn}->Draw("SAME");',
            "",
        ]

    if config.show_legend:
        _macro_legend(L, var_names, "g", config)


def _macro_th2f(L: list, config: PlotConfig) -> None:
    if not config.series:
        return
    series = config.series[0]
    try:
        rows = _get_3col_data(series)
    except PlotError:
        L.append("  // No valid data for TH2F")
        return
    if not rows:
        return

    xs = [r[0] for r in rows]; ys = [r[1] for r in rows]
    auto_x = (config.x_min == config.x_max == 0.0)
    auto_y = (config.y_min == config.y_max == 0.0)
    if auto_x:
        sx = max(xs) - min(xs) if max(xs) > min(xs) else 1.0
        xmin, xmax = min(xs) - sx * 0.05, max(xs) + sx * 0.05
    else:
        xmin, xmax = config.x_min, config.x_max
    if auto_y:
        sy = max(ys) - min(ys) if max(ys) > min(ys) else 1.0
        ymin, ymax = min(ys) - sy * 0.05, max(ys) + sy * 0.05
    else:
        ymin, ymax = config.y_min, config.y_max

    n = len(rows)
    xs_s = ", ".join(f"{r[0]:.6g}" for r in rows)
    ys_s = ", ".join(f"{r[1]:.6g}" for r in rows)
    ws_s = ", ".join(f"{r[2]:.6g}" for r in rows)
    title_str = (f"{_c_esc(config.title)};{_c_esc(config.x_title)};"
                 f"{_c_esc(config.y_title)};{_c_esc(config.z_title)}")

    if "COLZ" in config.th2f_draw_option or "CONT" in config.th2f_draw_option:
        L.append(f"  c->SetRightMargin({max(0.15, config.style.right_margin):.3f});")
    L += [
        f"  const int N = {n};",
        f"  Double_t x_[] = {{{xs_s}}};",
        f"  Double_t y_[] = {{{ys_s}}};",
        f"  Double_t w_[] = {{{ws_s}}};",
        f'  TH2F *h2 = new TH2F("{_c_esc(series.name)}", "{title_str}",'
        f" {config.n_bins_x}, {xmin:.6g}, {xmax:.6g},"
        f" {config.n_bins_y}, {ymin:.6g}, {ymax:.6g});",
        "  h2->SetDirectory(0);",
        "  for (int j = 0; j < N; j++) h2->Fill(x_[j], y_[j], w_[j]);",
        f'  h2->Draw("{config.th2f_draw_option}");',
    ]
    for ax, a in (("X", config.style.axis_x), ("Y", config.style.axis_y), ("Z", config.style.axis_z)):
        _macro_axis(L, f"h2->Get{ax}axis()", a, config.style.font)
    L.append("")


_MACRO_STYLE_TAG = "// ROOT_PLOTTER_STYLE:"


def _style_from_macro_text(code: str) -> Optional[StyleOptions]:
    """Return the StyleOptions embedded by export_macro, or None if absent/unreadable."""
    m = re.search(re.escape(_MACRO_STYLE_TAG) + r"\s*(\{.*\})\s*$", code, re.MULTILINE)
    if not m:
        return None
    try:
        return _style_from_dict(json.loads(m.group(1)))
    except (ValueError, TypeError):
        return None


def _frame_from_pave(pave) -> Tuple[int, bool]:
    """Inverse of _apply_frame / _macro_frame: (border line width, 0 = none; white fill)."""
    border = int(pave.GetLineWidth()) if int(pave.GetBorderSize()) > 0 else 0
    return border, int(pave.GetFillStyle()) == 1001


def export_macro(config: PlotConfig, output_path: str) -> None:
    """Generate a self-contained ROOT C macro that reproduces the current plot."""
    base = os.path.splitext(os.path.basename(output_path))[0]
    fname = re.sub(r"\W+", "_", base) or "plot"
    if fname and fname[0].isdigit():
        fname = "_" + fname

    L: List[str] = [
        f"void {fname}() {{",
        "  // Generated by ROOT Plotter",
        # Read back by load_macro() so Style-dialog settings survive a reload.
        f"  {_MACRO_STYLE_TAG} {json.dumps(asdict(config.style), separators=(',', ':'))}",
    ]
    _macro_gstyle(L, config)
    L.append(f'  TCanvas *c = new TCanvas("c", "", {CANVAS_WIDTH}, {CANVAS_HEIGHT});')
    L.append("")

    if config.plot_type.startswith("TH1F"):
        _macro_th1f(L, config)
    elif config.plot_type.startswith("TGraph"):
        _macro_tgraph(L, config)
    elif config.plot_type.startswith("TH2F"):
        _macro_th2f(L, config)

    if config.log_x:
        L.append("  c->SetLogx();")
    if config.log_y:
        L.append("  c->SetLogy();")
    if config.log_z and config.plot_type.startswith("TH2F"):
        L.append("  c->SetLogz();")
    if config.grid_x:
        L.append("  c->SetGridx();")
    if config.grid_y:
        L.append("  c->SetGridy();")

    if config.latex_text.strip():
        st = config.style
        lx1, ly1, lx2, ly2, margin = _latex_box_geometry(config)
        L += ["", f'  TPaveText *pave = new TPaveText({lx1:.4f}, {ly1:.4f}, {lx2:.4f}, {ly2:.4f}, "NDC");']
        _macro_frame(L, "pave", st.latex_border, st.latex_fill)
        L += [
            f"  pave->SetTextAlign(12); pave->SetTextFont({st.font}); pave->SetTextSize({st.latex_text_size:.4g});",
            f"  pave->SetMargin({margin:.4f});",
            f'  pave->AddText("{_c_esc(config.latex_text)}");',
            "  pave->Draw();",
        ]

    _macro_fit_eq_box(L, config)

    L += ["", "  c->Modified(); c->Update();", "}"]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# ROOT file export
# ---------------------------------------------------------------------------

def export_root(config: PlotConfig, output_path: str) -> None:
    """Save ROOT objects and the styled canvas to a .root file."""
    uid = uuid.uuid4().hex[:8]
    canvas, drawn, _warnings, _fit, _xrange = _render_to_canvas(config, uid)

    with _suppress_root_output():
        tfile = ROOT.TFile.Open(output_path, "RECREATE")
    if not tfile or tfile.IsZombie():
        raise PlotError(f"Cannot create ROOT file: {output_path}")

    canvas.Write("canvas")
    _data_classes = ("TH1F", "TH2F", "TMultiGraph", "TGraph", "TGraphErrors")
    for obj in drawn:
        if obj.ClassName() in _data_classes:
            obj.Write()

    tfile.Close()
    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise PlotError(f"ROOT failed to write file: {output_path}")


# ---------------------------------------------------------------------------
# C macro loading — run macro, introspect canvas, reconstruct PlotConfig
# ---------------------------------------------------------------------------

def _read_titles(obj, config: PlotConfig, with_z: bool = False) -> None:
    """Fill title / axis titles from a drawn TH1/TH2/TMultiGraph.

    TH1::SetTitle("t;x;y") moves the x/y parts onto the axes, so GetTitle() alone
    loses them; read the axes first and fall back to splitting the title string.
    """
    parts = (obj.GetTitle() or "").split(";")
    config.title = parts[0] if parts else ""

    def axis_title(getter, idx):
        try:
            ax = getter()
            t = str(ax.GetTitle()) if ax else ""
        except Exception:
            t = ""
        return t or (parts[idx] if len(parts) > idx else "")

    config.x_title = axis_title(obj.GetXaxis, 1)
    config.y_title = axis_title(obj.GetYaxis, 2)
    if with_z:
        config.z_title = axis_title(obj.GetZaxis, 3)


def _introspect_th1f(prims: list, config: PlotConfig, warnings: list) -> None:
    hists = [p for p in prims if p and p.InheritsFrom("TH1") and not p.InheritsFrom("TH2")]
    if not hists:
        return
    config.plot_type = "TH1F (1D Histogram)"
    h0 = hists[0]
    _read_titles(h0, config)
    config.n_bins_x = h0.GetNbinsX()
    config.x_min = h0.GetXaxis().GetXmin()
    config.x_max = h0.GetXaxis().GetXmax()
    config.x_title_offset = float(h0.GetXaxis().GetTitleOffset())
    config.y_title_offset = float(h0.GetYaxis().GetTitleOffset())

    for i, h in enumerate(hists):
        lines_data = []
        for b in range(1, h.GetNbinsX() + 1):
            content = h.GetBinContent(b)
            if content != 0.0:
                center = h.GetXaxis().GetBinCenter(b)
                lines_data.append(f"{center:.6g}  {content:.6g}")
        color_idx = int(h.GetLineColor())
        sd = SeriesData(
            name=h.GetName() or f"Series {i + 1}",
            raw_text="\n".join(lines_data),
            color_index=color_idx,
            color_hex=_color_to_hex(color_idx),
            line_width=int(h.GetLineWidth()),
            fill_style=int(h.GetFillStyle()),
            draw_style="HIST",
        )
        flist = h.GetListOfFunctions()
        if flist:
            for j in range(flist.GetSize()):
                f = flist.At(j)
                if f and "TF1" in (f.ClassName() or ""):
                    sd.fit_enabled  = True
                    sd.fit_function = f.GetTitle()
                    sd.fit_x_min, sd.fit_x_max = _fit_range_or_auto(
                        f, h.GetXaxis().GetXmin(), h.GetXaxis().GetXmax())
                    break
        config.series.append(sd)


def _fit_range_or_auto(f, auto_lo: float, auto_hi: float) -> Tuple[float, float]:
    """Return the TF1 range, or (0, 0) when it equals the automatic full range."""
    lo, hi = float(f.GetXmin()), float(f.GetXmax())
    tol = 1e-6 * max(1.0, abs(auto_hi - auto_lo))
    if abs(lo - auto_lo) <= tol and abs(hi - auto_hi) <= tol:
        return 0.0, 0.0
    return lo, hi


def _introspect_tgraph(prims: list, config: PlotConfig, warnings: list) -> None:
    config.plot_type = "TGraph (Scatter/Line)"
    mgs = [p for p in prims if p and p.ClassName() == "TMultiGraph"]
    bare = [p for p in prims
            if p and p.InheritsFrom("TGraph") and p.ClassName() != "TMultiGraph"]

    if mgs:
        mg = mgs[0]
        _read_titles(mg, config)
        if mg.GetXaxis():
            config.x_title_offset = float(mg.GetXaxis().GetTitleOffset())
            config.y_title_offset = float(mg.GetYaxis().GetTitleOffset())
        it = ROOT.TIter(mg.GetListOfGraphs())
        graph_opts: list = []
        g = it.Next()
        while g:
            raw = (it.GetOption() or "").strip().upper()
            graph_opts.append((g, "LP" if "L" in raw else "P"))
            g = it.Next()
        all_graphs = [go[0] for go in graph_opts]
    else:
        graph_opts = [(g, "LP") for g in bare]
        all_graphs = bare
        if bare:
            parts = bare[0].GetTitle().split(";")
            config.title = parts[0] if parts else ""
            config.x_title = parts[1] if len(parts) > 1 else ""
            config.y_title = parts[2] if len(parts) > 2 else ""

    for g, draw_style in graph_opts:
        if not g:
            continue
        n = g.GetN()
        has_err = "Errors" in g.ClassName() or "Asymm" in g.ClassName()
        rows = []
        for j in range(n):
            x, y = g.GetX()[j], g.GetY()[j]
            ex = g.GetEX()[j] if has_err else 0.0
            ey = g.GetEY()[j] if has_err else 0.0
            rows.append(f"{x:.6g}  {y:.6g}  {ex:.6g}  {ey:.6g}")
        color_idx = int(g.GetMarkerColor())
        sd = SeriesData(
            name=g.GetTitle() or f"Series {len(config.series) + 1}",
            raw_text="\n".join(rows),
            color_index=color_idx,
            color_hex=_color_to_hex(color_idx),
            marker_style=int(g.GetMarkerStyle()),
            marker_size=float(g.GetMarkerSize()),
            line_width=int(g.GetLineWidth()),
            draw_style=draw_style,
        )
        flist = g.GetListOfFunctions()
        if flist:
            for j in range(flist.GetSize()):
                f = flist.At(j)
                if f and "TF1" in (f.ClassName() or ""):
                    sd.fit_enabled  = True
                    sd.fit_function = f.GetTitle()
                    xs = [g.GetX()[k] for k in range(n)]
                    sd.fit_x_min, sd.fit_x_max = _fit_range_or_auto(f, min(xs), max(xs)) if xs else (0.0, 0.0)
                    break
        config.series.append(sd)


def _introspect_th2f(prims: list, config: PlotConfig, warnings: list) -> None:
    h2s = [p for p in prims if p and p.InheritsFrom("TH2")]
    if not h2s:
        return
    config.plot_type = "TH2F (2D Histogram)"
    h2 = h2s[0]
    _read_titles(h2, config, with_z=True)
    config.n_bins_x = h2.GetNbinsX()
    config.n_bins_y = h2.GetNbinsY()
    config.x_min = h2.GetXaxis().GetXmin()
    config.x_max = h2.GetXaxis().GetXmax()
    config.y_min = h2.GetYaxis().GetXmin()
    config.y_max = h2.GetYaxis().GetXmax()

    lines_data = []
    for ix in range(1, h2.GetNbinsX() + 1):
        for iy in range(1, h2.GetNbinsY() + 1):
            content = h2.GetBinContent(ix, iy)
            if content != 0.0:
                xc = h2.GetXaxis().GetBinCenter(ix)
                yc = h2.GetYaxis().GetBinCenter(iy)
                lines_data.append(f"{xc:.6g}  {yc:.6g}  {content:.6g}")

    config.series.append(SeriesData(
        name=h2.GetName() or "Data",
        raw_text="\n".join(lines_data),
    ))


def load_macro(path: str) -> Tuple[PlotConfig, List[str]]:
    """Execute a ROOT C macro, inspect its canvas, and return a reconstructed PlotConfig."""
    warnings_list: List[str] = []

    try:
        abs_path = os.path.abspath(path)
        filename = os.path.basename(abs_path)
        funcname = re.sub(r"\W+", "_", os.path.splitext(filename)[0])
        if funcname and funcname[0].isdigit():
            funcname = "_" + funcname

        # Read with Python to avoid ROOT's path resolver (which chokes on spaces)
        with open(abs_path, "r") as fh:
            code = fh.read()

        # Rename the entry function with a unique suffix before declaring so that
        # loading the same macro more than once doesn't cause a Cling redefinition
        # error (gInterpreter.Declare adds symbols permanently to the interpreter).
        unique_funcname = f"{funcname}_{uuid.uuid4().hex[:8]}"
        code_patched = re.sub(
            r"\bvoid\s+" + re.escape(funcname) + r"\b",
            f"void {unique_funcname}",
            code,
            count=1,
        )

        code_patched = _fix_multiline_strings(code_patched)

        n_before = ROOT.gROOT.GetListOfCanvases().GetSize()

        ok = ROOT.gInterpreter.Declare(code_patched)
        if not ok:
            raise PlotError("Macro compilation failed — check the terminal for errors.")

        func = getattr(ROOT, unique_funcname, None)
        if func is None:
            raise PlotError(
                f"Macro loaded but entry function '{funcname}' not found. "
                "Make sure the function name matches the file name."
            )
        func()
    except PlotError:
        raise
    except Exception as exc:
        raise PlotError(f"Failed to execute macro: {exc}") from exc

    clist = ROOT.gROOT.GetListOfCanvases()
    n_after = clist.GetSize()

    canvas = None
    if n_after > n_before:
        # At least one new canvas was created — take the last one
        canvas = clist.At(n_after - 1)
    else:
        # Fallback: look for a canvas named "c" (used by all macros we generate)
        obj = ROOT.gROOT.FindObject("c")
        if obj and obj.InheritsFrom("TCanvas"):
            canvas = obj

    if canvas is None:
        raise PlotError(
            "Macro did not create a TCanvas. "
            "Check the terminal for any compilation errors."
        )

    config = PlotConfig()
    embedded_style = _style_from_macro_text(code)
    if embedded_style is not None:
        config.style = embedded_style
    config.log_x = bool(canvas.GetLogx())
    config.log_y = bool(canvas.GetLogy())
    config.log_z = bool(canvas.GetLogz())
    config.grid_x = bool(canvas.GetGridx())
    config.grid_y = bool(canvas.GetGridy())
    config.pad_left   = float(canvas.GetLeftMargin())
    config.pad_bottom = float(canvas.GetBottomMargin())
    config.series = []

    pl = canvas.GetListOfPrimitives()
    prims = [pl.At(i) for i in range(pl.GetSize())]
    fit_eq_names: set = set()
    legend_header_y: Optional[float] = None

    # Legend and LaTeX overlay
    for p in prims:
        if not p:
            continue
        cn = p.ClassName()
        if cn == "TLegend":
            config.show_legend = True
            config.legend_x = float(p.GetX1NDC())
            config.legend_y = float(p.GetY2NDC())
            if embedded_style is None:
                config.style.legend_border, config.style.legend_fill = _frame_from_pave(p)
            hdr = p.GetHeader()
            if hdr:
                config.legend_title = str(hdr)
        elif cn == "TLatex" and p.GetName() == "legend_header":
            config.legend_title = str(p.GetTitle())
            legend_header_y = float(p.GetY())
        elif cn == "TPaveText" and p.GetName() == "fit_eq":
            config.fit_eq_x = float(p.GetX1NDC())
            config.fit_eq_y = float(p.GetY2NDC())
            if embedded_style is None:
                config.style.fit_eq_border, config.style.fit_eq_fill = _frame_from_pave(p)
            ll = p.GetListOfLines()
            fit_eq_names = {str(ll.At(j).GetName()) for j in range(ll.GetSize())} if ll else set()
        elif cn == "TPaveText" and p.GetName() != "title":
            ll = p.GetListOfLines()
            if ll and ll.GetSize() > 0:
                t = ll.At(0)
                if t:
                    config.latex_text = t.GetTitle()
            config.latex_x = float(p.GetX1NDC())
            config.latex_y = float(p.GetY1NDC())
            if embedded_style is None:
                config.style.latex_border, config.style.latex_fill = _frame_from_pave(p)

    # The exported TLegend box covers only the entries; the title sits above it at
    # hy = (y2 + entries_top + gap) / 2 (see _macro_legend). Recover the real top edge.
    if legend_header_y is not None and config.show_legend:
        entries_top = config.legend_y
        y2 = 2.0 * legend_header_y - entries_top - config.style.legend_header_gap
        if entries_top < y2 <= 1.0:
            config.legend_y = y2

    # Detect plot type and extract data
    for p in prims:
        if not p:
            continue
        try:
            if p.InheritsFrom("TH2"):
                _introspect_th2f(prims, config, warnings_list)
                break
            elif p.InheritsFrom("TH1"):
                _introspect_th1f(prims, config, warnings_list)
                break
            elif p.ClassName() == "TMultiGraph":
                _introspect_tgraph(prims, config, warnings_list)
                break
            elif p.InheritsFrom("TGraph"):
                _introspect_tgraph(prims, config, warnings_list)
                break
        except Exception as exc:
            warnings_list.append(f"Introspection warning: {exc}")

    if not config.series:
        raise PlotError("No recognizable plot objects (TH1, TGraph, TH2) found in macro canvas.")

    for s in config.series:
        if s.fit_enabled and s.name in fit_eq_names:
            s.fit_show_eq = True

    return config, warnings_list


# ---------------------------------------------------------------------------
# GUI: ScalableImageLabel
# ---------------------------------------------------------------------------

class ScalableImageLabel(QLabel):
    """QLabel that scales its pixmap to fill available space.

    The legend and fit-equation box can be dragged (legend_moved / fit_eq_moved).
    A click without dragging emits element_clicked with the element under the cursor:
    legend, fit_eq, latex, axis_x, axis_y, axis_z, title or frame.
    """

    legend_moved    = pyqtSignal(float, float)   # (legend_x, legend_y) NDC
    fit_eq_moved    = pyqtSignal(float, float)   # (fit_eq_x, fit_eq_y) NDC
    element_clicked = pyqtSignal(str)

    _CLICK_SLOP = 4   # pixels a press may move and still count as a click

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._source_pixmap: Optional[QPixmap] = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(300, 200)
        self._show_placeholder()
        self.setStyleSheet("background: #1e1e1e;")
        self.setMouseTracking(True)

        # Legend drag state (all in NDC: y=0 bottom, y=1 top)
        self._legend_ndc: Optional[QRectF] = None
        self._drag_active = False
        self._drag_start_widget: Optional[QPointF] = None
        self._drag_ndc_anchor: Optional[tuple] = None
        self._drag_offset_ndc: Optional[tuple] = None
        self._drag_current_ndc: Optional[tuple] = None

        # Fit equation box drag state
        self._fit_eq_ndc: Optional[QRectF] = None
        self._feq_drag_active = False
        self._feq_drag_offset_ndc: Optional[tuple] = None
        self._feq_drag_current_ndc: Optional[tuple] = None

        self._latex_ndc: Optional[QRectF] = None
        self._frame_ndc: Optional[QRectF] = None
        self._press_pos: Optional[QPointF] = None

    def _show_placeholder(self) -> None:
        self.setText("No plot yet.\nConfigure settings and click Update Plot.")
        self.setStyleSheet(
            "background: #1e1e1e; color: #888; font-size: 14px;"
        )

    def set_plot_pixmap(self, pm: QPixmap) -> None:
        self._source_pixmap = pm
        self.setStyleSheet("background: #1e1e1e;")
        self._rescale()

    def clear_plot(self) -> None:
        self._source_pixmap = None
        self._legend_ndc = None
        self._fit_eq_ndc = None
        self._latex_ndc = None
        self._frame_ndc = None
        self.setPixmap(QPixmap())
        self.setToolTip("")
        self._show_placeholder()

    def set_element_rects(self, latex: Optional[tuple], frame: Optional[tuple]) -> None:
        """Register the LaTeX box and plot frame as (x1, y1, x2, y2) NDC, or None."""
        def _rect(r):
            return QRectF(r[0], r[1], r[2] - r[0], r[3] - r[1]) if r else None
        self._latex_ndc = _rect(latex)
        self._frame_ndc = _rect(frame)
        self.setToolTip("Click a plot element to edit its style; drag the legend or fit box to move it")

    def set_legend_ndc(self, x1: float, y1: float, x2: float, y2: float) -> None:
        """Register the current legend bounding box in NDC (y=0 bottom)."""
        if x1 == x2 == y1 == y2 == 0:
            self._legend_ndc = None
        else:
            self._legend_ndc = QRectF(x1, y1, x2 - x1, y2 - y1)

    def set_fit_eq_ndc(self, x1: float, y1: float, x2: float, y2: float) -> None:
        """Register the fit equation box bounding box in NDC (y=0 bottom)."""
        if x1 == x2 == y1 == y2 == 0:
            self._fit_eq_ndc = None
        else:
            self._fit_eq_ndc = QRectF(x1, y1, x2 - x1, y2 - y1)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source_pixmap and not self._source_pixmap.isNull():
            self.setText("")
            scaled = self._source_pixmap.scaled(
                self.width() - 4,
                self.height() - 4,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self.setPixmap(scaled)

    # --- coordinate helpers -------------------------------------------------

    def _image_rect(self) -> Optional[tuple]:
        """Return (ox, oy, pw, ph) — offset and size of the displayed pixmap."""
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        pw, ph = pm.width(), pm.height()
        ox = (self.width() - pw) / 2
        oy = (self.height() - ph) / 2
        return ox, oy, pw, ph

    def _widget_to_ndc(self, pt: QPointF):
        ir = self._image_rect()
        if ir is None:
            return None, None
        ox, oy, pw, ph = ir
        rx = (pt.x() - ox) / pw
        ry = 1.0 - (pt.y() - oy) / ph   # flip y: ROOT y=0 is bottom
        return rx, ry

    def _ndc_to_widget(self, nx: float, ny: float) -> QPointF:
        ir = self._image_rect()
        if ir is None:
            return QPointF()
        ox, oy, pw, ph = ir
        return QPointF(ox + nx * pw, oy + (1.0 - ny) * ph)

    def _ndc_rect_to_widget(self, r: QRectF) -> "QRectF":
        """Convert NDC QRectF (y1=bottom) to widget-pixel QRectF (y1=top)."""
        tl = self._ndc_to_widget(r.x(), r.y() + r.height())  # NDC top = y2
        br = self._ndc_to_widget(r.x() + r.width(), r.y())   # NDC bottom = y1
        return QRectF(tl, br)

    def _over_legend(self, pt: QPointF) -> bool:
        if self._legend_ndc is None:
            return False
        nx, ny = self._widget_to_ndc(pt)
        if nx is None:
            return False
        return self._legend_ndc.contains(QPointF(nx, ny))

    def _over_fit_eq(self, pt: QPointF) -> bool:
        if self._fit_eq_ndc is None:
            return False
        nx, ny = self._widget_to_ndc(pt)
        if nx is None:
            return False
        return self._fit_eq_ndc.contains(QPointF(nx, ny))

    def _element_at(self, pt: QPointF) -> Optional[str]:
        """Name of the plot element under a widget point (overlays first, then frame regions)."""
        nx, ny = self._widget_to_ndc(pt)
        if nx is None or not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return None
        p = QPointF(nx, ny)
        if self._fit_eq_ndc is not None and self._fit_eq_ndc.contains(p):
            return "fit_eq"
        if self._legend_ndc is not None and self._legend_ndc.contains(p):
            return "legend"
        if self._latex_ndc is not None and self._latex_ndc.contains(p):
            return "latex"
        f = self._frame_ndc
        if f is None:
            return None
        left, bottom, right, top = f.x(), f.y(), f.x() + f.width(), f.y() + f.height()
        if ny > top:
            return "title"
        if left <= nx <= right:
            return "frame" if ny >= bottom else "axis_x"
        if bottom <= ny <= top:
            return "axis_y" if nx < left else "axis_z"
        return None

    # --- mouse events -------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            pt = QPointF(event.pos())
            self._press_pos = pt
            if self._over_fit_eq(pt):
                nx, ny = self._widget_to_ndc(pt)
                self._feq_drag_active = True
                r = self._fit_eq_ndc
                self._feq_drag_offset_ndc = (nx - r.x(), ny - (r.y() + r.height()))
                self._feq_drag_current_ndc = (r.x(), r.y() + r.height())
                event.accept()
                return
            if self._over_legend(pt):
                nx, ny = self._widget_to_ndc(pt)
                self._drag_active = True
                self._drag_start_widget = pt
                r = self._legend_ndc
                self._drag_offset_ndc = (nx - r.x(), ny - (r.y() + r.height()))
                self._drag_ndc_anchor = (r.x(), r.y() + r.height())
                self._drag_current_ndc = self._drag_ndc_anchor
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pt = QPointF(event.pos())
        if self._feq_drag_active:
            nx, ny = self._widget_to_ndc(pt)
            if nx is not None:
                off_x, off_y = self._feq_drag_offset_ndc
                self._feq_drag_current_ndc = (nx - off_x, ny - off_y)
                self.update()
            event.accept()
        elif self._drag_active:
            nx, ny = self._widget_to_ndc(pt)
            if nx is not None:
                off_x, off_y = self._drag_offset_ndc
                self._drag_current_ndc = (nx - off_x, ny - off_y)
                self.update()
            event.accept()
        else:
            element = self._element_at(pt)
            if element in ("fit_eq", "legend"):
                self.setCursor(Qt.SizeAllCursor)
            elif element is not None:
                self.setCursor(Qt.PointingHandCursor)
            else:
                self.setCursor(Qt.ArrowCursor)
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        pt = QPointF(event.pos())
        press = self._press_pos
        self._press_pos = None
        is_click = press is not None and (pt - press).manhattanLength() <= self._CLICK_SLOP
        clicked = self._element_at(press) if is_click else None

        if self._feq_drag_active:
            if not is_click and self._feq_drag_current_ndc:
                self.fit_eq_moved.emit(*self._feq_drag_current_ndc)
            self._feq_drag_active = False
            self._feq_drag_offset_ndc = None
            self._feq_drag_current_ndc = None
        elif self._drag_active:
            if not is_click and self._drag_current_ndc:
                self.legend_moved.emit(*self._drag_current_ndc)
            self._drag_active = False
            self._drag_start_widget = None
            self._drag_current_ndc = None
            self._drag_ndc_anchor = None
            self._drag_offset_ndc = None
        elif clicked is None:
            super().mouseReleaseEvent(event)
            return
        self.update()
        event.accept()
        if clicked is not None:
            self.element_clicked.emit(clicked)

    # --- paint overlay during drag ------------------------------------------

    def paintEvent(self, event) -> None:
        super().paintEvent(event)

        def _draw_ghost(painter, ndc_rect, current_ndc):
            new_x, new_y = current_ndc
            drag_rect_ndc = QRectF(new_x, new_y - ndc_rect.height(), ndc_rect.width(), ndc_rect.height())
            w_rect = self._ndc_rect_to_widget(drag_rect_ndc)
            painter.fillRect(w_rect, QColor(255, 255, 255, 40))
            pen = QPen(QColor(255, 255, 255, 200))
            pen.setWidth(1)
            pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.drawRect(w_rect)

        if self._image_rect() is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)

        if self._drag_active and self._drag_current_ndc is not None and self._legend_ndc is not None:
            _draw_ghost(painter, self._legend_ndc, self._drag_current_ndc)

        if self._feq_drag_active and self._feq_drag_current_ndc is not None and self._fit_eq_ndc is not None:
            _draw_ghost(painter, self._fit_eq_ndc, self._feq_drag_current_ndc)

        painter.end()


# ---------------------------------------------------------------------------
# GUI: SeriesWidget
# ---------------------------------------------------------------------------

class SeriesWidget(QWidget):
    """UI for one data series."""

    changed = pyqtSignal()

    def __init__(self, index: int, plot_type: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._index = index
        self._plot_type = plot_type
        self._color_hex = ROOT_COLORS[index % len(ROOT_COLORS)][2]
        self._color_root = ROOT_COLORS[index % len(ROOT_COLORS)][1]
        self._csv_full_path = ""
        self._root_full_path: str = ""
        self._root_keys: List[Tuple[str, str]] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Header: name + duplicate + remove
        header = QHBoxLayout()
        self.name_edit = QLineEdit(f"Series {self._index + 1}")
        self.name_edit.setPlaceholderText("Series name (for legend)")
        self.name_edit.textChanged.connect(self.changed)
        self.duplicate_btn = QPushButton("Duplicate")
        self.duplicate_btn.setFixedWidth(72)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setFixedWidth(65)
        self.move_up_btn = QPushButton("\u25b2")
        self.move_up_btn.setFixedWidth(28)
        self.move_up_btn.setToolTip("Move series up (earlier in legend and fit box, drawn below)")
        self.move_down_btn = QPushButton("\u25bc")
        self.move_down_btn.setFixedWidth(28)
        self.move_down_btn.setToolTip("Move series down (later in legend and fit box, drawn on top)")
        header.addWidget(QLabel("Name:"))
        header.addWidget(self.name_edit, 1)
        header.addWidget(self.move_up_btn)
        header.addWidget(self.move_down_btn)
        header.addWidget(self.duplicate_btn)
        header.addWidget(self.remove_btn)
        layout.addLayout(header)

        # Appearance: color + marker + draw style
        appearance = QHBoxLayout()

        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(60, 24)
        self._update_color_button()
        self.color_btn.clicked.connect(self._pick_color)
        appearance.addWidget(QLabel("Color:"))
        appearance.addWidget(self.color_btn)

        self.marker_combo = QComboBox()
        for label, _ in ROOT_MARKERS:
            self.marker_combo.addItem(label)
        self.marker_combo.currentIndexChanged.connect(self.changed)
        self._marker_label = QLabel("Marker:")
        appearance.addWidget(self._marker_label)
        appearance.addWidget(self.marker_combo)

        self.style_combo = QComboBox()
        self._populate_style_combo()
        self.style_combo.currentIndexChanged.connect(self.changed)
        appearance.addWidget(QLabel("Style:"))
        appearance.addWidget(self.style_combo, 1)
        layout.addLayout(appearance)

        # Line width / Marker size
        lw_row = QHBoxLayout()
        lw_row.addWidget(QLabel("Line width:"))
        self.lw_spin = QSpinBox()
        self.lw_spin.setRange(1, 8)
        self.lw_spin.setValue(2)
        self.lw_spin.valueChanged.connect(self.changed)
        lw_row.addWidget(self.lw_spin)
        self._ms_label = QLabel("Marker size:")
        self.ms_spin = QDoubleSpinBox()
        self.ms_spin.setRange(0.1, 5.0)
        self.ms_spin.setSingleStep(0.1)
        self.ms_spin.setDecimals(1)
        self.ms_spin.setValue(1.2)
        self.ms_spin.valueChanged.connect(self.changed)
        lw_row.addWidget(self._ms_label)
        lw_row.addWidget(self.ms_spin)
        lw_row.addStretch()
        layout.addLayout(lw_row)

        # Fit controls
        fit_row_a = QHBoxLayout()
        self.fit_cb = QCheckBox("Fit:")
        self.fit_cb.toggled.connect(self._on_fit_toggled)
        self.fit_cb.toggled.connect(self.changed)
        fit_row_a.addWidget(self.fit_cb)
        self.fit_func_combo = QComboBox()
        for fn in FIT_FUNCTIONS:
            self.fit_func_combo.addItem(fn)
        self.fit_func_combo.currentIndexChanged.connect(self._on_fit_func_changed)
        self.fit_func_combo.currentIndexChanged.connect(self.changed)
        fit_row_a.addWidget(self.fit_func_combo)
        self.fit_formula_edit = QLineEdit()
        self.fit_formula_edit.setPlaceholderText("e.g. [0]*x+[1]")
        self.fit_formula_edit.textChanged.connect(self.changed)
        self.fit_formula_edit.setVisible(False)
        fit_row_a.addWidget(self.fit_formula_edit, 1)
        self.fit_show_eq_cb = QCheckBox("Show on plot")
        self.fit_show_eq_cb.toggled.connect(self.changed)
        fit_row_a.addWidget(self.fit_show_eq_cb)
        fit_row_a.addStretch()
        layout.addLayout(fit_row_a)

        fit_row_b = QHBoxLayout()
        self._fit_range_label = QLabel("X range:")
        fit_row_b.addWidget(self._fit_range_label)
        self.fit_xmin_spin = QDoubleSpinBox()
        self.fit_xmin_spin.setRange(-1e9, 1e9)
        self.fit_xmin_spin.setDecimals(4)
        self.fit_xmin_spin.setSingleStep(0.001)
        self.fit_xmin_spin.setValue(0.0)
        self.fit_xmin_spin.valueChanged.connect(self.changed)
        fit_row_b.addWidget(self.fit_xmin_spin)
        self._fit_range_to_lbl = QLabel("to")
        fit_row_b.addWidget(self._fit_range_to_lbl)
        self.fit_xmax_spin = QDoubleSpinBox()
        self.fit_xmax_spin.setRange(-1e9, 1e9)
        self.fit_xmax_spin.setDecimals(4)
        self.fit_xmax_spin.setSingleStep(0.001)
        self.fit_xmax_spin.setValue(0.0)
        self.fit_xmax_spin.valueChanged.connect(self.changed)
        fit_row_b.addWidget(self.fit_xmax_spin)
        fit_row_b.addStretch()
        self._fit_range_row = fit_row_b
        layout.addLayout(fit_row_b)

        self.fit_result_lbl = QLabel()
        self.fit_result_lbl.setStyleSheet(
            "font-family: monospace; font-size: 11px; color: #448844;"
        )
        self.fit_result_lbl.setWordWrap(True)
        self.fit_result_lbl.hide()
        layout.addWidget(self.fit_result_lbl)

        self._update_fit_range_visibility()

        # Data input toggle
        input_toggle = QHBoxLayout()
        self.paste_radio = QRadioButton("Paste data")
        self.csv_radio = QRadioButton("Load CSV")
        self.root_radio = QRadioButton("ROOT File")
        self.paste_radio.setChecked(True)
        self.paste_radio.toggled.connect(self._toggle_input_mode)
        self.csv_radio.toggled.connect(self._toggle_input_mode)
        self.root_radio.toggled.connect(self._toggle_input_mode)
        input_toggle.addWidget(self.paste_radio)
        input_toggle.addWidget(self.csv_radio)
        input_toggle.addWidget(self.root_radio)
        input_toggle.addStretch()
        layout.addLayout(input_toggle)

        # Stacked widget: paste | CSV | ROOT
        self.input_stack = QStackedWidget()

        paste_page = QWidget()
        paste_layout = QVBoxLayout(paste_page)
        paste_layout.setContentsMargins(0, 0, 0, 0)
        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText(self._placeholder_text())
        self.text_edit.setMinimumHeight(60)
        self.text_edit.setMaximumHeight(160)
        self.text_edit.textChanged.connect(self.changed)
        paste_layout.addWidget(self.text_edit)
        self.input_stack.addWidget(paste_page)

        csv_page = QWidget()
        csv_layout = QVBoxLayout(csv_page)
        csv_layout.setContentsMargins(0, 0, 0, 0)
        csv_row = QHBoxLayout()
        self.csv_path_label = QLabel("No file selected")
        self.csv_path_label.setWordWrap(True)
        self.csv_browse_btn = QPushButton("Browse...")
        self.csv_browse_btn.clicked.connect(self._browse_csv)
        csv_row.addWidget(self.csv_path_label, 1)
        csv_row.addWidget(self.csv_browse_btn)
        csv_layout.addLayout(csv_row)
        self.input_stack.addWidget(csv_page)

        # ROOT File page (index 2)
        root_page = QWidget()
        root_vbox = QVBoxLayout(root_page)
        root_vbox.setContentsMargins(0, 0, 0, 0)
        root_vbox.setSpacing(4)

        file_row = QHBoxLayout()
        self._root_browse_btn = QPushButton("Browse .root…")
        self._root_file_label = QLabel("No file selected")
        self._root_file_label.setWordWrap(True)
        file_row.addWidget(self._root_browse_btn)
        file_row.addWidget(self._root_file_label, 1)
        root_vbox.addLayout(file_row)

        obj_row = QHBoxLayout()
        obj_row.addWidget(QLabel("Object:"))
        self._root_obj_combo = QComboBox()
        obj_row.addWidget(self._root_obj_combo, 1)
        root_vbox.addLayout(obj_row)

        self._root_branch_widget = QWidget()
        bvbox = QVBoxLayout(self._root_branch_widget)
        bvbox.setContentsMargins(0, 0, 0, 0)
        bvbox.setSpacing(2)
        self._root_x_combo = QComboBox()
        self._root_y_combo = QComboBox()
        self._root_w_combo = QComboBox()
        for lbl, cb in [("X / Value:", self._root_x_combo),
                         ("Y branch:", self._root_y_combo),
                         ("W / Z branch:", self._root_w_combo)]:
            brow = QHBoxLayout()
            lbl_w = QLabel(lbl)
            lbl_w.setFixedWidth(72)
            brow.addWidget(lbl_w)
            brow.addWidget(cb, 1)
            bvbox.addLayout(brow)
        self._root_branch_widget.hide()
        root_vbox.addWidget(self._root_branch_widget)

        self.input_stack.addWidget(root_page)

        self._root_browse_btn.clicked.connect(self._browse_root)
        self._root_obj_combo.currentIndexChanged.connect(self._on_root_obj_changed)

        layout.addWidget(self.input_stack)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        layout.addWidget(line)

        self._refresh_visibility()

    def _placeholder_text(self) -> str:
        if self._plot_type.startswith("TH1F"):
            return "Values (space/comma/newline separated):\n1.5 2.3 4.1 0.8 3.2"
        if self._plot_type.startswith("TGraph"):
            return "x y [±x ±y] — one row per point:\n1.0 2.0\n3.0 4.5 0.1 0.2"
        return "x y [weight] — one row per bin:\n1.0 2.0 3.5\n4.0 5.0"

    def _populate_style_combo(self) -> None:
        self.style_combo.blockSignals(True)
        self.style_combo.clear()
        styles = TH1F_DRAW_STYLES if self._plot_type.startswith("TH1F") else TGRAPH_DRAW_STYLES
        for label, _ in styles:
            self.style_combo.addItem(label)
        self.style_combo.blockSignals(False)

    def _refresh_visibility(self) -> None:
        is_graph = self._plot_type.startswith("TGraph")
        is_th2f  = self._plot_type.startswith("TH2F")
        self._marker_label.setVisible(is_graph)
        self.marker_combo.setVisible(is_graph)
        self._ms_label.setVisible(is_graph)
        self.ms_spin.setVisible(is_graph)
        # Fit controls only for TH1F and TGraph
        fit_ok = not is_th2f
        self.fit_cb.setVisible(fit_ok)
        self.fit_func_combo.setVisible(fit_ok)
        self.fit_formula_edit.setVisible(
            fit_ok and self.fit_func_combo.currentText() == "Custom..."
        )
        if is_th2f:
            self.fit_result_lbl.hide()
        self._update_fit_range_visibility()

    def _on_fit_toggled(self, checked: bool) -> None:
        self._update_fit_range_visibility()
        if not checked:
            self.fit_result_lbl.hide()

    def _on_fit_func_changed(self) -> None:
        is_custom = self.fit_func_combo.currentText() == "Custom..."
        is_th2f   = self._plot_type.startswith("TH2F")
        self.fit_formula_edit.setVisible(is_custom and not is_th2f)

    def _update_fit_range_visibility(self) -> None:
        is_th2f = self._plot_type.startswith("TH2F")
        show = self.fit_cb.isChecked() and not is_th2f
        self._fit_range_label.setVisible(show)
        self.fit_xmin_spin.setVisible(show)
        self._fit_range_to_lbl.setVisible(show)
        self.fit_xmax_spin.setVisible(show)
        self.fit_show_eq_cb.setVisible(show)

    def set_fit_result(self, text: str) -> None:
        self.fit_result_lbl.setText(text)
        self.fit_result_lbl.show()

    def _toggle_input_mode(self) -> None:
        if self.paste_radio.isChecked():
            self.input_stack.setCurrentIndex(0)
        elif self.csv_radio.isChecked():
            self.input_stack.setCurrentIndex(1)
        else:
            self.input_stack.setCurrentIndex(2)
        self.changed.emit()

    def _browse_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load CSV File", "", "CSV Files (*.csv *.tsv *.txt);;All Files (*)"
        )
        if path:
            self._csv_full_path = path
            self.csv_path_label.setText(os.path.basename(path))
            self.csv_path_label.setToolTip(path)
            self.changed.emit()

    def _browse_root(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open ROOT File", "", "ROOT Files (*.root);;All Files (*)"
        )
        if not path:
            return
        keys = _browse_root_file(path)
        if not keys:
            QMessageBox.warning(self, "ROOT File", "No browsable objects found in file.")
            return
        self._root_full_path = path
        self._root_keys = keys
        self._root_file_label.setText(os.path.basename(path))
        self._root_file_label.setToolTip(path)
        self._root_obj_combo.blockSignals(True)
        self._root_obj_combo.clear()
        for kname, cls in keys:
            self._root_obj_combo.addItem(f"{kname}  [{cls}]")
        self._root_obj_combo.blockSignals(False)
        self._on_root_obj_changed()
        self.changed.emit()

    def _on_root_obj_changed(self) -> None:
        idx = self._root_obj_combo.currentIndex()
        if idx < 0 or idx >= len(self._root_keys):
            self._root_branch_widget.hide()
            return
        _, cls = self._root_keys[idx]
        is_tree = cls in ("TTree", "TNtuple")
        self._root_branch_widget.setVisible(is_tree)
        if is_tree:
            branches = _get_tree_branches(self._root_full_path, self._root_keys[idx][0])
            for cb in (self._root_x_combo, self._root_y_combo, self._root_w_combo):
                cb.clear()
            self._root_y_combo.addItem("— none —", "")
            self._root_w_combo.addItem("— none —", "")
            for bname, btype in branches:
                label = f"{bname} ({btype})"
                for cb in (self._root_x_combo, self._root_y_combo, self._root_w_combo):
                    cb.addItem(label, bname)
        self.changed.emit()

    def _pick_color(self) -> None:
        initial = QColor(self._color_hex)
        color = QColorDialog.getColor(initial, self, "Pick Series Color")
        if color.isValid():
            self._color_hex = color.name()
            r, g, b = color.redF(), color.greenF(), color.blueF()
            self._color_root = ROOT.TColor.GetColor(r, g, b)
            self._update_color_button()
            self.changed.emit()

    def _update_color_button(self) -> None:
        self.color_btn.setStyleSheet(
            f"background-color: {self._color_hex}; border: 1px solid #555;"
        )

    def refresh_for_plot_type(self, plot_type: str) -> None:
        self._plot_type = plot_type
        self._populate_style_combo()
        self._refresh_visibility()
        self.text_edit.setPlaceholderText(self._placeholder_text())

    def get_series_data(self) -> SeriesData:
        if self._plot_type.startswith("TH1F"):
            style_list = TH1F_DRAW_STYLES
        else:
            style_list = TGRAPH_DRAW_STYLES

        idx = self.style_combo.currentIndex()
        draw_style = style_list[idx][1] if 0 <= idx < len(style_list) else style_list[0][1]
        fill_style = 3004 if "F" in draw_style else 0

        marker_idx = self.marker_combo.currentIndex()
        marker_style = ROOT_MARKERS[marker_idx][1] if 0 <= marker_idx < len(ROOT_MARKERS) else ROOT.kFullCircle

        fit_func_text = self.fit_func_combo.currentText()
        if fit_func_text == "Custom...":
            fit_func_text = self.fit_formula_edit.text().strip() or "gaus"

        root_obj_idx = self._root_obj_combo.currentIndex()
        root_object = self._root_keys[root_obj_idx][0] if self._root_keys and root_obj_idx >= 0 else ""
        root_x_branch = self._root_x_combo.currentData() or ""
        root_y_val = self._root_y_combo.currentData()
        root_y_branch = root_y_val if root_y_val else ""
        root_w_val = self._root_w_combo.currentData()
        root_w_branch = root_w_val if root_w_val else ""

        return SeriesData(
            name=self.name_edit.text() or f"Series {self._index + 1}",
            raw_text=self.text_edit.toPlainText(),
            csv_path=self._csv_full_path,
            use_csv=self.csv_radio.isChecked(),
            color_index=self._color_root,
            color_hex=self._color_hex,
            marker_style=marker_style,
            draw_style=draw_style,
            line_width=self.lw_spin.value(),
            marker_size=self.ms_spin.value(),
            fill_style=fill_style,
            fit_enabled=self.fit_cb.isChecked(),
            fit_function=fit_func_text,
            fit_x_min=self.fit_xmin_spin.value(),
            fit_x_max=self.fit_xmax_spin.value(),
            fit_show_eq=self.fit_show_eq_cb.isChecked(),
            root_path=self._root_full_path,
            root_object=root_object,
            root_x_branch=root_x_branch,
            root_y_branch=root_y_branch,
            root_w_branch=root_w_branch,
            use_root=self.root_radio.isChecked(),
        )


# ---------------------------------------------------------------------------
# GUI: PlotSettingsPanel
# ---------------------------------------------------------------------------

class PlotSettingsPanel(QScrollArea):
    """Scrollable left panel with all plot configuration widgets."""

    config_changed = pyqtSignal()
    style_replaced = pyqtSignal()   # style set from outside the Style dialog (undo, load)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumWidth(250)

        self._series_widgets: List[SeriesWidget] = []
        self._plot_type = PLOT_TYPES[0]
        self._legend_x: float = 0.65
        self._legend_y: float = 0.92
        self._fit_eq_x: float = 0.65
        self._fit_eq_y: float = 0.75
        self._style = StyleOptions()

        inner = QWidget()
        self._main_layout = QVBoxLayout(inner)
        self._main_layout.setSpacing(6)
        self._main_layout.setContentsMargins(6, 6, 6, 6)
        self.setWidget(inner)

        self._build_plot_type_section()
        self._build_titles_section()
        self._build_binning_section()
        self._build_axis_range_section()
        self._build_options_section()
        self._build_axis_style_section()
        self._build_latex_section()
        self._build_series_section()
        self._main_layout.addStretch()

        self._add_series()

    # --- Section builders ---

    def _build_plot_type_section(self) -> None:
        grp = QGroupBox("Plot Type")
        lay = QVBoxLayout(grp)
        self.plot_type_combo = QComboBox()
        for pt in PLOT_TYPES:
            self.plot_type_combo.addItem(pt)
        self.plot_type_combo.currentIndexChanged.connect(self._on_plot_type_changed)
        lay.addWidget(self.plot_type_combo)
        self._main_layout.addWidget(grp)

    def _build_titles_section(self) -> None:
        grp = QGroupBox("Titles")
        form_layout = QVBoxLayout(grp)

        def row(label: str, placeholder: str) -> QLineEdit:
            h = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setFixedWidth(55)
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            edit.textChanged.connect(self.config_changed)
            h.addWidget(lbl)
            h.addWidget(edit)
            form_layout.addLayout(h)
            return edit

        self.title_edit = row("Title:", "Plot title (supports ROOT LaTeX)")
        self.x_title_edit = row("X axis:", "X axis label")
        self.y_title_edit = row("Y axis:", "Y axis label")
        self.z_title_edit = row("Z axis:", "Z axis label (TH2F only)")
        self._main_layout.addWidget(grp)

    def _build_binning_section(self) -> None:
        self._binning_grp = QGroupBox("Binning")
        lay = QHBoxLayout(self._binning_grp)

        lay.addWidget(QLabel("Bins X:"))
        self.nbins_x_spin = QSpinBox()
        self.nbins_x_spin.setRange(1, 2000)
        self.nbins_x_spin.setValue(50)
        self.nbins_x_spin.valueChanged.connect(self.config_changed)
        lay.addWidget(self.nbins_x_spin)

        self._rebin_label = QLabel("Rebin:")
        lay.addWidget(self._rebin_label)
        self.rebin_x_spin = QSpinBox()
        self.rebin_x_spin.setRange(1, 200)
        self.rebin_x_spin.setValue(1)
        self.rebin_x_spin.setToolTip("Merge this many adjacent bins (ROOT Rebin). 1 = no rebinning.")
        self.rebin_x_spin.valueChanged.connect(self.config_changed)
        lay.addWidget(self.rebin_x_spin)

        self._binsy_label = QLabel("Bins Y:")
        self._binsy_label.setVisible(False)
        lay.addWidget(self._binsy_label)
        self.nbins_y_spin = QSpinBox()
        self.nbins_y_spin.setRange(1, 2000)
        self.nbins_y_spin.setValue(50)
        self.nbins_y_spin.valueChanged.connect(self.config_changed)
        self.nbins_y_spin.setVisible(False)
        lay.addWidget(self.nbins_y_spin)

        self._main_layout.addWidget(self._binning_grp)

    def _build_axis_range_section(self) -> None:
        grp = QGroupBox("Axis Range  (leave 0 / 0 for auto)")
        lay = QVBoxLayout(grp)

        def range_row(label: str):
            h = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setFixedWidth(55)
            lo = QDoubleSpinBox()
            lo.setRange(-1e9, 1e9)
            lo.setDecimals(4)
            lo.setValue(0.0)
            hi = QDoubleSpinBox()
            hi.setRange(-1e9, 1e9)
            hi.setDecimals(4)
            hi.setValue(0.0)
            lo.valueChanged.connect(self.config_changed)
            hi.valueChanged.connect(self.config_changed)
            h.addWidget(lbl)
            h.addWidget(lo)
            h.addWidget(QLabel("to"))
            h.addWidget(hi)
            lay.addLayout(h)
            return lo, hi

        self.xmin_spin, self.xmax_spin = range_row("X:")
        self.ymin_spin, self.ymax_spin = range_row("Y:")
        self._main_layout.addWidget(grp)

    def _build_options_section(self) -> None:
        grp = QGroupBox("Options")
        lay = QVBoxLayout(grp)

        row1 = QHBoxLayout()
        self.logx_cb = QCheckBox("Log X")
        self.logy_cb = QCheckBox("Log Y")
        self.logz_cb = QCheckBox("Log Z")
        for cb in (self.logx_cb, self.logy_cb, self.logz_cb):
            cb.toggled.connect(self.config_changed)
            row1.addWidget(cb)
        row1.addStretch()
        lay.addLayout(row1)

        row_grid = QHBoxLayout()
        self.gridx_cb = QCheckBox("Grid X")
        self.gridy_cb = QCheckBox("Grid Y")
        for cb in (self.gridx_cb, self.gridy_cb):
            cb.toggled.connect(self.config_changed)
            row_grid.addWidget(cb)
        row_grid.addStretch()
        lay.addLayout(row_grid)

        row2 = QHBoxLayout()
        self.legend_cb = QCheckBox("Show Legend")
        self.legend_cb.setChecked(True)
        self.legend_cb.toggled.connect(self.config_changed)
        row2.addWidget(self.legend_cb)

        self._th2f_label = QLabel("2D Style:")
        self.th2f_option_combo = QComboBox()
        for opt in TH2F_DRAW_OPTIONS:
            self.th2f_option_combo.addItem(opt)
        self.th2f_option_combo.currentIndexChanged.connect(self.config_changed)
        self._th2f_label.setVisible(False)
        self.th2f_option_combo.setVisible(False)
        row2.addWidget(self._th2f_label)
        row2.addWidget(self.th2f_option_combo)
        row2.addStretch()
        lay.addLayout(row2)

        row_ltitle = QHBoxLayout()
        self._legend_title_label = QLabel("Legend title:")
        self.legend_title_edit = QLineEdit()
        self.legend_title_edit.setPlaceholderText("optional header")
        self.legend_title_edit.textChanged.connect(self.config_changed)
        row_ltitle.addWidget(self._legend_title_label)
        row_ltitle.addWidget(self.legend_title_edit, 1)
        lay.addLayout(row_ltitle)

        self._main_layout.addWidget(grp)

    def _build_axis_style_section(self) -> None:
        grp = QGroupBox("Axis Style")
        lay = QVBoxLayout(grp)

        def spin_pair(label_a, val_a, lo_a, hi_a, step_a, dec_a,
                      label_b, val_b, lo_b, hi_b, step_b, dec_b):
            row = QHBoxLayout()
            row.addWidget(QLabel(label_a))
            sp_a = QDoubleSpinBox()
            sp_a.setRange(lo_a, hi_a); sp_a.setSingleStep(step_a)
            sp_a.setDecimals(dec_a); sp_a.setValue(val_a)
            sp_a.valueChanged.connect(self.config_changed)
            row.addWidget(sp_a)
            row.addSpacing(8)
            row.addWidget(QLabel(label_b))
            sp_b = QDoubleSpinBox()
            sp_b.setRange(lo_b, hi_b); sp_b.setSingleStep(step_b)
            sp_b.setDecimals(dec_b); sp_b.setValue(val_b)
            sp_b.valueChanged.connect(self.config_changed)
            row.addWidget(sp_b)
            row.addStretch()
            lay.addLayout(row)
            return sp_a, sp_b

        self.pad_left_spin, self.pad_bottom_spin = spin_pair(
            "Left:", 0.13, 0.05, 0.40, 0.01, 2,
            "Bottom:", 0.12, 0.05, 0.40, 0.01, 2)
        self.x_title_offset_spin, self.y_title_offset_spin = spin_pair(
            "X off:", 1.0, 0.5, 4.0, 0.1, 1,
            "Y off:", 1.5, 0.5, 4.0, 0.1, 1)

        self._main_layout.addWidget(grp)

    def _build_latex_section(self) -> None:
        grp = QGroupBox("LaTeX Text Overlay")
        lay = QVBoxLayout(grp)

        self.latex_edit = QLineEdit()
        self.latex_edit.setPlaceholderText("#sqrt{s} = 13 TeV,  #it{L} = 139 fb^{-1}")
        self.latex_edit.textChanged.connect(self.config_changed)
        lay.addWidget(self.latex_edit)

        pos_row = QHBoxLayout()
        pos_row.addWidget(QLabel("NDC x:"))
        self.latex_x_spin = QDoubleSpinBox()
        self.latex_x_spin.setRange(0.0, 0.95)
        self.latex_x_spin.setSingleStep(0.01)
        self.latex_x_spin.setValue(0.13)
        self.latex_x_spin.valueChanged.connect(self.config_changed)
        pos_row.addWidget(self.latex_x_spin)
        pos_row.addWidget(QLabel("y:"))
        self.latex_y_spin = QDoubleSpinBox()
        self.latex_y_spin.setRange(0.0, 0.95)
        self.latex_y_spin.setSingleStep(0.01)
        self.latex_y_spin.setValue(0.88)
        self.latex_y_spin.valueChanged.connect(self.config_changed)
        pos_row.addWidget(self.latex_y_spin)
        pos_row.addStretch()
        lay.addLayout(pos_row)

        self._main_layout.addWidget(grp)

    def _build_series_section(self) -> None:
        self._series_grp = QGroupBox("Data Series")
        self._series_layout = QVBoxLayout(self._series_grp)
        self._series_layout.setSpacing(2)

        self._add_series_btn = QPushButton("+ Add Series")
        self._add_series_btn.clicked.connect(self._add_series)

        self._main_layout.addWidget(self._series_grp)
        self._main_layout.addWidget(self._add_series_btn)

    # --- Logic ---

    def _on_plot_type_changed(self) -> None:
        self._plot_type = self.plot_type_combo.currentText()
        is_th2f = self._plot_type.startswith("TH2F")
        is_graph = self._plot_type.startswith("TGraph")

        self.z_title_edit.setVisible(is_th2f)
        self.logz_cb.setVisible(is_th2f)
        self._th2f_label.setVisible(is_th2f)
        self.th2f_option_combo.setVisible(is_th2f)
        self._binsy_label.setVisible(is_th2f)
        self.nbins_y_spin.setVisible(is_th2f)
        # Rebin only for TH1F
        self._rebin_label.setVisible(not is_th2f and not is_graph)
        self.rebin_x_spin.setVisible(not is_th2f and not is_graph)
        # TH2F only makes sense with a single series
        self._add_series_btn.setEnabled(not is_th2f)
        self.legend_cb.setVisible(not is_th2f)
        self._legend_title_label.setVisible(not is_th2f)
        self.legend_title_edit.setVisible(not is_th2f)
        # Binning group only meaningful for histograms
        self._binning_grp.setVisible(not is_graph)

        for sw in self._series_widgets:
            sw.refresh_for_plot_type(self._plot_type)

        self.config_changed.emit()

    def _reindex_series(self) -> None:
        n = len(self._series_widgets)
        for i, sw in enumerate(self._series_widgets):
            sw._index = i
            sw.move_up_btn.setEnabled(i > 0)
            sw.move_down_btn.setEnabled(i < n - 1)

    def _wire_series_widget(self, sw: "SeriesWidget") -> None:
        """Connect a new SeriesWidget's signals and header buttons to this panel."""
        sw.changed.connect(self.config_changed)
        sw.remove_btn.clicked.connect(lambda checked=False, w=sw: self._remove_series(w))
        sw.duplicate_btn.clicked.connect(lambda checked=False, w=sw: self._duplicate_series(w))
        sw.move_up_btn.clicked.connect(lambda checked=False, w=sw: self._move_series(w, -1))
        sw.move_down_btn.clicked.connect(lambda checked=False, w=sw: self._move_series(w, +1))

    def _move_series(self, sw: "SeriesWidget", delta: int) -> None:
        """Move a series up (delta=-1) or down (+1). Order drives legend, fit box and draw order."""
        i = self._series_widgets.index(sw)
        j = i + delta
        if not (0 <= j < len(self._series_widgets)):
            return
        btn = sw.move_up_btn if delta < 0 else sw.move_down_btn
        old_pos = btn.mapToGlobal(btn.rect().center())
        self._series_widgets[i], self._series_widgets[j] = self._series_widgets[j], self._series_widgets[i]
        self._series_layout.removeWidget(sw)
        self._series_layout.insertWidget(j, sw)
        self._reindex_series()
        # Keep the clicked button under the cursor so repeated clicks keep moving the
        # same series (otherwise the swapped neighbour's button lands under the mouse).
        self._series_layout.activate()
        new_pos = btn.mapToGlobal(btn.rect().center())
        dy = new_pos.y() - old_pos.y()
        bar = self.verticalScrollBar()
        before = bar.value()
        bar.setValue(before + dy)
        rest = dy - (bar.value() - before)
        if rest and btn.isEnabled():
            QCursor.setPos(old_pos.x(), old_pos.y() + rest)
        self.config_changed.emit()

    def _add_series(self) -> None:
        idx = len(self._series_widgets)
        sw = SeriesWidget(idx, self._plot_type, self)
        self._wire_series_widget(sw)
        self._series_widgets.append(sw)
        self._series_layout.addWidget(sw)
        self._reindex_series()
        self.config_changed.emit()

    def _remove_series(self, sw: SeriesWidget) -> None:
        if len(self._series_widgets) <= 1:
            return
        self._series_widgets.remove(sw)
        sw.setParent(None)  # type: ignore[arg-type]
        sw.deleteLater()
        self._reindex_series()
        self.config_changed.emit()

    def _populate_series_widget(self, sw: "SeriesWidget", series: SeriesData) -> None:
        style_list = TH1F_DRAW_STYLES if self._plot_type.startswith("TH1F") else TGRAPH_DRAW_STYLES
        sw.name_edit.setText(series.name)
        sw.text_edit.setPlainText(series.raw_text)
        sw._color_hex = series.color_hex
        sw._color_root = series.color_index
        sw._update_color_button()
        for mi, (_, mval) in enumerate(ROOT_MARKERS):
            if mval == series.marker_style:
                sw.marker_combo.setCurrentIndex(mi)
                break
        for si, (_, sval) in enumerate(style_list):
            if sval == series.draw_style:
                sw.style_combo.setCurrentIndex(si)
                break
        sw.lw_spin.setValue(series.line_width)
        sw.ms_spin.setValue(series.marker_size)
        sw.fit_cb.setChecked(series.fit_enabled)
        func = series.fit_function
        if func in FIT_FUNCTIONS and func != "Custom...":
            sw.fit_func_combo.setCurrentIndex(FIT_FUNCTIONS.index(func))
            sw.fit_formula_edit.setVisible(False)
        else:
            sw.fit_func_combo.setCurrentIndex(FIT_FUNCTIONS.index("Custom..."))
            sw.fit_formula_edit.setText(func)
        sw.fit_xmin_spin.setValue(series.fit_x_min)
        sw.fit_xmax_spin.setValue(series.fit_x_max)
        sw.fit_show_eq_cb.setChecked(series.fit_show_eq)
        sw.fit_result_lbl.hide()
        if series.use_root and series.root_path:
            keys = _browse_root_file(series.root_path)
            sw._root_full_path = series.root_path
            sw._root_keys = keys
            sw._root_file_label.setText(os.path.basename(series.root_path))
            sw._root_file_label.setToolTip(series.root_path)
            sw._root_obj_combo.blockSignals(True)
            sw._root_obj_combo.clear()
            for kname, cls in keys:
                sw._root_obj_combo.addItem(f"{kname}  [{cls}]")
            sw._root_obj_combo.blockSignals(False)
            for j, (kname, _) in enumerate(keys):
                if kname == series.root_object:
                    sw._root_obj_combo.setCurrentIndex(j)
                    break
            sw._on_root_obj_changed()
            for cb, val in [(sw._root_x_combo, series.root_x_branch),
                            (sw._root_y_combo, series.root_y_branch),
                            (sw._root_w_combo, series.root_w_branch)]:
                for j in range(cb.count()):
                    if cb.itemData(j) == val:
                        cb.setCurrentIndex(j)
                        break
            sw.root_radio.setChecked(True)
        elif series.use_csv and series.csv_path:
            sw._csv_full_path = series.csv_path
            sw.csv_path_label.setText(os.path.basename(series.csv_path))
            sw.csv_path_label.setToolTip(series.csv_path)
            sw.csv_radio.setChecked(True)

    def _duplicate_series(self, source_sw: "SeriesWidget") -> None:
        source_data = source_sw.get_series_data()
        dup = SeriesData(**{**asdict(source_data), "name": source_data.name + " (copy)"})
        # Give the copy the first palette colour no series uses yet, so it doesn't hide
        # exactly behind the original.
        used = {sw._color_hex.lower() for sw in self._series_widgets}
        for _, cidx, chex in ROOT_COLORS:
            if chex.lower() not in used:
                dup.color_hex, dup.color_index = chex, cidx
                break
        else:
            _, cidx, chex = ROOT_COLORS[len(self._series_widgets) % len(ROOT_COLORS)]
            dup.color_hex, dup.color_index = chex, cidx
        idx = len(self._series_widgets)
        sw = SeriesWidget(idx, self._plot_type, self)
        self._wire_series_widget(sw)
        self._populate_series_widget(sw, dup)
        self._series_widgets.append(sw)
        self._series_layout.addWidget(sw)
        self._reindex_series()
        self.config_changed.emit()

    def apply_config(self, config: PlotConfig) -> None:
        """Populate all widgets from a PlotConfig (used when loading a macro)."""
        self.blockSignals(True)
        try:
            # Plot type — triggers _on_plot_type_changed (visibility only; config_changed blocked)
            idx = PLOT_TYPES.index(config.plot_type) if config.plot_type in PLOT_TYPES else 0
            self.plot_type_combo.setCurrentIndex(idx)

            self.title_edit.setText(config.title)
            self.x_title_edit.setText(config.x_title)
            self.y_title_edit.setText(config.y_title)
            self.z_title_edit.setText(config.z_title)
            self.nbins_x_spin.setValue(config.n_bins_x)
            self.rebin_x_spin.setValue(config.rebin_x)
            self.nbins_y_spin.setValue(config.n_bins_y)
            self.xmin_spin.setValue(config.x_min)
            self.xmax_spin.setValue(config.x_max)
            self.ymin_spin.setValue(config.y_min)
            self.ymax_spin.setValue(config.y_max)
            self.logx_cb.setChecked(config.log_x)
            self.logy_cb.setChecked(config.log_y)
            self.logz_cb.setChecked(config.log_z)
            self.gridx_cb.setChecked(config.grid_x)
            self.gridy_cb.setChecked(config.grid_y)
            self.legend_cb.setChecked(config.show_legend)
            self.legend_title_edit.setText(config.legend_title)
            self._legend_x = config.legend_x
            self._legend_y = config.legend_y
            self._fit_eq_x = config.fit_eq_x
            self._fit_eq_y = config.fit_eq_y
            self._style = copy.deepcopy(config.style)
            self.pad_left_spin.setValue(config.pad_left)
            self.pad_bottom_spin.setValue(config.pad_bottom)
            self.x_title_offset_spin.setValue(config.x_title_offset)
            self.y_title_offset_spin.setValue(config.y_title_offset)
            self.latex_edit.setText(config.latex_text)
            self.latex_x_spin.setValue(config.latex_x)
            self.latex_y_spin.setValue(config.latex_y)
            if config.th2f_draw_option in TH2F_DRAW_OPTIONS:
                self.th2f_option_combo.setCurrentIndex(
                    TH2F_DRAW_OPTIONS.index(config.th2f_draw_option)
                )

            # Rebuild series widgets
            for sw in list(self._series_widgets):
                self._series_layout.removeWidget(sw)
                sw.setParent(None)  # type: ignore[arg-type]
                sw.deleteLater()
            self._series_widgets.clear()

            series_list = config.series if config.series else [SeriesData()]
            for series in series_list:
                sw = SeriesWidget(len(self._series_widgets), config.plot_type, self)
                self._wire_series_widget(sw)
                self._populate_series_widget(sw, series)
                self._series_widgets.append(sw)
                self._series_layout.addWidget(sw)
            self._reindex_series()
        finally:
            self.blockSignals(False)
        self.style_replaced.emit()
        self.config_changed.emit()

    def style(self) -> StyleOptions:
        return copy.deepcopy(self._style)

    def set_style(self, style: StyleOptions) -> None:
        self._style = copy.deepcopy(style)
        self.config_changed.emit()

    def get_config(self) -> PlotConfig:
        series = [sw.get_series_data() for sw in self._series_widgets]
        return PlotConfig(
            plot_type=self.plot_type_combo.currentText(),
            title=self.title_edit.text(),
            x_title=self.x_title_edit.text(),
            y_title=self.y_title_edit.text(),
            z_title=self.z_title_edit.text(),
            n_bins_x=self.nbins_x_spin.value(),
            n_bins_y=self.nbins_y_spin.value(),
            rebin_x=self.rebin_x_spin.value(),
            x_min=self.xmin_spin.value(),
            x_max=self.xmax_spin.value(),
            y_min=self.ymin_spin.value(),
            y_max=self.ymax_spin.value(),
            log_x=self.logx_cb.isChecked(),
            log_y=self.logy_cb.isChecked(),
            log_z=self.logz_cb.isChecked(),
            grid_x=self.gridx_cb.isChecked(),
            grid_y=self.gridy_cb.isChecked(),
            show_legend=self.legend_cb.isChecked(),
            legend_title=self.legend_title_edit.text(),
            legend_x=self._legend_x,
            legend_y=self._legend_y,
            fit_eq_x=self._fit_eq_x,
            fit_eq_y=self._fit_eq_y,
            style=copy.deepcopy(self._style),
            pad_left=self.pad_left_spin.value(),
            pad_bottom=self.pad_bottom_spin.value(),
            x_title_offset=self.x_title_offset_spin.value(),
            y_title_offset=self.y_title_offset_spin.value(),
            latex_text=self.latex_edit.text(),
            latex_x=self.latex_x_spin.value(),
            latex_y=self.latex_y_spin.value(),
            series=series,
            th2f_draw_option=self.th2f_option_combo.currentText(),
        )

    # Override size hints so the QScrollArea never forces the window to widen
    # when series widgets with large minimum-width hints are added.
    def sizeHint(self) -> QSize:
        return QSize(370, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(250, super().minimumSizeHint().height())


# ---------------------------------------------------------------------------
# GUI: StyleDialog
# ---------------------------------------------------------------------------

_ALIGN_CHOICES = [("Left", "left"), ("Center", "center"), ("Right", "right")]
_SIZE = ("float", 0.0, 0.2, 0.002, 3)

# (attribute, label, kind spec, special-value text shown at the minimum)
_STYLE_TABS = [
    ("General", [
        ("Canvas", [
            ("font", "Font", ("choice", [("Helvetica", 42), ("Times", 132), ("Courier", 82)]), None),
            ("right_margin", "Right margin", ("float", 0.0, 0.5, 0.01, 3), None),
            ("top_margin", "Top margin", ("float", 0.0, 0.5, 0.01, 3), None),
            ("frame_line_width", "Frame line width", ("int", 1, 10), None),
            ("ticks_opposite", "Ticks on top/right axes", ("bool",), None),
            ("max_digits", "Max axis label digits", ("int", 1, 10), None),
        ]),
        ("Plot title", [
            ("title_size", "Text size", _SIZE, None),
            ("title_align", "Alignment", ("choice", _ALIGN_CHOICES), None),
        ]),
    ]),
    ("Legend", [
        ("Box", [
            ("legend_text_size", "Text size", _SIZE, None),
            ("legend_width", "Width", ("float", 0.05, 1.0, 0.01, 3), None),
            ("legend_row_height", "Row height", ("float", 0.01, 0.3, 0.005, 3), None),
            ("legend_symbol_width", "Symbol column width", ("float", 0.0, 0.9, 0.05, 2), None),
            ("legend_columns", "Columns", ("int", 1, 6), None),
            ("legend_border", "Frame line width", ("int", 0, 10), "None"),
            ("legend_fill", "White background", ("bool",), None),
        ]),
        ("Title (header)", [
            ("legend_header_size", "Text size", _SIZE, "Same as entries"),
            ("legend_header_bold", "Bold", ("bool",), None),
            ("legend_header_align", "Alignment", ("choice", _ALIGN_CHOICES), None),
            ("legend_header_gap", "Gap above entries", ("float", -0.05, 0.2, 0.005, 3), None),
        ]),
    ]),
    ("Text boxes", [
        ("Fit equation box", [
            ("fit_eq_text_size", "Text size", _SIZE, None),
            ("fit_eq_border", "Frame line width", ("int", 0, 10), "None"),
            ("fit_eq_fill", "White background", ("bool",), None),
        ]),
        ("LaTeX text box", [
            ("latex_text_size", "Text size", _SIZE, None),
            ("latex_border", "Frame line width", ("int", 0, 10), "None"),
            ("latex_fill", "White background", ("bool",), None),
        ]),
    ]),
    ("Fit", [
        ("Fit curves", [
            ("fit_line_style", "Line style", ("choice", [("Solid", 1), ("Dashed", 2), ("Dotted", 3),
                                                       ("Dash-dot", 4), ("Long dash", 9)]), None),
            ("fit_line_width", "Line width", ("int", 0, 10), "Auto (series + 1)"),
        ]),
    ]),
]

_AXIS_FIELDS = [
    ("title_size", "Title size", _SIZE),
    ("label_size", "Label size", _SIZE),
    ("label_offset", "Label offset", ("float", -0.1, 0.2, 0.002, 3)),
    ("tick_length", "Tick length", ("float", -0.2, 0.2, 0.005, 3)),
    ("ndivisions", "Divisions", ("int", 1, 99999)),
    ("center_title", "Center title", ("bool",)),
]


def _make_style_widget(spec, special: Optional[str]) -> QWidget:
    kind = spec[0]
    if kind == "float":
        w = QDoubleSpinBox()
        w.setRange(spec[1], spec[2])
        w.setSingleStep(spec[3])
        w.setDecimals(spec[4])
    elif kind == "int":
        w = QSpinBox()
        w.setRange(spec[1], spec[2])
    elif kind == "bool":
        w = QCheckBox()
    else:
        w = QComboBox()
        for label, value in spec[1]:
            w.addItem(label, value)
    if special and kind in ("float", "int"):
        w.setSpecialValueText(special)
    return w


def _widget_value(w: QWidget):
    if isinstance(w, QCheckBox):
        return w.isChecked()
    if isinstance(w, QComboBox):
        return w.currentData()
    return w.value()


def _set_widget_value(w: QWidget, value) -> None:
    if isinstance(w, QCheckBox):
        w.setChecked(bool(value))
    elif isinstance(w, QComboBox):
        idx = w.findData(value)
        w.setCurrentIndex(idx if idx >= 0 else 0)
    else:
        w.setValue(value)


def _connect_widget(w: QWidget, slot) -> None:
    if isinstance(w, QCheckBox):
        w.toggled.connect(slot)
    elif isinstance(w, QComboBox):
        w.currentIndexChanged.connect(slot)
    else:
        w.valueChanged.connect(slot)


class StyleDialog(QDialog):
    """Non-modal editor for StyleOptions; emits changed() on every edit."""

    changed = pyqtSignal(object)   # StyleOptions

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Plot Style")
        self.setModal(False)
        self.resize(540, 480)
        self._widgets: dict = {}        # attr -> widget
        self._axis_widgets: dict = {}   # (axis_attr, field) -> widget

        layout = QVBoxLayout(self)
        self._tabs = QTabWidget()
        layout.addWidget(self._tabs)

        for tab_name, groups in _STYLE_TABS:
            page = QWidget()
            page_layout = QVBoxLayout(page)
            for group_name, fields in groups:
                box = QGroupBox(group_name)
                form = QFormLayout(box)
                for attr, label, spec, special in fields:
                    w = _make_style_widget(spec, special)
                    _connect_widget(w, self._emit)
                    self._widgets[attr] = w
                    form.addRow(label, w)
                page_layout.addWidget(box)
                if tab_name == "Text boxes" and group_name == "Fit equation box":
                    self._fit_eq_box = box
            page_layout.addStretch()
            self._tabs.addTab(page, tab_name)
            if tab_name == "General":
                self._tabs.addTab(self._build_axes_page(), "Axes")

        buttons = QHBoxLayout()
        reset_btn = QPushButton("Reset to defaults")
        reset_btn.clicked.connect(self._reset)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        buttons.addWidget(reset_btn)
        buttons.addStretch()
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

    def _build_axes_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        grid = QGridLayout()
        self._axis_headers = {}
        for col, (axis_attr, title) in enumerate((("axis_x", "X"), ("axis_y", "Y"), ("axis_z", "Z")), start=1):
            hdr = QLabel(f"<b>{title}</b>")
            hdr.setAlignment(Qt.AlignCenter)
            grid.addWidget(hdr, 0, col)
            self._axis_headers[axis_attr] = hdr
        for row, (field_name, label, spec) in enumerate(_AXIS_FIELDS, start=1):
            grid.addWidget(QLabel(label), row, 0)
            for col, axis_attr in enumerate(("axis_x", "axis_y", "axis_z"), start=1):
                w = _make_style_widget(spec, None)
                _connect_widget(w, self._emit)
                self._axis_widgets[(axis_attr, field_name)] = w
                grid.addWidget(w, row, col, alignment=Qt.AlignCenter if spec[0] == "bool" else Qt.Alignment())
        outer.addLayout(grid)
        note = QLabel("Axis title offsets are in the main panel.")
        note.setStyleSheet("color: #888; font-size: 11px;")
        outer.addWidget(note)
        outer.addStretch()
        return page

    def _all_widgets(self):
        return list(self._widgets.values()) + list(self._axis_widgets.values())

    def set_options(self, opts: StyleOptions) -> None:
        for w in self._all_widgets():
            w.blockSignals(True)
        try:
            for attr, w in self._widgets.items():
                _set_widget_value(w, getattr(opts, attr))
            for (axis_attr, field_name), w in self._axis_widgets.items():
                _set_widget_value(w, getattr(getattr(opts, axis_attr), field_name))
        finally:
            for w in self._all_widgets():
                w.blockSignals(False)

    def get_options(self) -> StyleOptions:
        opts = StyleOptions()
        for attr, w in self._widgets.items():
            setattr(opts, attr, _widget_value(w))
        for (axis_attr, field_name), w in self._axis_widgets.items():
            setattr(getattr(opts, axis_attr), field_name, _widget_value(w))
        return opts

    def set_plot_type(self, plot_type: str) -> None:
        is_2d = plot_type.startswith("TH2F")
        for name in ("Legend", "Fit"):
            self._tabs.setTabEnabled(self._tab_index(name), not is_2d)
        self._fit_eq_box.setEnabled(not is_2d)
        self._axis_headers["axis_z"].setEnabled(is_2d)
        for (axis_attr, _f), w in self._axis_widgets.items():
            if axis_attr == "axis_z":
                w.setEnabled(is_2d)

    def show_section(self, name: str) -> None:
        idx = self._tab_index(name)
        if idx >= 0 and self._tabs.isTabEnabled(idx):
            self._tabs.setCurrentIndex(idx)

    def _tab_index(self, name: str) -> int:
        for i in range(self._tabs.count()):
            if self._tabs.tabText(i) == name:
                return i
        return -1

    def _emit(self, *_args) -> None:
        self.changed.emit(self.get_options())

    def _reset(self) -> None:
        self.set_options(StyleOptions())
        self._emit()


# ---------------------------------------------------------------------------
# GUI: PlotTab
# ---------------------------------------------------------------------------

class PlotTab(QWidget):
    """One plot tab: settings sidebar + preview image."""

    tab_name_changed = pyqtSignal(str)   # emitted with the new tab label after a macro is loaded

    def __init__(self, tab_index: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tab_index = tab_index
        self._temp_png: Optional[str] = None
        self._last_dir: str = ""                           # remembered across all file dialogs
        self._last_stem: str = f"plot_{tab_index}"        # filename stem (no extension)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(DEBOUNCE_MS)
        self._debounce.timeout.connect(self._do_render)

        self._undo_stack: List[PlotConfig] = []
        self._redo_stack: List[PlotConfig] = []
        self._applying_history = False
        self._undo_debounce = QTimer(self)
        self._undo_debounce.setSingleShot(True)
        self._undo_debounce.setInterval(800)
        self._undo_debounce.timeout.connect(self._save_undo_point)

        self._build_ui()
        self._last_snapshot: PlotConfig = copy.deepcopy(self.settings.get_config())

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Toolbar
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(6, 4, 6, 4)

        self.update_btn = QPushButton("Update Plot")
        self.update_btn.setFixedHeight(28)
        self.update_btn.setShortcut(QKeySequence("Ctrl+Return"))
        self.update_btn.setToolTip("Re-render the plot (Ctrl+Return)")
        self.update_btn.clicked.connect(self._do_render)

        self.style_btn = QPushButton("Style…")
        self.style_btn.setFixedHeight(28)
        self.style_btn.setToolTip("Edit fonts, sizes, frames and other internal object attributes")
        self.style_btn.clicked.connect(lambda: self._open_style_dialog())
        self._style_dialog: Optional[StyleDialog] = None

        self.export_btn = QPushButton("Export PDF…")
        self.export_btn.setFixedHeight(28)
        self.export_btn.clicked.connect(self._export_pdf)
        self.export_btn.setEnabled(False)

        self.export_png_btn = QPushButton("Export PNG…")
        self.export_png_btn.setFixedHeight(28)
        self.export_png_btn.clicked.connect(self._export_png)
        self.export_png_btn.setEnabled(False)

        self.export_c_btn = QPushButton("Export .C…")
        self.export_c_btn.setFixedHeight(28)
        self.export_c_btn.clicked.connect(self._export_macro)
        self.export_c_btn.setEnabled(False)

        self.export_root_btn = QPushButton("Export .root…")
        self.export_root_btn.setFixedHeight(28)
        self.export_root_btn.clicked.connect(self._export_root_file)
        self.export_root_btn.setEnabled(False)

        self.save_config_btn = QPushButton("Save Config…")
        self.save_config_btn.setFixedHeight(28)
        self.save_config_btn.clicked.connect(self._save_config_action)

        self.load_config_btn = QPushButton("Load Config…")
        self.load_config_btn.setFixedHeight(28)
        self.load_config_btn.clicked.connect(self._load_config_action)

        self.load_c_btn = QPushButton("Load .C…")
        self.load_c_btn.setFixedHeight(28)
        self.load_c_btn.clicked.connect(self._load_macro_action)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #888; font-style: italic; font-size: 12px;")
        self.status_label.setMinimumWidth(0)   # prevent long warning text from growing the window
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        toolbar.addWidget(self.update_btn)
        toolbar.addWidget(self.style_btn)
        toolbar.addWidget(self.export_btn)
        toolbar.addWidget(self.export_png_btn)
        toolbar.addWidget(self.export_c_btn)
        toolbar.addWidget(self.export_root_btn)
        toolbar.addWidget(self.save_config_btn)
        toolbar.addWidget(self.load_config_btn)
        toolbar.addWidget(self.load_c_btn)
        toolbar.addStretch()
        toolbar.addWidget(self.status_label)
        outer.addLayout(toolbar)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        outer.addWidget(sep)

        # Splitter: settings | preview
        splitter = QSplitter(Qt.Horizontal)

        self.settings = PlotSettingsPanel()
        self.settings.config_changed.connect(self._on_config_changed)
        self.settings.style_replaced.connect(self._sync_style_dialog)
        splitter.addWidget(self.settings)

        self.preview = ScalableImageLabel()
        self.preview.legend_moved.connect(self._on_legend_moved)
        self.preview.fit_eq_moved.connect(self._on_fit_eq_moved)
        self.preview.element_clicked.connect(self._on_element_clicked)
        splitter.addWidget(self.preview)

        splitter.setSizes([370, 900])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        outer.addWidget(splitter, 1)

    def _on_config_changed(self) -> None:
        self._debounce.start()
        if not self._applying_history:
            self._undo_debounce.start()
            self._redo_stack.clear()
        if self._style_dialog is not None:
            self._style_dialog.set_plot_type(self.settings.plot_type_combo.currentText())

    _ELEMENT_SECTIONS = {
        "legend": "Legend", "fit_eq": "Text boxes", "latex": "Text boxes",
        "axis_x": "Axes", "axis_y": "Axes", "axis_z": "Axes",
        "title": "General", "frame": "General",
    }

    def _on_element_clicked(self, element: str) -> None:
        self._open_style_dialog(self._ELEMENT_SECTIONS.get(element))

    def _open_style_dialog(self, section: Optional[str] = None) -> None:
        if self._style_dialog is None:
            self._style_dialog = StyleDialog(self)
            self._style_dialog.changed.connect(self.settings.set_style)
        tabs = self.parentWidget()
        while tabs is not None and not isinstance(tabs, QTabWidget):
            tabs = tabs.parentWidget()
        name = tabs.tabText(tabs.indexOf(self)) if tabs is not None else ""
        self._style_dialog.setWindowTitle(f"Plot Style — {name}" if name else "Plot Style")
        self._sync_style_dialog()
        self._style_dialog.set_plot_type(self.settings.plot_type_combo.currentText())
        if section:
            self._style_dialog.show_section(section)
        self._style_dialog.show()
        self._style_dialog.raise_()
        self._style_dialog.activateWindow()

    def _sync_style_dialog(self) -> None:
        if self._style_dialog is not None:
            self._style_dialog.set_options(self.settings.style())

    def _set_status(self, msg: str, level: str = "ok") -> None:
        _colors = {"ok": "#888", "warn": "#cc8800", "error": "#cc3333"}
        color = _colors.get(level, "#888")
        self.status_label.setStyleSheet(
            f"color: {color}; font-style: italic; font-size: 12px;"
        )
        self.status_label.setText(msg)
        self.status_label.setToolTip(msg)

    def _save_undo_point(self) -> None:
        """Record the state *before* the latest burst of edits."""
        current = copy.deepcopy(self.settings.get_config())
        if current == self._last_snapshot:
            return
        self._undo_stack.append(self._last_snapshot)
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)
        self._last_snapshot = current

    def _restore(self, config: PlotConfig) -> None:
        self._applying_history = True
        self.settings.apply_config(config)
        self._applying_history = False
        self._last_snapshot = copy.deepcopy(config)

    def undo(self) -> None:
        if self._undo_debounce.isActive():
            self._undo_debounce.stop()
            self._save_undo_point()
        if not self._undo_stack:
            return
        self._redo_stack.append(copy.deepcopy(self.settings.get_config()))
        self._restore(self._undo_stack.pop())

    def redo(self) -> None:
        if not self._redo_stack:
            return
        self._undo_debounce.stop()
        self._undo_stack.append(copy.deepcopy(self.settings.get_config()))
        self._restore(self._redo_stack.pop())

    def _do_render(self) -> None:
        self._debounce.stop()
        config = self.settings.get_config()
        self._set_status("Rendering…")
        QApplication.processEvents()

        self._delete_temp_png()
        try:
            png_path, warnings, fit_results, fit_eq_ndc = render_plot(config)
            self._temp_png = png_path
            pm = QPixmap(png_path)
            if pm.isNull():
                raise PlotError("ROOT generated an unreadable image.")
            self.preview.set_plot_pixmap(pm)
            if config.show_legend:
                n = sum(1 for s in config.series if s.raw_text.strip() or s.use_csv or s.use_root)
                x1, y1, x2, y2, _top = _legend_geometry(config, n)
                self.preview.set_legend_ndc(x1, y1, x2, y2)
            else:
                self.preview.set_legend_ndc(0, 0, 0, 0)
            if fit_eq_ndc:
                self.preview.set_fit_eq_ndc(*fit_eq_ndc)
            else:
                self.preview.set_fit_eq_ndc(0, 0, 0, 0)
            st = config.style
            right = st.right_margin
            if config.plot_type.startswith("TH2F") and (
                    "COLZ" in config.th2f_draw_option or "CONT" in config.th2f_draw_option):
                right = max(0.15, right)
            frame = (config.pad_left, config.pad_bottom, 1.0 - right, 1.0 - st.top_margin)
            latex = _latex_box_geometry(config)[:4] if config.latex_text.strip() else None
            self.preview.set_element_rects(latex, frame)
            for fit_i, fit_text in fit_results.items():
                sws = self.settings._series_widgets
                if fit_i < len(sws):
                    sws[fit_i].set_fit_result(fit_text)
            self.export_btn.setEnabled(True)
            self.export_png_btn.setEnabled(True)
            self.export_c_btn.setEnabled(True)
            self.export_root_btn.setEnabled(True)
            if warnings:
                self._set_status("Warning: " + ";  ".join(warnings), "warn")
            else:
                self._set_status("")
        except PlotError as exc:
            self.preview.clear_plot()
            self.export_btn.setEnabled(False)
            self.export_png_btn.setEnabled(False)
            self.export_c_btn.setEnabled(False)
            self.export_root_btn.setEnabled(False)
            self._set_status(f"Error: {exc}", "error")
        except Exception as exc:
            self.preview.clear_plot()
            self.export_btn.setEnabled(False)
            self.export_png_btn.setEnabled(False)
            self.export_c_btn.setEnabled(False)
            self.export_root_btn.setEnabled(False)
            self._set_status(f"Unexpected error: {exc}", "error")

    def _on_legend_moved(self, lx: float, ly: float) -> None:
        config = self.settings.get_config()
        config.legend_x = max(0.0, min(1.0 - config.style.legend_width, lx))
        config.legend_y = max(0.07, min(1.0, ly))
        self.settings.apply_config(config)
        self._do_render()

    def _on_fit_eq_moved(self, x: float, y: float) -> None:
        config = self.settings.get_config()
        config.fit_eq_x = max(0.0, min(0.70, x))
        config.fit_eq_y = max(0.05, min(1.0, y))
        self.settings.apply_config(config)
        self._do_render()

    def _default_path(self, ext: str) -> str:
        """Build a default save/load path from the remembered directory and stem."""
        return os.path.join(self._last_dir, self._last_stem + ext)

    def _remember(self, path: str) -> None:
        """Store directory and stem from a path that was just used."""
        self._last_dir = os.path.dirname(os.path.abspath(path))
        self._last_stem = os.path.splitext(os.path.basename(path))[0]

    def _export_pdf(self) -> None:
        config = self.settings.get_config()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export PDF", self._default_path(".pdf"), "PDF Files (*.pdf);;All Files (*)"
        )
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        try:
            export_pdf(config, path)
            self._remember(path)
            self._set_status(f"Saved: {os.path.basename(path)}")
        except PlotError as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Unexpected error:\n{exc}")

    def _export_png(self) -> None:
        if not self._temp_png:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export PNG", self._default_path(".png"), "PNG Files (*.png);;All Files (*)"
        )
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        import shutil
        try:
            shutil.copy2(self._temp_png, path)
            self._remember(path)
            self._set_status(f"Saved: {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Unexpected error:\n{exc}")

    def _export_macro(self) -> None:
        config = self.settings.get_config()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export C Macro", self._default_path(".C"), "C Macros (*.C);;All Files (*)"
        )
        if not path:
            return
        if not path.endswith(".C"):
            path += ".C"
        try:
            export_macro(config, path)
            self._remember(path)
            self._set_status(f"Saved: {os.path.basename(path)}")
        except PlotError as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Unexpected error:\n{exc}")

    def _export_root_file(self) -> None:
        config = self.settings.get_config()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export ROOT File", self._default_path(".root"), "ROOT Files (*.root);;All Files (*)"
        )
        if not path:
            return
        if not path.lower().endswith(".root"):
            path += ".root"
        try:
            export_root(config, path)
            self._remember(path)
            self._set_status(f"Saved: {os.path.basename(path)}")
        except PlotError as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Unexpected error:\n{exc}")

    def _save_config_action(self) -> None:
        config = self.settings.get_config()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Config", self._default_path(".json"), "JSON Files (*.json);;All Files (*)"
        )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            _save_config_json(config, path)
            self._remember(path)
            self._set_status(f"Saved: {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Error", f"Unexpected error:\n{exc}")

    def _load_config_action(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Config", self._last_dir, "JSON Files (*.json);;All Files (*)"
        )
        if not path:
            return
        try:
            config, warnings = _load_config_json(path)
            self._remember(path)
            self.tab_name_changed.emit(self._last_stem)
            self.settings.apply_config(config)
            if warnings:
                self._set_status("Loaded with warnings: " + "; ".join(warnings), "warn")
            else:
                self._set_status(f"Loaded: {os.path.basename(path)}")
            self._do_render()
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Unexpected error:\n{exc}")

    def _load_macro_action(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load C Macro", self._last_dir, "C Macros (*.C *.c *.cxx);;All Files (*)"
        )
        if not path:
            return
        try:
            config, warnings = load_macro(path)
            self._remember(path)
            self.tab_name_changed.emit(self._last_stem)
            self.settings.apply_config(config)
            if warnings:
                self._set_status("Loaded with warnings: " + ";  ".join(warnings), "warn")
            else:
                self._set_status(f"Loaded: {os.path.basename(path)}")
            self._do_render()
        except PlotError as exc:
            QMessageBox.warning(self, "Load Failed", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Unexpected error:\n{exc}")

    def _delete_temp_png(self) -> None:
        if self._temp_png and os.path.exists(self._temp_png):
            try:
                os.unlink(self._temp_png)
            except OSError:
                pass
        self._temp_png = None

    def cleanup(self) -> None:
        self._delete_temp_png()


# ---------------------------------------------------------------------------
# GUI: RootPlotterApp
# ---------------------------------------------------------------------------

class RootPlotterApp(QMainWindow):
    """Main window with closeable tabs and a '+' button."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ROOT Plotter")
        self.resize(1350, 820)
        self._tab_counter = 0
        self._tabs: List[PlotTab] = []
        self._build_ui()
        self._add_tab()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(0)

        self.tab_widget = QTabWidget()
        self.tab_widget.setTabsClosable(True)
        self.tab_widget.setMovable(True)
        self.tab_widget.tabCloseRequested.connect(self._close_tab)
        self.tab_widget.tabBar().tabBarDoubleClicked.connect(self._rename_tab_interactive)

        add_btn = QPushButton("+")
        add_btn.setFixedSize(28, 24)
        add_btn.setToolTip("Add new plot tab")
        add_btn.setStyleSheet(
            "QPushButton { font-weight: bold; font-size: 14px; border: none; } "
            "QPushButton:hover { background: #555; }"
        )
        add_btn.clicked.connect(self._add_tab)
        self.tab_widget.setCornerWidget(add_btn, Qt.TopRightCorner)

        layout.addWidget(self.tab_widget)

        QShortcut(QKeySequence.Undo, self).activated.connect(self._undo)
        QShortcut(QKeySequence.Redo, self).activated.connect(self._redo)

    def _rename_tab_interactive(self, index: int) -> None:
        current = self.tab_widget.tabText(index)
        text, ok = QInputDialog.getText(self, "Rename Tab", "Tab name:", text=current)
        if ok and text.strip():
            self.tab_widget.setTabText(index, text.strip())

    def _undo(self) -> None:
        tab = self.tab_widget.currentWidget()
        if isinstance(tab, PlotTab):
            tab.undo()

    def _redo(self) -> None:
        tab = self.tab_widget.currentWidget()
        if isinstance(tab, PlotTab):
            tab.redo()

    def _add_tab(self) -> None:
        self._tab_counter += 1
        tab = PlotTab(self._tab_counter, self)
        idx = self.tab_widget.addTab(tab, f"Plot {self._tab_counter}")
        tab.tab_name_changed.connect(lambda name, t=tab: self._rename_tab(t, name))
        self.tab_widget.setCurrentIndex(idx)
        self._tabs.append(tab)
        self._update_close_visibility()

    def _rename_tab(self, tab: "PlotTab", name: str) -> None:
        idx = self.tab_widget.indexOf(tab)
        if idx >= 0:
            self.tab_widget.setTabText(idx, name)

    def _close_tab(self, index: int) -> None:
        if self.tab_widget.count() <= 1:
            return
        tab = self.tab_widget.widget(index)
        self.tab_widget.removeTab(index)
        if tab in self._tabs:
            self._tabs.remove(tab)
        if hasattr(tab, "cleanup"):
            tab.cleanup()
        tab.deleteLater()
        self._update_close_visibility()

    def _update_close_visibility(self) -> None:
        only_one = self.tab_widget.count() == 1
        bar = self.tab_widget.tabBar()
        for i in range(self.tab_widget.count()):
            for side in (QTabBar.LeftSide, QTabBar.RightSide):
                btn = bar.tabButton(i, side)
                if btn:
                    btn.setVisible(not only_one)

    def closeEvent(self, event) -> None:
        for tab in self._tabs:
            tab.cleanup()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    _apply_style()

    app = QApplication(sys.argv)
    app.setApplicationName("ROOT Plotter")
    app.setStyle("Fusion")

    window = RootPlotterApp()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
