"""Visual theme.

A single stylesheet with a light and a dark palette, selected from the system
setting. Colours are defined once here and referenced by the ``role`` property
that widgets set, so pages never carry styling of their own.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Palette:
    """Named colours used by the stylesheet."""

    window: str
    surface: str
    surface_alt: str
    rail: str
    border: str
    text: str
    text_muted: str
    accent: str
    accent_text: str
    accent_soft: str
    warn: str
    error: str
    ok: str


LIGHT = Palette(
    window="#f4f5f7",
    surface="#ffffff",
    surface_alt="#fafbfc",
    rail="#1d2433",
    border="#e1e4e8",
    text="#1b1f24",
    text_muted="#6a737d",
    accent="#2f6feb",
    accent_text="#ffffff",
    accent_soft="#e8f0fe",
    warn="#b26a00",
    error="#c0392b",
    ok="#1e7e34",
)

DARK = Palette(
    window="#16181d",
    surface="#1e2127",
    surface_alt="#23262d",
    rail="#0f1116",
    border="#31353d",
    text="#e6e8ea",
    text_muted="#9aa1ab",
    accent="#5a8dff",
    accent_text="#0d1117",
    accent_soft="#22304d",
    warn="#e0a458",
    error="#f07178",
    ok="#7bc47f",
)

_STYLESHEET = """
QWidget {{
    color: {text};
    font-size: 13px;
}}
QMainWindow, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget {{
    background: {window};
}}

/* ---------------------------------------------------------------- rail */
QWidget[role="rail"] {{
    background: {rail};
}}
QWidget[role="rail"] QLabel {{
    color: #cdd3de;
}}
QLabel[role="brand"] {{
    color: #ffffff;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: 0.3px;
}}
QLabel[role="tagline"] {{
    color: #8b93a3;
    font-size: 11px;
}}
QListWidget[role="steps"] {{
    background: transparent;
    border: none;
    outline: none;
}}
QListWidget[role="steps"]::item {{
    color: #b9c0cc;
    padding: 9px 12px;
    border-radius: 7px;
    margin-bottom: 2px;
}}
QListWidget[role="steps"]::item:hover {{
    background: rgba(255, 255, 255, 0.06);
    color: #ffffff;
}}
QListWidget[role="steps"]::item:selected {{
    background: {accent};
    color: {accent_text};
    font-weight: 600;
}}
QWidget[role="rail"] QCheckBox {{
    color: #b9c0cc;
    padding: 6px 0;
}}

/* ---------------------------------------------------------------- pages */
QWidget[role="page-header"] {{
    background: {surface};
    border-bottom: 1px solid {border};
}}
QLabel[role="page-title"] {{
    font-size: 22px;
    font-weight: 600;
}}
QLabel[role="page-subtitle"] {{
    color: {text_muted};
    font-size: 13px;
}}

QFrame[role="card"] {{
    background: {surface};
    border: 1px solid {border};
    border-radius: 10px;
}}
QLabel[role="card-title"] {{
    font-size: 15px;
    font-weight: 600;
}}
QLabel[role="card-subtitle"] {{
    color: {text_muted};
    font-size: 12px;
}}
QLabel[role="field-label"] {{
    font-weight: 500;
}}
QLabel[role="sublabel"] {{
    color: {text_muted};
}}
QLabel[role="help"], QLabel[role="hint"], QLabel[role="note"] {{
    color: {text_muted};
    font-size: 11.5px;
}}
QLabel[role="note"] {{
    padding: 8px 12px;
    background: {accent_soft};
    border-radius: 8px;
}}
QLabel[role="hint"][severity="warn"] {{
    color: {warn};
    font-weight: 600;
}}
QLabel[role="problems"] {{
    padding: 10px 12px;
    border-radius: 8px;
    background: {accent_soft};
}}
QLabel[role="problems"][severity="error"] {{
    color: {error};
    background: rgba(192, 57, 43, 0.10);
}}
QLabel[role="problems"][severity="warn"] {{
    color: {warn};
    background: rgba(178, 106, 0, 0.10);
}}
QLabel[role="headline"] {{
    font-size: 15px;
}}
QLabel[role="summary"] {{
    font-size: 14px;
}}
QLabel[role="empty"] {{
    color: {text_muted};
    padding: 40px;
    qproperty-alignment: AlignCenter;
}}
QLabel[role="plan"], QLabel[role="detail"] {{
    line-height: 150%;
}}
QLabel[role="status"] {{
    color: {text_muted};
}}

/* --------------------------------------------------------------- inputs */
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {surface_alt};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: {accent};
}}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{
    border-color: {accent};
}}
QLineEdit:read-only {{
    color: {text_muted};
}}
QLineEdit[role="command"] {{
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 11.5px;
}}
QPlainTextEdit[role="log"] {{
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 11.5px;
    background: {surface_alt};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QPushButton {{
    background: {surface_alt};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 6px 14px;
}}
QPushButton:hover {{
    border-color: {accent};
}}
QPushButton:disabled {{
    color: {text_muted};
}}
QPushButton[role="primary"] {{
    background: {accent};
    color: {accent_text};
    border: none;
    font-weight: 600;
    padding: 8px 20px;
}}
QPushButton[role="primary"]:disabled {{
    background: {border};
    color: {text_muted};
}}
QToolButton[role="link"] {{
    border: none;
    color: {accent};
    padding: 2px 0;
}}
QToolButton[role="remove"] {{
    border: 1px solid {border};
    border-radius: 5px;
    padding: 0 6px;
}}

/* --------------------------------------------------------------- tables */
QTableWidget, QTreeWidget, QListWidget {{
    background: {surface};
    border: 1px solid {border};
    border-radius: 8px;
    gridline-color: {border};
    alternate-background-color: {surface_alt};
}}
QHeaderView::section {{
    background: {surface_alt};
    border: none;
    border-bottom: 1px solid {border};
    padding: 6px 8px;
    font-weight: 600;
}}
QTabWidget::pane {{
    border: 1px solid {border};
    border-radius: 8px;
    top: -1px;
}}
QTabBar::tab {{
    padding: 8px 16px;
    border: 1px solid transparent;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    color: {text_muted};
}}
QTabBar::tab:selected {{
    background: {surface};
    border-color: {border};
    border-bottom-color: {surface};
    color: {text};
    font-weight: 600;
}}
QProgressBar {{
    border: 1px solid {border};
    border-radius: 6px;
    text-align: center;
    height: 18px;
    background: {surface_alt};
}}
QProgressBar::chunk {{
    background: {accent};
    border-radius: 5px;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 11px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {border};
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0;
}}
QStatusBar {{
    background: {surface};
    border-top: 1px solid {border};
    color: {text_muted};
}}
"""


def is_dark(app: QApplication) -> bool:
    """True when the OS asks for a dark interface."""
    hints = app.styleHints()
    scheme = getattr(hints, "colorScheme", None)
    if scheme is not None:
        return scheme() == Qt.ColorScheme.Dark
    window = app.palette().color(QPalette.ColorRole.Window)
    return window.lightness() < 128


def apply_theme(app: QApplication, palette: Palette | None = None) -> Palette:
    """Style the application; returns the palette that was used."""
    chosen = palette or (DARK if is_dark(app) else LIGHT)
    app.setStyle("Fusion")
    font = QFont(app.font())
    font.setPointSizeF(max(9.5, font.pointSizeF()))
    app.setFont(font)
    app.setStyleSheet(_STYLESHEET.format(**chosen.__dict__))
    return chosen
