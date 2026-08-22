"""Thumbnail gallery over every chart a run produced, with a full-size viewer.

The pipelines already write a large number of PNGs per run (regime plots,
heatmaps, explanation trees, transition matrices). Surfacing them as browsable
thumbnails turns an opaque output folder into something a reader can skim.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

_THUMBNAIL = QSize(190, 140)


class ImageGallery(QListWidget):
    """Icon-mode list of a run's images; double-click opens the full size."""

    imageOpened = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setIconSize(_THUMBNAIL)
        self.setGridSize(QSize(_THUMBNAIL.width() + 26, _THUMBNAIL.height() + 46))
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setWordWrap(True)
        self.setSpacing(6)
        self.setUniformItemSizes(True)
        self.itemDoubleClicked.connect(self._open_item)

    def set_images(self, paths: Sequence[str]) -> None:
        self.clear()
        for raw in paths:
            path = Path(raw)
            if not path.is_file():
                continue
            pixmap = QPixmap(str(path))
            if pixmap.isNull():
                continue
            item = QListWidgetItem(_friendly_name(path))
            item.setIcon(
                pixmap.scaled(
                    _THUMBNAIL,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
            self.addItem(item)

    def _open_item(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self.imageOpened.emit(path)
            ImageViewer(path, self).exec()


class ImageViewer(QDialog):
    """Full-size, scrollable view of one chart."""

    def __init__(self, path: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(_friendly_name(Path(path)))
        self.resize(1000, 720)

        label = QLabel()
        label.setPixmap(QPixmap(path))
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        scroll = QScrollArea()
        scroll.setWidget(label)
        scroll.setWidgetResizable(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)


def _friendly_name(path: Path) -> str:
    """Readable caption from a generated filename."""
    return path.stem.replace("_", " ").replace("-", " ").strip().capitalize()
