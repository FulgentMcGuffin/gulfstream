"""Value editors — one widget per :class:`~gulfstream.gui.spec.FieldKind`.

Every editor exposes the same tiny contract so the factory, the sweep wrapper,
and the pages can treat them interchangeably::

    editor.value()          -> the Python value (None when unset)
    editor.setValue(value)  -> load a value
    editor.changed          -> Signal emitted on user edits

Numbers are edited as validated text rather than spin boxes so that "unset" has
a natural representation (an empty box). Several config fields are genuinely
optional — ``wbs_threshold`` accepts ``None`` to mean "search for one" — and a
spin box cannot express that without sentinel values.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Sequence

from PySide6.QtCore import Signal
from PySide6.QtGui import QDoubleValidator, QIntValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

UNSET_PLACEHOLDER = "not set"


class Editor(QWidget):
    """Base class defining the editor contract."""

    changed = Signal()

    def value(self) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError

    def setValue(self, value: Any) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def clone(self) -> "Editor":
        """A fresh editor of the same configuration (used by sweep rows)."""
        raise NotImplementedError


class TextEditor(Editor):
    """Free text; empty means unset."""

    def __init__(
        self, placeholder: str = UNSET_PLACEHOLDER, parent: QWidget | None = None
    ):
        super().__init__(parent)
        self._placeholder = placeholder
        self._edit = QLineEdit()
        self._edit.setPlaceholderText(placeholder)
        self._edit.textEdited.connect(self.changed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._edit)

    def value(self) -> str | None:
        text = self._edit.text().strip()
        return text or None

    def setValue(self, value: Any) -> None:
        self._edit.setText("" if value is None else str(value))

    def clone(self) -> "TextEditor":
        return TextEditor(self._placeholder)


class NumberEditor(Editor):
    """Validated numeric text. Empty means unset."""

    def __init__(
        self,
        *,
        integer: bool = False,
        minimum: float | None = None,
        maximum: float | None = None,
        decimals: int = 3,
        suffix: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._integer = integer
        self._minimum = minimum
        self._maximum = maximum
        self._decimals = decimals
        self._suffix = suffix

        self._edit = QLineEdit()
        self._edit.setPlaceholderText(UNSET_PLACEHOLDER)
        self._edit.setMaximumWidth(160)
        if integer:
            validator = QIntValidator()
            if minimum is not None:
                validator.setBottom(int(minimum))
            if maximum is not None:
                validator.setTop(int(maximum))
        else:
            validator = QDoubleValidator()
            validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
            validator.setDecimals(decimals)
            if minimum is not None:
                validator.setBottom(float(minimum))
            if maximum is not None:
                validator.setTop(float(maximum))
        self._edit.setValidator(validator)
        self._edit.textEdited.connect(self.changed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._edit)
        if suffix:
            hint = QLineEdit(suffix)
            hint.setReadOnly(True)
            hint.setFrame(False)
            hint.setMaximumWidth(70)
            hint.setProperty("role", "suffix")
            layout.addWidget(hint)
        layout.addStretch(1)

    def value(self) -> int | float | None:
        text = self._edit.text().strip()
        if not text:
            return None
        try:
            return int(float(text)) if self._integer else float(text)
        except ValueError:
            return None

    def setValue(self, value: Any) -> None:
        if value is None or value == "":
            self._edit.setText("")
            return
        if self._integer:
            self._edit.setText(str(int(value)))
        else:
            text = f"{float(value):g}"
            self._edit.setText(text)

    def clone(self) -> "NumberEditor":
        return NumberEditor(
            integer=self._integer,
            minimum=self._minimum,
            maximum=self._maximum,
            decimals=self._decimals,
            suffix=self._suffix,
        )


class BoolEditor(Editor):
    """A checkbox with an inline caption."""

    def __init__(self, caption: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._caption = caption
        self._box = QCheckBox(caption)
        self._box.toggled.connect(lambda _: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._box)
        layout.addStretch(1)

    def value(self) -> bool:
        return self._box.isChecked()

    def setValue(self, value: Any) -> None:
        self._box.setChecked(bool(value))

    def clone(self) -> "BoolEditor":
        return BoolEditor(self._caption)


class EnumEditor(Editor):
    """A combo box over a :class:`StrEnum`, with an optional blank entry."""

    def __init__(
        self,
        enum: type[StrEnum],
        *,
        allow_empty: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._enum = enum
        self._allow_empty = allow_empty
        self._combo = QComboBox()
        if allow_empty:
            self._combo.addItem(UNSET_PLACEHOLDER, None)
        for member in enum:
            self._combo.addItem(_humanize(str(member)), str(member))
        self._combo.currentIndexChanged.connect(lambda _: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._combo)
        layout.addStretch(1)

    def value(self) -> str | None:
        return self._combo.currentData()

    def setValue(self, value: Any) -> None:
        index = self._combo.findData(None if value is None else str(value))
        self._combo.setCurrentIndex(max(0, index))

    def clone(self) -> "EnumEditor":
        return EnumEditor(self._enum, allow_empty=self._allow_empty)


class StringListEditor(Editor):
    """Comma-separated list of free strings."""

    def __init__(
        self, placeholder: str = "comma separated", parent: QWidget | None = None
    ):
        super().__init__(parent)
        self._placeholder = placeholder
        self._edit = QLineEdit()
        self._edit.setPlaceholderText(placeholder)
        self._edit.textEdited.connect(self.changed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._edit)

    def value(self) -> list[str]:
        return [p.strip() for p in self._edit.text().split(",") if p.strip()]

    def setValue(self, value: Any) -> None:
        items = (
            value if isinstance(value, (list, tuple)) else ([value] if value else [])
        )
        self._edit.setText(", ".join(str(v) for v in items))

    def clone(self) -> "StringListEditor":
        return StringListEditor(self._placeholder)


class IntListEditor(StringListEditor):
    """Comma-separated integers (e.g. TCN channels per layer)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(placeholder="e.g. 25, 25, 25", parent=parent)

    def value(self) -> list[int]:  # type: ignore[override]
        out: list[int] = []
        for part in super().value():
            try:
                out.append(int(float(part)))
            except ValueError:
                continue
        return out

    def clone(self) -> "IntListEditor":
        return IntListEditor()


class GroupListEditor(Editor):
    """One group of column names per line, comma separated within a line."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        from PySide6.QtWidgets import QPlainTextEdit

        self._edit = QPlainTextEdit()
        self._edit.setPlaceholderText("USA_Y002p0, USA_Y010p0\nDEU_Y002p0, DEU_Y010p0")
        self._edit.setMaximumHeight(90)
        self._edit.textChanged.connect(self.changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._edit)

    def value(self) -> list[list[str]]:
        groups: list[list[str]] = []
        for line in self._edit.toPlainText().splitlines():
            names = [p.strip() for p in line.split(",") if p.strip()]
            if names:
                groups.append(names)
        return groups

    def setValue(self, value: Any) -> None:
        rows = value or []
        self._edit.setPlainText(
            "\n".join(", ".join(str(c) for c in row) for row in rows)
        )

    def clone(self) -> "GroupListEditor":
        return GroupListEditor()


class PathEditor(Editor):
    """Text path plus a Browse button."""

    def __init__(self, *, directory: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self._directory = directory
        self._edit = QLineEdit()
        self._edit.setPlaceholderText(UNSET_PLACEHOLDER)
        self._edit.textEdited.connect(self.changed)
        browse = QToolButton()
        browse.setText("...")
        browse.setToolTip("Browse")
        browse.clicked.connect(self._browse)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._edit)
        layout.addWidget(browse)

    def _browse(self) -> None:
        current = self._edit.text().strip()
        if self._directory:
            picked = QFileDialog.getExistingDirectory(self, "Choose a folder", current)
        else:
            picked, _ = QFileDialog.getOpenFileName(self, "Choose a file", current)
        if picked:
            self._edit.setText(picked)
            self.changed.emit()

    def value(self) -> str | None:
        return self._edit.text().strip() or None

    def setValue(self, value: Any) -> None:
        self._edit.setText("" if value is None else str(value))

    def clone(self) -> "PathEditor":
        return PathEditor(directory=self._directory)


class ColumnsEditor(Editor):
    """Multi-select over the loaded data's columns.

    Falls back to free text when no data has been previewed yet, so a workflow
    can still be configured offline.
    """

    def __init__(
        self,
        *,
        single: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._single = single
        self._columns: list[str] = []

        self._list = QListWidget()
        self._list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
            if single
            else QAbstractItemView.SelectionMode.MultiSelection
        )
        self._list.setMaximumHeight(150)
        self._list.itemSelectionChanged.connect(self.changed)

        self._fallback = QLineEdit()
        self._fallback.setPlaceholderText(
            "Preview your data to choose columns, or type names"
        )
        self._fallback.textEdited.connect(self.changed)

        self._auto = QCheckBox("Choose automatically")
        self._auto.setToolTip(
            "Let gulfstream pick sensible columns once the data is loaded."
        )
        self._auto.toggled.connect(self._on_auto)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._auto)
        layout.addWidget(self._list)
        layout.addWidget(self._fallback)
        self._sync_visibility()

    def _on_auto(self, checked: bool) -> None:
        self._sync_visibility()
        self.changed.emit()

    def _sync_visibility(self) -> None:
        auto = self._auto.isChecked()
        has_columns = bool(self._columns)
        self._list.setVisible(not auto and has_columns)
        self._fallback.setVisible(not auto and not has_columns)

    def setColumns(self, columns: Sequence[str]) -> None:
        """Populate the choices from previewed data, preserving the selection."""
        current = self.value()
        self._columns = list(columns)
        self._list.clear()
        for name in self._columns:
            self._list.addItem(QListWidgetItem(name))
        self._sync_visibility()
        if current:
            self.setValue(current)

    def value(self) -> list[str]:
        if self._auto.isChecked():
            return []
        # isHidden, not isVisible: values are read before the window is shown.
        if self._columns and not self._list.isHidden():
            return [i.text() for i in self._list.selectedItems()]
        return [p.strip() for p in self._fallback.text().split(",") if p.strip()]

    def setValue(self, value: Any) -> None:
        if isinstance(value, str):
            names = [] if value == "__auto__" else [value]
        elif isinstance(value, dict):
            # A column-spec mapping is resolved downstream; show it as text.
            names = []
            self._fallback.setText(str(value))
        else:
            names = [str(v) for v in (value or []) if str(v) != "__auto__"]
        auto = not names
        self._auto.blockSignals(True)
        self._auto.setChecked(auto)
        self._auto.blockSignals(False)
        self._list.blockSignals(True)
        for row in range(self._list.count()):
            item = self._list.item(row)
            item.setSelected(item.text() in names)
        self._list.blockSignals(False)
        if not self._columns:
            self._fallback.setText(", ".join(names))
        self._sync_visibility()

    def clone(self) -> "ColumnsEditor":
        editor = ColumnsEditor(single=self._single)
        editor.setColumns(self._columns)
        return editor


class SingleColumnEditor(Editor):
    """Pick one column (or none) — used for the forecast target."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._combo = QComboBox()
        self._combo.setEditable(True)
        self._combo.addItem(UNSET_PLACEHOLDER, None)
        self._combo.currentTextChanged.connect(lambda _: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._combo)

    def setColumns(self, columns: Sequence[str]) -> None:
        current = self.value()
        self._combo.clear()
        self._combo.addItem(UNSET_PLACEHOLDER, None)
        for name in columns:
            self._combo.addItem(name, name)
        self.setValue(current)

    def value(self) -> str | None:
        text = self._combo.currentText().strip()
        return None if not text or text == UNSET_PLACEHOLDER else text

    def setValue(self, value: Any) -> None:
        self._combo.setCurrentText(UNSET_PLACEHOLDER if value is None else str(value))

    def clone(self) -> "SingleColumnEditor":
        return SingleColumnEditor()


def _humanize(value: str) -> str:
    """Turn an option value into a readable label without losing the original."""
    pretty = _PRETTY_OPTIONS.get(value)
    return pretty if pretty else value.replace("_", " ")


#: Option values whose plain-English name differs meaningfully from the key.
_PRETTY_OPTIONS: dict[str, str] = {
    "kernel_ruptures": "Kernel change-point search",
    "classical": "Classical labelling model",
    "pca": "PCA (principal components)",
    "kpca": "Kernel PCA",
    "raw": "Use columns as they are",
    "tsne": "t-SNE",
    "umap": "UMAP",
    "ica": "Independent components (ICA)",
    "fpca": "Functional PCA",
    "dmd": "Dynamic mode decomposition",
    "hmm": "Hidden Markov model",
    "msar": "Markov-switching autoregression",
    "ms_var": "Markov-switching VAR",
    "hdbscan": "HDBSCAN clustering",
    "optics": "OPTICS clustering",
    "kmeans": "k-means clustering",
    "bayesian_gmm": "Bayesian mixture model",
    "sticky_hdp_hmm": "Sticky HDP-HMM",
    "jump_model": "Jump model",
    "garch": "GARCH volatility",
    "stochastic_vol": "Stochastic volatility",
    "change_in_covariance": "Change in covariance",
    "nelson_siegel": "Nelson-Siegel curve factors",
    "diebold_li": "Diebold-Li curve factors",
    "dynamic_factor": "Dynamic factor model",
    "sparse_pca": "Sparse PCA",
    "robust_pca": "Robust PCA",
    "autoencoder": "Autoencoder",
    "tft": "Temporal fusion transformer",
    "wasserstein": "Wasserstein distance",
    "ruptures": "Ruptures change-point",
    "pelt": "PELT (fast, exact)",
    "binseg": "Binary segmentation",
    "bottomup": "Bottom-up merging",
    "wbs": "Wild binary segmentation",
    "bocpd": "Bayesian online change-point",
    "mosum": "Moving sum (MOSUM)",
    "kcp": "Kernel change-point (KCP)",
    "mmd_no_ts": "MMD (independent samples)",
    "mmd_ts": "MMD (time-series aware)",
    "mmd_perm": "MMD (permutation test)",
    "mmd_unbiased": "MMD (unbiased)",
    "mmd_linear": "MMD (linear-time)",
    "energy_distance": "Energy distance",
    "hotelling_t2": "Hotelling T-squared",
    "multivariate_cusum": "Multivariate CUSUM",
    "ks_pca": "Kolmogorov-Smirnov on components",
    "explained_variance": "By explained variance",
    "entropy": "By entropy",
    "svht": "Optimal hard threshold (SVHT)",
    "user_specified": "I will specify it",
    "acf_decay": "From autocorrelation decay",
    "proportional": "Proportional to regime length",
    "ess": "From effective sample size",
    "majority_voting": "Majority vote",
    "interval_overlap": "Interval overlap",
    "interval_overlap_efficient": "Interval overlap (fast)",
    "nopost_processing": "None",
    "neighbor_comparison": "Neighbour comparison",
    "lag_interval": "Lag interval",
    "rff": "Random Fourier features",
    "nystroem": "Nystroem",
    "inv_rff": "Inverse random Fourier features",
    "mse_to_mean": "Distance from the regime average",
    "mad_to_median": "Distance from the regime median",
    "mse_on_diff": "Distance on period-to-period changes",
    "factor_residual": "Unexplained by common factors",
    "hotelling_within": "Hotelling T-squared within regime",
    "cusum_intensity": "CUSUM intensity",
    "energy_split": "Best energy-distance split",
    "mmd_split": "Best MMD split",
    "covariance_aware": "Per-regime covariance",
    "mahalanobis_weights": "Mahalanobis weights",
    "mixture": "Mixture of regimes",
    "pooled": "Pooled covariance",
    "elbow": "Elbow method",
    "lasso": "LASSO path",
    "xgboost": "Gradient boosting (XGBoost)",
    "tcn": "Temporal convolutional network",
    "write": "Save to disk",
    "display": "Show on screen",
    "display_and_write": "Show and save",
    "synthetic": "Synthetic test data",
    "faker": "Generated sample panel",
    "parquet": "Parquet file",
    "duckdb": "DuckDB database",
    "sqlite": "SQLite database",
    "csv": "CSV file",
    "full": "Full",
    "iterative_pca": "Iterative PCA",
    "median": "Median heuristic",
    "sk_scale": "scikit-learn scale",
    "total_variance": "Total variance",
    "max_variance": "Maximum variance",
    "unscaled_max_variance": "Unscaled maximum variance",
    "rbf": "RBF (Gaussian)",
    "laplacian": "Laplacian",
    "chi2": "Chi-squared",
    "additive_chi2": "Additive chi-squared",
    "poly": "Polynomial",
    "sigmoid": "Sigmoid",
    "linear": "Linear",
    "cosine": "Cosine",
}


def humanize(value: str) -> str:
    """Public alias so pages can label option values consistently."""
    return _humanize(value)
