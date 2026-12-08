"""TCN (Temporal Convolutional Network) forecasting.

Ported from ``represent/src/xgboost_torch_cn_pred.py`` (``TCNForecastModel``)
and rewritten as a ``lightning.pytorch.LightningModule`` instead of a manual
training loop, for consistency with :func:`gulfstream.detectors.tft.train_tft`.
Trains a multi-output TCN to predict the next row of a (possibly
multivariate) series from a fixed-length window of prior rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import lightning.pytorch as lightning_pl
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from pytorch_tcn import TCN

from gulfstream.common import frames

logger = logging.getLogger(__name__)

DEFAULT_NUM_CHANNELS = [25] * 7


def build_sequences(
    df: pl.DataFrame, seq_length: int = 30
) -> tuple[np.ndarray, np.ndarray]:
    """Windowed ``(X, y)`` pairs: ``seq_length`` rows predict the next row.

    Args:
        df: Feature frame with a ``date`` column; all other columns are
            treated as the (possibly multivariate) series to forecast.
        seq_length: Number of prior rows used to predict the next row.

    Returns:
        ``X`` shape ``(n_windows, seq_length, n_features)``, ``y`` shape
        ``(n_windows, n_features)``.
    """
    values = frames.to_numpy(df).astype(np.float32)
    n = values.shape[0]
    n_windows = max(0, n - seq_length)
    n_features = values.shape[1]
    X = np.empty((n_windows, seq_length, n_features), dtype=np.float32)
    y = np.empty((n_windows, n_features), dtype=np.float32)
    for i in range(n_windows):
        X[i] = values[i : i + seq_length]
        y[i] = values[i + seq_length]
    return X, y


class TCNForecastModule(lightning_pl.LightningModule):
    """TCN + linear head predicting the next row from a window of prior rows."""

    def __init__(
        self,
        num_inputs: int,
        num_channels: list[int] | None = None,
        kernel_size: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
    ) -> None:
        """
        Args:
            num_inputs: Number of features per timestep.
            num_channels: TCN channel sizes per layer.
            kernel_size: Convolution kernel size.
            dropout: Dropout rate.
            learning_rate: Adam learning rate.
        """
        super().__init__()
        self.save_hyperparameters()
        channels = num_channels or DEFAULT_NUM_CHANNELS
        self.tcn = TCN(
            num_inputs=num_inputs,
            num_channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.head = nn.Linear(channels[-1], num_inputs)
        self.criterion = nn.MSELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(batch, seq_length, num_inputs)`` -> ``(batch, num_inputs)``."""
        x = x.transpose(1, 2)  # (batch, num_inputs, seq_length), TCN's NCL convention
        out = self.tcn(x)  # (batch, channels[-1], seq_length)
        return self.head(out[:, :, -1])

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        x, y = batch
        loss = self.criterion(self(x), y)
        self.log("train_loss", loss, prog_bar=False)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)


@dataclass
class TCNForecastResult:
    """Trained module, held-out predictions, and error metrics."""

    module: TCNForecastModule
    feature_columns: list[str]
    predictions: np.ndarray = field(default_factory=lambda: np.empty(0))
    actuals: np.ndarray = field(default_factory=lambda: np.empty(0))
    metrics: dict[str, float] = field(default_factory=dict)


def fit_tcn_forecast(
    df: pl.DataFrame,
    seq_length: int = 30,
    num_channels: list[int] | None = None,
    kernel_size: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    max_epochs: int = 20,
    train_split: float = 0.8,
    accelerator: str = "cpu",
) -> TCNForecastResult:
    """Fit a TCN to forecast all feature columns one step ahead.

    Args:
        df: Feature frame with a ``date`` column plus one or more numeric
            feature columns.
        seq_length: Number of prior rows used to predict the next row.
        num_channels: TCN channel sizes per layer. Defaults to ``[25] * 7``
            (matching the source implementation).
        kernel_size: Convolution kernel size.
        dropout: Dropout rate.
        learning_rate: Adam learning rate.
        batch_size: Training/validation batch size.
        max_epochs: Maximum training epochs (no early stopping — this is a
            small utility model, not a tuned production forecaster).
        train_split: Fraction of windows used for training.
        accelerator: Lightning accelerator (``"cpu"`` or ``"gpu"``).

    Returns:
        Trained module, feature columns, and held-out (test-split)
        predictions / MAE / RMSE (pooled across features).
    """
    feature_columns = frames.feature_columns(df)
    X, y = build_sequences(df, seq_length)
    n = X.shape[0]
    if n < 2:
        raise ValueError(
            f"Need at least 2 windows (got {n}); increase data or shrink seq_length."
        )
    train_size = max(1, int(n * train_split))

    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X[:train_size]), torch.from_numpy(y[:train_size])
    )
    test_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X[train_size:]), torch.from_numpy(y[train_size:])
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False
    )

    module = TCNForecastModule(
        num_inputs=X.shape[2],
        num_channels=num_channels,
        kernel_size=kernel_size,
        dropout=dropout,
        learning_rate=learning_rate,
    )
    trainer = lightning_pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        enable_checkpointing=False,
    )
    trainer.fit(module, train_dataloaders=train_loader)

    module.eval()
    preds: list[np.ndarray] = []
    actuals: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in test_loader:
            preds.append(module(xb).numpy())
            actuals.append(yb.numpy())
    predictions = np.concatenate(preds, axis=0) if preds else np.empty((0, X.shape[2]))
    actual_arr = (
        np.concatenate(actuals, axis=0) if actuals else np.empty((0, X.shape[2]))
    )

    metrics: dict[str, float] = {}
    if predictions.shape[0] > 0:
        from sklearn.metrics import mean_absolute_error, mean_squared_error

        metrics["mae"] = float(mean_absolute_error(actual_arr, predictions))
        metrics["rmse"] = float(np.sqrt(mean_squared_error(actual_arr, predictions)))
        logger.info("TCN forecast: MAE=%.4f RMSE=%.4f", metrics["mae"], metrics["rmse"])
    else:
        logger.warning(
            "No held-out windows (train_split=%s left none for test).", train_split
        )

    return TCNForecastResult(
        module=module,
        feature_columns=feature_columns,
        predictions=predictions,
        actuals=actual_arr,
        metrics=metrics,
    )


def predict_future(
    result: TCNForecastResult,
    last_window: np.ndarray,
    future_steps: int = 10,
) -> np.ndarray:
    """Iteratively roll the trained TCN forward ``future_steps`` steps.

    Args:
        result: Output of :func:`fit_tcn_forecast`.
        last_window: Shape ``(seq_length, n_features)``, the most recent
            observed window.
        future_steps: Number of future one-step predictions to produce.

    Returns:
        Shape ``(future_steps, n_features)``.
    """
    module = result.module
    module.eval()
    window = np.asarray(last_window, dtype=np.float32).copy()
    predictions = np.empty((future_steps, window.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for step in range(future_steps):
            x = torch.from_numpy(window[np.newaxis, ...])
            pred = module(x).numpy()[0]
            predictions[step] = pred
            window = np.vstack([window[1:], pred[np.newaxis, :]])
    return predictions
