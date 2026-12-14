"""Full-market panel features and masked multi-output helpers for XGBoost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import svds


PANEL_TRAINING_MATRIX = "QuantileDMatrix"


def build_panel_quantile_matrices(
    xgb: Any,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    *,
    max_bin: int,
    nthread: int,
) -> tuple[Any, Any]:
    """Quantize the training panel and reuse its cut points on validation."""
    train = xgb.QuantileDMatrix(
        train_features, label=train_labels, max_bin=max_bin, nthread=nthread
    )
    validation = xgb.QuantileDMatrix(
        validation_features,
        label=validation_labels,
        max_bin=max_bin,
        nthread=nthread,
        ref=train,
    )
    return train, validation


@dataclass(frozen=True)
class PanelReturnSplit:
    features: np.ndarray
    targets: np.ndarray
    target_mask: np.ndarray
    base_close: np.ndarray
    future_close: np.ndarray
    origin_dates: np.ndarray
    origin_count: int
    ticker_count: int
    horizon_count: int


@dataclass(frozen=True)
class PanelTargetPCA:
    mean: np.ndarray
    components: np.ndarray
    explained_variance_ratio: float

    @property
    def output_width(self) -> int:
        return int(self.mean.size)

    @property
    def component_count(self) -> int:
        return int(self.components.shape[0])

    @classmethod
    def fit(
        cls,
        targets: np.ndarray,
        target_mask: np.ndarray,
        *,
        n_components: int,
        random_state: int,
    ) -> PanelTargetPCA:
        if targets.ndim != 2 or target_mask.shape != targets.shape:
            raise ValueError("PCA targets and mask must have matching 2D shapes.")
        if not 0 < n_components < min(targets.shape):
            raise ValueError(
                "PCA component count must be positive and smaller than both "
                "the origin count and output width."
            )
        mask = np.asarray(target_mask, dtype=bool)
        if np.any(mask & ~np.isfinite(targets)):
            raise ValueError("A valid PCA target is non-finite.")
        valid_counts = mask.sum(axis=0)
        if np.any(valid_counts == 0):
            raise ValueError("Every PCA output must have a valid training target.")

        valid_values = np.where(mask, targets, 0.0).astype(
            np.float32, copy=False
        )
        mean = (valid_values.sum(axis=0) / valid_counts).astype(
            np.float32, copy=False
        )
        centered = np.where(mask, targets, mean).astype(
            np.float32, copy=False
        )
        centered -= mean
        _, singular_values, right_vectors = svds(
            centered,
            k=n_components,
            which="LM",
            random_state=random_state,
        )
        order = np.argsort(singular_values)[::-1]
        singular_values = singular_values[order]
        components = right_vectors[order].astype(np.float32, copy=False)
        total_variance = float(
            np.einsum("ij,ij->", centered, centered, dtype=np.float64)
        )
        if total_variance <= 0:
            raise ValueError("PCA training targets have no variance.")
        explained_variance_ratio = float(
            np.square(singular_values, dtype=np.float64).sum()
            / total_variance
        )
        return cls(
            mean=mean,
            components=components,
            explained_variance_ratio=explained_variance_ratio,
        )

    def transform(
        self, targets: np.ndarray, target_mask: np.ndarray
    ) -> np.ndarray:
        if targets.ndim != 2 or target_mask.shape != targets.shape:
            raise ValueError("PCA targets and mask must have matching 2D shapes.")
        if targets.shape[1] != self.output_width:
            raise ValueError("PCA target width does not match the fitted transform.")
        mask = np.asarray(target_mask, dtype=bool)
        if np.any(mask & ~np.isfinite(targets)):
            raise ValueError("A valid PCA target is non-finite.")
        filled = np.where(mask, targets, self.mean).astype(
            np.float32, copy=False
        )
        return (filled - self.mean) @ self.components.T

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if values.ndim != 2 or values.shape[1] != self.component_count:
            raise ValueError(
                "PCA scores must have shape [origins, fitted_components]."
            )
        return values @ self.components + self.mean

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            mean=self.mean,
            components=self.components,
            explained_variance_ratio=np.asarray(
                self.explained_variance_ratio, dtype=np.float64
            ),
        )

    @classmethod
    def load(cls, path: str) -> PanelTargetPCA:
        with np.load(path) as arrays:
            return cls(
                mean=np.asarray(arrays["mean"], dtype=np.float32),
                components=np.asarray(arrays["components"], dtype=np.float32),
                explained_variance_ratio=float(
                    arrays["explained_variance_ratio"]
                ),
            )


def build_panel_return_matrix(
    dataset: Any, *, ticker_count: int
) -> PanelReturnSplit:
    """Flatten each full-market context while preserving all target masks."""
    if ticker_count <= 0 or len(dataset) <= 0:
        raise ValueError("ticker_count and dataset length must be positive.")

    first_sample = dataset[0]
    context_length, sample_ticker_count, feature_count = np.asarray(
        first_sample["features"]
    ).shape
    if sample_ticker_count != ticker_count:
        raise ValueError("Feature asset count must match the ticker list.")
    horizon_count = np.asarray(first_sample["targets"]).shape[-1]
    origin_count = len(dataset)
    feature_width = context_length * ticker_count * feature_count
    feature_width += context_length * ticker_count

    features = np.empty((origin_count, feature_width), dtype=np.float32)
    targets = np.empty(
        (origin_count, ticker_count, horizon_count), dtype=np.float32
    )
    target_mask = np.empty(
        (origin_count, ticker_count, horizon_count), dtype=bool
    )
    base_close = np.empty((origin_count, ticker_count), dtype=np.float64)
    future_close = np.empty(
        (origin_count, ticker_count, horizon_count), dtype=np.float64
    )
    origin_dates: list[str] = []

    for origin_index in range(origin_count):
        sample = dataset[origin_index]
        context_features = np.asarray(sample["features"], dtype=np.float32)
        asset_mask = np.asarray(sample["asset_mask"], dtype=bool)
        sample_targets = np.asarray(sample["targets"], dtype=np.float32)
        sample_target_mask = np.asarray(sample["target_mask"], dtype=bool)
        if context_features.shape != (
            context_length,
            ticker_count,
            feature_count,
        ):
            raise ValueError("Feature shape changed within the forecast dataset.")
        if asset_mask.shape != (context_length, ticker_count):
            raise ValueError("Asset mask must match context and ticker dimensions.")
        if sample_targets.shape != (ticker_count, horizon_count):
            raise ValueError("Targets must have shape [tickers, horizons].")
        if sample_target_mask.shape != sample_targets.shape:
            raise ValueError("Target mask must match the target shape.")

        features[origin_index] = np.concatenate(
            (context_features.reshape(-1), asset_mask.reshape(-1).astype(np.float32))
        )
        targets[origin_index] = sample_targets
        target_mask[origin_index] = sample_target_mask
        base_close[origin_index] = np.asarray(
            sample["base_close"], dtype=np.float64
        )
        future_close[origin_index] = np.asarray(
            sample["future_close"], dtype=np.float64
        )
        origin_dates.append(str(sample["origin_date"]))

    if not np.isfinite(features).all():
        raise ValueError("XGBoost panel features contain non-finite values.")
    if np.any(target_mask & ~np.isfinite(targets)):
        raise ValueError("A valid cumulative-return target is non-finite.")
    return PanelReturnSplit(
        features=features,
        targets=targets,
        target_mask=target_mask,
        base_close=base_close,
        future_close=future_close,
        origin_dates=np.asarray(origin_dates, dtype=str),
        origin_count=origin_count,
        ticker_count=ticker_count,
        horizon_count=horizon_count,
    )


def masked_squared_error_gradients(
    prediction: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return squared-error gradients with zero contribution for masked labels."""
    if prediction.shape != target.shape or target_mask.shape != target.shape:
        raise ValueError("Prediction, target, and target_mask shapes must match.")
    if not np.isfinite(prediction).all():
        raise ValueError("XGBoost produced non-finite predictions.")
    mask = np.asarray(target_mask, dtype=bool)
    gradient = np.zeros_like(prediction)
    gradient[mask] = prediction[mask] - target[mask]
    hessian = mask.astype(prediction.dtype, copy=False)
    return gradient, hessian


def masked_rmse(
    prediction: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
) -> float:
    """Compute RMSE over only valid labels in a multi-output target matrix."""
    if prediction.shape != target.shape or target_mask.shape != target.shape:
        raise ValueError("Prediction, target, and target_mask shapes must match.")
    valid = np.asarray(target_mask, dtype=bool)
    if not valid.any():
        raise ValueError("Masked RMSE requires at least one valid target.")
    errors = prediction[valid] - target[valid]
    if not np.isfinite(errors).all():
        raise ValueError("Masked RMSE received non-finite errors.")
    return float(np.sqrt(np.square(errors).mean()))
