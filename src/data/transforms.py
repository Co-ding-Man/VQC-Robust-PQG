"""Feature and target transform implementations for canonical datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class FeatureTransform(Protocol):
    def fit(self, x: NDArray[np.float64]) -> "FeatureTransform":
        """Fit transform statistics on feature matrix."""

    def transform(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the forward feature transform."""

    def inverse_transform(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the inverse feature transform."""

    def transform_scale(self) -> NDArray[np.float64]:
        """Return the elementwise derivative of transformed features w.r.t. raw features."""


class TargetTransform(Protocol):
    def fit(self, y: NDArray[np.float64]) -> "TargetTransform":
        """Fit transform statistics on target vector."""

    def transform(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the forward target transform."""

    def inverse_transform(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the inverse target transform."""

    def inverse_scale(self) -> float:
        """Return derivative of inverse_transform with respect to transformed targets."""


@dataclass
class FeaturewiseAffineToPi:
    """Scale each feature independently to a target interval, defaulting to [-pi, pi]."""

    target_min: float = -np.pi
    target_max: float = np.pi
    clip: bool = True
    data_min_: NDArray[np.float64] | None = None
    data_max_: NDArray[np.float64] | None = None

    def fit(self, x: NDArray[np.float64]) -> "FeaturewiseAffineToPi":
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Feature matrix must be 2D, got shape {x.shape}.")
        self.data_min_ = np.min(x, axis=0)
        self.data_max_ = np.max(x, axis=0)
        return self

    def transform(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError(
                "FeaturewiseAffineToPi must be fitted before transform()."
            )
        x = np.asarray(x, dtype=np.float64)
        denom = np.where(
            self.data_max_ > self.data_min_, self.data_max_ - self.data_min_, 1.0
        )
        scaled = (x - self.data_min_) / denom
        transformed = self.target_min + scaled * (self.target_max - self.target_min)
        if self.clip:
            transformed = np.clip(transformed, self.target_min, self.target_max)
        return transformed.astype(np.float64)

    def inverse_transform(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError(
                "FeaturewiseAffineToPi must be fitted before inverse_transform()."
            )
        x = np.asarray(x, dtype=np.float64)
        scaled = (x - self.target_min) / (self.target_max - self.target_min)
        return (self.data_min_ + scaled * (self.data_max_ - self.data_min_)).astype(
            np.float64
        )

    def transform_scale(self) -> NDArray[np.float64]:
        """Return per-feature derivative of transformed values w.r.t. raw values."""

        if self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError(
                "FeaturewiseAffineToPi must be fitted before transform_scale()."
            )
        denom = np.where(
            self.data_max_ > self.data_min_, self.data_max_ - self.data_min_, 1.0
        )
        scale = (self.target_max - self.target_min) / denom
        return np.asarray(scale, dtype=np.float64)

    def to_state(self) -> dict[str, NDArray[np.float64] | float | bool | str]:
        """Serialize transform configuration and fitted statistics."""

        return {
            "name": "featurewise_affine_to_pi",
            "target_min": float(self.target_min),
            "target_max": float(self.target_max),
            "clip": bool(self.clip),
            "data_min": None
            if self.data_min_ is None
            else np.asarray(self.data_min_, dtype=np.float64),
            "data_max": None
            if self.data_max_ is None
            else np.asarray(self.data_max_, dtype=np.float64),
        }

    @classmethod
    def from_state(cls, state: dict[str, object]) -> "FeaturewiseAffineToPi":
        """Restore transform from serialized state."""

        transform = cls(
            target_min=float(state.get("target_min", -np.pi)),
            target_max=float(state.get("target_max", np.pi)),
            clip=bool(state.get("clip", True)),
        )
        data_min = state.get("data_min")
        data_max = state.get("data_max")
        transform.data_min_ = (
            None if data_min is None else np.asarray(data_min, dtype=np.float64)
        )
        transform.data_max_ = (
            None if data_max is None else np.asarray(data_max, dtype=np.float64)
        )
        return transform


@dataclass
class MinMaxToMinusOneOne:
    """Scale scalar targets to [-1, 1] using training-set min/max."""

    data_min_: float | None = None
    data_max_: float | None = None

    def fit(self, y: NDArray[np.float64]) -> "MinMaxToMinusOneOne":
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1:
            raise ValueError(f"Target vector must be 1D, got shape {y.shape}.")
        self.data_min_ = float(np.min(y))
        self.data_max_ = float(np.max(y))
        return self

    def transform(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError("MinMaxToMinusOneOne must be fitted before transform().")
        y = np.asarray(y, dtype=np.float64)
        denom = self.data_max_ - self.data_min_
        if denom <= 0.0:
            return np.zeros_like(y, dtype=np.float64)
        scaled = (y - self.data_min_) / denom
        return (-1.0 + 2.0 * scaled).astype(np.float64)

    def inverse_transform(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError(
                "MinMaxToMinusOneOne must be fitted before inverse_transform()."
            )
        y = np.asarray(y, dtype=np.float64)
        scaled = 0.5 * (y + 1.0)
        return (self.data_min_ + scaled * (self.data_max_ - self.data_min_)).astype(
            np.float64
        )

    def inverse_scale(self) -> float:
        """Return derivative of inverse_transform with respect to transformed targets."""

        if self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError(
                "MinMaxToMinusOneOne must be fitted before inverse_scale()."
            )
        return 0.5 * (self.data_max_ - self.data_min_)

    def to_state(self) -> dict[str, float | str | None]:
        """Serialize transform configuration and fitted statistics."""

        return {
            "name": "minmax_to_minus_one_one",
            "data_min": self.data_min_,
            "data_max": self.data_max_,
        }

    @classmethod
    def from_state(cls, state: dict[str, object]) -> "MinMaxToMinusOneOne":
        """Restore transform from serialized state."""

        transform = cls()
        data_min = state.get("data_min")
        data_max = state.get("data_max")
        transform.data_min_ = None if data_min is None else float(data_min)
        transform.data_max_ = None if data_max is None else float(data_max)
        return transform


def build_feature_transform(name: str, **kwargs: object) -> FeatureTransform:
    """Build a feature transform from configuration name."""

    if name == "featurewise_affine_to_pi":
        target_range = kwargs.get("target_range", (-np.pi, np.pi))
        clip = bool(kwargs.get("clip", True))
        target_min, target_max = float(target_range[0]), float(target_range[1])
        return FeaturewiseAffineToPi(
            target_min=target_min, target_max=target_max, clip=clip
        )
    raise ValueError(f"Unsupported feature transform: {name}")


def build_target_transform(name: str, **_: object) -> TargetTransform:
    """Build a target transform from configuration name."""

    if name == "minmax_to_minus_one_one":
        return MinMaxToMinusOneOne()
    raise ValueError(f"Unsupported target transform: {name}")
