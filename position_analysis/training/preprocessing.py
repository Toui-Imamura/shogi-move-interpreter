from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FeatureStandardizer:

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X):

        mean = X.astype(
            np.float64
        ).mean(axis=0)

        std = X.astype(
            np.float64
        ).std(axis=0)

        std[std < 1e-8] = 1.0

        return cls(
            mean=mean,
            std=std,
        )

    def transform(self, X):

        return (
            (X - self.mean) / self.std
        ).astype(np.float32)


@dataclass
class TargetTransform:

    method: str
    scale: float
    clip: float | None = None

    @classmethod
    def fit(cls, y, method):

        y = np.asarray(
            y,
            dtype=np.float64,
        )

        if method == "raw":

            return cls(
                method=method,
                scale=1.0,
            )

        if method == "linear":

            return cls(
                method=method,
                scale=max(
                    float(y.std()), 1e-8
                ),
            )

        if method.startswith("clip"):

            threshold = float(
                method.removeprefix("clip")
            )

            clipped = np.clip(
                y,
                -threshold,
                threshold,
            )

            return cls(
                method=method,
                scale=max(
                    float(clipped.std()), 1e-8
                ),
                clip=threshold,
            )

        if method == "asinh":

            return cls(
                method=method,
                scale=max(
                    float(y.std()), 1e-8
                ),
            )

        raise ValueError(
            f"Unknown method: {method}"
        )

    def transform(self, y):

        y = np.asarray(
            y,
            dtype=np.float64,
        )

        if self.clip is not None:

            y = np.clip(
                y,
                -self.clip,
                self.clip,
            )

        y = y / self.scale

        if self.method == "asinh":

            y = np.arcsinh(y)

        return y.astype(np.float32)

    def inverse(self, y):

        y = np.asarray(
            y,
            dtype=np.float64,
        )

        if self.method == "asinh":

            y = np.sinh(y)

        return y * self.scale
