from __future__ import annotations

from pathlib import Path

import cshogi
import numpy as np
import torch

from position_analysis.features.constants import (
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from position_analysis.features.feature_vector import (
    compute_position_features,
)

from position_analysis.training.mlp import PositionMLP

from position_analysis.training.preprocessing import (
    FeatureStandardizer,
    TargetTransform,
)


DEFAULT_MODEL = Path(
    "position_analysis/models/"
    "suisho_mlp_500k/clip7500.pt"
)


class PositionEvaluator:

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL,
        device: str = "cpu",
    ):

        self.model_path = Path(model_path)
        self.device = torch.device(device)

        checkpoint = torch.load(
            self.model_path,
            map_location="cpu",
            weights_only=True,
        )

        self.feature_names = tuple(
            checkpoint["feature_names"]
        )

        if self.feature_names != tuple(FEATURE_NAMES):
            raise ValueError("Feature names mismatch")

        self.perspective = checkpoint["perspective"]

        if self.perspective != "side_to_move":
            raise ValueError(
                "Unsupported model perspective"
            )

        mean = np.asarray(
            checkpoint["feature_mean"],
            dtype=np.float64,
        )

        std = np.asarray(
            checkpoint["feature_std"],
            dtype=np.float64,
        )

        if mean.shape != (FEATURE_COUNT,):
            raise ValueError("Invalid mean shape")

        if std.shape != (FEATURE_COUNT,):
            raise ValueError("Invalid std shape")

        if not np.isfinite(mean).all():
            raise ValueError("Invalid feature mean")

        if not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("Invalid feature std")

        self.standardizer = FeatureStandardizer(
            mean=mean,
            std=std,
        )

        self.target_transform = TargetTransform(
            **checkpoint["target_transform"]
        )

        scale = self.target_transform.scale

        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid target scale")

        self.architecture = tuple(
            checkpoint["architecture"]
        )

        input_dim, hidden1, hidden2, output_dim = (
            self.architecture
        )

        if input_dim != FEATURE_COUNT or output_dim != 1:
            raise ValueError("Invalid architecture")

        self.model = PositionMLP(
            input_dim=input_dim,
            hidden1=hidden1,
            hidden2=hidden2,
            activation=checkpoint["activation"],
        )

        self.model.load_state_dict(
            checkpoint["state_dict"],
            strict=True,
        )

        self.model.to(self.device)
        self.model.eval()

        self.best_epoch = checkpoint["best_epoch"]

    def predict_batch(self, features) -> np.ndarray:
        """標準化前の特徴量から評価値を一括計算する。"""

        X = np.asarray(
            features,
            dtype=np.float32,
        )

        if X.ndim != 2 or X.shape[1] != FEATURE_COUNT:
            raise ValueError(
                f"Invalid feature shape: {X.shape}"
            )

        if not np.isfinite(X).all():
            raise ValueError("Invalid feature values")

        standardized = self.standardizer.transform(X)

        tensor = torch.as_tensor(
            standardized,
            dtype=torch.float32,
            device=self.device,
        )

        with torch.inference_mode():

            prediction = (
                self.model(tensor)
                .cpu()
                .numpy()
            )

        scores = self.target_transform.inverse(
            prediction
        )

        if not np.isfinite(scores).all():
            raise ValueError("Invalid prediction")

        return scores

    def predict(self, features) -> float:
        """単一特徴量ベクトルから評価値を計算する。"""

        X = np.asarray(
            features,
            dtype=np.float32,
        )

        if X.shape != (FEATURE_COUNT,):
            raise ValueError(
                f"Invalid feature shape: {X.shape}"
            )

        return float(
            self.predict_batch(X[None, :])[0]
        )

    def evaluate_board(
        self,
        board: cshogi.Board,
        perspective: int | None = None,
    ) -> float:
        """局面を評価し、指定した視点で返す。"""

        if perspective is None:
            perspective = board.turn

        if perspective not in (
            cshogi.BLACK,
            cshogi.WHITE,
        ):
            raise ValueError("Invalid perspective")

        features = compute_position_features(
            board,
            board.turn,
        )

        score = self.predict(features.vector)

        if perspective != board.turn:
            score = -score

        return score
