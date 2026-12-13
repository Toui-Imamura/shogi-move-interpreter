from __future__ import annotations

from dataclasses import dataclass

import cshogi
import numpy as np

from position_analysis.features.constants import (
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from position_analysis.features.feature_vector import (
    compute_position_features,
)

from position_analysis.inference.evaluator import (
    PositionEvaluator,
)


@dataclass(frozen=True)
class FeatureContribution:

    feature_id: str
    feature_value: float
    baseline_value: float
    original_score: float
    ablated_score: float
    contribution: float


@dataclass(frozen=True)
class FeatureAblationResult:

    original_score: float
    baseline: str
    contributions: tuple[FeatureContribution, ...]
    perspective: int | None = None
    sfen: str | None = None

    def ranked(self):

        return sorted(
            self.contributions,
            key=lambda item: abs(item.contribution),
            reverse=True,
        )

    def as_dict(self):

        return {
            item.feature_id: item.contribution
            for item in self.contributions
        }


class FeatureAblation:

    def __init__(
        self,
        evaluator: PositionEvaluator,
    ):

        self.evaluator = evaluator

    def analyze(
        self,
        features,
        baseline: str = "zero",
    ) -> FeatureAblationResult:

        X = np.asarray(
            features,
            dtype=np.float32,
        )

        if X.shape != (FEATURE_COUNT,):
            raise ValueError(
                f"Invalid feature shape: {X.shape}"
            )

        if not np.isfinite(X).all():
            raise ValueError("Invalid feature values")

        if baseline == "zero":

            baseline_values = np.zeros(
                FEATURE_COUNT,
                dtype=np.float32,
            )

        elif baseline == "mean":

            baseline_values = (
                self.evaluator.standardizer.mean
                .astype(np.float32)
            )

        else:

            raise ValueError(
                f"Unknown baseline: {baseline}"
            )

        # 1行目: 全特徴量
        # 2〜13行目: 1特徴量ずつ置換

        batch = np.repeat(
            X[None, :],
            FEATURE_COUNT + 1,
            axis=0,
        )

        for i in range(FEATURE_COUNT):

            batch[i + 1, i] = baseline_values[i]

        scores = self.evaluator.predict_batch(
            batch
        )

        original_score = float(scores[0])

        contributions = []

        for i, name in enumerate(FEATURE_NAMES):

            ablated_score = float(
                scores[i + 1]
            )

            contributions.append(
                FeatureContribution(
                    feature_id=name,
                    feature_value=float(X[i]),
                    baseline_value=float(
                        baseline_values[i]
                    ),
                    original_score=original_score,
                    ablated_score=ablated_score,
                    contribution=(
                        original_score
                        - ablated_score
                    ),
                )
            )

        return FeatureAblationResult(
            original_score=original_score,
            baseline=baseline,
            contributions=tuple(contributions),
        )

    def analyze_board(
        self,
        board: cshogi.Board,
        baseline: str = "zero",
    ) -> FeatureAblationResult:

        features = compute_position_features(
            board,
            board.turn,
        )

        result = self.analyze(
            features.vector,
            baseline=baseline,
        )

        return FeatureAblationResult(
            original_score=result.original_score,
            baseline=result.baseline,
            contributions=result.contributions,
            perspective=board.turn,
            sfen=board.sfen(),
        )
