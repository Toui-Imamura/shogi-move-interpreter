"""単一局面から12次元特徴量ベクトルを生成する."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

import cshogi

from .constants import (
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from .material import p01_material

from .activity import (
    p02_activity,
    p03_proximity,
    p12_restriction,
)

from .coordination import p04_coordination

from .attack import (
    p05_threat,
    p06_concentration,
    p07_outpost,
)

from .defense import p08_vulnerability

from .king_safety import (
    p09_king_defense,
    p10_king_pressure,
    p11_king_escape,
)


@dataclass(frozen=True)
class PositionFeatureVector:
    """単一局面の特徴量計算結果."""

    sfen: str
    perspective: int
    turn: int

    vector: tuple[float, ...]

    results: dict[str, Any]

    @property
    def feature_names(self) -> tuple[str, ...]:

        return tuple(FEATURE_NAMES)

    def as_dict(self) -> dict[str, float]:

        return dict(
            zip(
                self.feature_names,
                self.vector,
            )
        )

    def get_value(self, feature_id: str) -> float:

        return self.as_dict()[feature_id]

    def get_result(self, feature_id: str) -> Any:

        return self.results[feature_id]


def compute_position_features(
    board: cshogi.Board,
    perspective: int,
) -> PositionFeatureVector:
    """指定した視点からP01〜P12を一括計算する."""

    if perspective not in (
        cshogi.BLACK,
        cshogi.WHITE,
    ):
        raise ValueError(
            f"Invalid perspective: {perspective}"
        )

    # P12でも利用するため、P02を先に計算
    activity = p02_activity(
        board,
        perspective,
    )

    results = {
        "P01": p01_material(
            board, perspective
        ),
        "P02": activity,
        "P03": p03_proximity(
            board, perspective
        ),
        "P04": p04_coordination(
            board, perspective
        ),
        "P05": p05_threat(
            board, perspective
        ),
        "P06": p06_concentration(
            board, perspective
        ),
        "P07": p07_outpost(
            board, perspective
        ),
        "P08": p08_vulnerability(
            board, perspective
        ),
        "P09": p09_king_defense(
            board, perspective
        ),
        "P10": p10_king_pressure(
            board, perspective
        ),
        "P11": p11_king_escape(
            board, perspective
        ),
        "P12": p12_restriction(
            board,
            perspective,
            activity=activity,
        ),
    }

    # FEATURE_NAMESの順序を固定して数値化
    vector = tuple(
        float(results[name].value)
        for name in FEATURE_NAMES
    )

    if len(vector) != FEATURE_COUNT:

        raise ValueError(
            f"Expected {FEATURE_COUNT} features, "
            f"got {len(vector)}"
        )

    if not all(isfinite(x) for x in vector):

        raise ValueError(
            "Feature vector contains NaN or Inf"
        )

    return PositionFeatureVector(
        sfen=board.sfen(),
        perspective=perspective,
        turn=board.turn,
        vector=vector,
        results=results,
    )


def position_to_vector(
    board: cshogi.Board,
    perspective: int,
) -> tuple[float, ...]:
    """ニューラルネットワーク用の数値のみを返す."""

    return compute_position_features(
        board,
        perspective,
    ).vector
