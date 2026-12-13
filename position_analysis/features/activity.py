"""P02・P03・P12: 駒の活動性に関する特徴量."""

from __future__ import annotations

from dataclasses import dataclass

import cshogi

from .common import (
    iter_pieces,
    opponent,
    movement_targets,
    build_attack_map,
    build_attack_counts,
    king_square,
    chebyshev_distance,
)


# ============================================================
# 共通データ構造
# ============================================================

@dataclass(frozen=True)
class PieceActivity:
    square: int
    piece_type: int
    targets: frozenset[int]

    @property
    def count(self) -> int:
        return len(self.targets)


@dataclass(frozen=True)
class PieceProximity:
    square: int
    piece_type: int
    distance: int
    score: float


@dataclass(frozen=True)
class PieceRestriction:
    square: int
    piece_type: int
    targets: frozenset[int]
    restricted_targets: frozenset[int]

    @property
    def total_count(self) -> int:
        return len(self.targets)

    @property
    def restricted_count(self) -> int:
        return len(self.restricted_targets)

    @property
    def unrestricted_count(self) -> int:
        return self.total_count - self.restricted_count


# ============================================================
# P02: 駒の活動性
# ============================================================

@dataclass(frozen=True)
class P02Result:
    own_value: float
    opponent_value: float
    value: float
    own_details: tuple[PieceActivity, ...]
    opponent_details: tuple[PieceActivity, ...]


def piece_activities(
    board: cshogi.Board,
    color: int,
) -> tuple[PieceActivity, ...]:

    result = []

    for piece in iter_pieces(board, color):

        if piece.piece_type == cshogi.KING:
            continue

        targets = movement_targets(
            board,
            piece.square,
        )

        result.append(
            PieceActivity(
                square=piece.square,
                piece_type=piece.piece_type,
                targets=targets,
            )
        )

    return tuple(result)


def p02_activity(
    board: cshogi.Board,
    perspective: int,
) -> P02Result:

    own_details = piece_activities(
        board,
        perspective,
    )

    enemy_details = piece_activities(
        board,
        opponent(perspective),
    )

    own = float(sum(
        item.count for item in own_details
    ))

    enemy = float(sum(
        item.count for item in enemy_details
    ))

    return P02Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
        own_details=own_details,
        opponent_details=enemy_details,
    )


# ============================================================
# P03: 相手玉への接近度
# ============================================================

@dataclass(frozen=True)
class P03Result:
    own_value: float
    opponent_value: float
    value: float
    own_details: tuple[PieceProximity, ...]
    opponent_details: tuple[PieceProximity, ...]


def piece_proximities(
    board: cshogi.Board,
    color: int,
) -> tuple[PieceProximity, ...]:

    enemy_king = king_square(
        board,
        opponent(color),
    )

    result = []

    for piece in iter_pieces(board, color):

        if piece.piece_type == cshogi.KING:
            continue

        distance = chebyshev_distance(
            piece.square,
            enemy_king,
        )

        score = 1.0 / max(1, distance)

        result.append(
            PieceProximity(
                square=piece.square,
                piece_type=piece.piece_type,
                distance=distance,
                score=score,
            )
        )

    return tuple(result)


def p03_proximity(
    board: cshogi.Board,
    perspective: int,
) -> P03Result:

    own_details = piece_proximities(
        board,
        perspective,
    )

    enemy_details = piece_proximities(
        board,
        opponent(perspective),
    )

    own = sum(
        item.score for item in own_details
    )

    enemy = sum(
        item.score for item in enemy_details
    )

    return P03Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
        own_details=own_details,
        opponent_details=enemy_details,
    )


# ============================================================
# P12: 駒の移動制限
# ============================================================

@dataclass(frozen=True)
class P12Result:
    own_value: float
    opponent_value: float
    value: float

    own_total: int
    own_restricted: int

    opponent_total: int
    opponent_restricted: int

    own_details: tuple[PieceRestriction, ...]
    opponent_details: tuple[PieceRestriction, ...]


def piece_restrictions(
    board: cshogi.Board,
    color: int,
    activities: tuple[PieceActivity, ...] | None = None,
) -> tuple[PieceRestriction, ...]:

    enemy_attack_map = build_attack_map(
        board,
        opponent(color),
    )

    enemy_counts = build_attack_counts(
        enemy_attack_map,
    )

    if activities is None:
        activities = piece_activities(
            board,
            color,
        )

    result = []

    for item in activities:

        restricted = frozenset(
            target
            for target in item.targets
            if enemy_counts[target] > 0
        )

        result.append(
            PieceRestriction(
                square=item.square,
                piece_type=item.piece_type,
                targets=item.targets,
                restricted_targets=restricted,
            )
        )

    return tuple(result)


def restriction_rate(
    details: tuple[PieceRestriction, ...],
) -> tuple[float, int, int]:

    total = sum(
        item.total_count for item in details
    )

    restricted = sum(
        item.restricted_count for item in details
    )

    rate = restricted / max(1, total)

    return rate, total, restricted


def p12_restriction(
    board: cshogi.Board,
    perspective: int,
    activity: P02Result | None = None,
) -> P12Result:

    own_details = piece_restrictions(
        board,
        perspective,
        activities=(
            activity.own_details
            if activity is not None
            else None
        ),
    )

    enemy_details = piece_restrictions(
        board,
        opponent(perspective),
        activities=(
            activity.opponent_details
            if activity is not None
            else None
        ),
    )

    own, own_total, own_restricted = (
        restriction_rate(own_details)
    )

    enemy, enemy_total, enemy_restricted = (
        restriction_rate(enemy_details)
    )

    return P12Result(
        own_value=own,
        opponent_value=enemy,
        value=enemy - own,

        own_total=own_total,
        own_restricted=own_restricted,

        opponent_total=enemy_total,
        opponent_restricted=enemy_restricted,

        own_details=own_details,
        opponent_details=enemy_details,
    )
