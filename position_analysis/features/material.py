"""P01: 盤上の駒価値差."""

from __future__ import annotations

from dataclasses import dataclass

import cshogi

from .common import iter_pieces, opponent


@dataclass(frozen=True)
class P01Result:
    own_value: float
    opponent_value: float
    value: float


def board_material(
    board: cshogi.Board,
    color: int,
) -> float:
    """指定した側の盤上の駒価値の合計."""

    return float(
        sum(
            piece.value
            for piece in iter_pieces(board, color)
        )
    )


def p01_material(
    board: cshogi.Board,
    perspective: int,
) -> P01Result:
    """指定した視点から盤上の駒価値差を計算する."""

    own = board_material(board, perspective)

    enemy = board_material(
        board,
        opponent(perspective),
    )

    return P01Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
    )
