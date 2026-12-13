"""P04: 駒の連携."""

from __future__ import annotations

from dataclasses import dataclass

import cshogi

from .common import (
    iter_pieces,
    opponent,
    build_attack_map,
)


@dataclass(frozen=True)
class SupportRelation:
    source_square: int
    source_piece_type: int
    target_square: int
    target_piece_type: int


@dataclass(frozen=True)
class P04Result:
    own_value: float
    opponent_value: float
    value: float

    own_details: tuple[SupportRelation, ...]
    opponent_details: tuple[SupportRelation, ...]


def support_relations(
    board: cshogi.Board,
    color: int,
) -> tuple[SupportRelation, ...]:
    """玉を除く味方駒同士の支援関係を取得する."""

    pieces = {
        piece.square: piece
        for piece in iter_pieces(board, color)
        if piece.piece_type != cshogi.KING
    }

    attack_map = build_attack_map(
        board,
        color,
    )

    relations = []

    for source_square, source in pieces.items():

        targets = attack_map[source_square]

        for target_square in sorted(targets):

            if target_square not in pieces:
                continue

            if target_square == source_square:
                continue

            target = pieces[target_square]

            relations.append(
                SupportRelation(
                    source_square=source_square,
                    source_piece_type=source.piece_type,
                    target_square=target_square,
                    target_piece_type=target.piece_type,
                )
            )

    return tuple(relations)


def p04_coordination(
    board: cshogi.Board,
    perspective: int,
) -> P04Result:

    own_details = support_relations(
        board,
        perspective,
    )

    enemy_details = support_relations(
        board,
        opponent(perspective),
    )

    own = float(len(own_details))
    enemy = float(len(enemy_details))

    return P04Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
        own_details=own_details,
        opponent_details=enemy_details,
    )
