from __future__ import annotations

from dataclasses import dataclass

import cshogi

from position_analysis.features.common import (
    iter_pieces,
    attacks_from,
    movement_targets,
    build_attack_counts,
    chebyshev_distance,
)


@dataclass(frozen=True)
class PieceGeometry:
    square: int
    color: int
    piece_type: int

    attacks: frozenset[int]
    movement_targets: frozenset[int]

    supporters: tuple[int, ...]
    attackers: tuple[int, ...]

    own_king_distance: int
    opponent_king_distance: int


@dataclass(frozen=True)
class BoardGeometry:
    sfen: str
    turn: int

    pieces: tuple[PieceGeometry, ...]

    black_effects: tuple[int, ...]
    white_effects: tuple[int, ...]

    black_king: int
    white_king: int

    def piece_map(self) -> dict[int, PieceGeometry]:
        return {
            piece.square: piece
            for piece in self.pieces
        }

    def effects(self, color: int) -> tuple[int, ...]:

        if color == cshogi.BLACK:
            return self.black_effects

        if color == cshogi.WHITE:
            return self.white_effects

        raise ValueError("Invalid color")


def analyze_board_geometry(
    board: cshogi.Board,
) -> BoardGeometry:

    pieces = tuple(iter_pieces(board))

    attack_maps = {
        cshogi.BLACK: {},
        cshogi.WHITE: {},
    }

    for piece in pieces:

        attack_maps[piece.color][piece.square] = (
            attacks_from(board, piece.square)
        )

    kings = {
        cshogi.BLACK: board.king_square(cshogi.BLACK),
        cshogi.WHITE: board.king_square(cshogi.WHITE),
    }

    results = []

    for piece in pieces:

        color = piece.color
        enemy = 1 - color

        supporters = tuple(sorted(
            square
            for square, targets
            in attack_maps[color].items()
            if piece.square in targets
        ))

        attackers = tuple(sorted(
            square
            for square, targets
            in attack_maps[enemy].items()
            if piece.square in targets
        ))

        results.append(
            PieceGeometry(
                square=piece.square,
                color=color,
                piece_type=piece.piece_type,

                attacks=attack_maps[color][piece.square],

                movement_targets=movement_targets(
                    board,
                    piece.square,
                ),

                supporters=supporters,
                attackers=attackers,

                own_king_distance=chebyshev_distance(
                    piece.square,
                    kings[color],
                ),

                opponent_king_distance=chebyshev_distance(
                    piece.square,
                    kings[enemy],
                ),
            )
        )

    return BoardGeometry(
        sfen=board.sfen(),
        turn=board.turn,
        pieces=tuple(results),

        black_effects=build_attack_counts(
            attack_maps[cshogi.BLACK]
        ),

        white_effects=build_attack_counts(
            attack_maps[cshogi.WHITE]
        ),

        black_king=kings[cshogi.BLACK],
        white_king=kings[cshogi.WHITE],
    )
