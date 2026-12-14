from __future__ import annotations

from dataclasses import dataclass

import cshogi


@dataclass(frozen=True)
class PositionTransition:
    sfen_before: str
    sfen_after: str

    move_usi: str
    mover: int

    from_square: int | None
    to_square: int

    piece_before: int | None
    piece_after: int
    captured_piece: int

    is_drop: bool
    is_promotion: bool

    @property
    def is_capture(self) -> bool:
        return self.captured_piece != 0

    def before_board(self) -> cshogi.Board:
        board = cshogi.Board()
        board.set_sfen(self.sfen_before)
        return board

    def after_board(self) -> cshogi.Board:
        board = cshogi.Board()
        board.set_sfen(self.sfen_after)
        return board


def build_transition(
    sfen_before: str,
    move_usi: str,
) -> PositionTransition:

    board = cshogi.Board()
    board.set_sfen(sfen_before)

    sfen_before = board.sfen()
    mover = board.turn

    move = board.move_from_usi(move_usi)

    if not board.is_legal(move):
        raise ValueError(
            f"Illegal move: {move_usi}"
        )

    is_drop = bool(cshogi.move_is_drop(move))
    is_promotion = bool(
        cshogi.move_is_promotion(move)
    )

    to_square = cshogi.move_to(move)

    from_square = (
        None if is_drop
        else cshogi.move_from(move)
    )

    piece_before = (
        None if is_drop
        else board.piece_type(from_square)
    )

    captured_piece = board.piece_type(to_square)

    board.push(move)

    piece_after = board.piece_type(to_square)

    return PositionTransition(
        sfen_before=sfen_before,
        sfen_after=board.sfen(),
        move_usi=move_usi,
        mover=mover,
        from_square=from_square,
        to_square=to_square,
        piece_before=piece_before,
        piece_after=piece_after,
        captured_piece=captured_piece,
        is_drop=is_drop,
        is_promotion=is_promotion,
    )
