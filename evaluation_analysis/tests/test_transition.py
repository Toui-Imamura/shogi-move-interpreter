import cshogi
import pytest

from evaluation_analysis.position.transition import (
    build_transition,
)


def test_normal_move():
    board = cshogi.Board()
    before = board.sfen()

    result = build_transition(before, "3g3f")

    assert result.sfen_before == before
    assert result.mover == cshogi.BLACK
    assert result.piece_before == cshogi.PAWN
    assert result.piece_after == cshogi.PAWN
    assert not result.is_capture
    assert not result.is_drop
    assert not result.is_promotion

    board.push_usi("3g3f")

    assert result.sfen_after == board.sfen()


def test_capture_and_promotion():
    board = cshogi.Board()

    board.push_usi("7g7f")
    board.push_usi("3c3d")

    result = build_transition(
        board.sfen(),
        "8h2b+",
    )

    assert result.is_capture
    assert result.is_promotion
    assert result.captured_piece == cshogi.BISHOP
    assert result.piece_before == cshogi.BISHOP
    assert result.piece_after == cshogi.PROM_BISHOP


def test_drop():
    board = cshogi.Board()

    for move in [
        "7g7f",
        "3c3d",
        "8h2b+",
        "3a2b",
    ]:
        board.push_usi(move)

    result = build_transition(
        board.sfen(),
        "B*5e",
    )

    assert result.is_drop
    assert result.from_square is None
    assert result.piece_before is None
    assert result.piece_after == cshogi.BISHOP
    assert not result.is_capture
    assert not result.is_promotion


def test_illegal_move():
    board = cshogi.Board()

    with pytest.raises(ValueError):
        build_transition(
            board.sfen(),
            "3g3e",
        )


def test_restore_boards():
    board = cshogi.Board()

    result = build_transition(
        board.sfen(),
        "3g3f",
    )

    assert (
        result.before_board().sfen()
        == result.sfen_before
    )

    assert (
        result.after_board().sfen()
        == result.sfen_after
    )
