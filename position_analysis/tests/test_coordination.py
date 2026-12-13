import cshogi
import pytest

from position_analysis.features.common import (
    attacks_from,
    piece_color,
)

from position_analysis.features.coordination import (
    p04_coordination,
)


def test_initial_symmetry():

    board = cshogi.Board()

    result = p04_coordination(
        board, cshogi.BLACK
    )

    assert result.value == 0.0
    assert result.own_value > 0


def test_perspective_symmetry():

    board = cshogi.Board()
    board.push_usi("7g7f")

    black = p04_coordination(
        board, cshogi.BLACK
    )

    white = p04_coordination(
        board, cshogi.WHITE
    )

    assert black.value == pytest.approx(
        -white.value
    )


def test_support_relations():

    board = cshogi.Board()

    result = p04_coordination(
        board, cshogi.BLACK
    )

    for item in result.own_details:

        assert item.target_square in attacks_from(
            board,
            item.source_square,
        )

        assert piece_color(
            board.piece(item.source_square)
        ) == cshogi.BLACK

        assert piece_color(
            board.piece(item.target_square)
        ) == cshogi.BLACK


def test_excludes_king():

    board = cshogi.Board()

    result = p04_coordination(
        board, cshogi.BLACK
    )

    for item in (
        result.own_details
        + result.opponent_details
    ):

        assert item.source_piece_type != cshogi.KING
        assert item.target_piece_type != cshogi.KING


def test_detail_count():

    board = cshogi.Board()

    result = p04_coordination(
        board, cshogi.BLACK
    )

    assert result.own_value == len(
        result.own_details
    )

    assert result.opponent_value == len(
        result.opponent_details
    )


def test_board_not_modified():

    board = cshogi.Board()

    before = board.sfen()

    p04_coordination(board, cshogi.BLACK)

    assert board.sfen() == before
