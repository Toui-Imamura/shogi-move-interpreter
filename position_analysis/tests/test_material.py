import cshogi
import pytest

from position_analysis.features.material import (
    p01_material,
    board_material,
)

from position_analysis.features.piece_values import (
    PIECE_VALUES,
)


def test_initial_material():

    board = cshogi.Board()

    assert board_material(board, cshogi.BLACK) == 60.0
    assert board_material(board, cshogi.WHITE) == 60.0


def test_initial_p01():

    board = cshogi.Board()

    result = p01_material(board, cshogi.BLACK)

    assert result.own_value == 60.0
    assert result.opponent_value == 60.0
    assert result.value == 0.0


def test_perspective_symmetry():

    board = cshogi.Board()

    board.push_usi("7g7f")
    board.push_usi("3c3d")
    board.push_usi("8h2b+")

    black = p01_material(board, cshogi.BLACK)
    white = p01_material(board, cshogi.WHITE)

    assert black.value == -white.value


def test_capture_and_promotion():

    board = cshogi.Board()

    board.push_usi("7g7f")
    board.push_usi("3c3d")
    board.push_usi("8h2b+")

    result = p01_material(board, cshogi.BLACK)

    # 角が馬になることで +3
    # 相手の角を取ることで +8
    # 持ち駒の価値は含めない

    assert result.own_value == 63.0
    assert result.opponent_value == 52.0
    assert result.value == 11.0


@pytest.mark.parametrize(
    "piece_type",
    [
        cshogi.PROM_PAWN,
        cshogi.PROM_LANCE,
        cshogi.PROM_KNIGHT,
        cshogi.PROM_SILVER,
    ],
)
def test_promoted_minor_value(piece_type):

    assert PIECE_VALUES[piece_type] == PIECE_VALUES[cshogi.GOLD]


def test_king_value():

    assert PIECE_VALUES[cshogi.KING] == 0.0


def test_board_not_modified():

    board = cshogi.Board()

    before = board.sfen()

    p01_material(board, cshogi.BLACK)

    assert board.sfen() == before
