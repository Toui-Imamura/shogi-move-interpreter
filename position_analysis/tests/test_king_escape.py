import cshogi
import pytest

from position_analysis.features.king_safety import (
    king_legal_targets,
    p11_king_escape,
)


def make_board(sfen):

    board = cshogi.Board()
    board.set_sfen(sfen)

    return board


def square(name):

    return cshogi.SQUARE_NAMES.index(name)


def test_initial_escape():

    board = cshogi.Board()

    result = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 3.0
    assert result.opponent_value == 3.0
    assert result.value == 0.0


def test_initial_black_targets():

    board = cshogi.Board()

    targets = king_legal_targets(
        board,
        cshogi.BLACK,
    )

    assert set(targets) == {
        square("4h"),
        square("5h"),
        square("6h"),
    }


def test_initial_white_targets():

    board = cshogi.Board()

    targets = king_legal_targets(
        board,
        cshogi.WHITE,
    )

    assert set(targets) == {
        square("4b"),
        square("5b"),
        square("6b"),
    }


def test_center_king():

    board = make_board(
        "k8/9/9/9/4K4/9/9/9/9 b - 1"
    )

    result = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 8.0
    assert result.opponent_value == 3.0
    assert result.value == 5.0


def test_rook_check():

    board = make_board(
        "k3r4/9/9/9/4K4/9/9/9/9 b - 1"
    )

    result = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 6.0

    assert square("5d") not in (
        result.own_safe_squares
    )

    assert square("5f") not in (
        result.own_safe_squares
    )


def test_friendly_piece_blocks_escape():

    board = make_board(
        "k8/9/9/9/3GK4/9/9/9/9 b - 1"
    )

    result = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 7.0

    assert square("6e") not in (
        result.own_safe_squares
    )


def test_capture_undefended_piece():

    board = make_board(
        "k8/9/9/4p4/4K4/9/9/9/9 b - 1"
    )

    result = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 8.0

    assert square("5d") in (
        result.own_safe_squares
    )


def test_capture_defended_piece():

    board = make_board(
        "k3r4/9/9/4p4/4K4/9/9/9/9 b - 1"
    )

    result = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 7.0

    assert square("5d") not in (
        result.own_safe_squares
    )


def test_enemy_king_restricts_escape():

    board = make_board(
        "9/9/4k4/9/4K4/9/9/9/9 b - 1"
    )

    result = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 5.0


def test_perspective_symmetry():

    board = make_board(
        "k8/9/9/9/4K4/9/9/9/9 b - 1"
    )

    black = p11_king_escape(
        board, cshogi.BLACK
    )

    white = p11_king_escape(
        board, cshogi.WHITE
    )

    assert black.value == -white.value

    assert black.own_value == (
        white.opponent_value
    )


def test_range():

    board = cshogi.Board()

    result = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert 0 <= result.own_value <= 8
    assert 0 <= result.opponent_value <= 8
    assert -8 <= result.value <= 8


def test_board_not_modified():

    board = cshogi.Board()

    before_sfen = board.sfen()
    before_pieces = list(board.pieces)
    before_turn = board.turn

    p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert board.sfen() == before_sfen
    assert list(board.pieces) == before_pieces
    assert board.turn == before_turn


def test_matches_cshogi_legal_moves():

    board = cshogi.Board()

    for usi in ("7g7f", "3c3d", "2g2f"):

        board.push_usi(usi)

        king = board.king_square(board.turn)

        expected = {
            cshogi.move_to(move)
            for move in board.legal_moves
            if not cshogi.move_is_drop(move)
            and cshogi.move_from(move) == king
        }

        actual = king_legal_targets(
            board,
            board.turn,
        )

        assert set(actual) == expected


def test_invalid_color():

    board = cshogi.Board()

    with pytest.raises(ValueError):

        king_legal_targets(board, 2)


def test_non_turn_king_in_checked_position():

    board = make_board(
        "k3r4/9/9/9/4K4/9/9/9/9 b - 1"
    )

    assert board.is_check()

    targets = king_legal_targets(
        board,
        cshogi.WHITE,
    )

    assert set(targets) == {
        square("8a"),
        square("8b"),
        square("9b"),
    }


def test_non_turn_king_cannot_capture_defended_piece():

    board = make_board(
        "k3r4/P8/9/9/4K4/9/9/9/R8 b - 1"
    )

    assert board.is_check()

    targets = king_legal_targets(
        board,
        cshogi.WHITE,
    )

    assert square("9b") not in targets


def test_checked_position_perspective_symmetry():

    board = make_board(
        "k3r4/9/9/9/4K4/9/9/9/9 b - 1"
    )

    black = p11_king_escape(
        board,
        cshogi.BLACK,
    )

    white = p11_king_escape(
        board,
        cshogi.WHITE,
    )

    assert black.value == -white.value

    assert (
        black.own_safe_squares
        == white.opponent_safe_squares
    )


def test_checked_position_not_modified():

    board = make_board(
        "k3r4/9/9/9/4K4/9/9/9/9 b - 1"
    )

    before = board.sfen()

    p11_king_escape(
        board,
        cshogi.BLACK,
    )

    assert board.sfen() == before
