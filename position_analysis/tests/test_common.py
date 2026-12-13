import cshogi
import pytest

from position_analysis.features.common import (
    iter_pieces,
    piece_color,
    square_to_coords,
    coords_to_square,
    attacks_from,
    movement_targets,
    build_attack_map,
    build_attack_counts,
    king_square,
    chebyshev_distance,
)


@pytest.mark.parametrize("square", range(81))
def test_coordinate_conversion(square):

    file, rank = square_to_coords(square)

    assert coords_to_square(file, rank) == square


def test_initial_pieces():

    board = cshogi.Board()

    assert len(list(iter_pieces(board))) == 40

    assert len(
        list(iter_pieces(board, cshogi.BLACK))
    ) == 20

    assert len(
        list(iter_pieces(board, cshogi.WHITE))
    ) == 20


def test_piece_color():

    assert piece_color(cshogi.BPAWN) == cshogi.BLACK
    assert piece_color(cshogi.WPAWN) == cshogi.WHITE


def test_black_pawn_attack():

    board = cshogi.Board()

    assert attacks_from(board, 6) == {5}


def test_white_pawn_attack():

    board = cshogi.Board()

    assert attacks_from(board, 2) == {3}


def test_rook_blocked_by_friendly_piece():

    board = cshogi.Board()

    attacks = attacks_from(board, 16)

    # 2七の味方歩には利きがある
    assert 15 in attacks

    # 歩より先には利きが届かない
    assert 14 not in attacks


def test_friendly_piece_not_movement_target():

    board = cshogi.Board()

    targets = movement_targets(board, 16)

    assert 15 not in targets


def test_empty_square():

    board = cshogi.Board()

    assert attacks_from(board, 4) == set()
    assert movement_targets(board, 4) == set()


def test_king_positions():

    board = cshogi.Board()

    assert king_square(board, cshogi.BLACK) == 44
    assert king_square(board, cshogi.WHITE) == 36


def test_distance():

    assert chebyshev_distance(0, 80) == 8
    assert chebyshev_distance(40, 40) == 0


def test_attack_map():

    board = cshogi.Board()

    attack_map = build_attack_map(
        board,
        cshogi.BLACK,
    )

    assert len(attack_map) == 20


def test_attack_counts():

    board = cshogi.Board()

    attack_map = build_attack_map(
        board,
        cshogi.BLACK,
    )

    counts = build_attack_counts(attack_map)

    assert len(counts) == 81

    assert sum(counts) == sum(
        len(targets)
        for targets in attack_map.values()
    )


def test_board_not_modified():

    board = cshogi.Board()
    before = board.sfen()

    build_attack_map(board, cshogi.BLACK)
    build_attack_map(board, cshogi.WHITE)

    assert board.sfen() == before
