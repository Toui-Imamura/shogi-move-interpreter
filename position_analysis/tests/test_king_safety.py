import cshogi
import pytest

from position_analysis.features.king_safety import (
    DEFENSE_WEIGHTS,
    king_distance,
    king_pressure_weight,
    p09_king_defense,
    p10_king_pressure,
)


def make_board(sfen):

    board = cshogi.Board()
    board.set_sfen(sfen)

    return board


@pytest.mark.parametrize(
    "function",
    [
        p09_king_defense,
        p10_king_pressure,
    ],
)
def test_initial_symmetry(function):

    board = cshogi.Board()

    result = function(
        board, cshogi.BLACK
    )

    assert result.value == pytest.approx(0.0)


def test_king_distance():

    assert king_distance(40, 40) == 0
    assert king_distance(40, 41) == 1
    assert king_distance(40, 50) == 1
    assert king_distance(40, 60) == 2


@pytest.mark.parametrize(
    "piece_type",
    [
        cshogi.PROM_PAWN,
        cshogi.PROM_LANCE,
        cshogi.PROM_KNIGHT,
        cshogi.PROM_SILVER,
    ],
)
def test_promoted_minor_defense(piece_type):

    assert DEFENSE_WEIGHTS[piece_type] == (
        DEFENSE_WEIGHTS[cshogi.GOLD]
    )


def test_adjacent_defenders():

    board = make_board(
        "k8/9/9/9/9/9/9/9/3GKS3 b - 1"
    )

    result = p09_king_defense(
        board, cshogi.BLACK
    )

    assert result.own_value == pytest.approx(4.0)
    assert len(result.own_details) == 2

    assert all(
        item.distance == 1
        for item in result.own_details
    )


def test_distance_two_defender():

    board = make_board(
        "k8/9/9/9/9/9/4G4/9/4K4 b - 1"
    )

    result = p09_king_defense(
        board, cshogi.BLACK
    )

    assert result.own_value == pytest.approx(1.0)


def test_distant_defender():

    board = make_board(
        "k8/9/9/9/9/4G4/9/9/4K4 b - 1"
    )

    result = p09_king_defense(
        board, cshogi.BLACK
    )

    assert result.own_value == 0.0


@pytest.mark.parametrize(
    "distance, expected",
    [
        (0, 2.0),
        (1, 1.0),
        (2, 0.5),
        (3, 0.0),
        (4, 0.0),
    ],
)
def test_pressure_weight(distance, expected):

    assert king_pressure_weight(
        distance
    ) == expected


def test_rook_pressure():

    board = make_board(
        "4k4/9/9/9/3R5/9/9/9/4K4 b - 1"
    )

    result = p10_king_pressure(
        board, cshogi.BLACK
    )

    assert result.own_value == pytest.approx(2.5)

    assert len(result.own_details) == 3


def test_pressure_on_empty_squares():

    board = make_board(
        "4k4/9/9/9/3R5/9/9/9/4K4 b - 1"
    )

    result = p10_king_pressure(
        board, cshogi.BLACK
    )

    assert result.own_details

    for item in result.own_details:
        assert board.piece(item.square) == cshogi.NONE


@pytest.mark.parametrize(
    "function",
    [
        p09_king_defense,
        p10_king_pressure,
    ],
)
def test_perspective_symmetry(function):

    board = make_board(
        "4k4/9/9/9/3R5/9/9/9/3GK4 b - 1"
    )

    black = function(board, cshogi.BLACK)
    white = function(board, cshogi.WHITE)

    assert black.value == pytest.approx(
        -white.value
    )


@pytest.mark.parametrize(
    "function",
    [
        p09_king_defense,
        p10_king_pressure,
    ],
)
def test_detail_sum(function):

    board = cshogi.Board()

    result = function(board, cshogi.BLACK)

    assert result.own_value == pytest.approx(
        sum(item.score for item in result.own_details)
    )

    assert result.opponent_value == pytest.approx(
        sum(
            item.score
            for item in result.opponent_details
        )
    )


@pytest.mark.parametrize(
    "function",
    [
        p09_king_defense,
        p10_king_pressure,
    ],
)
def test_board_not_modified(function):

    board = cshogi.Board()

    before = board.sfen()

    function(board, cshogi.BLACK)

    assert board.sfen() == before
