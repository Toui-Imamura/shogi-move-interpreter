import cshogi
import pytest

from position_analysis.features.attack import (
    concentration_score,
    p06_concentration,
    is_enemy_camp,
    outpost_score,
    p07_outpost,
)


CONCENTRATION_SFEN = (
    "k8/9/4s4/9/2B6/4R4/9/9/8K b - 1"
)

OUTPOST_SFEN = (
    "k8/9/4S4/9/9/4R4/9/9/8K b - 1"
)


def make_board(sfen):

    board = cshogi.Board()
    board.set_sfen(sfen)

    return board


# ============================================================
# P06
# ============================================================

@pytest.mark.parametrize(
    "value, attacks, defenses, expected",
    [
        (5.0, 0, 0, 0.0),
        (5.0, 1, 0, 0.0),
        (5.0, 2, 0, 5.0),
        (5.0, 3, 0, 10.0),
        (5.0, 2, 1, 2.5),
        (5.0, 3, 1, 5.0),
    ],
)
def test_concentration_score(
    value, attacks, defenses, expected,
):

    assert concentration_score(
        value,
        attacks,
        defenses,
    ) == pytest.approx(expected)


def test_initial_concentration():

    board = cshogi.Board()

    result = p06_concentration(
        board,
        cshogi.BLACK,
    )

    assert result.value == 0.0
    assert result.own_details == ()


def test_single_attack_not_concentration():

    board = cshogi.Board()
    board.push_usi("7g7f")

    result = p06_concentration(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 0.0


def test_concentrated_attack():

    board = make_board(CONCENTRATION_SFEN)

    result = p06_concentration(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == pytest.approx(5.0)
    assert len(result.own_details) == 1

    detail = result.own_details[0]

    assert detail.target.attack_count == 2
    assert detail.target.defense_count == 0
    assert detail.target.target_piece_type == cshogi.SILVER


def test_concentration_symmetry():

    board = make_board(CONCENTRATION_SFEN)

    black = p06_concentration(
        board, cshogi.BLACK
    )

    white = p06_concentration(
        board, cshogi.WHITE
    )

    assert black.value == pytest.approx(
        -white.value
    )


# ============================================================
# P07
# ============================================================

@pytest.mark.parametrize(
    "value, supports, attacks, expected",
    [
        (5.0, 0, 0, 0.0),
        (5.0, 1, 0, 5.0),
        (5.0, 2, 0, 10.0),
        (5.0, 1, 1, 2.5),
        (5.0, 2, 1, 5.0),
        (5.0, 2, 2, 10.0 / 3.0),
    ],
)
def test_outpost_score(
    value, supports, attacks, expected,
):

    assert outpost_score(
        value,
        supports,
        attacks,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "square, color, expected",
    [
        (0, cshogi.BLACK, True),
        (2, cshogi.BLACK, True),
        (3, cshogi.BLACK, False),
        (5, cshogi.WHITE, False),
        (6, cshogi.WHITE, True),
        (8, cshogi.WHITE, True),
    ],
)
def test_enemy_camp(square, color, expected):

    assert is_enemy_camp(
        square,
        color,
    ) == expected


def test_initial_outpost():

    board = cshogi.Board()

    result = p07_outpost(
        board,
        cshogi.BLACK,
    )

    assert result.value == 0.0
    assert result.own_details == ()


def test_supported_outpost():

    board = make_board(OUTPOST_SFEN)

    result = p07_outpost(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == pytest.approx(5.0)
    assert len(result.own_details) == 1

    detail = result.own_details[0]

    assert detail.piece_type == cshogi.SILVER
    assert detail.support_count == 1
    assert detail.attack_count == 0


def test_unsupported_outpost():

    board = make_board(
        "k8/9/4S4/9/9/9/9/9/8K b - 1"
    )

    result = p07_outpost(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 0.0


def test_outpost_outside_enemy_camp():

    board = make_board(
        "k8/9/9/4S4/9/4R4/9/9/8K b - 1"
    )

    result = p07_outpost(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == 0.0


def test_outpost_symmetry():

    board = make_board(OUTPOST_SFEN)

    black = p07_outpost(
        board, cshogi.BLACK
    )

    white = p07_outpost(
        board, cshogi.WHITE
    )

    assert black.value == pytest.approx(
        -white.value
    )


@pytest.mark.parametrize(
    "function",
    [
        p06_concentration,
        p07_outpost,
    ],
)
def test_board_not_modified(function):

    board = cshogi.Board()

    before = board.sfen()

    function(board, cshogi.BLACK)

    assert board.sfen() == before
