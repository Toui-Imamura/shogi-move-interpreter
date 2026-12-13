import cshogi
import pytest

from position_analysis.features.common import (
    attacks_from,
    piece_color,
)

from position_analysis.features.attack import (
    threat_score,
    p05_threat,
)


@pytest.mark.parametrize(
    "value, attacks, defenses, expected",
    [
        (5.0, 0, 0, 0.0),
        (5.0, 1, 0, 5.0),
        (5.0, 1, 1, 2.5),
        (6.0, 1, 2, 2.0),
        (5.0, 2, 0, 5.0),
        (9.0, 3, 2, 3.0),
    ],
)
def test_threat_score(
    value,
    attacks,
    defenses,
    expected,
):

    assert threat_score(
        value,
        attacks,
        defenses,
    ) == pytest.approx(expected)


def test_initial_threat():

    board = cshogi.Board()

    for color in (
        cshogi.BLACK,
        cshogi.WHITE,
    ):

        result = p05_threat(board, color)

        assert result.value == 0.0
        assert result.details == ()


def test_bishop_threat():

    board = cshogi.Board()

    board.push_usi("7g7f")

    result = p05_threat(
        board, cshogi.BLACK
    )

    target = cshogi.SQUARE_NAMES.index("3c")

    assert result.value > 0

    assert any(
        item.target_square == target
        for item in result.details
    )


def test_attack_relations():

    board = cshogi.Board()

    board.push_usi("7g7f")
    board.push_usi("3c3d")

    result = p05_threat(
        board, cshogi.BLACK
    )

    for item in result.details:

        assert item.attack_count > 0

        assert item.target_piece_type != cshogi.KING

        assert piece_color(
            board.piece(item.target_square)
        ) == cshogi.WHITE

        for square in item.attackers:

            assert item.target_square in attacks_from(
                board, square
            )

            assert piece_color(
                board.piece(square)
            ) == cshogi.BLACK

        for square in item.defenders:

            assert item.target_square in attacks_from(
                board, square
            )

            assert piece_color(
                board.piece(square)
            ) == cshogi.WHITE


def test_detail_sum():

    board = cshogi.Board()

    board.push_usi("7g7f")

    result = p05_threat(
        board, cshogi.BLACK
    )

    assert result.value == pytest.approx(
        sum(
            item.score
            for item in result.details
        )
    )


def test_board_not_modified():

    board = cshogi.Board()

    before = board.sfen()

    p05_threat(board, cshogi.BLACK)

    assert board.sfen() == before
