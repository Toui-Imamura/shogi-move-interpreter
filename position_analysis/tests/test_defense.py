import cshogi
import pytest

from position_analysis.features.attack import (
    p05_threat,
)

from position_analysis.features.defense import (
    p08_vulnerability,
)


def test_initial_vulnerability():

    board = cshogi.Board()

    result = p08_vulnerability(
        board, cshogi.BLACK
    )

    assert result.value == 0.0
    assert result.details == ()


def test_attack_vulnerability_independence():

    board = cshogi.Board()

    board.push_usi("7g7f")

    attack = p05_threat(
        board, cshogi.BLACK
    )

    vulnerability = p08_vulnerability(
        board, cshogi.BLACK
    )

    assert attack.value > 0
    assert vulnerability.value == 0


def test_mutual_bishop_attack():

    board = cshogi.Board()

    board.push_usi("7g7f")
    board.push_usi("3c3d")

    attack = p05_threat(
        board, cshogi.BLACK
    )

    vulnerability = p08_vulnerability(
        board, cshogi.BLACK
    )

    assert attack.value > 0
    assert vulnerability.value > 0


@pytest.mark.parametrize(
    "color",
    [cshogi.BLACK, cshogi.WHITE],
)
def test_opponent_threat_equivalence(color):

    board = cshogi.Board()

    board.push_usi("7g7f")
    board.push_usi("3c3d")

    attack = p05_threat(
        board, 1 - color
    )

    vulnerability = p08_vulnerability(
        board, color
    )

    assert attack.value == pytest.approx(
        vulnerability.value
    )

    assert attack.details == vulnerability.details


def test_board_not_modified():

    board = cshogi.Board()

    before = board.sfen()

    p08_vulnerability(
        board, cshogi.BLACK
    )

    assert board.sfen() == before
