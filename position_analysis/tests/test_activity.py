import cshogi
import pytest

from position_analysis.features.activity import (
    p02_activity,
    p03_proximity,
    p12_restriction,
    restriction_rate,
)


FEATURE_FUNCTIONS = (
    p02_activity,
    p03_proximity,
    p12_restriction,
)


@pytest.mark.parametrize(
    "function",
    FEATURE_FUNCTIONS,
)
def test_initial_symmetry(function):

    board = cshogi.Board()

    result = function(board, cshogi.BLACK)

    assert result.value == pytest.approx(0.0)


@pytest.mark.parametrize(
    "function",
    FEATURE_FUNCTIONS,
)
def test_perspective_symmetry(function):

    board = cshogi.Board()

    board.push_usi("7g7f")

    black = function(board, cshogi.BLACK)
    white = function(board, cshogi.WHITE)

    assert black.value == pytest.approx(
        -white.value
    )


def test_p02_excludes_king():

    board = cshogi.Board()

    result = p02_activity(
        board,
        cshogi.BLACK,
    )

    assert len(result.own_details) == 19

    assert len(result.opponent_details) == 19

    assert all(
        item.piece_type != cshogi.KING
        for item in result.own_details
    )


def test_p02_bishop_activation():

    board = cshogi.Board()

    before = p02_activity(
        board,
        cshogi.BLACK,
    )

    bishop_before = next(
        item for item in before.own_details
        if item.piece_type == cshogi.BISHOP
    )

    board.push_usi("7g7f")

    after = p02_activity(
        board,
        cshogi.BLACK,
    )

    bishop_after = next(
        item for item in after.own_details
        if item.piece_type == cshogi.BISHOP
    )

    assert bishop_after.count > bishop_before.count

    assert after.own_value > before.own_value


def test_p02_detail_sum():

    board = cshogi.Board()

    result = p02_activity(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == sum(
        item.count for item in result.own_details
    )


def test_p03_pawn_advancement():

    board = cshogi.Board()

    # 5七歩は相手玉に対して直線上にある。
    before = p03_proximity(
        board,
        cshogi.BLACK,
    )

    board.push_usi("5g5f")

    after = p03_proximity(
        board,
        cshogi.BLACK,
    )

    assert after.own_value > before.own_value


def test_p03_positive_distance():

    board = cshogi.Board()

    result = p03_proximity(
        board,
        cshogi.BLACK,
    )

    assert all(
        1 <= item.distance <= 8
        for item in result.own_details
    )


def test_p03_detail_sum():

    board = cshogi.Board()

    result = p03_proximity(
        board,
        cshogi.BLACK,
    )

    assert result.own_value == pytest.approx(
        sum(
            item.score
            for item in result.own_details
        )
    )


def test_p12_range():

    board = cshogi.Board()

    board.push_usi("7g7f")

    result = p12_restriction(
        board,
        cshogi.BLACK,
    )

    assert 0 <= result.own_value <= 1
    assert 0 <= result.opponent_value <= 1
    assert -1 <= result.value <= 1


def test_p12_restricted_subset():

    board = cshogi.Board()

    board.push_usi("7g7f")

    result = p12_restriction(
        board,
        cshogi.BLACK,
    )

    for item in result.own_details:

        assert item.restricted_targets <= item.targets

        assert (
            item.restricted_count
            + item.unrestricted_count
            == item.total_count
        )


def test_p12_reuse_p02():

    board = cshogi.Board()

    board.push_usi("7g7f")

    activity = p02_activity(
        board,
        cshogi.BLACK,
    )

    direct = p12_restriction(
        board,
        cshogi.BLACK,
    )

    reused = p12_restriction(
        board,
        cshogi.BLACK,
        activity=activity,
    )

    assert direct == reused


def test_p12_total_matches_p02():

    board = cshogi.Board()

    activity = p02_activity(
        board,
        cshogi.BLACK,
    )

    restriction = p12_restriction(
        board,
        cshogi.BLACK,
        activity=activity,
    )

    assert restriction.own_total == activity.own_value

    assert (
        restriction.opponent_total
        == activity.opponent_value
    )


def test_p12_empty_details():

    assert restriction_rate(()) == (0.0, 0, 0)


@pytest.mark.parametrize(
    "function",
    FEATURE_FUNCTIONS,
)
def test_board_not_modified(function):

    board = cshogi.Board()

    before = board.sfen()

    function(board, cshogi.BLACK)

    assert board.sfen() == before
