import cshogi
import pytest

from mcts.search import MCTSVariation

from evaluation_analysis.position.transition import (
    build_transition,
)

from evaluation_analysis.search.variation_geometry import (
    analyze_variation_geometry,
)


def sq(name):
    return cshogi.SQUARE_NAMES.index(name)


def make_variation(
    transition,
    moves,
    visits=75,
):

    board = transition.after_board()

    encoded = []

    for usi in moves:

        move = board.move_from_usi(usi)

        assert board.is_legal(move)

        encoded.append(move)

        board.push(move)

    return MCTSVariation(
        moves=encoded,
        visits=visits,
        value=0.0,
    )


@pytest.fixture
def sample():

    transition = build_transition(
        cshogi.Board().sfen(),
        "7g7f",
    )

    variations = [
        make_variation(
            transition,
            ("3c3d", "2g2f", "8c8d"),
            visits=75,
        ),
        make_variation(
            transition,
            ("8c8d", "2g2f", "3c3d"),
            visits=25,
        ),
    ]

    return transition, variations


def test_variation_count(sample):

    transition, variations = sample

    results = analyze_variation_geometry(
        transition,
        variations,
    )

    assert len(results) == 2
    assert results[0].length == 3
    assert results[1].length == 3


def test_visits_preserved(sample):

    transition, variations = sample

    results = analyze_variation_geometry(
        transition,
        variations,
    )

    assert results[0].visits == 75
    assert results[1].visits == 25


def test_move_order(sample):

    transition, variations = sample

    result = analyze_variation_geometry(
        transition,
        variations,
    )[0]

    assert result.moves == (
        "3c3d",
        "2g2f",
        "8c8d",
    )

    assert tuple(
        step.move_usi
        for step in result.steps
    ) == result.moves


def test_perspective(sample):

    transition, variations = sample

    result = analyze_variation_geometry(
        transition,
        variations,
    )[0]

    assert result.perspective == cshogi.BLACK

    assert [
        step.is_own_move
        for step in result.steps
    ] == [False, True, False]

    assert len(result.own_steps) == 1
    assert len(result.opponent_steps) == 2


def test_position_continuity(sample):

    transition, variations = sample

    results = analyze_variation_geometry(
        transition,
        variations,
    )

    for result in results:

        expected = transition.sfen_after

        for step in result.steps:

            current = step.geometry.transition

            assert current.sfen_before == expected

            expected = current.sfen_after


def test_opponent_bishop_opening(sample):

    transition, variations = sample

    result = analyze_variation_geometry(
        transition,
        variations,
    )[0]

    first = result.steps[0]

    bishop = next(
        change
        for change in first.geometry.other_piece_changes
        if change.before.square == sq("2b")
    )

    assert set(bishop.added_attacks) == {
        sq("4d"),
        sq("5e"),
        sq("6f"),
        sq("7g"),
        sq("8h"),
    }


def test_unvisited_variation(sample):

    transition, variations = sample

    variation = MCTSVariation(
        moves=variations[0].moves,
        visits=0,
        value=0.0,
    )

    with pytest.raises(ValueError):
        analyze_variation_geometry(
            transition,
            [variation],
        )


def test_empty_variation(sample):

    transition, _ = sample

    variation = MCTSVariation(
        moves=[],
        visits=1,
        value=0.0,
    )

    with pytest.raises(ValueError):
        analyze_variation_geometry(
            transition,
            [variation],
        )
