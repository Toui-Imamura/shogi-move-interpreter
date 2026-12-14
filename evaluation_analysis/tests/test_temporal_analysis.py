import pytest

from evaluation_analysis.evaluators.evaluation_terms import (
    EvaluationTerm,
)

from evaluation_analysis.analysis.temporal_analysis import (
    TemporalStep,
    TermTemporalStats,
)


def make_stats():

    scores = (20.0, -10.0, 40.0, 40.0, 60.0, 30.0)

    terms = [
        EvaluationTerm(
            family="KKP",
            identity=(0,),
            indices=(0, 0, i),
            board_raw=int(score * 32),
        )
        for i, score in enumerate(scores)
    ]

    steps = tuple(
        TemporalStep(
            ply=i,
            move_usi="test",
            mover=i % 2,
            is_own_move=(i % 2 == 0),
            before=terms[i - 1],
            after=terms[i],
            before_score=scores[i - 1],
            after_score=scores[i],
        )
        for i in range(1, len(scores))
    )

    return TermTemporalStats(
        key=("KKP", 0),
        family="KKP",
        scores=scores,
        steps=steps,
        epsilon=0.0,
        threshold=20.0,
    )


def test_change_count():
    stats = make_stats()
    assert stats.change_count == 4


def test_change_frequency():
    stats = make_stats()
    assert stats.change_frequency == pytest.approx(0.8)


def test_absolute_change():
    stats = make_stats()
    assert stats.total_abs_change == 130
    assert stats.mean_abs_change == 26


def test_own_change():
    stats = make_stats()
    assert stats.own_signed_change == 70
    assert stats.own_abs_change == 70
    assert stats.own_change_frequency == 1.0


def test_opponent_change():
    stats = make_stats()
    assert stats.opponent_signed_change == -60
    assert stats.opponent_abs_change == 60
    assert stats.opponent_change_frequency == pytest.approx(2 / 3)


def test_mean_score():
    stats = make_stats()
    assert stats.mean_score == 30


def test_net_change():
    stats = make_stats()
    assert stats.net_change == 10


def test_positive_persistence():
    stats = make_stats()
    assert stats.positive_persistence == pytest.approx(4 / 6)


def test_negative_persistence():
    stats = make_stats()
    assert stats.negative_persistence == 0


def test_longest_run():
    stats = make_stats()
    assert stats.longest_positive_run == 4
    assert stats.longest_negative_run == 0


def test_index_change():
    stats = make_stats()
    assert stats.index_change_count == 5
    assert stats.change_count == 4


def test_signed_change_reconstruction():
    stats = make_stats()

    assert (
        stats.own_signed_change
        + stats.opponent_signed_change
        == stats.net_change
    )


def test_absolute_change_reconstruction():
    stats = make_stats()

    assert (
        stats.own_abs_change
        + stats.opponent_abs_change
        == stats.total_abs_change
    )
