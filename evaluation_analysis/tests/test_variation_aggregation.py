import pytest

from evaluation_analysis.evaluators.evaluation_terms import (
    EvaluationTerm,
)

from evaluation_analysis.analysis.temporal_analysis import (
    TemporalStep,
    TermTemporalStats,
    TemporalAnalysisResult,
)

from evaluation_analysis.analysis.variation_aggregation import (
    aggregate_variations,
)


def make_analysis(
    scores,
    visits,
    first_move,
    perspective=0,
):

    moves = (first_move, "2g2f")

    terms = tuple(
        EvaluationTerm(
            family="KKP",
            identity=(0,),
            indices=(0, 0, i),
            board_raw=int(score * 32),
        )
        for i, score in enumerate(scores)
    )

    steps = tuple(
        TemporalStep(
            ply=i,
            move_usi=moves[i - 1],
            mover=1 if i == 1 else 0,
            is_own_move=(i == 2),
            before=terms[i - 1],
            after=terms[i],
            before_score=scores[i - 1],
            after_score=scores[i],
        )
        for i in range(1, len(scores))
    )

    stats = TermTemporalStats(
        key=("KKP", 0),
        family="KKP",
        scores=tuple(scores),
        steps=steps,
        epsilon=0.0,
        threshold=20.0,
    )

    return TemporalAnalysisResult(
        evaluator="KPPT",
        perspective=perspective,
        moves=moves,
        visits=visits,
        search_value=0.0,
        terms=(stats,),
        material_scores=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def analyses():

    return [
        make_analysis(
            (30.0, 10.0, 50.0),
            75,
            "3c3d",
        ),
        make_analysis(
            (30.0, 30.0, 30.0),
            25,
            "8c8d",
        ),
    ]


def test_weights(analyses):
    result = aggregate_variations(analyses)
    assert result.weights == (0.75, 0.25)
    assert result.total_visits == 100


def test_change_frequency(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert term.change_frequency == pytest.approx(0.75)


def test_mean_abs_change(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert term.mean_abs_change == pytest.approx(22.5)


def test_change_coverage(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert term.change_coverage == 0.5
    assert term.weighted_change_coverage == 0.75


def test_mean_score(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert term.mean_score == pytest.approx(30.0)


def test_persistence(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert term.positive_persistence == pytest.approx(0.75)
    assert term.negative_persistence == 0.0


def test_positive_strength(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert term.positive_strength == pytest.approx(27.5)


def test_own_change(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert term.own_signed_change == 30.0
    assert term.own_mean_abs_change == 30.0


def test_opponent_change(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert term.opponent_signed_change == -15.0
    assert term.opponent_mean_abs_change == 15.0


def test_total_delta(analyses):
    result = aggregate_variations(analyses)
    assert result.total_delta == pytest.approx(15.0)


def test_evidence(analyses):
    term = aggregate_variations(analyses).terms[0]
    assert len(term.evidence) == 2
    assert term.evidence[0].visits == 75
    assert term.evidence[0].moves[0] == "3c3d"


def test_empty():
    with pytest.raises(ValueError):
        aggregate_variations([])


def test_duplicate_branch(analyses):
    with pytest.raises(ValueError):
        aggregate_variations(
            [analyses[0], analyses[0]]
        )


def test_different_initial_score(analyses):

    different = make_analysis(
        (40.0, 30.0, 30.0),
        25,
        "8c8d",
    )

    with pytest.raises(ValueError):
        aggregate_variations(
            [analyses[0], different]
        )


def test_ranking(analyses):
    result = aggregate_variations(analyses)
    assert len(result.ranked(limit=1)) == 1

    with pytest.raises(ValueError):
        result.ranked(metric="invalid")
