import cshogi
import pytest

from evaluation_analysis.evaluators.evaluation_terms import (
    EvaluationTerm,
    PositionEvaluation,
)

from evaluation_analysis.analysis.immediate_change import (
    analyze_immediate_change,
)

from evaluation_analysis.analysis.current_contribution import (
    analyze_current_contribution,
)

from evaluation_analysis.search.variation_evaluation import (
    EvaluatedPosition,
    EvaluatedVariation,
)

from evaluation_analysis.analysis.temporal_analysis import (
    analyze_temporal,
)

from evaluation_analysis.analysis.variation_aggregation import (
    aggregate_variations,
)

from evaluation_analysis.analysis.importance_selection import (
    select_important_terms,
)


def make_position(scores, turn):

    terms = tuple(
        EvaluationTerm(
            family="SQUARE",
            identity=(i,),
            indices=(i,),
            board_raw=int(score * 32),
        )
        for i, score in enumerate(scores)
    )

    sign = 1 if turn == cshogi.BLACK else -1

    return PositionEvaluation(
        evaluator="KKPEE9",
        turn=turn,
        material=0,
        static_eval=sign * int(sum(scores)),
        terms=terms,
    )


@pytest.fixture
def analyses():

    s0 = make_position(
        [0, 0, 50, -50, 0, 0],
        cshogi.BLACK,
    )

    s1 = make_position(
        [100, -100, 50, -50, 0, 0],
        cshogi.WHITE,
    )

    s2 = make_position(
        [80, -80, 50, -50, 40, 0],
        cshogi.BLACK,
    )

    s3 = make_position(
        [60, -60, 50, -50, -40, 0],
        cshogi.WHITE,
    )

    perspective = cshogi.BLACK

    immediate = analyze_immediate_change(
        s0,
        s1,
        perspective,
    )

    current = analyze_current_contribution(
        s1,
        perspective,
    )

    variation = EvaluatedVariation(
        evaluator="KKPEE9",
        perspective=perspective,
        moves=("3c3d", "2g2f"),
        visits=100,
        search_value=0.0,
        positions=(
            EvaluatedPosition(
                ply=0,
                sfen="",
                move_usi="7g7f",
                mover=cshogi.BLACK,
                evaluation=s1,
            ),
            EvaluatedPosition(
                ply=1,
                sfen="",
                move_usi="3c3d",
                mover=cshogi.WHITE,
                evaluation=s2,
            ),
            EvaluatedPosition(
                ply=2,
                sfen="",
                move_usi="2g2f",
                mover=cshogi.BLACK,
                evaluation=s3,
            ),
        ),
    )

    future = aggregate_variations([
        analyze_temporal(
            variation,
            threshold=20,
        )
    ])

    return immediate, current, future


def test_positive_immediate(analyses):

    result = select_important_terms(
        *analyses,
        top_k=1,
    )

    terms = result.by_ranking("R01")

    assert len(terms) == 1
    assert terms[0].key == ("SQUARE", 0)
    assert terms[0].immediate_delta == 100


def test_negative_immediate(analyses):

    result = select_important_terms(
        *analyses,
        top_k=1,
    )

    term = result.by_ranking("R02")[0]

    assert term.key == ("SQUARE", 1)
    assert term.immediate_delta == -100


def test_current_contribution(analyses):

    result = select_important_terms(
        *analyses,
        top_k=1,
    )

    assert (
        result.by_ranking("R03")[0].current_score
        == 100
    )

    assert (
        result.by_ranking("R04")[0].current_score
        == -100
    )


def test_future_change(analyses):

    result = select_important_terms(
        *analyses,
        top_k=1,
    )

    term = result.by_ranking("R06")[0]

    assert term.key == ("SQUARE", 4)
    assert term.future.mean_abs_change == 60


def test_persistence(analyses):

    result = select_important_terms(
        *analyses,
        top_k=1,
    )

    positive = result.by_ranking("R09")[0]
    negative = result.by_ranking("R10")[0]

    assert positive.future.positive_persistence == 1
    assert negative.future.negative_persistence == 1

    assert positive.key == ("SQUARE", 0)
    assert negative.key == ("SQUARE", 1)


def test_strength(analyses):

    result = select_important_terms(
        *analyses,
        top_k=1,
    )

    assert (
        result.by_ranking("R11")[0]
        .future.positive_strength
        == 80
    )

    assert (
        result.by_ranking("R12")[0]
        .future.negative_strength
        == 80
    )


def test_duplicate_merge(analyses):

    result = select_important_terms(
        *analyses,
        top_k=5,
    )

    keys = [
        term.key
        for term in result.selected
    ]

    assert len(keys) == len(set(keys))

    term = next(
        t for t in result.selected
        if t.key == ("SQUARE", 0)
    )

    ranking_ids = {
        r.ranking_id
        for r in term.reasons
    }

    assert {"R01", "R03", "R11"} <= ranking_ids


def test_zero_exclusion(analyses):

    result = select_important_terms(
        *analyses,
        top_k=100,
    )

    assert ("SQUARE", 5) not in {
        t.key for t in result.selected
    }


def test_unchanged_current_term(analyses):

    result = select_important_terms(
        *analyses,
        top_k=5,
    )

    term = next(
        t for t in result.selected
        if t.key == ("SQUARE", 2)
    )

    assert term.immediate is None
    assert term.immediate_delta == 0
    assert term.current_score == 50


def test_invalid_top_k(analyses):

    with pytest.raises(ValueError):
        select_important_terms(
            *analyses,
            top_k=0,
        )
