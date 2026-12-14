import cshogi
import pytest

from evaluation_analysis.evaluators.evaluation_terms import (
    EvaluationTerm,
    PositionEvaluation,
)

from evaluation_analysis.analysis.current_contribution import (
    analyze_current_contribution,
)


@pytest.fixture
def position():
    return PositionEvaluation(
        evaluator="KPPT",
        turn=cshogi.BLACK,
        material=100,
        static_eval=105,
        terms=(
            EvaluationTerm(
                family="KKP",
                identity=(0,),
                indices=(0, 44, 36, 114),
                board_raw=320,
            ),
            EvaluationTerm(
                family="BKPP",
                identity=(0, 1),
                indices=(1, 0, 44, 123, 114),
                board_raw=-64,
            ),
            EvaluationTerm(
                family="WKPP",
                identity=(0, 1),
                indices=(1, 0, 44, 218, 227),
                board_raw=96,
            ),
        ),
    )


def test_black_contribution(position):
    result = analyze_current_contribution(
        position,
        cshogi.BLACK,
    )

    assert result.total_score == 105
    assert result.material_score == 100

    assert result.positive_sum == 10
    assert result.negative_sum == -5


def test_white_contribution(position):
    result = analyze_current_contribution(
        position,
        cshogi.WHITE,
    )

    assert result.total_score == -105
    assert result.material_score == -100


def test_positive_ranking(position):
    result = analyze_current_contribution(
        position,
        cshogi.BLACK,
    )

    items = result.ranked(
        direction="positive"
    )

    assert len(items) == 1
    assert items[0].score == 10


def test_negative_ranking(position):
    result = analyze_current_contribution(
        position,
        cshogi.BLACK,
    )

    items = result.ranked(
        direction="negative"
    )

    assert [c.score for c in items] == [-3, -2]


def test_absolute_ranking(position):
    result = analyze_current_contribution(
        position,
        cshogi.BLACK,
    )

    items = result.ranked()

    assert [c.score for c in items] == [10, -3, -2]


def test_family_filter(position):
    result = analyze_current_contribution(
        position,
        cshogi.BLACK,
    )

    items = result.ranked(
        family="WKPP"
    )

    assert len(items) == 1
    assert items[0].score == -3


def test_limit(position):
    result = analyze_current_contribution(
        position,
        cshogi.BLACK,
    )

    assert len(result.ranked(limit=1)) == 1
    assert result.ranked(limit=0) == []


def test_family_scores(position):
    result = analyze_current_contribution(
        position,
        cshogi.BLACK,
    )

    assert result.family_scores() == {
        "KKP": 10,
        "BKPP": -2,
        "WKPP": -3,
    }


def test_invalid_direction(position):
    result = analyze_current_contribution(
        position,
        cshogi.BLACK,
    )

    with pytest.raises(ValueError):
        result.ranked(direction="invalid")
