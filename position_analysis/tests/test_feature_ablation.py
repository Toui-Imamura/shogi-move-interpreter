from types import SimpleNamespace

import numpy as np
import pytest

from position_analysis.inference.feature_ablation import (
    FeatureAblation,
)


class LinearTestEvaluator:

    def __init__(self):

        self.weights = np.arange(
            1, 13,
            dtype=np.float64,
        )

        self.standardizer = SimpleNamespace(
            mean=np.full(12, 2.0),
        )

    def predict_batch(self, X):

        return X @ self.weights + 10.0


def test_zero_baseline():

    evaluator = LinearTestEvaluator()
    analyzer = FeatureAblation(evaluator)

    X = np.arange(
        1, 13,
        dtype=np.float32,
    )

    result = analyzer.analyze(X)

    expected = X * evaluator.weights

    actual = [
        item.contribution
        for item in result.contributions
    ]

    np.testing.assert_allclose(
        actual,
        expected,
    )


def test_mean_baseline():

    evaluator = LinearTestEvaluator()
    analyzer = FeatureAblation(evaluator)

    X = np.arange(
        1, 13,
        dtype=np.float32,
    )

    result = analyzer.analyze(
        X,
        baseline="mean",
    )

    expected = (
        (X - 2.0)
        * evaluator.weights
    )

    actual = [
        item.contribution
        for item in result.contributions
    ]

    np.testing.assert_allclose(
        actual,
        expected,
    )


def test_zero_feature_contribution():

    analyzer = FeatureAblation(
        LinearTestEvaluator()
    )

    result = analyzer.analyze(
        np.zeros(12)
    )

    assert all(
        item.contribution == 0
        for item in result.contributions
    )


def test_ranking():

    analyzer = FeatureAblation(
        LinearTestEvaluator()
    )

    result = analyzer.analyze(
        np.ones(12)
    )

    assert result.ranked()[0].feature_id == "P12"


def test_invalid_baseline():

    analyzer = FeatureAblation(
        LinearTestEvaluator()
    )

    with pytest.raises(ValueError):

        analyzer.analyze(
            np.ones(12),
            baseline="unknown",
        )


def test_input_not_modified():

    analyzer = FeatureAblation(
        LinearTestEvaluator()
    )

    X = np.arange(12, dtype=np.float32)
    before = X.copy()

    analyzer.analyze(X)

    np.testing.assert_array_equal(
        X,
        before,
    )
