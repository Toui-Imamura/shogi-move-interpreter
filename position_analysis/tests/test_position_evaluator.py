import cshogi
import numpy as np
import pytest
import torch

from position_analysis.features.constants import (
    FEATURE_NAMES,
)

from position_analysis.training.mlp import (
    PositionMLP,
)

from position_analysis.inference.evaluator import (
    PositionEvaluator,
)


@pytest.fixture
def evaluator(tmp_path):

    torch.manual_seed(42)

    model = PositionMLP(
        input_dim=12,
        hidden1=64,
        hidden2=32,
    )

    path = tmp_path / "model.pt"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_names": list(FEATURE_NAMES),
            "feature_mean": [0.5] * 12,
            "feature_std": [2.0] * 12,
            "target_transform": {
                "method": "clip7500",
                "scale": 3000.0,
                "clip": 7500.0,
            },
            "architecture": [12, 64, 32, 1],
            "activation": "clipped_relu",
            "best_epoch": 1,
            "perspective": "side_to_move",
        },
        path,
    )

    return PositionEvaluator(path)


def test_predict(evaluator):

    X = np.arange(12, dtype=np.float32)

    result = evaluator.predict(X)

    assert np.isfinite(result)


def test_manual_prediction(evaluator):

    X = np.arange(12, dtype=np.float32)

    Z = (X - 0.5) / 2.0

    with torch.inference_mode():

        expected = (
            evaluator.model(
                torch.tensor(Z[None, :])
            ).item()
            * 3000.0
        )

    assert evaluator.predict(X) == pytest.approx(
        expected,
        abs=1e-4,
    )


def test_batch_prediction(evaluator):

    X = np.arange(
        36,
        dtype=np.float32,
    ).reshape(3, 12)

    batch = evaluator.predict_batch(X)

    single = [
        evaluator.predict(row)
        for row in X
    ]

    np.testing.assert_allclose(
        batch,
        single,
        rtol=1e-5,
        atol=1e-3,
    )


def test_invalid_shape(evaluator):

    with pytest.raises(ValueError):
        evaluator.predict([0.0] * 11)


def test_invalid_values(evaluator):

    with pytest.raises(ValueError):
        evaluator.predict([float("nan")] * 12)


def test_board_perspective(evaluator):

    board = cshogi.Board()

    black = evaluator.evaluate_board(
        board,
        cshogi.BLACK,
    )

    white = evaluator.evaluate_board(
        board,
        cshogi.WHITE,
    )

    assert black == pytest.approx(-white)
