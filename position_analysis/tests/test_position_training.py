import numpy as np
import pytest
import torch

from position_analysis.training.mlp import (
    PositionMLP,
)

from position_analysis.training.preprocessing import (
    FeatureStandardizer,
    TargetTransform,
)


@pytest.mark.parametrize(
    "method",
    [
        "raw",
        "linear",
        "clip5000",
        "clip7500",
        "clip10000",
        "asinh",
    ],
)
def test_target_transform(method):

    y = np.array([
        -20000,
        -5000,
        -1000,
        0,
        1000,
        5000,
        20000,
    ], dtype=np.float32)

    transform = TargetTransform.fit(
        y,
        method,
    )

    restored = transform.inverse(
        transform.transform(y)
    )

    expected = y

    if transform.clip is not None:

        expected = np.clip(
            y,
            -transform.clip,
            transform.clip,
        )

    np.testing.assert_allclose(
        restored,
        expected,
        rtol=1e-6,
        atol=1e-4,
    )


def test_feature_standardization():

    X = np.random.default_rng(42).normal(
        size=(100, 12)
    )

    standardizer = FeatureStandardizer.fit(X)

    transformed = standardizer.transform(X)

    np.testing.assert_allclose(
        transformed.mean(axis=0),
        0,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        transformed.std(axis=0),
        1,
        atol=1e-6,
    )


def test_constant_feature():

    X = np.ones((100, 12))

    standardizer = FeatureStandardizer.fit(X)

    transformed = standardizer.transform(X)

    assert np.isfinite(transformed).all()
    assert np.all(transformed == 0)


def test_model_output():

    model = PositionMLP()

    X = torch.randn(32, 12)

    output = model(X)

    assert output.shape == (32,)
    assert torch.isfinite(output).all()


def test_parameter_count():

    model = PositionMLP()

    count = sum(
        p.numel()
        for p in model.parameters()
    )

    assert count == 2945


def test_backward():

    model = PositionMLP()

    X = torch.randn(32, 12)
    y = torch.randn(32)

    loss = torch.nn.functional.mse_loss(
        model(X),
        y,
    )

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


@pytest.mark.parametrize(
    "hidden1,hidden2,expected",
    [
        (16, 8, 353),
        (32, 16, 961),
        (64, 32, 2945),
        (128, 64, 9985),
        (256, 128, 36353),
    ],
)
def test_variable_architecture(
    hidden1,
    hidden2,
    expected,
):

    model = PositionMLP(
        input_dim=12,
        hidden1=hidden1,
        hidden2=hidden2,
        activation="clipped_relu",
    )

    assert sum(
        p.numel()
        for p in model.parameters()
    ) == expected

    X = torch.randn(32, 12)
    y = torch.randn(32)

    output = model(X)

    assert output.shape == (32,)
    assert torch.isfinite(output).all()

    loss = torch.nn.functional.mse_loss(
        output,
        y,
    )

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()
