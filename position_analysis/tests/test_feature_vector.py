import math

import cshogi
import pytest

from position_analysis.features.constants import (
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from position_analysis.features.feature_vector import (
    compute_position_features,
    position_to_vector,
)

from position_analysis.features.material import (
    p01_material,
)

from position_analysis.features.attack import (
    p05_threat,
)

from position_analysis.features.defense import (
    p08_vulnerability,
)


def test_feature_count():

    board = cshogi.Board()

    result = compute_position_features(
        board, cshogi.BLACK
    )

    assert FEATURE_COUNT == 12
    assert len(result.vector) == 12
    assert len(result.results) == 12


def test_feature_order():

    board = cshogi.Board()

    result = compute_position_features(
        board, cshogi.BLACK
    )

    assert result.feature_names == tuple(
        FEATURE_NAMES
    )

    assert tuple(result.as_dict()) == tuple(
        FEATURE_NAMES
    )


def test_initial_position():

    board = cshogi.Board()

    result = compute_position_features(
        board, cshogi.BLACK
    )

    assert result.vector == pytest.approx(
        [0.0] * 12
    )


def test_values_match_results():

    board = cshogi.Board()
    board.push_usi("7g7f")

    result = compute_position_features(
        board, cshogi.BLACK
    )

    for name in FEATURE_NAMES:

        assert result.get_value(name) == (
            result.get_result(name).value
        )


def test_material_matches():

    board = cshogi.Board()

    for move in (
        "7g7f",
        "3c3d",
        "8h2b+",
    ):
        board.push_usi(move)

    result = compute_position_features(
        board, cshogi.BLACK
    )

    expected = p01_material(
        board, cshogi.BLACK
    )

    assert result.get_value("P01") == (
        expected.value
    )


def test_threat_vulnerability_independent():

    board = cshogi.Board()
    board.push_usi("7g7f")

    result = compute_position_features(
        board, cshogi.BLACK
    )

    assert result.get_value("P05") > 0.0
    assert result.get_value("P08") == 0.0

    assert result.get_value("P05") == (
        p05_threat(board, cshogi.BLACK).value
    )

    assert result.get_value("P08") == (
        p08_vulnerability(
            board, cshogi.BLACK
        ).value
    )


def test_perspective():

    board = cshogi.Board()
    board.push_usi("7g7f")

    black = compute_position_features(
        board, cshogi.BLACK
    )

    white = compute_position_features(
        board, cshogi.WHITE
    )

    assert black.get_value("P01") == (
        -white.get_value("P01")
    )

    assert black.get_value("P02") == (
        -white.get_value("P02")
    )

    assert black.get_value("P05") == (
        white.get_value("P08")
    )

    assert black.get_value("P08") == (
        white.get_value("P05")
    )


def test_fixed_perspective():

    board = cshogi.Board()
    board.push_usi("7g7f")

    result = compute_position_features(
        board, cshogi.BLACK
    )

    assert result.perspective == cshogi.BLACK
    assert result.turn == cshogi.WHITE


def test_numeric_values():

    board = cshogi.Board()
    board.push_usi("7g7f")

    result = compute_position_features(
        board, cshogi.BLACK
    )

    assert all(
        isinstance(x, float)
        for x in result.vector
    )

    assert all(
        math.isfinite(x)
        for x in result.vector
    )


def test_vector_only():

    board = cshogi.Board()

    result = compute_position_features(
        board, cshogi.BLACK
    )

    vector = position_to_vector(
        board, cshogi.BLACK
    )

    assert vector == result.vector


def test_deterministic():

    board = cshogi.Board()
    board.push_usi("7g7f")

    first = position_to_vector(
        board, cshogi.BLACK
    )

    second = position_to_vector(
        board, cshogi.BLACK
    )

    assert first == second


def test_board_not_modified():

    board = cshogi.Board()
    board.push_usi("7g7f")

    before_sfen = board.sfen()
    before_turn = board.turn
    before_pieces = list(board.pieces)

    compute_position_features(
        board, cshogi.BLACK
    )

    assert board.sfen() == before_sfen
    assert board.turn == before_turn
    assert list(board.pieces) == before_pieces


def test_invalid_perspective():

    board = cshogi.Board()

    with pytest.raises(ValueError):

        compute_position_features(
            board, 2
        )


def test_check_position():

    board = cshogi.Board()

    board.set_sfen(
        "k3r4/9/9/9/4K4/9/9/9/9 b - 1"
    )

    assert board.is_check()

    result = compute_position_features(
        board, cshogi.BLACK
    )

    assert len(result.vector) == 12

    assert result.get_value("P11") == 3.0

    assert all(
        math.isfinite(x)
        for x in result.vector
    )
