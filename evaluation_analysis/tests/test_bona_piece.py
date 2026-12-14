import pytest

from evaluation_analysis.evaluators.bona_piece import (
    decode_bona_piece,
    square_to_usi,
)


@pytest.mark.parametrize(
    "index,color,kind,square",
    [
        (114, "black", "pawn", 24),
        (113, "black", "pawn", 23),
        (602, "black", "silver", 26),
        (1240, "black", "rook", 16),
        (970, "black", "bishop", 70),
        (910, "black", "bishop", 10),
    ],
)
def test_board_piece(index, color, kind, square):
    info = decode_bona_piece(index)

    assert info.location == "board"
    assert info.color == color
    assert info.piece_type == kind
    assert info.square == square


def test_moved_pawn():
    before = decode_bona_piece(114)
    after = decode_bona_piece(113)

    assert before.label == "先手3七歩"
    assert after.label == "先手3六歩"


def test_hand_piece():
    info = decode_bona_piece(1)

    assert info.location == "hand"
    assert info.color == "black"
    assert info.piece_type == "pawn"
    assert info.hand_slot == 1


def test_unused():
    assert decode_bona_piece(0).location == "unused"


def test_square():
    assert square_to_usi(24) == "3g"
    assert square_to_usi(23) == "3f"


def test_invalid_index():
    with pytest.raises(ValueError):
        decode_bona_piece(1548)
