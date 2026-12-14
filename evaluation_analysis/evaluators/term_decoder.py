from __future__ import annotations

from .bona_piece import (
    decode_bona_piece,
    square_to_japanese,
)

from .evaluation_terms import (
    EvaluationTerm,
    PositionEvaluation,
)


def describe_term(
    term: EvaluationTerm,
    position: PositionEvaluation,
) -> str:

    bk, wk = position.kings

    black_king = (
        f"先手{square_to_japanese(bk)}玉"
    )

    white_king = (
        f"後手{square_to_japanese(wk)}玉"
    )

    def piece_label(piece_id: int) -> str:
        fb, fw = position.pieces[piece_id]
        return decode_bona_piece(fb).label

    if term.family == "KK":
        return f"{black_king}・{white_king}"

    if term.family == "KKP":
        piece = piece_label(term.identity[0])

        return (
            f"{black_king}・"
            f"{white_king}・{piece}"
        )

    if term.family in ("BKPP", "WKPP"):
        king = (
            black_king
            if term.family == "BKPP"
            else white_king
        )

        a, b = term.identity

        return (
            f"{king}・"
            f"{piece_label(a)}・"
            f"{piece_label(b)}"
        )

    if term.family == "SQUARE":
        square = term.identity[0]

        return (
            f"{square_to_japanese(square)}"
            f"の地点評価"
        )

    raise ValueError(
        f"Unknown term family: {term.family}"
    )
