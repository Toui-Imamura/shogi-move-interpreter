from __future__ import annotations

from .evaluation_terms import (
    EvaluationTerm,
    PositionEvaluation,
)


def parse_kkpee9(
    lines: list[str],
) -> PositionEvaluation:

    terms = []

    turn = None
    material = None
    static_eval = None
    kings = None

    for line in lines:
        fields = line.split()

        if not fields:
            continue

        key = fields[0]

        if key == "TURN":
            turn = int(fields[1])

        elif key == "KING":
            kings = tuple(map(int, fields[1:]))

        elif key == "SQUARE":
            sq, pc, eb, ew, mb, mw, raw = map(
                int, fields[1:]
            )

            terms.append(
                EvaluationTerm(
                    family="SQUARE",
                    identity=(sq,),
                    indices=(
                        kings[0], kings[1],
                        sq, mb, mw, pc
                    ),
                    board_raw=raw,
                    metadata=(
                        ("black_effect", eb),
                        ("white_effect", ew),
                    ),
                )
            )

        elif key == "MATERIAL":
            material = int(fields[1])

        elif key == "STATIC_EVAL":
            static_eval = int(fields[1])

    if (
        turn not in (0, 1)
        or material is None
        or static_eval is None
        or kings is None
    ):
        raise ValueError("Incomplete KKPEE9 output")

    squares = {
        term.identity[0]
        for term in terms
    }

    if len(terms) != 81 or squares != set(range(81)):
        raise ValueError("Invalid square terms")

    result = PositionEvaluation(
        evaluator="KKPEE9",
        turn=turn,
        material=material,
        static_eval=static_eval,
        terms=tuple(terms),
        kings=kings,
    )

    result.validate()

    return result
