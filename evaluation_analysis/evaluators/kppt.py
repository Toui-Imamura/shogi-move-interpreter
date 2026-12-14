from __future__ import annotations

from collections import Counter

from .evaluation_terms import (
    EvaluationTerm,
    PositionEvaluation,
)


def parse_kppt(lines: list[str]) -> PositionEvaluation:
    terms = []
    pieces = {}
    kings = None

    turn = None
    material = None
    static_eval = None

    for line in lines:
        fields = line.split()

        if not fields:
            continue

        key = fields[0]

        if key == "TURN":
            turn = int(fields[1])

        elif key == "PIECE":
            i, fb, fw = map(int, fields[1:])

            if i in pieces:
                raise ValueError(
                    f"Duplicate piece: {i}"
                )

            pieces[i] = (fb, fw)

        elif key in ("KK", "KKP", "BKPP", "WKPP"):
            values = tuple(map(int, fields[1:]))

            indices = values[:-2]
            board_raw, turn_raw = values[-2:]

            if key == "KK":
                identity = ()
                kings = indices[:2]

            elif key == "KKP":
                identity = indices[:1]

            else:
                identity = tuple(
                    sorted(indices[:2])
                )

            terms.append(
                EvaluationTerm(
                    family=key,
                    identity=identity,
                    indices=indices,
                    board_raw=board_raw,
                    turn_raw=turn_raw,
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
        raise ValueError("Incomplete KPPT output")

    n = len(pieces)

    expected = {
        "KK": 1,
        "KKP": n,
        "BKPP": n * (n - 1) // 2,
        "WKPP": n * (n - 1) // 2,
    }

    counts = Counter(t.family for t in terms)

    if any(
        counts[name] != count
        for name, count in expected.items()
    ):
        raise ValueError(
            f"Unexpected KPPT term counts: {counts}"
        )

    result = PositionEvaluation(
        evaluator="KPPT",
        turn=turn,
        material=material,
        static_eval=static_eval,
        terms=tuple(terms),
        pieces=pieces,
        kings=kings,
    )

    result.validate()

    return result
