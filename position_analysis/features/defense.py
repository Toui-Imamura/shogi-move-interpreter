"""P08: 駒の脆弱性."""

from __future__ import annotations

from dataclasses import dataclass

import cshogi

from .common import opponent

from .attack import (
    ThreatDetail,
    threat_details,
)


@dataclass(frozen=True)
class P08Result:
    value: float
    details: tuple[ThreatDetail, ...]


def p08_vulnerability(
    board: cshogi.Board,
    perspective: int,
) -> P08Result:
    """自分の駒が相手から受けている脅威."""

    details = threat_details(
        board,
        opponent(perspective),
    )

    return P08Result(
        value=float(sum(
            item.score for item in details
        )),
        details=details,
    )
