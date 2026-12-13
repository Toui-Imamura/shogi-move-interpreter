"""P05: 攻撃の脅威.

P08でも使用する共通の脅威計算を含む。
"""

from __future__ import annotations

from dataclasses import dataclass

import cshogi

from .common import (
    iter_pieces,
    opponent,
    build_attack_map,
)


@dataclass(frozen=True)
class ThreatDetail:
    target_square: int
    target_piece_type: int
    target_value: float

    attackers: tuple[int, ...]
    defenders: tuple[int, ...]

    score: float

    @property
    def attack_count(self) -> int:
        return len(self.attackers)

    @property
    def defense_count(self) -> int:
        return len(self.defenders)


@dataclass(frozen=True)
class P05Result:
    value: float
    details: tuple[ThreatDetail, ...]


def threat_score(
    piece_value: float,
    attack_count: int,
    defense_count: int,
) -> float:
    """攻撃対象となる駒の脅威スコア."""

    if attack_count <= 0:
        return 0.0

    return piece_value / (1.0 + defense_count)


def threat_details(
    board: cshogi.Board,
    attacker_color: int,
) -> tuple[ThreatDetail, ...]:
    """指定した側が相手駒に与えている脅威を取得する."""

    defender_color = opponent(attacker_color)

    attacker_map = build_attack_map(
        board,
        attacker_color,
    )

    defender_map = build_attack_map(
        board,
        defender_color,
    )

    result = []

    for target in iter_pieces(
        board,
        defender_color,
    ):

        # 玉への攻撃はP10などで評価する
        if target.piece_type == cshogi.KING:
            continue

        attackers = tuple(
            sorted(
                square
                for square, targets in attacker_map.items()
                if target.square in targets
            )
        )

        if not attackers:
            continue

        defenders = tuple(
            sorted(
                square
                for square, targets in defender_map.items()
                if target.square in targets
            )
        )

        score = threat_score(
            piece_value=target.value,
            attack_count=len(attackers),
            defense_count=len(defenders),
        )

        result.append(
            ThreatDetail(
                target_square=target.square,
                target_piece_type=target.piece_type,
                target_value=target.value,
                attackers=attackers,
                defenders=defenders,
                score=score,
            )
        )

    return tuple(result)


def p05_threat(
    board: cshogi.Board,
    perspective: int,
) -> P05Result:
    """自分が相手駒に与えている脅威."""

    details = threat_details(
        board,
        perspective,
    )

    return P05Result(
        value=float(sum(
            item.score for item in details
        )),
        details=details,
    )
