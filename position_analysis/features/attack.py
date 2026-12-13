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


# ============================================================
# P06: 攻撃の集中
# ============================================================

@dataclass(frozen=True)
class ConcentrationDetail:
    target: ThreatDetail
    score: float


@dataclass(frozen=True)
class P06Result:
    own_value: float
    opponent_value: float
    value: float

    own_details: tuple[ConcentrationDetail, ...]
    opponent_details: tuple[ConcentrationDetail, ...]


def concentration_score(
    piece_value: float,
    attack_count: int,
    defense_count: int,
) -> float:
    """複数の駒による集中攻撃のスコア."""

    return (
        piece_value
        * max(0, attack_count - 1)
        / (1.0 + defense_count)
    )


def concentration_details(
    board: cshogi.Board,
    color: int,
) -> tuple[ConcentrationDetail, ...]:

    result = []

    for item in threat_details(board, color):

        if item.attack_count < 2:
            continue

        score = concentration_score(
            piece_value=item.target_value,
            attack_count=item.attack_count,
            defense_count=item.defense_count,
        )

        result.append(
            ConcentrationDetail(
                target=item,
                score=score,
            )
        )

    return tuple(result)


def p06_concentration(
    board: cshogi.Board,
    perspective: int,
) -> P06Result:

    own_details = concentration_details(
        board,
        perspective,
    )

    enemy_details = concentration_details(
        board,
        opponent(perspective),
    )

    own = float(sum(
        item.score for item in own_details
    ))

    enemy = float(sum(
        item.score for item in enemy_details
    ))

    return P06Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
        own_details=own_details,
        opponent_details=enemy_details,
    )


# ============================================================
# P07: 攻撃拠点
# ============================================================

@dataclass(frozen=True)
class OutpostDetail:
    square: int
    piece_type: int
    piece_value: float

    supporters: tuple[int, ...]
    attackers: tuple[int, ...]

    score: float

    @property
    def support_count(self) -> int:
        return len(self.supporters)

    @property
    def attack_count(self) -> int:
        return len(self.attackers)


@dataclass(frozen=True)
class P07Result:
    own_value: float
    opponent_value: float
    value: float

    own_details: tuple[OutpostDetail, ...]
    opponent_details: tuple[OutpostDetail, ...]


def is_enemy_camp(
    square: int,
    color: int,
) -> bool:
    """指定した側から見て敵陣内か判定する."""

    from .common import square_to_coords

    _, rank = square_to_coords(square)

    if color == cshogi.BLACK:
        return rank <= 2

    if color == cshogi.WHITE:
        return rank >= 6

    raise ValueError(f"Invalid color: {color}")


def outpost_score(
    piece_value: float,
    support_count: int,
    attack_count: int,
) -> float:

    return (
        piece_value
        * support_count
        / (1.0 + attack_count)
    )


def outpost_details(
    board: cshogi.Board,
    color: int,
) -> tuple[OutpostDetail, ...]:

    own_map = build_attack_map(
        board,
        color,
    )

    enemy_map = build_attack_map(
        board,
        opponent(color),
    )

    result = []

    for piece in iter_pieces(board, color):

        if piece.piece_type == cshogi.KING:
            continue

        if not is_enemy_camp(
            piece.square,
            color,
        ):
            continue

        supporters = tuple(
            sorted(
                square
                for square, targets in own_map.items()
                if square != piece.square
                and piece.square in targets
            )
        )

        if not supporters:
            continue

        attackers = tuple(
            sorted(
                square
                for square, targets in enemy_map.items()
                if piece.square in targets
            )
        )

        score = outpost_score(
            piece_value=piece.value,
            support_count=len(supporters),
            attack_count=len(attackers),
        )

        result.append(
            OutpostDetail(
                square=piece.square,
                piece_type=piece.piece_type,
                piece_value=piece.value,
                supporters=supporters,
                attackers=attackers,
                score=score,
            )
        )

    return tuple(result)


def p07_outpost(
    board: cshogi.Board,
    perspective: int,
) -> P07Result:

    own_details = outpost_details(
        board,
        perspective,
    )

    enemy_details = outpost_details(
        board,
        opponent(perspective),
    )

    own = float(sum(
        item.score for item in own_details
    ))

    enemy = float(sum(
        item.score for item in enemy_details
    ))

    return P07Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
        own_details=own_details,
        opponent_details=enemy_details,
    )
