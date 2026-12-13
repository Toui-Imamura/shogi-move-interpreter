"""単一局面における玉の安全性関連特徴量."""

from __future__ import annotations

from dataclasses import dataclass

import cshogi

from .common import (
    iter_pieces,
    opponent,
    square_to_coords,
    build_attack_map,
)


# ============================================================
# 共通処理
# ============================================================

DEFENSE_WEIGHTS = {
    cshogi.PAWN: 1.0,
    cshogi.LANCE: 1.0,
    cshogi.KNIGHT: 1.0,
    cshogi.SILVER: 2.0,
    cshogi.GOLD: 2.0,
    cshogi.BISHOP: 1.0,
    cshogi.ROOK: 1.0,
    cshogi.KING: 0.0,
    cshogi.PROM_PAWN: 2.0,
    cshogi.PROM_LANCE: 2.0,
    cshogi.PROM_KNIGHT: 2.0,
    cshogi.PROM_SILVER: 2.0,
    cshogi.PROM_BISHOP: 2.0,
    cshogi.PROM_ROOK: 2.0,
}


def king_distance(
    square: int,
    king_square: int,
) -> int:
    """チェビシェフ距離."""

    x1, y1 = square_to_coords(square)
    x2, y2 = square_to_coords(king_square)

    return max(
        abs(x1 - x2),
        abs(y1 - y2),
    )


# ============================================================
# P09: 玉の守備配置
# ============================================================

@dataclass(frozen=True)
class KingDefenseDetail:
    square: int
    piece_type: int
    distance: int
    defense_weight: float
    score: float


@dataclass(frozen=True)
class P09Result:
    own_value: float
    opponent_value: float
    value: float

    own_details: tuple[KingDefenseDetail, ...]
    opponent_details: tuple[KingDefenseDetail, ...]


def king_defense_details(
    board: cshogi.Board,
    color: int,
) -> tuple[KingDefenseDetail, ...]:

    king = board.king_square(color)

    result = []

    for piece in iter_pieces(board, color):

        if piece.piece_type == cshogi.KING:
            continue

        distance = king_distance(
            piece.square,
            king,
        )

        if distance not in (1, 2):
            continue

        weight = DEFENSE_WEIGHTS[
            piece.piece_type
        ]

        score = weight / distance

        result.append(
            KingDefenseDetail(
                square=piece.square,
                piece_type=piece.piece_type,
                distance=distance,
                defense_weight=weight,
                score=score,
            )
        )

    return tuple(result)


def p09_king_defense(
    board: cshogi.Board,
    perspective: int,
) -> P09Result:

    own_details = king_defense_details(
        board,
        perspective,
    )

    enemy_details = king_defense_details(
        board,
        opponent(perspective),
    )

    own = float(sum(
        item.score for item in own_details
    ))

    enemy = float(sum(
        item.score for item in enemy_details
    ))

    return P09Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
        own_details=own_details,
        opponent_details=enemy_details,
    )


# ============================================================
# P10: 玉周辺への攻撃圧力
# ============================================================

@dataclass(frozen=True)
class KingPressureDetail:
    square: int
    distance: int
    attackers: tuple[int, ...]
    weight: float
    score: float

    @property
    def attack_count(self) -> int:
        return len(self.attackers)


@dataclass(frozen=True)
class P10Result:
    own_value: float
    opponent_value: float
    value: float

    own_details: tuple[KingPressureDetail, ...]
    opponent_details: tuple[KingPressureDetail, ...]


def king_pressure_weight(
    distance: int,
) -> float:

    return {
        0: 2.0,
        1: 1.0,
        2: 0.5,
    }.get(distance, 0.0)


def king_pressure_details(
    board: cshogi.Board,
    attacker_color: int,
) -> tuple[KingPressureDetail, ...]:

    enemy_king = board.king_square(
        opponent(attacker_color)
    )

    attack_map = build_attack_map(
        board,
        attacker_color,
    )

    result = []

    for square in range(81):

        distance = king_distance(
            square,
            enemy_king,
        )

        weight = king_pressure_weight(
            distance
        )

        if weight == 0.0:
            continue

        attackers = tuple(
            sorted(
                source
                for source, targets
                in attack_map.items()
                if square in targets
            )
        )

        if not attackers:
            continue

        score = weight * len(attackers)

        result.append(
            KingPressureDetail(
                square=square,
                distance=distance,
                attackers=attackers,
                weight=weight,
                score=score,
            )
        )

    return tuple(result)


def p10_king_pressure(
    board: cshogi.Board,
    perspective: int,
) -> P10Result:

    own_details = king_pressure_details(
        board,
        perspective,
    )

    enemy_details = king_pressure_details(
        board,
        opponent(perspective),
    )

    own = float(sum(
        item.score for item in own_details
    ))

    enemy = float(sum(
        item.score for item in enemy_details
    ))

    return P10Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
        own_details=own_details,
        opponent_details=enemy_details,
    )


# ============================================================
# P11: 玉の退路
# ============================================================

@dataclass(frozen=True)
class P11Result:
    own_value: float
    opponent_value: float
    value: float

    own_safe_squares: tuple[int, ...]
    opponent_safe_squares: tuple[int, ...]


def _hypothetical_king_targets(
    board: cshogi.Board,
    color: int,
) -> tuple[int, ...]:
    """王手局面における非手番側の玉の仮想安全移動先."""

    from .common import movement_targets

    king = board.king_square(color)
    enemy = opponent(color)

    pieces = list(board.pieces)

    targets = []

    for target in movement_targets(board, king):

        # 玉の移動後の駒配置
        moved_pieces = pieces.copy()

        moved_pieces[target] = moved_pieces[king]
        moved_pieces[king] = cshogi.NONE

        # cshogiに不正な手番の合法手生成をさせず、
        # 仮想盤面上の幾何学的な利きだけを計算する。
        class PositionView:

            def __init__(self, values):
                self.pieces = values

            def piece_type(self, square):
                return self.pieces[square] & 15

        position = PositionView(moved_pieces)

        enemy_attacks = build_attack_map(
            position,
            enemy,
        )

        attacked = any(
            target in squares
            for squares in enemy_attacks.values()
        )

        if not attacked:
            targets.append(target)

    return tuple(sorted(targets))


def king_legal_targets(
    board: cshogi.Board,
    color: int,
) -> tuple[int, ...]:
    """指定した側の玉の安全な移動先を取得する."""

    if color not in (
        cshogi.BLACK,
        cshogi.WHITE,
    ):
        raise ValueError(f"Invalid color: {color}")

    if board.turn == color:

        target_board = board

    elif board.is_check():

        # 王手局面での単純な手番反転を避ける
        return _hypothetical_king_targets(
            board,
            color,
        )

    else:

        parts = board.sfen().split()

        parts[1] = (
            "b"
            if color == cshogi.BLACK
            else "w"
        )

        target_board = cshogi.Board()

        target_board.set_sfen(
            " ".join(parts)
        )

    king = target_board.king_square(color)

    targets = {
        cshogi.move_to(move)
        for move in target_board.legal_moves
        if not cshogi.move_is_drop(move)
        and cshogi.move_from(move) == king
    }

    return tuple(sorted(targets))


def p11_king_escape(
    board: cshogi.Board,
    perspective: int,
) -> P11Result:
    """双方の玉の合法移動先数の差を評価する."""

    own_targets = king_legal_targets(
        board,
        perspective,
    )

    enemy_targets = king_legal_targets(
        board,
        opponent(perspective),
    )

    own = float(len(own_targets))
    enemy = float(len(enemy_targets))

    return P11Result(
        own_value=own,
        opponent_value=enemy,
        value=own - enemy,
        own_safe_squares=own_targets,
        opponent_safe_squares=enemy_targets,
    )
