"""単一局面の特徴量計算に使用する共通処理."""

from __future__ import annotations

from dataclasses import dataclass

import cshogi

from .piece_values import PIECE_VALUES


BLACK = cshogi.BLACK
WHITE = cshogi.WHITE

BOARD_SIZE = 9
SQUARE_COUNT = 81

ORTHOGONAL = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)

DIAGONAL = (
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)

KING_STEPS = ORTHOGONAL + DIAGONAL

GOLD_STEPS = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (0, 1),
)

SILVER_STEPS = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
)

GOLD_TYPES = {
    cshogi.GOLD,
    cshogi.PROM_PAWN,
    cshogi.PROM_LANCE,
    cshogi.PROM_KNIGHT,
    cshogi.PROM_SILVER,
}


@dataclass(frozen=True)
class PieceInfo:
    square: int
    color: int
    piece_type: int
    value: float


def opponent(color: int) -> int:
    if color == BLACK:
        return WHITE

    if color == WHITE:
        return BLACK

    raise ValueError(f"Invalid color: {color}")


def square_to_coords(square: int) -> tuple[int, int]:
    if not 0 <= square < SQUARE_COUNT:
        raise ValueError(f"Invalid square: {square}")

    return divmod(square, BOARD_SIZE)


def coords_to_square(file: int, rank: int) -> int:
    if not is_inside(file, rank):
        raise ValueError(f"Invalid coordinates: {file}, {rank}")

    return file * BOARD_SIZE + rank


def is_inside(file: int, rank: int) -> bool:
    return (
        0 <= file < BOARD_SIZE
        and 0 <= rank < BOARD_SIZE
    )


def piece_color(piece: int) -> int:
    if 1 <= piece <= 14:
        return BLACK

    if 17 <= piece <= 30:
        return WHITE

    raise ValueError(f"Invalid piece code: {piece}")


def iter_pieces(
    board: cshogi.Board,
    color: int | None = None,
):
    """盤上の駒を取得する."""

    for square, piece in enumerate(board.pieces):

        if piece == cshogi.NONE:
            continue

        owner = piece_color(piece)

        if color is not None and owner != color:
            continue

        piece_type = board.piece_type(square)

        yield PieceInfo(
            square=square,
            color=owner,
            piece_type=piece_type,
            value=PIECE_VALUES[piece_type],
        )


def king_square(board: cshogi.Board, color: int) -> int:
    """指定した側の玉の位置を取得する."""

    for piece in iter_pieces(board, color):
        if piece.piece_type == cshogi.KING:
            return piece.square

    raise ValueError(f"King not found: {color}")


def chebyshev_distance(
    square_a: int,
    square_b: int,
) -> int:
    """2マス間のチェビシェフ距離."""

    fa, ra = square_to_coords(square_a)
    fb, rb = square_to_coords(square_b)

    return max(abs(fa - fb), abs(ra - rb))


def _movement_rules(piece_type: int):
    """先手視点の1マス移動と連続移動を返す."""

    if piece_type == cshogi.PAWN:
        return ((0, -1),), ()

    if piece_type == cshogi.LANCE:
        return (), ((0, -1),)

    if piece_type == cshogi.KNIGHT:
        return ((-1, -2), (1, -2)), ()

    if piece_type == cshogi.SILVER:
        return SILVER_STEPS, ()

    if piece_type in GOLD_TYPES:
        return GOLD_STEPS, ()

    if piece_type == cshogi.BISHOP:
        return (), DIAGONAL

    if piece_type == cshogi.ROOK:
        return (), ORTHOGONAL

    if piece_type == cshogi.PROM_BISHOP:
        return ORTHOGONAL, DIAGONAL

    if piece_type == cshogi.PROM_ROOK:
        return DIAGONAL, ORTHOGONAL

    if piece_type == cshogi.KING:
        return KING_STEPS, ()

    raise ValueError(f"Invalid piece type: {piece_type}")


def attacks_from(
    board: cshogi.Board,
    square: int,
) -> frozenset[int]:
    """指定した駒の幾何学的な利きを取得する.

    味方駒の位置も利きに含める。
    王手放置やピンなどの合法性は判定しない。
    """

    pieces = board.pieces
    piece = pieces[square]

    if piece == cshogi.NONE:
        return frozenset()

    color = piece_color(piece)
    piece_type = board.piece_type(square)

    file, rank = square_to_coords(square)

    steps, slides = _movement_rules(piece_type)

    direction = 1 if color == BLACK else -1

    result = set()

    # 1マス移動・桂馬の跳躍
    for df, dr in steps:

        nf = file + df
        nr = rank + dr * direction

        if is_inside(nf, nr):
            result.add(coords_to_square(nf, nr))

    # 飛車・角・香などの連続移動
    for df, dr in slides:

        nf = file + df
        nr = rank + dr * direction

        while is_inside(nf, nr):

            target = coords_to_square(nf, nr)

            result.add(target)

            if pieces[target] != cshogi.NONE:
                break

            nf += df
            nr += dr * direction

    return frozenset(result)


def movement_targets(
    board: cshogi.Board,
    square: int,
) -> frozenset[int]:
    """味方駒を除外した幾何学的な移動先.

    合法手とは区別する。
    持ち駒を打つ手は含めない。
    """

    pieces = board.pieces
    piece = pieces[square]

    if piece == cshogi.NONE:
        return frozenset()

    color = piece_color(piece)

    return frozenset(
        target
        for target in attacks_from(board, square)
        if (
            pieces[target] == cshogi.NONE
            or (
                piece_color(pieces[target]) != color
                and board.piece_type(target) != cshogi.KING
            )
        )
    )


def build_attack_map(
    board: cshogi.Board,
    color: int,
) -> dict[int, frozenset[int]]:
    """駒の位置から利きの集合への対応を作成する."""

    return {
        piece.square: attacks_from(board, piece.square)
        for piece in iter_pieces(board, color)
    }


def build_attack_counts(
    attack_map: dict[int, frozenset[int]],
) -> tuple[int, ...]:
    """各マスに何枚の駒の利きがあるか計算する."""

    counts = [0] * SQUARE_COUNT

    for targets in attack_map.values():
        for target in targets:
            counts[target] += 1

    return tuple(counts)
