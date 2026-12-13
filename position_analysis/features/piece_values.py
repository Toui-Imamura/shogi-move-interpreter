"""単一局面評価に使用する駒価値."""

import cshogi


PIECE_VALUES = {
    cshogi.PAWN: 1.0,
    cshogi.LANCE: 3.0,
    cshogi.KNIGHT: 3.0,
    cshogi.SILVER: 5.0,
    cshogi.GOLD: 6.0,
    cshogi.BISHOP: 8.0,
    cshogi.ROOK: 9.0,
    cshogi.KING: 0.0,

    cshogi.PROM_PAWN: 6.0,
    cshogi.PROM_LANCE: 6.0,
    cshogi.PROM_KNIGHT: 6.0,
    cshogi.PROM_SILVER: 6.0,

    cshogi.PROM_BISHOP: 11.0,
    cshogi.PROM_ROOK: 12.0,
}
