from __future__ import annotations

from dataclasses import dataclass


BOARD_BASES = (
    (90, "black", "pawn", "歩"),
    (171, "white", "pawn", "歩"),
    (252, "black", "lance", "香"),
    (333, "white", "lance", "香"),
    (414, "black", "knight", "桂"),
    (495, "white", "knight", "桂"),
    (576, "black", "silver", "銀"),
    (657, "white", "silver", "銀"),
    (738, "black", "gold_like", "金系"),
    (819, "white", "gold_like", "金系"),
    (900, "black", "bishop", "角"),
    (981, "white", "bishop", "角"),
    (1062, "black", "horse", "馬"),
    (1143, "white", "horse", "馬"),
    (1224, "black", "rook", "飛"),
    (1305, "white", "rook", "飛"),
    (1386, "black", "dragon", "龍"),
    (1467, "white", "dragon", "龍"),
)


HAND_BASES = (
    (1, 18, "black", "pawn", "歩"),
    (20, 18, "white", "pawn", "歩"),
    (39, 4, "black", "lance", "香"),
    (44, 4, "white", "lance", "香"),
    (49, 4, "black", "knight", "桂"),
    (54, 4, "white", "knight", "桂"),
    (59, 4, "black", "silver", "銀"),
    (64, 4, "white", "silver", "銀"),
    (69, 4, "black", "gold", "金"),
    (74, 4, "white", "gold", "金"),
    (79, 2, "black", "bishop", "角"),
    (82, 2, "white", "bishop", "角"),
    (85, 2, "black", "rook", "飛"),
    (88, 2, "white", "rook", "飛"),
)


def square_to_usi(square: int) -> str:
    if not 0 <= square < 81:
        raise ValueError(f"Invalid square: {square}")

    return (
        f"{square // 9 + 1}"
        f"{'abcdefghi'[square % 9]}"
    )


def square_to_japanese(square: int) -> str:
    if not 0 <= square < 81:
        raise ValueError(f"Invalid square: {square}")

    return (
        f"{square // 9 + 1}"
        f"{'一二三四五六七八九'[square % 9]}"
    )


@dataclass(frozen=True)
class BonaPieceInfo:
    index: int
    location: str

    color: str | None = None
    piece_type: str | None = None
    piece_name: str | None = None

    square: int | None = None
    hand_slot: int | None = None

    @property
    def label(self) -> str:
        if self.location == "unused":
            return "未使用"

        color = (
            "先手"
            if self.color == "black"
            else "後手"
        )

        if self.location == "hand":
            return (
                f"{color}持ち駒"
                f"{self.piece_name}"
                f"#{self.hand_slot}"
            )

        return (
            f"{color}"
            f"{square_to_japanese(self.square)}"
            f"{self.piece_name}"
        )


def decode_bona_piece(index: int) -> BonaPieceInfo:
    if index == 0:
        return BonaPieceInfo(
            index=index,
            location="unused",
        )

    for base, count, color, kind, name in HAND_BASES:
        if base <= index < base + count:
            return BonaPieceInfo(
                index=index,
                location="hand",
                color=color,
                piece_type=kind,
                piece_name=name,
                hand_slot=index - base + 1,
            )

    for base, color, kind, name in BOARD_BASES:
        if base <= index < base + 81:
            return BonaPieceInfo(
                index=index,
                location="board",
                color=color,
                piece_type=kind,
                piece_name=name,
                square=index - base,
            )

    raise ValueError(
        f"Unsupported BonaPiece index: {index}"
    )
