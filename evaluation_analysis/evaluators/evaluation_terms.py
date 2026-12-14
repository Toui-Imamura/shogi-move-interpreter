from __future__ import annotations

from dataclasses import dataclass, field

import cshogi


FV_SCALE = 32


def trunc_div(value: int, divisor: int) -> int:
    if value >= 0:
        return value // divisor

    return -((-value) // divisor)


def perspective_sign(perspective: int) -> int:
    if perspective == cshogi.BLACK:
        return 1

    if perspective == cshogi.WHITE:
        return -1

    raise ValueError(
        f"Invalid perspective: {perspective}"
    )


@dataclass(frozen=True)
class EvaluationTerm:
    family: str
    identity: tuple[int, ...]
    indices: tuple[int, ...]

    # 評価テーブルに格納された生の値
    board_raw: int
    turn_raw: int = 0

    metadata: tuple[tuple[str, int], ...] = ()

    @property
    def key(self) -> tuple:
        return (self.family, *self.identity)

    @property
    def black_raw(self) -> int:
        if self.family == "WKPP":
            return -self.board_raw

        return self.board_raw

    def contribution(self, perspective: int) -> float:
        return (
            perspective_sign(perspective)
            * self.black_raw
            / FV_SCALE
        )


@dataclass(frozen=True)
class PositionEvaluation:
    evaluator: str
    turn: int
    material: int
    static_eval: int

    terms: tuple[EvaluationTerm, ...]

    pieces: dict[int, tuple[int, int]] = field(
        default_factory=dict
    )

    kings: tuple[int, int] | None = None

    @property
    def board_raw(self) -> int:
        return (
            sum(t.black_raw for t in self.terms)
            + self.material * FV_SCALE
        )

    @property
    def turn_raw(self) -> int:
        return sum(
            t.turn_raw for t in self.terms
        )

    def board_score(self, perspective: int) -> float:
        return (
            perspective_sign(perspective)
            * self.board_raw
            / FV_SCALE
        )

    @property
    def turn_score(self) -> float:
        return self.turn_raw / FV_SCALE

    def reconstructed_eval(self) -> int:
        sign = perspective_sign(self.turn)

        if self.evaluator == "KPPT":
            return trunc_div(
                sign * self.board_raw + self.turn_raw,
                FV_SCALE,
            )

        if self.evaluator == "KKPEE9":
            square_raw = sum(
                t.black_raw for t in self.terms
            )

            return sign * (
                trunc_div(square_raw, FV_SCALE)
                + self.material
            )

        raise ValueError(
            f"Unknown evaluator: {self.evaluator}"
        )

    def validate(self) -> None:
        keys = [t.key for t in self.terms]

        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate term keys")

        reconstructed = self.reconstructed_eval()

        if reconstructed != self.static_eval:
            raise ValueError(
                f"Evaluation mismatch: "
                f"{reconstructed} != {self.static_eval}"
            )

    def term_map(self) -> dict:
        return {
            term.key: term
            for term in self.terms
        }
