from __future__ import annotations

from dataclasses import dataclass

from evaluation_analysis.position.transition import (
    PositionTransition,
)

from evaluation_analysis.position.board_geometry import (
    PieceGeometry,
    BoardGeometry,
    analyze_board_geometry,
)

from position_analysis.features.common import (
    chebyshev_distance,
    square_to_coords,
)


@dataclass(frozen=True)
class PieceGeometryChange:
    before: PieceGeometry | None
    after: PieceGeometry | None

    @property
    def added_attacks(self) -> tuple[int, ...]:

        before = (
            self.before.attacks
            if self.before else frozenset()
        )

        after = (
            self.after.attacks
            if self.after else frozenset()
        )

        return tuple(sorted(after - before))

    @property
    def removed_attacks(self) -> tuple[int, ...]:

        before = (
            self.before.attacks
            if self.before else frozenset()
        )

        after = (
            self.after.attacks
            if self.after else frozenset()
        )

        return tuple(sorted(before - after))

    @property
    def added_movement_targets(self) -> tuple[int, ...]:

        before = (
            self.before.movement_targets
            if self.before else frozenset()
        )

        after = (
            self.after.movement_targets
            if self.after else frozenset()
        )

        return tuple(sorted(after - before))

    @property
    def removed_movement_targets(self) -> tuple[int, ...]:

        before = (
            self.before.movement_targets
            if self.before else frozenset()
        )

        after = (
            self.after.movement_targets
            if self.after else frozenset()
        )

        return tuple(sorted(before - after))

    @property
    def changed(self) -> bool:
        return self.before != self.after


@dataclass(frozen=True)
class SquareEffectChange:
    square: int

    black_before: int
    black_after: int

    white_before: int
    white_after: int

    @property
    def black_delta(self) -> int:
        return self.black_after - self.black_before

    @property
    def white_delta(self) -> int:
        return self.white_after - self.white_before


@dataclass(frozen=True)
class RelativePieceChange:
    square: int
    color: int
    piece_type: int

    distance_before: int | None
    distance_after: int

    offset_before: tuple[int, int] | None
    offset_after: tuple[int, int]


@dataclass(frozen=True)
class GeometryChangeResult:
    transition: PositionTransition

    before: BoardGeometry
    after: BoardGeometry

    moved_piece: PieceGeometryChange
    captured_piece: PieceGeometry | None

    other_piece_changes: tuple[PieceGeometryChange, ...]

    square_effect_changes: tuple[SquareEffectChange, ...]

    relative_piece_changes: tuple[RelativePieceChange, ...]


def relative_offset(origin: int, target: int):

    f1, r1 = square_to_coords(origin)
    f2, r2 = square_to_coords(target)

    return f2 - f1, r2 - r1


def analyze_geometry_change(
    transition: PositionTransition,
) -> GeometryChangeResult:

    before = analyze_board_geometry(
        transition.before_board()
    )

    after = analyze_board_geometry(
        transition.after_board()
    )

    before_map = before.piece_map()
    after_map = after.piece_map()

    source = transition.from_square
    target = transition.to_square

    moved_before = (
        before_map[source]
        if source is not None else None
    )

    moved_after = after_map[target]

    moved_piece = PieceGeometryChange(
        before=moved_before,
        after=moved_after,
    )

    captured = (
        before_map.get(target)
        if transition.is_capture else None
    )

    other_changes = []
    relative_changes = []

    # 移動駒・取得された駒を除き、
    # 同じ地点に残る駒を比較する。
    for square, old_piece in before_map.items():

        if square in (source, target):
            continue

        new_piece = after_map.get(square)

        if new_piece is None:
            raise ValueError(
                "Unexpected missing stationary piece"
            )

        if (
            old_piece.color != new_piece.color
            or old_piece.piece_type != new_piece.piece_type
        ):
            raise ValueError(
                "Unexpected stationary piece change"
            )

        change = PieceGeometryChange(
            before=old_piece,
            after=new_piece,
        )

        if change.changed:
            other_changes.append(change)

        relative_changes.append(
            RelativePieceChange(
                square=square,
                color=new_piece.color,
                piece_type=new_piece.piece_type,

                distance_before=(
                    chebyshev_distance(source, square)
                    if source is not None else None
                ),

                distance_after=chebyshev_distance(
                    target, square
                ),

                offset_before=(
                    relative_offset(source, square)
                    if source is not None else None
                ),

                offset_after=relative_offset(
                    target, square
                ),
            )
        )

    square_changes = []

    for square in range(81):

        change = SquareEffectChange(
            square=square,

            black_before=before.black_effects[square],
            black_after=after.black_effects[square],

            white_before=before.white_effects[square],
            white_after=after.white_effects[square],
        )

        if change.black_delta or change.white_delta:
            square_changes.append(change)

    return GeometryChangeResult(
        transition=transition,

        before=before,
        after=after,

        moved_piece=moved_piece,
        captured_piece=captured,

        other_piece_changes=tuple(other_changes),

        square_effect_changes=tuple(square_changes),

        relative_piece_changes=tuple(relative_changes),
    )
