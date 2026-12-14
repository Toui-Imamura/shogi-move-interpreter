from __future__ import annotations

from dataclasses import dataclass

import cshogi

from mcts.search import MCTSVariation

from evaluation_analysis.position.transition import (
    PositionTransition,
    build_transition,
)

from evaluation_analysis.analysis.geometry_change import (
    GeometryChangeResult,
    analyze_geometry_change,
)


@dataclass(frozen=True)
class VariationGeometryStep:
    ply: int
    move_usi: str
    mover: int
    perspective: int

    geometry: GeometryChangeResult

    @property
    def is_own_move(self) -> bool:
        return self.mover == self.perspective


@dataclass(frozen=True)
class VariationGeometry:
    perspective: int

    moves: tuple[str, ...]
    visits: int
    search_value: float

    steps: tuple[VariationGeometryStep, ...]

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def own_steps(self) -> tuple[VariationGeometryStep, ...]:
        return tuple(
            step
            for step in self.steps
            if step.is_own_move
        )

    @property
    def opponent_steps(self) -> tuple[VariationGeometryStep, ...]:
        return tuple(
            step
            for step in self.steps
            if not step.is_own_move
        )


def analyze_variation_geometry(
    transition: PositionTransition,
    variations: list[MCTSVariation],
) -> list[VariationGeometry]:

    perspective = transition.mover

    results = []

    cache: dict[
        tuple[str, str],
        GeometryChangeResult,
    ] = {}

    for variation in variations:

        if variation.visits <= 0:
            raise ValueError("Unvisited variation")

        if not variation.moves:
            raise ValueError("Empty variation")

        board = transition.after_board()

        moves = tuple(
            cshogi.move_to_usi(move)
            for move in variation.moves
        )

        steps = []

        for ply, move_usi in enumerate(moves, start=1):

            sfen_before = board.sfen()

            mover = board.turn

            move = board.move_from_usi(move_usi)

            if not board.is_legal(move):
                raise ValueError(
                    f"Illegal variation move: {move_usi}"
                )

            key = (sfen_before, move_usi)

            if key not in cache:

                step_transition = build_transition(
                    sfen_before,
                    move_usi,
                )

                cache[key] = analyze_geometry_change(
                    step_transition
                )

            geometry = cache[key]

            board.push(move)

            if (
                geometry.transition.sfen_after
                != board.sfen()
            ):
                raise ValueError(
                    "Geometry position mismatch"
                )

            steps.append(
                VariationGeometryStep(
                    ply=ply,
                    move_usi=move_usi,
                    mover=mover,
                    perspective=perspective,
                    geometry=geometry,
                )
            )

        results.append(
            VariationGeometry(
                perspective=perspective,
                moves=moves,
                visits=variation.visits,
                search_value=variation.value,
                steps=tuple(steps),
            )
        )

    return results
