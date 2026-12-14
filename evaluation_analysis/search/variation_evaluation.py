from __future__ import annotations

from dataclasses import dataclass

import cshogi

from mcts.search import MCTSVariation

from evaluation_analysis.evaluators.engine import (
    EvaluationEngine,
)

from evaluation_analysis.evaluators.evaluation_terms import (
    PositionEvaluation,
)

from evaluation_analysis.position.transition import (
    PositionTransition,
)


@dataclass(frozen=True)
class EvaluatedPosition:
    ply: int
    sfen: str
    move_usi: str | None
    mover: int | None
    evaluation: PositionEvaluation


@dataclass(frozen=True)
class EvaluatedVariation:
    evaluator: str
    perspective: int

    moves: tuple[str, ...]
    visits: int
    search_value: float

    positions: tuple[EvaluatedPosition, ...]


def evaluate_variations(
    transition: PositionTransition,
    variations: list[MCTSVariation],
    engine: EvaluationEngine,
) -> list[EvaluatedVariation]:

    root_sfen = transition.sfen_before
    target_move = transition.move_usi

    # S1は全Variationで共通なので1回だけ評価する。
    initial = engine.evaluate(
        root_sfen,
        moves=(target_move,),
    )

    initial_position = EvaluatedPosition(
        ply=0,
        sfen=transition.sfen_after,
        move_usi=target_move,
        mover=transition.mover,
        evaluation=initial,
    )

    cache = {
        (target_move,): initial,
    }

    results = []

    for variation in variations:

        if variation.visits <= 0:
            raise ValueError(
                "Unvisited variation"
            )

        moves = tuple(
            cshogi.move_to_usi(move)
            for move in variation.moves
        )

        board = transition.after_board()

        positions = [initial_position]

        for i, move_usi in enumerate(moves):

            mover = board.turn

            move = board.move_from_usi(
                move_usi
            )

            if not board.is_legal(move):
                raise ValueError(
                    f"Illegal variation move: {move_usi}"
                )

            board.push(move)

            prefix = (
                target_move,
                *moves[:i + 1],
            )

            if prefix not in cache:
                cache[prefix] = engine.evaluate(
                    root_sfen,
                    moves=prefix,
                )

            evaluation = cache[prefix]

            if evaluation.turn != board.turn:
                raise ValueError(
                    "Variation turn mismatch"
                )

            if (
                evaluation.term_map().keys()
                != initial.term_map().keys()
            ):
                raise ValueError(
                    "Term identities do not match"
                )

            positions.append(
                EvaluatedPosition(
                    ply=i + 1,
                    sfen=board.sfen(),
                    move_usi=move_usi,
                    mover=mover,
                    evaluation=evaluation,
                )
            )

        results.append(
            EvaluatedVariation(
                evaluator=engine.evaluator,
                perspective=transition.mover,
                moves=moves,
                visits=variation.visits,
                search_value=variation.value,
                positions=tuple(positions),
            )
        )

    return results
