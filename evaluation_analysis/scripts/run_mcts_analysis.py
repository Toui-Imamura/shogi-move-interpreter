from __future__ import annotations

import argparse
import sys
import time

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cshogi

from evaluation_analysis.search.search_evaluator import (
    GuidedSearchEvaluator,
)

from evaluation_analysis.position.transition import (
    build_transition,
)

from evaluation_analysis.search.mcts_search import (
    EvaluationAnalysisMCTS,
    NormalizedEvaluator,
)

from evaluation_analysis.search.variation_evaluation import (
    evaluate_variations,
)

from evaluation_analysis.evaluators.engine import (
    EvaluationEngine,
)

from evaluation_analysis.analysis.immediate_change import (
    analyze_immediate_change,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sfen",
        default=cshogi.Board().sfen(),
    )

    parser.add_argument(
        "--move",
        default="7g7f",
    )

    parser.add_argument(
        "--simulations",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--max-depth",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--variations",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--engine-depth",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=600.0,
    )

    parser.add_argument(
        "--exploration",
        type=float,
        default=1.4,
    )

    parser.add_argument(
        "--guided",
        action="store_true",
    )

    args = parser.parse_args()

    root = Path("/workspace/YaneuraOu")
    engines = root / "analysis_engines"

    transition = build_transition(
        args.sfen,
        args.move,
    )

    board = transition.after_board()

    print("===== TARGET MOVE =====")
    print("Move:", transition.move_usi)
    print("Mover:", transition.mover)
    print("S0:", transition.sfen_before)
    print("S1:", transition.sfen_after)

    print("\n===== SEARCH CONFIG =====")
    print("Simulations:", args.simulations)
    print("Max depth:", args.max_depth)
    print("Engine depth:", args.engine_depth)
    print("Scale:", args.scale)
    print("Exploration:", args.exploration)

    calls = 0

    start = time.perf_counter()

    with GuidedSearchEvaluator(
        engine_path=str(
            root / "source/YaneuraOu-by-gcc"
        ),
        eval_dir=str(
            root / "source/eval"
        ),
        depth=args.engine_depth,
        threads=1,
        hash_mb=256,
        timeout=60,
    ) as evaluator:

        def counted_evaluator(board):
            nonlocal calls
            calls += 1
            return evaluator(board)

        normalized = NormalizedEvaluator(
            counted_evaluator,
            scale=args.scale,
        )

        search = EvaluationAnalysisMCTS(
            evaluator=normalized,
            simulations=args.simulations,
            max_depth=args.max_depth,
            exploration_constant=args.exploration,
            bestmove_provider=(
                evaluator.bestmove
                if args.guided
                else None
            ),
        )

        tree = search.search(board)

        variations = search.top_variations(
            tree,
            num_variations=args.variations,
        )

    elapsed = time.perf_counter() - start

    print("\n===== MCTS RESULT =====")
    print("Seconds:", elapsed)
    print("Evaluator calls:", calls)
    print("Guided:", args.guided)
    print("Guided selections:", search.guided_selections)
    print("Root visits:", tree.visits)
    print("Root children:", len(tree.children))

    print(
        "Visited children:",
        sum(
            child.visits > 0
            for child in tree.children.values()
        ),
    )

    total_visits = sum(
        v.visits for v in variations
    )

    print(
        "Selected visit coverage:",
        total_visits / max(1, tree.visits),
    )

    for i, v in enumerate(variations, 1):

        moves = [
            cshogi.move_to_usi(m)
            for m in v.moves
        ]

        print(
            f"Variation {i}:",
            f"visits={v.visits}",
            f"value={v.value:+.5f}",
            f"depth={len(moves)}",
            f"weight={v.visits / total_visits:.5f}",
            moves,
        )

    configs = [
        (
            "KPPT",
            engines / "yaneuraou-kppt-terms",
            engines / "eval_kppt",
        ),
        (
            "KKPEE9",
            engines / "yaneuraou-kkpee9-terms",
            None,
        ),
    ]

    for name, executable, eval_dir in configs:

        print(f"\n===== {name} =====")

        start = time.perf_counter()

        with EvaluationEngine(
            name,
            executable,
            eval_dir=eval_dir,
            cwd=root,
        ) as engine:

            results = evaluate_variations(
                transition,
                variations,
                engine,
            )

        elapsed = time.perf_counter() - start

        print("Analysis seconds:", elapsed)

        for i, result in enumerate(results, 1):

            print(f"\nVARIATION {i}")
            print("Visits:", result.visits)
            print("Moves:", result.moves)

            previous = None

            for position in result.positions:

                evaluation = position.evaluation

                score = evaluation.board_score(
                    result.perspective
                )

                print(
                    f"ply={position.ply}",
                    f"move={position.move_usi}",
                    f"score={score:+.5f}",
                    f"terms={len(evaluation.terms)}",
                )

                if previous is not None:

                    change = analyze_immediate_change(
                        previous,
                        evaluation,
                        perspective=result.perspective,
                    )

                    print(
                        f"  Changed terms: "
                        f"{len(change.changes)}",
                        f"Delta: "
                        f"{change.total_delta:+.5f}",
                    )

                previous = evaluation

    print("\nALL MCTS ANALYSIS CHECKS PASSED")


if __name__ == "__main__":
    main()
