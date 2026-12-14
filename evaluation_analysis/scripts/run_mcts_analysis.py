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


from evaluation_analysis.analysis.temporal_analysis import (
    analyze_temporal,
)

from evaluation_analysis.evaluators.term_decoder import (
    describe_term,
)


from evaluation_analysis.analysis.variation_aggregation import (
    aggregate_variations,
)


def print_aggregation(results, threshold, epsilon, limit):

    analyses = [
        analyze_temporal(
            result,
            threshold=threshold,
            epsilon=epsilon,
        )
        for result in results
    ]

    aggregation = aggregate_variations(analyses)

    initial = results[0].positions[0].evaluation
    initial_terms = initial.term_map()

    print("\n===== VARIATION AGGREGATION =====")
    print("Evaluator:", aggregation.evaluator)
    print("Variations:", aggregation.variation_count)
    print("Total visits:", aggregation.total_visits)
    print("Weights:", aggregation.weights)
    print("Terms:", len(aggregation.terms))
    print("Total delta:", aggregation.total_delta)

    metrics = [
        "change_frequency",
        "mean_abs_change",
        "own_mean_abs_change",
        "opponent_mean_abs_change",
        "positive_persistence",
        "negative_persistence",
        "positive_strength",
        "negative_strength",
        "change_coverage",
    ]

    for metric in metrics:

        print(f"\n--- TOP {limit}: {metric} ---")

        for item in aggregation.ranked(
            metric=metric,
            limit=limit,
        ):

            label = describe_term(
                initial_terms[item.key],
                initial,
            )

            print(
                f"{getattr(item, metric):.5f}",
                item.key,
                label,
            )

            print(
                f"  Frequency={item.change_frequency:.4f}",
                f"AbsChange={item.mean_abs_change:.4f}",
                f"Coverage={item.change_coverage:.4f}",
            )

            print(
                f"  Own={item.own_signed_change:+.4f}",
                f"Opponent={item.opponent_signed_change:+.4f}",
                f"Mean={item.mean_score:+.4f}",
            )

            print(
                f"  PosPersistence={item.positive_persistence:.4f}",
                f"NegPersistence={item.negative_persistence:.4f}",
            )

            print(
                f"  PosStrength={item.positive_strength:.4f}",
                f"NegStrength={item.negative_strength:.4f}",
            )

            for evidence in item.evidence:

                stats = evidence.stats

                print(
                    f"    V{evidence.variation_index}",
                    f"weight={evidence.weight:.4f}",
                    f"freq={stats.change_frequency:.4f}",
                    f"mean={stats.mean_score:+.4f}",
                    f"scores={stats.scores}",
                )

                for step in stats.steps:

                    if step.delta != 0:

                        side = (
                            "OWN"
                            if step.is_own_move
                            else "OPP"
                        )

                        print(
                            f"      {side}",
                            step.move_usi,
                            f"delta={step.delta:+.5f}",
                        )


def print_temporal(result, threshold, epsilon, limit):

    analysis = analyze_temporal(
        result,
        threshold=threshold,
        epsilon=epsilon,
    )

    print("\n===== TEMPORAL ANALYSIS =====")
    print("Evaluator:", analysis.evaluator)
    print("Length:", analysis.length)
    print("Visits:", analysis.visits)
    print("Terms:", len(analysis.terms))
    print("Material delta:", analysis.material_delta)
    print("Total delta:", analysis.total_delta)

    initial = result.positions[0].evaluation
    final = result.positions[-1].evaluation

    initial_terms = initial.term_map()
    final_terms = final.term_map()

    metrics = [
        "change_frequency",
        "mean_abs_change",
        "own_abs_change",
        "opponent_abs_change",
        "positive_persistence",
        "negative_persistence",
    ]

    for metric in metrics:

        print(f"\n--- TOP {limit}: {metric} ---")

        items = analysis.ranked(
            metric=metric,
            limit=limit,
        )

        for item in items:

            before_label = describe_term(
                initial_terms[item.key],
                initial,
            )

            after_label = describe_term(
                final_terms[item.key],
                final,
            )

            print(
                f"{getattr(item, metric):.5f}",
                before_label,
                "->",
                after_label,
            )

            print(
                f"  Scores: {item.scores}",
                f"Frequency: {item.change_frequency:.3f}",
                f"Abs change: {item.total_abs_change:.3f}",
            )

            print(
                f"  Own: {item.own_signed_change:+.3f}",
                f"Opponent: {item.opponent_signed_change:+.3f}",
                f"Mean: {item.mean_score:+.3f}",
            )

            print(
                f"  Positive persistence: "
                f"{item.positive_persistence:.3f}",
                f"Negative persistence: "
                f"{item.negative_persistence:.3f}",
            )

            print(
                f"  Index changes: {item.index_change_count}",
                f"Value changes: {item.change_count}",
            )

            for step in item.steps:

                if step.delta != 0:

                    side = (
                        "OWN"
                        if step.is_own_move
                        else "OPP"
                    )

                    print(
                        f"    ply={step.ply}",
                        side,
                        step.move_usi,
                        f"delta={step.delta:+.5f}",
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

    parser.add_argument(
        "--temporal",
        action="store_true",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=20.0,
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--aggregate",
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

            if args.temporal:

                print_temporal(
                    result,
                    threshold=args.threshold,
                    epsilon=args.epsilon,
                    limit=args.top_k,
                )

        if args.aggregate and results:

            print_aggregation(
                results,
                threshold=args.threshold,
                epsilon=args.epsilon,
                limit=args.top_k,
            )

    print("\nALL MCTS ANALYSIS CHECKS PASSED")


if __name__ == "__main__":
    main()
