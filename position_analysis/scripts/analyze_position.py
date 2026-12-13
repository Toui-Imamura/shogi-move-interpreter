from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cshogi

from position_analysis.features.constants import (
    FEATURE_LABELS,
)

from position_analysis.inference.evaluator import (
    PositionEvaluator,
    DEFAULT_MODEL,
)

from position_analysis.inference.feature_ablation import (
    FeatureAblation,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--sfen",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--moves",
        nargs="*",
        default=[],
    )

    parser.add_argument(
        "--baseline",
        choices=["zero", "mean"],
        default="zero",
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    board = cshogi.Board()

    if args.sfen is not None:
        board.set_sfen(args.sfen)

    for usi in args.moves:

        move = board.move_from_usi(usi)

        if not board.is_legal(move):
            raise ValueError(
                f"Illegal move: {usi}"
            )

        board.push(move)

    evaluator = PositionEvaluator(
        args.model,
        device=args.device,
    )

    analyzer = FeatureAblation(evaluator)

    result = analyzer.analyze_board(
        board,
        baseline=args.baseline,
    )

    print("===== POSITION =====")
    print(board)
    print("SFEN:", board.sfen())

    print(
        "Perspective:",
        "BLACK" if board.turn == cshogi.BLACK
        else "WHITE",
    )

    print("\n===== MODEL =====")
    print("Model:", args.model)
    print("Architecture:", evaluator.architecture)
    print("Best epoch:", evaluator.best_epoch)
    print("Baseline:", args.baseline)

    print("\n===== EVALUATION =====")
    print(
        f"Score: {result.original_score:+.4f}"
    )

    print("\n===== FEATURE ABLATION =====")

    print(
        f"{'Feature':8s}"
        f"{'Value':>12s}"
        f"{'Baseline':>12s}"
        f"{'Ablated':>14s}"
        f"{'Contribution':>15s}"
    )

    for item in result.ranked():

        print(
            f"{item.feature_id:8s}"
            f"{item.feature_value:12.4f}"
            f"{item.baseline_value:12.4f}"
            f"{item.ablated_score:14.4f}"
            f"{item.contribution:15.4f}"
            f"  {FEATURE_LABELS[item.feature_id]}"
        )

    print("\n===== CONTRIBUTION SUMMARY =====")

    positive = sum(
        item.contribution
        for item in result.contributions
        if item.contribution > 0
    )

    negative = sum(
        item.contribution
        for item in result.contributions
        if item.contribution < 0
    )

    print(f"Positive sum: {positive:+.4f}")
    print(f"Negative sum: {negative:+.4f}")
    print(f"Total sum: {positive + negative:+.4f}")
    print(f"Model score: {result.original_score:+.4f}")

    print(
        "Note: Contributions are not necessarily additive."
    )


if __name__ == "__main__":
    main()
