from __future__ import annotations

from collections import Counter

from evaluation_analysis.analysis.importance_selection import (
    ImportanceSelectionResult,
)

from evaluation_analysis.evaluators.evaluation_terms import (
    PositionEvaluation,
)

from evaluation_analysis.evaluators.term_decoder import (
    describe_term,
)

from evaluation_analysis.search.variation_evaluation import (
    EvaluatedVariation,
)


RANKING_LABELS = {
    "R01": "IMMEDIATE POSITIVE",
    "R02": "IMMEDIATE NEGATIVE",
    "R03": "CURRENT POSITIVE",
    "R04": "CURRENT NEGATIVE",
    "R05": "CHANGE FREQUENCY",
    "R06": "MEAN ABSOLUTE CHANGE",
    "R07": "OWN MOVE CHANGE",
    "R08": "OPPONENT MOVE CHANGE",
    "R09": "POSITIVE PERSISTENCE",
    "R10": "NEGATIVE PERSISTENCE",
    "R11": "POSITIVE STRENGTH",
    "R12": "NEGATIVE STRENGTH",
}


def print_importance_report(
    selection: ImportanceSelectionResult,
    before: PositionEvaluation,
    after: PositionEvaluation,
    variations: list[EvaluatedVariation],
) -> None:

    before_terms = before.term_map()
    after_terms = after.term_map()

    print("\n===== IMPORTANT TERM SELECTION =====")

    print("Evaluator:", selection.evaluator)
    print("Perspective:", selection.perspective)
    print("Top K:", selection.top_k)
    print("Total terms:", selection.total_terms)
    print("Selected terms:", selection.selected_count)
    print(
        "Selection ratio:",
        f"{selection.selection_ratio:.4%}",
    )

    print(
        "Selected families:",
        dict(Counter(
            term.family
            for term in selection.selected
        )),
    )

    print(
        "Material delta:",
        selection.material_delta,
    )

    print(
        "Material score:",
        selection.material_score,
    )

    print(
        "Future material delta:",
        selection.future_material_delta,
    )

    # --------------------------------------------------
    # Ranking summaries
    # --------------------------------------------------

    for ranking_id, label in RANKING_LABELS.items():

        print(f"\n--- {ranking_id}: {label} ---")

        for item in selection.by_ranking(ranking_id):

            reason = next(
                r for r in item.reasons
                if r.ranking_id == ranking_id
            )

            term_label = describe_term(
                after_terms[item.key],
                after,
            )

            print(
                f"Rank={reason.rank}",
                f"Value={reason.value:+.5f}",
                item.key,
                term_label,
            )

    # --------------------------------------------------
    # Unique selected terms
    # --------------------------------------------------

    print("\n===== UNIQUE SELECTED TERMS =====")

    for number, item in enumerate(
        selection.selected,
        start=1,
    ):

        print(f"\nTERM {number}")
        print("Key:", item.key)
        print("Family:", item.family)

        before_term = before_terms[item.key]
        after_term = after_terms[item.key]

        print(
            "S0:",
            describe_term(before_term, before),
        )

        print(
            "S1:",
            describe_term(after_term, after),
        )

        print(
            "S0 score:",
            before_term.contribution(
                selection.perspective
            ),
        )

        print("S1 score:", item.current_score)
        print("Immediate delta:", item.immediate_delta)

        print(
            "Reasons:",
            ", ".join(
                f"{r.ranking_id}#{r.rank}"
                for r in item.reasons
            ),
        )

        future = item.future

        print(
            "Change frequency:",
            future.change_frequency,
        )

        print(
            "Mean absolute change:",
            future.mean_abs_change,
        )

        print(
            "Own mean absolute change:",
            future.own_mean_abs_change,
        )

        print(
            "Opponent mean absolute change:",
            future.opponent_mean_abs_change,
        )

        print(
            "Own signed change:",
            future.own_signed_change,
        )

        print(
            "Opponent signed change:",
            future.opponent_signed_change,
        )

        print(
            "Positive persistence:",
            future.positive_persistence,
        )

        print(
            "Negative persistence:",
            future.negative_persistence,
        )

        print(
            "Positive strength:",
            future.positive_strength,
        )

        print(
            "Negative strength:",
            future.negative_strength,
        )

        print(
            "Change coverage:",
            future.change_coverage,
        )

        print(
            "Weighted change coverage:",
            future.weighted_change_coverage,
        )

        # ----------------------------------------------
        # Variation evidence
        # ----------------------------------------------

        for evidence in future.evidence:

            variation = variations[
                evidence.variation_index - 1
            ]

            stats = evidence.stats

            print(
                f"  V{evidence.variation_index}",
                f"visits={evidence.visits}",
                f"weight={evidence.weight:.5f}",
            )

            print("    Moves:", evidence.moves)
            print("    Scores:", stats.scores)

            for step in stats.steps:

                if not (
                    step.delta != 0
                    or step.index_changed
                    or step.metadata_changed
                ):
                    continue

                previous = variation.positions[
                    step.ply - 1
                ].evaluation

                current = variation.positions[
                    step.ply
                ].evaluation

                side = (
                    "OWN"
                    if step.is_own_move
                    else "OPP"
                )

                print(
                    f"    PLY={step.ply}",
                    side,
                    step.move_usi,
                    f"delta={step.delta:+.5f}",
                )

                print(
                    "      Before:",
                    describe_term(
                        step.before,
                        previous,
                    ),
                    f"score={step.before_score:+.5f}",
                )

                print(
                    "      After:",
                    describe_term(
                        step.after,
                        current,
                    ),
                    f"score={step.after_score:+.5f}",
                )
