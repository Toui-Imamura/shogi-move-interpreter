from __future__ import annotations

import json

from pathlib import Path

import cshogi

from evaluation_analysis.evaluators.term_decoder import (
    describe_term,
)

from evaluation_analysis.evaluators.bona_piece import (
    square_to_usi,
)


SCHEMA_VERSION = "1.0"


FUTURE_METRICS = (
    "change_frequency",
    "mean_abs_change",
    "mean_score",
    "mean_abs_score",
    "net_change",
    "own_mean_abs_change",
    "opponent_mean_abs_change",
    "own_signed_change",
    "opponent_signed_change",
    "own_change_frequency",
    "opponent_change_frequency",
    "positive_persistence",
    "negative_persistence",
    "positive_strength",
    "negative_strength",
    "change_coverage",
    "weighted_change_coverage",
    "positive_coverage",
    "negative_coverage",
)


PIECE_NAMES = {
    0: "none",
    1: "pawn",
    2: "lance",
    3: "knight",
    4: "silver",
    5: "bishop",
    6: "rook",
    7: "gold",
    8: "king",
    9: "promoted_pawn",
    10: "promoted_lance",
    11: "promoted_knight",
    12: "promoted_silver",
    13: "horse",
    14: "dragon",
}


def color_name(color):

    if color == cshogi.BLACK:
        return "black"

    if color == cshogi.WHITE:
        return "white"

    raise ValueError(f"Invalid color: {color}")


def square_label(square):

    if square is None:
        return None

    return square_to_usi(square)


def square_labels(squares):

    return [
        square_to_usi(square)
        for square in sorted(squares)
    ]


def term_payload(term, position, perspective):

    return {
        "label": describe_term(
            term,
            position,
        ),
        "indices": list(term.indices),
        "metadata": dict(term.metadata),
        "score": term.contribution(
            perspective
        ),
    }


def position_score_payload(
    position,
    perspective,
):

    scores = [
        term.contribution(perspective)
        for term in position.terms
    ]

    return {
        "board_score": position.board_score(
            perspective
        ),
        "material_score": (
            position.material
            if perspective == cshogi.BLACK
            else -position.material
        ),
        "positive_term_sum": sum(
            score for score in scores
            if score > 0
        ),
        "negative_term_sum": sum(
            score for score in scores
            if score < 0
        ),
        "static_eval_side_to_move": (
            position.static_eval
        ),
        "turn": color_name(position.turn),
    }


def build_evaluation_payload(
    selection,
    before,
    after,
    variations,
    aggregation,
):

    perspective = selection.perspective

    before_terms = before.term_map()
    after_terms = after.term_map()

    selected_terms = []

    for item in selection.selected:

        future = item.future

        evidence_payload = []

        for evidence in future.evidence:

            variation = variations[
                evidence.variation_index - 1
            ]

            stats = evidence.stats

            changes = []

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

                changes.append({
                    "ply": step.ply,
                    "move": step.move_usi,
                    "mover": color_name(
                        step.mover
                    ),
                    "is_own_move": (
                        step.is_own_move
                    ),
                    "before": term_payload(
                        step.before,
                        previous,
                        perspective,
                    ),
                    "after": term_payload(
                        step.after,
                        current,
                        perspective,
                    ),
                    "delta": step.delta,
                    "index_changed": (
                        step.index_changed
                    ),
                    "metadata_changed": (
                        step.metadata_changed
                    ),
                })

            evidence_payload.append({
                "variation_id": (
                    evidence.variation_index
                ),
                "visits": evidence.visits,
                "weight": evidence.weight,
                "scores": list(stats.scores),
                "change_frequency": (
                    stats.change_frequency
                ),
                "mean_abs_change": (
                    stats.mean_abs_change
                ),
                "net_change": stats.net_change,
                "positive_persistence": (
                    stats.positive_persistence
                ),
                "negative_persistence": (
                    stats.negative_persistence
                ),
                "changes": changes,
            })

        selected_terms.append({
            "key": list(item.key),
            "family": item.family,

            "before": term_payload(
                before_terms[item.key],
                before,
                perspective,
            ),

            "after": term_payload(
                after_terms[item.key],
                after,
                perspective,
            ),

            "immediate_delta": (
                item.immediate_delta
            ),

            "future_metrics": {
                metric: getattr(
                    future, metric
                )
                for metric in FUTURE_METRICS
            },

            "selection_reasons": [
                {
                    "ranking_id": reason.ranking_id,
                    "metric": reason.metric,
                    "rank": reason.rank,
                    "value": reason.value,
                }
                for reason in item.reasons
            ],

            "variation_evidence": (
                evidence_payload
            ),
        })

    return {
        "evaluator": selection.evaluator,
        "perspective": color_name(
            perspective
        ),

        "total_terms": selection.total_terms,
        "selected_count": selection.selected_count,
        "selection_ratio": selection.selection_ratio,
        "top_k": selection.top_k,

        "before": position_score_payload(
            before,
            perspective,
        ),

        "after": position_score_payload(
            after,
            perspective,
        ),

        "immediate_total_delta": (
            after.board_score(perspective)
            - before.board_score(perspective)
        ),

        "material_delta": selection.material_delta,
        "material_score": selection.material_score,
        "future_material_delta": (
            selection.future_material_delta
        ),

        "future_total_delta": (
            aggregation.total_delta
        ),

        "variation_scores": [
            {
                "variation_id": i,
                "positions": [
                    {
                        "ply": p.ply,
                        "move": p.move_usi,
                        "board_score": (
                            p.evaluation.board_score(
                                perspective
                            )
                        ),
                    }
                    for p in variation.positions
                ],
            }
            for i, variation in enumerate(
                variations,
                start=1,
            )
        ],

        "selected_terms": selected_terms,
    }


def piece_payload(piece):

    if piece is None:
        return None

    return {
        "square": square_label(piece.square),
        "color": color_name(piece.color),
        "piece_type": PIECE_NAMES[
            piece.piece_type
        ],

        "attacks": square_labels(
            piece.attacks
        ),

        "movement_targets": square_labels(
            piece.movement_targets
        ),

        "supporters": square_labels(
            piece.supporters
        ),

        "attackers": square_labels(
            piece.attackers
        ),

        "own_king_distance": (
            piece.own_king_distance
        ),

        "opponent_king_distance": (
            piece.opponent_king_distance
        ),
    }


def piece_change_payload(change):

    return {
        "before": piece_payload(
            change.before
        ),
        "after": piece_payload(
            change.after
        ),
        "added_attacks": square_labels(
            change.added_attacks
        ),
        "removed_attacks": square_labels(
            change.removed_attacks
        ),
        "added_movement_targets": square_labels(
            change.added_movement_targets
        ),
        "removed_movement_targets": square_labels(
            change.removed_movement_targets
        ),
    }


def build_geometry_payload(result):

    transition = result.transition

    return {
        "move": transition.move_usi,
        "mover": color_name(
            transition.mover
        ),
        "sfen_before": transition.sfen_before,
        "sfen_after": transition.sfen_after,

        "is_capture": transition.is_capture,
        "is_promotion": transition.is_promotion,
        "is_drop": transition.is_drop,

        "moved_piece": piece_change_payload(
            result.moved_piece
        ),

        "captured_piece": piece_payload(
            result.captured_piece
        ),

        "other_piece_changes": [
            piece_change_payload(change)
            for change in result.other_piece_changes
        ],

        "square_effect_changes": [
            {
                "square": square_label(
                    change.square
                ),
                "black_before": change.black_before,
                "black_after": change.black_after,
                "black_delta": change.black_delta,
                "white_before": change.white_before,
                "white_after": change.white_after,
                "white_delta": change.white_delta,
            }
            for change in result.square_effect_changes
        ],

        "relative_piece_changes": [
            {
                "square": square_label(
                    change.square
                ),
                "color": color_name(
                    change.color
                ),
                "piece_type": PIECE_NAMES[
                    change.piece_type
                ],
                "distance_before": (
                    change.distance_before
                ),
                "distance_after": (
                    change.distance_after
                ),
                "offset_before": (
                    change.offset_before
                ),
                "offset_after": (
                    change.offset_after
                ),
            }
            for change in result.relative_piece_changes
        ],
    }


def build_future_geometry_payload(results):

    return [
        {
            "variation_id": i,
            "visits": result.visits,
            "steps": [
                {
                    "ply": step.ply,
                    "is_own_move": step.is_own_move,
                    "geometry": build_geometry_payload(
                        step.geometry
                    ),
                }
                for step in result.steps
            ],
        }
        for i, result in enumerate(
            results,
            start=1,
        )
    ]


def save_analysis_payload(payload, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    return path
