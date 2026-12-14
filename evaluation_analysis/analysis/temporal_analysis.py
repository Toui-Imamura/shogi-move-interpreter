from __future__ import annotations

import math
from dataclasses import dataclass

from evaluation_analysis.evaluators.evaluation_terms import (
    EvaluationTerm,
    perspective_sign,
)

from evaluation_analysis.search.variation_evaluation import (
    EvaluatedVariation,
)


@dataclass(frozen=True)
class TemporalStep:
    ply: int
    move_usi: str
    mover: int
    is_own_move: bool

    before: EvaluationTerm
    after: EvaluationTerm

    before_score: float
    after_score: float

    @property
    def delta(self) -> float:
        return self.after_score - self.before_score

    @property
    def index_changed(self) -> bool:
        return self.before.indices != self.after.indices

    @property
    def metadata_changed(self) -> bool:
        return self.before.metadata != self.after.metadata


@dataclass(frozen=True)
class TermTemporalStats:
    key: tuple
    family: str

    scores: tuple[float, ...]
    steps: tuple[TemporalStep, ...]

    epsilon: float
    threshold: float

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def change_count(self) -> int:
        return sum(
            abs(s.delta) > self.epsilon
            for s in self.steps
        )

    @property
    def change_frequency(self) -> float:
        return self.change_count / max(1, self.length)

    @property
    def index_change_count(self) -> int:
        return sum(
            s.index_changed for s in self.steps
        )

    @property
    def metadata_change_count(self) -> int:
        return sum(
            s.metadata_changed for s in self.steps
        )

    @property
    def total_abs_change(self) -> float:
        return sum(
            abs(s.delta) for s in self.steps
        )

    @property
    def mean_abs_change(self) -> float:
        return self.total_abs_change / max(1, self.length)

    @property
    def own_steps(self) -> tuple[TemporalStep, ...]:
        return tuple(
            s for s in self.steps if s.is_own_move
        )

    @property
    def opponent_steps(self) -> tuple[TemporalStep, ...]:
        return tuple(
            s for s in self.steps if not s.is_own_move
        )

    @property
    def own_signed_change(self) -> float:
        return sum(s.delta for s in self.own_steps)

    @property
    def opponent_signed_change(self) -> float:
        return sum(s.delta for s in self.opponent_steps)

    @property
    def own_abs_change(self) -> float:
        return sum(abs(s.delta) for s in self.own_steps)

    @property
    def opponent_abs_change(self) -> float:
        return sum(abs(s.delta) for s in self.opponent_steps)

    @property
    def own_change_frequency(self) -> float:
        steps = self.own_steps

        return sum(
            abs(s.delta) > self.epsilon for s in steps
        ) / max(1, len(steps))

    @property
    def opponent_change_frequency(self) -> float:
        steps = self.opponent_steps

        return sum(
            abs(s.delta) > self.epsilon for s in steps
        ) / max(1, len(steps))

    @property
    def initial_score(self) -> float:
        return self.scores[0]

    @property
    def final_score(self) -> float:
        return self.scores[-1]

    @property
    def net_change(self) -> float:
        return self.final_score - self.initial_score

    @property
    def mean_score(self) -> float:
        return sum(self.scores) / len(self.scores)

    @property
    def mean_abs_score(self) -> float:
        return sum(
            abs(v) for v in self.scores
        ) / len(self.scores)

    @property
    def positive_persistence(self) -> float:
        return sum(
            v > self.threshold for v in self.scores
        ) / len(self.scores)

    @property
    def negative_persistence(self) -> float:
        return sum(
            v < -self.threshold for v in self.scores
        ) / len(self.scores)

    @staticmethod
    def _longest_run(flags) -> int:
        current = 0
        longest = 0

        for flag in flags:
            current = current + 1 if flag else 0
            longest = max(longest, current)

        return longest

    @property
    def longest_positive_run(self) -> int:
        return self._longest_run(
            v > self.threshold for v in self.scores
        )

    @property
    def longest_negative_run(self) -> int:
        return self._longest_run(
            v < -self.threshold for v in self.scores
        )


@dataclass(frozen=True)
class TemporalAnalysisResult:
    evaluator: str
    perspective: int

    moves: tuple[str, ...]
    visits: int
    search_value: float

    terms: tuple[TermTemporalStats, ...]

    material_scores: tuple[float, ...]

    @property
    def length(self) -> int:
        return len(self.moves)

    @property
    def material_delta(self) -> float:
        return (
            self.material_scores[-1]
            - self.material_scores[0]
        )

    @property
    def total_delta(self) -> float:
        return (
            sum(t.net_change for t in self.terms)
            + self.material_delta
        )

    def ranked(
        self,
        metric: str = "mean_abs_change",
        limit: int | None = None,
        family: str | None = None,
    ) -> list[TermTemporalStats]:

        allowed = {
            "change_count",
            "change_frequency",
            "index_change_count",
            "metadata_change_count",
            "total_abs_change",
            "mean_abs_change",
            "own_abs_change",
            "opponent_abs_change",
            "own_change_frequency",
            "opponent_change_frequency",
            "mean_score",
            "mean_abs_score",
            "positive_persistence",
            "negative_persistence",
            "longest_positive_run",
            "longest_negative_run",
            "net_change",
        }

        if metric not in allowed:
            raise ValueError(f"Invalid metric: {metric}")

        if limit is not None and limit < 0:
            raise ValueError("Invalid limit")

        items = [
            t for t in self.terms
            if family is None or t.family == family
        ]

        items.sort(
            key=lambda t: getattr(t, metric),
            reverse=True,
        )

        return items[:limit]


def analyze_temporal(
    variation: EvaluatedVariation,
    epsilon: float = 0.0,
    threshold: float = 20.0,
) -> TemporalAnalysisResult:

    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Invalid epsilon")

    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid threshold")

    positions = variation.positions

    if not positions:
        raise ValueError("Empty variation")

    if len(positions) != len(variation.moves) + 1:
        raise ValueError("Variation length mismatch")

    if variation.visits <= 0:
        raise ValueError("Invalid visits")

    perspective = variation.perspective
    sign = perspective_sign(perspective)

    maps = [
        p.evaluation.term_map()
        for p in positions
    ]

    keys = maps[0].keys()

    for i, position in enumerate(positions):

        if position.ply != i:
            raise ValueError("Invalid ply")

        if position.evaluation.evaluator != variation.evaluator:
            raise ValueError("Different evaluators")

        if maps[i].keys() != keys:
            raise ValueError("Term identities do not match")

        if i > 0:

            if position.move_usi != variation.moves[i - 1]:
                raise ValueError("Move mismatch")

            if position.mover != positions[i - 1].evaluation.turn:
                raise ValueError("Mover mismatch")

    results = []

    for key in keys:

        terms = tuple(
            m[key] for m in maps
        )

        scores = tuple(
            t.contribution(perspective)
            for t in terms
        )

        steps = []

        for i in range(1, len(positions)):

            position = positions[i]

            steps.append(
                TemporalStep(
                    ply=position.ply,
                    move_usi=position.move_usi,
                    mover=position.mover,
                    is_own_move=(
                        position.mover == perspective
                    ),
                    before=terms[i - 1],
                    after=terms[i],
                    before_score=scores[i - 1],
                    after_score=scores[i],
                )
            )

        stats = TermTemporalStats(
            key=key,
            family=terms[0].family,
            scores=scores,
            steps=tuple(steps),
            epsilon=epsilon,
            threshold=threshold,
        )

        results.append(stats)

    result = TemporalAnalysisResult(
        evaluator=variation.evaluator,
        perspective=perspective,
        moves=variation.moves,
        visits=variation.visits,
        search_value=variation.search_value,
        terms=tuple(results),
        material_scores=tuple(
            sign * p.evaluation.material
            for p in positions
        ),
    )

    expected = (
        positions[-1].evaluation.board_score(perspective)
        - positions[0].evaluation.board_score(perspective)
    )

    if abs(result.total_delta - expected) > 1e-9:
        raise ValueError("Temporal reconstruction mismatch")

    return result
