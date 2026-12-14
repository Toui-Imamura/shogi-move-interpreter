from __future__ import annotations

from dataclasses import dataclass

from evaluation_analysis.evaluators.evaluation_terms import (
    EvaluationTerm,
    PositionEvaluation,
    perspective_sign,
)


@dataclass(frozen=True)
class TermContribution:
    term: EvaluationTerm
    perspective: int

    @property
    def key(self) -> tuple:
        return self.term.key

    @property
    def family(self) -> str:
        return self.term.family

    @property
    def score(self) -> float:
        return self.term.contribution(
            self.perspective
        )

    @property
    def magnitude(self) -> float:
        return abs(self.score)


@dataclass(frozen=True)
class CurrentContributionResult:
    evaluator: str
    perspective: int

    contributions: tuple[TermContribution, ...]

    material_score: float

    @property
    def total_score(self) -> float:
        return (
            sum(
                c.score
                for c in self.contributions
            )
            + self.material_score
        )

    @property
    def positive_sum(self) -> float:
        return sum(
            c.score
            for c in self.contributions
            if c.score > 0
        )

    @property
    def negative_sum(self) -> float:
        return sum(
            c.score
            for c in self.contributions
            if c.score < 0
        )

    def ranked(
        self,
        family: str | None = None,
        direction: str = "absolute",
        limit: int | None = None,
    ) -> list[TermContribution]:

        if limit is not None and limit < 0:
            raise ValueError("Invalid limit")

        items = [
            c
            for c in self.contributions
            if family is None
            or c.family == family
        ]

        if direction == "positive":
            items = [
                c for c in items
                if c.score > 0
            ]

            items.sort(
                key=lambda c: c.score,
                reverse=True,
            )

        elif direction == "negative":
            items = [
                c for c in items
                if c.score < 0
            ]

            items.sort(
                key=lambda c: c.score
            )

        elif direction == "absolute":
            items.sort(
                key=lambda c: c.magnitude,
                reverse=True,
            )

        else:
            raise ValueError(
                f"Invalid direction: {direction}"
            )

        return items[:limit]

    def family_scores(self) -> dict[str, float]:
        result = {}

        for c in self.contributions:
            result[c.family] = (
                result.get(c.family, 0.0)
                + c.score
            )

        return result


def analyze_current_contribution(
    position: PositionEvaluation,
    perspective: int,
) -> CurrentContributionResult:

    sign = perspective_sign(perspective)

    contributions = tuple(
        TermContribution(
            term=term,
            perspective=perspective,
        )
        for term in position.terms
    )

    result = CurrentContributionResult(
        evaluator=position.evaluator,
        perspective=perspective,
        contributions=contributions,
        material_score=(
            sign * position.material
        ),
    )

    expected = position.board_score(
        perspective
    )

    if abs(result.total_score - expected) > 1e-9:
        raise ValueError(
            "Contribution reconstruction mismatch"
        )

    return result
