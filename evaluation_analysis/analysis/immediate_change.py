from __future__ import annotations

from dataclasses import dataclass

from evaluation_analysis.evaluators.evaluation_terms import (
    EvaluationTerm,
    PositionEvaluation,
    perspective_sign,
)


@dataclass(frozen=True)
class TermChange:
    key: tuple
    before: EvaluationTerm
    after: EvaluationTerm

    perspective: int

    @property
    def before_score(self) -> float:
        return self.before.contribution(
            self.perspective
        )

    @property
    def after_score(self) -> float:
        return self.after.contribution(
            self.perspective
        )

    @property
    def delta(self) -> float:
        return self.after_score - self.before_score

    @property
    def metadata_changed(self) -> bool:
        return (
            self.before.metadata
            != self.after.metadata
        )

    @property
    def index_changed(self) -> bool:
        return (
            self.before.indices
            != self.after.indices
        )


@dataclass(frozen=True)
class ImmediateChangeResult:
    evaluator: str
    perspective: int
    changes: tuple[TermChange, ...]
    material_delta: float

    @property
    def total_delta(self) -> float:
        return (
            sum(c.delta for c in self.changes)
            + self.material_delta
        )

    def ranked_changes(self) -> list[TermChange]:
        return sorted(
            self.changes,
            key=lambda c: abs(c.delta),
            reverse=True,
        )


def analyze_immediate_change(
    before: PositionEvaluation,
    after: PositionEvaluation,
    perspective: int,
) -> ImmediateChangeResult:

    if before.evaluator != after.evaluator:
        raise ValueError("Different evaluators")

    a = before.term_map()
    b = after.term_map()

    if a.keys() != b.keys():
        raise ValueError("Term identities do not match")

    changes = []

    for key in a:
        change = TermChange(
            key=key,
            before=a[key],
            after=b[key],
            perspective=perspective,
        )

        if (
            change.delta != 0
            or change.index_changed
            or change.metadata_changed
        ):
            changes.append(change)

    material_delta = (
        perspective_sign(perspective)
        * (after.material - before.material)
    )

    result = ImmediateChangeResult(
        evaluator=before.evaluator,
        perspective=perspective,
        changes=tuple(changes),
        material_delta=material_delta,
    )

    expected = (
        after.board_score(perspective)
        - before.board_score(perspective)
    )

    if abs(result.total_delta - expected) > 1e-9:
        raise ValueError("Delta reconstruction mismatch")

    return result
