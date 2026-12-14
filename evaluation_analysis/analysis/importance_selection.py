from __future__ import annotations

from dataclasses import dataclass

from evaluation_analysis.analysis.immediate_change import (
    ImmediateChangeResult,
    TermChange,
)

from evaluation_analysis.analysis.current_contribution import (
    CurrentContributionResult,
    TermContribution,
)

from evaluation_analysis.analysis.variation_aggregation import (
    VariationAggregationResult,
    AggregatedTermStats,
)


@dataclass(frozen=True)
class SelectionReason:
    ranking_id: str
    metric: str
    rank: int
    value: float


@dataclass(frozen=True)
class SelectedEvaluationTerm:
    key: tuple
    family: str

    immediate: TermChange | None
    current: TermContribution
    future: AggregatedTermStats

    reasons: tuple[SelectionReason, ...]

    @property
    def selection_count(self) -> int:
        return len(self.reasons)

    @property
    def immediate_delta(self) -> float:
        if self.immediate is None:
            return 0.0

        return self.immediate.delta

    @property
    def current_score(self) -> float:
        return self.current.score


@dataclass(frozen=True)
class ImportanceSelectionResult:
    evaluator: str
    perspective: int

    top_k: int
    total_terms: int

    selected: tuple[SelectedEvaluationTerm, ...]

    material_delta: float
    material_score: float
    future_material_delta: float

    @property
    def selected_count(self) -> int:
        return len(self.selected)

    @property
    def selection_ratio(self) -> float:
        return self.selected_count / max(
            1, self.total_terms
        )

    def by_ranking(
        self,
        ranking_id: str,
    ) -> list[SelectedEvaluationTerm]:

        items = [
            (reason.rank, term)
            for term in self.selected
            for reason in term.reasons
            if reason.ranking_id == ranking_id
        ]

        items.sort(key=lambda item: item[0])

        return [
            term for _, term in items
        ]


FUTURE_RANKINGS = (
    ("R05", "change_frequency"),
    ("R06", "mean_abs_change"),
    ("R07", "own_mean_abs_change"),
    ("R08", "opponent_mean_abs_change"),
    ("R09", "positive_persistence"),
    ("R10", "negative_persistence"),
    ("R11", "positive_strength"),
    ("R12", "negative_strength"),
)


def select_important_terms(
    immediate: ImmediateChangeResult,
    current: CurrentContributionResult,
    future: VariationAggregationResult,
    top_k: int = 5,
) -> ImportanceSelectionResult:

    if top_k <= 0:
        raise ValueError("Invalid top_k")

    if not (
        immediate.evaluator
        == current.evaluator
        == future.evaluator
    ):
        raise ValueError("Different evaluators")

    if not (
        immediate.perspective
        == current.perspective
        == future.perspective
    ):
        raise ValueError("Different perspectives")

    immediate_map = {
        t.key: t
        for t in immediate.changes
    }

    current_map = {
        t.key: t
        for t in current.contributions
    }

    future_map = {
        t.key: t
        for t in future.terms
    }

    if len(immediate_map) != len(immediate.changes):
        raise ValueError("Duplicate immediate keys")

    if len(current_map) != len(current.contributions):
        raise ValueError("Duplicate current keys")

    if len(future_map) != len(future.terms):
        raise ValueError("Duplicate future keys")

    if current_map.keys() != future_map.keys():
        raise ValueError("Different term identities")

    if not immediate_map.keys() <= current_map.keys():
        raise ValueError("Unknown immediate term")

    # S1の評価項がすべて一致していることを確認
    for key, contribution in current_map.items():

        if key in immediate_map:

            if immediate_map[key].after != contribution.term:
                raise ValueError(
                    "Immediate/current term mismatch"
                )

        for evidence in future_map[key].evidence:

            if (
                evidence.stats.initial_score
                != contribution.score
            ):
                raise ValueError(
                    "Current/future score mismatch"
                )

            if (
                evidence.stats.steps
                and evidence.stats.steps[0].before
                != contribution.term
            ):
                raise ValueError(
                    "Current/future term mismatch"
                )

    reasons: dict[
        tuple,
        list[SelectionReason],
    ] = {}

    def register(
        ranking_id,
        metric,
        candidates,
    ):

        for rank, (key, value) in enumerate(
            candidates[:top_k],
            start=1,
        ):

            reasons.setdefault(key, []).append(
                SelectionReason(
                    ranking_id=ranking_id,
                    metric=metric,
                    rank=rank,
                    value=float(value),
                )
            )

    # --------------------------------------------------
    # R01 / R02: 即時変化
    # --------------------------------------------------

    positive = sorted(
        (
            (t.key, t.delta)
            for t in immediate.changes
            if t.delta > 0
        ),
        key=lambda item: (-item[1], item[0]),
    )

    negative = sorted(
        (
            (t.key, t.delta)
            for t in immediate.changes
            if t.delta < 0
        ),
        key=lambda item: (item[1], item[0]),
    )

    register("R01", "delta", positive)
    register("R02", "delta", negative)

    # --------------------------------------------------
    # R03 / R04: 現在の貢献度
    # --------------------------------------------------

    positive = sorted(
        (
            (t.key, t.score)
            for t in current.contributions
            if t.score > 0
        ),
        key=lambda item: (-item[1], item[0]),
    )

    negative = sorted(
        (
            (t.key, t.score)
            for t in current.contributions
            if t.score < 0
        ),
        key=lambda item: (item[1], item[0]),
    )

    register("R03", "score", positive)
    register("R04", "score", negative)

    # --------------------------------------------------
    # R05 - R12: 将来変化と持続性
    # --------------------------------------------------

    for ranking_id, metric in FUTURE_RANKINGS:

        ranked = future.ranked(
            metric=metric,
        )

        candidates = [
            (term.key, getattr(term, metric))
            for term in ranked
            if getattr(term, metric) > 0
        ]

        register(
            ranking_id,
            metric,
            candidates,
        )

    # --------------------------------------------------
    # 同一評価項の統合
    # --------------------------------------------------

    selected = tuple(
        SelectedEvaluationTerm(
            key=key,
            family=current_map[key].family,
            immediate=immediate_map.get(key),
            current=current_map[key],
            future=future_map[key],
            reasons=tuple(term_reasons),
        )
        for key, term_reasons in reasons.items()
    )

    return ImportanceSelectionResult(
        evaluator=current.evaluator,
        perspective=current.perspective,
        top_k=top_k,
        total_terms=len(current_map),
        selected=selected,
        material_delta=immediate.material_delta,
        material_score=current.material_score,
        future_material_delta=future.material_delta,
    )
