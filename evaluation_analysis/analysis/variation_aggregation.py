from __future__ import annotations

from dataclasses import dataclass

from evaluation_analysis.analysis.temporal_analysis import (
    TemporalAnalysisResult,
    TermTemporalStats,
)


@dataclass(frozen=True)
class VariationTermEvidence:
    variation_index: int
    visits: int
    weight: float
    moves: tuple[str, ...]
    stats: TermTemporalStats


@dataclass(frozen=True)
class AggregatedTermStats:
    key: tuple
    family: str

    evidence: tuple[VariationTermEvidence, ...]

    def weighted(self, metric: str) -> float:
        return sum(
            e.weight * getattr(e.stats, metric)
            for e in self.evidence
        )

    @property
    def change_frequency(self) -> float:
        return self.weighted("change_frequency")

    @property
    def mean_abs_change(self) -> float:
        return self.weighted("mean_abs_change")

    @property
    def mean_score(self) -> float:
        return self.weighted("mean_score")

    @property
    def mean_abs_score(self) -> float:
        return self.weighted("mean_abs_score")

    @property
    def net_change(self) -> float:
        return self.weighted("net_change")

    @property
    def own_signed_change(self) -> float:
        return self.weighted("own_signed_change")

    @property
    def opponent_signed_change(self) -> float:
        return self.weighted("opponent_signed_change")

    @property
    def own_mean_abs_change(self) -> float:
        return sum(
            e.weight
            * e.stats.own_abs_change
            / max(1, len(e.stats.own_steps))
            for e in self.evidence
        )

    @property
    def opponent_mean_abs_change(self) -> float:
        return sum(
            e.weight
            * e.stats.opponent_abs_change
            / max(1, len(e.stats.opponent_steps))
            for e in self.evidence
        )

    @property
    def own_change_frequency(self) -> float:
        return self.weighted("own_change_frequency")

    @property
    def opponent_change_frequency(self) -> float:
        return self.weighted("opponent_change_frequency")

    @property
    def positive_persistence(self) -> float:
        return self.weighted("positive_persistence")

    @property
    def negative_persistence(self) -> float:
        return self.weighted("negative_persistence")

    @property
    def positive_strength(self) -> float:
        return sum(
            e.weight
            * sum(
                score
                for score in e.stats.scores
                if score > e.stats.threshold
            )
            / len(e.stats.scores)
            for e in self.evidence
        )

    @property
    def negative_strength(self) -> float:
        return sum(
            e.weight
            * sum(
                -score
                for score in e.stats.scores
                if score < -e.stats.threshold
            )
            / len(e.stats.scores)
            for e in self.evidence
        )

    @property
    def change_coverage(self) -> float:
        return sum(
            e.stats.change_count > 0
            for e in self.evidence
        ) / len(self.evidence)

    @property
    def weighted_change_coverage(self) -> float:
        return sum(
            e.weight
            for e in self.evidence
            if e.stats.change_count > 0
        )

    @property
    def positive_coverage(self) -> float:
        return sum(
            e.stats.positive_persistence > 0
            for e in self.evidence
        ) / len(self.evidence)

    @property
    def negative_coverage(self) -> float:
        return sum(
            e.stats.negative_persistence > 0
            for e in self.evidence
        ) / len(self.evidence)


@dataclass(frozen=True)
class VariationAggregationResult:
    evaluator: str
    perspective: int

    variation_count: int
    total_visits: int
    weights: tuple[float, ...]

    terms: tuple[AggregatedTermStats, ...]

    material_delta: float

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
    ) -> list[AggregatedTermStats]:

        allowed = {
            "change_frequency",
            "mean_abs_change",
            "mean_score",
            "mean_abs_score",
            "net_change",
            "own_signed_change",
            "opponent_signed_change",
            "own_mean_abs_change",
            "opponent_mean_abs_change",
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
        }

        if metric not in allowed:
            raise ValueError(f"Invalid metric: {metric}")

        if limit is not None and limit < 0:
            raise ValueError("Invalid limit")

        items = [
            t for t in self.terms
            if family is None or t.family == family
        ]

        def ranking_key(t):

            primary = getattr(t, metric)

            if metric in {
                "positive_persistence",
                "positive_coverage",
            }:
                secondary = t.positive_strength

            elif metric in {
                "negative_persistence",
                "negative_coverage",
            }:
                secondary = t.negative_strength

            else:
                secondary = t.mean_abs_change

            return primary, secondary

        items.sort(
            key=ranking_key,
            reverse=True,
        )

        return items[:limit]


def aggregate_variations(
    analyses: list[TemporalAnalysisResult],
) -> VariationAggregationResult:

    if not analyses:
        raise ValueError("Empty analyses")

    first = analyses[0]

    if any(a.visits <= 0 for a in analyses):
        raise ValueError("Invalid visits")

    if any(not a.moves for a in analyses):
        raise ValueError("Empty variation moves")

    # 同一ルート直下のVariationを二重集計しない。
    first_moves = [a.moves[0] for a in analyses]

    if len(set(first_moves)) != len(first_moves):
        raise ValueError("Duplicate root branch")

    total_visits = sum(a.visits for a in analyses)

    weights = tuple(
        a.visits / total_visits
        for a in analyses
    )

    maps = [
        {t.key: t for t in a.terms}
        for a in analyses
    ]

    keys = maps[0].keys()

    for a, term_map in zip(analyses, maps):

        if a.evaluator != first.evaluator:
            raise ValueError("Different evaluators")

        if a.perspective != first.perspective:
            raise ValueError("Different perspectives")

        if len(term_map) != len(a.terms):
            raise ValueError("Duplicate term keys")

        if term_map.keys() != keys:
            raise ValueError("Different term identities")

        if a.material_scores[0] != first.material_scores[0]:
            raise ValueError("Different initial material")

        for key in keys:

            reference = maps[0][key]
            current = term_map[key]

            if current.initial_score != reference.initial_score:
                raise ValueError("Different initial score")

            if current.threshold != reference.threshold:
                raise ValueError("Different thresholds")

            if current.epsilon != reference.epsilon:
                raise ValueError("Different epsilon")

            if current.family != reference.family:
                raise ValueError("Different term families")

            if current.steps[0].before != reference.steps[0].before:
                raise ValueError("Different initial terms")

    results = []

    for key in keys:

        evidence = tuple(
            VariationTermEvidence(
                variation_index=i + 1,
                visits=a.visits,
                weight=weights[i],
                moves=a.moves,
                stats=maps[i][key],
            )
            for i, a in enumerate(analyses)
        )

        results.append(
            AggregatedTermStats(
                key=key,
                family=maps[0][key].family,
                evidence=evidence,
            )
        )

    result = VariationAggregationResult(
        evaluator=first.evaluator,
        perspective=first.perspective,
        variation_count=len(analyses),
        total_visits=total_visits,
        weights=weights,
        terms=tuple(results),
        material_delta=sum(
            w * a.material_delta
            for w, a in zip(weights, analyses)
        ),
    )

    expected = sum(
        w * a.total_delta
        for w, a in zip(weights, analyses)
    )

    if abs(result.total_delta - expected) > 1e-8:
        raise ValueError(
            "Aggregation reconstruction mismatch"
        )

    return result
