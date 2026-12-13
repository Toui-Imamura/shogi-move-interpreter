from __future__ import annotations

import argparse
import json
from pathlib import Path

import cshogi
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_INPUT = Path(
    "position_analysis/data/raw/suisho/nyugyoku"
)

DEFAULT_OUTPUT = Path(
    "position_analysis/data/statistics/suisho"
)

PERCENTILES = [
    0, 0.1, 1, 5, 10, 25,
    50, 75, 90, 95, 99, 99.9, 100,
]

CLIP_THRESHOLDS = [
    500, 1000, 1500, 2000, 3000,
    4000, 5000, 7500, 10000, 15000,
    20000, 30000,
]

SCALE_VALUES = [
    100, 500, 1000, 2000, 3000,
    5000, 10000,
]


def describe_scores(
    scores: np.ndarray,
) -> dict:

    if len(scores) == 0:
        return {"count": 0}

    scores = scores.astype(
        np.float64,
        copy=False,
    )

    return {
        "count": int(len(scores)),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "min": float(scores.min()),
        "max": float(scores.max()),
        "median": float(np.median(scores)),
        "mean_absolute": float(
            np.abs(scores).mean()
        ),
        "positive_ratio": float(
            np.mean(scores > 0)
        ),
        "negative_ratio": float(
            np.mean(scores < 0)
        ),
        "zero_ratio": float(
            np.mean(scores == 0)
        ),
        "percentiles": {
            str(p): float(v)
            for p, v in zip(
                PERCENTILES,
                np.percentile(
                    scores,
                    PERCENTILES,
                ),
            )
        },
        "absolute_percentiles": {
            str(p): float(v)
            for p, v in zip(
                PERCENTILES,
                np.percentile(
                    np.abs(scores),
                    PERCENTILES,
                ),
            )
        },
    }


def print_statistics(
    name: str,
    stats: dict,
) -> None:

    print(f"\n===== {name} =====")

    if stats["count"] == 0:
        print("No records")
        return

    for key in [
        "count",
        "mean",
        "std",
        "min",
        "max",
        "median",
        "mean_absolute",
    ]:
        print(
            f"{key:20s}: "
            f"{stats[key]:15,.4f}"
        )

    print("\nSigned percentiles:")

    for p, value in stats[
        "percentiles"
    ].items():
        print(f"{p:>6s}%: {value:12.3f}")

    print("\nAbsolute percentiles:")

    for p, value in stats[
        "absolute_percentiles"
    ].items():
        print(f"{p:>6s}%: {value:12.3f}")


def score_frequencies(
    scores: np.ndarray,
    output: Path,
) -> list[dict]:

    values, counts = np.unique(
        scores,
        return_counts=True,
    )

    table = np.column_stack(
        [values, counts]
    )

    np.savetxt(
        output / "score_frequencies.csv",
        table,
        fmt="%d",
        delimiter=",",
        header="score,count",
        comments="",
    )

    order = np.argsort(counts)[::-1][:30]

    print("\n===== MOST FREQUENT SCORES =====")

    result = []

    for index in order:

        score = int(values[index])
        count = int(counts[index])
        ratio = count / len(scores)

        print(
            f"score={score:7d} "
            f"count={count:10,d} "
            f"ratio={ratio*100:8.4f}%"
        )

        result.append({
            "score": score,
            "count": count,
            "ratio": ratio,
        })

    return result


def analyze_clipping(
    scores: np.ndarray,
) -> list[dict]:

    if len(scores) == 0:
        return []

    scores = scores.astype(
        np.float64,
        copy=False,
    )

    absolute = np.abs(scores)

    original_std = scores.std()

    results = []

    print("\n===== CLIPPING COMPARISON =====")

    print(
        f"{'threshold':>10s} "
        f"{'affected%':>10s} "
        f"{'std':>12s} "
        f"{'MAE':>12s} "
        f"{'RMSE':>12s} "
        f"{'var kept%':>12s}"
    )

    for threshold in CLIP_THRESHOLDS:

        clipped = np.clip(
            scores,
            -threshold,
            threshold,
        )

        difference = scores - clipped

        affected = float(
            np.mean(absolute > threshold)
        )

        mae = float(
            np.mean(np.abs(difference))
        )

        rmse = float(
            np.sqrt(
                np.mean(difference ** 2)
            )
        )

        clipped_std = float(clipped.std())

        variance_retained = (
            clipped_std ** 2
            / original_std ** 2
            if original_std > 0
            else 1.0
        )

        print(
            f"{threshold:10d} "
            f"{affected*100:10.3f} "
            f"{clipped_std:12.3f} "
            f"{mae:12.3f} "
            f"{rmse:12.3f} "
            f"{variance_retained*100:12.3f}"
        )

        results.append({
            "threshold": threshold,
            "affected_ratio": affected,
            "std": clipped_std,
            "distortion_mae": mae,
            "distortion_rmse": rmse,
            "variance_retained": (
                variance_retained
            ),
        })

    return results


def analyze_scaling(
    scores: np.ndarray,
) -> list[dict]:

    if len(scores) == 0:
        return []

    results = []

    print("\n===== LINEAR SCALING COMPARISON =====")

    print(
        f"{'scale':>8s} "
        f"{'mean':>12s} "
        f"{'std':>12s} "
        f"{'min':>12s} "
        f"{'max':>12s}"
    )

    for scale in SCALE_VALUES:

        transformed = (
            scores.astype(np.float64)
            / scale
        )

        result = {
            "scale": scale,
            "mean": float(
                transformed.mean()
            ),
            "std": float(
                transformed.std()
            ),
            "min": float(
                transformed.min()
            ),
            "max": float(
                transformed.max()
            ),
        }

        results.append(result)

        print(
            f"{scale:8d} "
            f"{result['mean']:12.5f} "
            f"{result['std']:12.5f} "
            f"{result['min']:12.5f} "
            f"{result['max']:12.5f}"
        )

    return results


def analyze_entering_king(
    records: np.ndarray,
    sample_size: int,
    seed: int,
) -> tuple[dict, dict]:

    rng = np.random.default_rng(seed)

    sample_size = min(
        sample_size,
        len(records),
    )

    indices = np.sort(
        rng.choice(
            len(records),
            size=sample_size,
            replace=False,
        )
    )

    groups = {
        "no_entering_king": [],
        "one_entering_king": [],
        "both_entering_kings": [],
    }

    board = cshogi.Board()

    print("\n===== ENTERING KING ANALYSIS =====")

    for n, index in enumerate(
        indices, 1
    ):

        record = records[index]

        board.set_hcp(record["hcp"])

        black_rank = (
            board.king_square(cshogi.BLACK)
            % 9
        )

        white_rank = (
            board.king_square(cshogi.WHITE)
            % 9
        )

        black_entered = black_rank <= 2
        white_entered = white_rank >= 6

        count = (
            int(black_entered)
            + int(white_entered)
        )

        if count == 0:
            group = "no_entering_king"
        elif count == 1:
            group = "one_entering_king"
        else:
            group = "both_entering_kings"

        groups[group].append(
            int(record["eval"])
        )

        if n % 10000 == 0:
            print(
                f"[{n:,}/{sample_size:,}]",
                flush=True,
            )

    arrays = {
        name: np.asarray(
            values,
            dtype=np.int32,
        )
        for name, values in groups.items()
    }

    summary = {}

    for name, values in arrays.items():

        candidate = values[
            np.abs(values) < 32000
        ]

        summary[name] = {
            "ratio": len(values) / sample_size,
            "all_scores": describe_scores(
                values
            ),
            "abs_lt_32000": describe_scores(
                candidate
            ),
        }

        print(
            f"\n{name}: "
            f"{len(values):,} "
            f"({len(values)/sample_size*100:.2f}%)"
        )

        print_statistics(
            name,
            summary[name]["all_scores"],
        )

    return summary, arrays


def save_histogram(
    scores: np.ndarray,
    path: Path,
    title: str,
    bins: np.ndarray,
    log_scale: bool = False,
) -> None:

    fig, ax = plt.subplots(
        figsize=(11, 5),
    )

    ax.hist(
        scores,
        bins=bins,
        edgecolor="none",
    )

    ax.set_title(title)
    ax.set_xlabel("Teacher evaluation")
    ax.set_ylabel("Position count")

    if log_scale:
        ax.set_yscale("log")

    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_plots(
    scores: np.ndarray,
    candidate: np.ndarray,
    groups: dict,
    output: Path,
) -> None:

    save_histogram(
        scores,
        output / "01_all_scores.png",
        "All teacher scores",
        np.arange(-33000, 33001, 250),
    )

    save_histogram(
        scores,
        output / "02_all_scores_log.png",
        "All teacher scores (log count)",
        np.arange(-33000, 33001, 250),
        log_scale=True,
    )

    save_histogram(
        candidate,
        output / "03_abs_lt_32000.png",
        "Scores with absolute value below 32000",
        np.arange(-32000, 32001, 200),
    )

    central = scores[
        np.abs(scores) <= 10000
    ]

    save_histogram(
        central,
        output / "04_central_scores.png",
        "Central score distribution",
        np.arange(-10000, 10001, 100),
    )

    # 絶対評価値の累積分布
    absolute = np.sort(np.abs(scores))

    x = np.linspace(0, 33000, 1000)

    cdf = (
        np.searchsorted(
            absolute,
            x,
            side="right",
        )
        / len(absolute)
    )

    fig, ax = plt.subplots(
        figsize=(11, 5),
    )

    ax.plot(x, cdf * 100)
    ax.set_xlabel("Absolute evaluation")
    ax.set_ylabel("Cumulative percentage")
    ax.set_title("Absolute score distribution")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output / "05_absolute_cdf.png",
        dpi=150,
    )

    plt.close(fig)

    # 入玉状況別の相対頻度
    fig, ax = plt.subplots(
        figsize=(11, 5),
    )

    bins = np.arange(
        -33000,
        33001,
        500,
    )

    for name, values in groups.items():

        if len(values) == 0:
            continue

        ax.hist(
            values,
            bins=bins,
            weights=np.full(
                len(values),
                1.0 / len(values),
            ),
            histtype="step",
            linewidth=1.5,
            label=name,
        )

    ax.set_xlabel("Teacher evaluation")
    ax.set_ylabel("Relative frequency per bin")
    ax.set_title("Scores by entering king status")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "06_entering_king.png",
        dpi=150,
    )

    plt.close(fig)


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--king-sample",
        type=int,
        default=100000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.king_sample <= 0:
        parser.error(
            "--king-sample must be positive"
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    dtype = cshogi.HuffmanCodedPosAndEval

    size = args.input.stat().st_size

    if size == 0 or size % dtype.itemsize:
        raise ValueError(
            "Invalid HCPE file size"
        )

    records = np.memmap(
        args.input,
        dtype=dtype,
        mode="r",
    )

    # int16の絶対値オーバーフローを防ぐ
    scores = records["eval"].astype(
        np.int32
    )

    print("===== INPUT DATA =====")
    print("File:", args.input)
    print("Records:", f"{len(records):,}")
    print("Record size:", dtype.itemsize)

    all_stats = describe_scores(scores)

    print_statistics(
        "ALL SCORES",
        all_stats,
    )

    frequencies = score_frequencies(
        scores,
        args.output,
    )

    # 除外を決定するのではなく、
    # 分布比較用の部分集合を作成
    candidate = scores[
        np.abs(scores) < 32000
    ]

    candidate_stats = describe_scores(
        candidate
    )

    print_statistics(
        "ABSOLUTE SCORE BELOW 32000",
        candidate_stats,
    )

    print("\n===== BOUNDARY SCORE COUNT =====")

    boundary = {
        str(value): int(
            np.count_nonzero(scores == value)
        )
        for value in [
            -32768,
            -32000,
            -30000,
            0,
            30000,
            32000,
            32767,
        ]
    }

    for value, count in boundary.items():
        print(f"{value:>7s}: {count:12,d}")

    print("\n--- All scores ---")

    clipping_all = analyze_clipping(
        scores
    )

    scaling_all = analyze_scaling(
        scores
    )

    print("\n--- Absolute score below 32000 ---")

    clipping_candidate = analyze_clipping(
        candidate
    )

    scaling_candidate = analyze_scaling(
        candidate
    )

    king_stats, king_groups = (
        analyze_entering_king(
            records,
            args.king_sample,
            args.seed,
        )
    )

    report = {
        "source": str(args.input),
        "record_count": len(records),
        "seed": args.seed,
        "king_sample": min(
            args.king_sample,
            len(records),
        ),
        "all_scores": all_stats,
        "abs_lt_32000": candidate_stats,
        "boundary_scores": boundary,
        "frequent_scores": frequencies,
        "clipping_all": clipping_all,
        "clipping_abs_lt_32000": (
            clipping_candidate
        ),
        "scaling_all": scaling_all,
        "scaling_abs_lt_32000": (
            scaling_candidate
        ),
        "entering_king": king_stats,
    }

    report_path = (
        args.output / "score_analysis.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    save_plots(
        scores,
        candidate,
        king_groups,
        args.output,
    )

    print("\n===== ANALYSIS COMPLETE =====")
    print("Report:", report_path)
    print("Output directory:", args.output)


if __name__ == "__main__":
    main()
