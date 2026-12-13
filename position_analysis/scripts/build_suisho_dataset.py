from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cshogi
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from position_analysis.features.constants import (
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from position_analysis.features.feature_vector import (
    compute_position_features,
)


DEFAULT_INPUT = Path(
    "position_analysis/data/raw/suisho/nyugyoku"
)

DEFAULT_OUTPUT = Path(
    "position_analysis/data/processed/"
    "suisho_position_dataset_100k.npz"
)


# ============================================================
# HCPE読み込み
# ============================================================

def load_hcpe(path: Path) -> np.memmap:

    if not path.is_file():
        raise FileNotFoundError(path)

    dtype = cshogi.HuffmanCodedPosAndEval

    file_size = path.stat().st_size

    if file_size == 0:
        raise ValueError("Empty HCPE file")

    if file_size % dtype.itemsize != 0:
        raise ValueError(
            f"Invalid HCPE file size: {file_size}"
        )

    return np.memmap(
        path,
        dtype=dtype,
        mode="r",
    )


# ============================================================
# 抽出対象の決定
# ============================================================

def select_indices(
    total: int,
    limit: int,
    seed: int,
) -> np.ndarray:

    if total <= 0:
        raise ValueError("Empty dataset")

    if limit < 0:
        raise ValueError("Invalid limit")

    # limit=0の場合は全件
    if limit == 0 or limit >= total:
        return np.arange(
            total,
            dtype=np.int64,
        )

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        total,
        size=limit,
        replace=False,
    )

    # ディスク上の読み込み順序を整える
    return np.sort(indices).astype(
        np.int64
    )


# ============================================================
# 入玉状況の分類
# ============================================================

def entering_king_count(
    board: cshogi.Board,
) -> int:

    black_rank = (
        board.king_square(cshogi.BLACK) % 9
    )

    white_rank = (
        board.king_square(cshogi.WHITE) % 9
    )

    black_entered = black_rank <= 2
    white_entered = white_rank >= 6

    return (
        int(black_entered)
        + int(white_entered)
    )


# ============================================================
# 特徴量の計算
# ============================================================

def build_dataset(
    records: np.memmap,
    indices: np.ndarray,
    progress_interval: int,
) -> dict[str, np.ndarray]:

    count = len(indices)

    features = np.empty(
        (count, FEATURE_COUNT),
        dtype=np.float32,
    )

    teacher_scores = np.empty(
        count,
        dtype=np.int32,
    )

    turns = np.empty(
        count,
        dtype=np.uint8,
    )

    game_results = np.empty(
        count,
        dtype=np.int8,
    )

    entering_kings = np.empty(
        count,
        dtype=np.uint8,
    )

    checked = np.empty(
        count,
        dtype=np.bool_,
    )

    hcp_positions = np.empty(
        (count, 32),
        dtype=np.uint8,
    )

    board = cshogi.Board()

    start = time.perf_counter()

    for i, index in enumerate(indices):

        record = records[int(index)]

        try:

            board.set_hcp(record["hcp"])

            perspective = int(board.turn)

            result = compute_position_features(
                board,
                perspective=perspective,
            )

            vector = np.asarray(
                result.vector,
                dtype=np.float32,
            )

            if vector.shape != (FEATURE_COUNT,):
                raise ValueError(
                    f"Invalid feature shape: "
                    f"{vector.shape}"
                )

            if not np.isfinite(vector).all():
                raise ValueError(
                    "Non-finite feature value"
                )

            features[i] = vector

            # 評価値は一切加工しない
            teacher_scores[i] = int(
                record["eval"]
            )

            turns[i] = perspective

            game_results[i] = int(
                record["gameResult"]
            )

            entering_kings[i] = (
                entering_king_count(board)
            )

            checked[i] = board.is_check()

            hcp_positions[i] = record["hcp"]

        except Exception as exc:

            raise RuntimeError(
                f"Failed at sample={i}, "
                f"record_index={int(index)}, "
                f"sfen={board.sfen()}"
            ) from exc

        completed = i + 1

        if (
            completed % progress_interval == 0
            or completed == count
        ):

            elapsed = (
                time.perf_counter() - start
            )

            speed = (
                completed / max(elapsed, 1e-9)
            )

            remaining = (
                (count - completed) / speed
            )

            print(
                f"[{completed:,}/{count:,}] "
                f"{completed/count*100:6.2f}% | "
                f"{speed:8.2f} positions/s | "
                f"elapsed={elapsed/60:.2f} min | "
                f"remaining={remaining/60:.2f} min",
                flush=True,
            )

    return {
        "features": features,
        "teacher_score": teacher_scores,
        "record_index": indices,
        "turn": turns,
        "game_result": game_results,
        "entering_king": entering_kings,
        "checked": checked,
        "hcp": hcp_positions,
        "feature_names": np.asarray(
            FEATURE_NAMES
        ),
    }


# ============================================================
# データセットの統計情報
# ============================================================

def print_statistics(
    dataset: dict[str, np.ndarray],
) -> dict:

    X = dataset["features"]
    y = dataset["teacher_score"]

    print("\n===== DATASET =====")
    print("Positions:", len(y))
    print("Feature shape:", X.shape)
    print("Feature dtype:", X.dtype)
    print("Teacher shape:", y.shape)
    print("Teacher dtype:", y.dtype)

    print("\n===== TEACHER SCORES =====")
    print("Mean:", float(y.mean()))
    print("Std:", float(y.std()))
    print("Min:", int(y.min()))
    print("Max:", int(y.max()))
    print("Median:", float(np.median(y)))

    print("\n===== ABSOLUTE SCORE DISTRIBUTION =====")

    absolute = np.abs(y.astype(np.int32))

    for threshold in (
        500,
        1000,
        1500,
        3000,
        5000,
        7500,
        10000,
        32000,
    ):

        count = int(
            (absolute >= threshold).sum()
        )

        print(
            f"|score| >= {threshold:5d}: "
            f"{count:10,d} "
            f"({count/len(y)*100:7.3f}%)"
        )

    print("\n===== FEATURE STATISTICS =====")

    feature_stats = {}

    for i, name in enumerate(FEATURE_NAMES):

        col = X[:, i].astype(np.float64)

        stats = {
            "mean": float(col.mean()),
            "std": float(col.std()),
            "min": float(col.min()),
            "max": float(col.max()),
            "zero_ratio": float(
                (col == 0).mean()
            ),
        }

        feature_stats[name] = stats

        print(
            f"{name}: "
            f"mean={stats['mean']:10.5f} "
            f"std={stats['std']:10.5f} "
            f"min={stats['min']:10.5f} "
            f"max={stats['max']:10.5f} "
            f"zero={stats['zero_ratio']*100:6.2f}%"
        )

    print("\n===== ENTERING KING =====")

    group_stats = {}

    for group in (0, 1, 2):

        mask = (
            dataset["entering_king"] == group
        )

        group_scores = y[mask]

        count = len(group_scores)

        if count == 0:
            continue

        stats = {
            "count": count,
            "ratio": count / len(y),
            "score_mean": float(
                group_scores.mean()
            ),
            "score_std": float(
                group_scores.std()
            ),
            "score_mae_from_zero": float(
                np.abs(group_scores).mean()
            ),
        }

        group_stats[str(group)] = stats

        print(
            f"Entering kings={group}: "
            f"{count:,} "
            f"({count/len(y)*100:.2f}%) | "
            f"score_std={stats['score_std']:.2f}"
        )

    checked_count = int(
        dataset["checked"].sum()
    )

    print("\n===== CHECKED POSITIONS =====")
    print("Count:", checked_count)
    print(
        "Ratio:",
        checked_count / len(y),
    )

    return {
        "position_count": len(y),
        "feature_count": FEATURE_COUNT,
        "feature_names": list(FEATURE_NAMES),
        "teacher_statistics": {
            "mean": float(y.mean()),
            "std": float(y.std()),
            "min": int(y.min()),
            "max": int(y.max()),
            "median": float(np.median(y)),
        },
        "feature_statistics": feature_stats,
        "entering_king_statistics": group_stats,
        "checked_count": checked_count,
    }


# ============================================================
# 保存
# ============================================================

def save_dataset(
    output: Path,
    dataset: dict[str, np.ndarray],
    metadata: dict,
) -> None:

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata_path = output.with_suffix(".json")

    if output.exists() or metadata_path.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    temporary = output.with_suffix(
        ".tmp.npz"
    )

    np.savez(
        temporary,
        **dataset,
    )

    temporary.replace(output)

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n===== SAVED =====")
    print("Dataset:", output)
    print("Metadata:", metadata_path)
    print(
        "Dataset size:",
        f"{output.stat().st_size / 1024**2:.2f} MiB",
    )


# ============================================================
# メイン処理
# ============================================================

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
        "--limit",
        type=int,
        default=100000,
        help="Number of positions; 0 means all",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--progress",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be >= 0")

    if args.progress <= 0:
        parser.error("--progress must be positive")

    if args.output.suffix != ".npz":
        parser.error("--output must end with .npz")

    if (
        args.output.exists()
        or args.output.with_suffix(".json").exists()
    ):
        parser.error("Output already exists")

    records = load_hcpe(args.input)

    indices = select_indices(
        total=len(records),
        limit=args.limit,
        seed=args.seed,
    )

    print("===== BUILD DATASET =====")
    print("Source:", args.input)
    print("Total positions:", len(records))
    print("Selected positions:", len(indices))
    print("Feature count:", FEATURE_COUNT)
    print("Seed:", args.seed)
    print("Perspective: side to move")
    print("Teacher score: raw HCPE eval")
    print("Clipping: None")
    print("Scaling: None")
    print("Filtering: None")

    start = time.perf_counter()

    dataset = build_dataset(
        records=records,
        indices=indices,
        progress_interval=args.progress,
    )

    metadata = print_statistics(dataset)

    metadata.update({
        "source": str(args.input),
        "source_position_count": len(records),
        "seed": args.seed,
        "feature_perspective": "side_to_move",
        "teacher_perspective": "unverified",
        "teacher_field": "eval",
        "teacher_transformation": None,
        "feature_standardization": None,
        "score_filter": None,
        "entering_king_filter": None,
        "elapsed_seconds": (
            time.perf_counter() - start
        ),
    })

    save_dataset(
        args.output,
        dataset,
        metadata,
    )

    print("\n===== BUILD COMPLETE =====")


if __name__ == "__main__":
    main()
