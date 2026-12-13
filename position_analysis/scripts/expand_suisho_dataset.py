from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from position_analysis.scripts.build_suisho_dataset import (
    load_hcpe,
    build_dataset,
    print_statistics,
    save_dataset,
)

from position_analysis.training.dataset import (
    load_dataset,
    load_fixed_split,
)


ROOT = Path("position_analysis")

DEFAULT_BASE = (
    ROOT / "data/processed/"
    "suisho_position_dataset_100k_v2.npz"
)

DEFAULT_SPLIT = (
    ROOT / "models/suisho_l2_0.0001/split.npz"
)

DEFAULT_INPUT = (
    ROOT / "data/raw/suisho/nyugyoku"
)


def hcp_keys(hcp):

    return np.ascontiguousarray(
        hcp
    ).view(
        np.dtype((np.void, 32))
    ).reshape(-1)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base",
        type=Path,
        default=DEFAULT_BASE,
    )

    parser.add_argument(
        "--split",
        type=Path,
        default=DEFAULT_SPLIT,
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--total",
        type=int,
        default=500000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--score-limit",
        type=int,
        default=32000,
    )

    parser.add_argument(
        "--progress",
        type=int,
        default=5000,
    )

    args = parser.parse_args()

    if min(
        args.total,
        args.block_size,
        args.score_limit,
        args.progress,
    ) <= 0:
        parser.error("Invalid arguments")

    if args.output.suffix != ".npz":
        parser.error("Output must end with .npz")

    split_output = args.output.with_name(
        args.output.stem + "_split.npz"
    )

    for path in (
        args.output,
        args.output.with_suffix(".json"),
        split_output,
    ):
        if path.exists():
            raise FileExistsError(path)

    start = time.perf_counter()

    # ----------------------------------------
    # 既存データと分割情報
    # ----------------------------------------

    with np.load(
        args.base,
        allow_pickle=False,
    ) as loaded:

        base = {
            name: loaded[name].copy()
            for name in loaded.files
        }

    with np.load(
        args.split,
        allow_pickle=False,
    ) as saved:

        old_train = saved["train"].copy()
        old_valid = saved["valid"].copy()
        old_test = saved["test"].copy()

    keep_indices = np.concatenate([
        old_train,
        old_valid,
        old_test,
    ])

    assert len(np.unique(keep_indices)) == len(
        keep_indices
    )

    lookup = {
        int(index): i
        for i, index in enumerate(
            base["record_index"]
        )
    }

    keep_rows = np.asarray(
        [lookup[int(v)] for v in keep_indices],
        dtype=np.int64,
    )

    additional_count = (
        args.total - len(keep_rows)
    )

    if additional_count <= 0:
        raise ValueError(
            "Target size must exceed base split size"
        )

    base_dataset = load_dataset(
        args.base,
        score_limit=args.score_limit,
    )

    load_fixed_split(
        base_dataset,
        args.split,
        block_size=args.block_size,
    )

    # ----------------------------------------
    # 追加可能な訓練グループ
    # ----------------------------------------

    train_groups = np.unique(
        old_train // args.block_size
    )

    valid_groups = np.unique(
        old_valid // args.block_size
    )

    test_groups = np.unique(
        old_test // args.block_size
    )

    assert not np.intersect1d(
        train_groups, valid_groups
    ).size

    assert not np.intersect1d(
        train_groups, test_groups
    ).size

    holdout_rows = np.asarray(
        [
            lookup[int(v)]
            for v in np.concatenate([
                old_valid, old_test
            ])
        ],
        dtype=np.int64,
    )

    holdout_keys = np.unique(
        hcp_keys(base["hcp"][holdout_rows])
    )

    records = load_hcpe(args.input)

    # 元のHCPEファイルとの整合性を確認
    assert np.array_equal(
        records[keep_indices]["hcp"],
        base["hcp"][keep_rows],
    )

    assert np.array_equal(
        records[keep_indices]["eval"],
        base["teacher_score"][keep_rows],
    )

    all_indices = np.arange(
        len(records),
        dtype=np.int64,
    )

    scores = records["eval"].astype(
        np.int32
    )

    candidate_mask = (
        np.isin(
            all_indices // args.block_size,
            train_groups,
        )
        & (np.abs(scores) < args.score_limit)
        & ~np.isin(
            all_indices,
            base["record_index"],
        )
    )

    candidates = all_indices[candidate_mask]

    print("\n===== EXPANSION PLAN =====")
    print("Source records:", len(records))
    print("Existing train:", len(old_train))
    print("Fixed valid:", len(old_valid))
    print("Fixed test:", len(old_test))
    print("Train groups:", len(train_groups))
    print("Candidates:", len(candidates))
    print("Additional required:", additional_count)

    # ----------------------------------------
    # 検証・テストと重複しない局面を抽出
    # ----------------------------------------

    rng = np.random.default_rng(args.seed)
    rng.shuffle(candidates)

    selected_parts = []
    selected_count = 0

    chunk_size = 100000

    for start_index in range(
        0, len(candidates), chunk_size
    ):

        chunk = candidates[
            start_index:start_index + chunk_size
        ]

        keys = hcp_keys(
            records[chunk]["hcp"]
        )

        accepted = chunk[
            ~np.isin(keys, holdout_keys)
        ]

        remaining = (
            additional_count - selected_count
        )

        accepted = accepted[:remaining]

        selected_parts.append(accepted)
        selected_count += len(accepted)

        if selected_count == additional_count:
            break

    if selected_count != additional_count:
        raise RuntimeError(
            "Not enough eligible training positions"
        )

    new_indices = np.sort(
        np.concatenate(selected_parts)
    )

    assert len(new_indices) == additional_count

    assert not np.intersect1d(
        new_indices, base["record_index"]
    ).size

    print("Selected new positions:", len(new_indices))

    # ----------------------------------------
    # 新規局面だけ特徴量を計算
    # ----------------------------------------

    additional = build_dataset(
        records=records,
        indices=new_indices,
        progress_interval=args.progress,
    )

    merged = {}

    for name in base:

        if name == "feature_names":

            assert np.array_equal(
                base[name],
                additional[name],
            )

            merged[name] = base[name].copy()

        else:

            merged[name] = np.concatenate([
                base[name][keep_rows],
                additional[name],
            ], axis=0)

    assert len(
        merged["teacher_score"]
    ) == args.total

    assert np.isfinite(
        merged["features"]
    ).all()

    new_train = np.concatenate([
        old_train,
        new_indices,
    ])

    # ----------------------------------------
    # 分割間の重複を最終確認
    # ----------------------------------------

    new_lookup = {
        int(index): i
        for i, index in enumerate(
            merged["record_index"]
        )
    }

    train_rows = np.asarray([
        new_lookup[int(v)]
        for v in new_train
    ])

    valid_rows = np.asarray([
        new_lookup[int(v)]
        for v in old_valid
    ])

    test_rows = np.asarray([
        new_lookup[int(v)]
        for v in old_test
    ])

    keys = hcp_keys(merged["hcp"])

    groups = (
        merged["record_index"]
        // args.block_size
    )

    for a, b in (
        (train_rows, valid_rows),
        (train_rows, test_rows),
        (valid_rows, test_rows),
    ):

        assert not np.intersect1d(
            keys[a], keys[b]
        ).size

        assert not np.intersect1d(
            groups[a], groups[b]
        ).size

    # 既存局面の全データが変わっていないこと
    # を確認する
    for name in base:

        if name == "feature_names":
            continue

        assert np.array_equal(
            merged[name][:len(keep_rows)],
            base[name][keep_rows],
        )

    metadata = print_statistics(merged)

    metadata.update({
        "source": str(args.input),
        "base_dataset": str(args.base),
        "base_split": str(args.split),
        "split_file": str(split_output),
        "seed": args.seed,
        "block_size": args.block_size,
        "score_filter": {
            "absolute_less_than": args.score_limit,
        },
        "feature_perspective": "side_to_move",
        "teacher_perspective": "unverified",
        "teacher_transformation": None,
        "feature_standardization": None,
        "additional_train": additional_count,
        "train_size": len(new_train),
        "valid_size": len(old_valid),
        "test_size": len(old_test),
        "elapsed_seconds": (
            time.perf_counter() - start
        ),
    })

    save_dataset(
        args.output,
        merged,
        metadata,
    )

    np.savez(
        split_output,
        train=new_train,
        valid=old_valid,
        test=old_test,
    )

    print("\n===== EXPANSION COMPLETE =====")
    print("Total:", args.total)
    print("Train:", len(new_train))
    print("Valid:", len(old_valid))
    print("Test:", len(old_test))
    print("Cross-split duplicates: 0")
    print("Split:", split_output)


if __name__ == "__main__":
    main()
