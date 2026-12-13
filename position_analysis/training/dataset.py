from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PositionDataset:

    X: np.ndarray
    y: np.ndarray
    entering_king: np.ndarray
    record_index: np.ndarray
    hcp: np.ndarray
    feature_names: tuple[str, ...]


@dataclass
class DatasetSplit:

    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


def load_dataset(
    path: Path,
    score_limit: int = 32000,
) -> PositionDataset:

    with np.load(path, allow_pickle=False) as data:

        X = data["features"].astype(np.float32)
        y = data["teacher_score"].astype(np.float32)

        entering = data["entering_king"]
        indices = data["record_index"]
        hcp = data["hcp"]

        names = tuple(
            data["feature_names"].tolist()
        )

    assert X.shape == (len(y), 12)
    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    expected = tuple(
        f"P{i:02d}" for i in range(1, 13)
    )

    assert names == expected

    # score_limit=0なら特殊値候補も含める
    if score_limit > 0:

        mask = np.abs(y) < score_limit

    else:

        mask = np.ones(
            len(y),
            dtype=bool,
        )

    print("Original positions:", len(y))
    print("Filtered positions:", mask.sum())
    print("Excluded positions:", (~mask).sum())

    return PositionDataset(
        X=X[mask],
        y=y[mask],
        entering_king=entering[mask],
        record_index=indices[mask],
        hcp=hcp[mask],
        feature_names=names,
    )


def split_dataset(
    dataset: PositionDataset,
    seed: int = 42,
    block_size: int = 10000,
) -> DatasetSplit:

    if block_size <= 0:
        raise ValueError("Invalid block size")

    groups = (
        dataset.record_index // block_size
    )

    unique_groups = np.unique(groups)

    rng = np.random.default_rng(seed)

    rng.shuffle(unique_groups)

    n = len(unique_groups)

    if n < 10:
        raise ValueError("Too few groups")

    train_end = int(n * 0.8)
    valid_end = int(n * 0.9)

    train_groups = unique_groups[:train_end]

    valid_groups = unique_groups[
        train_end:valid_end
    ]

    test_groups = unique_groups[valid_end:]

    train = np.flatnonzero(
        np.isin(groups, train_groups)
    )

    valid = np.flatnonzero(
        np.isin(groups, valid_groups)
    )

    test = np.flatnonzero(
        np.isin(groups, test_groups)
    )

    # HCPの32バイトを局面識別キーにする
    keys = np.ascontiguousarray(
        dataset.hcp
    ).view(
        np.dtype((np.void, 32))
    ).reshape(-1)

    # テストデータを優先して保持
    test_keys = np.unique(keys[test])

    valid = valid[
        ~np.isin(keys[valid], test_keys)
    ]

    valid_keys = np.unique(keys[valid])

    excluded_keys = np.union1d(
        test_keys,
        valid_keys,
    )

    train = train[
        ~np.isin(keys[train], excluded_keys)
    ]

    # 同一局面の分割間重複を検証
    assert not np.intersect1d(
        keys[train], keys[valid]
    ).size

    assert not np.intersect1d(
        keys[train], keys[test]
    ).size

    assert not np.intersect1d(
        keys[valid], keys[test]
    ).size

    assert len(train) > 0
    assert len(valid) > 0
    assert len(test) > 0

    print("\n===== DATA SPLIT =====")
    print("Groups:", n)
    print("Train:", len(train))
    print("Valid:", len(valid))
    print("Test:", len(test))

    print(
        "Removed cross-split duplicates:",
        len(dataset.y)
        - len(train)
        - len(valid)
        - len(test),
    )

    return DatasetSplit(
        train=train,
        valid=valid,
        test=test,
    )


def load_fixed_split(
    dataset: PositionDataset,
    path: Path,
    block_size: int = 10000,
) -> DatasetSplit:
    """保存されたrecord_indexから分割を復元する。"""

    indices = dataset.record_index

    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicate record_index")

    lookup = {
        int(index): i
        for i, index in enumerate(indices)
    }

    with np.load(path, allow_pickle=False) as saved:

        def restore(name):
            values = saved[name]

            if len(np.unique(values)) != len(values):
                raise ValueError(
                    f"Duplicate indices: {name}"
                )

            return np.asarray(
                [lookup[int(v)] for v in values],
                dtype=np.int64,
            )

        train = restore("train")
        valid = restore("valid")
        test = restore("test")

    combined = np.concatenate([
        train, valid, test
    ])

    assert len(np.unique(combined)) == len(combined)

    assert len(train) > 0
    assert len(valid) > 0
    assert len(test) > 0

    keys = np.ascontiguousarray(
        dataset.hcp
    ).view(
        np.dtype((np.void, 32))
    ).reshape(-1)

    groups = indices // block_size

    for a, b in (
        (train, valid),
        (train, test),
        (valid, test),
    ):

        assert not np.intersect1d(
            keys[a], keys[b]
        ).size

        assert not np.intersect1d(
            groups[a], groups[b]
        ).size

    print("\n===== FIXED DATA SPLIT =====")
    print("Source:", path)
    print("Train:", len(train))
    print("Valid:", len(valid))
    print("Test:", len(test))
    print("Cross-split duplicates: 0")

    return DatasetSplit(
        train=train,
        valid=valid,
        test=test,
    )
