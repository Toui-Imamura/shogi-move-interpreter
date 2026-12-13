from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import (
    DataLoader,
    TensorDataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from position_analysis.training.dataset import (
    load_dataset,
    split_dataset,
    load_fixed_split,
)

from position_analysis.training.preprocessing import (
    FeatureStandardizer,
    TargetTransform,
)

from position_analysis.training.mlp import (
    PositionMLP,
)


METHODS = (
    "raw",
    "linear",
    "clip5000",
    "clip7500",
    "clip10000",
    "asinh",
)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def metrics(y, pred):

    y = np.asarray(y, dtype=np.float64)

    pred = np.asarray(
        pred,
        dtype=np.float64,
    )

    error = pred - y

    return {
        "mae": float(
            np.abs(error).mean()
        ),
        "rmse": float(
            np.sqrt(np.mean(error ** 2))
        ),
        "bias": float(error.mean()),
        "prediction_std": float(pred.std()),
    }


def grouped_metrics(y, pred, entering):

    result = {
        "all": metrics(y, pred)
    }

    for group in (0, 1, 2):

        mask = entering == group

        if mask.any():

            result[f"entering_{group}"] = {
                "count": int(mask.sum()),
                **metrics(
                    y[mask],
                    pred[mask],
                ),
            }

    absolute = np.abs(y)

    bins = (
        (0, 500),
        (500, 1500),
        (1500, 3000),
        (3000, 5000),
        (5000, float("inf")),
    )

    for lower, upper in bins:

        mask = (
            (absolute >= lower)
            & (absolute < upper)
        )

        if mask.any():

            result[f"score_{lower}_{upper}"] = {
                "count": int(mask.sum()),
                **metrics(
                    y[mask],
                    pred[mask],
                ),
            }

    return result


@torch.no_grad()
def predict(model, X, transform):

    model.eval()

    values = model(X).cpu().numpy()

    predictions = transform.inverse(values)

    if not np.isfinite(predictions).all():

        raise FloatingPointError(
            "Non-finite prediction"
        )

    return predictions


def train_one(
    method,
    dataset,
    split,
    X,
    standardizer,
    args,
    device,
):

    set_seed(args.seed)

    transform = TargetTransform.fit(
        dataset.y[split.train],
        method,
    )

    train_X = torch.from_numpy(
        X[split.train]
    )

    train_y = torch.from_numpy(
        transform.transform(
            dataset.y[split.train]
        )
    )

    valid_X = torch.from_numpy(
        X[split.valid]
    ).to(device)

    valid_y = dataset.y[split.valid]

    loader = DataLoader(
        TensorDataset(train_X, train_y),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            args.seed
        ),
        pin_memory=device.type == "cuda",
        num_workers=0,
    )

    model = PositionMLP(
        input_dim=len(dataset.feature_names),
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        activation=args.activation,
    ).to(device)

    print(
        "Architecture:",
        [
            len(dataset.feature_names),
            args.hidden1,
            args.hidden2,
            1,
        ],
    )

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters()),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.0,
    )

    if args.loss == "mse":

        criterion = nn.MSELoss()

    elif args.loss == "mae":

        criterion = nn.L1Loss()

    elif args.loss == "huber":

        criterion = nn.HuberLoss(
            delta=args.huber_delta
        )

    else:

        raise ValueError(args.loss)

    print("Loss function:", args.loss)
    print("Lambda ridge:", args.lambda_ridge)

    if args.loss == "huber":
        print("Huber delta:", args.huber_delta)

    best_mae = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []

    start = time.perf_counter()

    print(f"\n===== TRAIN: {method} =====")

    print("Scale:", transform.scale)
    print("Clip:", transform.clip)

    for epoch in range(1, args.epochs + 1):

        model.train()

        loss_sum = 0.0
        count = 0

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            output = model(batch_X)

            loss = criterion(
                output,
                batch_y,
            )

            data_loss = loss

            l2_penalty = sum(
                parameter.square().sum()
                for name, parameter
                in model.named_parameters()
                if name.endswith(".weight")
            )

            loss = (
                data_loss
                + args.lambda_ridge * l2_penalty
            )

            loss.backward()
            optimizer.step()

            loss_sum += (
                loss.item() * len(batch_y)
            )

            count += len(batch_y)

        train_loss = loss_sum / count

        weight_sum_sq = sum(
            parameter.detach().square().sum().item()
            for name, parameter
            in model.named_parameters()
            if name.endswith(".weight")
        )

        valid_pred = predict(
            model,
            valid_X,
            transform,
        )

        valid_metrics = metrics(
            valid_y,
            valid_pred,
        )

        mae = valid_metrics["mae"]
        rmse = valid_metrics["rmse"]

        history.append({
            "epoch": epoch,
            "weight_sum_sq": weight_sum_sq,
            "l2_penalty": (
                args.lambda_ridge * weight_sum_sq
            ),
            "train_loss_transformed": train_loss,
            "valid_mae": mae,
            "valid_rmse": rmse,
        })

        if mae < best_mae:

            best_mae = mae
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

            stale = 0

        else:

            stale += 1

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Loss={train_loss:.6f} | "
                f"Valid MAE={mae:.4f} | "
                f"Valid RMSE={rmse:.4f} | "
                f"Best MAE={best_mae:.4f}",
                flush=True,
            )

        if stale >= args.patience:

            print("Early stopping:", epoch)
            break

    if best_state is None:

        raise RuntimeError(
            "No valid checkpoint"
        )

    model.load_state_dict(best_state)

    train_pred = predict(
        model,
        train_X.to(device),
        transform,
    )

    valid_pred = predict(
        model,
        valid_X,
        transform,
    )

    result = {
        "method": method,
        "lambda_ridge": args.lambda_ridge,
        "weight_sum_sq": sum(
            parameter.detach().square().sum().item()
            for name, parameter
            in model.named_parameters()
            if name.endswith(".weight")
        ),
        "loss": args.loss,
        "huber_delta": (
            args.huber_delta
            if args.loss == "huber"
            else None
        ),
        "best_epoch": best_epoch,
        "target_transform": asdict(transform),
        "train": metrics(
            dataset.y[split.train],
            train_pred,
        ),
        "valid": grouped_metrics(
            valid_y,
            valid_pred,
            dataset.entering_king[split.valid],
        ),
        "elapsed_seconds": (
            time.perf_counter() - start
        ),
        "history": history,
    }

    prefix = args.output / method

    torch.save(
        {
            "state_dict": best_state,
            "feature_names": list(
                dataset.feature_names
            ),
            "feature_mean": (
                standardizer.mean.tolist()
            ),
            "feature_std": (
                standardizer.std.tolist()
            ),
            "target_transform": asdict(transform),
            "architecture": [
                len(dataset.feature_names),
                args.hidden1,
                args.hidden2,
                1,
            ],
            "activation": args.activation,
            "best_epoch": best_epoch,
            "perspective": "side_to_move",
        },
        prefix.with_suffix(".pt"),
    )

    prefix.with_suffix(".json").write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("Best epoch:", best_epoch)
    print("Valid MAE:", result["valid"]["all"]["mae"])
    print("Valid RMSE:", result["valid"]["all"]["rmse"])

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "position_analysis/data/processed/"
            "suisho_position_dataset_100k_v2.npz"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "position_analysis/models/"
            "suisho_mlp_comparison"
        ),
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=list(METHODS),
    )

    parser.add_argument(
        "--activation",
        choices=["clipped_relu", "relu"],
        default="clipped_relu",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=25,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--score-limit",
        type=int,
        default=32000,
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--loss",
        choices=["mse", "mae", "huber"],
        default="mse",
    )

    parser.add_argument(
        "--huber-delta",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--hidden1",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--hidden2",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--lambda-ridge",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--split-file",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    if not np.isfinite(args.lambda_ridge):
        parser.error("Invalid lambda-ridge")

    if args.lambda_ridge < 0:
        parser.error("Invalid lambda-ridge")

    if args.hidden1 <= 0 or args.hidden2 <= 0:
        parser.error("Invalid hidden layer size")

    if args.huber_delta <= 0:
        parser.error("Invalid Huber delta")

    if args.epochs <= 0 or args.patience <= 0:
        parser.error("Invalid training settings")

    if args.batch_size <= 0 or args.lr <= 0:
        parser.error("Invalid optimizer settings")

    if args.score_limit < 0:
        parser.error("Invalid score limit")

    if args.output.exists():
        parser.error("Output directory already exists")

    args.output.mkdir(
        parents=True,
        exist_ok=False,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    dataset = load_dataset(
        args.dataset,
        score_limit=args.score_limit,
    )

    if args.split_file is not None:

        split = load_fixed_split(
            dataset,
            Path(args.split_file),
            block_size=args.block_size,
        )

    else:

        split = split_dataset(
            dataset,
            seed=args.seed,
            block_size=args.block_size,
        )

    standardizer = FeatureStandardizer.fit(
        dataset.X[split.train]
    )

    X = standardizer.transform(dataset.X)

    # 比較実験で同じ分割を再利用できるよう保存
    np.savez(
        args.output / "split.npz",
        train=dataset.record_index[split.train],
        valid=dataset.record_index[split.valid],
        test=dataset.record_index[split.test],
    )

    results = []

    for method in args.methods:

        result = train_one(
            method=method,
            dataset=dataset,
            split=split,
            X=X,
            standardizer=standardizer,
            args=args,
            device=device,
        )

        results.append(result)

    results.sort(
        key=lambda r: r["valid"]["all"]["mae"]
    )

    print("\n===== VALIDATION COMPARISON =====")

    print(
        f"{'Method':15s}"
        f"{'Epoch':>8s}"
        f"{'MAE':>14s}"
        f"{'RMSE':>14s}"
        f"{'Normal MAE':>14s}"
    )

    for r in results:

        valid = r["valid"]

        normal = valid.get(
            "entering_0", {}
        ).get("mae", float("nan"))

        print(
            f"{r['method']:15s}"
            f"{r['best_epoch']:8d}"
            f"{valid['all']['mae']:14.4f}"
            f"{valid['all']['rmse']:14.4f}"
            f"{normal:14.4f}"
        )

    best = results[0]

    summary = {
        "dataset": str(args.dataset),
        "settings": {
            **vars(args),
            "dataset": str(args.dataset),
            "output": str(args.output),
        },
        "train_size": len(split.train),
        "valid_size": len(split.valid),
        "test_size": len(split.test),
        "selection_metric": "valid_mae",
        "best_method": best["method"],
        "results": [
            {
                k: v
                for k, v in r.items()
                if k != "history"
            }
            for r in results
        ],
    }

    (args.output / "comparison.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n===== BEST METHOD =====")
    print(best["method"])
    print("Valid MAE:", best["valid"]["all"]["mae"])
    print("Valid RMSE:", best["valid"]["all"]["rmse"])

    print("\nTest data reserved for final evaluation.")
    print("Output:", args.output)


if __name__ == "__main__":
    main()
