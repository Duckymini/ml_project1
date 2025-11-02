import argparse
from dataclasses import dataclass
from typing import List

import numpy as np

from implementations import (
    compute_accuracy,
    compute_f1_score,
    reg_logistic_regression,
    reg_logistic_regression_lasso,
    sigmoid,
)
from preprocessing import oversample_minority_class

# === Experiment Configuration ===
SPLIT_RATIO = 0.8
DEFAULT_SEEDS: List[int] = [i for i in range(200, 400)]

# === Logistic Regression Hyperparameters (match main.py) ===
LOGREG_GAMMA = 0.5
LOGREG_MAX_ITERS = 200
LOGREG_LAMBDA = 5e-4
LOGREG_THRESHOLD = 0.72
LOGREG_REGULARIZATION = "l1"


@dataclass
class SeedResult:
    seed: int
    f1: float
    accuracy: float
    loss: float
    train_samples: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the impact of different oversampling seeds on validation F1 score "
            "using the same training pipeline as main.py."
        )
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=DEFAULT_SEEDS,
        help="List of integer seeds to try for oversampling (default: %(default)s).",
    )
    return parser.parse_args()


def load_and_split_data():
    """Load processed data and perform a deterministic train/validation split."""
    data = np.load("data/processed_data.npz")
    x_full = data["x_train"]
    y_full = data["y_train"]

    split_idx = int(SPLIT_RATIO * x_full.shape[0])
    x_train = x_full[:split_idx]
    y_train = y_full[:split_idx]
    x_valid = x_full[split_idx:]
    y_valid = y_full[split_idx:]

    print(
        f"Data split -> train: {x_train.shape}, validation: {x_valid.shape}, "
        f"positives in train: {np.sum(y_train == 1)}, positives in validation: {np.sum(y_valid == 1)}"
    )
    return x_train, y_train, x_valid, y_valid


def train_with_seed(x_train, y_train, x_valid, y_valid, seed: int) -> SeedResult:
    """Oversample with a given seed, train logistic regression, and evaluate."""
    x_balanced, y_balanced = oversample_minority_class(x_train, y_train, seed=seed)
    y_balanced01 = (y_balanced == 1).astype(float)

    initial_w = np.zeros(x_balanced.shape[1])
    regularization = LOGREG_REGULARIZATION.lower()

    if regularization == "l1":
        w, loss = reg_logistic_regression_lasso(
            y_balanced01,
            x_balanced,
            lambda_=LOGREG_LAMBDA,
            initial_w=initial_w,
            max_iters=LOGREG_MAX_ITERS,
            gamma=LOGREG_GAMMA,
        )
    elif regularization == "l2":
        w, loss = reg_logistic_regression(
            y_balanced01,
            x_balanced,
            lambda_=LOGREG_LAMBDA,
            initial_w=initial_w,
            max_iters=LOGREG_MAX_ITERS,
            gamma=LOGREG_GAMMA,
        )
    else:
        raise ValueError(
            f"Unsupported regularization '{LOGREG_REGULARIZATION}'. Use 'l1' or 'l2'."
        )

    y_pred_proba = sigmoid(x_valid @ w)
    y_pred = np.where(y_pred_proba >= LOGREG_THRESHOLD, 1, -1)

    f1 = compute_f1_score(y_valid, y_pred)
    accuracy = compute_accuracy(y_valid, y_pred)

    return SeedResult(
        seed=seed,
        f1=f1,
        accuracy=accuracy,
        loss=loss,
        train_samples=x_balanced.shape[0],
    )


def main():
    args = parse_args()
    x_train, y_train, x_valid, y_valid = load_and_split_data()

    results: List[SeedResult] = []
    for seed in args.seeds:
        print(f"\n=== Evaluating oversampling seed {seed} ===")
        result = train_with_seed(x_train, y_train, x_valid, y_valid, seed)
        results.append(result)
        print(
            f"Seed {seed} -> F1: {result.f1:.4f}, Accuracy: {result.accuracy:.4f}, "
            f"Log-loss: {result.loss:.4f}, Train samples: {result.train_samples}"
        )

    results_sorted = sorted(results, key=lambda r: r.f1, reverse=True)
    best = results_sorted[0]

    print("\n=== Summary (sorted by F1) ===")
    for rank, res in enumerate(results_sorted, start=1):
        print(
            f"{rank:02d}. Seed {res.seed:>5} | F1: {res.f1:.4f} | Acc: {res.accuracy:.4f} "
            f"| Loss: {res.loss:.4f} | Train samples: {res.train_samples}"
        )

    print(
        f"\nBest seed: {best.seed} with F1={best.f1:.4f} and accuracy={best.accuracy:.4f}"
    )


if __name__ == "__main__":
    main()
