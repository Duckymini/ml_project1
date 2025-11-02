import numpy as np
from helpers import create_csv_submission
from implementations import (
    compute_accuracy,
    compute_f1_score,
    reg_logistic_regression,
    reg_logistic_regression_lasso,
    sigmoid,
)
from preprocessing import oversample_minority_class

# === Run Configuration ===
RUN_SUBMISSION = (
    True  # True: train on full data and predict x_test, False: train/validate split
)
SPLIT_RATIO = 0.8  # Portion of the data kept for training when RUN_SUBMISSION is False
OVERSAMPLE_TRAINING = True  # Balance training data to mirror cross-validation setup
SEED = 339
# submission, weights -> seed = 339 -> f1 = 0.447

# === Logistic Regression Hyperparameters ===
LOGREG_GAMMA = 0.5
LOGREG_MAX_ITERS = 200
LOGREG_LAMBDA = 5e-4
LOGREG_THRESHOLD = 0.72
LOGREG_REGULARIZATION = "l1"

# === Submission Settings ===
SUBMISSION_FILENAME = "submission.csv"
WEIGHTS_FILENAME = "best_weights.csv"

# Load already processed and cleaned data
data = np.load("data/processed_data.npz")
x_full = data["x_train"]
y_full = data["y_train"]
x_test = data["x_test"]
test_ids = data["test_ids"]

print(f"Loaded processed data: train={x_full.shape}, test={x_test.shape}")
print(f"Label distribution (-1/1): {np.sum(y_full == -1)} / {np.sum(y_full == 1)}")

# Choose the working dataset depending on the task
if RUN_SUBMISSION:
    # Use every available row for training before predicting on the test set
    x_train = x_full
    y_train = y_full
    x_eval = x_test
    print("\nRunning submission workflow (train on full data).")
else:
    # Keep part of the data aside for quick validation
    split_idx = int(SPLIT_RATIO * x_full.shape[0])
    x_train = x_full[:split_idx]
    y_train = y_full[:split_idx]
    x_eval = x_full[split_idx:]
    y_eval = y_full[split_idx:]
    print(f"\nRunning train/validation split with ratio {SPLIT_RATIO:.0%}.")
    print(f"Train shape: {x_train.shape} | Validation shape: {x_eval.shape}")

# Optionally rebalance the training set only
if OVERSAMPLE_TRAINING:
    unique_labels, counts = np.unique(y_train, return_counts=True)
    print(
        f"\nOversampling training set to balance classes (before: {dict(zip(unique_labels, counts))})"
    )
    x_train, y_train = oversample_minority_class(x_train, y_train, seed=SEED)
    unique_labels_after, counts_after = np.unique(y_train, return_counts=True)
    print(
        f"Oversampled training distribution: {dict(zip(unique_labels_after, counts_after))}"
    )

# Report the size of the data used for fitting (possibly after oversampling)
print(f"\nTraining on {x_train.shape[0]} samples with {x_train.shape[1]} features.")

# Convert labels to {0, 1} for the logistic regression implementation
y_train_01 = (y_train == 1).astype(float)

# Train regularized logistic regression
print("\nTraining regularized logistic regression...")
print(
    f"Hyperparameters -> gamma: {LOGREG_GAMMA}, iters: {LOGREG_MAX_ITERS}, "
    f"lambda: {LOGREG_LAMBDA}, threshold: {LOGREG_THRESHOLD}, "
    f"regularization: {LOGREG_REGULARIZATION}"
)

initial_weights = np.zeros(x_train.shape[1])
regularization = LOGREG_REGULARIZATION.lower()
if regularization == "l1":
    w_log, loss_log = reg_logistic_regression_lasso(
        y_train_01,
        x_train,
        lambda_=LOGREG_LAMBDA,
        initial_w=initial_weights,
        max_iters=LOGREG_MAX_ITERS,
        gamma=LOGREG_GAMMA,
    )
elif regularization == "l2":
    w_log, loss_log = reg_logistic_regression(
        y_train_01,
        x_train,
        lambda_=LOGREG_LAMBDA,
        initial_w=initial_weights,
        max_iters=LOGREG_MAX_ITERS,
        gamma=LOGREG_GAMMA,
    )
else:
    raise ValueError(
        f"Unsupported regularization '{LOGREG_REGULARIZATION}'. Use 'l1' or 'l2'."
    )

# Turn probabilities into hard labels with the chosen threshold
y_pred_proba = sigmoid(x_eval @ w_log)
y_pred = np.where(y_pred_proba >= LOGREG_THRESHOLD, 1, -1)

if RUN_SUBMISSION:
    # Save predictions in the required submission format
    create_csv_submission(test_ids, y_pred, SUBMISSION_FILENAME)
    print(f"Submission file saved to '{SUBMISSION_FILENAME}'.")
    np.savetxt(WEIGHTS_FILENAME, w_log, delimiter=",")
    print("Model weights saved.")
else:
    # Evaluate on the held-out validation split
    accuracy = compute_accuracy(y_eval, y_pred)
    f1 = compute_f1_score(y_eval, y_pred)
    print(
        f"\nValidation metrics -> F1: {f1:.4f} | Accuracy: {accuracy:.4f} | Loss: {loss_log:.4f}"
    )
