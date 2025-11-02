from preprocessing import *
import numpy as np


if __name__ == "__main__":
    # Load raw data (uncomment first time to create NPZ file)
    x_train_raw, x_test_raw, y_train, train_ids, test_ids = load_raw_data()

    # Apply preprocessing pipeline
    x_train, x_test, y_train_processed, preprocessing_info = preprocess_pipeline(
        x_train_raw,
        x_test_raw,
        y_train,
        missing_strategy="median",
        standardization="zscore",
        remove_constants=False,
        convert_frequencies=True,
        add_bias=True,
        add_interaction_features=True,
        one_hot_encode=True,
        missing_threshold=0,
        oversample=False,
    )

    # Save processed data
    save_processed_data(
        x_train,
        x_test,
        y_train_processed,
        train_ids,
        test_ids,
        preprocessing_info,
        "data/processed_data.npz",
    )
    print("Preprocessing complete and data stored.")

    # === Run Configuration ===
    SEED = 339
    # submission, weights -> seed = 339 -> f1 = 0.447

    # === Logistic Regression Hyperparameters ===
    LOGREG_GAMMA = 0.5
    LOGREG_MAX_ITERS = 200
    LOGREG_LAMBDA = 5e-4
    LOGREG_THRESHOLD = 0.72
    LOGREG_REGULARIZATION = "l1"

    # === Submission Settings ===
    SUBMISSION_FILENAME = "submission_test.csv"
    WEIGHTS_FILENAME = "weights.csv"

    # Load already processed and cleaned data
    data = np.load("data/processed_data.npz")
    x_full = data["x_train"]
    y_full = data["y_train"]
    x_test = data["x_test"]
    test_ids = data["test_ids"]

    print(f"Loaded processed data: train={x_full.shape}, test={x_test.shape}")
    print(f"Label distribution (-1/1): {np.sum(y_full == -1)} / {np.sum(y_full == 1)}")

    # Use every available row for training before predicting on the test set
    x_train = x_full
    y_train = y_full
    x_eval = x_test
    print("\nRunning submission workflow (train on full data).")

    # Rebalance the training set only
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

    w_log, loss_log = reg_logistic_regression_lasso(
        y_train_01,
        x_train,
        lambda_=LOGREG_LAMBDA,
        initial_w=initial_weights,
        max_iters=LOGREG_MAX_ITERS,
        gamma=LOGREG_GAMMA,
    )

    # Turn probabilities into hard labels with the chosen threshold
    y_pred_proba = sigmoid(x_eval @ w_log)
    y_pred = np.where(y_pred_proba >= LOGREG_THRESHOLD, 1, -1)

    # Save predictions in the required submission format
    create_csv_submission(test_ids, y_pred, SUBMISSION_FILENAME)
    print(f"Submission file saved to '{SUBMISSION_FILENAME}'.")
    np.savetxt(WEIGHTS_FILENAME, w_log, delimiter=",")
    print("Model weights saved.")
