import numpy as np
from preprocessing import *
from implementations import *
from helpers import *
import itertools


def cross_validate_hyperparameters(
    x_train, y_train, k_fold=5, random_seed=42, use_oversampling=False
):
    """
    Test different hyperparameter combinations using different folds of the data.
    Each combination is tested on a different train/validation split to save time
    while still avoiding overfitting.

    Args:
        x_train: Training features
        y_train: Training labels
        k_fold: Number of folds (each combination gets a different fold)
        random_seed: Random seed for reproducibility
        use_oversampling: If True, applies oversampling to balance classes in training data

    Returns:
        results_dict: Dictionary containing all results
        best_params: Dictionary with best parameter combination
    """
    # Set random seed
    np.random.seed(random_seed)

    # Define parameter grids
    param_grid = {
        "lambda_": np.array(
            [8e-5, 1e-4, 2e-4]
        ),  # focus around the sweet spot seen in prior runs
        "gamma": np.array(
            [3e-1, 5e-1, 7e-1]
        ),  # concentrate on stable mid-range learning rates
        "max_iters": [200],  # convergence reached within this budget
        "standardization": ["zscore"],  # best-performing scaling choice so far
        "sigmoid_threshold": [
            0.7,
            0.75,
            0.8,
        ],  # emphasise higher cut-offs that boost F1
        "missing_threshold": [
            0.2,
            0.3,
            0.4,
        ],  # keep moderately lenient column filtering
        "regularization": ["l1"],  # retain both sparsity and stability options
    }

    # Store results
    results_dict = {
        "params": [],
        "accuracy": [],
        "f1_score": [],
        "fold_used": [],  # Keep track of which fold was used for each combination
    }

    # Create k-fold indices once
    n_samples = len(y_train)
    fold_size = n_samples // k_fold
    indices = np.random.permutation(n_samples)

    # Generate all parameter combinations
    param_combinations = [
        dict(zip(param_grid.keys(), v)) for v in itertools.product(*param_grid.values())
    ]

    total_combinations = len(param_combinations)
    print(
        f"Testing {total_combinations} hyperparameter combinations across {k_fold} folds."
    )

    # Iterate through parameter combinations
    for i, params in enumerate(param_combinations):
        # Select which fold to use for this combination
        fold = i % k_fold
        print(
            f"\n→ Combo {i+1:>3}/{total_combinations} | Fold {fold+1}/{k_fold} | λ={params['lambda_']:.1e}, γ={params['gamma']:.2f}, thresh={params['sigmoid_threshold']}"
        )

        # Split data into train and validation using the selected fold
        val_indices = indices[fold * fold_size : (fold + 1) * fold_size]
        train_indices = np.concatenate(
            [indices[: fold * fold_size], indices[(fold + 1) * fold_size :]]
        )

        x_train_fold = x_train[train_indices]
        y_train_fold = y_train[train_indices]
        x_val_fold = x_train[val_indices]
        y_val_fold = y_train[val_indices]

        # Preprocess data using current parameters
        x_train_processed, x_val_processed, y_train_processed, _ = preprocess_pipeline(
            x_train_fold,
            x_val_fold,
            y_train_fold,
            missing_strategy="median",
            standardization=params["standardization"],
            remove_constants=False,
            missing_threshold=params["missing_threshold"],
            oversample=use_oversampling,
        )

        # Convert labels to 0/1 for logistic regression training
        y_train_binary = (y_train_processed == 1).astype(float)

        # Initialize weights
        initial_w = np.zeros(x_train_processed.shape[1])

        # Train model using current parameters
        reg_type = params["regularization"].lower()
        if reg_type == "l1":
            w, loss = reg_logistic_regression_lasso(
                y_train_binary,
                x_train_processed,
                params["lambda_"],
                initial_w,
                params["max_iters"],
                params["gamma"],
            )
        elif reg_type == "l2":
            w, loss = reg_logistic_regression(
                y_train_binary,
                x_train_processed,
                params["lambda_"],
                initial_w,
                params["max_iters"],
                params["gamma"],
            )
        else:
            raise ValueError(
                f"Unsupported regularization '{params['regularization']}' in hyperparameter grid."
            )

        # Make predictions
        y_pred_proba = sigmoid(x_val_processed @ w)
        y_pred = (y_pred_proba > params["sigmoid_threshold"]).astype(int)
        y_pred[y_pred == 0] = -1  # Convert 0 to -1 for proper evaluation

        # Calculate metrics
        accuracy = compute_accuracy(y_val_fold, y_pred)
        f1 = compute_f1_score(y_val_fold, y_pred)

        # Store results for this parameter combination
        results_dict["params"].append(params)
        results_dict["accuracy"].append(accuracy)
        results_dict["f1_score"].append(f1)
        results_dict["fold_used"].append(fold)

        print(f"   Validation -> F1: {f1:.4f} | Acc: {accuracy:.4f}")

    # Find best parameters
    best_idx = np.argmax(results_dict["f1_score"])
    best_params = results_dict["params"][best_idx]

    print("\nBest combination:")
    print(
        f"  λ={best_params['lambda_']:.1e}, γ={best_params['gamma']:.2f}, "
        f"threshold={best_params['sigmoid_threshold']}, "
        f"miss_thresh={best_params['missing_threshold']}, "
        f"regularization={best_params['regularization']}"
    )
    print(
        f"  F1={results_dict['f1_score'][best_idx]:.4f} on fold {results_dict['fold_used'][best_idx]+1}"
    )

    return results_dict, best_params


if __name__ == "__main__":
    # Configuration
    USE_OVERSAMPLING = True  # Set to True to enable oversampling

    # Load data
    print("Loading raw training data...")
    x_train_raw, x_test_raw, y_train, train_ids, test_ids = load_processed_data(
        "data/unprocessed_data.npz"
    )

    # Perform cross-validation
    results_dict, best_params = cross_validate_hyperparameters(
        x_train_raw, y_train, use_oversampling=USE_OVERSAMPLING
    )

    # # Save results
    save_path = f'data/hyperparameter_search_results{"_oversampled" if USE_OVERSAMPLING else ""}.npy'
    save_dict = {"results": results_dict, "best_params": best_params}
    np.save(save_path, save_dict)
    sampling_label = "with oversampling" if USE_OVERSAMPLING else "without oversampling"
    print(f"\nSaved results {sampling_label} to {save_path}")
