# Project Overview
### Open `Report.pdf` for more details 
Logistic-regression solution for the EPFL Machine Learning course project. The objective is to predict chronic heart disease labels from the 2015 BRFSS health survey. Because the positive class is rare, the pipeline emphasises careful preprocessing, class balancing, and tuned decision thresholds to maximise F1-score while keeping the model interpretable.

## Goal, Data, and Modelling Choices
- **Goal** – Build a reliable classifier that can be submitted to the course leaderboard while remaining explainable.
- **Dataset** – BRFSS survey: numeric vitals (BMI, pulse, lab values) mixed with ordinal and nominal questions about behaviour, healthcare access, and demographics. Files live in `data/dataset/`.
- **Target variable** – Chronic heart disease indicator encoded in `y_train.csv` (`-1`/`1`).
- **Model choice** – Regularised logistic regression (L1/L2) satisfies the course requirement for linear methods and yields a probability score that can be thresholded to tune recall/precision.
- **Evaluation** – F1-score is the primary metric because of class imbalance; accuracy is tracked as supplementary feedback.
- **Submission flow** – After selecting hyperparameters via cross-validation, `main.py` retrains on all processed training rows and writes predictions for the hidden test set to `submission.csv`.

## Repository Map
| Path | Purpose |
|------|---------|
| `main.py` | Drives training/inference, toggles between validation split or full-data submission. |
| `preprocessing.py` | Modular feature-engineering pipeline and CLI entry point that produces `data/processed_data.npz`. |
| `hyperparameter_cross_validation.py` | Exhaustive grid-search with k-fold evaluation; results saved to `data/hyperparameter_search_results*.npy`. |
| `implementations.py` | Optimisation primitives (GD/SGD, ridge, logistic regression, regularised variants). |
| `helpers.py` | CSV data loader and submission writer. |
| `visualize_saved_results.py` | Plots stored cross-validation metrics and highlights the best run. |
| `data/` | Raw CSVs, cached NPZ datasets, sample submission. |
| `plots/` | Exploratory and tuning figures, including `plots/parameter_combinations_oversampled.png`. |
| `documents/` | Course notes and BRFSS variable descriptions. |

## Preprocessing Pipeline (`preprocessing.py`)
Every transformation is reproducible and stored alongside metadata in `data/processed_data.npz`. The main decisions:

1. **Missing-value strategy**  
   - Drop columns whose missingness exceeds a configurable threshold (default 20%).  
   - Replace survey sentinel codes by NaN, then impute with the median (robust to heavy-tailed distributions).

2. **Feature screening and scaling**  
   - Remove near-constant columns to avoid numerical instability.  
   - Apply z-score scaling (other options kept for experimentation) so logistic regression treats every feature on a comparable scale.

3. **Survey-specific engineering**  
   - Convert frequency-coded answers (daily/weekly/yearly) into a common monthly rate.  
   - Add curated boolean interactions capturing combined risks such as `HEAVY_SMOKER`, `BLOOD_CHOLESTEROL_ISSUE`, and `PHYSICAL_LIMITATION`.

4. **Categorical treatment**  
   - One-hot encode key socio-demographic features while preserving category dictionaries to ensure train/test alignment.

5. **Final touches**  
   - Optionally add a bias column before training.  
   - Perform class-balanced oversampling as the final step so only the training fold is duplicated; validation/test splits remain untouched.

The pipeline prints a concise progress log and stores masks, scaler parameters, category mappings, and class distributions for later reuse or inspection.

## Cross-Validation & Model Selection (`hyperparameter_cross_validation.py`)
Cross-validation reuses the exact preprocessing pipeline to ensure consistency between tuning and deployment. For each parameter combination we run deterministic k-fold splits (default `k=5`) and report F1/accuracy per validation fold. Oversampling can be toggled to evaluate its impact within the folds.

### Grid of Cross-Validated Parameters
| Parameter | Values explored | Motivation |
|-----------|-----------------|------------|
| Learning rate `γ` | {1e-2, 1e-1, 1e0} | Controls convergence speed; wider spread captures both conservative and aggressive updates. |
| Regularisation strength `λ` | {1e-4, 1e-3, 1e-2} | Balances bias/variance; small values retain signal while preventing weight explosion. |
| Regularisation type | {L1, L2} | L1 promotes sparsity for interpretability, L2 favours stability on correlated features. |
| Sigmoid threshold | {0.55, 0.70, 0.85} | Shifts the precision/recall trade-off to optimise F1 on the imbalanced dataset. |
| Missing-value threshold | {0.50, 0.65, 0.80} | Tests how aggressively to drop sparse columns before imputation. |
| Max iterations | {200} | Fixed at 200 after preliminary sweeps showed convergence within this budget. |

Results are saved to `data/hyperparameter_search_results*_oversampled.npy` (and the non-oversampled counterpart) and visualised in the figure below, which highlights the best-performing configuration when oversampling is enabled:

![Oversampled Hyperparameter Search](plots/parameter_combinations_oversampled.png)

The recommended hyperparameters are then passed to `main.py` to train on the full, processed dataset before generating the final submission.

## Running `main.py`
1. Confirm that `data/processed_data.npz` has been generated by the preprocessing pipeline (run `python preprocessing.py` if the file is missing).
2. From the repository root, execute the driver with `python main.py`.
3. Leave `RUN_SUBMISSION = False` to perform a quick train/validation check; the script will print F1, accuracy, and loss for the held-out slice.
4. Switch `RUN_SUBMISSION = True` when you are satisfied with the hyperparameters—`main.py` will retrain on every processed training row and export the predictions to `submission.csv` (and persist the weights to `weights.npy` by default).
