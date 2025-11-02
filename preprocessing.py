import numpy as np
from helpers import *
from implementations import *


def load_raw_data(data_path="data/dataset", save_path="data/unprocessed_data.npz"):
    """
    Load raw CSV data and save as NPZ file for faster loading.

    Args:
        data_path: Path to CSV dataset folder
        save_path: Path to save NPZ file

    Returns:
        x_train, x_test, y_train, train_ids, test_ids: Raw data arrays
    """
    print(f"[load_raw_data] Reading CSV files from {data_path}...")

    # Load CSV data
    x_train, x_test, y_train, train_ids, test_ids = load_csv_data(
        data_path, sub_sample=False
    )

    # Save as NPZ for faster future loading
    np.savez(
        save_path,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        train_ids=train_ids,
        test_ids=test_ids,
    )

    print(
        f"[load_raw_data] Saved NPZ cache to {save_path} (train {x_train.shape}, test {x_test.shape})"
    )

    return x_train, x_test, y_train, train_ids, test_ids


def load_processed_data(data_path="data/unprocessed_data.npz"):
    """
    Load previously saved NPZ data file.

    Args:
        data_path: Path to NPZ data file

    Returns:
        x_train, x_test, y_train, train_ids, test_ids: Raw data arrays
    """
    print(f"[load_processed_data] Loading NPZ from {data_path}...")

    data = np.load(data_path)
    x_train = data["x_train"]
    x_test = data["x_test"]
    y_train = data["y_train"]
    train_ids = data["train_ids"]
    test_ids = data["test_ids"]

    print(
        f"[load_processed_data] Loaded arrays: train {x_train.shape}, test {x_test.shape}"
    )
    return x_train, x_test, y_train, train_ids, test_ids


def save_processed_data(
    x_train,
    x_test,
    y_train,
    train_ids,
    test_ids,
    preprocessing_info,
    save_path="data/processed_data.npz",
):
    """
    Save processed data and preprocessing information.

    Args:
        x_train, x_test, y_train: Processed data
        train_ids, test_ids: ID arrays
        preprocessing_info: Dictionary with preprocessing parameters
        save_path: Path to save processed data
    """
    np.savez(
        save_path,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        train_ids=train_ids,
        test_ids=test_ids,
        preprocessing_info=preprocessing_info,
    )

    print(f"[save_processed_data] Wrote processed data to {save_path}")


def get_column_mapping():
    """
    Create mapping between column names and their indices.
    Note: This excludes the 'Id' column (index 0) since it's removed during data loading.

    Returns:
        column_to_index: Dictionary mapping column names to array indices
        index_to_column: Dictionary mapping array indices to column names
    """
    # Original CSV column names (including Id which gets removed)
    csv_columns = [
        "Id",
        "_STATE",
        "FMONTH",
        "IDATE",
        "IMONTH",
        "IDAY",
        "IYEAR",
        "DISPCODE",
        "SEQNO",
        "_PSU",
        "CTELENUM",
        "PVTRESD1",
        "COLGHOUS",
        "STATERES",
        "CELLFON3",
        "LADULT",
        "NUMADULT",
        "NUMMEN",
        "NUMWOMEN",
        "CTELNUM1",
        "CELLFON2",
        "CADULT",
        "PVTRESD2",
        "CCLGHOUS",
        "CSTATE",
        "LANDLINE",
        "HHADULT",
        "GENHLTH",
        "PHYSHLTH",
        "MENTHLTH",
        "POORHLTH",
        "HLTHPLN1",
        "PERSDOC2",
        "MEDCOST",
        "CHECKUP1",
        "BPHIGH4",
        "BPMEDS",
        "BLOODCHO",
        "CHOLCHK",
        "TOLDHI2",
        "CVDSTRK3",
        "ASTHMA3",
        "ASTHNOW",
        "CHCSCNCR",
        "CHCOCNCR",
        "CHCCOPD1",
        "HAVARTH3",
        "ADDEPEV2",
        "CHCKIDNY",
        "DIABETE3",
        "DIABAGE2",
        "SEX",
        "MARITAL",
        "EDUCA",
        "RENTHOM1",
        "NUMHHOL2",
        "NUMPHON2",
        "CPDEMO1",
        "VETERAN3",
        "EMPLOY1",
        "CHILDREN",
        "INCOME2",
        "INTERNET",
        "WEIGHT2",
        "HEIGHT3",
        "PREGNANT",
        "QLACTLM2",
        "USEEQUIP",
        "BLIND",
        "DECIDE",
        "DIFFWALK",
        "DIFFDRES",
        "DIFFALON",
        "SMOKE100",
        "SMOKDAY2",
        "STOPSMK2",
        "LASTSMK2",
        "USENOW3",
        "ALCDAY5",
        "AVEDRNK2",
        "DRNK3GE5",
        "MAXDRNKS",
        "FRUITJU1",
        "FRUIT1",
        "FVBEANS",
        "FVGREEN",
        "FVORANG",
        "VEGETAB1",
        "EXERANY2",
        "EXRACT11",
        "EXEROFT1",
        "EXERHMM1",
        "EXRACT21",
        "EXEROFT2",
        "EXERHMM2",
        "STRENGTH",
        "LMTJOIN3",
        "ARTHDIS2",
        "ARTHSOCL",
        "JOINPAIN",
        "SEATBELT",
        "FLUSHOT6",
        "FLSHTMY2",
        "IMFVPLAC",
        "PNEUVAC3",
        "HIVTST6",
        "HIVTSTD3",
        "WHRTST10",
        "PDIABTST",
        "PREDIAB1",
        "INSULIN",
        "BLDSUGAR",
        "FEETCHK2",
        "DOCTDIAB",
        "CHKHEMO3",
        "FEETCHK",
        "EYEEXAM",
        "DIABEYE",
        "DIABEDU",
        "CAREGIV1",
        "CRGVREL1",
        "CRGVLNG1",
        "CRGVHRS1",
        "CRGVPRB1",
        "CRGVPERS",
        "CRGVHOUS",
        "CRGVMST2",
        "CRGVEXPT",
        "VIDFCLT2",
        "VIREDIF3",
        "VIPRFVS2",
        "VINOCRE2",
        "VIEYEXM2",
        "VIINSUR2",
        "VICTRCT4",
        "VIGLUMA2",
        "VIMACDG2",
        "CIMEMLOS",
        "CDHOUSE",
        "CDASSIST",
        "CDHELP",
        "CDSOCIAL",
        "CDDISCUS",
        "WTCHSALT",
        "LONGWTCH",
        "DRADVISE",
        "ASTHMAGE",
        "ASATTACK",
        "ASERVIST",
        "ASDRVIST",
        "ASRCHKUP",
        "ASACTLIM",
        "ASYMPTOM",
        "ASNOSLEP",
        "ASTHMED3",
        "ASINHALR",
        "HAREHAB1",
        "STREHAB1",
        "CVDASPRN",
        "ASPUNSAF",
        "RLIVPAIN",
        "RDUCHART",
        "RDUCSTRK",
        "ARTTODAY",
        "ARTHWGT",
        "ARTHEXER",
        "ARTHEDU",
        "TETANUS",
        "HPVADVC2",
        "HPVADSHT",
        "SHINGLE2",
        "HADMAM",
        "HOWLONG",
        "HADPAP2",
        "LASTPAP2",
        "HPVTEST",
        "HPLSTTST",
        "HADHYST2",
        "PROFEXAM",
        "LENGEXAM",
        "BLDSTOOL",
        "LSTBLDS3",
        "HADSIGM3",
        "HADSGCO1",
        "LASTSIG3",
        "PCPSAAD2",
        "PCPSADI1",
        "PCPSARE1",
        "PSATEST1",
        "PSATIME",
        "PCPSARS1",
        "PCPSADE1",
        "PCDMDECN",
        "SCNTMNY1",
        "SCNTMEL1",
        "SCNTPAID",
        "SCNTWRK1",
        "SCNTLPAD",
        "SCNTLWK1",
        "SXORIENT",
        "TRNSGNDR",
        "RCSGENDR",
        "RCSRLTN2",
        "CASTHDX2",
        "CASTHNO2",
        "EMTSUPRT",
        "LSATISFY",
        "ADPLEASR",
        "ADDOWN",
        "ADSLEEP",
        "ADENERGY",
        "ADEAT1",
        "ADFAIL",
        "ADTHINK",
        "ADMOVE",
        "MISTMNT",
        "ADANXEV",
        "QSTVER",
        "QSTLANG",
        "MSCODE",
        "_STSTR",
        "_STRWT",
        "_RAWRAKE",
        "_WT2RAKE",
        "_CHISPNC",
        "_CRACE1",
        "_CPRACE",
        "_CLLCPWT",
        "_DUALUSE",
        "_DUALCOR",
        "_LLCPWT",
        "_RFHLTH",
        "_HCVU651",
        "_RFHYPE5",
        "_CHOLCHK",
        "_RFCHOL",
        "_LTASTH1",
        "_CASTHM1",
        "_ASTHMS1",
        "_DRDXAR1",
        "_PRACE1",
        "_MRACE1",
        "_HISPANC",
        "_RACE",
        "_RACEG21",
        "_RACEGR3",
        "_RACE_G1",
        "_AGEG5YR",
        "_AGE65YR",
        "_AGE80",
        "_AGE_G",
        "HTIN4",
        "HTM4",
        "WTKG3",
        "_BMI5",
        "_BMI5CAT",
        "_RFBMI5",
        "_CHLDCNT",
        "_EDUCAG",
        "_INCOMG",
        "_SMOKER3",
        "_RFSMOK3",
        "DRNKANY5",
        "DROCDY3_",
        "_RFBING5",
        "_DRNKWEK",
        "_RFDRHV5",
        "FTJUDA1_",
        "FRUTDA1_",
        "BEANDAY_",
        "GRENDAY_",
        "ORNGDAY_",
        "VEGEDA1_",
        "_MISFRTN",
        "_MISVEGN",
        "_FRTRESP",
        "_VEGRESP",
        "_FRUTSUM",
        "_VEGESUM",
        "_FRTLT1",
        "_VEGLT1",
        "_FRT16",
        "_VEG23",
        "_FRUITEX",
        "_VEGETEX",
        "_TOTINDA",
        "METVL11_",
        "METVL21_",
        "MAXVO2_",
        "FC60_",
        "ACTIN11_",
        "ACTIN21_",
        "PADUR1_",
        "PADUR2_",
        "PAFREQ1_",
        "PAFREQ2_",
        "_MINAC11",
        "_MINAC21",
        "STRFREQ_",
        "PAMISS1_",
        "PAMIN11_",
        "PAMIN21_",
        "PA1MIN_",
        "PAVIG11_",
        "PAVIG21_",
        "PA1VIGM_",
        "_PACAT1",
        "_PAINDX1",
        "_PA150R2",
        "_PA300R2",
        "_PA30021",
        "_PASTRNG",
        "_PAREC1",
        "_PASTAE1",
        "_LMTACT1",
        "_LMTWRK1",
        "_LMTSCL1",
        "_RFSEAT2",
        "_RFSEAT3",
        "_FLSHOT6",
        "_PNEUMO2",
        "_AIDTST3",
    ]

    # Remove 'Id' column since it's excluded during data loading
    feature_columns = csv_columns[1:]  # Skip the 'Id' column

    # Create mappings
    column_to_index = {col: idx for idx, col in enumerate(feature_columns)}
    index_to_column = {idx: col for idx, col in enumerate(feature_columns)}

    return column_to_index, index_to_column


def select_features_by_name(x_train, x_test, feature_names):
    """
    Select subset of features by their column names.

    Args:
        x_train: Training features array
        x_test: Test features array
        feature_names: List of column names to keep

    Returns:
        x_train_selected: Training features with selected columns only
        x_test_selected: Test features with selected columns only
        selected_indices: Array indices of selected features
        feature_info: Dictionary with selection information
    """
    print(f"Selecting features by name...")

    # Get column mapping
    column_to_index, index_to_column = get_column_mapping()

    # Convert feature names to indices
    selected_indices = []
    valid_features = []
    invalid_features = []

    for name in feature_names:
        if name in column_to_index:
            selected_indices.append(column_to_index[name])
            valid_features.append(name)
        else:
            invalid_features.append(name)

    if invalid_features:
        print(f"Warning: Invalid feature names (ignored): {invalid_features}")

    if not selected_indices:
        raise ValueError("No valid feature names found!")

    # Sort indices to maintain original order
    selected_indices = sorted(selected_indices)
    valid_features = [index_to_column[idx] for idx in selected_indices]

    # Select features
    x_train_selected = x_train[:, selected_indices]
    x_test_selected = x_test[:, selected_indices]

    print(f"Selected {len(selected_indices)} features from {x_train.shape[1]} total")
    print(f"New shape: train={x_train_selected.shape}, test={x_test_selected.shape}")

    return x_train_selected, x_test_selected, selected_indices


def drop_high_missing_features(
    x_train,
    x_test,
    threshold=0.75,
    missing_codes=[9, 98, 99, 999, 999999, 99000, 99900],
):
    """
    Drop features that have more missing values than the specified threshold.

    Args:
        x_train: Training features
        x_test: Test features
        threshold: Minimum proportion of non-missing values required to keep a feature (default: 0.75)
        missing_codes: List of codes that represent missing values (NaNs are always treated as missing)

    Returns:
        x_train_filtered, x_test_filtered: Arrays with high-missing features removed
        kept_features_mask: Boolean mask indicating which features were kept
    """
    print(
        f"[drop_high_missing_features] Evaluating missingness (threshold {threshold:.0%})..."
    )

    # Convert to float for calculations
    x_train_float = x_train.astype(float)

    # Count missing values in each feature
    # Start by flagging existing NaNs as missing
    missing_mask = np.isnan(x_train_float)
    for code in missing_codes:
        missing_mask |= x_train_float == code

    # Calculate proportion of missing values per feature
    missing_proportions = np.mean(missing_mask, axis=0)
    kept_features_mask = missing_proportions <= (1 - threshold)

    # Filter features
    x_train_filtered = x_train[:, kept_features_mask]
    x_test_filtered = x_test[:, kept_features_mask]

    dropped_count = np.sum(~kept_features_mask)
    print(
        f"[drop_high_missing_features] Dropped {dropped_count}, kept {x_train_filtered.shape[1]} features."
    )

    return x_train_filtered, x_test_filtered, kept_features_mask


def handle_missing_values(
    x_train,
    x_test,
    strategy="zero",
    missing_codes_zero=[8, 88, 888, 555],
    missing_codes=[7, 9, 98, 77, 99, 777, 999, 777777, 999999, 99000, 99900],
):
    """
    Handle missing values in the dataset.

    Args:
        x_train: Training features
        x_test: Test features
        strategy: Strategy for handling NaN values ("zero", "median", "mean")
        missing_codes: List of codes that represent missing values

    Returns:
        x_train_clean, x_test_clean: Arrays with handled missing values
    """
    print(f"[handle_missing_values] Applying '{strategy}' strategy...")

    # Convert to float and handle existing NaN values
    x_train_clean = x_train.astype(float)
    x_test_clean = x_test.astype(float)

    # Replace missing codes with NaN
    for code in missing_codes_zero:
        x_train_clean[x_train_clean == code] = np.nan
        x_test_clean[x_test_clean == code] = np.nan

    x_train_clean = np.nan_to_num(x_train_clean, nan=0)
    x_test_clean = np.nan_to_num(x_test_clean, nan=0)

    for code in missing_codes:
        x_train_clean[x_train_clean == code] = np.nan
        x_test_clean[x_test_clean == code] = np.nan
    # Apply strategy
    if strategy == "median":
        # Fill with median of each feature (calculated from training data)
        for i in range(x_train_clean.shape[1]):
            median_val = np.nanmedian(x_train_clean[:, i])
            x_train_clean[np.isnan(x_train_clean[:, i]), i] = median_val
            x_test_clean[np.isnan(x_test_clean[:, i]), i] = median_val
    elif strategy == "mean":
        # Fill with mean of each feature (calculated from training data)
        for i in range(x_train_clean.shape[1]):
            mean_val = np.nanmean(x_train_clean[:, i])
            x_train_clean[np.isnan(x_train_clean[:, i]), i] = mean_val
            x_test_clean[np.isnan(x_test_clean[:, i]), i] = mean_val

    print(
        f"[handle_missing_values] Remaining NaN -> train {np.sum(np.isnan(x_train_clean))}, test {np.sum(np.isnan(x_test_clean))}"
    )
    return x_train_clean, x_test_clean


def standardize_features(x_train, x_test, method="zscore"):
    """
    Standardize features using training data statistics.

    Args:
        x_train: Training features
        x_test: Test features
        method: Standardization method ("zscore", "minmax", "robust")

    Returns:
        x_train_std, x_test_std: Standardized features
        scaler_params: Parameters used for scaling (for inverse transform if needed)
    """
    print(f"[standardize_features] Using '{method}' scaling...")

    if method == "zscore":
        # Z-score normalization: (x - mean) / std
        mean_train = np.mean(x_train, axis=0)
        std_train = np.std(x_train, axis=0)

        # Avoid division by zero
        std_train[std_train == 0] = 1

        x_train_std = (x_train - mean_train) / std_train
        x_test_std = (x_test - mean_train) / std_train

        scaler_params = {"mean": mean_train, "std": std_train, "method": "zscore"}

    elif method == "minmax":
        # Min-max normalization: (x - min) / (max - min)
        min_train = np.min(x_train, axis=0)
        max_train = np.max(x_train, axis=0)

        # Avoid division by zero
        range_train = max_train - min_train
        range_train[range_train == 0] = 1

        x_train_std = (x_train - min_train) / range_train
        x_test_std = (x_test - min_train) / range_train

        scaler_params = {"min": min_train, "max": max_train, "method": "minmax"}

    elif method == "robust":
        # Robust scaling: (x - median) / IQR
        median_train = np.median(x_train, axis=0)
        q75_train = np.percentile(x_train, 75, axis=0)
        q25_train = np.percentile(x_train, 25, axis=0)
        iqr_train = q75_train - q25_train

        # Avoid division by zero
        iqr_train[iqr_train == 0] = 1

        x_train_std = (x_train - median_train) / iqr_train
        x_test_std = (x_test - median_train) / iqr_train

        scaler_params = {"median": median_train, "iqr": iqr_train, "method": "robust"}

    print(
        f"[standardize_features] Train range after scaling: min {np.min(x_train_std):.3f}, max {np.max(x_train_std):.3f}"
    )
    return x_train_std, x_test_std, scaler_params


def add_bias_term(x_train, x_test):
    """
    Add bias term (column of ones) to feature matrices.

    Args:
        x_train: Training features
        x_test: Test features

    Returns:
        x_train_bias, x_test_bias: Features with bias column prepended
    """
    # Create bias columns
    bias_train = np.ones((x_train.shape[0], 1))
    bias_test = np.ones((x_test.shape[0], 1))

    # Prepend bias term to features
    x_train_bias = np.hstack([bias_train, x_train])
    x_test_bias = np.hstack([bias_test, x_test])

    print(
        f"[add_bias_term] Added column of ones -> train {x_train_bias.shape}, test {x_test_bias.shape}"
    )
    return x_train_bias, x_test_bias


def remove_constant_features(x_train, x_test, threshold=1e-6):
    """
    Remove features with constant or near-constant values.

    Args:
        x_train: Training features
        x_test: Test features
        threshold: Minimum standard deviation to keep feature

    Returns:
        x_train_filtered, x_test_filtered: Features with constant features removed
        feature_mask: Boolean mask indicating which features were kept
    """
    print("[remove_constant_features] Checking feature variance...")

    # Calculate standard deviation of each feature
    feature_std = np.std(x_train, axis=0)
    feature_mask = feature_std > threshold

    # Filter features
    x_train_filtered = x_train[:, feature_mask]
    x_test_filtered = x_test[:, feature_mask]

    removed_count = np.sum(~feature_mask)
    print(
        f"[remove_constant_features] Dropped {removed_count} low-variance features; {x_train_filtered.shape[1]} remain."
    )

    return x_train_filtered, x_test_filtered, feature_mask


def add_logical_interactions(
    interacting_features_dict, x_train, x_test, feature_names=None
):
    """
    Adds logical interaction (AND) features to training and test sets.

    Args:
        interacting_features_dict: Dict mapping new feature names to list of existing feature names
        x_train: Training feature matrix (numpy array)
        x_test: Test feature matrix (numpy array)
        feature_names: Optional ordered list of feature names aligned with columns in x_train/x_test

    Returns:
        x_train_fe, x_test_fe: Training and test sets with new features added
    """
    if feature_names is not None:
        column_to_index = {name: idx for idx, name in enumerate(feature_names)}
        feature_names_updated = list(feature_names)
    else:
        column_to_index, _ = get_column_mapping()
        feature_names_updated = None

    def clean_binary(col):
        """Convert feature to boolean array: 1 -> True, 0 -> False"""
        return col == 1

    def create_interaction(indices, x):
        """Create a single logical interaction column from a list of column indices"""
        interaction_term = clean_binary(x[:, indices[0]])
        for idx in indices[1:]:
            interaction_term = interaction_term & clean_binary(x[:, idx])
        return interaction_term.reshape(-1, 1)

    # Add interactions to both datasets
    for new_feature_name, feature_list in interacting_features_dict.items():
        missing_features = [f for f in feature_list if f not in column_to_index]
        if missing_features:
            print(
                f"→ Skipping logical interaction feature '{new_feature_name}' (missing features: {missing_features})"
            )
            continue

        indices = [column_to_index[name] for name in feature_list]
        x_train = np.hstack([x_train, create_interaction(indices, x_train)])
        x_test = np.hstack([x_test, create_interaction(indices, x_test)])
        if feature_names_updated is not None:
            feature_names_updated.append(new_feature_name)
        print(
            f"→ Added logical interaction feature '{new_feature_name}' from: {feature_list}"
        )

    if feature_names_updated is not None:
        return x_train, x_test, feature_names_updated
    return x_train, x_test


def convert_frequencies_per_month(x, feature_names=None):
    """
    Convert frequency-coded features to per month values.
    Args:
        x: Feature matrix
        feature_names: Optional ordered list of feature names aligned with columns in x
    Returns:
        x: Feature matrix with converted frequency features
    """
    # 1__ = per week, 2__ = per month
    list_12 = ["ALCDAY5", "EXEROFT1", "EXEROFT2", "STRENGTH"]
    # 1__ = per day, 2__ = per week, 3__ = per month, 4__ = per year
    list_1234 = [
        "FEETCHK2",
        "FRUITJU1",
        "FRUIT1",
        "FVBEANS",
        "FVGREEN ",
        "FVORANG",
        "VEGETAB1",
        "BLDSUGAR",
        "LONGWTCH",
    ]
    if feature_names is None:
        column_to_index, _ = get_column_mapping()
    else:
        column_to_index = {name: idx for idx, name in enumerate(feature_names)}
    indices_12 = [column_to_index[name] for name in list_12 if name in column_to_index]
    indices_1234 = [
        column_to_index[name] for name in list_1234 if name in column_to_index
    ]
    for idx in indices_12:
        col = x[:, idx]
        for i, value in enumerate(col):
            if 101 <= value <= 199:  # per week
                col[i] = (value - 100) * (30 / 7)
            elif 201 <= value <= 299:  # per month
                col[i] = value - 200
        x[:, idx] = col
    for idx in indices_1234:
        col = x[:, idx]
        for i, value in enumerate(col):
            if 101 <= value <= 199:  # per day
                col[i] = (value - 100) * 30
            elif 201 <= value <= 299:  # per week
                col[i] = (value - 200) * (30 / 7)
            elif value == 300:  # less than once a month
                col[i] = 0
            elif 301 <= value <= 399:  # per month
                col[i] = value - 300
            elif 401 <= value <= 499:  # per year
                col[i] = (value - 400) / 12
        x[:, idx] = col
    print(
        f"[convert_frequencies_per_month] Converted {len(indices_12) + len(indices_1234)} features to monthly scale."
    )
    return x


def oversample_minority_class(x_train, y_train, seed=None):
    """
    Oversample the minority class in the training data to balance class distribution.

    Args:
        x_train: Training features
        y_train: Training labels
        seed: Optional random seed for reproducibility
    Returns:
        x_train_balanced, y_train_balanced: Balanced training data
    """
    # Identify the classes and their counts
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    max_count = np.max(class_counts)

    x_train_balanced = x_train.copy()
    y_train_balanced = y_train.copy()
    rng = np.random.default_rng(seed)

    # Oversample each class to match the maximum class count
    for cls, count in zip(unique_classes, class_counts):
        if count < max_count:
            # Find indices of the current class
            cls_indices = np.where(y_train == cls)[0]
            # Calculate how many samples to add
            samples_to_add = max_count - count
            # Randomly sample with replacement
            additional_indices = rng.choice(
                cls_indices, size=samples_to_add, replace=True
            )
            x_train_balanced = np.vstack(
                (x_train_balanced, x_train[additional_indices])
            )
            y_train_balanced = np.hstack(
                (y_train_balanced, y_train[additional_indices])
            )

    return x_train_balanced, y_train_balanced


def one_hot_encoding(
    x,
    categorical_features,
    categories_dict=None,
    fit=True,
    drop_first=True,
    feature_names=None,
):
    """
    One-hot encode selected categorical columns in a 2D NumPy array.
    NaNs are treated as missing (rows of zeros).

    Parameters
    ----------
    x : np.ndarray
        2D array of data (rows = samples, cols = features)
    categorical_features : list of str
        Names of columns to one-hot encode
    categories_dict : dict, optional
        Pre-defined categories for each feature (used for test data)
    fit : bool, optional
        Whether to fit categories from data (True for train, False for test)
    drop_first : bool, optional
        Whether to drop the first category in each feature
    feature_names : list of str, optional
        Ordered list of feature names aligned with columns in x

    Returns
    -------
    x_encoded : np.ndarray
        2D array with categorical columns one-hot encoded
    encoded_feature_names : list of str
        Names of the new encoded columns
    categories_dict : dict
        Dictionary of categories for each feature (for test data encoding)
    """
    x = np.asarray(x)
    encoded_columns = []
    encoded_feature_names = []
    if categories_dict is None:
        categories_dict = {}

    if feature_names is None:
        column_to_index, _ = get_column_mapping()
        feature_names_aligned = None
    else:
        column_to_index = {name: idx for idx, name in enumerate(feature_names)}
        feature_names_aligned = list(feature_names)

    for name in categorical_features:
        if name not in column_to_index:
            continue  # skip if column name not found

        col_idx = column_to_index[name]
        x_col = x[:, col_idx]

        if fit:
            # Get unique categories from training data
            unique_vals = np.unique(x_col)
            # Sort categories for consistency
            categories = np.sort(unique_vals).tolist()
            # Drop first category if needed
            if drop_first and len(categories) > 1:
                categories = categories[1:]
            categories_dict[name] = categories
        else:
            # Use pre-defined categories from training data
            categories = categories_dict.get(name, [])

        # Encode using the categories
        encoded = np.zeros((len(x), len(categories)), dtype=int)
        for i, cat in enumerate(categories):
            encoded[x_col == cat, i] = 1

        # Store
        encoded_columns.append(encoded)
        encoded_feature_names.extend([f"{name}_{cat}" for cat in categories])

    # Keep non-categorical columns
    categorical_indices = [
        column_to_index[name]
        for name in categorical_features
        if name in column_to_index
    ]
    non_categorical = np.delete(x, categorical_indices, axis=1)
    if feature_names_aligned is not None:
        non_categorical_names = [
            name
            for idx, name in enumerate(feature_names_aligned)
            if idx not in categorical_indices
        ]
        updated_feature_names = non_categorical_names + encoded_feature_names
    else:
        updated_feature_names = None

    # Combine all
    x_encoded = np.hstack([non_categorical] + encoded_columns)

    if fit:
        print(
            f"[one_hot_encoding] Encoded {len(categorical_features)} cols -> {len(encoded_feature_names)} features."
        )

    if updated_feature_names is not None:
        return x_encoded, encoded_feature_names, categories_dict, updated_feature_names
    return x_encoded, encoded_feature_names, categories_dict


def preprocess_pipeline(
    x_train,
    x_test,
    y_train,
    missing_strategy="zero",
    standardization="zscore",
    remove_constants=True,
    add_bias=True,
    convert_frequencies=True,
    add_interaction_features=True,
    one_hot_encode=True,
    selected_features=None,
    feature_categories=None,
    missing_threshold=0.8,
    oversample=False,
    oversample_seed=None,
):
    """
    Complete preprocessing pipeline combining all steps.

    Args:
        x_train, x_test, y_train: Raw data
        missing_strategy: Strategy for handling missing values
        standardization: Standardization method
        remove_constants: Whether to remove constant features
        add_bias: Whether to add bias term
        selected_features: List of feature names to select (optional)
        feature_categories: List of feature categories to select (optional)
        convert_frequencies: Whether to convert frequency features to per month values
        missing_threshold: Minimum proportion of non-missing values to keep a feature (default: 0.75)
        oversample: Whether to perform class-balanced oversampling on the training set

    Returns:
        x_train_processed, x_test_processed, y_train: Processed data
        preprocessing_info: Dictionary with preprocessing parameters
    """
    print("\n=== Preprocessing pipeline started ===")

    preprocessing_info = {
        "missing_strategy": missing_strategy,
        "standardization": standardization,
        "remove_constants": remove_constants,
        "add_bias": add_bias,
        "convert_frequencies": convert_frequencies,
        "add_interaction_features": add_interaction_features,
        "one_hot_encode": one_hot_encode,
        "missing_threshold": missing_threshold,
        "oversample": oversample,
        "oversample_seed": oversample_seed,
    }

    # Track feature names alongside arrays for operations needing column lookup
    _, index_to_column = get_column_mapping()
    current_feature_names = [index_to_column[i] for i in range(len(index_to_column))]

    # Work on float copies to avoid unintended casting during transformations
    x_train_current = np.array(x_train, dtype=float, copy=True)
    x_test_current = np.array(x_test, dtype=float, copy=True)

    # Step 0: Convert frequency features to per month values (optional)
    if convert_frequencies:
        x_train_current = convert_frequencies_per_month(
            x_train_current, current_feature_names
        )
        x_test_current = convert_frequencies_per_month(
            x_test_current, current_feature_names
        )

    # Step 1: Drop features with too many missing values
    x_train_filtered, x_test_filtered, missing_mask = drop_high_missing_features(
        x_train_current, x_test_current, threshold=missing_threshold
    )
    preprocessing_info["missing_features_mask"] = missing_mask
    x_train_current, x_test_current = x_train_filtered, x_test_filtered
    current_feature_names = [
        name for name, keep in zip(current_feature_names, missing_mask) if keep
    ]

    # Step 2: Handle remaining missing values
    x_train_clean, x_test_clean = handle_missing_values(
        x_train_current,
        x_test_current,
        strategy=missing_strategy,
    )

    # Step 2: Remove constant features (optional)
    if remove_constants:
        x_train_clean, x_test_clean, feature_mask = remove_constant_features(
            x_train_clean, x_test_clean
        )
        preprocessing_info["feature_mask"] = feature_mask
        current_feature_names = [
            name for name, keep in zip(current_feature_names, feature_mask) if keep
        ]

    # Step 2.2: add logical interaction features (optional)
    if add_interaction_features:
        interacting_features_dict = {
            "HEAVY_SMOKER": ["SMOKE100", "LASTSMK2", "USENOW3"],
            "SEVERE_ARTHRITIS": ["LMTJOIN3", "ARTHDIS2", "ARTHSOCL"],
            "HIGH_BLOOD_PRESSURE": ["BPHIGH4", "BPMEDS"],
            "BLOOD_CHOLESTEROL_ISSUE": ["BLOODCHO", "CHOLCHK", "TOLDHI2"],
            "PHYSICAL_LIMITATION": ["DIFFWALK", "DIFFDRES", "DIFFALON", "USEEQUIP"],
            "DIABETIC": ["PDIABTST", "PREDIAB1", "INSULIN"],
        }

        x_train_clean, x_test_clean, current_feature_names = add_logical_interactions(
            interacting_features_dict,
            x_train_clean,
            x_test_clean,
            current_feature_names,
        )

    # Step 2.3: One-hot encode categorical features (optional)
    if one_hot_encode:
        categorical_features = [
            "SEX",
            "MARITAL",
            "EDUCA",
            "RENTHOM1",
            "INCOME2",
            "EMPLOY1",
            "_CRACE1",
            "RCSGENDR",
            "RCSRLTN2",
            "SXORIENT",
            "TRNSGNDR",
            "SCNTLPAD",
            "SCNTPAID",
            "NUMHHOL2",
            "NUMPHON2",
            "VETERAN3",
            "INTERNET",
            "LANDLINE",
            "GENHLTH",
            "HLTHPLN1",
            "PERSDOC2",
            "BPHIGH4",
            "BPMEDS",
            "BLOODCHO",
            "CHOLCHK",
            "ASTHMA3",
            "ASTHNOW",
            "CDHOUSE",
            "CDASSIST",
            "CDHELP",
            "CDSOCIAL",
            "CDDISCUS",
            "_BMI5CAT",
            "_SMOKER3",
            "_RFSMOK3",
            "_DRNKANY5",
        ]
        pre_ohe_feature_names = list(current_feature_names)
        # First fit on training data
        (
            x_train_clean,
            encoded_feature_names,
            categories_dict,
            current_feature_names,
        ) = one_hot_encoding(
            x_train_clean,
            categorical_features,
            fit=True,
            drop_first=True,
            feature_names=pre_ohe_feature_names,
        )

        # Then transform test data using same categories
        x_test_clean, _, _, _ = one_hot_encoding(
            x_test_clean,
            categorical_features,
            categories_dict=categories_dict,
            fit=False,
            drop_first=True,
            feature_names=pre_ohe_feature_names,
        )
        preprocessing_info["encoded_feature_names"] = encoded_feature_names

    # Step 3: Standardize features
    x_train_std, x_test_std, scaler_params = standardize_features(
        x_train_clean, x_test_clean, method=standardization
    )
    preprocessing_info["scaler_params"] = scaler_params

    # Step 4: Add bias term (optional)
    if add_bias:
        x_train_final, x_test_final = add_bias_term(x_train_std, x_test_std)
    else:
        x_train_final, x_test_final = x_train_std, x_test_std

    # Step 5 (optional): Oversample training set after all transformations
    if oversample:
        class_labels, class_counts = np.unique(y_train, return_counts=True)
        print(f"[oversample] Before: {dict(zip(class_labels, class_counts))}")
        x_train_final, y_train = oversample_minority_class(
            x_train_final, y_train, seed=oversample_seed
        )
        class_labels_os, class_counts_os = np.unique(y_train, return_counts=True)
        print(f"[oversample] After: {dict(zip(class_labels_os, class_counts_os))}")
        preprocessing_info["class_distribution_before_oversample"] = dict(
            zip(class_labels, class_counts)
        )
        preprocessing_info["class_distribution_after_oversample"] = dict(
            zip(class_labels_os, class_counts_os)
        )

    print("=== Preprocessing pipeline finished ===")
    print(f"[summary] Train {x_train_final.shape} | Test {x_test_final.shape}")

    return x_train_final, x_test_final, y_train, preprocessing_info


# =================== MAIN EXECUTION ===================
if __name__ == "__main__":
    # Load raw data (uncomment first time to create NPZ file)
    # x_train_raw, x_test_raw, y_train, train_ids, test_ids = load_raw_data()

    # Load existing NPZ data
    x_train_raw, x_test_raw, y_train, train_ids, test_ids = load_processed_data(
        "data/unprocessed_data.npz"
    )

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
