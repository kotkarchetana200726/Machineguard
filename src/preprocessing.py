"""Data preprocessing script for the MachinaGuard Predictive Maintenance project.

Loads the raw AI4I 2020 dataset without modifying it, removes identifier and
target-leakage columns, performs a stratified 80/20 train-test split, fits a
OneHotEncoder exclusively on the training set to encode 'Type', and saves the
resulting splits inside data/processed/.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


# Resolve paths relative to the project root so the script works from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Reproducibility and split configuration.
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Column definitions using the exact names from data/raw/ai4i2020.csv.
TARGET_COLUMN = "Machine failure"
ID_COLUMNS = ["UDI", "Product ID"]
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
CATEGORICAL_COLUMNS = ["Type"]
SENSOR_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """Load the raw dataset in read-only mode and validate expected columns."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. Ensure ai4i2020.csv is in data/raw/."
        )

    df = pd.read_csv(csv_path)
    expected_columns = (
        ID_COLUMNS
        + CATEGORICAL_COLUMNS
        + SENSOR_FEATURES
        + [TARGET_COLUMN]
        + FAILURE_MODE_COLUMNS
    )
    missing_columns = [col for col in expected_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {missing_columns}")

    return df


def separate_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate target y ('Machine failure') and clean input features X.

    Removes:
    - UDI and Product ID: arbitrary identifiers with no predictive physical meaning.
    - TWF, HDF, PWF, OSF, RNF: post-failure mode indicators that would leak the
      target outcome if used as model inputs.
    """
    # Extract target first so we never accidentally drop it before separating X and y.
    y = df[TARGET_COLUMN].copy()

    columns_to_drop = [TARGET_COLUMN] + ID_COLUMNS + FAILURE_MODE_COLUMNS
    X = df.drop(columns=columns_to_drop)
    return X, y


def split_train_test(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified 80/20 train-test split before any fitting occurs."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def encode_categorical_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit OneHotEncoder on X_train['Type'] only, then transform train and test.

    Fitting strictly on X_train prevents data leakage from the test set.
    """
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    # Fit and transform on training data only.
    train_encoded = encoder.fit_transform(X_train[CATEGORICAL_COLUMNS])
    # Apply the already-fitted encoder to test data (never fit on test data).
    test_encoded = encoder.transform(X_test[CATEGORICAL_COLUMNS])

    encoded_col_names = list(encoder.get_feature_names_out(CATEGORICAL_COLUMNS))

    # Keep original row indices so pd.concat aligns encoded columns with sensor columns.
    train_encoded_df = pd.DataFrame(
        train_encoded, columns=encoded_col_names, index=X_train.index
    )
    test_encoded_df = pd.DataFrame(
        test_encoded, columns=encoded_col_names, index=X_test.index
    )

    X_train_processed = pd.concat([X_train[SENSOR_FEATURES], train_encoded_df], axis=1)
    X_test_processed = pd.concat([X_test[SENSOR_FEATURES], test_encoded_df], axis=1)
    return X_train_processed, X_test_processed


def save_processed_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Save processed train and test DataFrames/Series as CSVs inside data/processed/."""
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(output_dir / "X_train.csv", index=False)
    X_test.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_frame(name=TARGET_COLUMN).to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_frame(name=TARGET_COLUMN).to_csv(output_dir / "y_test.csv", index=False)


def print_split_summary(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Print shapes and failure/non-failure class distributions for train and test splits."""
    print("=" * 60)
    print("PROCESSED DATASET SHAPES")
    print("=" * 60)
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape:  {y_test.shape}\n")

    print("Processed feature columns:")
    for col in X_train.columns:
        print(f"  - {col}")

    print("\n" + "=" * 60)
    print("CLASS DISTRIBUTION IN SPLITS (STRATIFIED CHECK)")
    print("=" * 60)
    labels = {0: "No Failure (0)", 1: "Machine Failure (1)"}

    for split_name, target_series in [("Training set (80%)", y_train), ("Testing set (20%)", y_test)]:
        print(f"\n{split_name} (n={len(target_series):,}):")
        counts = target_series.value_counts().sort_index()
        for value, count in counts.items():
            pct = (count / len(target_series)) * 100
            print(f"  - {labels.get(value, value)}: {count:,} ({pct:.2f}%)")


def main() -> None:
    """Execute the complete Task 2 preprocessing pipeline."""
    df = load_raw_data(RAW_DATA_PATH)
    print(f"Loaded raw dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"Actual columns: {list(df.columns)}\n")

    X, y = separate_features_and_target(df)
    X_train_raw, X_test_raw, y_train, y_test = split_train_test(X, y)
    X_train, X_test = encode_categorical_features(X_train_raw, X_test_raw)

    save_processed_splits(X_train, X_test, y_train, y_test, PROCESSED_DIR)
    print_split_summary(X_train, X_test, y_train, y_test)
    print(f"\nSaved processed files to: {PROCESSED_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
