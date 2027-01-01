"""Exploratory data analysis script for the AI4I 2020 Predictive Maintenance dataset.

Loads the raw CSV in read-only mode, inspects its schema and data quality,
prints summary statistics, and saves exploratory visualizations to reports/figures/.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so figures save cleanly from any terminal.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# Resolve paths relative to the project root so the script works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Group columns by role instead of treating every column as a sensor measurement.
ID_COLUMNS = ["UDI", "Product ID"]
CATEGORICAL_COLUMNS = ["Type"]
SENSOR_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the raw dataset from disk without modifying the source file."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Place ai4i2020.csv inside data/raw/."
        )
    return pd.read_csv(csv_path)


def inspect_basic_info(df: pd.DataFrame) -> None:
    """Print the first 5 rows, dataset dimensions, and column data types."""
    print("=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)
    rows, cols = df.shape
    print(f"Rows: {rows:,} | Columns: {cols}\n")

    print("First 5 rows:")
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(df.head(5))

    print("\nColumn names and data types:")
    for col_name, dtype in df.dtypes.items():
        print(f"  - {col_name:<25} {dtype}")
    print()


def check_data_quality(df: pd.DataFrame) -> None:
    """Check and print missing value counts per column and exact duplicate row count."""
    print("=" * 60)
    print("2. DATA QUALITY CHECKS")
    print("=" * 60)

    missing_counts = df.isna().sum()
    total_missing = int(missing_counts.sum())
    print(f"Total missing values: {total_missing}")
    if total_missing > 0:
        print(missing_counts[missing_counts > 0])

    duplicate_count = int(df.duplicated().sum())
    print(f"Duplicate rows: {duplicate_count}\n")


def summarize_statistics(df: pd.DataFrame) -> None:
    """Print descriptive statistics for sensor features and categorical counts."""
    print("=" * 60)
    print("3. STATISTICAL SUMMARY (SENSOR FEATURES)")
    print("=" * 60)
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(df[SENSOR_FEATURES].describe().T.round(2))

    print("\nProduct quality variant counts ('Type'):")
    for category, count in df["Type"].value_counts().items():
        pct = (count / len(df)) * 100
        print(f"  - {category}: {count:,} ({pct:.2f}%)")
    print()


def summarize_target_distribution(df: pd.DataFrame) -> pd.Series:
    """Count non-failure vs. machine failure records and print failure mode totals."""
    print("=" * 60)
    print("4. TARGET DISTRIBUTION (MACHINE FAILURE)")
    print("=" * 60)

    counts = df[TARGET_COLUMN].value_counts().sort_index()
    total = len(df)
    labels = {0: "No Failure (0)", 1: "Machine Failure (1)"}

    for value, count in counts.items():
        pct = (count / total) * 100
        print(f"  - {labels.get(value, value)}: {count:,} ({pct:.2f}%)")

    print("\nFailure mode indicator counts (not independent sensor inputs):")
    for mode in FAILURE_MODE_COLUMNS:
        print(f"  - {mode}: {int(df[mode].sum()):,}")
    print()
    return counts


def plot_failure_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """Save a bar chart comparing non-failure and machine-failure counts."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["No Failure (0)", "Machine Failure (1)"]
    colors = ["#4C72B0", "#C44E52"]

    bars = ax.bar(labels, counts.values, color=colors, width=0.55)
    total = len(df)
    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title("Machine Failure vs. Non-Failure Distribution", fontsize=12, pad=12)
    ax.set_ylabel("Number of Observations")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    output_path = output_dir / "failure_distribution.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    """Save a correlation heatmap for numerical sensor features and the target."""
    # Exclude UDI (arbitrary row ID) and post-hoc failure flags to focus on sensor correlations.
    numeric_cols = SENSOR_FEATURES + [TARGET_COLUMN]
    corr_matrix = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap: Sensor Features & Machine Failure", fontsize=12, pad=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()

    output_path = output_dir / "correlation_heatmap.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_sensor_distributions(df: pd.DataFrame, output_dir: Path) -> Path:
    """Save histograms with KDE curves for all 5 numerical sensor features."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()

    for idx, feature in enumerate(SENSOR_FEATURES):
        ax = axes_flat[idx]
        sns.histplot(df[feature], kde=True, bins=30, color="#4C72B0", ax=ax)
        ax.set_title(feature, fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Hide the unused 6th subplot cell in the 2x3 grid.
    axes_flat[-1].set_visible(False)

    fig.suptitle("Distribution of Industrial Sensor Features", fontsize=14, y=0.98)
    fig.tight_layout()

    output_path = output_dir / "sensor_distributions.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    """Run dataset exploration and save all figures to reports/figures/."""
    sns.set_theme(style="whitegrid")
    df = load_dataset(RAW_DATA_PATH)

    inspect_basic_info(df)
    check_data_quality(df)
    summarize_statistics(df)
    summarize_target_distribution(df)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = [
        plot_failure_distribution(df, FIGURES_DIR),
        plot_correlation_heatmap(df, FIGURES_DIR),
        plot_sensor_distributions(df, FIGURES_DIR),
    ]

    print("=" * 60)
    print("5. SAVED VISUALIZATIONS")
    print("=" * 60)
    for path in saved_paths:
        print(f"  - {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
