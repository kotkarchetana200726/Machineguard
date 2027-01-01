"""Baseline model training and evaluation script for MachinaGuard.

Loads the preprocessed train/test splits from data/processed/, trains two
baseline classifiers (Logistic Regression and Random Forest) configured for
class imbalance, evaluates them using failure-focused metrics, saves plots
to reports/figures/, and exports the best model to models/.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so figures save cleanly from any terminal.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Resolve paths relative to the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_COLUMN = "Machine failure"
RANDOM_STATE = 42


def load_processed_data(
    processed_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load preprocessed train and test CSV files created by preprocessing.py."""
    required_files = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    for filename in required_files:
        file_path = processed_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing {file_path}. Run src/preprocessing.py before training."
            )

    X_train = pd.read_csv(processed_dir / "X_train.csv")
    X_test = pd.read_csv(processed_dir / "X_test.csv")
    y_train = pd.read_csv(processed_dir / "y_train.csv")[TARGET_COLUMN]
    y_test = pd.read_csv(processed_dir / "y_test.csv")[TARGET_COLUMN]
    return X_train, X_test, y_train, y_test


def build_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Create baseline classification models with class_weight='balanced'.

    Logistic Regression uses StandardScaler inside a Pipeline so scaling is
    fitted strictly on X_train during model.fit() and applied consistently later.
    """
    logistic_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )

    random_forest = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    return {
        "Logistic Regression": logistic_pipeline,
        "Random Forest": random_forest,
    }


def evaluate_model(
    name: str, model: object, X_test: pd.DataFrame, y_test: pd.Series
) -> dict:
    """Evaluate a trained model on the test set and print classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }
    cm = confusion_matrix(y_test, y_pred)

    print("=" * 60)
    print(f"MODEL EVALUATION: {name}")
    print("=" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}  (of predicted failures, how many actually failed)")
    print(f"Recall:    {metrics['recall']:.4f}  (of actual failures, how many were caught)")
    print(f"F1-score:  {metrics['f1']:.4f}  (balance between precision and recall)")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}\n")
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Failure (0)", "Machine Failure (1)"],
            digits=4,
        )
    )

    return {
        "name": name,
        "model": model,
        "metrics": metrics,
        "confusion_matrix": cm,
        "y_prob": y_prob,
    }


def plot_confusion_matrices(results: list[dict], output_dir: Path) -> Path:
    """Save side-by-side confusion matrix heatmaps for all evaluated models."""
    fig, axes = plt.subplots(1, len(results), figsize=(11, 4.5))
    if len(results) == 1:
        axes = [axes]

    tick_labels = ["No Failure (0)", "Failure (1)"]
    for ax, res in zip(axes, results):
        sns.heatmap(
            res["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=tick_labels,
            yticklabels=tick_labels,
            ax=ax,
        )
        ax.set_title(f"{res['name']}\nF1={res['metrics']['f1']:.3f}", fontsize=11)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    fig.suptitle("Test Set Confusion Matrices", fontsize=13, y=1.02)
    fig.tight_layout()

    output_path = output_dir / "model_confusion_matrices.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_curves(
    y_test: pd.Series, results: list[dict], output_dir: Path
) -> Path:
    """Save ROC curve comparison plot for all evaluated models."""
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for res in results:
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        auc_score = res["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, linewidth=2, label=f"{res['name']} (AUC = {auc_score:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess (AUC = 0.500)")
    ax.set_title("ROC Curve Comparison on Test Set", fontsize=12, pad=10)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    output_path = output_dir / "model_roc_curves.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_feature_importance(
    rf_model: RandomForestClassifier, feature_names: list[str], output_dir: Path
) -> Path:
    """Save a horizontal bar chart of Random Forest feature importances."""
    importances = pd.Series(rf_model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot(kind="barh", color="#4C72B0", ax=ax)
    ax.set_title("Random Forest Feature Importances", fontsize=12, pad=10)
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()

    output_path = output_dir / "feature_importance.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def select_and_save_best_model(
    results: list[dict], feature_names: list[str], models_dir: Path
) -> tuple[str, Path]:
    """Select the model with highest F1-score (ROC-AUC tie-breaker) and save it."""
    best = max(results, key=lambda r: (r["metrics"]["f1"], r["metrics"]["roc_auc"]))

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "machinaguard_model.joblib"
    joblib.dump(best["model"], model_path)

    metadata = {
        "model_name": best["name"],
        "target_column": TARGET_COLUMN,
        "feature_columns": feature_names,
        "test_metrics": {k: round(v, 4) for k, v in best["metrics"].items()},
    }
    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return best["name"], model_path


def main() -> None:
    """Run baseline model training, evaluation, plotting, and artifact saving."""
    sns.set_theme(style="whitegrid")
    X_train, X_test, y_train, y_test = load_processed_data(PROCESSED_DIR)
    print(f"Loaded training set: {X_train.shape}, test set: {X_test.shape}\n")

    models = build_models()
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate_model(name, model, X_test, y_test))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = plot_confusion_matrices(results, FIGURES_DIR)
    roc_path = plot_roc_curves(y_test, results, FIGURES_DIR)
    fi_path = plot_feature_importance(
        models["Random Forest"], list(X_train.columns), FIGURES_DIR
    )

    best_name, model_path = select_and_save_best_model(
        results, list(X_train.columns), MODELS_DIR
    )

    print("=" * 60)
    print("SAVED ARTIFACTS")
    print("=" * 60)
    print(f"Best model selected (by F1-score): {best_name}")
    print(f"  - Model file:    {model_path.relative_to(PROJECT_ROOT)}")
    print(f"  - Metadata file: {(MODELS_DIR / 'model_metadata.json').relative_to(PROJECT_ROOT)}")
    print(f"  - Plot:          {cm_path.relative_to(PROJECT_ROOT)}")
    print(f"  - Plot:          {roc_path.relative_to(PROJECT_ROOT)}")
    print(f"  - Plot:          {fi_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
