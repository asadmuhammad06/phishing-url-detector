"""Model training, URL-grouped evaluation, and local artifact generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from phishing_detector.data import DEFAULT_OUTPUT, clean_dataset
from phishing_detector.features import FEATURE_COLUMNS, extract_feature_frame

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "models"
CLASS_NAMES = ("Phishing (0)", "Legitimate (1)")


def build_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Create scaled classifiers for the three requested model families."""
    return {
        "Gaussian Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                n_jobs=-1,
            ),
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=100,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=random_state,
            ),
        ),
    }


def split_by_url(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split rows while keeping repeated URLs together and labels stratified."""
    label_counts = data.groupby("URL")["label"].nunique()
    if label_counts.gt(1).any():
        raise ValueError("A URL occurs with conflicting labels; resolve it first.")

    url_labels = data[["URL", "label"]].drop_duplicates(subset="URL")
    train_urls, test_urls = train_test_split(
        url_labels["URL"].to_numpy(),
        test_size=test_size,
        random_state=random_state,
        stratify=url_labels["label"].to_numpy(),
    )
    train_indices = np.flatnonzero(data["URL"].isin(train_urls).to_numpy())
    test_indices = np.flatnonzero(data["URL"].isin(test_urls).to_numpy())
    return train_indices, test_indices


def evaluate_predictions(
    actual: pd.Series | np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Return standard metrics with phishing (label 0) as the positive class."""
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, pos_label=0)),
        "recall": float(recall_score(actual, predicted, pos_label=0)),
        "f1": float(f1_score(actual, predicted, pos_label=0)),
    }


def _save_confusion_matrix(
    matrix: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{model_name} confusion matrix",
    )
    axis.tick_params(axis="x", labelrotation=15)
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _save_metric_comparison(
    results: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    metric_names = ("accuracy", "precision", "recall", "f1")
    model_names = list(results)
    positions = np.arange(len(model_names))
    width = 0.18
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, metric in enumerate(metric_names):
        axis.bar(
            positions + (index - 1.5) * width,
            [results[name][metric] for name in model_names],
            width,
            label=metric.title(),
        )
    axis.set(
        xticks=positions,
        xticklabels=model_names,
        ylim=(0, 1),
        ylabel="Score",
        title="Model performance on the held-out test set",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def train_and_evaluate(
    data_path: Path = DEFAULT_OUTPUT,
    output_dir: Path = DEFAULT_ARTIFACT_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Train and evaluate all requested classifiers from a cleaned CSV."""
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {data_path}. "
            "Run `python -m phishing_detector.data` first."
        )

    data = pd.read_csv(data_path, low_memory=False)
    validated = clean_dataset(data)
    if len(validated) != len(data) or not validated.equals(data):
        raise ValueError(
            "Training input is not clean. "
            "Run `python -m phishing_detector.data` and use its output."
        )
    if not data["label"].isin([0, 1]).all():
        raise ValueError("Training labels must contain only 0 and 1.")

    features = extract_feature_frame(data["URL"])
    labels = data["label"]
    train_indices, test_indices = split_by_url(data, test_size, random_state)
    x_train = features.iloc[train_indices]
    x_test = features.iloc[test_indices]
    y_train = labels.iloc[train_indices]
    y_test = labels.iloc[test_indices]

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, float]] = {}
    model_metadata: dict[str, dict[str, object]] = {}
    metadata: dict[str, object] = {
        "source": str(data_path),
        "records": len(data),
        "features": list(FEATURE_COLUMNS),
        "positive_class": 0,
        "class_names": {"0": "Phishing", "1": "Legitimate"},
        "test_size": test_size,
        "random_state": random_state,
        "models": model_metadata,
    }

    for model_name, model in build_models(random_state).items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        metrics = evaluate_predictions(y_test, predictions)
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        model_id = model_name.lower().replace(" ", "_")
        model_path = output_dir / f"{model_id}.joblib"
        joblib.dump(model, model_path)
        _save_confusion_matrix(
            matrix,
            model_name,
            plot_dir / f"{model_id}_confusion_matrix.png",
        )
        results[model_name] = metrics
        model_metadata[model_name] = {
            **metrics,
            "train_records": len(train_indices),
            "test_records": len(test_indices),
            "confusion_matrix": matrix.tolist(),
            "artifact": model_path.name,
        }
        print(
            f"{model_name}: "
            + ", ".join(f"{key}={value:.4f}" for key, value in metrics.items())
        )

    _save_metric_comparison(results, plot_dir / "metrics_comparison.png")
    metadata_path = output_dir / "metrics.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Metrics saved to: {metadata_path}")
    print(f"Plots saved to: {plot_dir}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate URL-based phishing classifiers."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    train_and_evaluate(
        data_path=args.data,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
