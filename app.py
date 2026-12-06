"""Streamlit interface for local URL phishing classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import streamlit as st

from phishing_detector.features import extract_feature_frame

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "models"

MODEL_ARTIFACTS = {
    "Gaussian Naive Bayes": "gaussian_naive_bayes.joblib",
    "KNN": "knn.joblib",
    "MLP": "mlp.joblib",
}
METRICS_PATH = DEFAULT_ARTIFACT_DIR / "metrics.json"
PLOT_DIR = DEFAULT_ARTIFACT_DIR / "plots"


@st.cache_resource
def load_model(path: str, modified_time: float) -> Pipeline:
    return joblib.load(path)


def main() -> None:
    st.set_page_config(
        page_title="Phishing URL Detector",
        page_icon=":shield:",
        layout="centered",
    )
    st.title("Phishing URL Detector")
    st.write(
        "Classify a URL using lexical features only. The detector does not open "
        "the URL or make network requests."
    )

    missing_models = [
        filename
        for filename in MODEL_ARTIFACTS.values()
        if not (DEFAULT_ARTIFACT_DIR / filename).is_file()
    ]
    if missing_models:
        st.error(
            "Model files are missing. Train the classifiers first with "
            "`python -m phishing_detector.modeling`."
        )
        st.stop()

    with st.form("url_prediction"):
        url = st.text_input("URL to check", placeholder="https://example.com/login")
        model_name = st.selectbox(
            "Classifier",
            list(MODEL_ARTIFACTS),
            index=2,
        )
        submitted = st.form_submit_button("Check URL")

    if submitted:
        try:
            features = extract_feature_frame([url])
        except (TypeError, ValueError) as error:
            st.error(str(error))
        else:
            model_path = DEFAULT_ARTIFACT_DIR / MODEL_ARTIFACTS[model_name]
            model = load_model(
                str(model_path),
                model_path.stat().st_mtime,
            )
            predicted_label = int(model.predict(features)[0])
            class_labels = list(model.classes_)
            phishing_probability = float(
                model.predict_proba(features)[0][class_labels.index(0)]
            )
            if predicted_label == 0:
                st.warning("This URL was classified as **phishing**.")
            else:
                st.success("This URL was classified as **legitimate**.")
            st.metric("Estimated phishing probability", f"{phishing_probability:.1%}")

    st.caption(
        "This model is an aid, not a guarantee. Avoid entering sensitive URLs "
        "containing private tokens or credentials."
    )
    _show_model_results(model_name)


def _show_model_results(model_name: str) -> None:
    if not METRICS_PATH.is_file():
        return

    results = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    model_metrics = results["models"][model_name]
    st.subheader("Held-out test results")
    columns = st.columns(4)
    for column, metric in zip(columns, ("accuracy", "precision", "recall", "f1")):
        column.metric(metric.title(), f"{model_metrics[metric]:.3f}")

    confusion_path = PLOT_DIR / f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    if confusion_path.is_file():
        st.image(str(confusion_path), caption=f"{model_name} confusion matrix")

    comparison_path = PLOT_DIR / "metrics_comparison.png"
    if comparison_path.is_file():
        st.image(str(comparison_path), caption="Comparison across classifiers")


if __name__ == "__main__":
    main()
