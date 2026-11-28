"""
Reusable SHAP explanations for the URL phishing model.

Expected model package keys:
    model, vectorizer, label_mapping, threshold

The explainer follows the notebook implementation:
    shap.LinearExplainer(model, background_data)

Class convention in this project:
    0 = Phishing
    1 = Legitimate

SHAP values explain the LogisticRegression decision score for class 1
(Legitimate), matching the notebook's SHAP verification.
"""
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.sparse import load_npz


@lru_cache(maxsize=2)
def _load_model_package_cached(resolved_model_path):
    """Load and cache the trained model package by resolved path."""
    package = joblib.load(resolved_model_path)
    required = {"model", "vectorizer", "label_mapping", "threshold"}
    missing = required.difference(package)
    if missing:
        raise ValueError(f"Model package is missing keys: {sorted(missing)}")
    return package


def load_model_package(model_path="final_url_phishing_model.joblib"):
    """Load the existing trained model package without changing prediction logic."""
    resolved = str(Path(model_path).resolve())
    return _load_model_package_cached(resolved)


@lru_cache(maxsize=2)
def _load_background(background_path):
    """Load the saved 100-row sparse TF-IDF background matrix."""
    matrix = load_npz(background_path)
    if matrix.shape[0] != 100:
        raise ValueError(
            f"Expected 100 SHAP background rows, found {matrix.shape[0]}."
        )
    return matrix


@lru_cache(maxsize=2)
def _get_cached_explainer(resolved_model_path, resolved_background_path):
    """Build and cache the notebook's LinearExplainer for reuse across requests."""
    package = _load_model_package_cached(resolved_model_path)
    background = _load_background(resolved_background_path)
    return shap.LinearExplainer(package["model"], background)


def build_explainer(model, background_data):
    """Build the same LinearExplainer used in the notebook."""
    return shap.LinearExplainer(model, background_data)


def _as_1d_shap_values(raw_values):
    """Normalize SHAP's returned value shape for a single binary-class sample."""
    values = np.asarray(raw_values)
    if values.ndim == 3:
        # For versions returning [samples, features, classes], select class 1.
        values = values[0, :, 1]
    elif values.ndim == 2:
        values = values[0]
    elif values.ndim == 1:
        pass
    else:
        raise ValueError(f"Unexpected SHAP values shape: {values.shape}")
    return values.astype(float, copy=False)


def explain_url(
    url,
    model_path="final_url_phishing_model.joblib",
    background_path="url_shap_background.npz",
    top_n=15,
):
    """
    Explain one URL and return its SHAP feature contributions.

    Returns a dictionary with:
      - url
      - prediction (using the unchanged saved threshold)
      - phishing_probability
      - legitimate_probability
      - explained_class ("Legitimate / class 1")
      - expected_value
      - decision_score
      - contributions: DataFrame of active URL n-grams and SHAP values
      - explanation: shap.Explanation for plotting
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string")

    resolved_model_path = str(Path(model_path).resolve())
    resolved_background_path = str(Path(background_path).resolve())

    package = _load_model_package_cached(resolved_model_path)
    model = package["model"]
    vectorizer = package["vectorizer"]
    label_mapping = package["label_mapping"]
    threshold = float(package["threshold"])

    background = _load_background(resolved_background_path)
    if background.shape[1] != len(vectorizer.get_feature_names_out()):
        raise ValueError(
            "Background feature count does not match the saved vectorizer. "
            "Use the background matrix exported from the same notebook/model."
        )

    explainer = _get_cached_explainer(resolved_model_path, resolved_background_path)
    url_vector = vectorizer.transform([url.strip()])

    # Preserve the project's existing prediction convention and threshold.
    probabilities = model.predict_proba(url_vector)[0]
    classes = list(model.classes_)
    phishing_index = classes.index(0)
    phishing_probability = float(probabilities[phishing_index])
    predicted_label = 0 if phishing_probability >= threshold else 1

    # Notebook's explainer explains class 1 (Legitimate) decision score.
    raw_values = explainer.shap_values(url_vector)
    values = _as_1d_shap_values(raw_values)
    feature_names = vectorizer.get_feature_names_out()

    if len(values) != len(feature_names):
        raise ValueError(
            f"SHAP returned {len(values)} values for {len(feature_names)} features."
        )

    # Match notebook cell 55: show only n-grams present in this URL.
    active_indices = url_vector.indices
    contributions = pd.DataFrame({
        "URL Pattern": feature_names[active_indices],
        "SHAP Contribution": values[active_indices],
    })
    contributions["Absolute Contribution"] = (
        contributions["SHAP Contribution"].abs()
    )
    contributions = contributions.sort_values(
        "Absolute Contribution", ascending=False
    ).head(top_n).reset_index(drop=True)

    expected_value = float(np.asarray(explainer.expected_value).squeeze())
    decision_score = float(model.decision_function(url_vector)[0])

    explanation = shap.Explanation(
        values=values,
        base_values=expected_value,
        feature_names=feature_names,
        data=url_vector.toarray()[0],
    )

    return {
        "url": url,
        "prediction": label_mapping[predicted_label],
        "phishing_probability": round(phishing_probability * 100, 2),
        "legitimate_probability": round((1.0 - phishing_probability) * 100, 2),
        "threshold": threshold,
        "explained_class": "Legitimate (class 1)",
        "expected_value": expected_value,
        "decision_score": decision_score,
        "shap_sum": float(values.sum()),
        "reconstruction_difference": abs(
            expected_value + float(values.sum()) - decision_score
        ),
        "contributions": contributions,
        "explanation": explanation,
    }


def make_waterfall_plot(result, max_display=15, show=True):
    """Create a SHAP waterfall plot for the returned explanation."""
    shap.plots.waterfall(result["explanation"], max_display=max_display, show=show)


def make_bar_plot(result, max_display=15, show=True):
    """Create a SHAP bar plot for the returned explanation."""
    shap.plots.bar(result["explanation"], max_display=max_display, show=show)
