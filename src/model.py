"""Random Forest Classifier training, evaluation, and prediction module.

Data Leakage Safeguards:
1. `performance_score` and `student_id` are excluded from ML features.
2. Train/test split occurs BEFORE any imputation, encoding, or scaling.
3. All preprocessing steps live inside a single Scikit-learn Pipeline fitted
   strictly on the training set (and inside each fold during cross-validation).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_MODEL_NUMERIC_FEATURES,
    CATEGORY_ORDER,
    CHARTS_DIR,
    ML_INPUT_FEATURES,
    MODEL_METRICS_PATH,
    RANDOM_STATE,
    RAW_CATEGORICAL_FEATURES,
    RF_MODEL_PATH,
    ensure_directories,
)
from src.preprocessing import (
    StudentFeatureEngineer,
    build_ml_preprocessor,
    get_ml_features_and_target,
)


def build_training_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Assemble the end-to-end leakage-free Random Forest classification pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineer", StudentFeatureEngineer()),
            ("preprocessor", build_ml_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=10,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    save_path: Optional[Path] = None,
) -> Figure:
    """Plot a labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.6,
        cbar=True,
        ax=ax,
    )
    ax.set_title("Random Forest Confusion Matrix (Test Set)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Category", fontweight="bold")
    ax.set_ylabel("Actual Category", fontweight="bold")
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_feature_importance(
    importance_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> Figure:
    """Plot horizontal bar chart of Random Forest feature importances."""
    ordered = importance_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    bars = ax.barh(
        ordered["feature"],
        ordered["importance"],
        color="#2E86DE",
        edgecolor="#1B4F72",
        alpha=0.92,
    )
    ax.set_title("Random Forest Feature Importance", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Relative Importance")
    ax.set_xlim(0, max(ordered["importance"]) * 1.18 if len(ordered) else 1.0)

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max(ordered["importance"]) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.3f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def train_and_evaluate_model(
    raw_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Train Random Forest Classifier without data leakage and evaluate on held-out test data."""
    ensure_directories()
    X, y = get_ml_features_and_target(raw_df)

    # Split BEFORE any preprocessing statistics are learned
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    pipeline = build_training_pipeline(random_state=random_state)

    # 5-fold stratified CV on training set only (Pipeline prevents fold leakage)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    # Fit final pipeline on full training split
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Only include categories present in data, ordered cleanly
    present_labels = [c for c in CATEGORY_ORDER if c in set(y.unique())]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=present_labels)
    cls_report = classification_report(
        y_test, y_pred, labels=present_labels, output_dict=True, zero_division=0
    )

    # Extract feature importances matching ColumnTransformer output order
    feature_names = ALL_MODEL_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES
    rf_model = pipeline.named_steps["classifier"]
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": rf_model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df["importance"] = importance_df["importance"].round(4)

    metrics: Dict[str, Any] = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision_w, 4),
        "recall_weighted": round(recall_w, 4),
        "f1_weighted": round(f1_w, 4),
        "labels": present_labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "feature_importances": importance_df.to_dict(orient="records"),
    }

    model_bundle = {
        "pipeline": pipeline,
        "labels": present_labels,
        "input_features": ML_INPUT_FEATURES,
        "metrics": metrics,
    }

    if save_outputs:
        joblib.dump(model_bundle, RF_MODEL_PATH)
        with open(MODEL_METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        cm_fig = plot_confusion_matrix(cm, present_labels, save_path=CHARTS_DIR / "confusion_matrix.png")
        plt.close(cm_fig)

        fi_fig = plot_feature_importance(importance_df, save_path=CHARTS_DIR / "feature_importance.png")
        plt.close(fi_fig)

    return model_bundle


def load_model_bundle(model_path: Path = RF_MODEL_PATH) -> Dict[str, Any]:
    """Load the saved Random Forest pipeline bundle from disk."""
    return joblib.load(model_path)


def predict_student_performance(
    student_details: Dict[str, Any],
    model_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict performance category, confidence, and per-class probabilities for one student."""
    if model_bundle is None:
        model_bundle = load_model_bundle()

    pipeline = model_bundle["pipeline"]
    input_cols = model_bundle["input_features"]
    input_df = pd.DataFrame([{col: student_details.get(col) for col in input_cols}])

    predicted_category = str(pipeline.predict(input_df)[0])
    raw_probs = pipeline.predict_proba(input_df)[0]
    classes = list(pipeline.named_steps["classifier"].classes_)

    prob_map = {str(cls): round(float(prob) * 100.0, 2) for cls, prob in zip(classes, raw_probs)}
    ordered_probs = {cat: prob_map.get(cat, 0.0) for cat in CATEGORY_ORDER}
    confidence = round(max(ordered_probs.values()), 2)

    return {
        "predicted_category": predicted_category,
        "confidence": confidence,
        "probabilities": ordered_probs,
    }
