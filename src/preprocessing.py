"""Data cleaning, feature engineering, and leakage-safe preprocessing utilities."""

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.config import (
    ALL_MODEL_NUMERIC_FEATURES,
    CATEGORY_ORDER,
    INTERNSHIP_ORDER,
    ML_INPUT_FEATURES,
    PROCESSED_DATA_PATH,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    YEAR_ORDER,
    ensure_directories,
)


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer that adds domain-specific student features.

    Because every engineered feature is computed strictly per row without using
    dataset-wide statistics or target values, applying this inside a Scikit-learn
    Pipeline introduces zero data leakage between training and test splits.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "StudentFeatureEngineer":
        """Fit is a no-op since transformations are row-wise and stateless."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of X enriched with engineered features."""
        df = X.copy()

        # Ensure numeric types even if input comes from interactive forms
        for col in RAW_NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Handle missing inputs safely during row-wise feature math;
        # downstream SimpleImputer in ColumnTransformer handles remaining NaNs.
        df["gpa_change"] = df["cgpa"] - df["previous_gpa"]

        internship_bonus = np.where(
            df["internship_experience"].astype(str).str.strip().str.lower() == "yes",
            2.0,
            0.0,
        )
        df["practical_exposure_score"] = (
            df["projects_completed"] + 1.5 * df["certifications"] + internship_bonus
        )

        df["study_consistency_index"] = (
            (df["attendance"] / 100.0) * np.minimum(df["study_hours"] / 25.0, 1.5)
        )
        return df


def clean_structural_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Remove duplicate records and standardize string formatting without leaking target stats.

    Args:
        df: Raw student DataFrame.

    Returns:
        Tuple of (cleaned DataFrame, cleaning summary counts).
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)
    missing_before = int(cleaned.isna().sum().sum())

    # Standardize categorical text
    for col in ["year_of_study", "internship_experience", "performance_category"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].apply(
                lambda val: val.strip() if isinstance(val, str) else val
            )

    if "internship_experience" in cleaned.columns:
        cleaned["internship_experience"] = cleaned["internship_experience"].replace(
            {"yes": "Yes", "YES": "Yes", "no": "No", "NO": "No"}
        )

    # Remove exact duplicate rows and duplicate student IDs
    cleaned = cleaned.drop_duplicates()
    if "student_id" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["student_id"], keep="first")

    cleaned = cleaned.reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    stats = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "clean_rows": len(cleaned),
        "missing_cells_detected": missing_before,
    }
    return cleaned, stats


def prepare_eda_dataset(
    df: pd.DataFrame,
    save_path=PROCESSED_DATA_PATH,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Produce a fully cleaned, imputed, encoded, and feature-engineered dataset for EDA & reporting.

    Note: This dataset is used for EDA, clustering, and dashboard exploration.
    For supervised ML classification, `build_ml_preprocessor()` performs imputation,
    encoding, and scaling strictly inside a Pipeline fitted only on X_train.
    """
    cleaned, stats = clean_structural_data(df)

    # Impute numeric columns with median and categorical columns with mode
    for col in RAW_NUMERIC_FEATURES + ["performance_score"]:
        if col in cleaned.columns and cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in RAW_CATEGORICAL_FEATURES:
        if col in cleaned.columns and cleaned[col].isna().any():
            mode_val = cleaned[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else (
                YEAR_ORDER[0] if col == "year_of_study" else INTERNSHIP_ORDER[0]
            )
            cleaned[col] = cleaned[col].fillna(fill_val)

    # Apply row-wise feature engineering
    engineer = StudentFeatureEngineer()
    cleaned = engineer.transform(cleaned)

    # Add encoded columns for correlation analysis and reporting
    year_map = {label: idx + 1 for idx, label in enumerate(YEAR_ORDER)}
    cleaned["year_of_study_encoded"] = cleaned["year_of_study"].map(year_map).fillna(1).astype(int)
    cleaned["internship_encoded"] = (
        cleaned["internship_experience"].map({"No": 0, "Yes": 1}).fillna(0).astype(int)
    )

    if "performance_category" in cleaned.columns:
        cat_map = {label: idx for idx, label in enumerate(CATEGORY_ORDER)}
        cleaned["performance_category_encoded"] = (
            cleaned["performance_category"].map(cat_map).fillna(1).astype(int)
        )

    stats["missing_cells_remaining"] = int(cleaned.isna().sum().sum())

    if save_path is not None:
        ensure_directories()
        cleaned.to_csv(save_path, index=False)

    return cleaned, stats


def build_ml_preprocessor() -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer for leakage-free ML preprocessing."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[YEAR_ORDER, INTERNSHIP_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_MODEL_NUMERIC_FEATURES),
            ("cat", categorical_transformer, RAW_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_ml_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract raw ML features and target while strictly excluding leakage columns.

    Explicitly excludes `student_id`, `performance_score` (from which the category
    is derived), and `performance_category` from X.
    """
    cleaned, _ = clean_structural_data(df)
    cleaned = cleaned.dropna(subset=["performance_category"]).reset_index(drop=True)
    X = cleaned[ML_INPUT_FEATURES].copy()
    y = cleaned["performance_category"].copy()
    return X, y
