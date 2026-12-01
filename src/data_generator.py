"""Synthetic student dataset generator for the AI Student Performance Analyzer.

Generates >= 200 realistic student records with correlated academic, engagement,
and experiential features, plus a small amount of missing values and duplicate
rows so the preprocessing module can demonstrate real-world data cleaning.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_NUM_STUDENTS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    YEAR_ORDER,
    ensure_directories,
)


def categorize_performance(score: float) -> str:
    """Map a numeric performance score (0-100) to a performance category."""
    if score < 50.0:
        return "Low"
    if score < 70.0:
        return "Average"
    if score < 85.0:
        return "Good"
    return "Excellent"


def generate_student_dataset(
    n_students: int = DEFAULT_NUM_STUDENTS,
    random_state: int = RANDOM_STATE,
    output_path: Optional[Path] = RAW_DATA_PATH,
    inject_data_issues: bool = True,
) -> pd.DataFrame:
    """Generate a realistic student performance dataset and optionally save to CSV.

    Args:
        n_students: Number of unique student records to generate (minimum 200).
        random_state: Random seed for reproducibility.
        output_path: Optional path to save the generated raw CSV.
        inject_data_issues: Whether to inject sample missing values and duplicates
            so preprocessing steps can clean them.

    Returns:
        DataFrame containing the generated raw student records.
    """
    if n_students < 200:
        raise ValueError("n_students must be at least 200 per project requirements.")

    rng = np.random.default_rng(random_state)

    # Underlying latent student ability & diligence factors create realistic correlations
    latent_ability = np.clip(rng.normal(loc=0.58, scale=0.22, size=n_students), 0.05, 0.98)
    latent_effort = np.clip(
        0.55 * latent_ability + 0.45 * rng.uniform(0.05, 0.98, size=n_students),
        0.05,
        0.99,
    )

    year_indices = rng.integers(0, len(YEAR_ORDER), size=n_students)
    year_of_study = [YEAR_ORDER[idx] for idx in year_indices]

    # Age aligns roughly with year of study (1st Year ~18-19, 4th Year ~21-24)
    age = np.clip(
        18 + year_indices + rng.integers(0, 3, size=n_students),
        18,
        25,
    )

    # Academic metrics on a 10.0 scale
    previous_gpa = np.round(
        np.clip(4.2 + 5.4 * latent_ability + rng.normal(0, 0.45, n_students), 3.8, 9.9),
        2,
    )
    cgpa = np.round(
        np.clip(
            0.65 * previous_gpa + 0.35 * (4.0 + 5.8 * latent_effort) + rng.normal(0, 0.35, n_students),
            3.8,
            9.95,
        ),
        2,
    )

    # Attendance (%) and weekly study hours
    attendance = np.round(
        np.clip(46.0 + 52.0 * latent_effort + rng.normal(0, 5.5, n_students), 40.0, 100.0),
        1,
    )
    study_hours = np.round(
        np.clip(4.0 + 28.0 * latent_effort + rng.normal(0, 2.8, n_students), 3.0, 38.0),
        1,
    )

    # Practical experience grows with year of study and effort
    seniority_factor = (year_indices + 1) / 4.0
    internship_prob = np.clip(0.12 + 0.42 * seniority_factor + 0.30 * latent_effort, 0.05, 0.92)
    internship_flag = rng.random(n_students) < internship_prob
    internship_experience = ["Yes" if flag else "No" for flag in internship_flag]

    projects_completed = np.clip(
        np.round(0.4 + 4.2 * latent_effort + 2.2 * seniority_factor + rng.normal(0, 0.9, n_students)),
        0,
        9,
    ).astype(int)

    certifications = np.clip(
        np.round(0.2 + 3.2 * latent_effort + 1.4 * seniority_factor + rng.normal(0, 0.8, n_students)),
        0,
        7,
    ).astype(int)

    # Composite realistic performance score (0-100 scale)
    raw_score = (
        0.34 * (cgpa * 10.0)
        + 0.22 * attendance
        + 0.14 * np.minimum(study_hours / 30.0 * 100.0, 100.0)
        + 0.14 * (previous_gpa * 10.0)
        + 0.07 * np.where(internship_flag, 100.0, 25.0)
        + 0.05 * np.minimum(projects_completed / 6.0 * 100.0, 100.0)
        + 0.04 * np.minimum(certifications / 5.0 * 100.0, 100.0)
        + rng.normal(0, 2.2, n_students)
    )
    performance_score = np.round(np.clip(raw_score, 20.0, 99.0), 2)
    performance_category = [categorize_performance(score) for score in performance_score]

    student_ids = [f"STU{idx + 1:04d}" for idx in range(n_students)]

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "age": age,
            "year_of_study": year_of_study,
            "cgpa": cgpa,
            "attendance": attendance,
            "study_hours": study_hours,
            "previous_gpa": previous_gpa,
            "internship_experience": internship_experience,
            "projects_completed": projects_completed,
            "certifications": certifications,
            "performance_score": performance_score,
            "performance_category": performance_category,
        }
    )

    if inject_data_issues:
        # Inject realistic missing values across selected feature columns
        missing_targets = [
            ("attendance", [5, 42, 118, 204]),
            ("study_hours", [14, 77, 165, 250]),
            ("previous_gpa", [29, 140]),
            ("internship_experience", [63, 222]),
            ("cgpa", [91, 188]),
        ]
        for col, row_indices in missing_targets:
            for r_idx in row_indices:
                if r_idx < len(df):
                    df.loc[r_idx, col] = np.nan

        # Append duplicate rows safely within bounds to simulate messy raw ingestion
        dup_indices = [idx for idx in [3, 19, 55, 102, 175, 240] if idx < len(df)]
        duplicate_rows = df.iloc[dup_indices].copy()
        df = pd.concat([df, duplicate_rows], ignore_index=True)

    if output_path is not None:
        ensure_directories()
        df.to_csv(output_path, index=False)

    return df
