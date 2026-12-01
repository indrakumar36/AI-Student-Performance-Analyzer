"""Central configuration, file paths, and feature definitions."""

from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Core project directories
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Data files
RAW_DATA_PATH = DATA_DIR / "raw_students.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_students.csv"
CLUSTERED_DATA_PATH = DATA_DIR / "clustered_students.csv"

# Model and artifact files
RF_MODEL_PATH = MODELS_DIR / "random_forest_pipeline.joblib"
MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_pipeline.joblib"
CLUSTER_SUMMARY_PATH = OUTPUTS_DIR / "cluster_summary.csv"
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"

# Reproducibility and dataset parameters
RANDOM_STATE = 42
DEFAULT_NUM_STUDENTS = 300

# Internship metadata
INTERNSHIP_INFO = {
    "company": "Data Alcott Systems",
    "task_id": "AI-SS-010",
    "project": "AI Student Performance Analyzer",
    "student_code": "DAS015038",
    "domain": "Student Support & Internship Management ML Analytics",
}

# Feature schemas
YEAR_ORDER = ["1st Year", "2nd Year", "3rd Year", "4th Year"]
INTERNSHIP_ORDER = ["No", "Yes"]
CATEGORY_ORDER = ["Low", "Average", "Good", "Excellent"]

RAW_NUMERIC_FEATURES = [
    "age",
    "cgpa",
    "attendance",
    "study_hours",
    "previous_gpa",
    "projects_completed",
    "certifications",
]

RAW_CATEGORICAL_FEATURES = [
    "year_of_study",
    "internship_experience",
]

# Engineered features added deterministically per row (no cross-row statistics)
ENGINEERED_FEATURES = [
    "gpa_change",
    "practical_exposure_score",
    "study_consistency_index",
]

ML_INPUT_FEATURES = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES
ALL_MODEL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES

# Clustering features (academic & engagement profile; performance_score is analyzed per cluster)
CLUSTERING_FEATURES = [
    "cgpa",
    "attendance",
    "study_hours",
    "previous_gpa",
    "projects_completed",
    "certifications",
]

# Consistent color palette across charts and dashboard
CATEGORY_COLORS = {
    "Low": "#E74C3C",
    "Average": "#F39C12",
    "Good": "#2E86DE",
    "Excellent": "#27AE60",
}

CLUSTER_COLORS = [
    "#E74C3C",
    "#F39C12",
    "#27AE60",
]


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, CHARTS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
