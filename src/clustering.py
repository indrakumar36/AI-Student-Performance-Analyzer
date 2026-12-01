"""K-Means student clustering module for grouping students into 3 distinct profiles."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CHARTS_DIR,
    CLUSTERED_DATA_PATH,
    CLUSTERING_FEATURES,
    CLUSTER_COLORS,
    CLUSTER_SUMMARY_PATH,
    KMEANS_MODEL_PATH,
    RANDOM_STATE,
    ensure_directories,
)

CLUSTER_NAMES_BY_RANK = [
    "Cluster 0: Needs Academic Support",
    "Cluster 1: Steady Performers",
    "Cluster 2: High Achievers",
]


def run_student_clustering(
    df: pd.DataFrame,
    n_clusters: int = 3,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Cluster students into 3 groups using K-Means and analyze each cluster.

    Clusters are deterministically ordered from lowest to highest average
    performance score so labels remain consistent across runs.
    """
    ensure_directories()
    clustered_df = df.copy()

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)),
        ]
    )

    raw_clusters = pipeline.fit_predict(clustered_df[CLUSTERING_FEATURES])
    clustered_df["_raw_cluster"] = raw_clusters

    # Sort raw cluster IDs by ascending average performance score
    order_df = (
        clustered_df.groupby("_raw_cluster")["performance_score"]
        .mean()
        .sort_values(ascending=True)
    )
    raw_to_ordered = {raw_id: rank for rank, raw_id in enumerate(order_df.index)}

    clustered_df["cluster_id"] = clustered_df["_raw_cluster"].map(raw_to_ordered)
    clustered_df["cluster_label"] = clustered_df["cluster_id"].map(
        lambda idx: CLUSTER_NAMES_BY_RANK[idx] if idx < len(CLUSTER_NAMES_BY_RANK) else f"Cluster {idx}"
    )
    clustered_df = clustered_df.drop(columns=["_raw_cluster"])

    # Compute cluster summary statistics
    summary_df = (
        clustered_df.groupby(["cluster_id", "cluster_label"], as_index=False)
        .agg(
            student_count=("student_id", "count"),
            avg_cgpa=("cgpa", "mean"),
            avg_attendance=("attendance", "mean"),
            avg_study_hours=("study_hours", "mean"),
            avg_projects=("projects_completed", "mean"),
            avg_performance_score=("performance_score", "mean"),
        )
        .sort_values("cluster_id")
        .reset_index(drop=True)
    )
    numeric_summary_cols = [
        "avg_cgpa",
        "avg_attendance",
        "avg_study_hours",
        "avg_projects",
        "avg_performance_score",
    ]
    summary_df[numeric_summary_cols] = summary_df[numeric_summary_cols].round(2)

    # Fit 2D PCA on scaled clustering features for clean 2D visualization
    scaled_features = pipeline[:-1].transform(clustered_df[CLUSTERING_FEATURES])
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_coords = pca.fit_transform(scaled_features)
    clustered_df["pca_1"] = pca_coords[:, 0]
    clustered_df["pca_2"] = pca_coords[:, 1]

    bundle = {
        "pipeline": pipeline,
        "raw_to_ordered": raw_to_ordered,
        "cluster_names": CLUSTER_NAMES_BY_RANK,
        "features": CLUSTERING_FEATURES,
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
    }

    if save_outputs:
        joblib.dump(bundle, KMEANS_MODEL_PATH)
        clustered_df.to_csv(CLUSTERED_DATA_PATH, index=False)
        summary_df.to_csv(CLUSTER_SUMMARY_PATH, index=False)
        fig = plot_student_clusters(clustered_df, summary_df, save_path=CHARTS_DIR / "student_clusters.png")
        plt.close(fig)

    return clustered_df, summary_df, bundle


def plot_student_clusters(
    clustered_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> Figure:
    """Plot 3-cluster student segments in CGPA-Attendance space and cluster averages."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    palette = {
        CLUSTER_NAMES_BY_RANK[idx]: CLUSTER_COLORS[idx]
        for idx in range(len(CLUSTER_NAMES_BY_RANK))
    }

    sns.scatterplot(
        data=clustered_df,
        x="cgpa",
        y="attendance",
        hue="cluster_label",
        hue_order=CLUSTER_NAMES_BY_RANK,
        palette=palette,
        alpha=0.82,
        s=62,
        ax=axes[0],
    )
    axes[0].set_title("K-Means Student Clusters (CGPA vs Attendance)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("CGPA (0-10)")
    axes[0].set_ylabel("Attendance (%)")
    axes[0].legend(title="Cluster", fontsize=8)

    # Bar chart of average CGPA*10, Attendance, and Performance Score per cluster
    x = range(len(summary_df))
    width = 0.25
    axes[1].bar([i - width for i in x], summary_df["avg_cgpa"] * 10, width=width, label="Avg CGPA (x10)", color="#54A0FF")
    axes[1].bar(x, summary_df["avg_attendance"], width=width, label="Avg Attendance (%)", color="#1DD1A1")
    axes[1].bar([i + width for i in x], summary_df["avg_performance_score"], width=width, label="Avg Performance Score", color="#5F27CD")

    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([f"Cluster {cid}" for cid in summary_df["cluster_id"]], fontweight="bold")
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Score / Percentage")
    axes[1].set_title("Cluster Comparison: CGPA, Attendance & Performance", fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def load_clustering_bundle(model_path: Path = KMEANS_MODEL_PATH) -> Dict[str, Any]:
    """Load the saved K-Means clustering bundle from disk."""
    return joblib.load(model_path)


def assign_student_cluster(
    student_data: Dict[str, Any],
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assign a single student record to one of the 3 trained K-Means clusters."""
    if bundle is None:
        bundle = load_clustering_bundle()

    row_df = pd.DataFrame([{feat: student_data.get(feat) for feat in bundle["features"]}])
    raw_id = int(bundle["pipeline"].predict(row_df)[0])
    ordered_id = int(bundle["raw_to_ordered"][raw_id])
    label = bundle["cluster_names"][ordered_id]
    return {"cluster_id": ordered_id, "cluster_label": label}
