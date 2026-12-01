"""Exploratory Data Analysis (EDA) metrics and visualization module."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from src.config import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    CHARTS_DIR,
    EDA_SUMMARY_PATH,
    ensure_directories,
)

# Apply consistent visual styling across all Matplotlib/Seaborn charts
sns.set_theme(style="whitegrid", context="notebook")


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core descriptive statistics and grouped performance insights."""
    cat_counts = (
        df["performance_category"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
        .to_dict()
    )
    total = max(len(df), 1)
    cat_pct = {k: round((v / total) * 100.0, 2) for k, v in cat_counts.items()}

    grouped = (
        df.groupby("performance_category", observed=False)[
            ["cgpa", "attendance", "study_hours", "performance_score", "projects_completed"]
        ]
        .mean()
        .round(2)
        .reindex(CATEGORY_ORDER)
    )

    numeric_cols = [
        c
        for c in [
            "age",
            "cgpa",
            "attendance",
            "study_hours",
            "previous_gpa",
            "projects_completed",
            "certifications",
            "year_of_study_encoded",
            "internship_encoded",
            "performance_score",
        ]
        if c in df.columns
    ]
    corr_with_score = (
        df[numeric_cols]
        .corr()["performance_score"]
        .drop("performance_score", errors="ignore")
        .sort_values(ascending=False)
        .round(3)
        .to_dict()
    )

    summary = {
        "total_students": int(len(df)),
        "average_cgpa": round(float(df["cgpa"].mean()), 2),
        "median_cgpa": round(float(df["cgpa"].median()), 2),
        "average_attendance": round(float(df["attendance"].mean()), 2),
        "average_study_hours": round(float(df["study_hours"].mean()), 2),
        "average_performance_score": round(float(df["performance_score"].mean()), 2),
        "min_performance_score": round(float(df["performance_score"].min()), 2),
        "max_performance_score": round(float(df["performance_score"].max()), 2),
        "category_counts": {k: int(v) for k, v in cat_counts.items()},
        "category_percentages": cat_pct,
        "category_averages": grouped.fillna(0).to_dict(orient="index"),
        "correlations_with_performance": corr_with_score,
    }
    return summary


def _save_fig(fig: Figure, save_path: Optional[Path]) -> None:
    """Save a Matplotlib figure cleanly if a destination path is supplied."""
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")


def plot_performance_distribution(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> Figure:
    """Create a two-panel chart of performance categories and score histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    counts = (
        df["performance_category"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
    )
    palette = [CATEGORY_COLORS[c] for c in CATEGORY_ORDER]

    bars = axes[0].bar(counts.index, counts.values, color=palette, edgecolor="#2C3E50", alpha=0.92)
    axes[0].set_title("Performance Category Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Performance Category")
    axes[0].set_ylabel("Number of Students")
    axes[0].set_ylim(0, max(counts.values) * 1.18 if len(counts) else 10)

    total = max(len(df), 1)
    for bar in bars:
        height = bar.get_height()
        pct = (height / total) * 100.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            height + max(counts.values) * 0.02,
            f"{int(height)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    sns.histplot(
        df["performance_score"],
        bins=20,
        kde=True,
        color="#2E86DE",
        ax=axes[1],
    )
    mean_score = df["performance_score"].mean()
    axes[1].axvline(mean_score, color="#E74C3C", linestyle="--", linewidth=1.8, label=f"Mean: {mean_score:.1f}")
    axes[1].set_title("Performance Score Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Performance Score (0-100)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_attendance_vs_performance(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> Figure:
    """Plot attendance vs performance score with category coloring and trendline."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for cat in CATEGORY_ORDER:
        subset = df[df["performance_category"] == cat]
        axes[0].scatter(
            subset["attendance"],
            subset["performance_score"],
            label=cat,
            color=CATEGORY_COLORS[cat],
            alpha=0.75,
            edgecolors="white",
            linewidth=0.5,
            s=52,
        )

    # Linear trendline
    z = np.polyfit(df["attendance"], df["performance_score"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df["attendance"].min(), df["attendance"].max(), 100)
    axes[0].plot(x_line, p(x_line), color="#2C3E50", linestyle="--", linewidth=1.8, label="Trend")
    axes[0].set_title("Attendance vs Performance Score", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Attendance (%)")
    axes[0].set_ylabel("Performance Score")
    axes[0].legend(title="Category", fontsize=8)

    sns.boxplot(
        data=df,
        x="performance_category",
        y="attendance",
        order=CATEGORY_ORDER,
        hue="performance_category",
        palette=CATEGORY_COLORS,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Attendance Spread by Performance Category", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Performance Category")
    axes[1].set_ylabel("Attendance (%)")

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_study_hours_analysis(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> Figure:
    """Visualize study hours distribution and average performance across study brackets."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.scatterplot(
        data=df,
        x="study_hours",
        y="performance_score",
        hue="performance_category",
        hue_order=CATEGORY_ORDER,
        palette=CATEGORY_COLORS,
        alpha=0.78,
        s=55,
        ax=axes[0],
    )
    axes[0].set_title("Weekly Study Hours vs Performance Score", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Study Hours per Week")
    axes[0].set_ylabel("Performance Score")
    axes[0].legend(title="Category", fontsize=8)

    # Bracketed study hours comparison
    bins = [0, 10, 16, 22, float("inf")]
    labels = ["<10 hrs", "10-16 hrs", "16-22 hrs", "22+ hrs"]
    temp = df.copy()
    temp["study_bracket"] = pd.cut(temp["study_hours"], bins=bins, labels=labels, right=False)
    bracket_means = temp.groupby("study_bracket", observed=False)["performance_score"].mean()

    bars = axes[1].bar(
        bracket_means.index.astype(str),
        bracket_means.values,
        color=["#E74C3C", "#F39C12", "#2E86DE", "#27AE60"],
        edgecolor="#2C3E50",
    )
    axes[1].set_title("Average Performance by Weekly Study Bracket", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Weekly Study Hours")
    axes[1].set_ylabel("Average Performance Score")
    axes[1].set_ylim(0, 105)
    for bar in bars:
        h = bar.get_height()
        if not np.isnan(h):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}", ha="center", fontweight="bold", fontsize=9)

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_cgpa_vs_performance(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> Figure:
    """Visualize CGPA distribution and relationship with performance score."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for cat in CATEGORY_ORDER:
        subset = df[df["performance_category"] == cat]
        axes[0].scatter(
            subset["cgpa"],
            subset["performance_score"],
            label=cat,
            color=CATEGORY_COLORS[cat],
            alpha=0.75,
            edgecolors="white",
            linewidth=0.5,
            s=52,
        )
    axes[0].set_title("CGPA vs Performance Score", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("CGPA (0-10 Scale)")
    axes[0].set_ylabel("Performance Score")
    axes[0].legend(title="Category", fontsize=8)

    sns.violinplot(
        data=df,
        x="year_of_study",
        y="cgpa",
        order=["1st Year", "2nd Year", "3rd Year", "4th Year"],
        color="#54A0FF",
        inner="quartile",
        ax=axes[1],
    )
    axes[1].set_title("CGPA Distribution by Year of Study", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Year of Study")
    axes[1].set_ylabel("CGPA")

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> Figure:
    """Create a correlation heatmap of numerical and encoded student features."""
    cols = [
        c
        for c in [
            "age",
            "cgpa",
            "attendance",
            "study_hours",
            "previous_gpa",
            "projects_completed",
            "certifications",
            "year_of_study_encoded",
            "internship_encoded",
            "performance_score",
        ]
        if c in df.columns
    ]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def run_eda(df: pd.DataFrame, save_outputs: bool = True) -> Dict[str, Any]:
    """Run full EDA summary computation and generate all EDA charts."""
    ensure_directories()
    summary = compute_eda_summary(df)

    chart_paths = {}
    if save_outputs:
        charts = {
            "performance_distribution": (
                plot_performance_distribution,
                CHARTS_DIR / "performance_distribution.png",
            ),
            "attendance_vs_performance": (
                plot_attendance_vs_performance,
                CHARTS_DIR / "attendance_vs_performance.png",
            ),
            "study_hours_analysis": (
                plot_study_hours_analysis,
                CHARTS_DIR / "study_hours_analysis.png",
            ),
            "cgpa_vs_performance": (
                plot_cgpa_vs_performance,
                CHARTS_DIR / "cgpa_vs_performance.png",
            ),
            "correlation_heatmap": (
                plot_correlation_heatmap,
                CHARTS_DIR / "correlation_heatmap.png",
            ),
        }
        for name, (plot_fn, path) in charts.items():
            fig = plot_fn(df, save_path=path)
            plt.close(fig)
            chart_paths[name] = str(path)

        with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    summary["chart_paths"] = chart_paths
    return summary
