"""Automated CSV and PDF report generator for individual and cohort analytics."""

import io
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from src.config import CATEGORY_COLORS, CATEGORY_ORDER, INTERNSHIP_INFO, REPORTS_DIR, ensure_directories


def generate_overall_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize the full student analytics DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def generate_individual_csv_bytes(
    student_data: Dict[str, Any],
    prediction: Dict[str, Any],
    cluster_info: Optional[Dict[str, Any]],
    recommendations: List[Dict[str, str]],
) -> bytes:
    """Serialize an individual student report (profile, prediction, recommendations) to CSV bytes."""
    rows: List[Dict[str, Any]] = [
        {"Section": "Metadata", "Field": "Company", "Value": INTERNSHIP_INFO["company"]},
        {"Section": "Metadata", "Field": "Task ID", "Value": INTERNSHIP_INFO["task_id"]},
        {"Section": "Metadata", "Field": "Student Code", "Value": INTERNSHIP_INFO["student_code"]},
        {"Section": "Metadata", "Field": "Generated At", "Value": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
    ]

    for key, val in student_data.items():
        rows.append({"Section": "Student Profile", "Field": str(key), "Value": val})

    rows.append(
        {
            "Section": "ML Prediction",
            "Field": "Predicted Category",
            "Value": prediction.get("predicted_category", "N/A"),
        }
    )
    rows.append(
        {
            "Section": "ML Prediction",
            "Field": "Confidence (%)",
            "Value": prediction.get("confidence", 0.0),
        }
    )
    for cat, prob in prediction.get("probabilities", {}).items():
        rows.append({"Section": "Class Probability", "Field": f"{cat} (%)", "Value": prob})

    if cluster_info:
        rows.append(
            {
                "Section": "Clustering",
                "Field": "Assigned Cluster",
                "Value": cluster_info.get("cluster_label", "N/A"),
            }
        )

    for idx, rec in enumerate(recommendations, start=1):
        rows.append(
            {
                "Section": f"Recommendation {idx} [{rec['priority']}]",
                "Field": rec["area"],
                "Value": f"{rec['issue']} | Action: {rec['action']}",
            }
        )

    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def generate_overall_pdf_bytes(
    df: pd.DataFrame,
    eda_summary: Dict[str, Any],
    model_metrics: Optional[Dict[str, Any]] = None,
    cluster_summary: Optional[pd.DataFrame] = None,
) -> bytes:
    """Create a multi-section executive PDF report for the overall student cohort."""
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        # --- Page 1: Executive Summary & Category Distribution ---
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.patch.set_facecolor("white")

        # Header banner
        ax_header = fig.add_axes([0.05, 0.89, 0.90, 0.08])
        ax_header.axis("off")
        ax_header.add_patch(plt.Rectangle((0, 0), 1, 1, color="#1B4F72", transform=ax_header.transAxes))
        ax_header.text(
            0.03,
            0.62,
            "AI Student Performance Analyzer — Cohort Analytics Report",
            color="white",
            fontsize=14,
            fontweight="bold",
            va="center",
        )
        ax_header.text(
            0.03,
            0.24,
            f"{INTERNSHIP_INFO['company']}  |  Task ID: {INTERNSHIP_INFO['task_id']}  |  "
            f"Student Code: {INTERNSHIP_INFO['student_code']}  |  {datetime.now().strftime('%Y-%m-%d')}",
            color="#D6EAF8",
            fontsize=8.5,
            va="center",
        )

        # KPI summary block
        ax_kpi = fig.add_axes([0.05, 0.74, 0.90, 0.12])
        ax_kpi.axis("off")
        ax_kpi.text(0.0, 0.88, "1. Executive Cohort Summary", fontsize=11.5, fontweight="bold", color="#1B4F72")

        kpis = [
            ("Total Students", f"{eda_summary.get('total_students', len(df))}"),
            ("Average CGPA", f"{eda_summary.get('average_cgpa', 0):.2f} / 10"),
            ("Avg Attendance", f"{eda_summary.get('average_attendance', 0):.1f}%"),
            ("Avg Study Hours", f"{eda_summary.get('average_study_hours', 0):.1f} hrs/wk"),
            ("Avg Score", f"{eda_summary.get('average_performance_score', 0):.1f} / 100"),
        ]
        box_w = 0.185
        for idx, (label, val) in enumerate(kpis):
            x0 = idx * 0.203
            ax_kpi.add_patch(
                plt.Rectangle((x0, 0.08), box_w, 0.65, facecolor="#F4F6F9", edgecolor="#D5DBDB", linewidth=1)
            )
            ax_kpi.text(x0 + box_w / 2, 0.50, val, ha="center", va="center", fontsize=11, fontweight="bold", color="#2C3E50")
            ax_kpi.text(x0 + box_w / 2, 0.22, label, ha="center", va="center", fontsize=8, color="#566573")

        # Category Distribution Chart
        ax_cat = fig.add_axes([0.08, 0.43, 0.84, 0.26])
        cat_counts = eda_summary.get("category_counts", {})
        vals = [cat_counts.get(c, 0) for c in CATEGORY_ORDER]
        colors = [CATEGORY_COLORS[c] for c in CATEGORY_ORDER]
        bars = ax_cat.bar(CATEGORY_ORDER, vals, color=colors, edgecolor="#2C3E50")
        ax_cat.set_title("2. Performance Category Distribution", fontsize=11, fontweight="bold", loc="left", color="#1B4F72")
        ax_cat.set_ylabel("Students")
        ax_cat.set_ylim(0, max(vals) * 1.2 if vals and max(vals) > 0 else 10)
        for bar in bars:
            h = bar.get_height()
            ax_cat.text(bar.get_x() + bar.get_width() / 2, h + 1, f"{int(h)}", ha="center", fontsize=9, fontweight="bold")

        # ML Model Performance & Cluster Table
        ax_text = fig.add_axes([0.05, 0.05, 0.90, 0.34])
        ax_text.axis("off")
        y_cursor = 0.95
        ax_text.text(0.0, y_cursor, "3. Machine Learning Evaluation (Random Forest Classifier)", fontsize=11.5, fontweight="bold", color="#1B4F72")
        y_cursor -= 0.09

        if model_metrics:
            ml_line = (
                f"Test Accuracy: {model_metrics['accuracy']*100:.2f}%   |   "
                f"Weighted Precision: {model_metrics['precision_weighted']*100:.2f}%   |   "
                f"Weighted Recall: {model_metrics['recall_weighted']*100:.2f}%   |   "
                f"Weighted F1: {model_metrics['f1_weighted']*100:.2f}%   |   "
                f"5-Fold CV Accuracy: {model_metrics['cv_accuracy_mean']*100:.2f}%"
            )
            ax_text.text(0.01, y_cursor, ml_line, fontsize=8.8, color="#2C3E50")
            y_cursor -= 0.11
        else:
            ax_text.text(0.01, y_cursor, "Model metrics unavailable.", fontsize=9, color="#7F8C8D")
            y_cursor -= 0.10

        ax_text.text(0.0, y_cursor, "4. K-Means Clustering Summary (3 Student Segments)", fontsize=11.5, fontweight="bold", color="#1B4F72")
        y_cursor -= 0.08

        if cluster_summary is not None and not cluster_summary.empty:
            header = f"{'Cluster Segment':<36} {'Count':>7} {'Avg CGPA':>10} {'Attendance':>12} {'Avg Score':>11}"
            ax_text.text(0.01, y_cursor, header, fontsize=8.5, fontweight="bold", family="monospace", color="#1B4F72")
            y_cursor -= 0.06
            for _, row in cluster_summary.iterrows():
                row_txt = (
                    f"{str(row['cluster_label']):<36} "
                    f"{int(row['student_count']):>7} "
                    f"{float(row['avg_cgpa']):>10.2f} "
                    f"{float(row['avg_attendance']):>11.1f}% "
                    f"{float(row['avg_performance_score']):>11.2f}"
                )
                ax_text.text(0.01, y_cursor, row_txt, fontsize=8.3, family="monospace", color="#2C3E50")
                y_cursor -= 0.065

        pdf.savefig(fig)
        plt.close(fig)

    return buffer.getvalue()


def generate_individual_pdf_bytes(
    student_data: Dict[str, Any],
    prediction: Dict[str, Any],
    cluster_info: Optional[Dict[str, Any]],
    recommendations: List[Dict[str, str]],
) -> bytes:
    """Create a polished single-student PDF report with profile, probabilities, and recommendations."""
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")

        # Header
        ax_header = fig.add_axes([0.05, 0.89, 0.90, 0.08])
        ax_header.axis("off")
        ax_header.add_patch(plt.Rectangle((0, 0), 1, 1, color="#1B4F72", transform=ax_header.transAxes))
        student_id = student_data.get("student_id", "New Applicant")
        ax_header.text(
            0.03,
            0.62,
            f"Individual Student Performance Report — {student_id}",
            color="white",
            fontsize=14,
            fontweight="bold",
            va="center",
        )
        ax_header.text(
            0.03,
            0.24,
            f"{INTERNSHIP_INFO['company']}  |  Task ID: {INTERNSHIP_INFO['task_id']}  |  "
            f"Student Code: {INTERNSHIP_INFO['student_code']}  |  {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            color="#D6EAF8",
            fontsize=8.5,
            va="center",
        )

        # Student Profile & Prediction Overview
        ax_profile = fig.add_axes([0.05, 0.67, 0.45, 0.19])
        ax_profile.axis("off")
        ax_profile.text(0.0, 0.92, "1. Student Academic Profile", fontsize=11, fontweight="bold", color="#1B4F72")
        profile_lines = [
            f"Age / Year: {student_data.get('age', 'N/A')} yrs  |  {student_data.get('year_of_study', 'N/A')}",
            f"Current CGPA: {float(student_data.get('cgpa', 0)):.2f} / 10.0",
            f"Previous GPA: {float(student_data.get('previous_gpa', 0)):.2f} / 10.0",
            f"Attendance: {float(student_data.get('attendance', 0)):.1f}%",
            f"Weekly Study Hours: {float(student_data.get('study_hours', 0)):.1f} hrs/week",
            f"Projects Completed: {int(float(student_data.get('projects_completed', 0)))}",
            f"Certifications: {int(float(student_data.get('certifications', 0)))}",
            f"Internship Experience: {student_data.get('internship_experience', 'No')}",
        ]
        for idx, line in enumerate(profile_lines):
            ax_profile.text(0.02, 0.76 - idx * 0.10, line, fontsize=9, color="#2C3E50")

        # Prediction Probability Bar Chart
        ax_prob = fig.add_axes([0.55, 0.67, 0.40, 0.18])
        probs = prediction.get("probabilities", {})
        cats = CATEGORY_ORDER
        vals = [probs.get(c, 0.0) for c in cats]
        colors = [CATEGORY_COLORS[c] for c in cats]
        bars = ax_prob.barh(cats, vals, color=colors, edgecolor="#2C3E50")
        ax_prob.set_xlim(0, 110)
        ax_prob.set_title(
            f"Prediction: {prediction.get('predicted_category')} ({prediction.get('confidence', 0):.1f}%)",
            fontsize=10.5,
            fontweight="bold",
            color="#1B4F72",
        )
        ax_prob.set_xlabel("Probability (%)", fontsize=8.5)
        for bar in bars:
            w = bar.get_width()
            ax_prob.text(w + 2, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8)

        # Cluster + Personalized Recommendations
        ax_rec = fig.add_axes([0.05, 0.05, 0.90, 0.59])
        ax_rec.axis("off")

        y_pos = 0.96
        cluster_label = cluster_info.get("cluster_label", "Not Assigned") if cluster_info else "Not Assigned"
        ax_rec.text(0.0, y_pos, f"2. Cluster Assignment: {cluster_label}", fontsize=11, fontweight="bold", color="#1B4F72")
        y_pos -= 0.06

        ax_rec.text(0.0, y_pos, "3. Personalized Recommendations & Action Plan", fontsize=11, fontweight="bold", color="#1B4F72")
        y_pos -= 0.05

        for idx, rec in enumerate(recommendations, start=1):
            if y_pos < 0.08:
                break
            header_txt = f"{idx}. [{rec['priority']}] {rec['area']}"
            ax_rec.text(0.01, y_pos, header_txt, fontsize=9.5, fontweight="bold", color="#2C3E50")
            y_pos -= 0.032
            wrapped_issue = textwrap.fill(f"Observation: {rec['issue']}", width=98)
            for line in wrapped_issue.splitlines():
                ax_rec.text(0.03, y_pos, line, fontsize=8.5, color="#566573")
                y_pos -= 0.028
            wrapped_action = textwrap.fill(f"Action: {rec['action']}", width=98)
            for line in wrapped_action.splitlines():
                ax_rec.text(0.03, y_pos, line, fontsize=8.5, color="#1F618D")
                y_pos -= 0.028
            y_pos -= 0.018

        pdf.savefig(fig)
        plt.close(fig)

    return buffer.getvalue()


def save_all_reports(
    df: pd.DataFrame,
    eda_summary: Dict[str, Any],
    model_metrics: Dict[str, Any],
    cluster_summary: pd.DataFrame,
    sample_student: Dict[str, Any],
    sample_prediction: Dict[str, Any],
    sample_cluster: Dict[str, Any],
    sample_recommendations: List[Dict[str, str]],
) -> Dict[str, Path]:
    """Write overall and sample individual CSV/PDF reports to outputs/reports/."""
    ensure_directories()

    overall_csv_path = REPORTS_DIR / "overall_student_analytics_report.csv"
    overall_pdf_path = REPORTS_DIR / "overall_student_analytics_report.pdf"
    indiv_csv_path = REPORTS_DIR / "sample_individual_student_report.csv"
    indiv_pdf_path = REPORTS_DIR / "sample_individual_student_report.pdf"

    overall_csv_path.write_bytes(generate_overall_csv_bytes(df))
    overall_pdf_path.write_bytes(
        generate_overall_pdf_bytes(df, eda_summary, model_metrics, cluster_summary)
    )
    indiv_csv_path.write_bytes(
        generate_individual_csv_bytes(
            sample_student, sample_prediction, sample_cluster, sample_recommendations
        )
    )
    indiv_pdf_path.write_bytes(
        generate_individual_pdf_bytes(
            sample_student, sample_prediction, sample_cluster, sample_recommendations
        )
    )

    return {
        "overall_csv": overall_csv_path,
        "overall_pdf": overall_pdf_path,
        "individual_csv": indiv_csv_path,
        "individual_pdf": indiv_pdf_path,
    }
