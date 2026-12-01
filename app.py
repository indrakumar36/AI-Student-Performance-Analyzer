"""Interactive Streamlit dashboard for the AI Student Performance Analyzer.

Company: Data Alcott Systems | Task ID: AI-SS-010 | Student Code: DAS015038
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from main import run_full_pipeline
from src.clustering import assign_student_cluster, load_clustering_bundle, plot_student_clusters
from src.config import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    CLUSTERED_DATA_PATH,
    CLUSTER_SUMMARY_PATH,
    EDA_SUMMARY_PATH,
    INTERNSHIP_INFO,
    INTERNSHIP_ORDER,
    KMEANS_MODEL_PATH,
    MODEL_METRICS_PATH,
    RF_MODEL_PATH,
    YEAR_ORDER,
)
from src.eda import (
    compute_eda_summary,
    plot_attendance_vs_performance,
    plot_cgpa_vs_performance,
    plot_correlation_heatmap,
    plot_performance_distribution,
    plot_study_hours_analysis,
)
from src.model import (
    load_model_bundle,
    plot_confusion_matrix,
    plot_feature_importance,
    predict_student_performance,
)
from src.recommendations import generate_recommendations
from src.reports import (
    generate_individual_csv_bytes,
    generate_individual_pdf_bytes,
    generate_overall_csv_bytes,
    generate_overall_pdf_bytes,
)

# ---------------------------------------------------------------------------
# Page configuration & custom styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Student Performance Analyzer | Data Alcott Systems",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-banner {
        background: linear-gradient(120deg, #1B4F72 0%, #2E86DE 60%, #16A085 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 18px rgba(27, 79, 114, 0.18);
    }
    .main-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .main-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #EBF5FB;
    }
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2E86DE;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #475569;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.25rem;
    }
    .rec-card {
        padding: 0.95rem 1.15rem;
        border-radius: 10px;
        margin-bottom: 0.75rem;
        border-left: 5px solid #2E86DE;
        background-color: #F8FAFC;
    }
    .rec-high { border-left-color: #E74C3C; background-color: #FDEDEC; }
    .rec-medium { border-left-color: #F39C12; background-color: #FEF9E7; }
    .rec-positive { border-left-color: #27AE60; background-color: #EAFAF1; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Artifact bootstrapping & cached loaders
# ---------------------------------------------------------------------------
def ensure_artifacts_ready() -> None:
    """Run the ML pipeline automatically if data or model artifacts are missing."""
    required = [
        CLUSTERED_DATA_PATH,
        CLUSTER_SUMMARY_PATH,
        RF_MODEL_PATH,
        KMEANS_MODEL_PATH,
        MODEL_METRICS_PATH,
        EDA_SUMMARY_PATH,
    ]
    if not all(path.exists() for path in required):
        with st.spinner("Initializing dataset, training Random Forest & K-Means models..."):
            run_full_pipeline()


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> Dict[str, Any]:
    """Load processed/clustered data, summaries, and evaluation metrics."""
    df = pd.read_csv(CLUSTERED_DATA_PATH)
    cluster_summary = pd.read_csv(CLUSTER_SUMMARY_PATH)
    with open(MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
        model_metrics = json.load(f)
    with open(EDA_SUMMARY_PATH, "r", encoding="utf-8") as f:
        eda_summary = json.load(f)
    return {
        "df": df,
        "cluster_summary": cluster_summary,
        "model_metrics": model_metrics,
        "eda_summary": eda_summary,
    }


@st.cache_resource(show_spinner=False)
def load_trained_models() -> Dict[str, Any]:
    """Load trained Random Forest and K-Means model bundles once per session."""
    return {
        "rf_bundle": load_model_bundle(RF_MODEL_PATH),
        "cluster_bundle": load_clustering_bundle(KMEANS_MODEL_PATH),
    }


def render_kpi_card(label: str, value: str) -> None:
    """Render a styled KPI summary card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendations_list(recommendations: List[Dict[str, str]]) -> None:
    """Render color-coded personalized recommendation cards."""
    for rec in recommendations:
        priority = rec["priority"]
        css_class = (
            "rec-high"
            if priority == "High"
            else ("rec-medium" if priority == "Medium" else "rec-positive")
        )
        badge = "🔴 High Priority" if priority == "High" else ("🟠 Medium Priority" if priority == "Medium" else "🟢 Positive Track")
        st.markdown(
            f"""
            <div class="rec-card {css_class}">
                <strong>{badge} — {rec['area']}</strong><br/>
                <span style="color:#334155;"><b>Observation:</b> {rec['issue']}</span><br/>
                <span style="color:#1E3A8A;"><b>Recommended Action:</b> {rec['action']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_home_page(data: Dict[str, Any]) -> None:
    """Render the Home & Cohort Overview dashboard page."""
    df = data["df"]
    eda = data["eda_summary"]
    metrics = data["model_metrics"]
    cluster_summary = data["cluster_summary"]

    st.subheader("Cohort Overview & Key Metrics")
    cols = st.columns(5)
    with cols[0]:
        render_kpi_card("Total Students", f"{eda['total_students']}")
    with cols[1]:
        render_kpi_card("Avg Performance", f"{eda['average_performance_score']:.1f} / 100")
    with cols[2]:
        render_kpi_card("Average CGPA", f"{eda['average_cgpa']:.2f} / 10")
    with cols[3]:
        render_kpi_card("Avg Attendance", f"{eda['average_attendance']:.1f}%")
    with cols[4]:
        render_kpi_card("Model Accuracy", f"{metrics['accuracy'] * 100:.1f}%")

    st.markdown("---")
    left_col, right_col = st.columns([2.2, 1.0])
    with left_col:
        st.subheader("Performance Category Distribution")
        fig = plot_performance_distribution(df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with right_col:
        st.subheader("Category Breakdown")
        cat_rows = [
            {
                "Category": cat,
                "Students": eda["category_counts"].get(cat, 0),
                "Share (%)": f"{eda['category_percentages'].get(cat, 0.0):.1f}%",
            }
            for cat in CATEGORY_ORDER
        ]
        st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)

        st.subheader("Download Overall Report")
        overall_csv = generate_overall_csv_bytes(df)
        overall_pdf = generate_overall_pdf_bytes(df, eda, metrics, cluster_summary)
        st.download_button(
            label="📥 Download Cohort CSV",
            data=overall_csv,
            file_name="overall_student_analytics_report.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            label="📄 Download Cohort PDF",
            data=overall_pdf,
            file_name="overall_student_analytics_report.pdf",
            mime="application/pdf",
            width="stretch",
        )

    st.markdown("---")
    st.subheader("Interactive Student Dataset Explorer")
    f_col1, f_col2 = st.columns(2)
    selected_cats = f_col1.multiselect(
        "Filter by Performance Category",
        options=CATEGORY_ORDER,
        default=CATEGORY_ORDER,
    )
    selected_years = f_col2.multiselect(
        "Filter by Year of Study",
        options=YEAR_ORDER,
        default=YEAR_ORDER,
    )
    filtered = df[
        df["performance_category"].isin(selected_cats)
        & df["year_of_study"].isin(selected_years)
    ]
    st.caption(f"Showing {len(filtered)} of {len(df)} student records")
    st.dataframe(
        filtered[
            [
                "student_id",
                "age",
                "year_of_study",
                "cgpa",
                "attendance",
                "study_hours",
                "previous_gpa",
                "internship_experience",
                "projects_completed",
                "certifications",
                "performance_score",
                "performance_category",
                "cluster_label",
            ]
        ],
        width="stretch",
        height=320,
    )


def render_eda_page(data: Dict[str, Any]) -> None:
    """Render Exploratory Data Analysis visualizations and statistics."""
    df = data["df"]
    eda = compute_eda_summary(df)

    st.subheader("Exploratory Data Analysis (EDA)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Average CGPA", f"{eda['average_cgpa']:.2f}")
    with c2:
        render_kpi_card("Median CGPA", f"{eda['median_cgpa']:.2f}")
    with c3:
        render_kpi_card("Avg Attendance", f"{eda['average_attendance']:.1f}%")
    with c4:
        render_kpi_card("Avg Study Hours", f"{eda['average_study_hours']:.1f} hrs/wk")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Attendance & Performance",
            "⏱️ Study Hours Analysis",
            "🎓 CGPA Analysis",
            "🔥 Correlation Heatmap",
        ]
    )

    with tab1:
        fig = plot_attendance_vs_performance(df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        corr_att = eda["correlations_with_performance"].get("attendance", 0.0)
        st.info(
            f"Insight: Attendance shows a strong positive correlation (r = {corr_att:.2f}) with "
            "overall performance score. Students maintaining >=85% attendance cluster predominantly "
            "in the 'Good' and 'Excellent' categories."
        )

    with tab2:
        fig = plot_study_hours_analysis(df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        corr_study = eda["correlations_with_performance"].get("study_hours", 0.0)
        st.info(
            f"Insight: Weekly study hours correlate positively (r = {corr_study:.2f}) with student "
            "outcomes. Studying 16+ hours per week produces substantially higher average performance."
        )

    with tab3:
        fig = plot_cgpa_vs_performance(df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        corr_cgpa = eda["correlations_with_performance"].get("cgpa", 0.0)
        st.info(
            f"Insight: Current CGPA is the strongest academic predictor (r = {corr_cgpa:.2f}) of "
            "student performance across all four years of study."
        )

    with tab4:
        fig = plot_correlation_heatmap(df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def render_ml_page(data: Dict[str, Any]) -> None:
    """Render Random Forest classification metrics, confusion matrix, and feature importance."""
    metrics = data["model_metrics"]

    st.subheader("Random Forest Classifier — Evaluation Results")
    st.success(
        "Zero Data Leakage Guarantee: `student_id` and `performance_score` are excluded from ML "
        "features, train/test splitting happens BEFORE any imputation or scaling, and all preprocessing "
        "runs inside a Scikit-learn Pipeline fitted strictly on training data."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    with c2:
        render_kpi_card("Precision", f"{metrics['precision_weighted'] * 100:.2f}%")
    with c3:
        render_kpi_card("Recall", f"{metrics['recall_weighted'] * 100:.2f}%")
    with c4:
        render_kpi_card("F1-Score", f"{metrics['f1_weighted'] * 100:.2f}%")
    with c5:
        render_kpi_card("5-Fold CV Acc", f"{metrics['cv_accuracy_mean'] * 100:.2f}%")

    st.markdown("---")
    col_cm, col_fi = st.columns(2)

    with col_cm:
        st.subheader("Confusion Matrix (Test Set)")
        cm_df = pd.DataFrame(metrics["confusion_matrix"])
        fig_cm = plot_confusion_matrix(cm_df.to_numpy(), metrics["labels"])
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)

    with col_fi:
        st.subheader("Feature Importance")
        fi_df = pd.DataFrame(metrics["feature_importances"])
        fig_fi = plot_feature_importance(fi_df)
        st.pyplot(fig_fi, width="stretch")
        plt.close(fig_fi)

    st.subheader("Per-Class Classification Report")
    report_rows = []
    cls_rep = metrics["classification_report"]
    for label in metrics["labels"]:
        if label in cls_rep:
            row = cls_rep[label]
            report_rows.append(
                {
                    "Performance Category": label,
                    "Precision": round(row["precision"], 3),
                    "Recall": round(row["recall"], 3),
                    "F1-Score": round(row["f1-score"], 3),
                    "Support (Test Samples)": int(row["support"]),
                }
            )
    st.dataframe(pd.DataFrame(report_rows), width="stretch", hide_index=True)


def render_clustering_page(data: Dict[str, Any]) -> None:
    """Render 3-cluster K-Means analysis and visualizations."""
    df = data["df"]
    cluster_summary = data["cluster_summary"]

    st.subheader("Student Segmentation — K-Means Clustering (3 Clusters)")
    fig = plot_student_clusters(df, cluster_summary)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.subheader("Cluster Profile Summary")
    display_df = cluster_summary.rename(
        columns={
            "cluster_id": "Cluster ID",
            "cluster_label": "Segment Name",
            "student_count": "Students",
            "avg_cgpa": "Avg CGPA",
            "avg_attendance": "Avg Attendance (%)",
            "avg_study_hours": "Avg Study Hours",
            "avg_projects": "Avg Projects",
            "avg_performance_score": "Avg Performance Score",
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    st.info(
        "How to interpret clusters: Cluster 0 highlights students needing proactive academic and "
        "attendance support; Cluster 1 represents steady performers who benefit from targeted project "
        "and study boosts; Cluster 2 captures high-achieving students ready for advanced internships."
    )


def render_prediction_page(models: Dict[str, Any]) -> None:
    """Render the interactive individual student prediction & recommendation form."""
    st.subheader("Predict Individual Student Performance & Generate Action Plan")
    st.write(
        "Enter a student's academic and engagement details below to predict their performance "
        "category, inspect class probabilities, view their cluster segment, and download a full report."
    )

    with st.form("student_prediction_form"):
        c1, c2, c3 = st.columns(3)
        student_id = c1.text_input("Student ID / Name", value="NEW-STU-001")
        age = c2.number_input("Age", min_value=17, max_value=30, value=20, step=1)
        year_of_study = c3.selectbox("Year of Study", options=YEAR_ORDER, index=1)

        c4, c5, c6 = st.columns(3)
        cgpa = c4.number_input("Current CGPA (0-10)", min_value=0.0, max_value=10.0, value=7.2, step=0.1)
        previous_gpa = c5.number_input("Previous GPA (0-10)", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
        attendance = c6.slider("Attendance (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.5)

        c7, c8, c9, c10 = st.columns(4)
        study_hours = c7.number_input("Study Hours / Week", min_value=0.0, max_value=60.0, value=16.0, step=0.5)
        internship_experience = c8.selectbox("Internship Experience", options=INTERNSHIP_ORDER, index=0)
        projects_completed = c9.number_input("Projects Completed", min_value=0, max_value=20, value=2, step=1)
        certifications = c10.number_input("Certifications", min_value=0, max_value=15, value=1, step=1)

        submitted = st.form_submit_button("🚀 Predict Performance & Recommend", width="stretch")

    if submitted:
        student_input = {
            "student_id": student_id.strip() or "NEW-STU-001",
            "age": int(age),
            "year_of_study": year_of_study,
            "cgpa": float(cgpa),
            "attendance": float(attendance),
            "study_hours": float(study_hours),
            "previous_gpa": float(previous_gpa),
            "internship_experience": internship_experience,
            "projects_completed": int(projects_completed),
            "certifications": int(certifications),
        }

        prediction = predict_student_performance(student_input, model_bundle=models["rf_bundle"])
        cluster_info = assign_student_cluster(student_input, bundle=models["cluster_bundle"])
        recommendations = generate_recommendations(
            student_input, predicted_category=prediction["predicted_category"]
        )

        st.session_state["last_prediction_result"] = {
            "student_input": student_input,
            "prediction": prediction,
            "cluster_info": cluster_info,
            "recommendations": recommendations,
        }

    result = st.session_state.get("last_prediction_result")
    if result:
        student_input = result["student_input"]
        prediction = result["prediction"]
        cluster_info = result["cluster_info"]
        recommendations = result["recommendations"]

        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi_card("Predicted Category", prediction["predicted_category"])
        with m2:
            render_kpi_card("Prediction Confidence", f"{prediction['confidence']:.1f}%")
        with m3:
            render_kpi_card("Assigned Cluster", cluster_info["cluster_label"].split(":")[0])

        left_col, right_col = st.columns([1.2, 1.8])
        with left_col:
            st.subheader("Category Probabilities")
            probs = prediction["probabilities"]
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            vals = [probs.get(c, 0.0) for c in CATEGORY_ORDER]
            colors = [CATEGORY_COLORS[c] for c in CATEGORY_ORDER]
            bars = ax.barh(CATEGORY_ORDER, vals, color=colors, edgecolor="#2C3E50")
            ax.set_xlim(0, 112)
            ax.set_xlabel("Probability (%)")
            ax.set_title("Random Forest Confidence Breakdown", fontsize=10.5, fontweight="bold")
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.caption(f"Cluster Profile: **{cluster_info['cluster_label']}**")

            csv_bytes = generate_individual_csv_bytes(
                student_input, prediction, cluster_info, recommendations
            )
            pdf_bytes = generate_individual_pdf_bytes(
                student_input, prediction, cluster_info, recommendations
            )
            st.download_button(
                "📥 Download Student Report (CSV)",
                data=csv_bytes,
                file_name=f"{student_input['student_id']}_performance_report.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "📄 Download Student Report (PDF)",
                data=pdf_bytes,
                file_name=f"{student_input['student_id']}_performance_report.pdf",
                mime="application/pdf",
                width="stretch",
            )

        with right_col:
            st.subheader("Personalized Recommendations")
            render_recommendations_list(recommendations)


def render_reports_lookup_page(data: Dict[str, Any], models: Dict[str, Any]) -> None:
    """Allow looking up any dataset student and downloading individual or cohort reports."""
    df = data["df"]
    eda = data["eda_summary"]
    metrics = data["model_metrics"]
    cluster_summary = data["cluster_summary"]

    st.subheader("Automated Reports & Student Profile Lookup")

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "📥 Download Full Cohort Report (CSV)",
        data=generate_overall_csv_bytes(df),
        file_name="overall_student_analytics_report.csv",
        mime="text/csv",
        width="stretch",
    )
    dl2.download_button(
        "📄 Download Full Cohort Report (PDF)",
        data=generate_overall_pdf_bytes(df, eda, metrics, cluster_summary),
        file_name="overall_student_analytics_report.pdf",
        mime="application/pdf",
        width="stretch",
    )

    st.markdown("---")
    selected_id = st.selectbox("Select Student ID for Individual Report", options=df["student_id"].tolist())
    row = df[df["student_id"] == selected_id].iloc[0].to_dict()

    prediction = predict_student_performance(row, model_bundle=models["rf_bundle"])
    cluster_info = {"cluster_id": int(row["cluster_id"]), "cluster_label": str(row["cluster_label"])}
    recommendations = generate_recommendations(row, predicted_category=str(row["performance_category"]))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Actual Category", str(row["performance_category"]))
    with c2:
        render_kpi_card("Model Prediction", prediction["predicted_category"])
    with c3:
        render_kpi_card("Performance Score", f"{float(row['performance_score']):.1f}")
    with c4:
        render_kpi_card("CGPA / Attendance", f"{float(row['cgpa']):.2f} / {float(row['attendance']):.0f}%")

    col_left, col_right = st.columns([1.1, 1.9])
    with col_left:
        st.write("**Student Record Summary**")
        profile_table = pd.DataFrame(
            [
                {"Attribute": k, "Value": str(row[k])}
                for k in [
                    "student_id",
                    "age",
                    "year_of_study",
                    "cgpa",
                    "previous_gpa",
                    "attendance",
                    "study_hours",
                    "internship_experience",
                    "projects_completed",
                    "certifications",
                    "cluster_label",
                ]
            ]
        )
        st.dataframe(profile_table, width="stretch", hide_index=True)

        st.download_button(
            f"📥 Download {selected_id} CSV",
            data=generate_individual_csv_bytes(row, prediction, cluster_info, recommendations),
            file_name=f"{selected_id}_performance_report.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            f"📄 Download {selected_id} PDF",
            data=generate_individual_pdf_bytes(row, prediction, cluster_info, recommendations),
            file_name=f"{selected_id}_performance_report.pdf",
            mime="application/pdf",
            width="stretch",
        )

    with col_right:
        st.write("**Personalized Mentorship Recommendations**")
        render_recommendations_list(recommendations)


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Render sidebar navigation, banner, and active dashboard page."""
    ensure_artifacts_ready()
    data = load_dashboard_data()
    models = load_trained_models()

    st.markdown(
        f"""
        <div class="main-banner">
            <h1>🎓 {INTERNSHIP_INFO['project']}</h1>
            <p>
                <b>{INTERNSHIP_INFO['company']}</b> &nbsp;|&nbsp;
                Task ID: <b>{INTERNSHIP_INFO['task_id']}</b> &nbsp;|&nbsp;
                Student Code: <b>{INTERNSHIP_INFO['student_code']}</b> &nbsp;|&nbsp;
                {INTERNSHIP_INFO['domain']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Dashboard View",
            options=[
                "🏠 Home & Overview",
                "📊 Exploratory Data Analysis",
                "🤖 ML Model & Feature Importance",
                "🧩 Student Clustering (K-Means)",
                "🎯 Predict & Recommend",
                "📑 Reports & Student Lookup",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown(
            f"""
            **Internship Profile**
            - **Company:** {INTERNSHIP_INFO['company']}
            - **Task ID:** `{INTERNSHIP_INFO['task_id']}`
            - **Student Code:** `{INTERNSHIP_INFO['student_code']}`
            - **Students Loaded:** `{len(data['df'])}`
            """
        )

        if st.button("🔄 Retrain & Refresh Pipeline", width="stretch"):
            with st.spinner("Regenerating dataset and retraining models..."):
                run_full_pipeline()
                st.cache_data.clear()
                st.cache_resource.clear()
            st.rerun()

    if page == "🏠 Home & Overview":
        render_home_page(data)
    elif page == "📊 Exploratory Data Analysis":
        render_eda_page(data)
    elif page == "🤖 ML Model & Feature Importance":
        render_ml_page(data)
    elif page == "🧩 Student Clustering (K-Means)":
        render_clustering_page(data)
    elif page == "🎯 Predict & Recommend":
        render_prediction_page(models)
    elif page == "📑 Reports & Student Lookup":
        render_reports_lookup_page(data, models)


if __name__ == "__main__":
    main()
