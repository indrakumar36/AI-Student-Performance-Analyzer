"""End-to-end pipeline runner for AI Student Performance Analyzer.

Company: Data Alcott Systems
Task ID: AI-SS-010
Student Code: DAS015038
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.clustering import assign_student_cluster, run_student_clustering
from src.config import DEFAULT_NUM_STUDENTS, INTERNSHIP_INFO, RAW_DATA_PATH, ensure_directories
from src.data_generator import generate_student_dataset
from src.eda import run_eda
from src.model import predict_student_performance, train_and_evaluate_model
from src.preprocessing import prepare_eda_dataset
from src.recommendations import generate_recommendations
from src.reports import save_all_reports


def run_full_pipeline(n_students: int = DEFAULT_NUM_STUDENTS) -> None:
    """Execute dataset generation, preprocessing, EDA, ML training, clustering, and reporting."""
    ensure_directories()
    print("=" * 72)
    print(f"Project : {INTERNSHIP_INFO['project']}")
    print(f"Company : {INTERNSHIP_INFO['company']} | Task ID: {INTERNSHIP_INFO['task_id']}")
    print(f"Student : {INTERNSHIP_INFO['student_code']}")
    print("=" * 72)

    # 1. Generate dataset
    print(f"\n[1/7] Generating student dataset ({n_students} unique records)...")
    raw_df = generate_student_dataset(n_students=n_students, output_path=RAW_DATA_PATH)
    print(f"      Raw rows saved to {RAW_DATA_PATH} (rows={len(raw_df)} including injected dirty samples)")

    # 2. Clean & prepare EDA dataset
    print("\n[2/7] Cleaning and preprocessing dataset...")
    processed_df, clean_stats = prepare_eda_dataset(raw_df)
    print(
        f"      Initial rows: {clean_stats['initial_rows']} | "
        f"Duplicates removed: {clean_stats['duplicates_removed']} | "
        f"Clean rows: {clean_stats['clean_rows']} | "
        f"Missing cells resolved: {clean_stats['missing_cells_detected']}"
    )

    # 3. Exploratory Data Analysis
    print("\n[3/7] Running Exploratory Data Analysis & saving charts...")
    eda_summary = run_eda(processed_df, save_outputs=True)
    print(
        f"      Avg CGPA: {eda_summary['average_cgpa']} | "
        f"Avg Attendance: {eda_summary['average_attendance']}% | "
        f"Avg Study Hours: {eda_summary['average_study_hours']} hrs/wk | "
        f"Avg Performance: {eda_summary['average_performance_score']}"
    )
    print(f"      Category Counts: {eda_summary['category_counts']}")

    # 4. Train & evaluate Random Forest Classifier (leakage-free pipeline)
    print("\n[4/7] Training Random Forest Classifier (strict zero-leakage pipeline)...")
    model_bundle = train_and_evaluate_model(raw_df, save_outputs=True)
    metrics = model_bundle["metrics"]
    print(
        f"      Accuracy: {metrics['accuracy']*100:.2f}% | "
        f"Precision: {metrics['precision_weighted']*100:.2f}% | "
        f"Recall: {metrics['recall_weighted']*100:.2f}% | "
        f"F1-Score: {metrics['f1_weighted']*100:.2f}% | "
        f"5-Fold CV Acc: {metrics['cv_accuracy_mean']*100:.2f}%"
    )

    # 5. K-Means Student Clustering (3 clusters)
    print("\n[5/7] Running K-Means clustering (3 clusters)...")
    clustered_df, cluster_summary, cluster_bundle = run_student_clustering(
        processed_df, n_clusters=3, save_outputs=True
    )
    for _, row in cluster_summary.iterrows():
        print(
            f"      {row['cluster_label']}: n={int(row['student_count'])}, "
            f"CGPA={row['avg_cgpa']:.2f}, Attendance={row['avg_attendance']:.1f}%, "
            f"Score={row['avg_performance_score']:.2f}"
        )

    # 6. Sample Prediction & Recommendations
    print("\n[6/7] Testing individual prediction & recommendation system...")
    sample_student = {
        "student_id": "DEMO-001",
        "age": 20,
        "year_of_study": "2nd Year",
        "cgpa": 6.1,
        "attendance": 71.0,
        "study_hours": 10.5,
        "previous_gpa": 6.4,
        "internship_experience": "No",
        "projects_completed": 1,
        "certifications": 0,
    }
    prediction = predict_student_performance(sample_student, model_bundle=model_bundle)
    cluster_info = assign_student_cluster(sample_student, bundle=cluster_bundle)
    recommendations = generate_recommendations(
        sample_student, predicted_category=prediction["predicted_category"]
    )
    print(
        f"      Sample Prediction: {prediction['predicted_category']} "
        f"(Confidence: {prediction['confidence']:.1f}%) | {cluster_info['cluster_label']}"
    )
    print(f"      Generated {len(recommendations)} personalized recommendations.")

    # 7. Automated Reports (CSV + PDF)
    print("\n[7/7] Generating automated CSV & PDF reports...")
    report_paths = save_all_reports(
        df=clustered_df,
        eda_summary=eda_summary,
        model_metrics=metrics,
        cluster_summary=cluster_summary,
        sample_student=sample_student,
        sample_prediction=prediction,
        sample_cluster=cluster_info,
        sample_recommendations=recommendations,
    )
    for key, path in report_paths.items():
        print(f"      Saved {key}: {Path(path)}")

    print("\nPipeline completed successfully! Launch dashboard with: streamlit run app.py")


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(description="Run AI Student Performance Analyzer pipeline.")
    parser.add_argument(
        "--students",
        type=int,
        default=DEFAULT_NUM_STUDENTS,
        help="Number of unique student records to generate (minimum 200).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_full_pipeline(n_students=args.students)
