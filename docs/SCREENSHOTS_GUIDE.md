# Screenshots Guide for Internship Submission

Use this checklist to capture clean, high-resolution screenshots of the **AI Student Performance Analyzer** for your **Data Alcott Systems (Task ID: AI-SS-010 | DAS015038)** submission.

## Preparation
1. Run `python main.py` to ensure all models, charts, and reports are freshly generated.
2. Run `streamlit run app.py` and maximize your browser window (set zoom to 100%).
3. Recommended folder: create `docs/screenshots/` to store your captured PNG images.

## Required Screenshots Checklist

| # | Dashboard Page / View | What Should Be Visible | Suggested Filename |
|---|------------------------|------------------------|--------------------|
| 1 | **Home & Overview** | Gradient header banner, 5 KPI cards (Total Students, Avg Performance, Avg CGPA, Avg Attendance, Model Accuracy), and Category Distribution chart | `01_home_overview.png` |
| 2 | **Home — Dataset Explorer** | Filtered student table and "Download Cohort CSV / PDF" buttons | `02_cohort_explorer_downloads.png` |
| 3 | **Exploratory Data Analysis** | Attendance vs Performance chart, Study Hours chart, CGPA chart, and Correlation Heatmap | `03_eda_correlation_heatmap.png` |
| 4 | **ML Model & Feature Importance** | Accuracy, Precision, Recall, F1, 5-Fold CV metrics, Confusion Matrix, and Feature Importance bar chart | `04_ml_model_results.png` |
| 5 | **Student Clustering (K-Means)** | 3-cluster scatter + comparison plot and the Cluster Profile Summary table | `05_kmeans_clustering.png` |
| 6 | **Predict & Recommend** | Filled input form, predicted category, confidence %, probability bar chart, and color-coded recommendations | `06_prediction_recommendations.png` |
| 7 | **Reports & Student Lookup** | Selected student profile, actual vs predicted tier, and CSV/PDF download buttons | `07_reports_student_lookup.png` |
| 8 | **CLI Pipeline Output** | Terminal window showing `python main.py` completing steps `[1/7]` through `[7/7]` | `08_cli_pipeline_output.png` |

## Tips for Clean Screenshots
- Use `Win + Shift + S` (Windows Snipping Tool) or `Cmd + Shift + 4` (macOS).
- Keep the sidebar visible on at least the first screenshot so the **Data Alcott Systems / AI-SS-010 / DAS015038** metadata is clearly shown.
- Also open one generated PDF (`outputs/reports/overall_student_analytics_report.pdf`) and capture a screenshot if your evaluator requests visual proof of PDF exports.
