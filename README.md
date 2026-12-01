# AI Student Performance Analyzer

**Internship Organization:** Data Alcott Systems  
**Task ID:** `AI-SS-010`  
**Student Code:** `DAS015038`  
**Domain:** Student Support & Internship Management ML Analytics  

---

## 1. Project Overview

The **AI Student Performance Analyzer** is an end-to-end Data Science and Machine Learning application built with Python and Streamlit. It analyzes student academic records, uncovers behavioral drivers of success through Exploratory Data Analysis (EDA), predicts student performance categories using a **leakage-free Random Forest Classifier**, groups learners into 3 actionable cohorts using **K-Means Clustering**, generates **personalized recommendations**, and exports automated **CSV and PDF reports**.

### Key Features
- **Realistic Synthetic Dataset (`>= 200` records):** Generates 300 student records covering `student_id`, `age`, `year_of_study`, `cgpa`, `attendance`, `study_hours`, `previous_gpa`, `internship_experience`, `projects_completed`, `certifications`, `performance_score`, and `performance_category` (`Low`, `Average`, `Good`, `Excellent`).
- **Leakage-Free Preprocessing & Feature Engineering:** Deduplicates records, resolves missing values, encodes categorical features, and engineers `gpa_change`, `practical_exposure_score`, and `study_consistency_index` inside a Scikit-learn `Pipeline` fitted strictly on training data.
- **Exploratory Data Analysis (EDA):** Computes cohort metrics and generates distribution charts, attendance/study-hours/CGPA plots, and correlation heatmaps.
- **Machine Learning Prediction:** Random Forest Classifier evaluated with Accuracy, Weighted Precision, Recall, F1-Score, 5-Fold Cross-Validation, Confusion Matrix, and Feature Importance.
- **K-Means Student Clustering:** Groups students into 3 clear profiles (`Needs Academic Support`, `Steady Performers`, `High Achievers`) and compares average CGPA, attendance, and performance scores.
- **Interactive Prediction & Recommendations:** Lets mentors enter a new student's metrics, see prediction confidence and class probabilities, inspect tailored advice, and download CSV/PDF reports.
- **Automated Reporting:** Generates both cohort-level and individual student reports in CSV and PDF formats.

---

## 2. Project Folder Structure

```text
student_performance_analyzer/
├── data/                     # Raw, processed, and clustered CSV datasets
├── docs/                     # Formal project report, setup, screenshots & GitHub guides
├── models/                   # Saved Random Forest & K-Means pipelines + metrics JSON
├── outputs/
│   ├── charts/               # Saved PNG visualizations (EDA, CM, feature importance, clusters)
│   └── reports/              # Generated overall and individual CSV & PDF reports
├── src/
│   ├── __init__.py
│   ├── config.py             # Paths, constants, feature schemas, color palettes
│   ├── data_generator.py     # Synthetic student dataset generator (>= 200 records)
│   ├── preprocessing.py      # Data cleaning, feature engineering, ML ColumnTransformer
│   ├── eda.py                # Summary statistics and Seaborn/Matplotlib visualizations
│   ├── model.py              # Random Forest training, evaluation, and prediction
│   ├── clustering.py         # 3-cluster K-Means segmentation and PCA/profile plots
│   ├── recommendations.py    # Rule-based personalized mentorship recommendation engine
│   └── reports.py            # Automated CSV and PDF report generation
├── app.py                    # Interactive multi-page Streamlit dashboard
├── main.py                   # CLI runner executing the complete pipeline
├── requirements.txt          # Python dependencies
└── README.md                 # Project overview & quickstart guide
```

---

## 3. Setup & Execution Commands

### Step 1: Open the Project Folder
```bash
cd student_performance_analyzer
```

### Step 2: Create & Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Full ML Pipeline (Generates Data, Charts, Models & Reports)
```bash
python main.py
```

### Step 5: Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## 4. Simple Explanation for Internship Evaluation

If you need to explain this project clearly during your **Data Alcott Systems** evaluation, here is a simple 60-second summary:

1. **Problem:** Educational institutions and internship teams need an early, data-driven way to identify struggling students, understand what drives academic performance, and provide targeted mentorship.
2. **Data & Cleaning:** We generate 300 realistic student records (with simulated missing entries and duplicates), clean duplicates, handle missing values, and engineer domain features such as GPA change (`cgpa - previous_gpa`) and practical exposure (projects + certifications + internships).
3. **Preventing Data Leakage:** Before training our Random Forest model, we remove `performance_score` (since `performance_category` is derived from it) and split into 80% training and 20% testing data *before* fitting any imputer or scaler.
4. **Two ML Models:**
   - **Supervised (Random Forest Classifier):** Predicts whether a student falls into `Low`, `Average`, `Good`, or `Excellent`, along with confidence probabilities and feature importance.
   - **Unsupervised (K-Means Clustering):** Groups students into 3 clusters (`Needs Academic Support`, `Steady Performers`, `High Achievers`) to help coordinators design batch-level support programs.
5. **Action & Reporting:** Based on weak areas (low CGPA, <75% attendance, low study hours, few projects), the system generates personalized action plans and exports clean CSV/PDF reports inside a Streamlit web app.

---

## 5. Additional Documentation

- [Formal Project Report](docs/PROJECT_REPORT.md)
- [Detailed Setup Instructions](docs/SETUP_INSTRUCTIONS.md)
- [Screenshots Guide](docs/SCREENSHOTS_GUIDE.md)
- [GitHub Upload Instructions](docs/GITHUB_UPLOAD_GUIDE.md)
