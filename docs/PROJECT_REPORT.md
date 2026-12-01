# Internship Project Report: AI Student Performance Analyzer

**Company:** Data Alcott Systems  
**Task ID:** AI-SS-010  
**Project Title:** AI Student Performance Analyzer  
**Student Code:** DAS015038  
**Domain:** Student Support & Internship Management ML Analytics  

---

## 1. Executive Summary
The **AI Student Performance Analyzer** is an end-to-end machine learning analytics platform designed to support academic advisors and internship coordinators at **Data Alcott Systems**. By combining Exploratory Data Analysis (EDA), supervised Random Forest classification, unsupervised K-Means student clustering, a personalized recommendation engine, and automated CSV/PDF reporting inside an interactive Streamlit dashboard, the system transforms raw student academic and engagement data into early interventions and measurable mentorship actions.

---

## 2. Problem Statement
Student support teams and internship management programs frequently track multiple indicators—such as CGPA, class attendance, weekly self-study hours, prior academic scores, projects, and certifications—across hundreds of learners. Manually identifying at-risk students or tailoring guidance for each learner is slow and inconsistent. This project automates:
1. Cleaning and engineering meaningful academic and engagement features.
2. Discovering key correlations and cohort trends via EDA.
3. Predicting a student's performance tier (`Low`, `Average`, `Good`, `Excellent`) with class probabilities.
4. Segmenting students into 3 behavioral/academic clusters.
5. Recommending concrete next steps and generating downloadable CSV/PDF reports.

---

## 3. Dataset Design & Preprocessing

### 3.1 Dataset Schema
The dataset generator (`src/data_generator.py`) creates **300 unique student records** (`>= 200` required) with the following attributes:
- `student_id`: Unique identifier (`STU0001`–`STU0300`)
- `age`: Student age (`18`–`25`)
- `year_of_study`: Academic year (`1st Year`, `2nd Year`, `3rd Year`, `4th Year`)
- `cgpa`: Current Cumulative GPA on a `0.0–10.0` scale
- `attendance`: Class attendance percentage (`40%–100%`)
- `study_hours`: Weekly self-study hours (`3–38 hrs/week`)
- `previous_gpa`: Prior term GPA on a `0.0–10.0` scale
- `internship_experience`: Binary indicator (`Yes` / `No`)
- `projects_completed`: Count of completed technical/academic projects (`0–9`)
- `certifications`: Count of completed certifications (`0–7`)
- `performance_score`: Composite realistic score (`0–100`)
- `performance_category`: Target tier (`Low` < 50, `Average` 50–69.99, `Good` 70–84.99, `Excellent` >= 85)

To reflect real-world ingestion, 14 missing cells and 6 duplicate rows are injected into `data/raw_students.csv` and cleaned by `src/preprocessing.py`.

### 3.2 Feature Engineering & Data Leakage Prevention
- **Row-wise Engineered Features:**
  - `gpa_change = cgpa - previous_gpa`
  - `practical_exposure_score = projects_completed + 1.5 * certifications + (2 if internship == 'Yes' else 0)`
  - `study_consistency_index = (attendance / 100) * min(study_hours / 25, 1.5)`
- **Data Leakage Safeguards:**
  - `performance_score` and `student_id` are strictly excluded from supervised ML input features `X`.
  - Stratified 80/20 `train_test_split` is executed *before* any missing-value imputation, ordinal encoding, or standard scaling.
  - All preprocessing transformers live inside a Scikit-learn `Pipeline` + `ColumnTransformer` fitted exclusively on `X_train`.

---

## 4. Machine Learning & Clustering Methodology

### 4.1 Supervised Classification (Random Forest Classifier)
- **Model:** `RandomForestClassifier(n_estimators=220, max_depth=10, min_samples_split=4, min_samples_leaf=2, class_weight="balanced", random_state=42)`
- **Validation:** 5-fold Stratified Cross-Validation on the training split plus held-out test-set evaluation using Accuracy, Weighted Precision, Weighted Recall, Weighted F1-Score, Confusion Matrix, and Feature Importance.

### 4.2 Unsupervised Segmentation (K-Means Clustering)
- **Features Used:** `cgpa`, `attendance`, `study_hours`, `previous_gpa`, `projects_completed`, `certifications` (imputed and scaled via `StandardScaler`).
- **Clusters (`k = 3`):** Ordered deterministically by average `performance_score`:
  - `Cluster 0: Needs Academic Support`
  - `Cluster 1: Steady Performers`
  - `Cluster 2: High Achievers`

---

## 5. Personalized Recommendation System & Reporting
The recommendation engine (`src/recommendations.py`) evaluates each student's CGPA, attendance, study hours, completed projects, certifications, internship experience, and predicted category to generate prioritized (`High`, `Medium`, `Positive`) action items. The reporting module (`src/reports.py`) exports both individual and cohort analytics reports in **CSV** and **PDF** formats.

---

## 6. Conclusion
The AI Student Performance Analyzer delivers a complete, production-structured analytics solution for **Data Alcott Systems (Task ID: AI-SS-010)**. It demonstrates end-to-end data science best practices—clean modular Python code, strict leakage prevention, interpretable ML evaluation, unsupervised segmentation, actionable recommendations, and an accessible Streamlit interface.
