# GitHub Upload Instructions

Follow this step-by-step guide to upload your **AI Student Performance Analyzer** project to GitHub.

## 1. Create a New Repository on GitHub
1. Log in to [github.com](https://github.com).
2. Click the **+** icon (top right) -> **New repository**.
3. Enter repository name: `ai-student-performance-analyzer`
4. Add description: `AI Student Performance Analyzer - Data Alcott Systems Internship (Task ID: AI-SS-010, Student Code: DAS015038)`
5. Choose **Public** (or **Private** if required by your internship).
6. **Do not** initialize with a README, `.gitignore`, or license (they already exist in your local folder).
7. Click **Create repository**.

## 2. Initialize Git & Push Your Project
Open PowerShell or Terminal inside `student_performance_analyzer/`:

```bash
# Check you are inside student_performance_analyzer/
git init

# Verify .gitignore excludes .venv/ and __pycache__/
git status

# Stage all project files
git add .

# Create initial commit
git commit -m "Complete AI Student Performance Analyzer (Task AI-SS-010 | DAS015038)"

# Rename branch to main
git branch -M main

# Link your GitHub repository (replace <your-username> with your GitHub username)
git remote add origin https://github.com/<your-username>/ai-student-performance-analyzer.git

# Push to GitHub
git push -u origin main
```

## 3. Verify Upload
Refresh your GitHub repository page in the browser and confirm:
- `README.md` renders cleanly on the repository home page.
- `app.py`, `main.py`, `requirements.txt`, `src/`, and `docs/` are all visible.
- Virtual environment folders (`.venv/`) and `__pycache__/` were NOT uploaded.
