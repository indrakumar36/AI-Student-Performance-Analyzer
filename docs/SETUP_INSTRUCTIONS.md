# Setup Instructions

Follow these steps to install and run the **AI Student Performance Analyzer** on Windows, macOS, or Linux.

## Prerequisites
- Python **3.10+** installed and added to PATH ([python.org/downloads](https://www.python.org/downloads/))
- `pip` package manager (bundled with Python)
- Git (optional, for version control / GitHub upload)

---

## 1. Navigate to the Project Directory
```bash
cd student_performance_analyzer
```

## 2. Create and Activate a Virtual Environment
### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> If PowerShell blocks script execution, run once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### Windows (Command Prompt)
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install Required Libraries
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Run the End-to-End Pipeline (CLI)
This generates the dataset (`data/`), runs EDA charts (`outputs/charts/`), trains the Random Forest and K-Means models (`models/`), and produces sample CSV & PDF reports (`outputs/reports/`):
```bash
python main.py
```

## 5. Start the Streamlit Interactive Dashboard
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`.

## Troubleshooting
- **Missing Python error on Windows:** Ensure you installed Python from python.org with *"Add python.exe to PATH"* checked, rather than the empty Microsoft Store alias.
- **Port 8501 already in use:** Run `streamlit run app.py --server.port 8502`.
- **Charts or models missing in UI:** Click **"Retrain & Refresh Pipeline"** in the Streamlit sidebar, or run `python main.py`.
