# ABC Technologies – Salary Prediction System

A Machine Learning application built for ABC Technologies' HR department to estimate candidate salary packages automatically based on qualifications, experience, and profile attributes.

---

## 📌 Project Overview

ABC Technologies receives hundreds of candidate applications daily across India. Manually determining salary packages is time-consuming and prone to inconsistency. This project provides an automated, objective, and fair Machine Learning pipeline and an interactive Streamlit web dashboard for HR executives.

### Objectives Achieved:
- **Part A – Data Understanding**: Dataset dimension checks, data types, missing value audits, and descriptive statistics.
- **Part B – Exploratory Data Analysis**: 6 visual plots analyzing salary distributions, experience trends, qualification tiers, role compensation, feature correlation, and gender pay equality.
- **Part C – Data Preprocessing**: Categorical label encoding (`LabelEncoder`), feature matrix isolation ($X$ vs $y$), and an 80/20 train-test split.
- **Part D – Machine Learning Modeling**: Evaluation and metric comparison ($R^2$, MAE, MSE) of Linear Regression, Decision Tree Regressor, and **Random Forest Regressor** ($R^2 = 90.72\%$).
- **Part E – Streamlit HR Dashboard**: Interactive web app (`app.py`) delivering live salary predictions, experience level categorization, and automated HR recommendation notices.

---

## 📁 Repository Structure

```
.
├── app.py                              # Streamlit Web Application (Part E)
├── train_model.py                      # Full ML Training & Pipeline Script (Parts A–D)
├── prepare_data.py                     # Synthetic Age & Gender Data Enrichment Script
├── job_salary_prediction_dataset.csv   # Original Raw Dataset
├── salary_data_enriched.csv            # Enriched Dataset
├── best_model.pkl                      # Serialized Winning Random Forest Model
├── encoders.pkl                        # Serialized Categorical LabelEncoders
├── requirements.txt                    # Python Dependencies List
├── setup.bat                           # Windows CMD Setup Script
├── setup.ps1                           # Windows PowerShell Setup Script
├── README.md                           # Project Documentation
└── plots/                              # Saved EDA Visualizations (Figures 1–6)
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Installation
Clone or open this repository, then run the setup script to create a virtual environment and install dependencies:

**In PowerShell**:
```powershell
.\setup.ps1
```

**In Command Prompt (CMD)**:
```cmd
setup.bat
```

---

### 2. Run the Machine Learning Pipeline (Parts A–D)
To execute data analysis, generate EDA plots, train models, and export `best_model.pkl`:

```powershell
python train_model.py
```

---

### 3. Launch the HR Web Application (Part E)
To launch the interactive Streamlit dashboard:

```powershell
streamlit run app.py
```
> Or run directly via Python:
> ```powershell
> .\venv\Scripts\python.exe -m streamlit run app.py
> ```
> Open `http://localhost:8501` in your browser.

---

## 📊 Model Performance Comparison

| Algorithm | $R^2$ Score | Mean Absolute Error (MAE) | Mean Squared Error (MSE) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | `0.4539` | $21,482.87 | 741,342,537.58 | Baseline |
| **Decision Tree Regressor** | `0.8309` | $12,004.83 | 229,563,289.28 | Moderate |
| 🏆 **Random Forest Regressor** | **`0.9072`** | **$8,879.48** | **125,952,200.67** | **Selected Best Model** |

---

## 💻 HR Dashboard Features (Streamlit)

- **Candidate Profile Inputs**: Sliders and dropdowns for Age, Gender, Education Level, Experience Years, Job Title, Verified Skills, and Certifications.
- **Dynamic Seniority Classification**:
  - **Fresher / Entry Level**: 0–2 Years Experience
  - **Junior Professional**: 3–5 Years Experience
  - **Mid-Level Professional**: 6–10 Years Experience
  - **Senior / Executive Lead**: 11+ Years Experience
- **Automated HR Decision Notices**: Evaluates predicted package against salary thresholds to recommend standard offer approval, competitive package alignment, or high-tier directorate approval.

---

## 👤 Author
Developed for Machine Learning Engineer Project Assessment.
