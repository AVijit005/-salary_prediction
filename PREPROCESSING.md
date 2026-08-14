# Data Preprocessing Documentation
## ABC Technologies - Salary Prediction System

---

## 1. Overview

This document describes the complete data preprocessing pipeline used in the Employee Salary Prediction project. The preprocessing steps ensure the raw dataset is transformed into a clean, model-ready format.

---

## 2. Dataset Description

### 2.1 Raw Dataset
- **File**: `job_salary_prediction_dataset.csv`
- **Records**: 250,000 rows
- **Features**: 10 columns (original)

### 2.2 Enriched Dataset
- **File**: `salary_data_enriched.csv`
- **Records**: 250,000 rows
- **Features**: 12 columns (after enrichment)

### 2.3 Feature Descriptions

| Feature | Type | Description | Range/Values |
|---------|------|-------------|--------------|
| `job_title` | Categorical | Job role/position | 12 unique roles |
| `experience_years` | Numerical | Years of work experience | 0-20 years |
| `education_level` | Categorical | Highest education attained | High School, Diploma, Bachelor, Master, PhD |
| `skills_count` | Numerical | Number of verified skills | 1-19 |
| `industry` | Categorical | Industry sector | 10 industries |
| `company_size` | Categorical | Company size category | Small, Medium, Large, Enterprise, Startup |
| `location` | Categorical | Work location/country | 10 countries |
| `remote_work` | Categorical | Remote work option | No, Hybrid, Yes |
| `certifications` | Numerical | Number of certifications | 0-5 |
| `salary` | Numerical | **Target variable** - Annual salary | $31,867 - $333,046 |
| `age` | Numerical | Employee age (synthetic) | 22-60 years |
| `gender` | Categorical | Employee gender (synthetic) | Male, Female |

---

## 3. Preprocessing Pipeline

### 3.1 Step 1: Data Enrichment (`prepare_data.py`)

The original dataset lacked demographic attributes. Synthetic `age` and `gender` columns were added:

```python
# Age generation: based on experience + random base age (22-28)
base_age = np.random.randint(22, 29, size=len(df))
df["age"] = df["experience_years"] + base_age
df["age"] = df["age"].clip(22, 60)  # Cap at realistic range

# Gender assignment: balanced probability
df["gender"] = np.random.choice(["Male", "Female"], size=len(df), p=[0.52, 0.48])
```

**Rationale**:
- Age is derived from experience to maintain logical consistency
- Clipping ensures age stays within realistic working age (22-60)
- Gender distribution mirrors real-world workforce demographics

---

### 3.2 Step 2: Missing Value Analysis

```python
# Check for missing values
print(f"Total missing values: {df.isnull().sum().sum()}")
# Result: 0
```

**Finding**: The dataset contains **no missing values**. No imputation was necessary.

---

### 3.3 Step 3: Data Type Verification

| Column | Original Type | Verified Type | Action Needed |
|--------|---------------|---------------|---------------|
| `job_title` | object (string) | object | Encode to numeric |
| `experience_years` | int64 | int64 | None |
| `education_level` | object (string) | object | Encode to numeric |
| `skills_count` | int64 | int64 | None |
| `industry` | object (string) | object | Encode to numeric |
| `company_size` | object (string) | object | Encode to numeric |
| `location` | object (string) | object | Encode to numeric |
| `remote_work` | object (string) | object | Encode to numeric |
| `certifications` | int64 | int64 | None |
| `salary` | int64 | int64 | Target variable |
| `age` | int64 | int64 | None |
| `gender` | object (string) | object | Encode to numeric |

---

### 3.4 Step 4: Categorical Encoding

**Method**: `LabelEncoder` from scikit-learn

**Why LabelEncoder?**
- Converts categorical text labels to sequential integers
- Suitable for ordinal and nominal categorical data
- Maintains consistent encoding across training and inference

```python
from sklearn.preprocessing import LabelEncoder

categorical_cols = df.select_dtypes(include=["object"]).columns
encoders = {}
df_encoded = df.copy()

for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    encoders[col] = le
```

**Encoding Mappings**:

| Category | Encoded Values |
|----------|----------------|
| `job_title` | AI Engineer=0, Backend Developer=1, ..., Software Engineer=11 |
| `education_level` | Bachelor=0, Diploma=1, High School=2, Master=3, PhD=4 |
| `industry` | Consulting=0, Education=1, ..., Telecom=9 |
| `company_size` | Enterprise=0, Large=1, Medium=2, Small=3, Startup=4 |
| `location` | Australia=0, Canada=1, ..., USA=9 |
| `remote_work` | Hybrid=0, No=1, Yes=2 |
| `gender` | Female=0, Male=1 |

**Encoder Serialization**:
```python
joblib.dump(encoders, "encoders.pkl")
```
Encoders are saved for consistent encoding during model inference in the Streamlit app.

---

### 3.5 Step 5: Feature-Target Separation

```python
# Features (X): All columns except salary
X = df_encoded.drop(columns=["salary"])

# Target (y): Salary column
y = df_encoded["salary"]
```

---

### 3.6 Step 6: Data Sampling

For faster training during demo/presentation:

```python
if len(df_encoded) > 50000:
    df_sample = df_encoded.sample(n=50000, random_state=42)
    X = df_sample.drop(columns=["salary"])
    y = df_sample["salary"]
```

**Rationale**:
- 50,000 rows sufficient for model training
- Reduces training time from ~5 min to ~30 sec
- `random_state=42` ensures reproducibility

---

### 3.7 Step 7: Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
```

| Set | Size | Purpose |
|-----|------|---------|
| Training | 40,000 rows (80%) | Model learning |
| Testing | 10,000 rows (20%) | Model evaluation |

---

## 4. Preprocessing Summary

### Pipeline Flow
```
Raw CSV (250K rows)
    ↓
Data Enrichment (add age, gender)
    ↓
Missing Value Check (0 found)
    ↓
Data Type Verification
    ↓
Label Encoding (7 categorical columns)
    ↓
Feature-Target Separation
    ↓
Sampling (50K rows for speed)
    ↓
Train-Test Split (80/20)
    ↓
Model Training
```

### Files Generated

| File | Description |
|------|-------------|
| `salary_data_enriched.csv` | Enriched dataset with 12 columns |
| `encoders.pkl` | Serialized LabelEncoders for all categorical columns |
| `best_model.pkl` | Trained Random Forest model |

---

## 5. Model Training Results

### 5.1 Algorithms Compared

| Algorithm | R2 Score | MAE | MSE |
|-----------|----------|-----|-----|
| Linear Regression | 0.4539 | $21,482.87 | 741,342,537.58 |
| Decision Tree | 0.8309 | $12,004.83 | 229,563,289.28 |
| **Random Forest** | **0.9072** | **$8,879.48** | **125,952,200.67** |

### 5.2 After Hyperparameter Tuning

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| R2 Score | 0.9072 | 0.9376 | +3.04% |
| MAE | $8,879 | $7,166 | -19.3% |
| RMSE | $11,223 | $9,206 | -18.0% |

### 5.3 Best Parameters (Tuned)
```python
{
    'max_depth': None,
    'min_samples_split': 2,
    'n_estimators': 100
}
```

---

## 6. Key Preprocessing Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Encoding Method | LabelEncoder | Simple, consistent, works with tree-based models |
| Missing Value Handling | None needed | Dataset complete (0 null values) |
| Sampling | 50K rows | Balance between speed and accuracy |
| Train-Test Split | 80/20 | Standard split for ML projects |
| Random State | 42 | Ensures reproducibility |

---

## 7. Reproducibility

To reproduce the preprocessing:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run data preparation
python prepare_data.py

# 3. Train model
python train_model.py

# 4. Launch dashboard
streamlit run app.py
```

---

## 8. Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | Latest | Data manipulation |
| numpy | Latest | Numerical operations |
| scikit-learn | Latest | ML algorithms & preprocessing |
| matplotlib | Latest | Visualization |
| seaborn | Latest | Statistical visualization |
| joblib | Latest | Model serialization |
| streamlit | Latest | Web dashboard |

---

*Documentation prepared for ABC Technologies ML Salary Prediction Project*
