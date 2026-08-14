# ABC Technologies - Salary Prediction Model Training Script
# Parts A, B, C, D Implementation

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

sns.set_theme(style="whitegrid")

print("=========================================================")
print("   ABC TECHNOLOGIES - ML SALARY PREDICTION SYSTEM")
print("=========================================================")

# --- PART A: Data Understanding ---
# Load dataset and verify shape, columns, data types and missing values
csv_file = "salary_data_enriched.csv"
if not os.path.exists(csv_file):
    import prepare_data

df = pd.read_csv(csv_file)
print(f"\n[Part A] Loaded dataset with {df.shape[0]:,} records and {df.shape[1]} columns.")
print(f"Total missing values: {df.isnull().sum().sum()}")
print("\nFirst 5 records:")
print(df.head())

# --- PART B: Exploratory Data Analysis ---
# Generate and save chart visual figures to plots/ folder
os.makedirs("plots", exist_ok=True)

# 1. Salary Distribution Chart
plt.figure(figsize=(8, 4))
sns.histplot(df["salary"], kde=True, color="skyblue")
plt.title("Salary Distribution")
plt.tight_layout()
plt.savefig("plots/1_salary_distribution.png")
plt.close()

# 2. Experience vs Salary Chart
plt.figure(figsize=(8, 4))
sns.scatterplot(data=df.sample(2000, random_state=42), x="experience_years", y="salary", alpha=0.5)
plt.title("Experience vs Salary")
plt.tight_layout()
plt.savefig("plots/2_exp_vs_salary.png")
plt.close()

print("\n[Part B] Saved EDA plots to 'plots/' directory.")

# --- PART C: Preprocessing ---
# Encode text categories into numbers so ML models can calculate math
categorical_cols = df.select_dtypes(include=["object"]).columns
encoders = {}
df_encoded = df.copy()

for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    encoders[col] = le

# Save fitted LabelEncoders for Streamlit app
joblib.dump(encoders, "encoders.pkl")
print("[Part C] Saved categorical encoders to 'encoders.pkl'.")

# Separate inputs (X) from target salary (y)
X = df_encoded.drop(columns=["salary"])
y = df_encoded["salary"]

# Sample 50,000 rows for fast training during demo presentation
if len(df_encoded) > 50000:
    df_sample = df_encoded.sample(n=50000, random_state=42)
    X = df_sample.drop(columns=["salary"])
    y = df_sample["salary"]

# 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
print(f"Training split: {X_train.shape[0]:,} rows | Testing split: {X_test.shape[0]:,} rows")

# --- PART D: Model Training & Evaluation ---
# Train and compare Linear Regression, Decision Tree, and Random Forest
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)
}

results = []
best_r2 = -float("inf")
best_model_name = None
best_model_obj = None

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    results.append({
        "Model": name,
        "R^2 Score": f"{r2:.4f}",
        "MAE": f"{mae:,.2f}",
        "MSE": f"{mse:,.2f}"
    })
    
    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_model_obj = model

# Print comparison table
results_df = pd.DataFrame(results)
print("\n--- Model Performance Comparison ---")
print(results_df.to_string(index=False))

# Save winner model
joblib.dump(best_model_obj, "best_model.pkl")
print(f"\n[SUCCESS] Winner model '{best_model_name}' (R^2 = {best_r2:.4f}) saved to 'best_model.pkl'!")
