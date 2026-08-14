# Data Preparation Script
# Adds age and gender attributes to the original dataset

import pandas as pd
import numpy as np

# Set fixed seed so synthetic numbers stay identical across runs
np.random.seed(42)

# Read raw dataset
df = pd.read_csv("job_salary_prediction_dataset.csv")
print(f"Original dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# Generate age based on experience (starting age ~22 to 28)
base_age = np.random.randint(22, 29, size=len(df))
df["age"] = df["experience_years"] + base_age
df["age"] = df["age"].clip(22, 60)

# Assign gender randomly with balanced probability
df["gender"] = np.random.choice(["Male", "Female"], size=len(df), p=[0.52, 0.48])

# Save output dataset
df.to_csv("salary_data_enriched.csv", index=False)
print("Saved enriched dataset to salary_data_enriched.csv!")
