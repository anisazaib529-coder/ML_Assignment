
# Step 1: Import libraries
import pandas as pd
from sklearn.datasets import load_breast_cancer

# Step 2: Load dataset
dataset = load_breast_cancer(as_frame=True)

# Step 3: Convert dataset into DataFrame
df = dataset.frame

# Step 4: Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Step 5: Display dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

# Step 6: Display target classes
print("\nTarget Classes:")
print(dataset.target_names)

# Step 7: Save dataset as CSV
df.to_csv("data.csv", index=False)

print("\nDataset saved successfully!")
