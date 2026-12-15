
import pandas as pd

# Step 1: Load dataset
df = pd.read_csv("data.csv")

# Step 2: Display dataset shape
print("Dataset Shape:")
print(df.shape)

# Step 3: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Check total missing values
print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Step 5: Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Step 6: Check data types
print("\nData Types:")
print(df.dtypes)

# Step 7: Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Step 8: Check target distribution
print("\nTarget Distribution:")
print(df["target"].value_counts())

# Step 9: Check target percentages
print("\nTarget Percentages:")
print(df["target"].value_counts(normalize=True) * 100)
