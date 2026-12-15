
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data.csv")

# Set visualization style
sns.set_style("whitegrid")

# 1. Target Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="target")

plt.title("Target Class Distribution")
plt.xlabel("Target (0 = Malignant, 1 = Benign)")
plt.ylabel("Count")
plt.show()


# 2. Histogram
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="mean radius", kde=True)

plt.title("Distribution of Mean Radius")
plt.xlabel("Mean Radius")
plt.ylabel("Frequency")
plt.show()


# 3. Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="target", y="mean radius")

plt.title("Mean Radius by Target Class")
plt.xlabel("Target (0 = Malignant, 1 = Benign)")
plt.ylabel("Mean Radius")
plt.show()


# 4. Correlation Heatmap
plt.figure(figsize=(16, 12))

correlation = df.corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False
)

plt.title("Feature Correlation Heatmap")
plt.show()
