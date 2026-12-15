
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# 1. Load dataset
df = pd.read_csv("data.csv")

# 2. Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Create SMOTE + Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(max_iter=2000))
])

# 5. Train model
model.fit(X_train, y_train)

# 6. Select one test sample
sample = X_test.iloc[[0]]

# 7. Make prediction
prediction = model.predict(sample)

# 8. Display result
print("Predicted Class:", prediction[0])

if prediction[0] == 0:
    print("Predicted Category: Malignant")
else:
    print("Predicted Category: Benign")

print("\nActual Class:", y_test.iloc[0])
