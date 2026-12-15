# Machine Learning Assignment

## 1. Project Overview
This project demonstrates a complete Machine Learning workflow using the Breast Cancer Wisconsin dataset from Scikit-learn.

## 2. Dataset
- Dataset: Breast Cancer Wisconsin
- Total records: 569
- Features: 30
- Target column: target
- Class 0: Malignant
- Class 1: Benign

## 3. Data Preprocessing
- Checked missing values.
- Checked duplicate records.
- Examined data types.
- Checked class distribution.
- Applied StandardScaler for feature scaling.
- Used SMOTE to address class imbalance during model training.

## 4. Data Visualization
Created the following visualizations:
- Target class distribution (Count Plot)
- Mean radius distribution (Histogram)
- Mean radius by target class (Box Plot)
- Feature correlation (Heatmap)

## 5. Train-Test Split
- Training data: 80% (455 records)
- Testing data: 20% (114 records)
- Used stratified splitting to maintain class proportions.

## 6. Models
Trained and evaluated:
1. Logistic Regression
2. Decision Tree Classifier

## 7. Model Evaluation

### Logistic Regression
- Accuracy: 96.49%
- Precision: 98.57%
- Recall: 95.83%
- F1-Score: 97.18%

Confusion Matrix:
```text
[[41, 1],
 [ 3, 69]]
```

### Decision Tree
- Accuracy: 93.86%
- Precision: 95.77%
- Recall: 94.44%
- F1-Score: 95.10%

Confusion Matrix:
```text
[[39, 3],
 [ 4, 68]]
```

## 8. Prediction
The Logistic Regression model was used to predict a sample from the test dataset.

- Predicted class: 0
- Predicted category: Malignant
- Actual class: 0
- Result: Correct prediction for this sample.

## 9. Conclusion
Logistic Regression achieved better evaluation scores than Decision Tree in this experiment.

This project demonstrates the main steps of a Machine Learning workflow, from fetching and preprocessing data to training, evaluation, and prediction.

**Note:** This project is for educational purposes only and is not intended for medical diagnosis.