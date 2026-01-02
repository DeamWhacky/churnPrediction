# 📉 Customer Churn Prediction using Random Forest

## Overview

This project builds a **machine learning model to predict customer churn** using historical customer data.  
The objective is to identify customers who are likely to leave the service so that proactive retention strategies can be applied.

The current implementation focuses on a **Random Forest classifier**, with proper data preprocessing, feature engineering, model training, evaluation, and interpretation.

---

## Project Structure

```
.
├── ChurnModel.ipynb        # Main notebook (data prep + Random Forest model)
├── bazatelecomm.csv        # Dataset (customer-level data)
└── README.md               # Project documentation
```

---

## Dataset Description

Each row in the dataset represents a **single customer**.

Key columns include:

- **CHURN** – Target variable (1 = churned, 0 = not churned)
- **ARPU** – Average Revenue Per User
- **Suspended_subscribers** – Number of times the customer was suspended
- **Tenure / subscription-related features**
- **Billing and usage-related features**

Identifier and non-informative columns (such as IDs or ZIP codes) are removed prior to modeling.

---

## Workflow Summary

The notebook follows a standard and reproducible machine learning pipeline.

### 1. Data Loading
- Load the dataset from CSV using Pandas.
- Inspect structure and basic statistics.

### 2. Exploratory Data Analysis (EDA)
- Analyze churn behavior using cross-tabulations.
- Study how churn probability varies with features such as customer suspensions.
- Identify useful and potentially noisy features.

### 3. Preprocessing
- Handle missing values (e.g. treating missing suspension counts as zero).
- Ensure all features are model-compatible.
- Drop irrelevant or leakage-prone columns.

### 4. Feature Engineering
- Create new features to improve model learning, such as:
  - **`high_value`**: binary indicator derived from ARPU (above/below median).
- Convert raw variables into more meaningful signals for the model.

### 5. Train–Validation Split
- Split the dataset into training and validation sets.
- Ensures the model is evaluated on unseen data and reduces overfitting risk.

### 6. Model Training (Random Forest)
- Train a **RandomForestClassifier** with multiple decision trees.
- The model learns non-linear relationships between customer features and churn.

### 7. Model Evaluation
- Evaluate performance using:
  - Confusion Matrix
  - Precision, Recall, and F1-score
- Interpret errors from a business perspective (missed churners vs false alarms).

### 8. Feature Importance & Interpretation
- Analyze feature importance from the Random Forest model.
- Use **permutation importance** to validate which features truly influence predictions.
- Cross-check model insights with EDA findings.

---

## Key Insights

- Customer suspension history is a strong indicator of churn risk.
- Revenue-related features (e.g. ARPU) help distinguish high-risk vs low-risk customers.
- Random Forest provides both solid predictive performance and interpretability.

---

## Branching Strategy

- **main**: Stable, finalized Random Forest pipeline.
- **rf-model**: Random Forest–specific experimentation branch.
- Future work will include a separate **xgboost** branch for model comparison.

---

## Future Improvements

- Implement and compare **XGBoost** with Random Forest.
- Perform hyperparameter tuning.
- Address potential class imbalance.
- Add model explainability using SHAP.
- Deploy the model as an API or dashboard.

---

## Requirements

- Python 3.x
- pandas
- numpy
- scikit-learn
- matplotlib

---

## How to Run

1. Clone the repository
2. Install required dependencies
3. Open `churnModel.ipynb`
4. Run all cells from top to bottom

---

## Notes

This project emphasizes:
- Clean preprocessing
- Reproducible experiments
- Interpretable machine learning
- Good Git practices (branching and merging)
