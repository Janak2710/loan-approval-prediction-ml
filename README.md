# Loan Approval Prediction

A machine learning project that predicts whether a loan application will be approved, based on the applicant's income, credit score, debt-to-income ratio and other details. It covers data cleaning, exploratory data analysis, preprocessing, feature engineering and a comparison of three classification models.

> **Disclaimer:** This project and its dataset are used for educational purposes. Do not use the predictions for actual lending decisions.

## Dataset

`loan_approval_data.csv` has 1,000 applications and 20 columns. In the original file, before any preprocessing, every column has 50 missing values.

| Group | Columns |
|---|---|
| Identifier | `Applicant_ID` |
| Applicant | `Age`, `Gender`, `Marital_Status`, `Dependents`, `Education_Level` |
| Employment and income | `Employment_Status`, `Employer_Category`, `Applicant_Income`, `Coapplicant_Income` |
| Financial profile | `Credit_Score`, `Existing_Loans`, `DTI_Ratio`, `Savings`, `Collateral_Value` |
| Loan | `Loan_Amount`, `Loan_Term`, `Loan_Purpose`, `Property_Area` |
| Target | `Loan_Approved` (Yes / No) |

## Workflow

1. **Missing values:** mean imputation for numerical columns, most frequent value for categorical columns.
2. **Exploratory data analysis:** class balance, gender and education counts, income distributions, box plots, credit score and income by approval status, and a correlation heatmap.
3. **Encoding:** label encoding for `Education_Level` and `Loan_Approved`, one-hot encoding for the other categorical columns. `Applicant_ID` is dropped.
4. **Split and scaling:** 80/20 train-test split (`random_state=42`) and `StandardScaler`.
5. **Modelling:** Logistic Regression, K-Nearest Neighbors (k=5) and Gaussian Naive Bayes.
6. **Feature engineering:** `DTI_Ratio` and `Credit_Score` are replaced by their squares, and the models are trained again.

## Results

Scores on the test set of 200 applications. `Yes` (loan approved) is the positive class for precision, recall and F1.

### Before feature engineering

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.865 | 0.783 | 0.770 | 0.777 |
| K-Nearest Neighbors | 0.760 | 0.627 | 0.525 | 0.571 |
| Naive Bayes | 0.865 | **0.804** | 0.738 | 0.769 |

### After feature engineering

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | **0.875** | **0.790** | **0.803** | **0.797** |
| K-Nearest Neighbors | 0.755 | 0.620 | 0.508 | 0.559 |
| Naive Bayes | 0.865 | 0.783 | 0.770 | 0.777 |

### Confusion matrices (after feature engineering)

Rows are actual outcomes and columns are predictions. The test set has 61 approved and 139 not approved applications.

**Logistic Regression**

| | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 126 | 13 |
| **Actual Yes** | 12 | 49 |

**K-Nearest Neighbors**

| | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 120 | 19 |
| **Actual Yes** | 30 | 31 |

**Naive Bayes**

| | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 126 | 13 |
| **Actual Yes** | 14 | 47 |

Precision measures how many applications predicted as approved were actually approved, while recall measures how many actually approved applications were correctly identified by the model. Precision is an important metric here. Naive Bayes had the best precision on the original features. After feature engineering, Logistic Regression scored highest on all four metrics.

## Key Insights

- The classes are imbalanced: most applications are not approved.
- `Credit_Score` has the strongest positive correlation with approval (about 0.45).
- `DTI_Ratio` has the strongest negative correlation with approval (about -0.44).
- The other features have only weak linear correlation with approval.

## Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Getting Started

The script needs **pandas 3.0 or later**, because it selects text columns using the `str` data type.

```bash
git clone https://github.com/Janak2710/loan-approval-prediction-ml.git
cd loan-approval-prediction-ml
pip install -r requirements.txt
python problem_1.py
```

Charts open one at a time. Close each window to continue.

## Project Structure

```
├── problem_1.py              # Analysis, preprocessing and models
├── loan_approval_data.csv    # Dataset
├── requirements.txt          # Python dependencies
├── .gitignore                # Files Git should not track
└── README.md
```

## Limitations and Future Improvements

- Drop rows where `Loan_Approved` is missing. They are currently filled with the most frequent value (`No`).
- Split the data before imputing and encoding, to avoid data leakage.
- Use cross-validation, since results from a single 200-row test set can change with the split.
- Tune hyperparameters (for example, k in KNN) and try tree-based models.
