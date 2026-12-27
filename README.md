# Telco Customer Churn Prediction

Predicting whether a telecom customer will leave using logistic regression, random forest, and XGBoost, focusing on recall and business-relevant evaluation.

---

## Problem & Why It Matters

Customer churn is one of the most expensive problems in telecom. Acquiring a new customer costs significantly more than retaining an existing one. Identifying customers' likelihood of leaving before they do gives a business the window to intervene with retention offers.

This project builds a binary classification pipeline to predict churn (Yes/No) from customer account data, and evaluates models using metrics that actually matter for this problem: recall and ROC AUC, not just accuracy.

---

## Dataset

**Source:** [IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- 7,043 customers, 21 features
- Target: `Churn` (Yes / No)
- Features include: tenure, contract type, internet service, payment method, monthly charges, and add-on services

**Class imbalance:** 73.5% No Churn / 26.5% Churn - makes accuracy a misleading metric on its own.

![Churn Distribution](images/churn_distribution.png)

---

## Repo Structure

```
telco-churn-ml/
├── data/
│   ├── raw/                  # Original dataset
│   └── processed/            # Cleaned and encoded dataset
├── notebooks/
│   ├── 01_eda.ipynb          # Exploration, cleaning, preprocessing
│   └── 02_models.ipynb       # Model training, evaluation, error analysis
├── images/                   # Plots for README
├── requirements.txt
└── README.md
```

---

## How to Run

Requires Python 3.11 or newer. On macOS, XGBoost also needs OpenMP: run `brew install libomp` first.

```bash
# Clone the repo
git clone https://github.com/muzammil-73/telco-churn-ml
cd telco-churn-ml

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate    # Mac/Linux
# .venv\Scripts\activate     # Windows (use "python" instead of "python3")

# Install dependencies
pip install -r requirements.txt

# Open the notebooks
jupyter notebook notebooks/
```

Then run the notebooks in order:
1. `notebooks/01_eda.ipynb` - EDA and preprocessing, saves `data/processed/churn_clean.csv`
2. `notebooks/02_models.ipynb` - model training and evaluation

---

## Pipeline Overview

**Notebook 1 - EDA & Preprocessing**
- Inspected data types, missing values, and class distribution
- Fixed `TotalCharges` column (loaded as string, 11 blank entries filled with 0)
- Dropped `customerID` (no predictive value)
- Encoded binary columns (Yes/No → 1/0) including handling of "No phone service" / "No internet service" values
- One-hot encoded multi-category columns: `InternetService`, `Contract`, `PaymentMethod`
- Saved cleaned data to `data/processed/churn_clean.csv`

**Notebook 2 - Modeling**
- 80/20 stratified train/test split
- Trained 3 models: Logistic Regression, Random Forest, XGBoost
- Evaluated with accuracy, precision, recall, F1, and ROC AUC
- Error analysis on false negatives (missed churners)
- Feature importance via logistic regression coefficients
- ROC curve comparison across all models

---

## EDA Findings

Month-to-month contract customers churn at a much higher rate than yearly or two-year contract customers. Fiber optic internet and electronic check payment are also strongly associated with higher churn.

![Churn by Category](images/churn_by_category.png)

---

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7402 | 0.5069 | **0.7888** | 0.6172 | **0.8421** |
| Random Forest | **0.7970** | **0.6583** | 0.4893 | 0.5613 | 0.8263 |
| XGBoost | 0.7587 | 0.5366 | 0.6658 | 0.5943 | 0.8181 |

**Best model: Logistic Regression** - highest recall (0.79) and ROC AUC (0.842).

For a churn problem, recall is the most important metric. Missing a churner that leaves is more costly than sending a retention offer to someone who wasn't about to leave anyway. Logistic Regression with `class_weight='balanced'` catches the most churners despite a simple model.

![Confusion Matrices](images/confusion_matrices.png)

![ROC Curve](images/roc_curve.png)

---

## Error Analysis

Logistic Regression missed 79 churners (false negatives). Comparing their average feature values against all actual churners:

| | Missed Churners | All Churners |
|---|---|---|
| Tenure | 29.03 months | 16.46 months |
| Monthly Charges | $59.15 | $72.77 |
| Total Charges | $2,350.92 | $1,400.72 |

**The model has a blind spot: long-term, lower-spending customers.** These customers have been around longer and pay less per month. The model associates them with loyalty rather than churn risk. A telco would likely not flag these customers as a risk, which makes them particularly valuable to catch.

**On false positives:** The 287 customers flagged as churn risk who hadn't churned yet may not all be wrong predictions. Given that the dataset is a snapshot in time, some of these customers may be genuine future churners detected early by the model. Acting on false positives with retention offers is low cost compared to losing the customer entirely.

---

## Feature Importance

![Feature Importance](images/feature_importance.png)

Key findings from logistic regression coefficients:

**Strongest retention signals (push toward No Churn):**
- Two-year contract - by far the strongest signal
- One-year contract
- Online security and tech support subscriptions

**Strongest churn risk signals (push toward Churn):**
- Electronic check payment method
- Fiber optic internet service
- Paperless billing

Customers on long-term contracts with add-on services are the most loyal. Customers paying by electronic check and using fiber optic internet are the highest risk.

---

## Next Steps

- **Lower the decision threshold** - default is 0.5, lowering to ~0.3 would increase recall further at the cost of more false positives
- **Hyperparameter tuning** - grid search on Random Forest and XGBoost depth, learning rate, and estimators
- **Feature engineering** - create a "number of services" feature, or interaction terms between contract type and tenure
- **SMOTE or oversampling** - alternative to class weighting for handling imbalance
- **Probability calibration** - ensure predicted probabilities are well-calibrated for business decision thresholds

---

## Tech Stack

- Python 3.11
- pandas, numpy
- scikit-learn
- XGBoost
- matplotlib, seaborn

---

## License

The code is released under the [MIT License](LICENSE). The dataset is IBM's Telco Customer Churn sample, linked above.
