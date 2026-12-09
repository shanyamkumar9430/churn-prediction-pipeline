# Churn Prediction Pipeline

Predict whether a telecom customer will leave (**churn**) or stay, using a scikit-learn `Pipeline` that handles numbers and categories properly — and compare two models side by side.

## What it does

- Loads the **real Telco Customer Churn dataset** (7,043 customers, IBM public data — file: `data/telco_churn.csv`). 11 rows with a blank `TotalCharges` are dropped, leaving 7,032 rows, of which 1,869 customers churned (26.5%).
- If the CSV is missing, it falls back to a synthetic dataset of 1,000 customers (fixed random seed, so results are repeatable) — the same code works for both.
- Builds a `ColumnTransformer`: `StandardScaler` for numbers, `OneHotEncoder` for categories
- Trains and compares **Logistic Regression** vs **Random Forest**
- Prints accuracy, precision, and recall for each model
- Predicts churn for a single customer from the command line

## Results (real Telco data, verified)

```text
Dataset: real Telco data
Model                Accuracy   Precision  Recall
LogisticRegression   0.78       0.62       0.48
RandomForest         0.76       0.55       0.47
```

> Verified with scikit-learn 1.10.0. On the real data the accuracy is lower than on the old synthetic data (0.81) — real data is messier, which is normal. Recall is the weak point: the models only catch about half of the customers who actually leave.

## How to install

```bash
git clone https://github.com/shanyamkumar9430/churn-prediction-pipeline
cd churn-prediction-pipeline
pip install -r requirements.txt
```

## How to run

```bash
python main.py compare
python main.py predict --tenure 6 --monthly-charges 85 --contract month-to-month --internet-service "fiber optic"
```

Example output:

```
Dataset: real Telco data
Model                Accuracy   Precision  Recall
LogisticRegression   0.78       0.62       0.48
RandomForest         0.76       0.55       0.47
Prediction: CHURN (likely to leave)
```

> These are the real Telco data results (see "Results" above). Exact numbers may vary slightly with your scikit-learn version. Here Logistic Regression is slightly ahead of Random Forest — on real data the ranking can go either way, which is exactly why comparing models matters.

## Dataset

`data/telco_churn.csv` — the Telco Customer Churn dataset (IBM, public data, mirrored on GitHub). 7,043 rows, 21 columns. Only 5 features are used here: tenure, monthly charges, total charges, contract type, and internet service. The full file has more columns (payment method, online security, etc.) — adding them is a good next step.

## How to run the tests

```bash
python -m unittest test_churn.py -v
```

## What I learned

- A `Pipeline` + `ColumnTransformer` keeps preprocessing and the model together, so the same steps run in training and in prediction — no train/test mismatch.
- Accuracy alone is not enough: **precision** (of the predicted churners, how many really churned?) and **recall** (of the real churners, how many did we catch?) matter more for a business problem.
- Random Forest often beats Logistic Regression on mixed data, but not always — here Logistic Regression was slightly ahead, which is why you compare models instead of assuming one is best.
