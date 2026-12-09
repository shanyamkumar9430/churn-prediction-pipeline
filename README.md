# Churn Prediction Pipeline

Predict whether a telecom customer will leave (**churn**) or stay, using a scikit-learn `Pipeline` that handles numbers and categories properly — and compare two models side by side.

## What it does

- Generates a synthetic dataset of 1,000 customers (fixed random seed, so results are repeatable)
- Builds a `ColumnTransformer`: `StandardScaler` for numbers, `OneHotEncoder` for categories
- Trains and compares **Logistic Regression** vs **Random Forest**
- Prints accuracy, precision, and recall for each model
- Predicts churn for a single customer from the command line

> The data is synthetic, made to follow the same pattern as the well-known Telco churn problem (short tenure + month-to-month contract + high charges = more likely to churn). It is a pipeline demo, not a model trained on real customers.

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
Model                Accuracy   Precision  Recall
LogisticRegression   0.81       0.80       0.74
RandomForest         0.77       0.77       0.68
Prediction: CHURN (likely to leave)
```

> Exact numbers were verified with scikit-learn 1.10.0 and may vary slightly with your version. Here Logistic Regression is slightly ahead of Random Forest — on synthetic data the ranking can go either way, which is exactly why comparing models matters.

## How to run the tests

```bash
python -m unittest test_churn.py -v
```

## What I learned

- A `Pipeline` + `ColumnTransformer` keeps preprocessing and the model together, so the same steps run in training and in prediction — no train/test mismatch.
- Accuracy alone is not enough: **precision** (of the predicted churners, how many really churned?) and **recall** (of the real churners, how many did we catch?) matter more for a business problem.
- Random Forest often beats Logistic Regression on mixed data, but not always — here Logistic Regression was slightly ahead, which is why you compare models instead of assuming one is best.
