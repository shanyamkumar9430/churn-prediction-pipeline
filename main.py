"""Churn Prediction CLI.

Usage:
    python main.py compare
    python main.py predict --tenure 6 --monthly-charges 85 --contract month-to-month --internet-service "fiber optic"
"""

import argparse

from churn import compare_models, predict_churn


def main():
    parser = argparse.ArgumentParser(description="Churn prediction pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("compare", help="Compare Logistic Regression vs Random Forest")

    predict_parser = sub.add_parser("predict", help="Predict one customer")
    predict_parser.add_argument("--tenure", type=int, required=True)
    predict_parser.add_argument("--monthly-charges", type=float, required=True)
    predict_parser.add_argument("--contract", required=True,
                                choices=["month-to-month", "one year", "two year"])
    predict_parser.add_argument("--internet-service", required=True,
                                choices=["DSL", "fiber optic", "no internet"])

    args = parser.parse_args()
    results, models, _x_test, _y_test, source = compare_models()

    print(f"Dataset: {source}")
    print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10}")
    for name, metrics in results.items():
        print(
            f"{name:<20} {metrics['accuracy']:<10.2f} "
            f"{metrics['precision']:<10.2f} {metrics['recall']:<10.2f}"
        )

    if args.command == "predict":
        # Use the Random Forest model for single predictions.
        customer = {
            "tenure": args.tenure,
            "monthly_charges": args.monthly_charges,
            "total_charges": round(args.tenure * args.monthly_charges, 2),
            "contract": args.contract,
            "internet_service": args.internet_service,
        }
        result = predict_churn(models["RandomForest"], customer)
        print(f"Prediction: {'CHURN (likely to leave)' if result == 1 else 'STAY'}")


if __name__ == "__main__":
    main()
