
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    MODEL_DIR,
    load_dataset,
    create_chronological_splits,
)

MODEL_PATH = MODEL_DIR / "xauusd_long_catboost_4r.joblib"


def main():
    print("STEP 1: Loading validation data...")
    data = load_dataset()
    _, validation, _ = create_chronological_splits(data)

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    features = artifact["features"]
    target = artifact["target"]

    if target != TARGET_COLUMNS["long"]:
        raise ValueError("The saved model is not a LONG model.")

    X_validation = validation[features]
    y_validation = validation[target]
    pnl = validation["long_pnl"]

    probabilities = model.predict_proba(X_validation)[:, 1]

    print("\nSTEP 2: Overall probability diagnostics")
    print("Minimum:", round(probabilities.min(), 4))
    print("Maximum:", round(probabilities.max(), 4))
    print("Mean:", round(probabilities.mean(), 4))
    print("Median:", round(np.median(probabilities), 4))
    print("Standard deviation:", round(probabilities.std(), 4))
    print("Validation profitable rate:", round(y_validation.mean(), 4))
    print("ROC-AUC:", round(roc_auc_score(y_validation, probabilities), 4))
    print("Brier score:", round(brier_score_loss(y_validation, probabilities), 4))

    print("\nSTEP 3: Probability percentiles")
    for percentile in (10, 25, 50, 75, 90, 95, 99):
        print(
            f"P{percentile}:",
            round(np.percentile(probabilities, percentile), 4),
        )

    print("\nSTEP 4: Ranked prediction groups")
    results = pd.DataFrame({
        "probability": probabilities,
        "actual": y_validation.to_numpy(),
        "pnl": pnl.to_numpy(),
    }).sort_values("probability", ascending=False)

    for fraction in (0.05, 0.10, 0.20, 0.30, 0.50):
        count = max(1, int(len(results) * fraction))
        group = results.head(count)

        print(f"\nTop {fraction:.0%}")
        print("Observations:", len(group))
        print("Mean predicted probability:", round(group["probability"].mean(), 4))
        print("Actual profitable rate:", round(group["actual"].mean(), 4))
        print("Average P&L:", round(group["pnl"].mean(), 4))
        print("Total P&L:", round(group["pnl"].sum(), 4))

    print("\nSTEP 5: Probability threshold diagnostics")
    for threshold in (0.30, 0.35, 0.40, 0.45, 0.50):
        selected = results[results["probability"] >= threshold]

        if selected.empty:
            print(f"Threshold {threshold:.2f}: no predictions")
            continue

        print(
            f"Threshold {threshold:.2f}:",
            "trades =", len(selected),
            "profitable rate =", round(selected["actual"].mean(), 4),
            "average P&L =", round(selected["pnl"].mean(), 4),
            "total P&L =", round(selected["pnl"].sum(), 4),
        )

    print("\nLONG probability diagnostics completed.")
    print("The model was not retrained.")
    print("The test partition was not used.")


if __name__ == "__main__":
    main()
