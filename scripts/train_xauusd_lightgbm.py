
import joblib
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    MODEL_DIR,
    load_dataset,
    create_chronological_splits,
)


MODEL_PATH = MODEL_DIR / "xauusd_short_lightgbm_4r.joblib"


def main():
    print("STEP 1: Loading dataset...")
    data = load_dataset()

    print("STEP 2: Creating chronological partitions...")
    train, validation, _ = create_chronological_splits(data)

    target = TARGET_COLUMNS["short"]

    X_train = train[FEATURE_COLUMNS]
    y_train = train[target]

    X_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[target]

    print("Training observations:", len(X_train))
    print("Validation observations:", len(X_validation))
    print("Training profitable rate:", round(y_train.mean(), 4))
    print("Validation profitable rate:", round(y_validation.mean(), 4))

    print("\nSTEP 3: Training LightGBM...")

    model = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        verbosity=-1,
        n_jobs=-1,
        random_state=42,
    )

    model.fit(X_train, y_train)

    print("\nSTEP 4: Evaluating on validation data...")

    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]

    print("\nLIGHTGBM SHORT MODEL")
    print("-" * 45)

    print("Balanced accuracy:", round(
        balanced_accuracy_score(y_validation, predictions), 4
    ))
    print("Precision:", round(
        precision_score(y_validation, predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_validation, predictions, zero_division=0), 4
    ))
    print("ROC-AUC:", round(
        roc_auc_score(y_validation, probabilities), 4
    ))
    print("Brier score:", round(
        brier_score_loss(y_validation, probabilities), 4
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_validation, predictions))

    print("\nSHORT TRADE RANKING")

    validation_pnl = validation["short_pnl"]
    ranked_indices = probabilities.argsort()[::-1]

    for fraction in (0.10, 0.20):
        selected_count = max(1, int(len(validation) * fraction))
        selected_indices = ranked_indices[:selected_count]
        selected_pnl = validation_pnl.iloc[selected_indices]

        print(f"\nTop {fraction:.0%} predictions")
        print("Selected trades:", len(selected_pnl))
        print("Profitable rate:", round(
            (selected_pnl > 0).mean(), 4
        ))
        print("Average P&L:", round(selected_pnl.mean(), 4))
        print("Total P&L:", round(selected_pnl.sum(), 4))

    print("\nSTEP 5: Saving LightGBM model...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "features": FEATURE_COLUMNS,
            "target": target,
            "model_name": "LightGBM",
        },
        MODEL_PATH,
    )

    print("Saved:", MODEL_PATH)
    print("\nLIGHTGBM EXPERIMENT COMPLETED.")
    print("The test partition was not used.")


if __name__ == "__main__":
    main()
