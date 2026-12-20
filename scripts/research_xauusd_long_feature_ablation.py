
import joblib
from catboost import CatBoostClassifier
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

MODEL_PATH = MODEL_DIR / "xauusd_long_catboost_no_body_4r.joblib"


def main():
    print("STEP 1: Loading dataset...")
    data = load_dataset()

    print("STEP 2: Creating chronological partitions...")
    train, validation, _ = create_chronological_splits(data)

    target = TARGET_COLUMNS["long"]

    ABLATION_FEATURES = [
        feature
        for feature in FEATURE_COLUMNS
        if feature != "candle_body_atr"
    ]

    X_train = train[ABLATION_FEATURES]
    y_train = train[target]

    X_validation = validation[ABLATION_FEATURES]
    y_validation = validation[target]

    print("Features:", ABLATION_FEATURES)
    print("Number of features:", len(ABLATION_FEATURES))

    print("Training observations:", len(X_train))
    print("Validation observations:", len(X_validation))
    print("Training profitable rate:", round(y_train.mean(), 4))
    print("Validation profitable rate:", round(y_validation.mean(), 4))

    print("\nSTEP 3: Training CatBoost...")

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=500,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=60,
        verbose=False,
    )

    print("Best iteration:", model.get_best_iteration())

    print("\nSTEP 4: Evaluating on validation data...")

    predictions = model.predict(X_validation).ravel()
    probabilities = model.predict_proba(X_validation)[:, 1]

    print("\nCATBOOST SHORT MODEL")
    print("-" * 45)

    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(y_validation, predictions), 4),
    )
    print(
        "Precision:",
        round(precision_score(y_validation, predictions, zero_division=0), 4),
    )
    print(
        "Recall:",
        round(recall_score(y_validation, predictions, zero_division=0), 4),
    )
    print(
        "ROC-AUC:",
        round(roc_auc_score(y_validation, probabilities), 4),
    )
    print(
        "Brier score:",
        round(brier_score_loss(y_validation, probabilities), 4),
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_validation, predictions))

    print("\nSHORT TRADE RANKING")

    validation_pnl = validation["long_pnl"]
    ranked_indices = probabilities.argsort()[::-1]

    for fraction in (0.10, 0.20):
        selected_count = max(1, int(len(validation) * fraction))
        selected_indices = ranked_indices[:selected_count]
        selected_pnl = validation_pnl.iloc[selected_indices]

        print(f"\nTop {fraction:.0%} predictions")
        print("Selected trades:", len(selected_pnl))
        print("Profitable rate:", round((selected_pnl > 0).mean(), 4))
        print("Average P&L:", round(selected_pnl.mean(), 4))
        print("Total P&L:", round(selected_pnl.sum(), 4))

    print("\nSTEP 5: Saving CatBoost model...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "features": ABLATION_FEATURES,
            "target": target,
            "model_name": "CatBoost",
        },
        MODEL_PATH,
    )

    print("Saved:", MODEL_PATH)
    print("\nCATBOOST EXPERIMENT COMPLETED.")
    print("The test partition was not used.")


if __name__ == "__main__":
    main()
