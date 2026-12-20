from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_dataset,
    create_chronological_splits,
)
from scripts.compare_xauusd_catboost_gvz import (
    add_gvz_features,
    GVZ_FEATURES,
)


def train_model(train, features, target, iterations):
    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=iterations,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    model.fit(train[features], train[target], verbose=False)
    return model


def evaluate_model(model, test, features, target):
    probabilities = model.predict_proba(test[features])[:, 1]

    print("ROC-AUC:", round(
        roc_auc_score(test[target], probabilities), 4
    ))
    print("Brier score:", round(
        brier_score_loss(test[target], probabilities), 4
    ))

    for fraction in (0.10, 0.20):
        count = max(1, int(len(test) * fraction))
        indices = probabilities.argsort()[::-1][:count]
        selected_pnl = test["short_pnl"].iloc[indices]

        print(f"\nTop {fraction:.0%} predictions")
        print("Selected trades:", len(selected_pnl))
        print("Profitable rate:", round(
            (selected_pnl > 0).mean(), 4
        ))
        print("Average P&L:", round(selected_pnl.mean(), 4))
        print("Total P&L:", round(selected_pnl.sum(), 4))


def main():
    print("Loading original dataset...")
    data = load_dataset()

    print("Adding historical GVZ features...")
    data = add_gvz_features(data)

    train, validation, test = create_chronological_splits(data)

    # Validation was used to select iteration counts.
    # Both training and validation are now available for final fitting.
    development = (
        __import__("pandas")
        .concat([train, validation])
        .sort_values("signal_time")
        .reset_index(drop=True)
    )

    target = TARGET_COLUMNS["short"]

    print("\nDevelopment observations:", len(development))
    print("Untouched test observations:", len(test))
    print("Test period:", test["signal_time"].min(), "to",
          test["signal_time"].max())

    print("\nTraining baseline model...")
    baseline = train_model(
        development,
        FEATURE_COLUMNS,
        target,
        iterations=148,
    )

    print("\nBASELINE TEST RESULTS")
    print("-" * 40)
    evaluate_model(baseline, test, FEATURE_COLUMNS, target)

    print("\nTraining GVZ model...")
    gvz_model = train_model(
        development,
        FEATURE_COLUMNS + GVZ_FEATURES,
        target,
        iterations=125,
    )

    print("\nGVZ TEST RESULTS")
    print("-" * 40)
    evaluate_model(
        gvz_model,
        test,
        FEATURE_COLUMNS + GVZ_FEATURES,
        target,
    )

    print("\nFINAL TEST COMPARISON COMPLETED.")
    print("The test partition was not used for training or tuning.")
    print("No model artifacts were overwritten.")


if __name__ == "__main__":
    main()
