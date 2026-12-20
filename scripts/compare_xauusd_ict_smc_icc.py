
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_dataset,
    create_chronological_splits,
)
from scripts.compare_xauusd_catboost_ict_smc import (
    ICT_SMC_FEATURES,
    add_ict_smc_features,
)
from scripts.research_xauusd_icc_features import (
    ICC_FEATURES,
    add_icc_features,
)


ITERATIONS = 148

MODEL_CONFIGURATIONS = {
    "A: BASELINE": [],
    "B: ICT/SMC": ICT_SMC_FEATURES,
    "C: ICC": ICC_FEATURES,
    "D: ICT/SMC + ICC": ICT_SMC_FEATURES + ICC_FEATURES,
}


def train_and_evaluate(train, validation, features, target):
    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=ITERATIONS,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    model.fit(
        train[features],
        train[target],
        verbose=False,
    )

    probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    results = {
        "roc_auc": roc_auc_score(
            validation[target], probabilities
        ),
        "brier": brier_score_loss(
            validation[target], probabilities
        ),
    }

    for fraction in (0.10, 0.20):
        count = max(1, int(len(validation) * fraction))
        indices = probabilities.argsort()[::-1][:count]
        pnl = validation["short_pnl"].iloc[indices]

        results[f"top_{int(fraction * 100)}_win_rate"] = (
            (pnl > 0).mean()
        )
        results[f"top_{int(fraction * 100)}_avg_pnl"] = (
            pnl.mean()
        )
        results[f"top_{int(fraction * 100)}_total_pnl"] = (
            pnl.sum()
        )

    return results


def main():
    print("Loading original dataset...")
    data = load_dataset()

    print("Building ICT/SMC features...")
    data = add_ict_smc_features(data)

    print("Building ICC features...")
    data = add_icc_features(data)

    # Every model must use identical observations.
    required_features = ICT_SMC_FEATURES + ICC_FEATURES

    data = data.dropna(
        subset=required_features
    ).copy()

    data = data.sort_values(
        "signal_time"
    ).reset_index(drop=True)

    print("\nCOMMON DATASET")
    print("-" * 50)
    print("Observations:", len(data))

    train, validation, _ = create_chronological_splits(data)
    target = TARGET_COLUMNS["short"]

    print("Training observations:", len(train))
    print("Validation observations:", len(validation))

    all_results = {}

    for name, additional_features in MODEL_CONFIGURATIONS.items():
        features = FEATURE_COLUMNS + additional_features

        print(f"\n{name}")
        print("-" * 50)

        results = train_and_evaluate(
            train,
            validation,
            features,
            target,
        )

        all_results[name] = results

        for metric, value in results.items():
            print(f"{metric}: {value:.4f}")

    print("\nFINAL COMPARISON")
    print("=" * 70)

    for name, results in all_results.items():
        print(
            f"{name:25} "
            f"AUC={results['roc_auc']:.4f} "
            f"Brier={results['brier']:.4f} "
            f"Top20 P&L={results['top_20_total_pnl']:.2f}"
        )

    print("\nEXPERIMENT COMPLETED.")
    print("All models used identical observations.")
    print("All models used exactly 148 iterations.")
    print("The test partition was not used.")
    print("No original model artifacts were overwritten.")


if __name__ == "__main__":
    main()
