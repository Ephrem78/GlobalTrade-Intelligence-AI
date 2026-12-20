
import numpy as np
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
    "BASELINE": FEATURE_COLUMNS,
    "ICC": FEATURE_COLUMNS + ICC_FEATURES,
}


def train_model(train, features, target):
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

    return model


def evaluate_model(
    name,
    model,
    validation,
    test,
    features,
    target,
):
    validation_probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    test_probabilities = model.predict_proba(
        test[features]
    )[:, 1]

    print(f"\n{name}")
    print("=" * 60)

    print("Validation ROC-AUC:", round(
        roc_auc_score(
            validation[target],
            validation_probabilities,
        ),
        4,
    ))

    print("Test ROC-AUC:", round(
        roc_auc_score(
            test[target],
            test_probabilities,
        ),
        4,
    ))

    print("Test Brier score:", round(
        brier_score_loss(
            test[target],
            test_probabilities,
        ),
        4,
    ))

    print("Test observations:", len(test))
    print("Test profitable rate:", round(
        test[target].mean(),
        4,
    ))

    thresholds = {}

    for fraction in (0.10, 0.20):
        threshold = np.quantile(
            validation_probabilities,
            1 - fraction,
        )

        thresholds[fraction] = threshold

        selected = test_probabilities >= threshold
        selected_pnl = test.loc[selected, "short_pnl"]

        print(f"\nValidation-derived top {fraction:.0%} threshold:")
        print("  Probability threshold:", round(threshold, 6))
        print("  Test selected:", len(selected_pnl))
        print("  Test selection rate:", round(
            selected.mean(),
            4,
        ))

        if len(selected_pnl) == 0:
            print("  No test observations selected.")
            continue

        print("  Profitable rate:", round(
            (selected_pnl > 0).mean(),
            4,
        ))
        print("  Average P&L:", round(
            selected_pnl.mean(),
            4,
        ))
        print("  Total P&L:", round(
            selected_pnl.sum(),
            4,
        ))

        print("  Chronological test sections:")

        section_indices = np.array_split(
            np.arange(len(test)),
            3,
        )

        for section_number, indices in enumerate(
            section_indices,
            start=1,
        ):
            section_selected = selected[indices]
            section_pnl = test["short_pnl"].iloc[
                indices[section_selected]
            ]

            print(
                f"    Section {section_number}: "
                f"{len(section_pnl)} selected, "
                f"total P&L={section_pnl.sum():.4f}, "
                f"win rate="
                f"{(section_pnl > 0).mean():.4f}"
                if len(section_pnl) > 0
                else f"    Section {section_number}: no selections"
            )


def main():
    print("Loading original dataset...")
    data = load_dataset()

    print("Building ICT/SMC features...")
    data = add_ict_smc_features(data)

    print("Building ICC features...")
    data = add_icc_features(data)

    # Preserve the exact common observations from the
    # previous four-model comparison.
    data = data.dropna(
        subset=ICT_SMC_FEATURES + ICC_FEATURES
    ).copy()

    data = data.sort_values(
        "signal_time"
    ).reset_index(drop=True)

    print("\nCOMMON DATASET")
    print("-" * 60)
    print("Observations:", len(data))

    train, validation, test = create_chronological_splits(data)

    target = TARGET_COLUMNS["short"]

    print("\nCHRONOLOGICAL PARTITIONS")
    print("-" * 60)

    for name, partition in (
        ("Training", train),
        ("Validation", validation),
        ("Test", test),
    ):
        print(
            f"{name}: {len(partition)} observations | "
            f"{partition['signal_time'].min()} "
            f"to {partition['signal_time'].max()}"
        )

    print("\nThe test partition will not be used for training.")
    print("Validation establishes the probability thresholds.")

    for name, features in MODEL_CONFIGURATIONS.items():
        print(f"\nTraining {name} model...")

        model = train_model(
            train,
            features,
            target,
        )

        evaluate_model(
            name,
            model,
            validation,
            test,
            features,
            target,
        )

    print("\nFINAL TEST EVALUATION COMPLETED.")
    print("Both models trained for exactly 148 iterations.")
    print("Both models used identical training observations.")
    print("Both models used identical validation and test periods.")
    print("No test observations were used for training or threshold selection.")
    print("No original model artifacts were overwritten.")


if __name__ == "__main__":
    main()
