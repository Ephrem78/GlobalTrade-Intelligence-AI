
from pathlib import Path
import time

import joblib
import numpy as np

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

from scripts.train_xauusd_baseline import (
    load_dataset,
    create_chronological_splits,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

TARGET = TARGET_COLUMNS["short"]


def main():
    data = load_dataset()

    train, validation, test = create_chronological_splits(data)

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET]

    X_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[TARGET]

    print("Training observations:", len(X_train))
    print("Validation observations:", len(X_validation))
    print("Test reserved:", len(test))

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_leaf=20,
        subsample=1.0,
        random_state=42,
    )

    print("\nTraining traditional Gradient Boosting...")

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]

    print("\nGRADIENT BOOSTING RESULTS")
    print("=" * 50)
    print(f"Training time: {training_time:.2f} seconds")
    print(
        "Balanced accuracy:",
        f"{balanced_accuracy_score(y_validation, predictions):.4f}",
    )
    print(
        "ROC-AUC:",
        f"{roc_auc_score(y_validation, probabilities):.4f}",
    )
    print(
        "Brier score:",
        f"{brier_score_loss(y_validation, probabilities):.4f}",
    )

    ranked_indices = np.argsort(probabilities)[::-1]

    for percentage in (10, 20):
        selected_count = max(
            1,
            int(len(validation) * percentage / 100),
        )

        selected_indices = ranked_indices[:selected_count]
        selected_pnl = validation["short_pnl"].iloc[selected_indices]

        print(f"\nTop {percentage}%")
        print("Selected trades:", len(selected_pnl))
        print(
            "Profitable rate:",
            f"{(selected_pnl > 0).mean():.4f}",
        )
        print("Average P&L:", f"{selected_pnl.mean():.4f}")
        print("Total P&L:", f"{selected_pnl.sum():.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    artifact_path = (
        MODEL_DIR / "xauusd_short_gradient_boosting_4r.joblib"
    )

    joblib.dump(model, artifact_path)

    print("\nModel saved:", artifact_path)
    print("Test data was not used.")


if __name__ == "__main__":
    main()
