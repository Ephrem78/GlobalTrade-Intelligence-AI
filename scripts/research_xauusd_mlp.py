
import time

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_xauusd_baseline import (
    FEATURE_COLUMNS,
    create_chronological_splits,
    load_dataset,
)


def main():
    data = load_dataset()

    train, validation, test = create_chronological_splits(data)

    X_train = train[FEATURE_COLUMNS]
    y_train = train["short_profitable"]

    X_val = validation[FEATURE_COLUMNS]
    y_val = validation["short_profitable"]

    print("Training MLP Neural Network...")
    print(f"Training observations: {len(train)}")
    print(f"Validation observations: {len(validation)}")
    print(f"Test reserved: {len(test)}")

    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.01,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=200,
            early_stopping=False,
            random_state=42,
            verbose=False,
        ),
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    print("\nMLP RESULTS")
    print("=" * 50)
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Iterations: {model[-1].n_iter_}")
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(y_val, predictions):.4f}"
    )
    print(f"ROC-AUC: {roc_auc_score(y_val, probabilities):.4f}")
    print(f"Brier score: {brier_score_loss(y_val, probabilities):.4f}")

    validation_pnl = validation["short_pnl"].to_numpy()
    ranking = np.argsort(probabilities)[::-1]

    for fraction in (0.10, 0.20):
        count = max(1, int(len(validation) * fraction))
        selected = ranking[:count]
        selected_pnl = validation_pnl[selected]

        print(f"\nTop {int(fraction * 100)}%")
        print(f"Selected trades: {count}")
        print(f"Profitable rate: {(selected_pnl > 0).mean():.4f}")
        print(f"Average P&L: {selected_pnl.mean():.4f}")
        print(f"Total P&L: {selected_pnl.sum():.4f}")

    print("\nTest data was not used.")


if __name__ == "__main__":
    main()
