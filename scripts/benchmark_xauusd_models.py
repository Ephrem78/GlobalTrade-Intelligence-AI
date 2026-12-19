import copy
import importlib
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS_DIR))

import train_xauusd_baseline as baseline


SEQUENCE_LENGTH = 32
SEED = 42
DEVICE = torch.device("cpu")

MODEL_MODULES = {
    "LSTM": ("research_xauusd_lstm", "LSTMClassifier"),
    "Transformer": (
        "research_xauusd_transformer",
        "TransformerClassifier",
    ),
    "TCN": ("research_xauusd_tcn", "TCNClassifier"),
    "TFT-inspired": ("research_xauusd_tft", "TFTClassifier"),
}

TOP_FRACTIONS = (0.05, 0.10, 0.20, 0.30)


def get_sequence_endpoints(frame):
    """Return timestamps belonging to the final candle of each sequence."""

    times = pd.to_datetime(
        frame["signal_time"],
        utc=True,
    ).reset_index(drop=True)

    endpoints = []
    segment_start = 0

    for position in range(1, len(frame) + 1):
        gap_found = (
            position == len(frame)
            or times.iloc[position] - times.iloc[position - 1]
            != pd.Timedelta(minutes=15)
        )

        if not gap_found:
            continue

        first_endpoint = segment_start + SEQUENCE_LENGTH - 1

        for end in range(first_endpoint, position):
            endpoints.append(times.iloc[end])

        segment_start = position

    return pd.DatetimeIndex(endpoints)


def train_neural_model(
    model_name,
    module,
    class_name,
    X_train,
    y_train,
    X_validation,
    y_validation,
    return_model=False,
):
    """Train one neural model using its original experiment settings."""

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=module.BATCH_SIZE,
        shuffle=True,
    )

    X_validation_tensor = torch.from_numpy(
        X_validation
    ).to(DEVICE)

    y_validation_tensor = torch.from_numpy(
        y_validation
    ).to(DEVICE)

    model_class = getattr(module, class_name)

    model = model_class(
        input_size=len(baseline.FEATURE_COLUMNS),
        hidden_size=module.HIDDEN_SIZE,
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=module.LEARNING_RATE,
        weight_decay=0.0001,
    )

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    start_time = time.time()

    print(f"\nTRAINING {model_name.upper()}")
    print("-" * 50)

    for epoch in range(module.MAX_EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_features)
            loss = criterion(logits, batch_targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_targets)

        train_loss = total_loss / len(train_dataset)

        model.eval()

        with torch.no_grad():
            validation_logits = model(
                X_validation_tensor
            )

            validation_loss = criterion(
                validation_logits,
                y_validation_tensor,
            ).item()

        print(
            f"Epoch {epoch + 1:02d} | "
            f"Train loss: {train_loss:.5f} | "
            f"Validation loss: {validation_loss:.5f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= module.PATIENCE:
            print("Early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError(
            f"{model_name} did not produce a valid model state."
        )

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        probabilities = torch.sigmoid(
            model(X_validation_tensor)
        ).cpu().numpy().reshape(-1)

    training_time = time.time() - start_time

    print(f"Training time: {training_time:.2f} seconds")
    print(f"Best validation loss: {best_validation_loss:.5f}")

    if return_model:
        return probabilities, model

    return probabilities


def evaluate_model(name, probabilities, targets, pnl):
    """Calculate classification and top-ranked trading metrics."""

    results = {
        "model": name,
        "roc_auc": roc_auc_score(targets, probabilities),
        "brier": brier_score_loss(targets, probabilities),
        "balanced_accuracy": balanced_accuracy_score(
            targets,
            probabilities >= 0.5,
        ),
    }

    ranking = np.argsort(-probabilities, kind="stable")

    for fraction in TOP_FRACTIONS:
        count = max(1, int(len(targets) * fraction))
        selected = ranking[:count]

        suffix = f"top_{int(fraction * 100)}"

        results[f"{suffix}_count"] = count
        results[f"{suffix}_win_rate"] = targets[selected].mean()
        results[f"{suffix}_avg_pnl"] = pnl[selected].mean()
        results[f"{suffix}_total_pnl"] = pnl[selected].sum()

    return results


def main():
    print("=" * 65)
    print("GLOBALTRADE — CONTROLLED XAU/USD MODEL BENCHMARK")
    print("=" * 65)

    torch.set_num_threads(4)

    # ---------------------------------------------------------
    # 1. Load the original dataset and chronological partitions.
    # ---------------------------------------------------------

    data = baseline.load_dataset()

    train, validation, test = (
        baseline.create_chronological_splits(data)
    )

    print("\nDATA PARTITIONS")
    print("-" * 50)
    print(f"Training rows: {len(train)}")
    print(f"Validation rows: {len(validation)}")
    print(f"Reserved test rows: {len(test)}")

    # ---------------------------------------------------------
    # 2. Create neural-model sequences.
    # ---------------------------------------------------------

    scaler = StandardScaler()

    train_features = scaler.fit_transform(
        train[baseline.FEATURE_COLUMNS]
    )

    validation_features = scaler.transform(
        validation[baseline.FEATURE_COLUMNS]
    )

    lstm_module = importlib.import_module(
        "research_xauusd_lstm"
    )

    X_train, y_train, _ = (
        lstm_module.create_sequences(
            train,
            train_features,
        )
    )

    X_validation, y_validation, validation_pnl = (
        lstm_module.create_sequences(
            validation,
            validation_features,
        )
    )

    validation_times = get_sequence_endpoints(
        validation
    )

    if len(validation_times) != len(X_validation):
        raise ValueError(
            "Sequence timestamps do not match validation sequences."
        )

    if len(set(validation_times)) != len(validation_times):
        raise ValueError(
            "Duplicate validation sequence timestamps found."
        )

    print("\nCOMMON VALIDATION DATASET")
    print("-" * 50)
    print(f"Training sequences: {len(X_train)}")
    print(f"Common validation observations: {len(X_validation)}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Features: {len(baseline.FEATURE_COLUMNS)}")
    print(f"Validation period: {validation_times.min()} to {validation_times.max()}")

    # ---------------------------------------------------------
    # 3. Align labels and P&L to the exact sequence timestamps.
    # ---------------------------------------------------------

    validation_indexed = validation.copy()

    validation_indexed["signal_time"] = pd.to_datetime(
        validation_indexed["signal_time"],
        utc=True,
    )

    validation_indexed = validation_indexed.set_index(
        "signal_time"
    )

    aligned_validation = validation_indexed.loc[
        validation_times
    ]

    common_targets = aligned_validation[
        "short_profitable"
    ].to_numpy(dtype=np.int64)

    common_pnl = aligned_validation[
        "short_pnl"
    ].to_numpy(dtype=np.float64)

    if not np.array_equal(
        common_targets,
        y_validation.astype(np.int64),
    ):
        raise ValueError(
            "Validation targets do not match sequence targets."
        )

    if not np.allclose(
        common_pnl,
        validation_pnl,
    ):
        raise ValueError(
            "Validation P&L does not match sequence P&L."
        )

    # ---------------------------------------------------------
    # 4. Load CatBoost and predict on the common timestamps.
    # ---------------------------------------------------------

    artifact_path = (
        ROOT
        / "artifacts"
        / "models"
        / "xauusd_short_catboost_4r.joblib"
    )

    artifact = joblib.load(artifact_path)

    if list(artifact["features"]) != list(
        baseline.FEATURE_COLUMNS
    ):
        raise ValueError(
            "CatBoost artifact features do not match the dataset features."
        )

    catboost_model = artifact["model"]

    X_catboost = aligned_validation[
        artifact["features"]
    ]

    catboost_probabilities = catboost_model.predict_proba(
        X_catboost
    )[:, 1]

    predictions = {
        "CatBoost": catboost_probabilities,
    }

    # ---------------------------------------------------------
    # 5. Train and evaluate the four neural models.
    # ---------------------------------------------------------

    for model_name, (module_name, class_name) in (
        MODEL_MODULES.items()
    ):
        module = importlib.import_module(module_name)

        probabilities = train_neural_model(
            model_name=model_name,
            module=module,
            class_name=class_name,
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
        )

        if len(probabilities) != len(validation_times):
            raise ValueError(
                f"{model_name} prediction count does not match."
            )

        predictions[model_name] = probabilities

    # ---------------------------------------------------------
    # 6. Evaluate all five models on identical observations.
    # ---------------------------------------------------------

    results = []

    for model_name, probabilities in predictions.items():
        results.append(
            evaluate_model(
                model_name,
                probabilities,
                common_targets,
                common_pnl,
            )
        )

    results_frame = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("CLASSIFICATION RESULTS")
    print("=" * 65)

    print(
        results_frame[
            [
                "model",
                "roc_auc",
                "brier",
                "balanced_accuracy",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 65)
    print("TOP-RANKED TRADING RESULTS")
    print("=" * 65)

    for fraction in TOP_FRACTIONS:
        suffix = f"top_{int(fraction * 100)}"

        columns = [
            "model",
            f"{suffix}_count",
            f"{suffix}_win_rate",
            f"{suffix}_avg_pnl",
            f"{suffix}_total_pnl",
        ]

        print(f"\nTOP {int(fraction * 100)}%")
        print(
            results_frame[columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

    # ---------------------------------------------------------
    # 7. Save the common validation predictions for later study.
    # ---------------------------------------------------------

    output = pd.DataFrame(
        {
            "signal_time": validation_times,
            "target": common_targets,
            "pnl": common_pnl,
        }
    )

    for model_name, probabilities in predictions.items():
        output[f"{model_name.lower().replace('-', '_')}_probability"] = (
            probabilities
        )

    output_path = (
        ROOT
        / "data"
        / "processed"
        / "xauusd_model_benchmark_predictions.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        output_path,
        index=False,
    )

    print("\nBENCHMARK COMPLETED")
    print("-" * 50)
    print(f"Common validation predictions saved to: {output_path}")
    print("The reserved test partition was not used.")
    print("No model artifacts were saved.")


if __name__ == "__main__":
    main()
