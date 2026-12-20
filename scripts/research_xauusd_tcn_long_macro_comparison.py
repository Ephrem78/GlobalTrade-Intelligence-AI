import copy
import random
import time
from pathlib import Path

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

from train_xauusd_baseline import (
    FEATURE_COLUMNS,
    create_chronological_splits,
    load_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
MACRO_FILE = (
    ROOT / "data" / "processed"
    / "xauusd_m15_macro_features.parquet"
)

MACRO_FEATURES = [
    "real_yield",
    "real_yield_change_prev_obs",
    "dollar_index",
    "dollar_change_prev_obs",
]

SEQUENCE_LENGTH = 32
HIDDEN_SIZE = 32
BATCH_SIZE = 256
MAX_EPOCHS = 40
LEARNING_RATE = 0.001
PATIENCE = 6
SEED = 42


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.convolution = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=self.padding,
            dilation=dilation,
        )

    def forward(self, x):
        x = self.convolution(x)
        if self.padding > 0:
            x = x[:, :, :-self.padding]
        return x


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.network = nn.Sequential(
            CausalConv1d(in_channels, out_channels, 3, dilation),
            nn.ReLU(),
            nn.Dropout(0.2),
            CausalConv1d(out_channels, out_channels, 3, dilation),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(self.network(x) + self.residual(x))


class TCNClassifier(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.network = nn.Sequential(
            TemporalBlock(input_size, hidden_size, dilation=1),
            TemporalBlock(hidden_size, hidden_size, dilation=2),
            TemporalBlock(hidden_size, hidden_size, dilation=4),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.network(x)
        return self.classifier(x).squeeze(1)


def create_sequences(frame, scaled_features):
    sequences = []
    targets = []
    pnl_values = []

    times = pd.to_datetime(
        frame["signal_time"],
        utc=True,
    ).reset_index(drop=True)

    labels = frame["long_profitable"].to_numpy()
    pnl = frame["long_pnl"].to_numpy()

    segment_start = 0

    for position in range(1, len(frame) + 1):
        gap_found = (
            position == len(frame)
            or times.iloc[position] - times.iloc[position - 1]
            != pd.Timedelta(minutes=15)
        )

        if not gap_found:
            continue

        segment_features = scaled_features[
            segment_start:position
        ]
        segment_labels = labels[segment_start:position]
        segment_pnl = pnl[segment_start:position]

        for end in range(
            SEQUENCE_LENGTH - 1,
            len(segment_features),
        ):
            start = end - SEQUENCE_LENGTH + 1

            sequences.append(
                segment_features[start:end + 1]
            )
            targets.append(segment_labels[end])
            pnl_values.append(segment_pnl[end])

        segment_start = position

    if not sequences:
        raise ValueError("No complete sequences were created.")

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(pnl_values, dtype=np.float32),
    )


def evaluate(model, features, targets, criterion):
    model.eval()

    with torch.no_grad():
        logits = model(features)
        loss = criterion(logits, targets)
        probabilities = torch.sigmoid(logits)

    return loss.item(), probabilities.numpy()


def run_experiment(name, train, validation, feature_columns):
    # Reset all random generators so both experiments start
    # with the same seed and reproducible training conditions.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    scaler = StandardScaler()

    train_features = scaler.fit_transform(
        train[feature_columns]
    )

    validation_features = scaler.transform(
        validation[feature_columns]
    )

    X_train, y_train, _ = create_sequences(
        train,
        train_features,
    )

    X_val, y_val, validation_pnl = create_sequences(
        validation,
        validation_features,
    )

    print(f"\n{name}")
    print("=" * 60)
    print("Features:", len(feature_columns))
    print("Training sequences:", len(X_train))
    print("Validation sequences:", len(X_val))
    print("Validation profitable rate:", round(y_val.mean(), 4))

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    X_val_tensor = torch.from_numpy(X_val)
    y_val_tensor = torch.from_numpy(y_val)

    model = TCNClassifier(
        input_size=len(feature_columns),
        hidden_size=HIDDEN_SIZE,
    )

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001,
    )

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    start_time = time.time()

    for epoch in range(MAX_EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_features, batch_targets in train_loader:
            optimizer.zero_grad()

            logits = model(batch_features)
            loss = criterion(logits, batch_targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_targets)

        train_loss = total_loss / len(train_dataset)

        validation_loss, _ = evaluate(
            model,
            X_val_tensor,
            y_val_tensor,
            criterion,
        )

        print(
            f"Epoch {epoch + 1:02d} | "
            f"Train: {train_loss:.5f} | "
            f"Validation: {validation_loss:.5f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break

    training_time = time.time() - start_time

    if best_state is None:
        raise RuntimeError("No best model state was saved.")

    model.load_state_dict(best_state)

    _, probabilities = evaluate(
        model,
        X_val_tensor,
        y_val_tensor,
        criterion,
    )

    predictions = (probabilities >= 0.5).astype(int)

    results = {
        "name": name,
        "features": len(feature_columns),
        "epochs": epoch + 1,
        "training_seconds": training_time,
        "best_validation_loss": best_validation_loss,
        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "brier_score": brier_score_loss(y_val, probabilities),
    }

    print("\nValidation results")
    print("-" * 50)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.5f}")
        else:
            print(f"{key}: {value}")

    ranking = np.argsort(probabilities)[::-1]

    for fraction in (0.10, 0.20):
        count = max(1, int(len(y_val) * fraction))
        selected = ranking[:count]
        selected_pnl = validation_pnl[selected]

        results[f"top_{int(fraction * 100)}_win_rate"] = (
            selected_pnl > 0
        ).mean()

        results[f"top_{int(fraction * 100)}_avg_pnl"] = (
            selected_pnl.mean()
        )

        results[f"top_{int(fraction * 100)}_total_pnl"] = (
            selected_pnl.sum()
        )

        print(f"\nTop {int(fraction * 100)}%")
        print("Selected:", count)
        print(
            "Profitable rate:",
            f"{(selected_pnl > 0).mean():.4f}",
        )
        print("Average P&L:", f"{selected_pnl.mean():.4f}")
        print("Total P&L:", f"{selected_pnl.sum():.4f}")

    return results


def main():
    if not MACRO_FILE.exists():
        raise FileNotFoundError(MACRO_FILE)

    torch.set_num_threads(4)

    gold = load_dataset()

    macro = pd.read_parquet(MACRO_FILE)

    gold["signal_time"] = pd.to_datetime(
        gold["signal_time"],
        utc=True,
    )

    macro["signal_time"] = pd.to_datetime(
        macro["signal_time"],
        utc=True,
    )

    if macro["signal_time"].duplicated().any():
        raise ValueError("Duplicate macro timestamps.")

    # Join by timestamp, never by row position.
    data = gold.merge(
        macro[["signal_time"] + MACRO_FEATURES],
        on="signal_time",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (data["_merge"] == "both").all():
        raise ValueError("Some Gold rows have no macro match.")

    data = data.drop(columns="_merge")

    if data[MACRO_FEATURES].isna().any().any():
        raise ValueError("Macro features contain missing values.")

    if not data["signal_time"].is_monotonic_increasing:
        raise ValueError("Gold timestamps are not chronological.")

    train, validation, test = create_chronological_splits(data)

    print("CONTROLLED LONG TCN MACRO EXPERIMENT")
    print("=" * 60)
    print("Gold model-ready rows:", len(data))
    print("Train rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows reserved:", len(test))
    print("Macro features:", MACRO_FEATURES)

    baseline = run_experiment(
        "A — GOLD BASELINE",
        train,
        validation,
        FEATURE_COLUMNS,
    )

    enhanced = run_experiment(
        "B — GOLD + MACRO",
        train,
        validation,
        FEATURE_COLUMNS + MACRO_FEATURES,
    )

    print("\nFINAL VALIDATION COMPARISON")
    print("=" * 60)

    comparison_columns = [
        "roc_auc",
        "brier_score",
        "balanced_accuracy",
        "top_10_win_rate",
        "top_10_avg_pnl",
        "top_20_win_rate",
        "top_20_avg_pnl",
    ]

    comparison = pd.DataFrame(
        [baseline, enhanced]
    ).set_index("name")[comparison_columns]

    print(comparison.to_string(float_format=lambda x: f"{x:.5f}"))

    print("\nMACRO FEATURE EFFECT")
    print("-" * 50)

    for column in comparison_columns:
        difference = (
            enhanced[column] - baseline[column]
        )
        print(f"{column}: {difference:+.5f}")

    print("\nTest data was not used.")
    print("No model artifact was saved.")
    print("Original Gold dataset was not modified.")


if __name__ == "__main__":
    main()
