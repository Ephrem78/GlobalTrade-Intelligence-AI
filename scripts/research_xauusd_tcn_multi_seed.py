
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

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    create_chronological_splits,
    load_dataset,
)


SEQUENCE_LENGTH = 32
HIDDEN_SIZE = 32
BATCH_SIZE = 256
MAX_EPOCHS = 40
LEARNING_RATE = 0.001
PATIENCE = 6

SEEDS = [42, 7, 21, 100, 2026]

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = OUTPUT_DIR / "xauusd_tcn_multi_seed_validation.csv"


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
        return self.activation(
            self.network(x) + self.residual(x)
        )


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
        logits = self.classifier(x)
        return logits.squeeze(1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_sequences(frame, scaled_features):
    sequences = []
    targets = []
    pnl_values = []

    times = pd.to_datetime(
        frame["signal_time"],
        utc=True,
    ).reset_index(drop=True)

    labels = frame["short_profitable"].to_numpy()
    pnl = frame["short_pnl"].to_numpy()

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
        raise ValueError(
            "No complete sequences were created."
        )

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


def train_one_seed(
    seed,
    X_train,
    y_train,
    X_val,
    y_val,
    validation_pnl,
):
    set_seed(seed)

    device = torch.device("cpu")

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    X_val_tensor = torch.from_numpy(X_val).to(device)
    y_val_tensor = torch.from_numpy(y_val).to(device)

    model = TCNClassifier(
        input_size=X_train.shape[2],
        hidden_size=HIDDEN_SIZE,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001,
    )

    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    start_time = time.time()

    for epoch in range(MAX_EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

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
            f"Seed {seed} | Epoch {epoch + 1:02d} | "
            f"Train loss: {train_loss:.5f} | "
            f"Validation loss: {validation_loss:.5f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Seed {seed}: early stopping.")
            break

    if best_state is None:
        raise RuntimeError(
            f"No best model state saved for seed {seed}."
        )

    model.load_state_dict(best_state)

    _, probabilities = evaluate(
        model,
        X_val_tensor,
        y_val_tensor,
        criterion,
    )

    predictions = (probabilities >= 0.5).astype(int)

    ranking = np.argsort(probabilities)[::-1]

    results = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": epoch + 1,
        "training_seconds": time.time() - start_time,
        "best_validation_loss": best_validation_loss,
        "balanced_accuracy": balanced_accuracy_score(
            y_val,
            predictions,
        ),
        "roc_auc": roc_auc_score(
            y_val,
            probabilities,
        ),
        "brier_score": brier_score_loss(
            y_val,
            probabilities,
        ),
    }

    for fraction in (0.10, 0.20):
        count = max(1, int(len(y_val) * fraction))
        selected = ranking[:count]
        selected_pnl = validation_pnl[selected]

        suffix = int(fraction * 100)

        results[f"top_{suffix}_count"] = count
        results[f"top_{suffix}_win_rate"] = (
            selected_pnl > 0
        ).mean()
        results[f"top_{suffix}_average_pnl"] = (
            selected_pnl.mean()
        )
        results[f"top_{suffix}_total_pnl"] = (
            selected_pnl.sum()
        )

    print(
        f"\nSEED {seed} RESULTS | "
        f"AUC: {results['roc_auc']:.4f} | "
        f"Brier: {results['brier_score']:.4f} | "
        f"Top 20% average P&L: "
        f"{results['top_20_average_pnl']:.4f}"
    )

    return results


def main():
    torch.set_num_threads(4)

    print("LOADING DATASET")
    print("=" * 60)

    data = load_dataset()

    train, validation, test = (
        create_chronological_splits(data)
    )

    scaler = StandardScaler()

    train_features = scaler.fit_transform(
        train[FEATURE_COLUMNS]
    )

    validation_features = scaler.transform(
        validation[FEATURE_COLUMNS]
    )

    X_train, y_train, _ = create_sequences(
        train,
        train_features,
    )

    X_val, y_val, validation_pnl = create_sequences(
        validation,
        validation_features,
    )

    print("TRAINING SEQUENCES:", len(X_train))
    print("VALIDATION SEQUENCES:", len(X_val))
    print("TEST ROWS RESERVED:", len(test))
    print("FEATURES:", len(FEATURE_COLUMNS))
    print("SEEDS:", SEEDS)

    results = []

    for seed in SEEDS:
        print("\n" + "=" * 60)
        print(f"STARTING SEED {seed}")
        print("=" * 60)

        result = train_one_seed(
            seed,
            X_train,
            y_train,
            X_val,
            y_val,
            validation_pnl,
        )

        results.append(result)

        pd.DataFrame(results).to_csv(
            RESULTS_PATH,
            index=False,
        )

        print("Intermediate results saved:", RESULTS_PATH)

    results_frame = pd.DataFrame(results)

    print("\nMULTI-SEED SUMMARY")
    print("=" * 60)

    metrics = [
        "best_validation_loss",
        "balanced_accuracy",
        "roc_auc",
        "brier_score",
        "top_10_average_pnl",
        "top_20_average_pnl",
        "top_20_win_rate",
    ]

    print(
        results_frame[metrics]
        .agg(["mean", "std", "min", "max"])
        .round(5)
        .to_string()
    )

    print("\nRESULTS BY SEED")
    print(
        results_frame[
            [
                "seed",
                "best_epoch",
                "roc_auc",
                "brier_score",
                "top_10_average_pnl",
                "top_20_average_pnl",
            ]
        ].round(5).to_string(index=False)
    )

    print("\nTest data was not used.")
    print("No model artifact was saved.")
    print("Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    main()
