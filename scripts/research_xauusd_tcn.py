
import copy
import random
import time
from pathlib import Path

import mlflow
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


SEQUENCE_LENGTH = 32
HIDDEN_SIZE = 32
BATCH_SIZE = 256
MAX_EPOCHS = 40
LEARNING_RATE = 0.001
PATIENCE = 6
SEED = 42
MLFLOW_EXPERIMENT_NAME = "xauusd-short-tcn-docker"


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
        logits = self.classifier(x)
        return logits.squeeze(1)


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

    return (
        loss.item(),
        probabilities.numpy(),
    )


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cpu")

    torch.set_num_threads(4)

    mlflow.set_tracking_uri("http://host.docker.internal:5000")
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="short-tcn-training"):

        mlflow.log_params({
            "model": "TCN",
            "target": "short_profitable",
            "sequence_length": SEQUENCE_LENGTH,
            "hidden_size": HIDDEN_SIZE,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "patience": PATIENCE,
            "seed": SEED,
            "weight_decay": 0.0001,
            "optimizer": "Adam",
            "loss_function": "BCEWithLogitsLoss",
            "dataset": "data/processed/xauusd_m15_dataset_4r.parquet",
            "test_data_used": False,
        })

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

        print("TCN DATASET")
        print("=" * 50)
        print(f"Training sequences: {len(X_train)}")
        print(f"Validation sequences: {len(X_val)}")
        print(f"Test reserved: {len(test)}")
        print(f"Sequence length: {SEQUENCE_LENGTH}")
        print(f"Features per observation: {len(FEATURE_COLUMNS)}")
        print(f"Training profitable rate: {y_train.mean():.4f}")
        print(f"Validation profitable rate: {y_val.mean():.4f}")

        train_dataset = TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train),
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        X_val_tensor = torch.from_numpy(X_val).to(device)
        y_val_tensor = torch.from_numpy(y_val).to(device)

        model = TCNClassifier(
            input_size=len(FEATURE_COLUMNS),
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
        epochs_without_improvement = 0

        start_time = time.time()

        print("\nTRAINING TCN")
        print("=" * 50)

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

            if epochs_without_improvement >= PATIENCE:
                print("Early stopping triggered.")
                break

        training_time = time.time() - start_time

        if best_state is None:
            raise RuntimeError("No best model state was saved.")

        model.load_state_dict(best_state)

        artifact_dir = Path("artifacts/models")
        artifact_dir.mkdir(parents=True, exist_ok=True)

        artifact_path = artifact_dir / "xauusd_short_tcn_4r.pt"

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "scaler": scaler,
            "feature_columns": FEATURE_COLUMNS,
            "model_config": {
                "input_size": len(FEATURE_COLUMNS),
                "hidden_size": HIDDEN_SIZE,
                "sequence_length": SEQUENCE_LENGTH,
            },
            "training_config": {
                "seed": SEED,
                "batch_size": BATCH_SIZE,
                "max_epochs": MAX_EPOCHS,
                "learning_rate": LEARNING_RATE,
                "weight_decay": 0.0001,
                "patience": PATIENCE,
                "device": str(device),
                "num_threads": 4,
            },
            "target": "short_profitable",
            "dataset": "data/processed/xauusd_m15_dataset_4r.parquet",
            "best_validation_loss": best_validation_loss,
            "epochs_completed": epoch + 1,
        }

        torch.save(checkpoint, artifact_path)

        mlflow.log_artifact(
            str(artifact_path),
            artifact_path="model",
        )

        print(f"Model artifact saved: {artifact_path}")

        _, probabilities = evaluate(
            model,
            X_val_tensor,
            y_val_tensor,
            criterion,
        )

        predictions = (probabilities >= 0.5).astype(int)

        balanced_accuracy = balanced_accuracy_score(
            y_val, predictions
        )

        roc_auc = roc_auc_score(
            y_val, probabilities
        )

        brier_score = brier_score_loss(
            y_val, probabilities
        )

        mlflow.log_metrics({
            "training_time_seconds": training_time,
            "epochs_completed": epoch + 1,
            "best_validation_loss": best_validation_loss,
            "balanced_accuracy": balanced_accuracy,
            "roc_auc": roc_auc,
            "brier_score": brier_score,
        })

        print("\nTCN RESULTS")
        print("=" * 50)
        print(f"Training time: {training_time:.2f} seconds")
        print(f"Epochs completed: {epoch + 1}")
        print(f"Best validation loss: {best_validation_loss:.5f}")
        print(f"Balanced accuracy: {balanced_accuracy:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"Brier score: {brier_score:.4f}")

        ranking = np.argsort(probabilities)[::-1]

        for fraction in (0.10, 0.20):
            count = max(1, int(len(y_val) * fraction))

            selected = ranking[:count]

            selected_pnl = validation_pnl[selected]

            mlflow.log_metrics({
                f"top_{int(fraction * 100)}_profitable_rate": float(
                    (selected_pnl > 0).mean()
                ),
                f"top_{int(fraction * 100)}_average_pnl": float(
                    selected_pnl.mean()
                ),
                f"top_{int(fraction * 100)}_total_pnl": float(
                    selected_pnl.sum()
                ),
            })

            print(f"\nTop {int(fraction * 100)}%")
            print(f"Selected trades: {count}")
            print(
                f"Profitable rate: "
                f"{(selected_pnl > 0).mean():.4f}"
            )
            print(f"Average P&L: {selected_pnl.mean():.4f}")
            print(f"Total P&L: {selected_pnl.sum():.4f}")

        print("\nTest data was not used.")


if __name__ == "__main__":
    main()
