import copy
import random
import time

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


class GatedResidualNetwork(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Linear(hidden_size, hidden_size)
        self.skip = (
            nn.Identity()
            if input_size == hidden_size
            else nn.Linear(input_size, hidden_size)
        )
        self.dropout = nn.Dropout(0.2)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        transformed = torch.nn.functional.elu(self.fc1(x))
        transformed = self.dropout(transformed)
        transformed = self.fc2(transformed)
        gated = torch.sigmoid(self.gate(transformed))
        return self.norm(self.skip(x) + gated * transformed)


class VariableSelectionNetwork(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.feature_networks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, hidden_size),
                nn.ELU(),
                GatedResidualNetwork(hidden_size, hidden_size),
            )
            for _ in range(input_size)
        ])
        self.weight_network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, input_size),
        )

    def forward(self, x):
        weights = torch.softmax(self.weight_network(x), dim=-1)
        embeddings = torch.stack(
            [
                network(x[:, :, index:index + 1])
                for index, network in enumerate(self.feature_networks)
            ],
            dim=2,
        )
        selected = (embeddings * weights.unsqueeze(-1)).sum(dim=2)
        return selected, weights


class TFTClassifier(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()

        self.variable_selection = VariableSelectionNetwork(
            input_size,
            hidden_size,
        )

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=4,
            dropout=0.2,
            batch_first=True,
        )

        self.attention_grn = GatedResidualNetwork(
            hidden_size,
            hidden_size,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        selected, _ = self.variable_selection(x)
        encoded, _ = self.lstm(selected)

        sequence_length = encoded.size(1)
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        attended, _ = self.attention(
            encoded,
            encoded,
            encoded,
            attn_mask=causal_mask,
            need_weights=False,
        )

        output = self.attention_grn(attended)
        last_position = output[:, -1, :]
        logits = self.classifier(last_position)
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

    print("TFT DATASET")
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

    model = TFTClassifier(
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

    print("\nTRAINING TFT")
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

    _, probabilities = evaluate(
        model,
        X_val_tensor,
        y_val_tensor,
        criterion,
    )

    predictions = (probabilities >= 0.5).astype(int)

    print("\nTFT RESULTS")
    print("=" * 50)
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Epochs completed: {epoch + 1}")
    print(f"Best validation loss: {best_validation_loss:.5f}")

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(y_val, predictions):.4f}"
    )

    print(
        f"ROC-AUC: "
        f"{roc_auc_score(y_val, probabilities):.4f}"
    )

    print(
        f"Brier score: "
        f"{brier_score_loss(y_val, probabilities):.4f}"
    )

    ranking = np.argsort(probabilities)[::-1]

    for fraction in (0.10, 0.20):
        count = max(1, int(len(y_val) * fraction))

        selected = ranking[:count]

        selected_pnl = validation_pnl[selected]

        print(f"\nTop {int(fraction * 100)}%")
        print(f"Selected trades: {count}")
        print(
            f"Profitable rate: "
            f"{(selected_pnl > 0).mean():.4f}"
        )
        print(f"Average P&L: {selected_pnl.mean():.4f}")
        print(f"Total P&L: {selected_pnl.sum():.4f}")

    print("\nTest data was not used.")
    print("No model artifact was saved.")


if __name__ == "__main__":
    main()
