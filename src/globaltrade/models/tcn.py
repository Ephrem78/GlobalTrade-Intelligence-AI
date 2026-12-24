"""
TCN inference module for GlobalTrade Intelligence AI.

Loads the existing trained XAU/USD SHORT TCN checkpoint.
Does not train or modify the model.
"""

from pathlib import Path

from globaltrade.models.features import add_tcn_features

import numpy as np
import pandas as pd
import torch
from torch import nn


SEQUENCE_LENGTH = 32
EXPECTED_INTERVAL = pd.Timedelta(minutes=15)


class CausalConv1d(nn.Module):
    """1D convolution that does not use future observations."""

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
    """Residual temporal convolution block."""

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
    """The same architecture used by the research training script."""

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


class TCNInference:
    """Loads a trained TCN and predicts the latest SHORT probability."""

    def __init__(self, model, scaler, feature_columns):
        self.model = model
        self.scaler = scaler
        self.feature_columns = list(feature_columns)

    @classmethod
    def load(cls, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"TCN checkpoint not found: {checkpoint_path}"
            )

        # Only load trusted local checkpoints.
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        config = checkpoint["model_config"]

        if config["sequence_length"] != SEQUENCE_LENGTH:
            raise ValueError("Unexpected TCN sequence length.")

        if checkpoint.get("target") != "short_profitable":
            raise ValueError("Checkpoint is not a SHORT model.")

        model = TCNClassifier(
            input_size=config["input_size"],
            hidden_size=config["hidden_size"],
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        return cls(
            model=model,
            scaler=checkpoint["scaler"],
            feature_columns=checkpoint["feature_columns"],
        )

    @classmethod
    def load_from_mlflow(
        cls,
        run_id,
        tracking_uri,
        artifact_path="model/xauusd_short_tcn_4r.pt",
    ):
        import mlflow

        try:
            checkpoint_path = mlflow.artifacts.download_artifacts(
                run_id=run_id,
                artifact_path=artifact_path,
                tracking_uri=tracking_uri,
            )

            return cls.load(checkpoint_path)

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load TCN model from MLflow. "
                f"Run ID: {run_id}"
            ) from exc

        
    def predict_probability(self, feature_frame):
        """
        Return the model probability for a profitable SHORT outcome.

        Input:
            A DataFrame containing engineered model features and
            signal_time, with at least 32 consecutive M15 observations.

        Output:
            A float between 0 and 1.
        """

        if not isinstance(feature_frame, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        feature_frame = add_tcn_features(feature_frame)

        required_columns = (
            self.feature_columns + ["signal_time"]
        )

        missing_columns = [
            column
            for column in required_columns
            if column not in feature_frame.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        if len(feature_frame) < SEQUENCE_LENGTH:
            raise ValueError(
                f"At least {SEQUENCE_LENGTH} observations are required."
            )

        latest = feature_frame.tail(SEQUENCE_LENGTH).copy()

        timestamps = pd.to_datetime(
            latest["signal_time"],
            utc=True,
            errors="coerce",
        )

        if timestamps.isna().any():
            raise ValueError("Invalid signal timestamps.")

        if timestamps.duplicated().any():
            raise ValueError("Duplicate signal timestamps.")

        time_differences = timestamps.diff().dropna()

        if not (time_differences == EXPECTED_INTERVAL).all():
            raise ValueError(
                "The latest 32 observations must be consecutive M15 candles."
            )

        features = latest[self.feature_columns]

        if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
            raise ValueError(
            "Model features contain missing or infinite values."
        )

        scaled_features = self.scaler.transform(features).astype(
            np.float32
        )

        if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
            raise ValueError(
                "Model features contain missing or infinite values."
            )

        scaled_features = self.scaler.transform(features).astype(
            np.float32
        )

        sequence = torch.from_numpy(
            scaled_features
        ).unsqueeze(0)

        self.model.eval()

        with torch.no_grad():
            logits = self.model(sequence)
            probability = torch.sigmoid(logits).item()

        return float(probability)
