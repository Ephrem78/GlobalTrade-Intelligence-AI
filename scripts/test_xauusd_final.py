import importlib
import sys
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

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_xauusd_models as benchmark
import train_xauusd_baseline as baseline


SEQUENCE_LENGTH = 32
TIMEFRAME = pd.Timedelta(minutes=15)
CALIBRATION_FRACTION = 0.40
THRESHOLD_QUANTILE = 0.80

NEURAL_MODELS = {
    "LSTM": ("research_xauusd_lstm", "LSTMClassifier"),
    "TCN": ("research_xauusd_tcn", "TCNClassifier"),
    "TFT-inspired": ("research_xauusd_tft", "TFTClassifier"),
}

VALIDATION_COLUMNS = {
    "LSTM": "lstm_probability",
    "TCN": "tcn_probability",
    "TFT-inspired": "tft_inspired_probability",
}

TEST_COLUMNS = {
    "LSTM": "lstm_probability",
    "TCN": "tcn_probability",
    "TFT-inspired": "tft_inspired_probability",
    "Ensemble": "ensemble_probability",
}


def calculate_thresholds(validation_predictions):
    """Freeze Q80 thresholds using only the first 40% of validation."""

    calibration_count = int(
        len(validation_predictions) * CALIBRATION_FRACTION
    )

    calibration = validation_predictions.iloc[
        :calibration_count
    ]

    if calibration.empty:
        raise ValueError("Validation calibration data is empty.")

    thresholds = {}

    for model_name, column in VALIDATION_COLUMNS.items():
        thresholds[model_name] = calibration[column].quantile(
            THRESHOLD_QUANTILE
        )

    calibration_ensemble = (
        calibration["tcn_probability"]
        + calibration["tft_inspired_probability"]
    ) / 2

    thresholds["Ensemble"] = calibration_ensemble.quantile(
        THRESHOLD_QUANTILE
    )

    return thresholds, calibration_count


def create_test_sequences(data, test, scaler, module):
    """Build test sequences with historical feature context."""

    test_start = test["signal_time"].iloc[0]

    context = data.loc[
        data["signal_time"] < test_start
    ].tail(SEQUENCE_LENGTH - 1)

    combined = pd.concat(
        [context, test],
        ignore_index=True,
    )

    combined = combined.sort_values(
        "signal_time"
    ).reset_index(drop=True)

    combined_features = scaler.transform(
        combined[baseline.FEATURE_COLUMNS]
    )

    X_combined, y_combined, pnl_combined = (
        module.create_sequences(
            combined,
            combined_features,
        )
    )

    combined_times = benchmark.get_sequence_endpoints(
        combined
    )

    if len(combined_times) != len(X_combined):
        raise ValueError(
            "Test sequence timestamps do not match sequences."
        )

    test_times = pd.DatetimeIndex(
        pd.to_datetime(test["signal_time"], utc=True)
    )

    test_mask = combined_times.isin(test_times)

    X_test = X_combined[test_mask]
    y_test = y_combined[test_mask]
    pnl_test = pnl_combined[test_mask]
    prediction_times = combined_times[test_mask]

    if len(prediction_times) == 0:
        raise ValueError("No complete test sequences were created.")

    test_indexed = test.copy()

    test_indexed["signal_time"] = pd.to_datetime(
        test_indexed["signal_time"],
        utc=True,
    )

    test_indexed = test_indexed.set_index("signal_time")

    aligned_test = test_indexed.loc[prediction_times]

    if not np.array_equal(
        y_test.astype(np.int64),
        aligned_test["short_profitable"].to_numpy(dtype=np.int64),
    ):
        raise ValueError("Test sequence targets do not align.")

    if not np.allclose(
        pnl_test,
        aligned_test["short_pnl"].to_numpy(dtype=np.float64),
    ):
        raise ValueError("Test sequence P&L does not align.")

    return (
        X_test,
        prediction_times,
        aligned_test,
        y_test.astype(np.int64),
        pnl_test.astype(np.float64),
    )


def simulate_one_position(data, score_column, threshold):
    """Simulate chronological entries with one open position at a time."""

    candidates = data.loc[
        data[score_column] >= threshold
    ].sort_values("signal_time")

    executed = []
    available_at = None

    for row in candidates.itertuples(index=False):
        if (
            available_at is not None
            and row.entry_time < available_at
        ):
            continue

        executed.append(row._asdict())

        available_at = (
            row.short_exit_candle_start + TIMEFRAME
        )

    return pd.DataFrame(executed), len(candidates)


def calculate_risk_metrics(trades):
    """Calculate closed-trade risk and profitability statistics."""

    pnl = trades["pnl"].astype(float)

    gross_profit = pnl[pnl > 0].sum()
    gross_loss = abs(pnl[pnl < 0].sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else float("inf")
    )

    equity = pd.concat(
        [
            pd.Series([0.0]),
            pnl.cumsum().reset_index(drop=True),
        ],
        ignore_index=True,
    )

    drawdown = equity - equity.cummax()

    losing_streak = 0
    maximum_losing_streak = 0

    for value in pnl:
        if value < 0:
            losing_streak += 1
            maximum_losing_streak = max(
                maximum_losing_streak,
                losing_streak,
            )
        else:
            losing_streak = 0

    return {
        "trades": len(trades),
        "win_rate": (pnl > 0).mean(),
        "average_pnl": pnl.mean(),
        "net_pnl": pnl.sum(),
        "profit_factor": profit_factor,
        "closed_trade_max_drawdown": drawdown.min(),
        "maximum_losing_streak": maximum_losing_streak,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
    }


def main():
    print("=" * 75)
    print("GLOBALTRADE — FINAL XAU/USD TEST")
    print("=" * 75)

    torch.set_num_threads(4)

    # -----------------------------------------------------
    # 1. Load the established chronological partitions.
    # -----------------------------------------------------

    data = baseline.load_dataset()

    data["signal_time"] = pd.to_datetime(
        data["signal_time"],
        utc=True,
    )

    data["entry_time"] = pd.to_datetime(
        data["entry_time"],
        utc=True,
    )

    data["short_exit_candle_start"] = pd.to_datetime(
        data["short_exit_candle_start"],
        utc=True,
    )

    train, validation, test = (
        baseline.create_chronological_splits(data)
    )

    print("\nDATA PARTITIONS")
    print("-" * 50)
    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test))
    print("Test begins:", test["signal_time"].iloc[0])
    print("Test ends:", test["signal_time"].iloc[-1])

    # -----------------------------------------------------
    # 2. Load the saved validation predictions.
    #    These determine the frozen Q80 thresholds.
    # -----------------------------------------------------

    validation_path = (
        ROOT
        / "data"
        / "processed"
        / "xauusd_model_benchmark_predictions.csv"
    )

    validation_predictions = pd.read_csv(
        validation_path,
        parse_dates=["signal_time"],
    )

    validation_predictions["signal_time"] = pd.to_datetime(
        validation_predictions["signal_time"],
        utc=True,
    )

    validation_predictions = (
        validation_predictions.sort_values("signal_time")
        .reset_index(drop=True)
    )

    thresholds, calibration_count = calculate_thresholds(
        validation_predictions
    )

    print("\nFROZEN VALIDATION THRESHOLDS")
    print("-" * 50)
    print("Calibration observations:", calibration_count)

    for name, threshold in thresholds.items():
        print(f"{name:15s}: {threshold:.6f}")

    # -----------------------------------------------------
    # 3. Fit the feature scaler on training only.
    # -----------------------------------------------------

    scaler = StandardScaler()

    train_features = scaler.fit_transform(
        train[baseline.FEATURE_COLUMNS]
    )

    validation_features = scaler.transform(
        validation[baseline.FEATURE_COLUMNS]
    )

    # -----------------------------------------------------
    # 4. Recreate validation sequences and verify that
    #    the saved validation predictions match.
    # -----------------------------------------------------

    lstm_module = importlib.import_module(
        "research_xauusd_lstm"
    )

    X_train, y_train, _ = lstm_module.create_sequences(
        train,
        train_features,
    )

    X_validation, y_validation, validation_pnl = (
        lstm_module.create_sequences(
            validation,
            validation_features,
        )
    )

    validation_times = benchmark.get_sequence_endpoints(
        validation
    )

    if len(validation_times) != len(X_validation):
        raise ValueError(
            "Validation sequence timestamps do not align."
        )

    if not validation_times.equals(
        pd.DatetimeIndex(validation_predictions["signal_time"])
    ):
        raise ValueError(
            "Saved validation timestamps do not match the benchmark."
        )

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

    if not np.array_equal(
        y_validation.astype(np.int64),
        aligned_validation["short_profitable"].to_numpy(
            dtype=np.int64
        ),
    ):
        raise ValueError("Validation targets do not align.")

    if not np.allclose(
        validation_pnl,
        aligned_validation["short_pnl"].to_numpy(
            dtype=np.float64
        ),
    ):
        raise ValueError("Validation P&L does not align.")

    # -----------------------------------------------------
    # 5. Refit neural models using the original procedure.
    #    Retain the best validation-selected model state.
    # -----------------------------------------------------

    trained_models = {}

    for model_name, (module_name, class_name) in (
        NEURAL_MODELS.items()
    ):
        module = importlib.import_module(module_name)

        probabilities, model = benchmark.train_neural_model(
            model_name=model_name,
            module=module,
            class_name=class_name,
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
            return_model=True,
        )

        saved_column = VALIDATION_COLUMNS[model_name]
        saved_probabilities = validation_predictions[
            saved_column
        ].to_numpy()

        if not np.allclose(
            probabilities,
            saved_probabilities,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(
                f"{model_name} validation predictions are not "
                "reproducible. Stop before evaluating test."
            )

        trained_models[model_name] = model

        print(
            f"{model_name}: validation prediction "
            "reproducibility PASS"
        )

    # -----------------------------------------------------
    # 6. Build test sequences with up to 31 historical
    #    feature rows before the test boundary.
    # -----------------------------------------------------

    X_test, test_times, aligned_test, test_targets, test_pnl = (
        create_test_sequences(
            data=data,
            test=test,
            scaler=scaler,
            module=lstm_module,
        )
    )

    print("\nTEST SEQUENCES")
    print("-" * 50)
    print("Test predictions:", len(test_times))
    print("First prediction:", test_times.min())
    print("Last prediction:", test_times.max())

    # -----------------------------------------------------
    # 7. Generate test probabilities.
    # -----------------------------------------------------

    X_test_tensor = torch.from_numpy(
        X_test.astype(np.float32)
    )

    test_probabilities = {}

    for model_name, model in trained_models.items():
        model.eval()

        with torch.no_grad():
            probabilities = torch.sigmoid(
                model(X_test_tensor)
            ).cpu().numpy().reshape(-1)

        if len(probabilities) != len(test_times):
            raise ValueError(
                f"{model_name} test prediction count mismatch."
            )

        test_probabilities[model_name] = probabilities

    test_probabilities["Ensemble"] = (
        test_probabilities["TCN"]
        + test_probabilities["TFT-inspired"]
    ) / 2

    # -----------------------------------------------------
    # 8. Build the test prediction dataset.
    # -----------------------------------------------------

    output = pd.DataFrame(
        {
            "signal_time": test_times,
            "entry_time": aligned_test["entry_time"].to_numpy(),
            "short_exit_candle_start": (
                aligned_test["short_exit_candle_start"].to_numpy()
            ),
            "short_exit_reason": (
                aligned_test["short_exit_reason"].to_numpy()
            ),
            "target": test_targets,
            "pnl": test_pnl,
        }
    )

    for model_name, probabilities in test_probabilities.items():
        column = TEST_COLUMNS[model_name]
        output[column] = probabilities

    if output["signal_time"].duplicated().any():
        raise ValueError("Duplicate test prediction timestamps.")

    if not (output["entry_time"] > output["signal_time"]).all():
        raise ValueError("Invalid test entry timestamps.")

    if not (
        output["short_exit_candle_start"] >= output["entry_time"]
    ).all():
        raise ValueError("Invalid test exit timestamps.")

    # -----------------------------------------------------
    # 9. Calculate classification metrics on test.
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("UNTOUCHED TEST CLASSIFICATION RESULTS")
    print("=" * 75)

    for model_name, column in TEST_COLUMNS.items():
        probabilities = output[column]

        print(f"\n{model_name}")
        print("-" * 45)
        print(
            "ROC-AUC:",
            f"{roc_auc_score(output['target'], probabilities):.4f}",
        )
        print(
            "Brier:",
            f"{brier_score_loss(output['target'], probabilities):.4f}",
        )
        print(
            "Balanced accuracy:",
            f"{balanced_accuracy_score(output['target'], probabilities >= 0.5):.4f}",
        )

    # -----------------------------------------------------
    # 10. Run frozen-threshold sequential simulations.
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("UNTOUCHED TEST SEQUENTIAL TRADING RESULTS")
    print("=" * 75)

    summary_rows = []
    all_executed = []

    for model_name, column in TEST_COLUMNS.items():
        threshold = thresholds[model_name]

        trades, candidate_count = simulate_one_position(
            data=output,
            score_column=column,
            threshold=threshold,
        )

        print(f"\n{model_name}")
        print("-" * 50)
        print(f"Frozen Q80 threshold: {threshold:.6f}")
        print(f"Candidate signals: {candidate_count}")
        print(f"Executed trades: {len(trades)}")

        if trades.empty:
            print("No trades executed.")
            continue

        metrics = calculate_risk_metrics(trades)

        print(f"Win rate: {metrics['win_rate']:.4f}")
        print(f"Average P&L: {metrics['average_pnl']:.4f}")
        print(f"Net P&L: {metrics['net_pnl']:.2f}")
        print(f"Profit factor: {metrics['profit_factor']:.4f}")
        print(
            "Closed-trade maximum drawdown:",
            f"{metrics['closed_trade_max_drawdown']:.4f}",
        )
        print(
            "Maximum losing streak:",
            metrics["maximum_losing_streak"],
        )
        print(
            "Exit reasons:",
            trades["short_exit_reason"].value_counts().to_dict(),
        )

        summary_rows.append(
            {
                "model": model_name,
                "threshold": threshold,
                "candidate_signals": candidate_count,
                **metrics,
            }
        )

        trades["model"] = model_name
        all_executed.append(trades)

    # -----------------------------------------------------
    # 11. Save test results separately.
    # -----------------------------------------------------

    processed_dir = ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = (
        processed_dir / "xauusd_final_test_predictions.csv"
    )

    summary_path = (
        processed_dir / "xauusd_final_test_summary.csv"
    )

    trades_path = (
        processed_dir / "xauusd_final_test_executed_trades.csv"
    )

    output.to_csv(predictions_path, index=False)

    pd.DataFrame(summary_rows).to_csv(
        summary_path,
        index=False,
    )

    if all_executed:
        pd.concat(
            all_executed,
            ignore_index=True,
        ).to_csv(trades_path, index=False)

    print("\n" + "=" * 75)
    print("FINAL TEST COMPLETED")
    print("=" * 75)
    print("Test predictions:", predictions_path)
    print("Test summary:", summary_path)
    print("Executed trades:", trades_path)
    print("Test data was not used for training or threshold selection.")


if __name__ == "__main__":
    main()
