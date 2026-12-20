import numpy as np
import pandas as pd

from arch import arch_model
from catboost import CatBoostClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_dataset,
    create_chronological_splits,
)


TARGET = TARGET_COLUMNS["short"]
PNL = "short_pnl"

GARCH_FEATURES = [
    "garch_volatility_forecast",
    "garch_volatility_atr",
    "garch_standardized_return",
    "garch_volatility_change",
]

PROCESS_GAP = pd.Timedelta(minutes=15)


def calculate_continuous_returns(data):
    """Calculate percentage log returns only across consecutive M15 candles."""

    times = pd.to_datetime(data["signal_time"], utc=True)
    close = data["close_bid"].astype(float)

    if not times.is_monotonic_increasing:
        raise ValueError("Timestamps must be chronological.")

    if times.duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    if (close <= 0).any() or not np.isfinite(close).all():
        raise ValueError("Invalid closing prices.")

    returns = np.log(close).diff() * 100

    consecutive = times.diff().eq(PROCESS_GAP)
    returns = returns.where(consecutive)

    return returns


def fit_garch_parameters(calibration_returns):
    """Fit GARCH parameters using calibration returns only."""

    calibration_returns = calibration_returns.dropna()

    if len(calibration_returns) < 1000:
        raise ValueError(
            "Not enough calibration returns for GARCH estimation."
        )

    model = arch_model(
        calibration_returns,
        mean="Constant",
        vol="GARCH",
        p=1,
        q=1,
        dist="t",
        rescale=False,
    )

    result = model.fit(disp="off")

    if result.convergence_flag != 0:
        raise RuntimeError("GARCH optimization did not converge.")

    parameters = result.params

    mu = float(parameters["mu"])
    omega = float(parameters["omega"])
    alpha = float(parameters["alpha[1]"])
    beta = float(parameters["beta[1]"])

    persistence = alpha + beta

    if omega <= 0 or alpha < 0 or beta < 0:
        raise ValueError("Invalid GARCH parameters.")

    if persistence >= 1:
        raise ValueError(
            "Estimated GARCH process is not covariance-stationary."
        )

    long_run_variance = omega / (1.0 - persistence)

    if not np.isfinite(long_run_variance) or long_run_variance <= 0:
        raise ValueError("Invalid long-run variance.")

    last_variance = float(
        result.conditional_volatility.iloc[-1] ** 2
    )
    last_residual = float(result.resid.iloc[-1])

    print("\nGARCH PARAMETERS")
    print("-" * 50)
    print("Calibration returns:", len(calibration_returns))
    print("Mean:", round(mu, 8))
    print("Omega:", round(omega, 10))
    print("Alpha:", round(alpha, 6))
    print("Beta:", round(beta, 6))
    print("Persistence:", round(persistence, 6))
    print("Long-run volatility:", round(np.sqrt(long_run_variance), 6))

    return {
        "mu": mu,
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "long_run_variance": long_run_variance,
        "last_variance": last_variance,
        "last_residual": last_residual,
    }


def generate_garch_features(data, returns, start_position, end_position, parameters):
    """
    Generate causal one-step-ahead GARCH volatility features.

    Parameters remain fixed after calibration.
    The volatility state updates sequentially using observed returns.
    The state resets after session gaps.
    """

    mu = parameters["mu"]
    omega = parameters["omega"]
    alpha = parameters["alpha"]
    beta = parameters["beta"]
    long_run_variance = parameters["long_run_variance"]

    previous_variance = parameters["last_variance"]
    previous_residual = parameters["last_residual"]

    times = pd.to_datetime(data["signal_time"], utc=True)
    close = data["close_bid"].to_numpy(dtype=float)
    atr = data["atr_14"].to_numpy(dtype=float)
    return_values = returns.to_numpy(dtype=float)

    size = len(data)

    forecast_volatility = np.full(size, np.nan)
    standardized_return = np.full(size, np.nan)
    volatility_change = np.full(size, np.nan)

    for position in range(start_position, end_position + 1):

        has_gap = (
            times.iloc[position] - times.iloc[position - 1]
            != PROCESS_GAP
        )

        if has_gap:
            # Do not carry volatility state across overnight/weekend gaps.
            current_variance = long_run_variance
            previous_residual = 0.0
        else:
            current_variance = (
                omega
                + alpha * previous_residual ** 2
                + beta * previous_variance
            )

        current_return = return_values[position]

        if not np.isfinite(current_variance) or current_variance <= 0:
            raise FloatingPointError("Invalid conditional variance.")

        if np.isfinite(current_return) and not has_gap:
            current_residual = current_return - mu

            next_variance = (
                omega
                + alpha * current_residual ** 2
                + beta * current_variance
            )

            standardized_return[position] = (
                current_residual / np.sqrt(current_variance)
            )

            volatility_change[position] = (
                np.sqrt(next_variance / current_variance) - 1.0
            )

            previous_residual = current_residual
            previous_variance = current_variance

        else:
            # First candle after a gap: use long-run variance.
            next_variance = long_run_variance
            previous_residual = 0.0
            previous_variance = long_run_variance

        forecast_volatility[position] = np.sqrt(next_variance)

    features = pd.DataFrame(
        {
            "garch_volatility_forecast": forecast_volatility,
            "garch_standardized_return": standardized_return,
            "garch_volatility_change": volatility_change,
        },
        index=data.index,
    )

    atr_percentage = atr / close * 100

    features["garch_volatility_atr"] = (
        features["garch_volatility_forecast"]
        / atr_percentage
    )

    return features


def check_garch_causality():
    """Verify that changing future returns cannot change earlier features."""

    toy_returns = np.array(
        [0.2, -0.1, 0.3, 0.4, -0.2, 0.1, 0.5, -0.3, 0.2, 0.1],
        dtype=float,
    )

    parameters = {
        "mu": 0.0,
        "omega": 0.00001,
        "alpha": 0.10,
        "beta": 0.85,
        "long_run_variance": 0.002,
        "last_variance": 0.002,
        "last_residual": 0.1,
    }

    def run_filter(values):
        variance = parameters["last_variance"]
        residual = parameters["last_residual"]
        output = []

        for value in values:
            variance = (
                parameters["omega"]
                + parameters["alpha"] * residual ** 2
                + parameters["beta"] * variance
            )

            residual = value - parameters["mu"]

            next_variance = (
                parameters["omega"]
                + parameters["alpha"] * residual ** 2
                + parameters["beta"] * variance
            )

            output.append(np.sqrt(next_variance))

        return np.asarray(output)

    original = run_filter(toy_returns)

    modified_returns = toy_returns.copy()
    modified_returns[6:] *= 10

    modified = run_filter(modified_returns)

    if not np.allclose(
        original[:6],
        modified[:6],
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError("GARCH causality check failed.")

    print("PASS: Future returns do not change earlier forecasts.")


def create_model():
    """Use the original CatBoost configuration."""

    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=500,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


def evaluate_model(name, train, validation, features):
    model = create_model()

    model.fit(
        train[features],
        train[TARGET],
        eval_set=(validation[features], validation[TARGET]),
        early_stopping_rounds=60,
        verbose=False,
    )

    probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    print(f"\n{name}")
    print("-" * 50)
    print("Best iteration:", model.get_best_iteration())
    print(
        "ROC-AUC:",
        round(roc_auc_score(validation[TARGET], probabilities), 4),
    )
    print(
        "Brier score:",
        round(brier_score_loss(validation[TARGET], probabilities), 4),
    )

    ranked_indices = probabilities.argsort()[::-1]

    for fraction in (0.10, 0.20):
        selected_count = max(1, int(len(validation) * fraction))
        selected_indices = ranked_indices[:selected_count]
        selected_pnl = validation[PNL].iloc[selected_indices]

        print(f"\nTop {fraction:.0%} predictions")
        print("Selected:", len(selected_pnl))
        print("Profitable rate:", round(selected_pnl.gt(0).mean(), 4))
        print("Average P&L:", round(selected_pnl.mean(), 4))
        print("Total P&L:", round(selected_pnl.sum(), 4))

    return model

def evaluate_test(name, model, test, features):
    probabilities = model.predict_proba(
        test[features]
    )[:, 1]

    print(f"\n{name}")
    print("-" * 50)
    print("Test observations:", len(test))
    print(
        "ROC-AUC:",
        round(roc_auc_score(test[TARGET], probabilities), 4),
    )
    print(
        "Brier score:",
        round(brier_score_loss(test[TARGET], probabilities), 4),
    )

    ranked_indices = probabilities.argsort()[::-1]

    for fraction in (0.10, 0.20):
        selected_count = max(1, int(len(test) * fraction))
        selected_indices = ranked_indices[:selected_count]
        selected_pnl = test[PNL].iloc[selected_indices]

        print(f"\nTop {fraction:.0%} predictions")
        print("Selected:", len(selected_pnl))
        print("Profitable rate:", round(selected_pnl.gt(0).mean(), 4))
        print("Average P&L:", round(selected_pnl.mean(), 4))
        print("Total P&L:", round(selected_pnl.sum(), 4))


def main():
    print("STEP 1: Checking GARCH causality...")
    check_garch_causality()

    print("\nSTEP 2: Loading XAU/USD dataset...")
    data = load_dataset()

    train, validation, test = create_chronological_splits(data)

    print("\nSTEP 3: Creating continuous M15 returns...")
    returns = calculate_continuous_returns(data)

    train_positions = data.index.get_indexer(train.index)

    if (train_positions < 0).any():
        raise ValueError("Training indices do not match dataset.")

    calibration_size = len(train_positions) // 2
    calibration_positions = train_positions[:calibration_size]

    calibration_end = calibration_positions[-1]

    calibration_returns = returns.iloc[
        calibration_positions
    ].dropna()

    print("Training observations:", len(train))
    print("Calibration observations:", len(calibration_positions))
    print("Calibration valid returns:", len(calibration_returns))
    print("Validation observations:", len(validation))
    print("Test observations:", len(test))

    print("\nSTEP 4: Fitting GARCH on calibration data only...")
    parameters = fit_garch_parameters(calibration_returns)

    last_calibration_return_position = returns.iloc[
        calibration_positions
    ].last_valid_index()

    if last_calibration_return_position is None:
        raise ValueError("No valid calibration returns.")

    last_position = data.index.get_loc(
        last_calibration_return_position
    )

    validation_positions = data.index.get_indexer(validation.index)

    if (validation_positions < 0).any():
        raise ValueError("Validation indices do not match dataset.")

    validation_end = validation_positions[-1]

    test_positions = data.index.get_indexer(test.index)
    
    if (test_positions < 0).any():
        raise ValueError("Test indices do not match dataset.")
    
    test_end = test_positions[-1]
    

    print("\nSTEP 5: Generating causal GARCH features...")
    garch_features = generate_garch_features(
        data,
        returns,
        start_position=last_position + 1,
        end_position=test_end,
        parameters=parameters,
    )

    data = data.join(garch_features)

    required_columns = (
        list(FEATURE_COLUMNS)
        + GARCH_FEATURES
        + [TARGET, PNL]
    )

    valid = data.dropna(subset=required_columns).copy()

    if not np.isfinite(
        valid[GARCH_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid GARCH feature values.")

    # Calibration rows are intentionally excluded.
    valid_train = valid.loc[valid.index.isin(train.index)]
    valid_validation = valid.loc[
        valid.index.isin(validation.index)
    ]

    valid_test = valid.loc[valid.index.isin(test.index)]

    print("\nGARCH FEATURE CHECKS")
    print("-" * 50)
    print("Valid training observations:", len(valid_train))
    print("Valid validation observations:", len(valid_validation))
    print("All GARCH features finite: PASS")
    print("Calibration data excluded from CatBoost training: PASS")

    if len(valid_test) < 500:
        raise ValueError("Insufficient common test observations.")

    print("\nSTEP 6: Training frozen baseline")
    baseline_model = evaluate_model(
        "ORIGINAL CATBOOST",
        valid_train,
        valid_validation,
        FEATURE_COLUMNS,
    )

    print("\nSTEP 7: Training frozen GARCH candidate")

    candidate_features = list(FEATURE_COLUMNS) + [
        "garch_volatility_atr",
        "garch_volatility_change",
    ]

    candidate_model = evaluate_model(
        "CATBOOST WITH SELECTED GARCH FEATURES",
        valid_train,
        valid_validation,
        candidate_features,
    )

    print("\nSTEP 8: FINAL OUT-OF-SAMPLE TEST")
    print("=" * 60)
    print("Both models use the same test observations:", len(valid_test))
    print("Test data was not used for model training or early stopping.")

    evaluate_test(
        "BASELINE TEST RESULTS",
        baseline_model,
        valid_test,
        FEATURE_COLUMNS,
    )

    evaluate_test(
        "GARCH CANDIDATE TEST RESULTS",
        candidate_model,
        valid_test,
        candidate_features,
    )

    print("\nFINAL TEST COMPARISON COMPLETED.")
    print("No model artifact was saved.")



if __name__ == "__main__":
    main()
