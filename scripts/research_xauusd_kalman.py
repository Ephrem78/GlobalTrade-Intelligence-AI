import numpy as np
import pandas as pd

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

KALMAN_FEATURES = [
    "kalman_trend_atr",
    "kalman_price_deviation_atr",
    "kalman_trend_change_atr",
    "kalman_uncertainty_atr",
]

# Fixed research parameters.
# These are initial settings, not optimized parameters.
PROCESS_VARIANCE = 1e-7
MEASUREMENT_VARIANCE = 1e-6

# Ignore the first eight observations after each session reset.
WARMUP_BARS = 8


def kalman_filter_segment(log_prices):
    """
    Estimate the hidden price level and trend.

    State:
        state[0] = estimated log-price level
        state[1] = estimated log-price trend per M15 candle

    Observation:
        observed log-price

    This is a causal filter.
    It never uses future observations.
    """

    observations = np.asarray(log_prices, dtype=np.float64)

    if observations.ndim != 1:
        raise ValueError("Log prices must be one-dimensional.")

    if len(observations) == 0:
        raise ValueError("Cannot filter an empty price sequence.")

    if not np.isfinite(observations).all():
        raise ValueError("Log prices contain invalid values.")

    transition = np.array(
        [
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )

    observation_matrix = np.array(
        [1.0, 0.0],
        dtype=np.float64,
    )

    process_covariance = PROCESS_VARIANCE * np.array(
        [
            [1.0 / 3.0, 1.0 / 2.0],
            [1.0 / 2.0, 1.0],
        ],
        dtype=np.float64,
    )

    measurement_variance = MEASUREMENT_VARIANCE

    identity = np.eye(2, dtype=np.float64)

    # Initial state: first observed price and zero initial trend.
    state = np.array(
        [observations[0], 0.0],
        dtype=np.float64,
    )

    covariance = np.diag(
        [
            measurement_variance * 10.0,
            PROCESS_VARIANCE * 10.0,
        ]
    )

    estimated_level = np.empty(len(observations))
    estimated_trend = np.empty(len(observations))
    estimated_uncertainty = np.empty(len(observations))

    estimated_level[0] = state[0]
    estimated_trend[0] = state[1]
    estimated_uncertainty[0] = np.sqrt(covariance[0, 0])

    for index in range(1, len(observations)):

        # STEP 1: Predict the next hidden state.
        predicted_state = transition @ state

        predicted_covariance = (
            transition
            @ covariance
            @ transition.T
            + process_covariance
        )

        # STEP 2: Compare prediction with the observed price.
        innovation = (
            observations[index]
            - observation_matrix @ predicted_state
        )

        innovation_variance = (
            observation_matrix
            @ predicted_covariance
            @ observation_matrix.T
            + measurement_variance
        )

        # STEP 3: Calculate how much the observation should
        # change our previous estimate.
        kalman_gain = (
            predicted_covariance
            @ observation_matrix
            / innovation_variance
        )

        # STEP 4: Update the estimated hidden state.
        state = predicted_state + kalman_gain * innovation

        # STEP 5: Update uncertainty using the Joseph form.
        update_matrix = identity - np.outer(
            kalman_gain,
            observation_matrix,
        )

        covariance = (
            update_matrix
            @ predicted_covariance
            @ update_matrix.T
            + measurement_variance
            * np.outer(kalman_gain, kalman_gain)
        )

        covariance = (
            covariance + covariance.T
        ) / 2.0

        if not np.isfinite(state).all():
            raise FloatingPointError("Invalid Kalman state.")

        if not np.isfinite(covariance).all():
            raise FloatingPointError("Invalid Kalman covariance.")

        if covariance[0, 0] < -1e-12:
            raise FloatingPointError("Negative level variance.")

        estimated_level[index] = state[0]
        estimated_trend[index] = state[1]
        estimated_uncertainty[index] = np.sqrt(
            max(covariance[0, 0], 0.0)
        )

    return (
        estimated_level,
        estimated_trend,
        estimated_uncertainty,
    )


def check_kalman_causality():
    """
    Change future observations and verify that earlier
    Kalman estimates remain unchanged.
    """

    prices = np.array(
        [
            2500.0,
            2501.0,
            2502.0,
            2501.5,
            2503.0,
            2504.0,
            2502.0,
            2505.0,
            2506.0,
            2507.0,
        ],
        dtype=np.float64,
    )

    log_prices = np.log(prices)

    original = kalman_filter_segment(log_prices)

    modified_prices = prices.copy()
    modified_prices[6:] *= 1.05

    modified = kalman_filter_segment(
        np.log(modified_prices)
    )

    cutoff = 6

    for original_output, modified_output in zip(
        original,
        modified,
    ):
        if not np.allclose(
            original_output[:cutoff],
            modified_output[:cutoff],
            rtol=0.0,
            atol=1e-12,
        ):
            raise AssertionError(
                "Kalman causality check failed."
            )

    print("PASS: Future prices do not change earlier estimates.")


def add_kalman_features(data):
    """
    Add causal Kalman features to the M15 dataset.

    The filter resets whenever consecutive observations
    are not exactly 15 minutes apart.
    """

    data = data.copy()

    times = pd.to_datetime(
        data["signal_time"],
        utc=True,
    )

    if not times.is_monotonic_increasing:
        raise ValueError("Dataset timestamps are not ordered.")

    if times.duplicated().any():
        raise ValueError("Duplicate signal timestamps found.")

    close = data["close_bid"].to_numpy(dtype=np.float64)
    atr = data["atr_14"].to_numpy(dtype=np.float64)

    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Invalid closing prices found.")

    if not np.isfinite(atr).all() or (atr <= 0).any():
        raise ValueError("Invalid ATR values found.")

    log_prices = np.log(close)

    # A new session starts after any gap other than 15 minutes.
    session_ids = (
        times.diff()
        .ne(pd.Timedelta(minutes=15))
        .cumsum()
    )

    level = np.full(len(data), np.nan)
    trend = np.full(len(data), np.nan)
    uncertainty = np.full(len(data), np.nan)

    for positions in data.groupby(
        session_ids,
        sort=False,
    ).indices.values():

        positions = np.asarray(positions)

        segment_level, segment_trend, segment_uncertainty = (
            kalman_filter_segment(
                log_prices[positions]
            )
        )

        level[positions] = segment_level
        trend[positions] = segment_trend
        uncertainty[positions] = segment_uncertainty

        # Exclude the initial filter warm-up observations.
        warmup_positions = positions[:WARMUP_BARS]

        level[warmup_positions] = np.nan
        trend[warmup_positions] = np.nan
        uncertainty[warmup_positions] = np.nan

    atr_fraction = atr / close

    # Feature 1: Estimated trend per candle,
    # expressed relative to the current ATR.
    data["kalman_trend_atr"] = (
        trend / atr_fraction
    )

    # Feature 2: Current price distance from the
    # estimated hidden level, expressed in ATR units.
    data["kalman_price_deviation_atr"] = (
        (log_prices - level) / atr_fraction
    )

    # Feature 3: Change in estimated trend,
    # calculated separately inside each session.
    trend_series = pd.Series(
        trend,
        index=data.index,
    )

    trend_change = (
        trend_series.groupby(session_ids)
        .diff()
        .to_numpy()
    )

    data["kalman_trend_change_atr"] = (
        trend_change / atr_fraction
    )

    # Feature 4: Uncertainty of the estimated level,
    # expressed relative to ATR.
    data["kalman_uncertainty_atr"] = (
        uncertainty / atr_fraction
    )

    return data


def create_model():
    """
    Use exactly the CatBoost configuration
    from the existing training script.
    """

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
        eval_set=(
            validation[features],
            validation[TARGET],
        ),
        early_stopping_rounds=60,
        verbose=False,
    )

    probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    print(f"\n{name}")
    print("-" * 55)

    print(
        "Best iteration:",
        model.get_best_iteration(),
    )

    print(
        "ROC-AUC:",
        round(
            roc_auc_score(
                validation[TARGET],
                probabilities,
            ),
            4,
        ),
    )

    print(
        "Brier score:",
        round(
            brier_score_loss(
                validation[TARGET],
                probabilities,
            ),
            4,
        ),
    )

    ranked_indices = probabilities.argsort()[::-1]

    for fraction in (0.10, 0.20):

        selected_count = max(
            1,
            int(len(validation) * fraction),
        )

        selected_indices = ranked_indices[:selected_count]

        selected_pnl = validation[PNL].iloc[
            selected_indices
        ]

        print(f"\nTop {fraction:.0%} predictions")
        print("Selected:", len(selected_pnl))

        print(
            "Profitable rate:",
            round(
                selected_pnl.gt(0).mean(),
                4,
            ),
        )

        print(
            "Average P&L:",
            round(
                selected_pnl.mean(),
                4,
            ),
        )

        print(
            "Total P&L:",
            round(
                selected_pnl.sum(),
                4,
            ),
        )

    return model


def main():

    print("STEP 1: Checking Kalman causality...")
    check_kalman_causality()

    print("\nSTEP 2: Loading original dataset...")
    data = load_dataset()

    print("\nSTEP 3: Calculating Kalman features...")
    data = add_kalman_features(data)

    required_columns = (
        list(FEATURE_COLUMNS)
        + KALMAN_FEATURES
        + [TARGET, PNL]
    )

    valid = data.dropna(
        subset=required_columns
    ).copy()

    if not np.isfinite(
        valid[KALMAN_FEATURES].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Invalid Kalman features detected.")

    print("\nKALMAN FEATURE CHECKS")
    print("-" * 55)
    print("Original observations:", len(data))
    print("Common valid observations:", len(valid))
    print("Removed observations:", len(data) - len(valid))
    print("All Kalman features finite: PASS")

    print("\nSTEP 4: Creating chronological splits...")

    train, validation, test = create_chronological_splits(
        valid
    )

    print("Training observations:", len(train))
    print("Validation observations:", len(validation))
    print("Test observations:", len(test))

    print("\nSTEP 5: Original CatBoost baseline")

    baseline_model = evaluate_model(
        "ORIGINAL CATBOOST",
        train,
        validation,
        FEATURE_COLUMNS,
    )

    print("\nSTEP 6: CatBoost + Kalman features")

    kalman_model = evaluate_model(
        "CATBOOST + KALMAN",
        train,
        validation,
        list(FEATURE_COLUMNS) + KALMAN_FEATURES,
    )

    print("\nEXPERIMENT COMPLETED")
    print("Original training script was not modified.")
    print("Original model artifact was not modified.")
    print("Original dataset was not modified.")
    print("No model artifact was saved.")
    print("The test partition was not evaluated.")


if __name__ == "__main__":
    main()
