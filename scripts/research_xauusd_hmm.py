
import numpy as np
import pandas as pd

from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

from scripts.train_xauusd_baseline import (
    create_chronological_splits,
    load_dataset,
)
from globaltrade.data.market_data import (
    align_bid_ask,
    load_dukascopy_parquet,
    resample_to_m15,
)


TIMEFRAME = pd.Timedelta(minutes=15)
N_STATES = 3
ROLLING_VOL_WINDOW = 16


def get_sequence_lengths(times):
    """Return lengths of continuous 15-minute observation sequences."""

    times = pd.Series(times).reset_index(drop=True)

    if times.empty:
        return []

    gaps = times.diff().ne(TIMEFRAME)
    sequence_ids = gaps.cumsum()

    return (
        times.groupby(sequence_ids, sort=False)
        .size()
        .tolist()
    )


def filter_states(
    model,
    observations,
    times,
    initial_probability=None,
    previous_time=None,
):
    """
    Calculate causal HMM state probabilities.

    Each probability uses only the current and previous observations.
    A time gap starts a new independent sequence.
    """

    observations = np.asarray(observations, dtype=float)
    times = pd.Series(times).reset_index(drop=True)

    if len(observations) != len(times):
        raise ValueError(
            "Observation count and timestamp count do not match."
        )

    if len(observations) == 0:
        return np.empty((0, model.n_components))

    if not np.isfinite(observations).all():
        raise ValueError("HMM observations contain non-finite values.")

    # Calculate emission probabilities in log space.
    # This avoids numerical underflow.
    log_emissions = model._compute_log_likelihood(observations)

    log_start = np.log(
        np.maximum(model.startprob_, 1e-300)
    )

    log_transition = np.log(
        np.maximum(model.transmat_, 1e-300)
    )

    probabilities = []
    previous_log_probability = None

    for i in range(len(observations)):

        current_time = times.iloc[i]

        if i == 0:
            can_continue = (
                initial_probability is not None
                and previous_time is not None
                and current_time - previous_time == TIMEFRAME
            )

            if can_continue:
                initial_probability = np.asarray(
                    initial_probability,
                    dtype=float,
                )

                if initial_probability.shape != (model.n_components,):
                    raise ValueError(
                        "Initial state probability has an invalid shape."
                    )

                initial_probability = np.maximum(
                    initial_probability,
                    1e-300,
                )

                initial_probability /= initial_probability.sum()

                previous_log_probability = np.log(
                    initial_probability
                )

                predicted = logsumexp(
                    previous_log_probability[:, None]
                    + log_transition,
                    axis=0,
                )

                log_probability = predicted + log_emissions[i]

            else:
                log_probability = (
                    log_start + log_emissions[i]
                )

        else:
            time_gap = current_time - times.iloc[i - 1]

            if time_gap != TIMEFRAME:
                # A market-data gap starts a new sequence.
                log_probability = (
                    log_start + log_emissions[i]
                )

            else:
                predicted = logsumexp(
                    previous_log_probability[:, None]
                    + log_transition,
                    axis=0,
                )

                log_probability = (
                    predicted + log_emissions[i]
                )

        # Normalize the state probabilities.
        log_probability -= logsumexp(log_probability)

        previous_log_probability = log_probability

        probabilities.append(
            np.exp(log_probability)
        )

    return np.asarray(probabilities)


def build_hmm_observations(m15):
    """Build returns and rolling volatility without crossing market gaps."""

    m15 = m15.sort_values("time").reset_index(drop=True).copy()

    if m15["time"].isna().any():
        raise ValueError("M15 data contains missing timestamps.")

    if m15["time"].duplicated().any():
        raise ValueError("M15 data contains duplicate timestamps.")

    if not m15["time"].is_monotonic_increasing:
        raise ValueError("M15 data is not chronological.")

    if (m15["close_bid"] <= 0).any():
        raise ValueError("M15 data contains non-positive closing prices.")

    # Identify continuous sequences.
    m15["time_diff"] = m15["time"].diff()

    m15["sequence_id"] = (
        m15["time_diff"] != TIMEFRAME
    ).cumsum()

    # Calculate returns only between consecutive M15 candles.
    m15["log_return_pct"] = (
        m15.groupby("sequence_id", sort=False)["close_bid"]
        .transform(
            lambda prices: np.log(prices).diff() * 100
        )
    )

    # Calculate rolling volatility separately inside each sequence.
    m15["rolling_vol_16"] = (
        m15.groupby("sequence_id", sort=False)["log_return_pct"]
        .transform(
            lambda returns: returns.rolling(
                window=ROLLING_VOL_WINDOW,
                min_periods=ROLLING_VOL_WINDOW,
            ).std()
        )
    )

    observations = m15[
        [
            "time",
            "log_return_pct",
            "rolling_vol_16",
        ]
    ].dropna().reset_index(drop=True)

    feature_columns = [
        "log_return_pct",
        "rolling_vol_16",
    ]

    if observations.empty:
        raise ValueError("No usable HMM observations were generated.")

    if not np.isfinite(
        observations[feature_columns].to_numpy()
    ).all():
        raise ValueError("HMM observations contain non-finite values.")

    return observations, feature_columns


def main():

    print("STEP 1: Loading the full M15 price history...")

    bid, ask = load_dukascopy_parquet()

    market = align_bid_ask(bid, ask)

    m15 = resample_to_m15(market)

    m15 = m15.sort_values("time").reset_index(drop=True)

    print("Complete M15 candles:", len(m15))

    print("\nSTEP 2: Building gap-aware HMM observations...")

    observations, feature_columns = build_hmm_observations(m15)

    print("Usable observations:", len(observations))

    print("\nSTEP 3: Establishing chronological boundaries...")

    dataset = load_dataset()

    train, validation, _ = create_chronological_splits(dataset)

    training_end = train["signal_time"].max()
    validation_end = validation["signal_time"].max()

    training_data = observations[
        observations["time"] <= training_end
    ].copy()

    post_training_data = observations[
        (observations["time"] > training_end)
        & (observations["time"] <= validation_end)
    ].copy()

    validation_times = set(validation["signal_time"])

    print("HMM training observations:", len(training_data))
    print("Post-training observations:", len(post_training_data))

    if training_data.empty or post_training_data.empty:
        raise ValueError(
            "Training or post-training observations are empty."
        )

    print("\nSTEP 4: Scaling observations using training data only...")

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        training_data[feature_columns]
    )

    X_post_training = scaler.transform(
        post_training_data[feature_columns]
    )

    sequence_lengths = get_sequence_lengths(
        training_data["time"]
    )

    if sum(sequence_lengths) != len(X_train):
        raise ValueError(
            "HMM training sequence lengths do not match."
        )

    print("Training sequences:", len(sequence_lengths))

    print("\nSTEP 5: Training the three-state Gaussian HMM...")

    model = GaussianHMM(
        n_components=N_STATES,
        covariance_type="diag",
        n_iter=200,
        tol=0.001,
        min_covar=0.001,
        random_state=42,
        verbose=False,
    )

    model.fit(
        X_train,
        lengths=sequence_lengths,
    )

    print("Converged:", model.monitor_.converged)
    print("Training iterations:", model.monitor_.iter)

    print("\nSTEP 6: Filtering training and validation states...")

    training_probabilities = filter_states(
        model,
        X_train,
        training_data["time"],
    )

    last_training_probability = training_probabilities[-1]

    validation_probabilities = filter_states(
        model,
        X_post_training,
        post_training_data["time"],
        initial_probability=last_training_probability,
        previous_time=training_data["time"].iloc[-1],
    )

    print(
        "Post-training state probabilities:",
        len(validation_probabilities),
    )

    print("\nSTEP 7: Identifying volatility regimes...")

    # Convert standardized emission means back to original units.
    original_means = scaler.inverse_transform(
        model.means_
    )

    # The numerical HMM state IDs have no natural meaning.
    # Rank them by their estimated rolling volatility.
    volatility_order = np.argsort(
        original_means[:, 1]
    )

    state_names = {
        volatility_order[0]: "LOW_VOLATILITY",
        volatility_order[1]: "MEDIUM_VOLATILITY",
        volatility_order[2]: "HIGH_VOLATILITY",
    }

    # Estimate training state occupancy using filtered probabilities.
    training_occupancy = training_probabilities.mean(axis=0)

    print("\nLEARNED STATE CHARACTERISTICS")
    print("-" * 60)

    for state in volatility_order:

        print(
            state_names[state],
            "| Mean return (%):",
            round(original_means[state, 0], 6),
            "| Mean rolling volatility (%):",
            round(original_means[state, 1], 6),
            "| Initial state probability:",
            round(model.startprob_[state], 4),
            "| Training filtered occupancy:",
            round(training_occupancy[state], 4),
        )

    print("\nSTEP 8: Evaluating validation regimes...")

    probability_columns = [
        f"state_probability_{i}"
        for i in range(N_STATES)
    ]

    result = pd.DataFrame(
        validation_probabilities,
        columns=probability_columns,
    )

    result["time"] = (
        post_training_data["time"].to_numpy()
    )

    result["most_likely_state"] = (
        validation_probabilities.argmax(axis=1)
    )

    result["regime"] = result["most_likely_state"].map(
        state_names
    )

    # Find the next return only when the next observation is
    # exactly 15 minutes later.
    next_times = observations["time"].shift(-1)

    next_values = observations["log_return_pct"].shift(-1)

    valid_next_candle = (
        next_times - observations["time"]
        == TIMEFRAME
    )

    next_returns = pd.Series(
        next_values.where(valid_next_candle).to_numpy(),
        index=observations["time"],
    )

    result["next_absolute_return"] = (
        result["time"]
        .map(next_returns.abs())
        .to_numpy()
    )

    # Keep only HMM observations corresponding to labelled
    # validation signals.
    validation_result = result[
        result["time"].isin(validation_times)
    ].copy()

    print(
        "Validation signals:",
        len(validation),
    )

    print(
        "Validation signals with HMM regimes:",
        len(validation_result),
    )

    coverage = len(validation_result) / len(validation)

    print(
        "HMM validation coverage:",
        round(coverage * 100, 2),
        "%",
    )

    if validation_result.empty:
        raise ValueError(
            "No validation signals matched HMM observations."
        )

    print("\nREGIME DISTRIBUTION")
    print("-" * 60)

    print(
        validation_result["regime"]
        .value_counts()
        .to_string()
    )

    print("\nNEXT-CANDLE MOVEMENT BY REGIME")
    print("-" * 60)

    print(
        validation_result.groupby("regime")[
            "next_absolute_return"
        ].agg(
            [
                "count",
                "mean",
                "median",
            ]
        ).round(6)
    )

    print("\nAVERAGE FILTERED STATE PROBABILITIES")
    print("-" * 60)

    average_probabilities = (
        validation_result[probability_columns].mean()
    )

    for state in range(N_STATES):

        print(
            state_names[state],
            ":",
            round(average_probabilities[
                f"state_probability_{state}"
            ], 4),
        )

    print("\nSTEP 9: Comparing short-trading outcomes by regime...")

    short_outcomes = validation[
        [
            "signal_time",
            "short_profitable",
            "short_pnl",
        ]
    ].copy()

    regime_outcomes = validation_result.merge(
        short_outcomes,
        left_on="time",
        right_on="signal_time",
        how="inner",
        validate="one_to_one",
    )

    if regime_outcomes.empty:
        raise ValueError(
            "No validation trading outcomes matched HMM regimes."
        )

    print(
        "Matched validation trades:",
        len(regime_outcomes),
    )

    print(
        "P&L values below are XAU/USD price units, "
        "not account-currency profits."
    )

    print("\nSHORT TRADING OUTCOMES BY VOLATILITY REGIME")
    print("-" * 60)

    regime_summary = (
        regime_outcomes.groupby("regime")
        .agg(
            trades=("short_profitable", "count"),
            profitable_rate=("short_profitable", "mean"),
            average_pnl=("short_pnl", "mean"),
            median_pnl=("short_pnl", "median"),
        )
        .reindex(
            [
                "LOW_VOLATILITY",
                "MEDIUM_VOLATILITY",
                "HIGH_VOLATILITY",
            ]
        )
    )

    print(regime_summary.round(4))

    print("\nOVERALL BASELINE: MATCHED VALIDATION TRADES")
    print("-" * 60)

    matched_baseline = regime_outcomes[
        ["short_profitable", "short_pnl"]
    ]

    print(
        "Trades:",
        len(matched_baseline),
    )

    print(
        "Profitable rate:",
        round(matched_baseline["short_profitable"].mean(), 4),
    )

    print(
        "Average P&L:",
        round(matched_baseline["short_pnl"].mean(), 4),
    )

    print(
        "Median P&L:",
        round(matched_baseline["short_pnl"].median(), 4),
    )

    print("\nOVERALL BASELINE: FULL VALIDATION SET")
    print("-" * 60)

    print(
        "Trades:",
        len(short_outcomes),
    )

    print(
        "Profitable rate:",
        round(short_outcomes["short_profitable"].mean(), 4),
    )

    print(
        "Average P&L:",
        round(short_outcomes["short_pnl"].mean(), 4),
    )

    print(
        "Median P&L:",
        round(short_outcomes["short_pnl"].median(), 4),
    )

    print("\nHMM RESEARCH COMPLETED.")
    print("The test partition was not used.")
    print("CatBoost and existing datasets were not changed.")


if __name__ == "__main__":
    main()
