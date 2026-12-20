
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    create_chronological_splits,
    load_dataset,
)

from scripts.research_xauusd_hmm import (
    N_STATES,
    build_hmm_observations,
    filter_states,
    get_sequence_lengths,
)

from globaltrade.data.market_data import (
    align_bid_ask,
    load_dukascopy_parquet,
    resample_to_m15,
)


MODEL_PATH = (
    "artifacts/models/xauusd_short_catboost_4r.joblib"
)

HMM_FEATURE_COLUMNS = [
    "p_low_volatility",
    "p_medium_volatility",
    "p_high_volatility",
]

TARGET_COLUMN = TARGET_COLUMNS["short"]
PNL_COLUMN = "short_pnl"


def train_hmm_features(train, validation):
    """Train the HMM on training data and create causal state features."""

    print("\nSTEP 1: Loading M15 market data...")

    bid, ask = load_dukascopy_parquet()
    market = align_bid_ask(bid, ask)
    m15 = resample_to_m15(market)

    print("Complete M15 candles:", len(m15))

    print("\nSTEP 2: Building gap-aware HMM observations...")

    observations, feature_columns = build_hmm_observations(m15)

    training_end = train["signal_time"].max()
    validation_end = validation["signal_time"].max()

    hmm_train = observations[
        observations["time"] <= training_end
    ].copy()

    hmm_post_training = observations[
        (observations["time"] > training_end)
        & (observations["time"] <= validation_end)
    ].copy()

    if hmm_train.empty or hmm_post_training.empty:
        raise ValueError("HMM training or validation data is empty.")

    print("HMM training observations:", len(hmm_train))
    print("Post-training observations:", len(hmm_post_training))

    print("\nSTEP 3: Scaling HMM observations...")

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        hmm_train[feature_columns]
    )

    X_post_training = scaler.transform(
        hmm_post_training[feature_columns]
    )

    sequence_lengths = get_sequence_lengths(
        hmm_train["time"]
    )

    if sum(sequence_lengths) != len(X_train):
        raise ValueError("HMM sequence lengths do not match.")

    print("Training sequences:", len(sequence_lengths))

    print("\nSTEP 4: Fitting the three-state HMM...")

    hmm = GaussianHMM(
        n_components=N_STATES,
        covariance_type="diag",
        n_iter=200,
        tol=0.001,
        min_covar=0.001,
        random_state=42,
        verbose=False,
    )

    hmm.fit(
        X_train,
        lengths=sequence_lengths,
    )

    print("HMM converged:", hmm.monitor_.converged)
    print("HMM iterations:", hmm.monitor_.iter)

    print("\nSTEP 5: Calculating causal state probabilities...")

    # Filter training observations in chronological order.
    train_probabilities = filter_states(
        hmm,
        X_train,
        hmm_train["time"],
    )

    last_train_probability = train_probabilities[-1]

    # Continue into the validation period.
    # A time gap automatically starts a new HMM sequence.
    validation_probabilities = filter_states(
        hmm,
        X_post_training,
        hmm_post_training["time"],
        initial_probability=last_train_probability,
        previous_time=hmm_train["time"].iloc[-1],
    )

    # Identify the state with the lowest, middle and highest
    # estimated rolling volatility.
    original_means = scaler.inverse_transform(hmm.means_)

    volatility_order = np.argsort(original_means[:, 1])

    low_state = volatility_order[0]
    medium_state = volatility_order[1]
    high_state = volatility_order[2]

    print("\nHMM VOLATILITY STATE MAPPING")
    print("Low volatility state:", low_state)
    print("Medium volatility state:", medium_state)
    print("High volatility state:", high_state)

    def create_probability_frame(times, probabilities):
        """Create named HMM probability features."""

        return pd.DataFrame({
            "signal_time": pd.Series(times).reset_index(drop=True),
            "p_low_volatility": probabilities[:, low_state],
            "p_medium_volatility": probabilities[:, medium_state],
            "p_high_volatility": probabilities[:, high_state],
        })

    training_features = create_probability_frame(
        hmm_train["time"],
        train_probabilities,
    )

    validation_features = create_probability_frame(
        hmm_post_training["time"],
        validation_probabilities,
    )

    hmm_features = pd.concat(
        [training_features, validation_features],
        ignore_index=True,
    )

    if hmm_features["signal_time"].duplicated().any():
        raise ValueError("Duplicate HMM feature timestamps found.")

    probability_sums = hmm_features[
        HMM_FEATURE_COLUMNS
    ].sum(axis=1)

    if not np.allclose(probability_sums, 1.0, atol=1e-6):
        raise ValueError("HMM state probabilities do not sum to one.")

    return hmm_features


def match_observations(data, hmm_features, partition_name):
    """Match supervised observations to their HMM probabilities."""

    matched = data.merge(
        hmm_features,
        on="signal_time",
        how="inner",
        validate="one_to_one",
    )

    matched = matched.sort_values(
        "signal_time"
    ).reset_index(drop=True)

    coverage = len(matched) / len(data)

    print(
        f"{partition_name} HMM coverage:",
        f"{coverage:.2%}",
        f"({len(matched)} / {len(data)})",
    )

    if matched.empty:
        raise ValueError(
            f"No matched observations in {partition_name}."
        )

    if matched[
        FEATURE_COLUMNS + HMM_FEATURE_COLUMNS
    ].isna().any().any():
        raise ValueError(
            f"Missing features in {partition_name}."
        )

    if matched[TARGET_COLUMN].nunique() != 2:
        raise ValueError(
            f"{partition_name} does not contain both target classes."
        )

    return matched


def evaluate_model(model, data, feature_columns, model_name):
    """Evaluate one model on the same validation observations."""

    X = data[feature_columns]
    y = data[TARGET_COLUMN].astype(int).reset_index(drop=True)

    probabilities = model.predict_proba(X)[:, 1]

    auc = roc_auc_score(y, probabilities)
    brier = brier_score_loss(y, probabilities)

    selected_count = max(
        1,
        int(len(data) * 0.20),
    )

    ranked_indices = np.argsort(probabilities)[::-1]

    selected_indices = ranked_indices[:selected_count]

    selected = data.iloc[selected_indices]

    average_pnl = selected[PNL_COLUMN].mean()
    total_pnl = selected[PNL_COLUMN].sum()
    profitable_rate = (
        selected[PNL_COLUMN] > 0
    ).mean()

    return {
        "model": model_name,
        "roc_auc": auc,
        "brier": brier,
        "top20_count": selected_count,
        "top20_profitable_rate": profitable_rate,
        "top20_average_pnl": average_pnl,
        "top20_total_pnl": total_pnl,
    }


def main():

    print("=" * 65)
    print("CATBOOST A/B EXPERIMENT: ORIGINAL FEATURES VS HMM FEATURES")
    print("=" * 65)

    print("\nSTEP 1: Loading the original CatBoost artifact...")

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):
        raise ValueError("Unexpected CatBoost artifact format.")

    if artifact.get("target") != TARGET_COLUMN:
        raise ValueError("CatBoost artifact has the wrong target.")

    if artifact.get("features") != FEATURE_COLUMNS:
        raise ValueError(
            "Stored CatBoost features do not match current features."
        )

    original_model = artifact["model"]

    catboost_parameters = original_model.get_params()

    print("Model:", type(original_model).__name__)
    print("Iterations:", catboost_parameters["iterations"])
    print("Learning rate:", catboost_parameters["learning_rate"])
    print("Depth:", catboost_parameters["depth"])
    print("L2 regularization:", catboost_parameters["l2_leaf_reg"])

    print("\nSTEP 2: Loading the supervised dataset...")

    dataset = load_dataset()

    train, validation, _ = create_chronological_splits(dataset)

    print("Original training rows:", len(train))
    print("Original validation rows:", len(validation))

    print("\nSTEP 3: Generating HMM probability features...")

    hmm_features = train_hmm_features(
        train,
        validation,
    )

    print("Generated HMM feature rows:", len(hmm_features))

    print("\nSTEP 4: Matching identical training and validation rows...")

    train_matched = match_observations(
        train,
        hmm_features,
        "Training",
    )

    validation_matched = match_observations(
        validation,
        hmm_features,
        "Validation",
    )

    print("\nCONTROLLED DATASET SIZES")
    print("Training:", len(train_matched))
    print("Validation:", len(validation_matched))

    print("\nSTEP 5: Training Model A — Original CatBoost...")

    model_a = CatBoostClassifier(
        **catboost_parameters
    )

    model_a.fit(
        train_matched[FEATURE_COLUMNS],
        train_matched[TARGET_COLUMN].astype(int),
    )

    print("Model A training completed.")

    print("\nSTEP 6: Training Model B — CatBoost + HMM...")

    combined_features = (
        FEATURE_COLUMNS + HMM_FEATURE_COLUMNS
    )

    model_b = CatBoostClassifier(
        **catboost_parameters
    )

    model_b.fit(
        train_matched[combined_features],
        train_matched[TARGET_COLUMN].astype(int),
    )

    print("Model B training completed.")

    print("\nSTEP 7: Evaluating both models on identical validation rows...")

    results = []

    results.append(
        evaluate_model(
            model_a,
            validation_matched,
            FEATURE_COLUMNS,
            "A: Original CatBoost",
        )
    )

    results.append(
        evaluate_model(
            model_b,
            validation_matched,
            combined_features,
            "B: CatBoost + HMM",
        )
    )

    comparison = pd.DataFrame(results).set_index("model")

    print("\nFINAL A/B COMPARISON")
    print("=" * 65)
    print(comparison.round(6).to_string())

    print("\nMODEL B MINUS MODEL A")
    print("=" * 65)

    for metric in [
        "roc_auc",
        "brier",
        "top20_profitable_rate",
        "top20_average_pnl",
        "top20_total_pnl",
    ]:
        difference = (
            comparison.loc["B: CatBoost + HMM", metric]
            - comparison.loc["A: Original CatBoost", metric]
        )

        print(f"{metric}: {difference:+.6f}")

    print("\nEXPERIMENT COMPLETED.")
    print("Both models used identical training observations.")
    print("Both models used identical validation observations.")
    print("The test partition was not evaluated.")
    print("Existing datasets and model artifacts were not modified.")


if __name__ == "__main__":
    main()
