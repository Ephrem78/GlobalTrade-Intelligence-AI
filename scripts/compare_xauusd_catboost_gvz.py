import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

from scripts.train_xauusd_baseline import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_dataset,
    create_chronological_splits,
)

GVZ_PATH = "data/raw/market_volatility/cboe_gvz_fred.csv"

GVZ_FEATURES = [
    "gvz_level",
    "gvz_change_1d",
    "gvz_zscore_20",
]


def add_gvz_features(data):
    """Attach only GVZ information available before each M15 signal."""

    gvz = pd.read_csv(GVZ_PATH, parse_dates=["observation_date"])

    gvz["GVZCLS"] = pd.to_numeric(gvz["GVZCLS"], errors="coerce")
    gvz = gvz.dropna(subset=["GVZCLS"]).sort_values("observation_date")

    if gvz["observation_date"].duplicated().any():
        raise ValueError("Duplicate GVZ observation dates found.")

    gvz["gvz_change_1d"] = gvz["GVZCLS"].pct_change()

    historical_mean = gvz["GVZCLS"].rolling(20).mean()
    historical_std = gvz["GVZCLS"].rolling(20).std()

    gvz["gvz_zscore_20"] = (
        gvz["GVZCLS"] - historical_mean
    ) / historical_std

    gvz = gvz.rename(columns={"GVZCLS": "gvz_level"})

    # A daily closing observation becomes available the following day.
    gvz["available_date"] = (
        gvz["observation_date"] + pd.Timedelta(days=1)
    )

    gvz = gvz.dropna(subset=GVZ_FEATURES)

    data = data.copy()

    data["signal_date"] = (
        pd.to_datetime(data["signal_time"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
        .dt.normalize()
    )

    data = data.sort_values("signal_date")

    data = pd.merge_asof(
        data,
        gvz[["available_date", "observation_date"] + GVZ_FEATURES],
        left_on="signal_date",
        right_on="available_date",
        direction="backward",
    )

    if data[GVZ_FEATURES].isna().any().any():
        raise ValueError("Missing GVZ features after time alignment.")

    if not (data["observation_date"] < data["signal_date"]).all():
        raise ValueError("GVZ availability leakage detected.")

    data = data.drop(
        columns=["signal_date", "available_date", "observation_date"]
    )

    return data.sort_values("signal_time").reset_index(drop=True)


def train_model(train, validation, features, target):
    model = CatBoostClassifier(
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

    model.fit(
        train[features],
        train[target],
        eval_set=(validation[features], validation[target]),
        early_stopping_rounds=60,
        verbose=False,
    )

    probabilities = model.predict_proba(validation[features])[:, 1]

    print("Best iteration:", model.get_best_iteration())
    print("ROC-AUC:", round(roc_auc_score(
        validation[target], probabilities
    ), 4))
    print("Brier score:", round(brier_score_loss(
        validation[target], probabilities
    ), 4))

    for fraction in (0.10, 0.20):
        count = max(1, int(len(validation) * fraction))
        indices = probabilities.argsort()[::-1][:count]
        pnl = validation["short_pnl"].iloc[indices]

        print(f"Top {fraction:.0%}:")
        print("  Selected:", len(pnl))
        print("  Profitable rate:", round((pnl > 0).mean(), 4))
        print("  Average P&L:", round(pnl.mean(), 4))
        print("  Total P&L:", round(pnl.sum(), 4))

    return model


def main():
    print("Loading original dataset...")
    data = load_dataset()

    print("Adding historical GVZ features...")
    data = add_gvz_features(data)

    target = TARGET_COLUMNS["short"]

    # Both models use exactly the same observations and partitions.
    train, validation, _ = create_chronological_splits(data)

    print("\nTraining baseline model: original nine features")
    baseline = train_model(
        train, validation, FEATURE_COLUMNS, target
    )

    print("\nTraining GVZ model: original nine plus three GVZ features")
    gvz_model = train_model(
        train, validation, FEATURE_COLUMNS + GVZ_FEATURES, target
    )

    print("\nEXPERIMENT COMPLETED")
    print("Baseline and GVZ models used the same training and validation rows.")
    print("The test partition was not used.")
    print("No original model artifact was overwritten.")


if __name__ == "__main__":
    main()
