import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FRED_DIR = ROOT / "data" / "raw" / "fred"

GOLD_DATASET = (
    ROOT / "data" / "processed" / "xauusd_m15_dataset_4r.parquet"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "xauusd_m15_macro_features.parquet"
)


def load_vintage_history(series_id):
    """Load all normalized vintage records for one FRED series."""
    files = sorted(
        FRED_DIR.glob(
            f"{series_id}_vintage_changes_*_vintage_changes_*.json"
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No normalized vintage files found for {series_id}"
        )

    records = []

    for path in files:
        records.extend(json.loads(path.read_text()))

    history = pd.DataFrame(records)

    required = {
        "observation_date",
        "vintage_date",
        "value",
    }

    if not required.issubset(history.columns):
        raise ValueError(
            f"{series_id}: unexpected vintage record structure"
        )

    history["value"] = pd.to_numeric(
        history["value"],
        errors="coerce",
    )

    history = history.sort_values(
        ["observation_date", "vintage_date"]
    ).reset_index(drop=True)

    if history.duplicated(
        ["observation_date", "vintage_date"]
    ).any():
        raise ValueError(
            f"{series_id}: duplicate observation/vintage pairs"
        )

    return history


def reconstruct_available_value(history, signal_date):
    """
    Reconstruct the latest macro observation available at a signal date.

    A vintage is eligible only when its date is at least two
    calendar days before the signal's UTC calendar date.
    """
    cutoff_date = (
        signal_date - pd.Timedelta(days=2)
    ).strftime("%Y-%m-%d")

    eligible = history[
        history["vintage_date"] <= cutoff_date
    ]

    if eligible.empty:
        return None

    # Select the latest known revision for each observation date.
    snapshot = (
        eligible
        .sort_values(["observation_date", "vintage_date"])
        .drop_duplicates("observation_date", keep="last")
    )

    # Apply missing values AFTER selecting the latest revision.
    # This prevents an older value from surviving a later missing revision.
    snapshot = (
        snapshot
        .dropna(subset=["value"])
        .sort_values("observation_date")
    )

    if snapshot.empty:
        return None

    current = snapshot.iloc[-1]

    previous_value = None

    if len(snapshot) >= 2:
        previous_value = float(snapshot.iloc[-2]["value"])

    observation_date = pd.Timestamp(
        current["observation_date"],
        tz="UTC",
    )

    age_days = (
        signal_date - observation_date
    ).days

    return {
        "value": float(current["value"]),
        "previous_value": previous_value,
        "observation_date": current["observation_date"],
        "vintage_date": current["vintage_date"],
        "age_days": age_days,
    }


def build_macro_features():
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "Refusing to overwrite it."
        )

    if not GOLD_DATASET.exists():
        raise FileNotFoundError(GOLD_DATASET)

    gold = pd.read_parquet(GOLD_DATASET)

    if "signal_time" not in gold.columns:
        raise ValueError(
            "Gold dataset does not contain signal_time"
        )

    if gold["signal_time"].duplicated().any():
        raise ValueError(
            "Gold dataset contains duplicate signal_time values"
        )

    signal_times = pd.to_datetime(
        gold["signal_time"],
        utc=True,
    )

    signal_dates = signal_times.dt.normalize()

    real_yield_history = load_vintage_history("DFII10")
    dollar_history = load_vintage_history("DTWEXBGS")

    print("Gold rows:", len(gold))
    print("Unique UTC signal dates:", signal_dates.nunique())
    print("DFII10 vintage records:", len(real_yield_history))
    print("DTWEXBGS vintage records:", len(dollar_history))

    # Reconstruct once per UTC signal date, then map to all M15 rows.
    unique_dates = sorted(signal_dates.unique())

    daily_features = {}

    for signal_date in unique_dates:
        real_yield = reconstruct_available_value(
            real_yield_history,
            signal_date,
        )

        dollar = reconstruct_available_value(
            dollar_history,
            signal_date,
        )

        daily_features[signal_date] = {
            "macro_cutoff_date_utc": (
                signal_date - pd.Timedelta(days=2)
            ).strftime("%Y-%m-%d"),

            "real_yield": (
                real_yield["value"] if real_yield else None
            ),

            "real_yield_change_prev_obs": (
                real_yield["value"] - real_yield["previous_value"]
                if real_yield and real_yield["previous_value"] is not None
                else None
            ),

            "real_yield_observation_date": (
                real_yield["observation_date"] if real_yield else None
            ),

            "real_yield_vintage_date": (
                real_yield["vintage_date"] if real_yield else None
            ),

            "real_yield_age_days": (
                real_yield["age_days"] if real_yield else None
            ),

            "dollar_index": (
                dollar["value"] if dollar else None
            ),

            "dollar_change_prev_obs": (
                dollar["value"] - dollar["previous_value"]
                if dollar and dollar["previous_value"] is not None
                else None
            ),

            "dollar_observation_date": (
                dollar["observation_date"] if dollar else None
            ),

            "dollar_vintage_date": (
                dollar["vintage_date"] if dollar else None
            ),

            "dollar_age_days": (
                dollar["age_days"] if dollar else None
            ),
        }

    daily = pd.DataFrame.from_dict(
        daily_features,
        orient="index",
    )

    daily.index.name = "signal_date_utc"

    row_dates = signal_dates.to_numpy()

    features = daily.reindex(row_dates).reset_index(drop=True)

    result = pd.concat(
        [
            gold[["signal_time"]].reset_index(drop=True),
            features,
        ],
        axis=1,
    )

    if len(result) != len(gold):
        raise RuntimeError("Output row count does not match Gold dataset")

    if result["signal_time"].duplicated().any():
        raise RuntimeError("Duplicate signal times in macro output")

    # Verify that no selected vintage violates the cutoff.
    for prefix in ["real_yield", "dollar"]:
        vintage_column = f"{prefix}_vintage_date"

        valid = result[vintage_column].notna()

        if valid.any():
            vintage_dates = pd.to_datetime(
                result.loc[valid, vintage_column]
            )

            cutoffs = pd.to_datetime(
                result.loc[valid, "macro_cutoff_date_utc"]
            )

            if not (vintage_dates <= cutoffs).all():
                raise RuntimeError(
                    f"{prefix}: look-ahead vintage detected"
                )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print("\nMacro dataset created:", OUTPUT_FILE)
    print("Output shape:", result.shape)

    print("\nFeature availability:")
    for column in [
        "real_yield",
        "real_yield_change_prev_obs",
        "dollar_index",
        "dollar_change_prev_obs",
    ]:
        available = result[column].notna().sum()
        print(
            f"{column}: {available}/{len(result)} "
            f"({available / len(result):.2%})"
        )

    print("\nMacro data age:")
    print(
        result[
            ["real_yield_age_days", "dollar_age_days"]
        ].describe()
    )

    print("\nFirst five rows:")
    print(result.head().to_string(index=False))

    print("\nLast five rows:")
    print(result.tail().to_string(index=False))


if __name__ == "__main__":
    build_macro_features()
