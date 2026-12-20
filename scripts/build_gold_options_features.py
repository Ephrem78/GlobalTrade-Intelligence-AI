
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gold_options_sample"
    / "GC_option_chain_2026-12-07_to_2026-12-15.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "gold_options_atm_features.parquet"
)

REQUIRED_COLUMNS = [
    "Date",
    "Symbol",
    "Expiry",
    "DTE",
    "Strike",
    "Type",
    "Last",
    "IV",
    "Spot_Price",
]


def build_atm_features():
    print("Loading Gold options data...")

    data = pd.read_csv(INPUT_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print(f"Raw records: {len(data):,}")

    numeric_columns = [
        "DTE",
        "Strike",
        "Last",
        "IV",
        "Spot_Price",
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce",
    )

    data["Expiry"] = pd.to_datetime(
        data["Expiry"],
        errors="coerce",
    )

    data["Type"] = data["Type"].str.upper()

    data = data.dropna(
        subset=[
            "Date",
            "Expiry",
            "DTE",
            "Strike",
            "IV",
            "Spot_Price",
            "Type",
        ]
    )

    data = data[
        (data["DTE"] > 0)
        & (data["IV"] > 0)
        & (data["Spot_Price"] > 0)
        & (data["Strike"] > 0)
        & (data["Type"].isin(["C", "P"]))
    ].copy()

    print(f"Usable option records: {len(data):,}")

    group_columns = [
        "Date",
        "Symbol",
        "Expiry",
        "DTE",
        "Strike",
        "Spot_Price",
    ]

    duplicate_mask = data.duplicated(
        subset=group_columns + ["Type"],
        keep=False,
    )

    duplicate_count = int(duplicate_mask.sum())

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate option records. "
            "Inspect duplicates before aggregation."
        )

    print("Matching calls and puts...")

    options = data.pivot(
        index=group_columns,
        columns="Type",
        values="IV",
    ).reset_index()

    if "C" not in options.columns or "P" not in options.columns:
        raise ValueError(
            "Both call and put observations are required."
        )

    options = options.dropna(
        subset=["C", "P"]
    ).copy()

    options = options.rename(
        columns={
            "C": "call_iv",
            "P": "put_iv",
        }
    )

    options["atm_distance"] = (
        options["Strike"] - options["Spot_Price"]
    ).abs()

    print("Selecting nearest shared call-put strike...")

    options = options.sort_values(
        [
            "Date",
            "Symbol",
            "Expiry",
            "atm_distance",
        ]
    )

    atm = options.drop_duplicates(
        subset=[
            "Date",
            "Symbol",
            "Expiry",
        ],
        keep="first",
    ).copy()

    atm["atm_iv"] = (
        atm["call_iv"] + atm["put_iv"]
    ) / 2

    atm["put_call_skew"] = (
        atm["put_iv"] - atm["call_iv"]
    )

    atm["moneyness"] = (
        atm["Strike"] / atm["Spot_Price"]
    ) - 1

    atm = atm.rename(
        columns={
            "Date": "observation_date",
            "Symbol": "futures_symbol",
            "Expiry": "expiration_date",
            "DTE": "days_to_expiry",
            "Strike": "atm_strike",
            "Spot_Price": "futures_price",
        }
    )

    output_columns = [
        "observation_date",
        "futures_symbol",
        "expiration_date",
        "days_to_expiry",
        "futures_price",
        "atm_strike",
        "atm_distance",
        "moneyness",
        "call_iv",
        "put_iv",
        "atm_iv",
        "put_call_skew",
    ]

    result = atm[output_columns].sort_values(
        [
            "observation_date",
            "futures_symbol",
            "days_to_expiry",
        ]
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print("\nDATASET CREATED")
    print("------------------------------")
    print(f"Output records: {len(result):,}")
    print(f"Output columns: {len(result.columns)}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nDATE RANGE:")
    print(result["observation_date"].min())
    print(result["observation_date"].max())

    print("\nFEATURE SAMPLE:")
    print(result.head(10).to_string(index=False))

    print("\nMISSING VALUES:")
    print(result.isna().sum())

    print("\nDATASET SIZE:")
    print(f"{OUTPUT_FILE.stat().st_size / 1024:.2f} KB")


if __name__ == "__main__":
    build_atm_features()
