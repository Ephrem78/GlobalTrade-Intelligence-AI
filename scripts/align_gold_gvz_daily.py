
from pathlib import Path

import pandas as pd


GOLD_PATH = Path(
    "data/processed/xauusd_daily_realized_volatility.parquet"
)

GVZ_PATH = Path(
    "data/raw/market_volatility/cboe_gvz_fred.csv"
)

OUTPUT_PATH = Path(
    "data/processed/xauusd_gvz_daily_aligned.parquet"
)


def main():
    gold = pd.read_parquet(GOLD_PATH)
    gvz = pd.read_csv(GVZ_PATH)

    # Convert both dates into the same date representation.
    gold["observation_date"] = pd.to_datetime(
        gold["observation_date"]
    ).dt.normalize()

    gvz["observation_date"] = pd.to_datetime(
        gvz["observation_date"]
    ).dt.normalize()

    gvz["GVZCLS"] = pd.to_numeric(
        gvz["GVZCLS"],
        errors="coerce",
    )

    # Validate that each source has at most one row per date.
    if gold["observation_date"].duplicated().any():
        raise ValueError("Duplicate dates in Gold dataset.")

    if gvz["observation_date"].duplicated().any():
        raise ValueError("Duplicate dates in GVZ dataset.")

    gvz_valid = gvz.dropna(subset=["GVZCLS"]).copy()

    # Match only dates observed in both datasets.
    aligned = gold.merge(
        gvz_valid,
        on="observation_date",
        how="inner",
        validate="one_to_one",
    )

    aligned = aligned.sort_values(
        "observation_date"
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    aligned.to_parquet(OUTPUT_PATH, index=False)

    print("GOLD AND GVZ ALIGNMENT COMPLETE")
    print("Gold dates:", len(gold))
    print("GVZ rows:", len(gvz))
    print("Valid GVZ observations:", len(gvz_valid))
    print("Matched dates:", len(aligned))
    print(
        "Date range:",
        aligned["observation_date"].min(),
        "to",
        aligned["observation_date"].max(),
    )
    print(
        "Gold observations below 1,000 returns:",
        (aligned["valid_1m_returns"] < 1000).sum(),
    )
    print(
        "Gold observations with at least 1,000 returns:",
        (aligned["valid_1m_returns"] >= 1000).sum(),
    )
    print("Missing values:")
    print(aligned.isna().sum().to_string())
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
