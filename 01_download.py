"""
Download US flight delay data via direct HuggingFace parquet download.
Much faster than datasets streaming — downloads raw parquet file directly.

Dataset: Zenodo-ML/US-Domestic-Flight-Arrival-Delay-2018-2024
Target: ArrDel15 (1 = arrived >= 15 min late)

Usage:
    python 01_download.py          # download train.parquet (~31M rows)
    python 01_download.py --quick  # first 1M rows only (sample from train)
"""
import argparse
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

HF_REPO = "Zenodo-ML/US-Domestic-Flight-Arrival-Delay-2018-2024"
TARGET = "ArrDel15"

FEATURE_COLS = [
    "Month", "DayofMonth", "DayOfWeek", "is_weekend", "is_holiday",
    "Reporting_Airline", "Origin", "Dest",
    "CRSDepTime", "CRSElapsedTime", "Distance", "DistanceGroup",
    "dep_hour", "arr_hour",
    "origin_temp_f", "origin_humidity", "origin_wind_kts", "origin_visibility",
    "origin_precip_in", "origin_is_rain", "origin_is_snow", "origin_is_fog",
    "origin_low_visibility", "origin_high_wind", "origin_severe_weather",
    "dest_temp_f", "dest_humidity", "dest_wind_kts", "dest_visibility",
    "dest_precip_in", "dest_is_rain", "dest_is_snow", "dest_is_fog",
    "dest_low_visibility", "dest_high_wind", "dest_severe_weather",
    "Year",
]


def download_parquet(filename: str) -> Path:
    """Download a parquet shard directly from HF Hub."""
    out = DATA_DIR / filename
    if out.exists():
        print(f"Already exists: {out} ({out.stat().st_size / 1e9:.2f} GB)")
        return out

    print(f"Downloading {filename} from HF Hub...")
    from huggingface_hub import hf_hub_download  # type: ignore
    path = hf_hub_download(
        repo_id=HF_REPO,
        filename=filename,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
    )
    p = Path(path)
    print(f"  Done: {p.stat().st_size / 1e9:.2f} GB → {p}")
    return p


def build_splits(raw: Path, quick: bool = False) -> None:
    """Split year-wise, write Autofit CSV sample."""
    print(f"Reading {raw.name}...")
    df = pd.read_parquet(raw)
    print(f"  Rows: {len(df):,}  Columns: {df.shape[1]}")

    df = df[df[TARGET].notna()].copy()
    df[TARGET] = df[TARGET].astype(int)
    available = [c for c in FEATURE_COLS if c in df.columns] + [TARGET]
    df = df[available]

    delay_rate = df[TARGET].mean()
    print(f"  Delay rate (>=15 min late): {delay_rate:.1%}")

    if quick:
        df = df.head(1_000_000)

    if "Year" in df.columns:
        test = df[df["Year"] >= 2022].drop(columns=["Year"])
        train = df[df["Year"] < 2022].drop(columns=["Year"])
    else:
        n = len(df)
        train, test = df.iloc[:int(n * 0.85)].copy(), df.iloc[int(n * 0.85):].copy()

    print(f"  Train: {len(train):,}  Test: {len(test):,}")
    train.to_parquet(DATA_DIR / "flights_train_clean.parquet", index=False)
    test.to_parquet(DATA_DIR / "flights_test_clean.parquet", index=False)

    n_sample = min(5_000_000, len(train))
    sample = train.sample(n=n_sample, random_state=42)
    csv_out = DATA_DIR / "flights_autofit_sample.csv"
    sample.to_csv(csv_out, index=False)
    print(f"  Autofit sample ({len(sample):,} rows) → {csv_out}")
    print("Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use only first 1M rows")
    args = parser.parse_args()

    raw = download_parquet("train.parquet")
    build_splits(raw, quick=args.quick)


if __name__ == "__main__":
    main()
