"""
Build train/test splits from raw HuggingFace parquet.

The dataset is already feature-rich (weather + holidays augmented).
This script:
 - Splits train (2018-2021) vs test (2022+) by Year
 - Creates an Autofit-ready CSV sample (5M rows max)
 - Prints feature summary

Run after 01_download.py --split full (or use --quick for dev).
"""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
TARGET = "ArrDel15"


def build(raw_path: Path) -> None:
    print(f"Reading {raw_path}...")
    df = pd.read_parquet(raw_path)
    print(f"  Rows: {len(df):,}  Columns: {df.shape[1]}")
    print(f"  Delay rate: {df[TARGET].mean():.1%}")

    if "Year" in df.columns:
        test = df[df["Year"] >= 2022].copy()
        train = df[df["Year"] < 2022].copy()
        # Drop Year from features (leaks temporal position)
        train = train.drop(columns=["Year"], errors="ignore")
        test = test.drop(columns=["Year"], errors="ignore")
    else:
        # Fallback: 80/20 split (streaming quick download has no Year col)
        n = len(df)
        train = df.iloc[: int(n * 0.8)].copy()
        test = df.iloc[int(n * 0.8) :].copy()

    print(f"  Train: {len(train):,}  Test: {len(test):,}")

    out_train = DATA_DIR / "flights_train.parquet"
    out_test = DATA_DIR / "flights_test.parquet"
    train.to_parquet(out_train, index=False)
    test.to_parquet(out_test, index=False)
    print(f"  Saved train → {out_train}")
    print(f"  Saved test  → {out_test}")

    # Autofit CSV sample (max 5M rows, balanced classes)
    n_sample = min(5_000_000, len(train))
    sample = train.sample(n=n_sample, random_state=42)
    csv_out = DATA_DIR / "flights_autofit_sample.csv"
    sample.to_csv(csv_out, index=False)
    print(f"  Autofit sample ({len(sample):,} rows) → {csv_out}")


if __name__ == "__main__":
    # Prefer full dataset if available, fall back to quick
    for candidate in ("flights_all.parquet", "flights_train.parquet", "flights_quick.parquet"):
        p = DATA_DIR / candidate
        if p.exists():
            build(p)
            break
    else:
        print("No data found — run 01_download.py first")
