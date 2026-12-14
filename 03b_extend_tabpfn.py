"""
Extend learning curve: TabPFN-4 at 300k rows.
Appends result to results/learning_curve_results.csv.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"

TARGET = "ArrDel15"
FEATURE_COLS = [
    "Month", "DayofMonth", "DayOfWeek",
    "Reporting_Airline", "Origin", "Dest",
    "CRSDepTime", "CRSElapsedTime", "Distance",
]
NEW_SIZE = 300_000


def main():
    out_path = RESULTS_DIR / "learning_curve_results.csv"
    existing = pd.read_csv(out_path)

    already = existing[(existing["model"] == "TabPFN-4") & (existing["train_size"] == NEW_SIZE)]
    if len(already):
        print(f"TabPFN-4 @ {NEW_SIZE:,} already in results, skipping.")
        return

    print("Loading data...")
    df_train = pd.read_parquet(DATA_DIR / "flights_train_clean.parquet")
    df_train = df_train[df_train[TARGET].notna()].copy()
    available = [c for c in FEATURE_COLS if c in df_train.columns]
    df_train = df_train[available + [TARGET]]

    df_test = pd.read_parquet(DATA_DIR / "flights_test_clean.parquet")
    df_test = df_test[df_test[TARGET].notna()].copy()
    df_test = df_test[available + [TARGET]]

    print(f"  Train: {len(df_train):,}  Test: {len(df_test):,}")

    # Subsample test for speed
    if len(df_test) > 50_000:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(df_test), 50_000, replace=False)
        df_test = df_test.iloc[idx]

    # Build category lists from full train so small subsets don't miss values
    cat_cols = df_test.select_dtypes("object").columns.tolist()
    all_categories = {c: sorted(df_train[c].dropna().unique().tolist()) for c in cat_cols}

    subset = df_train.sample(n=NEW_SIZE, random_state=42)
    X_tr = subset.drop(columns=[TARGET]).copy()
    y_tr = subset[TARGET].values
    X_te = df_test.drop(columns=[TARGET]).copy()
    y_te = df_test[TARGET].values

    if cat_cols:
        enc = OrdinalEncoder(
            categories=[all_categories[c] for c in cat_cols],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
        X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols])
        X_te[cat_cols] = enc.transform(X_te[cat_cols])

    print(f"TabPFN-4 @ {NEW_SIZE:,} rows...", flush=True)
    from tabpfn_client import TabPFNClassifier
    t0 = time.time()
    model = TabPFNClassifier(model_path="v4_default")
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)
    score = roc_auc_score(y_te, proba[:, 1])
    elapsed = time.time() - t0
    print(f"  ROC-AUC={score:.4f}  t={elapsed:.1f}s")

    new_row = pd.DataFrame([{
        "model": "TabPFN-4",
        "train_size": NEW_SIZE,
        "roc_auc": score,
        "elapsed_s": elapsed,
    }])
    updated = pd.concat([existing, new_row], ignore_index=True)
    updated.to_csv(out_path, index=False)
    print(f"Appended to {out_path}")


if __name__ == "__main__":
    main()
