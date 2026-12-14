"""
SAP RPT 1.6 benchmark on US flight delay data.
Tests in-context learning at context sizes: 100, 500, 1000, 2048 (RPT max).
Metric: ROC-AUC on the same 2022+ test set used by the learning curve.

The RPT API takes a table of rows; query rows carry "[PREDICT]" in the target
column and the model fills them in. No training step — pure in-context learning.

Usage:
    export SAP_RPT_TOKEN=bfm_...
    python 05_rpt_benchmark.py

Results are appended to results/learning_curve_results.csv (skips already-run
context sizes).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_CSV = RESULTS_DIR / "learning_curve_results.csv"

RPT_URL = "https://rpt.cloud.sap/api/predict"
MODEL_NAME = "SAP-RPT-1.6"
TARGET = "ArrDel15"

FEATURE_COLS = [
    "Month", "DayofMonth", "DayOfWeek",
    "Reporting_Airline",
    "Origin", "Dest",
    "CRSDepTime",
    "CRSElapsedTime",
    "Distance",
]

CONTEXT_SIZES = [100, 500, 1000, 2048, 5000, 10000, 50000]
QUERY_BATCH = 500   # RPT max query rows per request
N_TEST = 2000       # total test rows; batched into QUERY_BATCH chunks


def get_token() -> str:
    token = os.environ.get("SAP_RPT_TOKEN", "").strip()
    if not token:
        raise EnvironmentError("SAP_RPT_TOKEN not set")
    return token


def load_data():
    train = pd.read_parquet(DATA_DIR / "flights_train_clean.parquet")
    test = pd.read_parquet(DATA_DIR / "flights_test_clean.parquet")
    cols = FEATURE_COLS + [TARGET]
    available = [c for c in cols if c in train.columns]
    train = train[available].dropna(subset=[TARGET]).copy()
    test = test[available].dropna(subset=[TARGET]).copy()
    return train, test


def _rows_to_dicts(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows to RPT-ready list of dicts (Python native types)."""
    rows = []
    for rec in df.to_dict(orient="records"):
        row = {}
        for k, v in rec.items():
            if k == TARGET:
                row[TARGET] = str(int(v))
            elif hasattr(v, "item"):        # numpy scalar → Python native
                row[k] = v.item()
            else:
                row[k] = v
        rows.append(row)
    return rows


def rpt_predict_batch(
    context_rows: list[dict],
    query_rows: list[dict],
    token: str,
) -> np.ndarray:
    """
    Send one RPT request: context_rows with known labels + query_rows with
    [PREDICT]. Returns array of P(ArrDel15=1) for each query row.
    """
    payload_rows = []

    for r in context_rows:
        payload_rows.append(r)

    for r in query_rows:
        qrow = {k: v for k, v in r.items() if k != TARGET}
        qrow[TARGET] = "[PREDICT]"
        payload_rows.append(qrow)

    payload = {"rows": payload_rows, "index_column": FEATURE_COLS[0]}
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }

    resp = requests.post(RPT_URL, headers=headers, json=payload, timeout=120)
    for attempt in range(5):
        resp = requests.post(RPT_URL, headers=headers, json=payload, timeout=120)
        if resp.status_code == 429:
            wait = 10 * (attempt + 1)
            print(f"    rate-limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        break
    else:
        resp.raise_for_status()
    data = resp.json()

    predictions = data["prediction"]["predictions"]
    scores = []
    for pred in predictions:
        # Binary target: RPT returns a regression-style probability in "prediction"
        candidates = pred.get(TARGET, [])
        p_pos = float(candidates[0]["prediction"]) if candidates else 0.5
        scores.append(p_pos)

    return np.array(scores)


def run_rpt(context_df: pd.DataFrame, test_df: pd.DataFrame, token: str) -> float:
    """Run RPT at the given context size; return ROC-AUC."""
    context_rows = _rows_to_dicts(context_df)
    query_dicts = _rows_to_dicts(test_df)
    y_true = np.array([int(r[TARGET]) for r in query_dicts])

    all_scores = []
    for start in range(0, len(query_dicts), QUERY_BATCH):
        batch = query_dicts[start: start + QUERY_BATCH]
        scores = rpt_predict_batch(context_rows, batch, token)
        all_scores.append(scores)
        time.sleep(5)  # avoid rate-limit between batches

    y_score = np.concatenate(all_scores)
    return roc_auc_score(y_true, y_score)


def already_done(size: int) -> bool:
    if not RESULTS_CSV.exists():
        return False
    df = pd.read_csv(RESULTS_CSV)
    return ((df["model"] == MODEL_NAME) & (df["train_size"] == size)).any()


def append_result(size: int, auc: float, elapsed: float):
    row = pd.DataFrame([{
        "model": MODEL_NAME,
        "train_size": size,
        "roc_auc": auc,
        "elapsed_s": elapsed,
    }])
    header = not RESULTS_CSV.exists()
    row.to_csv(RESULTS_CSV, mode="a", header=header, index=False)
    print(f"  → ROC-AUC={auc:.4f}  ({elapsed:.1f}s)  [saved]")


def main():
    token = get_token()
    print("Loading data...")
    train_df, test_df = load_data()

    # Fixed stratified test sample (same seed as learning curve)
    rng = np.random.default_rng(42)
    n_pos = N_TEST // 2
    n_neg = N_TEST - n_pos
    pos_idx = rng.choice(test_df.index[test_df[TARGET] == 1], n_pos, replace=False)
    neg_idx = rng.choice(test_df.index[test_df[TARGET] == 0], n_neg, replace=False)
    test_sample = test_df.loc[np.concatenate([pos_idx, neg_idx])].reset_index(drop=True)
    print(f"Test sample: {len(test_sample)} rows  (pos={int(test_sample[TARGET].sum())})")

    for size in CONTEXT_SIZES:
        if already_done(size):
            print(f"[skip] {MODEL_NAME} @ {size} already in CSV")
            continue

        print(f"\n{MODEL_NAME}  context={size}")
        # Stratified sample from train
        pos = train_df[train_df[TARGET] == 1].sample(size // 2, random_state=42)
        neg = train_df[train_df[TARGET] == 0].sample(size - size // 2, random_state=42)
        ctx = pd.concat([pos, neg]).sample(frac=1, random_state=42).reset_index(drop=True)

        t0 = time.time()
        try:
            auc = run_rpt(ctx, test_sample, token)
            elapsed = time.time() - t0
            append_result(size, auc, elapsed)
        except Exception as e:
            print(f"  ERROR: {e}")


if __name__ == "__main__":
    main()
