"""
Learning curve benchmark: TabPFN-4 vs XGBoost vs LightGBM
on US flight delay data at multiple training sizes.

Target: ArrDel15 (binary: flight delayed ≥15 min), metric: ROC-AUC

TabPFN-4 tested at 10k and 100k rows (token budget ~3.6M remaining).
Tree methods tested at all sizes up to 2M.

Usage:
    python 03_learning_curve.py          # full run
    python 03_learning_curve.py --quick  # 10k + 100k only, skip LightGBM
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Tree methods run at all sizes; TabPFN-4 capped at TABPFN_MAX_SIZE
TRAIN_SIZES = [10_000, 100_000, 500_000, 2_000_000]
QUICK_SIZES = [10_000, 100_000]
TABPFN_MAX_SIZE = 100_000  # ~3.6M tokens at 36 features

TARGET = "ArrDel15"

FEATURE_COLS = [
    "Month", "DayofMonth", "DayOfWeek",
    "Reporting_Airline",
    "Origin", "Dest",
    "CRSDepTime",
    "CRSElapsedTime",
    "Distance",
]


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df[df[TARGET].notna()].copy()
    available = [c for c in FEATURE_COLS if c in df.columns]
    return df[available + [TARGET]]


def _encode_categoricals(X_train, X_test, all_categories: dict):
    """OrdinalEncode using full-dataset categories so test has no unknowns."""
    from sklearn.preprocessing import OrdinalEncoder
    cat_cols = list(all_categories.keys())
    if not cat_cols:
        return X_train, X_test
    enc = OrdinalEncoder(
        categories=[all_categories[c] for c in cat_cols],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    X_tr = X_train.copy()
    X_te = X_test.copy()
    X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols])
    X_te[cat_cols] = enc.transform(X_te[cat_cols])
    return X_tr, X_te


def run_tabpfn4(X_train, y_train, X_test, all_categories=None):
    from tabpfn_client import TabPFNClassifier
    model = TabPFNClassifier(model_path="v4_default")
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)
    return proba[:, 1]


def run_xgboost(X_train, y_train, X_test, all_categories=None):
    import xgboost as xgb  # type: ignore
    X_tr, X_te = _encode_categoricals(X_train, X_test, all_categories or {})
    model = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        tree_method="hist",
        n_jobs=-1, random_state=42,
    )
    model.fit(X_tr, y_train)
    return model.predict_proba(X_te)[:, 1]


def run_lightgbm(X_train, y_train, X_test, all_categories=None):
    import lightgbm as lgb  # type: ignore
    X_tr, X_te = _encode_categoricals(X_train, X_test, all_categories or {})
    X_tr = X_tr.copy()
    X_te = X_te.copy()
    for c in X_tr.select_dtypes("object").columns:
        X_tr[c] = X_tr[c].astype("category")
        X_te[c] = X_te[c].astype("category")
    model = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=63,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    model.fit(X_tr, y_train)
    return model.predict_proba(X_te)[:, 1]


MODELS = {"TabPFN-4": run_tabpfn4, "XGBoost": run_xgboost, "LightGBM": run_lightgbm}


def benchmark(train_df, test_df, sizes, models):
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].values
    # Cap test set for speed; keep stratified balance
    if len(X_test) > 50_000:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(X_test), 50_000, replace=False)
        X_test, y_test = X_test.iloc[idx], y_test[idx]

    # Build full category lists from entire train set so small subsets
    # don't miss airports/airlines present in the test set
    cat_cols = X_test.select_dtypes("object").columns.tolist()
    all_categories = {
        c: sorted(train_df[c].dropna().unique().tolist()) for c in cat_cols
    }

    rows = []
    for size in sizes:
        if size > len(train_df):
            print(f"  Skipping {size:,} (only {len(train_df):,} available)")
            continue
        subset = train_df.sample(n=size, random_state=42)
        X_tr, y_tr = subset.drop(columns=[TARGET]), subset[TARGET].values

        for name, fn in models.items():
            if name == "TabPFN-4" and size > TABPFN_MAX_SIZE:
                print(f"  {name} @ {size:,} → skipped (token budget)")
                continue
            print(f"  {name} @ {size:,} rows...", flush=True)
            t0 = time.time()
            try:
                proba = fn(X_tr, y_tr, X_test, all_categories)
                score = roc_auc_score(y_test, proba)
                elapsed = time.time() - t0
                print(f"    ROC-AUC={score:.4f}  t={elapsed:.1f}s")
            except Exception as e:
                score, elapsed = float("nan"), time.time() - t0
                print(f"    ERROR: {e}")
            rows.append({"model": name, "train_size": size, "roc_auc": score, "elapsed_s": elapsed})
    return pd.DataFrame(rows)


def plot_results(df):
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not available, skipping plot")
        return
    colors = {"TabPFN-4": "#e63946", "XGBoost": "#457b9d", "LightGBM": "#2a9d8f"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, grp in df.groupby("model"):
        grp = grp.sort_values("train_size")
        ax.plot(grp["train_size"], grp["roc_auc"], marker="o",
                label=model, color=colors.get(model))
    ax.set_xscale("log")
    ax.set_xlabel("Training rows")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("US Flight Delay (ArrDel15) — Learning Curve\nTabPFN-4 vs XGBoost vs LightGBM")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = RESULTS_DIR / "learning_curve_plot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="10k + 100k only, skip LightGBM")
    args = parser.parse_args()

    train_path = DATA_DIR / "flights_train_clean.parquet"
    test_path = DATA_DIR / "flights_test_clean.parquet"
    if not train_path.exists():
        print("Missing data — run 01_download.py and 02_build_features.py first")
        return

    print("Loading data...")
    train_df = load_data(train_path)
    test_df = load_data(test_path)
    print(f"  Train: {len(train_df):,}  Test: {len(test_df):,}")
    pos_rate = train_df[TARGET].mean()
    print(f"  Positive rate (delayed): {pos_rate:.1%}")

    sizes = QUICK_SIZES if args.quick else TRAIN_SIZES
    models = {k: v for k, v in MODELS.items() if not (args.quick and k == "LightGBM")}
    results = benchmark(train_df, test_df, sizes, models)

    out = RESULTS_DIR / "learning_curve_results.csv"
    results.to_csv(out, index=False)
    print(f"\nResults → {out}")
    print(results.to_string(index=False))
    plot_results(results)


if __name__ == "__main__":
    main()
