# TabPFN-4 vs SAP RPT 1.6 — Learning Curve on US Flight Delays

Both TabPFN-4 (Prior Labs) and SAP RPT 1.6 (SAP AI Core) are pretrained
in-context tabular models. Both perform in-context learning:
no gradient updates, no hyperparameter tuning. The experiment measures how
ROC-AUC scales with context size on a real-world binary classification task.

## Dataset

BTS Airline On-Time Performance, 2018–2021 (24.6 M flights).  
Target: `ArrDel15` — flight delayed ≥ 15 min (binary).  
Test set: 2022 flights (held out entirely during all experiments).

9 features: `Month`, `DayofMonth`, `DayOfWeek`, `Reporting_Airline`,
`Origin`, `Dest`, `CRSDepTime`, `CRSElapsedTime`, `Distance`.

## Results

| Model | Context rows | ROC-AUC | Path |
|---|---|---|---|
| SAP-RPT-1.6 | 100 | 0.524 | direct |
| SAP-RPT-1.6 | 500 | 0.604 | direct |
| SAP-RPT-1.6 | 1 000 | 0.616 | direct |
| SAP-RPT-1.6 | 2 048 | 0.599 | direct |
| TabPFN-4 | 10 000 | 0.635 | — |
| SAP-RPT-1.6 | 5 000 | 0.602 | TCR |
| SAP-RPT-1.6 | 10 000 | 0.644 | TCR |
| TabPFN-4 | 100 000 | 0.647 | — |
| TabPFN-4 | 300 000 | 0.651 | — |
| SAP-RPT-1.6 | 50 000 | 0.658 | TCR |

XGBoost and LightGBM included as reference at 10k–2 M rows (see
`results/learning_curve_results.csv`); peak around 0.653 at 2 M rows.

## Findings

### Finding 1 — The 2 048-row dip

Below 2 048 context rows, RPT routes requests directly to the model. The
2 048-row result (0.599) falls below the 1 000-row result (0.616). The cause
is not established: 2 048 rows is at the routing threshold, so no downsampling
is documented at this size. The dip may reflect sampling variance given the
small test set (2 000 stratified rows, single seed) rather than a systematic
effect.

### Finding 2 — TCR context selection

Above 2 048 rows, requests are routed through the SAP AI Core Tabular
Context Registry (TCR), which selects 2 048 context rows from the full input.
RPT with 10 000 context rows via TCR (0.644) is within the stated uncertainty
margin of TabPFN-4 at 100 000 rows (0.647); the 0.003 difference falls at the
declared caveat threshold, and the two results use different test-set sizes
(2 000 vs 50 000 rows). At 50 000 context rows, TCR selection yields 0.658 —
above TabPFN-4 at 300 000 rows (0.651) and XGBoost at 2 M rows (0.653),
though these comparisons cross test-set sizes and a direct comparison on a
shared test set was not run.

### Finding 3 — Complementary scaling regimes

TabPFN-4 shows consistent improvement across the three tested sizes (10k,
100k, 300k): every additional row is used as-is, and performance scales from
0.635 to 0.651. RPT 1.6 shows two distinct regimes: on the direct path
(≤ 2 048 rows) performance reaches a peak of 0.616 at 1 000 rows then dips;
on the TCR path (> 2 048 rows) performance starts below the direct-path peak
at 5 000 rows (0.602) and jumps substantially at 10 000 rows (0.644) and
above. TabPFN-4 offers predictable, incremental improvement suited to large
unfiltered contexts. RPT 1.6 with TCR shows a higher ceiling once the context
pool is large enough for selection to take effect, with the selection strategy
applied server-side.

## Caveats

- RPT results are measured on a stratified 2 000-row test sample (seed 42);
  TabPFN-4 and tree-model results use an independent 50 000-row sample from
  the same 2022 test set. Confidence intervals are not reported; small
  differences (< 0.003) should not be treated as decisive.
- TCR selection strategy is server-configured and not exposed via the API.
  The selection mechanism is opaque; the results reflect its default
  configuration at the time of measurement.
- The 9-feature schema used here is narrower than what either model
  supports. Results may differ on richer feature sets.

## Setup

```bash
# 1. Download and preprocess flight data (~2 GB, BTS AOTP 2018–2022)
pip install tabpfn-client scikit-learn pandas numpy pyarrow xgboost lightgbm requests
python 01_download.py          # fetches BTS parquet files
python 02_build_features.py    # builds flights_train_clean.parquet, flights_test_clean.parquet

# 2. TabPFN-4 (requires TABPFN_TOKEN from prior-labs.com)
export TABPFN_TOKEN=...
python 03_learning_curve.py
python 03b_extend_tabpfn.py    # TabPFN-4 at 300k

# 3. SAP RPT 1.6 (requires SAP_RPT_TOKEN; SAP AI Core account required at rpt.cloud.sap)
export SAP_RPT_TOKEN=...
python 05_rpt_benchmark.py     # context sizes 100 → 50 000
```

Results are appended to `results/learning_curve_results.csv`; already-run
sizes are skipped automatically.
