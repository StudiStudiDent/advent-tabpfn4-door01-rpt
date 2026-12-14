# TabPFN-4 vs SAP RPT 1.6 — Learning Curve on US Flight Delays

Both TabPFN-4 (Prior Labs) and SAP RPT 1.6 (SAP AI Core) are relational
pretrained transformers for tabular data. Both perform in-context learning:
no gradient updates, no hyperparameter tuning. The same question applied to
each: **how does ROC-AUC scale with context size on a real-world binary
classification task?**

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
| SAP-RPT-1.6 | 2 048 | 0.599 | direct (random downsample) |
| TabPFN-4 | 10 000 | 0.635 | — |
| SAP-RPT-1.6 | 5 000 | 0.602 | TCR |
| SAP-RPT-1.6 | 10 000 | 0.644 | TCR |
| TabPFN-4 | 100 000 | 0.647 | — |
| TabPFN-4 | 300 000 | 0.651 | — |
| **SAP-RPT-1.6** | **50 000** | **0.658** | **TCR** |

XGBoost and LightGBM included as reference at 10k–2 M rows (see
`results/learning_curve_results.csv`); peak around 0.654 at 2 M rows.

## Findings

### Finding 1 — The 2 048-row dip

Below 2 048 context rows, RPT sends every row to the model directly. At
exactly 2 048, the SAP RPT Playground applies random downsampling to fit the
model's context window. The 2 048-row result (0.599) falls below the
1 000-row result (0.616), consistent with random downsampling discarding
relevant examples that a smaller but un-downsampled context preserved.

### Finding 2 — TCR smart selection

Above 2 048 rows, requests are routed through the SAP AI Core Tabular
Context Registry (TCR), which selects the 2 048 most relevant context rows
from the full input rather than sampling randomly. RPT with 10 000 context
rows via TCR (0.644) already matches TabPFN-4 at 100 000 rows (0.647).
At 50 000 context rows, TCR selection yields 0.658 — higher than TabPFN-4
at 300 000 rows (0.651) or XGBoost at 2 M rows (0.654).

### Finding 3 — Complementary scaling regimes

TabPFN-4 improves monotonically as more rows are added to the context: every
additional row is used as-is, and performance scales smoothly from 0.635 to
0.651 across a 30× range of training sizes. RPT 1.6 shows a step function:
flat or noisy on the direct path (< 2 048), then a jump once TCR selection
activates at > 2 048. The two models offer different tradeoffs:

- **TabPFN-4** — predictable, linear improvement; suited when large,
  unfiltered context is available.
- **SAP RPT 1.6 + TCR** — higher ceiling when context selection is applied;
  suited when a large pool of candidates is available but the most relevant
  subset is unknown.

## Caveats

- RPT results are measured on a stratified 2 000-row test sample; TabPFN-4
  and tree-model results use a 50 000-row sample. Confidence intervals are
  not reported; small differences (< 0.003) should not be treated as
  decisive.
- TCR selection strategy is server-configured and not exposed via the API.
  The selection mechanism is opaque; the results reflect its default
  configuration as of December 2026.
- The 9-feature schema used here is narrower than what either model
  supports. Results may differ on richer feature sets.

## Setup

```bash
# TabPFN-4 (requires TABPFN_TOKEN)
pip install tabpfn-client scikit-learn pandas numpy pyarrow xgboost lightgbm
export TABPFN_TOKEN=...
python 03_learning_curve.py
python 03b_extend_tabpfn.py        # TabPFN-4 at 300k

# SAP RPT 1.6 (requires SAP_RPT_TOKEN from rpt.cloud.sap)
export SAP_RPT_TOKEN=...
python 05_rpt_benchmark.py         # context sizes 100 → 50 000
```

Results are appended to `results/learning_curve_results.csv`; already-run
sizes are skipped automatically.
