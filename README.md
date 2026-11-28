# Significant Wave Height Forecasting Pipeline (NDBC Station 51004)

Reproducible workflow for 1-hour-ahead significant wave height ($H_s$) forecasting using Random Forest, XGBoost, linear autoregression $\text{AR}(9)$, and persistence baselines on hourly buoy observations from NDBC Station 51004 (2020–2024).

## Requirements

Install dependencies (tested with Python 3.12.4):

```bash
pip install -r requirements.txt
```

Place the raw NDBC CSV file at `data/data_final.csv` (or update `RAW_CSV` in `config.py`).

## Execution Order

Run all scripts sequentially from the repository root:

1. `python step1_grid.py` — Data audit, sentinel replacement, and construction of the regular hourly grid.
2. `python step2_preprocess.py` — Causal forward-fill (up to 3 h), 10 m wind speed adjustment, $\sin/\cos$ wind direction encoding, and train-only Box-Cox transformation.
3. `python step3_features.py` — Construction of lag features ($0, 1, 6, 12, 24\text{ h}$), trailing rolling statistics ($6, 12, 24\text{ h}$), target $H_s(t+1)$, and train-only correlation screening.
4. `python step4_samples.py` — Physical range verification, complete sample masks, and stage-by-year record counts.
5. `python step5_cv.py` — Expanding-window chronological validation folds ($24\text{ h}$ buffer gap) and fixed-parameter baseline check.
6. `python step6_outliers.py --models rf xgb` — Sensitivity comparison across outlier screening strategies and missing-value handling rules on validation folds.
7. `python step6_stemplots.py` — Generation of outlier flag comparison stem plots.
8. `python step7_tune.py --models rf xgb --n_iter 50` — Fold-wise Bayesian hyperparameter optimization across expanding-window folds.
9. `python step8_final.py --models rf xgb` — Holdout 2024 evaluation, $\text{AR}(9)$ and persistence benchmarks, $H_s$-only ablation, and wave-height regime stratification.
10. `python make_figures.py` — Generation of residual, density contour, and wave-height regime comparison figures.
