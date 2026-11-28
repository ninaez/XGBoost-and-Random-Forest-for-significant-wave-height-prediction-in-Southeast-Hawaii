"""Step 8: Independent 2024 holdout evaluation, benchmarks, ablation, and regime stratification."""
import argparse
import json
import numpy as np
import pandas as pd
from config import OUT, TEST_START, TRAIN_END
from cvsplit import GAP_HOURS, VAL_YEARS
from step6_outliers import raw_valid, train_set
from step7_tune import H1, HANDLING, estimator, load_base, prepared, rmse, training_data, versions

TAG = "hc13nan_it50"
P_MAX = 24


def ar_lags(H, p):
    """Build lag matrix [Hs(t), Hs(t-1), ..., Hs(t-p+1)] on the hourly grid."""
    return pd.concat({f"L{k}": H.shift(k) for k in range(p)}, axis=1)


def ar_fit(H_train, end_origin, p):
    """Fit ordinary least squares linear AR(p) model for Hs(t+1)."""
    X = ar_lags(H_train, p)
    y = H_train.shift(-1)
    ok = X.notna().all(axis=1) & y.notna() & (X.index <= end_origin)
    A = np.column_stack([np.ones(ok.sum()), X[ok].to_numpy()])
    coef, *_ = np.linalg.lstsq(A, y[ok].to_numpy(), rcond=None)
    return coef, int(ok.sum())


def ar_predict(coef, H_full, index):
    X = ar_lags(H_full, len(coef) - 1).reindex(index)
    return coef[0] + X.to_numpy() @ coef[1:]


def training_hours_H(raw, proc, idx, end_origin, thr):
    return prepared(raw, proc, idx, end_origin, thr)["WVHT"]


def h_only(feats):
    return [f for f in feats if f.startswith("H_")]


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = float(np.mean(p - y))
    return dict(
        n=len(y),
        MAE=float(np.mean(np.abs(p - y))),
        RMSE=rmse(y, p),
        R2=float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
        Bias=b,
        Pearson_r=float(np.corrcoef(y, p)[0, 1]),
        SI=float(np.sqrt(np.mean((p - y - b) ** 2)) / np.mean(y))
    )


def height_table(y, p, edges):
    y, p = np.asarray(y, float), np.asarray(p, float)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y >= lo) & (y < hi)
        if m.any():
            rows.append(dict(
                range=f"{lo:.2f} - {hi:.2f} m",
                n=int(m.sum()),
                bias=float(np.mean(p[m] - y[m])),
                MAE=float(np.mean(np.abs(p[m] - y[m]))),
                RMSE=rmse(y[m], p[m])
            ))
    return pd.DataFrame(rows)


def final(models):
    grid, proc, feats, F0, y0, thr = load_base()
    raw = raw_valid(grid)
    idx = grid.index
    end_origin = pd.Timestamp(TRAIN_END) - H1
    Xt, yt = training_data(raw, proc, feats, idx, end_origin, thr)
    te = F0.notna().all(axis=1) & y0.notna() & (F0.index >= pd.Timestamp(TEST_START))
    Xs, ys = F0[te], y0[te]
    print(f"Training samples (2020-2023): {len(yt)} | Test samples (2024): {len(ys)}")

    Hfull = proc["WVHT"]
    complete0 = F0.notna().all(axis=1) & y0.notna()
    hf = h_only(feats)

    # Select AR lag order p and evaluate Hs-only ablation on validation folds (2021-2023)
    rows = []
    for vy in VAL_YEARS:
        v_start = pd.Timestamp(f"{vy}-01-01")
        eo = v_start - pd.Timedelta(hours=GAP_HOURS) - H1
        pm = prepared(raw, proc, idx, eo, thr)
        va = complete0 & (F0.index >= v_start) & (F0.index < pd.Timestamp(f"{vy + 1}-01-01"))
        for p in range(1, P_MAX + 1):
            coef, n = ar_fit(pm["WVHT"], eo, p)
            rows.append(dict(
                what=f"AR({p})", val_year=vy, n_train=n,
                RMSE=rmse(y0[va], ar_predict(coef, Hfull, y0[va].index))
            ))
        Xtf, ytf = train_set(pm, feats, HANDLING, eo)
        for m in models:
            with open(OUT / f"best_{m}_{TAG}.json") as f:
                best = json.load(f)["best_params"]
            pr = estimator(m, best).fit(Xtf[hf], ytf).predict(F0.loc[va, hf])
            rows.append(dict(what=f"{m} Hs-only", val_year=vy, n_train=len(ytf), RMSE=rmse(y0[va], pr)))

    V = pd.DataFrame(rows)
    V.to_csv(OUT / "final_validation_extras.csv", index=False)
    Vm = V.groupby("what", sort=False)["RMSE"].mean()
    p_best = int(Vm.filter(like="AR(").idxmin()[3:-1])
    print("
== VALIDATION 2021-2023: AR ORDER SELECTION & Hs-ONLY ABLATION ==")
    print(Vm.round(4).to_string())
    print(f"Selected AR order: p = {p_best}")

    # Evaluate all models and benchmarks on the unfiltered 2024 test set
    edges = [0, *np.quantile(yt, [0.5, 0.75, 0.9, 0.95]), np.inf]
    preds = pd.DataFrame({"y_true": ys, "persistence": Xs["H_lag0"]})
    for m in models:
        with open(OUT / f"best_{m}_{TAG}.json") as f:
            best = json.load(f)["best_params"]
        preds[m] = estimator(m, best).fit(Xt, yt).predict(Xs)
        preds[f"{m}_Hs_only"] = estimator(m, best).fit(Xt[hf], yt).predict(Xs[hf])

    coef, _ = ar_fit(training_hours_H(raw, proc, idx, end_origin, thr), end_origin, p_best)
    preds[f"AR({p_best})"] = ar_predict(coef, Hfull, preds.index)
    with open(OUT / "final_ar_model.json", "w") as f:
        json.dump(dict(p=p_best, coefficients=[float(c) for c in coef]), f, indent=2)

    R = pd.DataFrame([dict(model=c, **metrics(preds.y_true, preds[c])) for c in preds.columns if c != "y_true"])
    pers = R.loc[R.model == "persistence", "RMSE"].iat[0]
    R["RMSE_gain_vs_persistence_pct"] = 100 * (1 - R.RMSE / pers)
    R.to_csv(OUT / "final_metrics.csv", index=False)
    preds.to_csv(OUT / "final_predictions.csv")
    print("
== 2024 TEST METRICS ==")
    print(R.round(4).to_string(index=False))

    # Stratified metrics across wave-height regimes
    for c in [c for c in preds.columns if c != "y_true"]:
        H = height_table(preds.y_true, preds[c], edges)
        H.to_csv(OUT / f"final_by_height_{c}.csv", index=False)
        print(f"
{c} by wave-height regime:
" + H.round(4).to_string(index=False))

    # Sensitivity check on 2024 subset unflagged by the 500 h block MAD rule
    oldf = pd.read_pickle(OUT / "flags.pkl").any(axis=1).reindex(preds.index).to_numpy()
    S = pd.DataFrame([
        dict(model=c, **metrics(preds.y_true[~oldf], preds[c][~oldf]))
        for c in preds.columns if c != "y_true"
    ])
    S.to_csv(OUT / "final_metrics_clean_subset.csv", index=False)
    print("
== SENSITIVITY: 2024 SUBSET UNFLAGGED BY 500-H BLOCK RULE ==
" + S.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rf", "xgb"], choices=["rf", "xgb"])
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    TAG = a.tag
    versions()
    final(a.models)
