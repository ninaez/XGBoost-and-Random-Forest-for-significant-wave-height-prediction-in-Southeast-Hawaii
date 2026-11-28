"""Step 7: Bayesian hyperparameter optimization across expanding-window folds (2020-2023)."""
import argparse
import json
import platform
import time
import numpy as np
import pandas as pd
from config import OUT
from cvsplit import GAP_HOURS, VAL_YEARS
from hampel import calibrated_t
from step6_outliers import masked_processed, raw_valid, rule_flags, train_set

RULE, HANDLING, TAG = "hc13", "nan", "hc13nan"
SEED, N_ITER = 42, 25
H1 = pd.Timedelta("1h")


def spaces(model):
    """Define hyperparameter search domains for Random Forest and XGBoost."""
    from skopt.space import Categorical, Integer, Real
    if model == "rf":
        return [
            Integer(100, 1000, name="n_estimators"),
            Integer(3, 30, name="max_depth"),
            Integer(2, 20, name="min_samples_split"),
            Integer(1, 20, name="min_samples_leaf"),
            Categorical(["sqrt", "log2", None], name="max_features"),
        ]
    return [
        Integer(100, 1000, name="n_estimators"),
        Real(0.001, 0.3, prior="log-uniform", name="learning_rate"),
        Integer(3, 30, name="max_depth"),
        Real(0.2, 1.0, name="subsample"),
        Real(0.5, 1.0, name="colsample_bytree"),
        Integer(1, 20, name="min_child_weight"),
        Real(0.0, 2.0, prior="uniform", name="gamma"),
        Real(0.0, 3.0, prior="uniform", name="reg_lambda"),
    ]


def estimator(model, params):
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
    from xgboost import XGBRegressor
    return XGBRegressor(
        objective="reg:squarederror", tree_method="hist", random_state=SEED,
        n_jobs=-1, verbosity=0, **params
    )


def clean(v):
    return v.item() if hasattr(v, "item") else v


def load_base():
    grid = pd.read_pickle(OUT / "grid.pkl")
    proc = pd.read_pickle(OUT / "processed.pkl")
    with open(OUT / "final_features.json") as f:
        feats = json.load(f)
    F0 = pd.read_pickle(OUT / "features.pkl")[feats]
    y0 = pd.read_pickle(OUT / "target.pkl")
    thr = round(calibrated_t(13, "centred"), 2)
    assert abs(thr - 5.09) < 0.005, thr
    return grid, proc, feats, F0, y0, thr


def prepared(raw, proc, idx, end_origin, thr):
    """Apply Hampel mask strictly within the training span (<= end_origin + 1 h)."""
    span = pd.Series(idx <= end_origin + H1, index=idx)
    pm = masked_processed(proc, rule_flags(raw, span, RULE, thr))
    vcols = [c for c in pm.columns if c not in ("has_record", "n_missing")]
    pm.loc[~span.to_numpy(), vcols] = np.nan
    return pm


def training_data(raw, proc, feats, idx, end_origin, thr):
    return train_set(prepared(raw, proc, idx, end_origin, thr), feats, HANDLING, end_origin)


def fold_data():
    grid, proc, feats, F0, y0, thr = load_base()
    raw = raw_valid(grid)
    idx = grid.index
    complete0 = F0.notna().all(axis=1) & y0.notna()
    folds = []
    for vy in VAL_YEARS:
        v_start = pd.Timestamp(f"{vy}-01-01")
        end_origin = v_start - pd.Timedelta(hours=GAP_HOURS) - H1
        Xt, yt = training_data(raw, proc, feats, idx, end_origin, thr)
        va = complete0 & (F0.index >= v_start) & (F0.index < pd.Timestamp(f"{vy + 1}-01-01"))
        assert Xt.index.max() + H1 <= v_start - pd.Timedelta(hours=GAP_HOURS)
        folds.append(dict(year=vy, Xt=Xt, yt=yt, Xv=F0[va], yv=y0[va]))
        print(f"Fold {vy}: n_train={len(yt)}, n_val={int(va.sum())}, "
              f"train_span={Xt.index.min()} .. {Xt.index.max()}")
    return folds


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def cv_score(model, params, folds):
    s = [rmse(f["yv"], estimator(model, params).fit(f["Xt"], f["yt"]).predict(f["Xv"])) for f in folds]
    return float(np.mean(s)), s


def tune(model, folds):
    """Run fold-wise Bayesian optimization with Gaussian Process surrogate."""
    from skopt import Optimizer
    dims = spaces(model)
    names = [d.name for d in dims]
    opt = Optimizer(dims, base_estimator="GP", n_initial_points=10, random_state=SEED)
    log = []

    for it in range(1, N_ITER + 1):
        x = opt.ask()
        params = {n: clean(v) for n, v in zip(names, x)}
        t0 = time.time()
        mean_s, s = cv_score(model, params, folds)
        opt.tell(x, mean_s)
        log.append(dict(
            iteration=it, **params, **{f"rmse_{f['year']}": v for f, v in zip(folds, s)},
            mean_cv_rmse=mean_s, seconds=round(time.time() - t0, 1)
        ))
        print(f"{model} iter {it:2d}/{N_ITER}  mean_CV_RMSE={mean_s:.4f}  ({time.time() - t0:.0f}s)  {params}", flush=True)
        pd.DataFrame(log).to_csv(OUT / f"tuning_log_{model}_{TAG}.csv", index=False)

    L = pd.DataFrame(log)
    b = L.loc[L.mean_cv_rmse.idxmin()]
    best = {n: clean(b[n]) for n in names}
    if model == "rf" and isinstance(best.get("max_features"), float):
        best["max_features"] = None
    for k in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "min_child_weight"):
        if k in best:
            best[k] = int(best[k])

    out = dict(
        model=model,
        configuration="Hampel centred 13 h (k=5.09), flagged -> NaN, NaN retained in predictors",
        best_params=best,
        best_cv_rmse=float(b.mean_cv_rmse),
        best_cv_rmse_per_year={str(f["year"]): float(b[f"rmse_{f['year']}"]) for f in folds},
        n_iter=N_ITER,
        seed=SEED,
        optimizer="skopt.Optimizer (GP surrogate, 10 initial random points)",
        folds="Expanding window (validate 2021/2022/2023, 24 h buffer gap)"
    )
    with open(OUT / f"best_{model}_{TAG}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"
{model}: best mean CV RMSE = {out['best_cv_rmse']:.4f} | params = {best}
")


def versions():
    v = dict(python=platform.python_version())
    for m in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "skopt", "matplotlib"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = "not installed"
    with open(OUT / "versions.json", "w") as f:
        json.dump(v, f, indent=2)
    print("Package versions:", v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rf", "xgb"], choices=["rf", "xgb"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n_iter", type=int, default=25)
    a = ap.parse_args()
    N_ITER = a.n_iter
    if N_ITER != 25:
        TAG = f"hc13nan_it{N_ITER}"
    versions()
    if a.check:
        folds = fold_data()
        m, s = cv_score("rf", dict(n_estimators=150, max_depth=12, min_samples_leaf=5, max_features=0.6), folds)
        print(f"Check RF fixed: mean CV RMSE={m:.4f}, per year={np.round(s, 4)}")
        try:
            import xgboost  # noqa: F401
            from step6_outliers import XGB_FIXED
            xs = {k: v for k, v in XGB_FIXED.items() if k not in ("objective", "tree_method", "n_jobs", "random_state")}
            m, s = cv_score("xgb", xs, folds)
            print(f"Check XGB fixed: mean CV RMSE={m:.4f}, per year={np.round(s, 4)}")
        except ImportError:
            print("xgboost not installed: skipping XGBoost check")
        print("Check passed.")
    else:
        folds = fold_data()
        for mdl in a.models:
            tune(mdl, folds)
