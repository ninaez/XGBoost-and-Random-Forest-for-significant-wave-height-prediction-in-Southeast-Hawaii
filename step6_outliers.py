"""Step 6: Outlier screening sensitivity analysis and missing-value handling on validation folds."""
import argparse
import json
import time
import numpy as np
import pandas as pd
from config import MAD_B, MAD_BLOCK_HOURS, MAD_THRESHOLD, MAX_MISSING_PER_ROW, OUT, TRAIN_END, VARS
from cvsplit import GAP_HOURS, VAL_YEARS
from hampel import calibrated_t, hampel
from step3_features import build

HAMPEL_VARS = ["WVHT", "APD", "WSPD", "GST", "ATMP", "WTMP", "DEWP"]
FLOOR = {"WVHT": 0.01, "APD": 0.01, "WSPD": 0.1, "GST": 0.1, "ATMP": 0.1, "WTMP": 0.1, "DEWP": 0.1}
PHYS_RANGE = {
    "WDIR": (0, 360), "WSPD": (0, 60), "GST": (0, 80), "WVHT": (0, 25),
    "DPD": (1, 30), "APD": (1, 25), "ATMP": (-10, 45), "WTMP": (0, 40), "DEWP": (-20, 40)
}
RULES = {
    "h251_k3": (251, "centred", 3.0),
    "hc7": (7, "centred", None),
    "hc13": (13, "centred", None),
    "hc25": (25, "centred", None),
    "ht13": (13, "trailing", None),
    "ht25": (25, "trailing", None),
}
FILL_LIMIT = {
    "ATMP": 6, "WTMP": 6, "DEWP": 6, "WVHT": 2, "APD": 2,
    "DPD": 2, "GST": 2, "WSPD_10m": 2, "WDIR_sin": 2, "WDIR_cos": 2
}
RF_FIXED = dict(n_estimators=150, max_depth=12, min_samples_leaf=5, max_features=0.6, n_jobs=-1, random_state=42)
XGB_FIXED = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                 objective="reg:squarederror", tree_method="hist", n_jobs=-1, random_state=42)


def mad_block_flags(series, valid, period_mask):
    """Compute 500-hour block MAD outlier flags within a specified period."""
    flags = pd.Series(False, index=series.index)
    idx = np.where(period_mask)[0]
    for s in range(0, len(idx), MAD_BLOCK_HOURS):
        pos = idx[s:s + MAD_BLOCK_HOURS]
        v = series.iloc[pos][valid.iloc[pos]].dropna()
        if v.empty:
            continue
        med = v.median()
        mad = MAD_B * np.median(np.abs(v - med))
        if mad == 0:
            continue
        flags.loc[v.index] = (np.abs(v - med) / mad) > MAD_THRESHOLD
    return flags


def old_rule(grid, complete0):
    """Evaluate 500-hour block MAD flags per variable and year without deleting rows."""
    valid = grid["has_record"] & (grid["n_missing"] <= MAX_MISSING_PER_ROW)
    is_train = grid.index <= pd.Timestamp(TRAIN_END)
    flags = pd.DataFrame(False, index=grid.index, columns=VARS)
    for c in VARS:
        flags[c] = mad_block_flags(grid[c], valid, is_train) | mad_block_flags(grid[c], valid, ~is_train)
    flags.to_pickle(OUT / "flags.pkl")

    yr = flags.index.year
    t = flags.groupby(yr).sum()
    t.loc["Total"] = t.sum()
    t.to_csv(OUT / "step6_oldrule_by_var_year.csv")

    anyf = flags.any(axis=1)
    print("== 500-HOUR BLOCK MAD FLAGS PER VARIABLE AND YEAR ==")
    print(t.to_string())
    print(f"Rows with >=1 flag: {int(anyf.sum())} ({anyf.sum() / valid.sum():.2%} of valid rows)")

    hs, fh = grid["WVHT"], flags["WVHT"]
    p95 = hs[valid & is_train].quantile(0.95)
    print(f"Hs flags: {int(fh.sum())}; mean flagged Hs {hs[fh].mean():.2f} m (overall {hs[valid].mean():.2f} m); "
          f"max {hs[fh].max():.2f} m; {(hs[fh] > hs[valid].median()).mean():.0%} above median; "
          f"{int((hs[fh] > p95).sum())} above training 95th percentile ({p95:.2f} m)")

    smp = pd.DataFrame({
        "complete samples": complete0.groupby(yr).sum(),
        "complete samples with flagged origin": (complete0 & anyf).groupby(yr).sum(),
        "complete samples with unflagged origin": (complete0 & ~anyf).groupby(yr).sum()
    }).T
    smp["Total"] = smp.sum(axis=1)
    smp.to_csv(OUT / "step6_oldrule_samples.csv")
    print(smp.to_string())
    return flags


def raw_valid(grid):
    g = grid[VARS].copy()
    bad = (~grid["has_record"]) | (grid["n_missing"] > MAX_MISSING_PER_ROW)
    g.loc[bad] = np.nan
    return g


def rule_flags(raw, span_mask, rule, thr):
    """Compute physical bound and Hampel flags strictly within span_mask."""
    w, mode, _ = RULES[rule]
    fl = pd.DataFrame(False, index=raw.index, columns=VARS)
    for c, (lo, hi) in PHYS_RANGE.items():
        v = raw[c]
        fl[c] |= span_mask & v.notna() & ((v < lo) | (v > hi))
    for c in HAMPEL_VARS:
        x = raw[c].where(span_mask).to_numpy()
        f, _, _ = hampel(x, w, mode, t=thr, floor=FLOOR[c])
        fl[c] |= f
    return fl


def masked_processed(proc, fl):
    """Mask flagged observations as NaN in the processed feature table."""
    p = proc.copy()
    colmap = {"WSPD": "WSPD_10m", "WDIR": ["WDIR_sin", "WDIR_cos"]}
    for c in VARS:
        tgt = colmap.get(c, c)
        for col in (tgt if isinstance(tgt, list) else [tgt]):
            p.loc[fl[c].to_numpy(), col] = np.nan
    return p


def causal_fill(p):
    p = p.copy()
    for c, lim in FILL_LIMIT.items():
        p[c] = p[c].ffill(limit=lim)
    return p


def train_set(proc_m, feats, handling, end_origin):
    """Assemble training features and un-imputed target Hs(t+1)."""
    y = proc_m["WVHT"].shift(-1)
    src = causal_fill(proc_m) if handling == "fill" else proc_m
    F, _ = build(src)
    X = F[feats]
    sel = (X.index <= end_origin) & y.notna().to_numpy()
    if handling in ("cc", "fill"):
        sel &= X.notna().all(axis=1).to_numpy()
    return X[sel], y[sel]


def make_model(name):
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**RF_FIXED)
    import xgboost as xgb
    return xgb.XGBRegressor(**XGB_FIXED)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rf"], choices=["rf", "xgb"])
    args = ap.parse_args()

    grid = pd.read_pickle(OUT / "grid.pkl")
    proc = pd.read_pickle(OUT / "processed.pkl")
    with open(OUT / "final_features.json") as f:
        feats = json.load(f)
    F0 = pd.read_pickle(OUT / "features.pkl")[feats]
    y0 = pd.read_pickle(OUT / "target.pkl")

    raw = raw_valid(grid)
    idx = grid.index
    complete0 = F0.notna().all(axis=1) & y0.notna()
    old_flags = old_rule(grid, complete0)

    # Calibrate Hampel thresholds via Monte Carlo simulation
    thr = {r: (t if t is not None else round(calibrated_t(w, mode), 2)) for r, (w, mode, t) in RULES.items()}
    pd.DataFrame([dict(rule=r, window_h=RULES[r][0], mode=RULES[r][1], threshold=thr[r]) for r in RULES])         .to_csv(OUT / "step6_thresholds.csv", index=False)
    print("Calibrated thresholds:", thr)

    # Summarize flag frequencies across 2020-2023 training period
    train_span = pd.Series(idx <= pd.Timestamp(TRAIN_END), index=idx)
    hs = raw["WVHT"]
    trv = hs[train_span & hs.notna()]
    p99 = trv.quantile(0.99)
    rows_sum, rows_vy, full_flags = [], [], {}

    for r in RULES:
        fl = rule_flags(raw, train_span, r, thr[r])
        full_flags[r] = fl
        t = fl[train_span.to_numpy()].groupby(idx[train_span.to_numpy()].year).sum()
        t.loc["Total"] = t.sum()
        t.insert(0, "rule", r)
        rows_vy.append(t)
        fh = fl["WVHT"]
        kept = hs[train_span & hs.notna() & ~fh]
        rows_sum.append(dict(
            rule=r, threshold=thr[r],
            hours_with_any_flag_pct=round(
                100 * fl[train_span.to_numpy()].any(axis=1).sum() / raw[train_span].notna().any(axis=1).sum(), 2
            ),
            values_flagged=int(fl.values.sum()), Hs_flagged=int(fh.sum()),
            top1pct_Hs_flagged=int((fh & (hs > p99)).sum()),
            top1pct_Hs_total=int((trv > p99).sum()), max_Hs_kept=float(kept.max())
        ))

    ofl = old_flags[train_span.to_numpy()]
    rows_sum.insert(0, dict(
        rule="old500 (rows removed)", threshold=3.0,
        hours_with_any_flag_pct=round(
            100 * ofl.any(axis=1).sum() / raw[train_span].notna().any(axis=1).sum(), 2
        ),
        values_flagged=int(ofl.values.sum()), Hs_flagged=int(ofl["WVHT"].sum()),
        top1pct_Hs_flagged=int(((hs > p99) & old_flags["WVHT"] & train_span).sum()),
        top1pct_Hs_total=int((trv > p99).sum()),
        max_Hs_kept=float(hs[train_span & hs.notna() & ~old_flags.any(axis=1)].max())
    ))

    S = pd.DataFrame(rows_sum)
    S.to_csv(OUT / "step6_flag_summary.csv", index=False)
    pd.concat(rows_vy).to_csv(OUT / "step6_flags_by_var_year.csv")
    print(f"
== FLAG SUMMARY ON 2020-2023 (top 1% = Hs > {p99:.2f} m) ==")
    print(S.to_string(index=False))

    # Export detailed log of centred 13 h Hampel flags
    lst = []
    for c in HAMPEL_VARS:
        f, sc, m = hampel(raw[c].where(train_span).to_numpy(), 13, "centred", t=thr["hc13"], floor=FLOOR[c])
        for i in np.where(f)[0]:
            lst.append(dict(time=idx[i], variable=c, value=raw[c].iat[i], local_median=m[i], score=sc[i]))
    pd.DataFrame(lst).sort_values(["variable", "time"]).to_csv(OUT / "hampel_flags_hc13.csv", index=False)

    # Compare screening rules and missing-value strategies across expanding-window folds
    configs = [("none", h) for h in ("cc", "nan", "fill")] + [("old500_drop", "cc")] +               [(r, h) for r in RULES for h in ("cc", "nan", "fill")]
    h1 = pd.Timedelta("1h")

    for model in args.models:
        res = []
        for vy in VAL_YEARS:
            v_start = pd.Timestamp(f"{vy}-01-01")
            end_origin = v_start - pd.Timedelta(hours=GAP_HOURS) - h1
            span = pd.Series(idx <= end_origin + h1, index=idx)
            va = complete0 & (F0.index >= v_start) & (F0.index < pd.Timestamp(f"{vy + 1}-01-01"))
            Xv, yv = F0[va], y0[va]
            res.append(dict(
                model="persistence", rule="-", handling="-", val_year=vy, n_train=0,
                n_val=len(yv), RMSE=rmse(yv, Xv["H_lag0"]), MAE=float(np.mean(np.abs(yv - Xv["H_lag0"])))
            ))
            fold_flags = {r: rule_flags(raw, span, r, thr[r]) for r in RULES}
            for rule, hnd in configs:
                t0 = time.time()
                if rule == "old500_drop":
                    keep = complete0 & ~old_flags.any(axis=1) & (F0.index <= end_origin)
                    Xt, yt = F0[keep], y0[keep]
                else:
                    pm = proc if rule == "none" else masked_processed(proc, fold_flags[rule])
                    pm = pm.copy()
                    vcols = [c for c in pm.columns if c not in ("has_record", "n_missing")]
                    pm.loc[~span.to_numpy(), vcols] = np.nan
                    Xt, yt = train_set(pm, feats, hnd, end_origin)
                assert Xt.index.max() + h1 <= v_start - pd.Timedelta(hours=GAP_HOURS)
                m = make_model(model).fit(Xt, yt)
                p = m.predict(Xv)
                res.append(dict(
                    model=model, rule=rule, handling=hnd, val_year=vy, n_train=len(yt), n_val=len(yv),
                    RMSE=rmse(yv, p), MAE=float(np.mean(np.abs(yv - p)))
                ))
                print(f"{model} {vy} {rule:12s} {hnd:4s} n_train={len(yt):6d} RMSE={res[-1]['RMSE']:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

        R = pd.DataFrame(res)
        R.to_csv(OUT / f"step6_results_{model}.csv", index=False)
        summ = R.groupby(["model", "rule", "handling"], sort=False).agg(
            mean_RMSE=("RMSE", "mean"), mean_MAE=("MAE", "mean"), mean_n_train=("n_train", "mean")
        ).reset_index()
        pers = summ.loc[summ.model == "persistence", "mean_RMSE"].iat[0]
        summ["RMSE_gain_vs_persistence_pct"] = 100 * (1 - summ["mean_RMSE"] / pers)
        summ = summ.sort_values("mean_RMSE")
        summ.to_csv(OUT / f"step6_summary_{model}.csv", index=False)
        print(f"
== {model.upper()} VALIDATION SUMMARY (2021-2023) ==")
        print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
