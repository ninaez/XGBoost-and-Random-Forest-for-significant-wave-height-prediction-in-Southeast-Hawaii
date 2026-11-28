"""Step 3: Lag/rolling feature engineering, target alignment, and train-only feature selection."""
import json
import numpy as np
import pandas as pd
from config import OUT, TRAIN_END

LAGS = (0, 1, 6, 12, 24)
ROLLS = (6, 12, 24)
EXOG = ["month", "day", "WDIR_sin", "WDIR_cos", "WSPD_10m", "GST", "DPD", "APD", "ATMP", "WTMP", "DEWP"]
SELECT_THRESHOLD = 0.01


def build(proc):
    """Construct lag features, trailing rolling statistics, covariates, and Hs(t+1) target."""
    H = proc["WVHT"]
    F = pd.DataFrame(index=proc.index)
    for L in LAGS:
        F[f"H_lag{L}"] = H.shift(L)
    for W in ROLLS:
        r = H.rolling(W, min_periods=W)
        F[f"H_roll{W}_mean"] = r.mean()
        F[f"H_roll{W}_std"] = r.std()
    F["month"] = F.index.month
    F["day"] = F.index.day
    for c in EXOG[2:]:
        F[c] = proc[c]
    F["hour"] = F.index.hour
    F["year"] = F.index.year
    y = H.shift(-1)
    return F, y


def assert_alignment(proc, F, y):
    """Verify exact elapsed-time offsets for target, lags, and trailing rolling windows."""
    H = proc["WVHT"]
    h = pd.Timedelta("1h")
    ok = F.notna().all(axis=1) & y.notna()
    idx = F.index[ok]
    assert (H.reindex(idx + h).values == y[ok].values).all(), "Target offset != +1 h"
    for L in LAGS:
        assert (H.reindex(idx - L * h).values == F.loc[ok, f"H_lag{L}"].values).all(), f"Lag {L} offset mismatch"
    for W in ROLLS:
        sample = idx[:: max(len(idx) // 300, 1)]
        for t in sample:
            win = H.loc[t - (W - 1) * h: t]
            assert len(win) == W and win.notna().all()
            assert np.isclose(win.mean(), F.at[t, f"H_roll{W}_mean"])
            assert np.isclose(win.std(), F.at[t, f"H_roll{W}_std"])
    print(f"Alignment verified on {ok.sum()} complete samples.")


def main():
    proc = pd.read_pickle(OUT / "processed.pkl")
    F, y = build(proc)
    assert_alignment(proc, F, y)

    is_train = F.index <= pd.Timestamp(TRAIN_END)
    complete = F.notna().all(axis=1) & y.notna()
    tr = complete & is_train
    te = complete & ~is_train
    print(f"Complete samples before outlier screening: total={complete.sum()}, train={tr.sum()}, test={te.sum()}")

    # Compute Pearson correlation against Hs(t+1) using training samples only
    corr = F.loc[tr].apply(lambda s: s.corr(y[tr]))
    sel = pd.DataFrame({"r_vs_target_t+1": corr, "abs_r": corr.abs()})
    sel["passes_threshold_0.01"] = sel["abs_r"] >= SELECT_THRESHOLD
    sel = sel.sort_values("abs_r", ascending=False)
    sel.to_csv(OUT / "stage3_selection.csv")
    print("
== CORRELATION WITH Hs(t+1) (TRAINING SET) ==")
    print(sel.round(4).to_string())

    # Exclude calendar year; retain WDIR_cos alongside WDIR_sin for circular completeness
    final = [c for c in sel.index[sel["passes_threshold_0.01"]] if c != "year"]
    if "WDIR_sin" in final and "WDIR_cos" not in final:
        final.insert(final.index("WDIR_sin") + 1, "WDIR_cos")
    print("
Selected features:", final, f"({len(final)} features)")
    print("Excluded features:", [c for c in F.columns if c not in final])

    F.to_pickle(OUT / "features.pkl")
    y.to_pickle(OUT / "target.pkl")
    with open(OUT / "final_features.json", "w") as f:
        json.dump(final, f, indent=2)


if __name__ == "__main__":
    main()
