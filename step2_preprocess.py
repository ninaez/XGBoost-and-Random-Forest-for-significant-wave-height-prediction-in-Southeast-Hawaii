"""Step 2: Causal preprocessing and train-only Box-Cox parameter estimation."""
import json
import numpy as np
import pandas as pd
from scipy.stats import boxcox
from config import MAX_MISSING_PER_ROW, OUT, TRAIN_END, VARS

FFILL_VARS = ["ATMP", "WTMP", "DEWP"]
FFILL_LIMIT = 3
BOXCOX_VARS = ["DPD", "APD", "ATMP", "WTMP", "DEWP"]

# Constants for 10 m wind speed adjustment
K, CD, Z0, Z = 0.4, 1.2e-3, 9.7e-5, 4.1


def preprocess(grid):
    g = grid.copy()
    row_invalid = (~g["has_record"]) | (g["n_missing"] > MAX_MISSING_PER_ROW)
    g.loc[row_invalid, VARS] = np.nan

    # Causal forward-fill (up to 3 h) for single-variable missing records
    one_missing = g["has_record"] & (g["n_missing"] == 1)
    for c in FFILL_VARS:
        filled = g[c].ffill(limit=FFILL_LIMIT)
        m = one_missing & g[c].isna()
        g.loc[m, c] = filled[m]

    # Adjust wind speed to 10 m reference height
    g["WSPD_10m"] = g["WSPD"] * np.sqrt(K**2 / CD) / np.log(Z / Z0)
    g = g.drop(columns=["WSPD"])

    # Encode wind direction into sine and cosine components
    rad = np.deg2rad(g["WDIR"])
    g["WDIR_sin"], g["WDIR_cos"] = np.sin(rad), np.cos(rad)
    g = g.drop(columns=["WDIR"])

    # Estimate Box-Cox lambda strictly on the 2020-2023 training period
    is_train = g.index <= pd.Timestamp(TRAIN_END)
    lambdas, rows = {}, []
    for c in BOXCOX_VARS:
        x_tr = g.loc[is_train, c].dropna()
        assert (x_tr > 0).all(), f"{c} contains non-positive values"
        _, lam = boxcox(x_tr)
        lambdas[c] = float(lam)
        sk_before = x_tr.skew()
        g[c] = g[c].apply(lambda v: np.nan if pd.isna(v) else boxcox(np.array([v]), lmbda=lam)[0])
        rows.append(dict(
            variable=c, lambda_train=lam, skew_before_train=sk_before,
            skew_after_train=g.loc[is_train, c].skew(),
            skew_after_test=g.loc[~is_train, c].skew()
        ))
    return g, lambdas, pd.DataFrame(rows), int(one_missing.sum())


def main():
    grid = pd.read_pickle(OUT / "grid.pkl")
    g, lam, tbl, n1 = preprocess(grid)
    print(f"Rows with exactly 1 missing variable: {n1}")
    cnt = grid.loc[grid["has_record"] & (grid["n_missing"] == 1), VARS].isna().sum()
    print("Variables missing in single-missing rows:", cnt[cnt > 0].to_dict())
    print("Box-Cox lambda (training set):", {k: round(v, 3) for k, v in lam.items()})
    print(tbl.round(3).to_string(index=False))

    g.to_pickle(OUT / "processed.pkl")
    tbl.to_csv(OUT / "stage2_boxcox.csv", index=False)
    with open(OUT / "preproc_params.json", "w") as f:
        json.dump(lam, f, indent=2)

    # Verify independence of training outputs from test-period values
    rng = np.random.default_rng(0)
    g2 = grid.copy()
    te = g2.index > pd.Timestamp(TRAIN_END)
    for c in VARS:
        vals = g2.loc[te, c].to_numpy().copy()
        rng.shuffle(vals)
        g2.loc[te, c] = vals
    gp2, lam2, _, _ = preprocess(g2)
    tr = g.index <= pd.Timestamp(TRAIN_END)
    pd.testing.assert_frame_equal(
        g.loc[tr].drop(columns=["has_record", "n_missing"]),
        gp2.loc[tr].drop(columns=["has_record", "n_missing"])
    )
    assert lam == lam2
    print("
Leakage check passed: training outputs and lambdas are invariant to test data.")


if __name__ == "__main__":
    main()
