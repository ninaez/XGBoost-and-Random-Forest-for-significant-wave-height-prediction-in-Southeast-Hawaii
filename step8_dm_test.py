"""Compute pairwise Diebold-Mariano (DM) tests on 2024 holdout test predictions."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from config import OUT


def dm_test(y_true, pred1, pred2, lags=24, loss="mse"):
    """Two-sided Diebold-Mariano test with Newey-West long-run variance."""
    e1 = np.asarray(y_true, float) - np.asarray(pred1, float)
    e2 = np.asarray(y_true, float) - np.asarray(pred2, float)
    if loss == "mse":
        d = e1**2 - e2**2
    elif loss == "mae":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError("loss must be 'mse' or 'mae'")

    n = len(d)
    d_mean = np.mean(d)
    var_d = np.var(d, ddof=0)

    for k in range(1, lags + 1):
        cov_k = np.mean((d[k:] - d_mean) * (d[:-k] - d_mean))
        var_d += 2.0 * (1.0 - k / (lags + 1)) * cov_k

    dm_stat = d_mean / np.sqrt(var_d / n)
    p_val = 2.0 * norm.sf(np.abs(dm_stat))
    return float(dm_stat), float(p_val)


def main():
    preds = pd.read_csv(OUT / "final_predictions.csv", index_col=0, parse_dates=True)
    y = preds["y_true"]

    pairs = [
        ("Random Forest vs XGBoost", "rf", "xgb"),
        ("Random Forest vs AR(9)", "rf", "AR(9)"),
        ("XGBoost vs AR(9)", "xgb", "AR(9)"),
        ("Random Forest vs Persistence", "rf", "persistence"),
        ("XGBoost vs Persistence", "xgb", "persistence"),
        ("AR(9) vs Persistence", "AR(9)", "persistence"),
        ("Random Forest (Full vs Hs-only)", "rf", "rf_Hs_only"),
        ("XGBoost (Full vs Hs-only)", "xgb", "xgb_Hs_only"),
    ]

    rows = []
    for label, m1, m2 in pairs:
        if m1 not in preds.columns or m2 not in preds.columns:
            continue
        stat_mse, p_mse = dm_test(y, preds[m1], preds[m2], lags=24, loss="mse")
        rows.append(dict(
            comparison=label,
            DM_stat_MSE=round(stat_mse, 4),
            p_value_MSE=round(p_mse, 4),
        ))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "final_dm_tests.csv", index=False)
    print("== DIEBOLD-MARIANO TEST RESULTS (2024 HOLDOUT SET, NEWEY-WEST 24 LAGS) ==")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
