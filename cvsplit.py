"""Timestamp-based expanding-window validation splitter."""
import numpy as np
import pandas as pd

GAP_HOURS = 24
VAL_YEARS = (2021, 2022, 2023)


def make_folds(origin_times, train_keep=None, gap_hours=GAP_HOURS):
    """Build expanding-window (train_idx, val_idx) splits with a boundary buffer."""
    t = pd.DatetimeIndex(origin_times)
    keep = np.ones(len(t), bool) if train_keep is None else np.asarray(train_keep, bool)
    h = pd.Timedelta("1h")
    folds = []
    for vy in VAL_YEARS:
        v_start, v_end = pd.Timestamp(f"{vy}-01-01"), pd.Timestamp(f"{vy + 1}-01-01")
        tr = np.where(((t + h) <= (v_start - pd.Timedelta(hours=gap_hours))) & keep)[0]
        va = np.where((t >= v_start) & (t < v_end))[0]
        folds.append((tr, va))
    return folds


def verify_folds(origin_times, folds, gap_hours=GAP_HOURS):
    """Assert chronological separation and absence of target leakage across folds."""
    t = pd.DatetimeIndex(origin_times)
    h = pd.Timedelta("1h")
    rows = []
    for (tr, va), vy in zip(folds, VAL_YEARS):
        v_start = pd.Timestamp(f"{vy}-01-01")
        assert len(set(tr) & set(va)) == 0, "Train and validation indices overlap"
        assert (t[tr] + h).max() <= v_start - pd.Timedelta(hours=gap_hours), "Target crosses fold boundary"
        assert t[tr].max() < t[va].min(), "Training period is not strictly prior to validation"
        assert t[va].min() >= v_start and t[va].max() < pd.Timestamp(f"{vy + 1}-01-01")
        assert t[va].max() < pd.Timestamp("2024-01-01"), "Holdout test year entered validation"
        rows.append(dict(
            fold=f"validate {vy}", n_train=len(tr), n_val=len(va),
            train_from=t[tr].min(), train_to=t[tr].max(),
            val_from=t[va].min(), val_to=t[va].max()
        ))
    return pd.DataFrame(rows)
