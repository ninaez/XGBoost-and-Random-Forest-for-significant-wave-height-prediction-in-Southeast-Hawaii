"""Moving-window Hampel filter with Monte Carlo threshold calibration."""
import warnings
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

B = 1.4826
FALSE_FLAG_RATE = 0.0027


def hampel(x, w, mode="centred", t=5.09, b=B, floor=0.0, min_frac=0.5, chunk=20000):
    """Apply a centred or trailing Hampel filter to an hourly series with NaNs."""
    x = np.asarray(x, float)
    if mode == "centred":
        xp = np.concatenate([np.full(w // 2, np.nan), x, np.full(w // 2, np.nan)])
    elif mode == "trailing":
        xp = np.concatenate([np.full(w - 1, np.nan), x])
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    win_all = sliding_window_view(xp, w)
    m = np.full(len(x), np.nan)
    s = np.full(len(x), np.nan)
    n = np.zeros(len(x))

    # Process in chunks to keep memory overhead bounded
    for a in range(0, len(x), chunk):
        win = win_all[a:a + chunk]
        fin = np.isfinite(win)
        n[a:a + chunk] = fin.sum(axis=1)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mm = np.nanmedian(win, axis=1)
            ss = b * np.nanmedian(np.abs(win - mm[:, None]), axis=1)
        m[a:a + chunk] = mm
        s[a:a + chunk] = ss

    s = np.maximum(s, floor)
    ok = np.isfinite(x) & (n >= np.ceil(min_frac * w)) & (s > 0)
    score = np.full(len(x), np.nan)
    score[ok] = np.abs(x[ok] - m[ok]) / s[ok]
    return ok & (score > t), score, m


def calibrated_t(w, mode="centred", seed=0):
    """Calibrate threshold t to yield a 0.27% false-positive rate on standard normal noise."""
    n = 200_000 if w <= 51 else 60_000
    z = np.random.default_rng(seed).normal(size=n)
    _, score, _ = hampel(z, w, mode, t=np.inf, min_frac=1.0)
    return float(np.nanquantile(score, 1 - FALSE_FLAG_RATE))


def false_flag_rate(w, t, mode="centred", seed=1):
    """Estimate empirical false-positive rate on standard normal noise."""
    z = np.random.default_rng(seed).normal(size=200_000 if w <= 51 else 60_000)
    f, score, _ = hampel(z, w, mode, t=t, min_frac=1.0)
    return float(f[np.isfinite(score)].mean())
