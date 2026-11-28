"""Export hourly Hs and outlier flag indicators to CSV for external plotting."""
import numpy as np
import pandas as pd
from config import OUT, TRAIN_END
from hampel import hampel
from step6_outliers import FLOOR, raw_valid


def main():
    grid = pd.read_pickle(OUT / "grid.pkl")
    old = pd.read_pickle(OUT / "flags.pkl")
    thr = pd.read_csv(OUT / "step6_thresholds.csv").set_index("rule")["threshold"]
    raw = raw_valid(grid)
    idx = raw.index
    hs = raw["WVHT"].where(idx <= pd.Timestamp(TRAIN_END))

    f13, s13, _ = hampel(hs.to_numpy(), 13, "centred", t=thr["hc13"], floor=FLOOR["WVHT"])
    f251, _, _ = hampel(hs.to_numpy(), 251, "centred", t=thr["h251_k3"], floor=FLOOR["WVHT"])

    D = pd.DataFrame({
        "time": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "Hs": hs.to_numpy(),
        "flag_old500": old.any(axis=1).to_numpy().astype(int),
        "flag_hc13": f13.astype(int),
        "flag_h251": f251.astype(int),
        "score_hc13": np.where(f13, s13, np.nan)
    })
    D.to_csv(OUT / "stemplot_data.csv", index=False, na_rep="NaN")
    print(f"Saved {OUT / 'stemplot_data.csv'} ({len(D)} rows)")


if __name__ == "__main__":
    main()
