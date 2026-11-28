"""Step 4: Complete sample masks, physical range checks, and stage-by-year record counts."""
import json
import pandas as pd
from config import MAX_MISSING_PER_ROW, OUT, TRAIN_END, VARS


def main():
    grid = pd.read_pickle(OUT / "grid.pkl")
    F = pd.read_pickle(OUT / "features.pkl")
    y = pd.read_pickle(OUT / "target.pkl")
    with open(OUT / "final_features.json") as f:
        feats = json.load(f)

    idx = grid.index
    yr = idx.year
    is_train = idx <= pd.Timestamp(TRAIN_END)

    # Physical range checks on valid hourly records
    valid_row = grid["has_record"] & (grid["n_missing"] <= MAX_MISSING_PER_ROW)
    g = grid.loc[valid_row, VARS]
    print("== PHYSICAL RANGE CHECKS ==")
    print(g.agg(["min", "max"]).round(2).T.to_string())
    print("GST < WSPD:", int((g["GST"] < g["WSPD"]).sum()),
          "| APD > DPD:", int((g["APD"] > g["DPD"]).sum()),
          "| WDIR outside 0-360:", int(((g["WDIR"] < 0) | (g["WDIR"] > 360)).sum()))
    jump = grid["WVHT"].diff().abs()
    print("Hour-to-hour Hs jumps > 1.0 m:", int((jump > 1.0).sum()), "| max:", round(float(jump.max()), 2), "m")

    # Complete sample mask (all 22 predictors and target present)
    complete = F[feats].notna().all(axis=1) & y.notna()
    S = pd.DataFrame({"complete": complete, "train": is_train, "year": yr}, index=idx)
    S.to_pickle(OUT / "samples.pkl")

    # Stage-by-stage record counts per calendar year
    rows = {
        "1. Expected hours (grid)": pd.Series(1, index=idx).groupby(yr).sum(),
        "2. Hours without a record": (~grid["has_record"]).groupby(yr).sum(),
        "3. Records with >=2 missing variables": (grid["has_record"] & (grid["n_missing"] > MAX_MISSING_PER_ROW)).groupby(yr).sum(),
        "4. Valid records": valid_row.groupby(yr).sum(),
        "5. Valid but incomplete lag/target": (valid_row & ~complete).groupby(yr).sum(),
        "6. Complete samples (hourly grid)": complete.groupby(yr).sum(),
    }
    T = pd.DataFrame(rows).T
    T["Total"] = T.sum(axis=1)
    T.to_csv(OUT / "stage4_counts.csv")
    print("
== RECORD COUNTS PER STAGE AND YEAR ==")
    print(T.to_string())

    tr, te = complete & is_train, complete & ~is_train
    print("
== SAMPLE SUMMARY ==")
    print(f"Training samples (2020-2023): {int(tr.sum())}")
    print(f"Independent test samples (2024): {int(te.sum())}")


if __name__ == "__main__":
    main()
