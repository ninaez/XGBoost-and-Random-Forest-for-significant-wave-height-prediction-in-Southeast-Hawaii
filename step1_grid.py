"""Step 1: Data audit and construction of the regular hourly grid."""
import numpy as np
import pandas as pd
from config import GRID_END, GRID_START, MISSING_CODES, OUT, RAW_CSV, VARS


def load_raw():
    df = pd.read_csv(RAW_CSV)
    df["time"] = pd.to_datetime(dict(
        year=df["#YY"], month=df["MM"], day=df["DD"],
        hour=df["hh"], minute=df["mm"]
    ))
    return df.sort_values("time").reset_index(drop=True)


def main():
    raw = load_raw()
    print("== DATA AUDIT ==")
    print("Raw records:", len(raw))
    print("Minute values (mm):", raw["mm"].unique().tolist())
    print("Duplicate timestamps:", int(raw["time"].duplicated().sum()))
    step = raw["time"].diff().dropna().value_counts().head(5)
    print("Time deltas between consecutive records:
", step)

    # Replace variable-specific NDBC missing codes with NaN
    df = raw.copy()
    for c, code in MISSING_CODES.items():
        n = int((df[c] == code).sum())
        df.loc[df[c] == code, c] = np.nan
        print(f"Missing {c} (sentinel {code}): {n}")
    print("Valid WDIR == 99 deg readings preserved:", int((raw["WDIR"] == 99.0).sum()))

    # Reindex onto a continuous hourly grid (flooring minute 40 to the hour)
    df["th"] = df["time"].dt.floor("h")
    assert not df["th"].duplicated().any(), "Duplicate hourly timestamps detected"
    df = df.set_index("th")[VARS]
    full = pd.date_range(GRID_START, GRID_END, freq="h")
    grid = df.reindex(full)
    grid.index.name = "time"
    grid["has_record"] = grid[VARS].index.isin(df.index)
    grid["n_missing"] = grid[VARS].isna().sum(axis=1)
    grid.loc[~grid["has_record"], "n_missing"] = np.nan

    grid.to_pickle(OUT / "grid.pkl")

    # Summarize record availability by calendar year
    yr = grid.index.year
    rec = grid[grid["has_record"]]
    t = pd.DataFrame({
        "expected_hours": grid.groupby(yr).size(),
        "records_present": grid.groupby(yr)["has_record"].sum(),
    })
    t["hours_without_record"] = t["expected_hours"] - t["records_present"]
    t["records_ge2_missing"] = rec.groupby(rec.index.year)["n_missing"].apply(lambda s: int((s >= 2).sum()))
    t["records_1_missing"] = rec.groupby(rec.index.year)["n_missing"].apply(lambda s: int((s == 1).sum()))
    t.loc["Total"] = t.sum()
    t.to_csv(OUT / "stage1_counts.csv")
    print("
== RECORD TABLE PER YEAR ==")
    print(t)

    # Measure contiguous outage durations
    absent = ~grid["has_record"]
    runs = (absent != absent.shift()).cumsum()[absent]
    gl = runs.groupby(runs).size()
    print("
Missing transmission gaps: count =", len(gl), "| max =", gl.max() if len(gl) else 0, "hours")


if __name__ == "__main__":
    main()
