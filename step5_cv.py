"""Step 5: Expanding-window validation verification and baseline comparison with fixed parameters."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import OUT, TRAIN_END
from cvsplit import make_folds, verify_folds

RF_FIXED = dict(n_estimators=150, max_depth=12, min_samples_leaf=5, max_features=0.6, n_jobs=2, random_state=42)
XGB_FIXED = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                 objective="reg:squarederror", tree_method="hist", n_jobs=-1, random_state=42)


def models():
    out = {"RF fixed settings": lambda: RandomForestRegressor(**RF_FIXED)}
    try:
        from xgboost import XGBRegressor
        out["XGBoost fixed settings"] = lambda: XGBRegressor(**XGB_FIXED)
    except ImportError:
        print("xgboost not installed: skipping XGBoost check")
    return out


def metrics(y, p):
    return dict(
        RMSE=float(np.sqrt(mean_squared_error(y, p))),
        MAE=float(mean_absolute_error(y, p)),
        R2=float(r2_score(y, p))
    )


def main():
    F = pd.read_pickle(OUT / "features.pkl")
    y = pd.read_pickle(OUT / "target.pkl")
    S = pd.read_pickle(OUT / "samples.pkl")
    with open(OUT / "final_features.json") as f:
        feats = json.load(f)

    ok = S["complete"].values
    Xall, yall = F.loc[ok, feats], y[ok]

    # Export complete datasets for reference
    exp = pd.concat([Xall, yall.rename("y")], axis=1)
    exp[exp.index <= pd.Timestamp(TRAIN_END)].to_csv(OUT / "dataset_trainperiod.csv", index_label="time")
    exp[exp.index > pd.Timestamp(TRAIN_END)].to_csv(OUT / "dataset_test2024.csv", index_label="time")

    trainperiod = Xall.index <= pd.Timestamp(TRAIN_END)
    X, yt = Xall[trainperiod], yall[trainperiod]
    t = X.index
    print(f"Training period samples (2020-2023): {len(X)}")

    f0 = make_folds(t)
    tbl = verify_folds(t, f0)
    print("
== EXPANDING-WINDOW FOLDS ==")
    print(tbl.to_string(index=False))
    tbl.to_csv(OUT / "stage5_folds.csv", index=False)

    rows = []
    for name, make in models().items():
        for (tr, va), vy in zip(f0, (2021, 2022, 2023)):
            m = make().fit(X.iloc[tr], yt.iloc[tr])
            r = metrics(yt.iloc[va], m.predict(X.iloc[va]))
            rows.append(dict(strategy=name, validation_year=vy, n_train=len(tr), n_val=len(va), **r))
    for (tr, va), vy in zip(f0, (2021, 2022, 2023)):
        r = metrics(yt.iloc[va], X["H_lag0"].iloc[va])
        rows.append(dict(strategy="Persistence Hs(t)", validation_year=vy, n_train=0, n_val=len(va), **r))

    R = pd.DataFrame(rows)
    R.to_csv(OUT / "stage5_quick_cv.csv", index=False)
    print("
== VALIDATION CHECK (FIXED PARAMETERS, UNFILTERED VALIDATION) ==")
    print(R.round(4).to_string(index=False))
    print("
Mean RMSE across folds:")
    print(R.groupby("strategy")["RMSE"].mean().round(4).to_string())


if __name__ == "__main__":
    main()
