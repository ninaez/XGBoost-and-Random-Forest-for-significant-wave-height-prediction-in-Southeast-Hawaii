"""Step 6: Stem plots comparing outlier flags across storm and spike windows (2020-2023)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import OUT, TRAIN_END
from hampel import hampel
from step6_outliers import FLOOR, raw_valid

INK, MUTED, GRID, LINE, ACCENT = "#1f2328", "#6b7280", "#e5e7eb", "#4b5563", "#d9480f"


def main():
    grid = pd.read_pickle(OUT / "grid.pkl")
    old = pd.read_pickle(OUT / "flags.pkl")
    thr = pd.read_csv(OUT / "step6_thresholds.csv").set_index("rule")["threshold"]
    raw = raw_valid(grid)
    idx = raw.index
    hs = raw["WVHT"].where(idx <= pd.Timestamp(TRAIN_END))

    f13, s13, _ = hampel(hs.to_numpy(), 13, "centred", t=thr["hc13"], floor=FLOOR["WVHT"])
    f251, _, _ = hampel(hs.to_numpy(), 251, "centred", t=thr["h251_k3"], floor=FLOOR["WVHT"])
    rules = [
        ("Original rule: 500 h blocks, k = 3 (row removed if ANY variable flagged)", old.any(axis=1).to_numpy()),
        (f"Hampel centred 13 h, calibrated k = {thr['hc13']:.2f} (Hs flags)", f13),
        ("Hampel centred 251 h, k = 3 (Hs flags)", f251)
    ]

    sc = pd.Series(np.where(f13, s13, np.nan), index=idx).dropna().sort_values(ascending=False)
    centres = [sc.index[0], sc.index[1]] if len(sc) > 1 else list(sc.index)
    wins = [(pd.Timestamp("2022-11-24"), pd.Timestamp("2022-12-01"), "Largest storm, 24 Nov - 1 Dec 2022")]
    wins += [
        (c - pd.Timedelta("24h"), c + pd.Timedelta("24h"), f"13 h Hampel top score #{i + 1}: {c:%d %b %Y %H:%M}")
        for i, c in enumerate(centres)
    ]

    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED
    })
    fig, axs = plt.subplots(len(rules), len(wins), figsize=(13, 8.5), gridspec_kw={"width_ratios": [2, 1, 1]})
    for r, (rname, flg) in enumerate(rules):
        fs = pd.Series(flg, index=idx)
        for c, (a, b, wname) in enumerate(wins):
            ax = axs[r, c]
            seg = hs[a:b]
            fseg = fs[a:b] & seg.notna()
            ax.plot(seg.index, seg.values, color=LINE, lw=1.2, zorder=2)
            if fseg.any():
                ml, sl, _ = ax.stem(seg.index[fseg], seg[fseg].values, basefmt=" ")
                plt.setp(sl, color=ACCENT, lw=1)
                plt.setp(ml, color=ACCENT, ms=4)
            ax.set_ylim(0, max(seg.max() * 1.1, 1))
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.text(0.01, 0.97, f"{int(fseg.sum())} flagged", transform=ax.transAxes, va="top", color=INK)
            if r == 0:
                ax.set_title(wname, color=INK, fontsize=9, loc="left")
            if c == 0:
                ax.set_ylabel("Hs (m)")
            ax.tick_params(axis="x", labelrotation=30)
        axs[r, 0].annotate(
            rname, xy=(0, 1.13 if r else 1.22), xycoords="axes fraction",
            fontsize=9, fontweight="bold", color=INK
        )

    fig.suptitle(
        "NDBC 51004, Hs (line) and hours flagged by each rule (stems), train period 2020-2023",
        x=0.01, ha="left", fontsize=11, color=INK
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.5)
    fig.savefig(OUT / "step6_stemplots.png", dpi=150)
    print("Saved", OUT / "step6_stemplots.png")


if __name__ == "__main__":
    main()
