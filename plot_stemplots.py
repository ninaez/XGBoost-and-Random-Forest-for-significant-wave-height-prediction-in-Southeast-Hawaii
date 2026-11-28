"""Standalone script to render outlier comparison stem plots from exported CSV."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID, LINE, ACCENT = "#1f2328", "#6b7280", "#e5e7eb", "#4b5563", "#f4a405"
RULES = [
    ("flag_old500", "Original rule: 500 h blocks, k = 3 (row removed if ANY variable flagged)"),
    ("flag_hc13", "Hampel centred 13 h, calibrated k = 5.09 (Hs flags)"),
    ("flag_h251", "Hampel centred 251 h, k = 3 (Hs flags)"),
]


def windows(D):
    """Select the largest storm period and the two highest-scoring 13 h Hampel events."""
    w = [(pd.Timestamp("2022-11-24"), pd.Timestamp("2022-12-01"), "Largest storm, 24 Nov - 1 Dec 2022")]
    top = D.dropna(subset=["score_hc13"]).sort_values("score_hc13", ascending=False).time.head(2)
    for i, c in enumerate(top):
        w.append((
            c - pd.Timedelta("24h"), c + pd.Timedelta("24h"),
            f"13 h Hampel top score #{i + 1}: {c:%d %b %Y %H:%M}"
        ))
    return w


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(here / "outputs" / "stemplot_data.csv"))
    ap.add_argument("--out", default=str(here / "outputs" / "fig7_stemplots.png"))
    a = ap.parse_args()

    D = pd.read_csv(a.csv, parse_dates=["time"])
    hs = D.set_index("time")["Hs"]
    wins = windows(D)

    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED
    })
    fig, axs = plt.subplots(
        len(RULES), len(wins), figsize=(13, 8.5),
        gridspec_kw={"width_ratios": [2] + [1] * (len(wins) - 1)}
    )
    for r, (col, rname) in enumerate(RULES):
        flags = D.set_index("time")[col].astype(bool)
        for c, (start, end, wname) in enumerate(wins):
            ax = axs[r, c]
            seg = hs[start:end]
            fseg = flags[start:end] & seg.notna()
            ax.plot(seg.index, seg.values, color=LINE, lw=1.2, zorder=2)
            if fseg.any():
                ml, sl, _ = ax.stem(seg.index[fseg], seg[fseg].values, basefmt=" ")
                plt.setp(sl, color=ACCENT, lw=1)
                plt.setp(ml, color=ACCENT, ms=4)
            ax.set_ylim(0, max(np.nanmax(seg.values) * 1.1, 1))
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
            rname, xy=(0, 1.22 if r == 0 else 1.13), xycoords="axes fraction",
            fontsize=9, fontweight="bold", color=INK
        )

    fig.suptitle(
        "NDBC 51004, Hs (line) and hours flagged by each rule (stems), train period 2020-2023",
        x=0.01, ha="left", fontsize=11, color=INK
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.5)
    out = Path(a.out)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print("Saved", out, "and", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
