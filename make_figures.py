"""Generate residual, density contour, and wave-height regime comparison figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from config import OUT

INK, GRID = "#1f2328", "#e5e7eb"
COL = {"xgb": "#1f5fbf", "rf": "#c62828", "AR(9)": "#e08a00", "persistence": "#7a7a7a"}
NAME = {"xgb": "XGBoost", "rf": "Random Forest", "AR(9)": "AR(9)", "persistence": "Persistence"}
plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "mathtext.fontset": "dejavuserif"
})


def stats(y, p):
    b = float(np.mean(p - y))
    return dict(
        RMSE=float(np.sqrt(np.mean((p - y) ** 2))),
        rho=float(np.corrcoef(y, p)[0, 1]),
        SI=float(np.sqrt(np.mean((p - y - b) ** 2)) / np.mean(y)),
        Bias=b,
        N=len(y)
    )


def fig4(P):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
    colors = {"xgb": "#0000FF", "rf": "#FF0000"}

    for ax, m in zip(axs, ["xgb", "rf"]):
        r = P.y_true - P[m]
        ax.scatter(P.y_true, r, s=5, color=colors[m], alpha=1.0, linewidths=0)
        ax.set_xlabel(r"$\mathrm{NDBC}\ H_s\ \mathrm{(m)}$", fontsize=14)
        ax.set_ylabel(r"$\mathrm{NDBC}\ H_s\ -\ \mathrm{" + NAME[m].replace(" ", r"\ ") + r"}\ H_s$", fontsize=14)
        ax.set_xlim(1, 6.5)
        ax.set_ylim(-1, 2)
        ax.set_xticks([1, 2, 3, 4, 5, 6])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1, 1.5, 2])
        ax.set_yticklabels(["-1", "-0.5", "0", "0.5", "1", "1.5", "2"])
        ax.grid(True, color="#d0d0d0", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(direction="in", top=True, right=True, length=4, width=1.2, labelsize=12)
        for spine in ax.spines.values():
            spine.set_linewidth(1.3)
            spine.set_color("black")

    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / "fig4_residuals.png", dpi=300)
    plt.close(fig)


def fig5(P):
    levels = [0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0001]
    lo, hi = 0, 5.5
    g = np.linspace(lo, hi, 200)
    X, Y = np.meshgrid(g, g)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))

    for ax, m in zip(axs, ["xgb", "rf"]):
        y, p = P.y_true.to_numpy(), P[m].to_numpy()
        k = gaussian_kde(np.vstack([p, y]))
        Z = k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
        Z /= Z.max()
        cf = ax.contourf(X, Y, Z, levels=levels, cmap="YlOrRd")
        ax.contour(X, Y, Z, levels=levels[:-1], colors="k", linewidths=0.4)
        ax.plot([lo, hi], [lo, hi], "--", color="#c62828", lw=1.2)
        s = stats(y, p)
        ax.text(
            0.04, 0.96,
            f"RMSE = {s['RMSE']:.4f} m
$\rho$ = {s['rho']:.4f}
SI = {s['SI']:.4f}
"
            f"Bias = {s['Bias']:.4f} m
N = {s['N']}",
            transform=ax.transAxes, va="top", fontsize=11,
            bbox=dict(facecolor="white", edgecolor=INK, lw=0.7)
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.set_xlabel(NAME[m] + r" $H_s$ (m)", fontsize=12)
        ax.set_ylabel(r"NDBC $H_s$ (m)", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(color=GRID, lw=0.6)
        cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Normalised density", fontsize=12)
        cbar.ax.tick_params(labelsize=10.5)

    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / "fig5_density.png", dpi=300)
    plt.close(fig)


def fig6():
    models = ["persistence", "AR(9)", "xgb", "rf"]
    T = {m: pd.read_csv(OUT / f"final_by_height_{m}.csv") for m in models}
    labels = [
        f"{r}
(n = {n:,})"
        for r, n in zip(T["rf"].range.str.replace(" - inf m", "+ m").str.replace(" - ", "-"), T["rf"].n)
    ]
    x = np.arange(len(labels))
    w = 0.2
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))

    for ax, col, ttl in zip(axs, ["RMSE", "bias"], ["RMSE by wave-height range", "Bias (predicted - observed)"]):
        for i, m in enumerate(models):
            ax.bar(x + (i - 1.5) * w, T[m][col], w - 0.02, color=COL[m], label=NAME[m])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel(f"{col} (m)" if col == "RMSE" else "Bias (m)")
        ax.set_title(ttl, loc="left", fontsize=14)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axs[0].legend(frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_by_height.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    P = pd.read_csv(OUT / "final_predictions.csv", index_col=0, parse_dates=True)
    fig4(P)
    fig5(P)
    fig6()
    print("Saved fig4_residuals.png, fig5_density.png, fig6_by_height.png in", OUT)
