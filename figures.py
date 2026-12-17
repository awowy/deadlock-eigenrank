"""
figures.py
==========
Draw every figure of the paper from results/summary.json and the data files.

    python main.py      # first, to create results/
    python figures.py   # then, figures go to figures/
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.patches import FancyBboxPatch         # noqa: E402

from main import BRACKETS, load_counters, load_heroes  # noqa: E402
from eigenrank import build_matchup_matrix, power_iteration, win_rates  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

COL_W = 3.3                     # one IEEE column, inches
FULL_W = 6.9                    # both columns
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
C_ALL, C_LOW, C_HIGH, C_GREY = "#1f4e79", "#2e8b57", "#c0392b", "#7f7f7f"
COLORS = {"all": C_ALL, "low": C_LOW, "high": C_HIGH}

with open(os.path.join(HERE, "results", "summary.json")) as f:
    S = json.load(f)
ids, names = load_heroes()
n = len(names)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("saved figures/" + name)


# ---------------------------------------------------------------- Fig. 1
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(COL_W, 1.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.1)
    ax.axis("off")
    boxes = [
        (0.0, 1.9, "Deadlock API\nhero-counter-stats", "#dbe7f3"),
        (3.45, 1.9, "Counts\n$W_{ij}$, $M_{ij}$", "#dbe7f3"),
        (6.9, 1.9, "Matchup matrix\n$a_{ij}=\\frac{W_{ij}+1}{M_{ij}+2}$", "#fdebd0"),
        (6.9, 0.1, "Power iteration\n$x_{k+1}=Ax_k/\\|Ax_k\\|_1$", "#fdebd0"),
        (3.45, 0.1, "Perron vector\n$Ar=\\lambda_1 r$", "#d5f5e3"),
        (0.0, 0.1, "Hero ranking\n+ evaluation", "#d5f5e3"),
    ]
    w, h = 3.1, 1.05
    for x, y, txt, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=c, ec="#333333", lw=0.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.6)
    arrow = dict(arrowstyle="-|>", lw=0.7, color="#333333", mutation_scale=7)
    ax.annotate("", (3.45, 2.42), (3.1, 2.42), arrowprops=arrow)
    ax.annotate("", (6.9, 2.42), (6.55, 2.42), arrowprops=arrow)
    ax.annotate("", (8.45, 1.15), (8.45, 1.9), arrowprops=arrow)
    ax.annotate("", (6.55, 0.62), (6.9, 0.62), arrowprops=arrow)
    ax.annotate("", (3.1, 0.62), (3.45, 0.62), arrowprops=arrow)
    save(fig, "fig1_pipeline.png")


# ---------------------------------------------------------------- Fig. heatmap
def fig_heatmap():
    W, M = load_counters("all", ids)
    A = build_matchup_matrix(W, M)
    r = power_iteration(A).eigenvector
    order = np.argsort(-r)
    B = A[np.ix_(order, order)].copy()
    B[np.eye(n, dtype=bool)] = np.nan
    fig, ax = plt.subplots(figsize=(COL_W, 3.55))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e0e0e0")
    im = ax.imshow(B, cmap=cmap, vmin=0.37, vmax=0.63, interpolation="nearest")
    lab = [f"{k + 1}. {names[i]}" for k, i in enumerate(order)]
    ax.set_xticks(range(n))
    ax.set_xticklabels([names[i] for i in order], rotation=90, fontsize=3.9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(lab, fontsize=3.9)
    ax.set_xlabel("Enemy hero $j$", fontsize=6.5)
    ax.set_ylabel("Hero $i$ (sorted by eigenvector rank)", fontsize=6.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.015)
    cb.set_label("$a_{ij}$ (smoothed win rate of $i$ vs $j$)")
    cb.ax.tick_params(labelsize=5)
    cb.ax.yaxis.label.set_size(6)
    save(fig, "fig3_heatmap.png")


# ---------------------------------------------------------------- Fig. convergence
def fig_convergence():
    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    for b, lab in BRACKETS.items():
        h = S["brackets"][b]["history"]
        ax.semilogy(range(1, len(h) + 1), h, "o-", ms=3, color=COLORS[b], label=lab)
    q = S["brackets"]["all"]["ratio_l2_l1"]
    h0 = S["brackets"]["all"]["history"][0]
    k = np.arange(1, 9)
    ax.semilogy(k, h0 * q ** (k - 1), "--", color=C_GREY, lw=0.9,
                label=r"$c\,|\lambda_2/\lambda_1|^{k}$ (all ranks)")
    ax.axhline(1e-12, color="k", lw=0.5, ls=":")
    ax.text(1.05, 2.2e-12, "tolerance $10^{-12}$", fontsize=6)
    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel(r"$\|x_k - x_{k-1}\|_1$")
    ax.set_xticks(k)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "fig4_convergence.png")


# ---------------------------------------------------------------- Fig. scatter
def fig_scatter():
    W, M = load_counters("all", ids)
    A = build_matchup_matrix(W, M)
    r = power_iteration(A).eigenvector * n
    wr = 100 * win_rates(W, M)
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    ax.scatter(wr, r, s=10, color=C_ALL, zorder=3, lw=0)
    c = np.polyfit(wr, r, 1)
    xs = np.linspace(wr.min() - 0.3, wr.max() + 0.3, 10)
    ax.plot(xs, np.polyval(c, xs), color=C_GREY, lw=0.8, ls="--", zorder=2)
    order = np.argsort(-r)
    top, bot = list(order[:4]), list(order[-3:])
    for k, i in enumerate(top):           # labels to the left, stacked
        ax.annotate(names[i], (wr[i], r[i]), xytext=(wr.max() - 3.2, 1.16 - 0.022 * k),
                    textcoords="data", fontsize=6, ha="right", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=C_GREY))
    for k, i in enumerate(bot[::-1]):     # labels to the right, stacked
        ax.annotate(names[i], (wr[i], r[i]), xytext=(wr.min() + 2.2, 0.875 + 0.022 * k),
                    textcoords="data", fontsize=6, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=C_GREY))
    ax.set_xlabel("Overall win rate (%)")
    ax.set_ylabel(r"Eigenvector score $n\,r_i$")
    rho = S["brackets"]["all"]["spearman_vs_wr"]
    ax.text(0.03, 0.93, f"Spearman $\\rho$ = {rho:.4f}", transform=ax.transAxes, fontsize=6.6)
    save(fig, "fig5_scatter.png")


# ---------------------------------------------------------------- Fig. slope chart
def fig_slope():
    lo_W, lo_M = load_counters("low", ids)
    hi_W, hi_M = load_counters("high", ids)
    rl = power_iteration(build_matchup_matrix(lo_W, lo_M)).eigenvector
    rh = power_iteration(build_matchup_matrix(hi_W, hi_M)).eigenvector
    kl = np.empty(n, int)
    kl[np.argsort(-rl)] = np.arange(1, n + 1)
    kh = np.empty(n, int)
    kh[np.argsort(-rh)] = np.arange(1, n + 1)
    d = kl - kh
    show = list(np.argsort(d)[::-1][:5]) + list(np.argsort(d)[:5])
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    for i in range(n):
        if i not in show:
            ax.plot([0, 1], [kl[i], kh[i]], color="#d0d0d0", lw=0.5, zorder=1)
    def spread(vals, gap=1.6):
        """Move label positions apart so that no two are closer than gap."""
        idx = np.argsort(vals)
        pos = np.array(vals, float)[idx]
        for k in range(1, len(pos)):
            pos[k] = max(pos[k], pos[k - 1] + gap)
        out = np.empty(len(pos))
        out[idx] = pos
        return out
    yl, yr = spread([kl[i] for i in show]), spread([kh[i] for i in show])
    for k, i in enumerate(show):
        col = C_LOW if d[i] > 0 else C_HIGH
        ax.plot([0, 1], [kl[i], kh[i]], color=col, lw=1.1, zorder=3, marker="o", ms=2.5)
        ax.text(-0.04, yl[k], f"{names[i]} {kl[i]}", ha="right", va="center", fontsize=5.8)
        ax.text(1.04, yr[k], f"{kh[i]} {names[i]}", ha="left", va="center", fontsize=5.8)
    ax.set_ylim(n + 1, 0)
    ax.set_xlim(-0.75, 1.75)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Initiate-Mystic\n(low)", "Oracle-Eternus\n(high)"])
    ax.set_yticks([])
    for s in ["left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig6_slope.png")


# ---------------------------------------------------------------- Fig. simulation
def fig_simulation():
    rows = S["schedule_bias"]
    b = [r["beta"] for r in rows]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.plot(b, [r["spearman_eig"] for r in rows], "o-", color=C_ALL, ms=3.5,
            label=r"Eigenvector, Spearman $\rho$")
    ax.plot(b, [r["spearman_wr"] for r in rows], "s--", color=C_HIGH, ms=3.2,
            label=r"Win rate, Spearman $\rho$")
    ax.plot(b, [r["kendall_eig"] for r in rows], "o-", color=C_ALL, ms=3.5,
            alpha=0.45, label=r"Eigenvector, Kendall $\tau$")
    ax.plot(b, [r["kendall_wr"] for r in rows], "s--", color=C_HIGH, ms=3.2,
            alpha=0.45, label=r"Win rate, Kendall $\tau$")
    ax.set_xlabel(r"Schedule bias $\beta$")
    ax.set_ylabel("Agreement with true order")
    ax.set_xticks(b)
    ax.set_ylim(0.55, 1.01)
    ax.legend(frameon=False, loc="lower left", ncol=1)
    save(fig, "fig7_simulation.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_heatmap()
    fig_convergence()
    fig_scatter()
    fig_slope()
    fig_simulation()
