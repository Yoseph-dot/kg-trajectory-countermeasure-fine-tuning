"""Figure 3: expert blind evaluation of M3 (rule-based) and M4 (KG trajectory-based).

(a) query-level panel-mean scores per criterion (dumbbell plot)
(b) number of queries on which M4 scored higher than, equal to, or lower than M3,
    plus the overall panel preference

Plotted directly from results/expert_eval_panel_means.csv (Appendix Table D.4).
Usage: python figures/plot_fig3_expert_eval.py
"""
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = [("accuracy", "Accuracy"), ("completeness", "Completeness"), ("improvability", "Improvability")]
INK, MID, LIGHT, GRID = "#000000", "#7F7F7F", "#D9D9D9", "#E0E0E0"
CM = 1 / 2.54


def half_up(x):
    """Two-decimal half-up rounding, as reported in the paper (3.425 -> 3.43)."""
    return Decimal(repr(round(float(x), 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def main():
    df = pd.read_csv(ROOT / "results" / "expert_eval_panel_means.csv")
    n = len(df)
    labels = list(df["query"]) + ["Mean"]
    y = list(range(n)) + [n + 0.8]          # small gap before the mean row

    fig = plt.figure(figsize=(17 * CM, 9 * CM))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.7, 1.1], wspace=0.12, left=0.07, right=0.965, top=0.80, bottom=0.14)
    counts = {}

    for j, (key, title) in enumerate(CRITERIA):
        ax = fig.add_subplot(gs[0, j])
        m4 = list(df[f"{key}_M4"]) + [df[f"{key}_M4"].mean()]
        m3 = list(df[f"{key}_M3"]) + [df[f"{key}_M3"].mean()]
        q5 = labels.index("Q5")
        ax.axhspan(y[q5] - 0.5, y[q5] + 0.5, color="#F0F0F0", zorder=0, lw=0)
        for yi, a, b, lab in zip(y, m3, m4, labels):
            big = lab == "Mean"
            ax.plot([a, b], [yi, yi], color=MID, lw=0.8, zorder=1)
            # M3 drawn as a larger open ring so it stays visible when the scores are tied
            ax.scatter(a, yi, s=46 if big else 30, facecolor="white", edgecolor=MID, lw=0.9, zorder=2)
            ax.scatter(b, yi, s=26 if big else 14, facecolor=INK, edgecolor=INK, lw=0.9, zorder=3)
        ax.axhline(n + 0.2, color=INK, lw=0.4)
        ax.set_xlim(0.8, 5.2)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylim(y[-1] + 0.7, -0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.3)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(title, fontsize=8, pad=4)
        if j == 1:
            ax.set_xlabel("Panel-mean score (1–5)")
        d = df[f"{key}_M4"] - df[f"{key}_M3"]
        counts[title] = (int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum()))
        if j == 0:
            ax.text(-0.32, 1.07, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold")

    pref = df["preference"].str.strip()
    counts["Overall preference"] = (int((pref == "M4").sum()), int((pref == "Tie").sum()), int((pref == "M3").sum()))

    ax = fig.add_subplot(gs[0, 4])
    rows = list(counts)
    for i, r in enumerate(rows):
        w, t, l = counts[r]
        left = 0
        for val, fc, hatch, tc in ((w, INK, None, "white"), (t, LIGHT, None, INK), (l, "white", "////", INK)):
            if val:
                ax.barh(i, val, left=left, height=0.55, color=fc, edgecolor=MID if fc == "white" else fc,
                        hatch=hatch, lw=0.6)
                ax.text(left + val / 2, i, str(val), ha="center", va="center", color=tc, fontsize=7.5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6) if hatch else None)
                left += val
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, n)
    ax.set_xticks(range(0, n + 1, 2))
    ax.set_xlabel(f"Number of queries (n = {n})")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.text(-0.62, 1.07, "(b)", transform=ax.transAxes, fontsize=9, fontweight="bold")

    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=MID, markersize=6, label="M3 (rule-based)"),
        Line2D([], [], marker="o", ls="", markerfacecolor=INK, markeredgecolor=INK, markersize=4, label="M4 (KG trajectory-based)"),
        Patch(facecolor=INK, edgecolor=INK, label="M4 higher / preferred"),
        Patch(facecolor=LIGHT, edgecolor=LIGHT, label="Tie"),
        Patch(facecolor="white", edgecolor=MID, hatch="////", label="M3 higher / preferred"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995),
               handletextpad=0.4, columnspacing=1.0, fontsize=7)

    out = ROOT / "figures"
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600}), ("tif", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(out / f"fig3_expert_eval.{ext}", **kw)
    print("criterion means (M4 / M3):")
    for key, title in CRITERIA:
        print(f"  {title:<13} {half_up(df[f'{key}_M4'].mean())} / {half_up(df[f'{key}_M3'].mean())}  W/T/L = {counts[title]}")
    print(f"  Overall preference W/T/L = {counts['Overall preference']}")


if __name__ == "__main__":
    main()
