"""Step 8. Summary statistics for the expert blind evaluation (Section 5.3.3).

Input: results/expert_eval_panel_means.csv (query-level means over the four evaluators and the
panel preference, Appendix Table D.4).
Reports criterion means, win/tie/loss counts, a sign test on overall preference, and
Wilcoxon signed-rank tests on the query-level means.

Usage: python src/expert_stats.py
"""
from __future__ import annotations

import argparse

import pandas as pd
from scipy import stats

from common import resolve, round_half_up

CRITERIA = ["accuracy", "completeness", "improvability"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="results/expert_eval_panel_means.csv")
    args = ap.parse_args()
    df = pd.read_csv(resolve(args.input))

    rows = []
    for c in CRITERIA:
        m4, m3 = df[f"{c}_M4"], df[f"{c}_M3"]
        d = m4 - m3
        wins, ties, losses = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
        w = stats.wilcoxon(m4, m3)  # zero differences are dropped (zero_method="wilcox")
        rows.append({
            "criterion": c, "mean_M4": round_half_up(m4.mean()), "mean_M3": round_half_up(m3.mean()),
            "difference": round_half_up(d.mean()), "M4_higher": wins, "tie": ties, "M3_higher": losses,
            "wilcoxon_p": round(w.pvalue, 4),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    pref = df["preference"].str.strip()
    n_m4, n_tie, n_m3 = int((pref == "M4").sum()), int((pref == "Tie").sum()), int((pref == "M3").sum())
    p = stats.binomtest(n_m4, n_m4 + n_m3, 0.5).pvalue  # ties excluded
    print(f"\noverall preference: M4 {n_m4}, tie {n_tie}, M3 {n_m3}; two-sided sign test p = {p:.4f}")


if __name__ == "__main__":
    main()
