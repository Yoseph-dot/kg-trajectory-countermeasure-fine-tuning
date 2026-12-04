"""Step 8a. Evaluator-level results and inter-rater agreement for the expert blind evaluation
(Section 5.3.3, Appendix Tables D.4 and D.5).

Input : one row per (evaluator, query) with the ratings of both responses, after the A/B
        labels have been mapped back to the models. The individual ratings are not distributed
        with this repository (evaluators are anonymized as E1, E2, ...). Columns:

          evaluator, query,
          accuracy_M4, accuracy_M3, completeness_M4, completeness_M3,
          improvability_M4, improvability_M3,
          preferred            (M4 or M3: the response the evaluator preferred overall)

Output: (1) evaluator-level means and the number of queries preferring M4 (Table D.5),
        (2) ICC(2,1) and ICC(2,k) over the ratings of the 2 x n_queries responses and over the
            M4 - M3 rating differences (two-way random effects, absolute agreement),
        (3) optionally, the query-level panel means and majority preference
            (results/expert_eval_panel_means.csv, Table D.4) with --write_panel_means.

Usage: python src/expert_agreement.py --input data/expert_ratings.csv [--write_panel_means]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import resolve, round_half_up

CRITERIA = ["accuracy", "completeness", "improvability"]


def icc2(x: np.ndarray) -> tuple[float, float]:
    """ICC(2,1) and ICC(2,k) of Shrout and Fleiss for an (n targets x k raters) matrix."""
    x = np.asarray(x, dtype=float)
    n, k = x.shape
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_err = ((x - grand) ** 2).sum() - ss_rows - ss_cols
    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))
    icc_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    icc_k = (ms_r - ms_e) / (ms_r + (ms_c - ms_e) / n)
    return icc_1, icc_k


def evaluator_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ev, g in df.groupby("evaluator", sort=True):
        row = {"evaluator": ev}
        for c in CRITERIA:
            row[f"{c} (M4/M3)"] = f"{g[f'{c}_M4'].mean():.1f} / {g[f'{c}_M3'].mean():.1f}"
        row["queries preferring M4"] = int((g["preferred"].str.strip() == "M4").sum())
        rows.append(row)
    panel = {"evaluator": "panel mean"}
    for c in CRITERIA:
        panel[f"{c} (M4/M3)"] = f"{round_half_up(df[f'{c}_M4'].mean()):.2f} / {round_half_up(df[f'{c}_M3'].mean()):.2f}"
    panel["queries preferring M4"] = f"{int((df['preferred'].str.strip() == 'M4').sum())} / {len(df)}"
    rows.append(panel)
    return pd.DataFrame(rows)


def agreement_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in CRITERIA:
        m4 = df.pivot(index="query", columns="evaluator", values=f"{c}_M4")
        m3 = df.pivot(index="query", columns="evaluator", values=f"{c}_M3")
        ratings = pd.concat([m4, m3])  # 2 x n_queries responses, rated by every evaluator
        diff = m4 - m3                 # n_queries rating differences
        r1, rk = icc2(ratings.to_numpy())
        d1, dk = icc2(diff.to_numpy())
        rows.append({"criterion": c, "ratings ICC(2,1)": round_half_up(r1), "ratings ICC(2,k)": round_half_up(rk),
                     "differences ICC(2,1)": round_half_up(d1), "differences ICC(2,k)": round_half_up(dk)})
    return pd.DataFrame(rows)


def panel_means(df: pd.DataFrame) -> pd.DataFrame:
    """Query-level means over evaluators and the majority preference (an even split is a tie)."""
    out = []
    for q, g in df.groupby("query", sort=False):
        row = {"query": q}
        for c in CRITERIA:
            row[f"{c}_M4"] = round_half_up(g[f"{c}_M4"].mean())
            row[f"{c}_M3"] = round_half_up(g[f"{c}_M3"].mean())
        votes = g["preferred"].str.strip().value_counts()
        v4, v3 = int(votes.get("M4", 0)), int(votes.get("M3", 0))
        row["preference"] = "M4" if v4 > v3 else "M3" if v3 > v4 else "Tie"
        out.append(row)
    cols = ["query"] + [f"{c}_{m}" for c in CRITERIA for m in ("M4", "M3")] + ["preference"]
    return pd.DataFrame(out)[cols]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="evaluator-level ratings CSV (see module docstring)")
    ap.add_argument("--write_panel_means", action="store_true",
                    help="write results/expert_eval_panel_means.csv from the ratings")
    args = ap.parse_args()

    df = pd.read_csv(resolve(args.input))
    print("Evaluator-level results (Table D.5)")
    print(evaluator_table(df).to_string(index=False))
    print("\nInter-rater agreement")
    print(agreement_table(df).to_string(index=False))

    if args.write_panel_means:
        out = resolve("results/expert_eval_panel_means.csv")
        panel_means(df).to_csv(out, index=False)
        print(f"\npanel means written to {out}")


if __name__ == "__main__":
    main()
