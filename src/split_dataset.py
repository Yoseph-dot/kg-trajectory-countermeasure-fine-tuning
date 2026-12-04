"""Step 4. Split a QA dataset 8:2 into train and held-out test sets (Section 5.1).

Each dataset is split independently; a model is evaluated only on the held-out part of
its own dataset.

Usage:
  python src/split_dataset.py --input data/processed/qa_kg_trajectory.jsonl --name kg
  python src/split_dataset.py --input data/processed/qa_rule_based.jsonl --name rule
"""
from __future__ import annotations

import argparse
import random

from common import load_yaml, read_jsonl, resolve, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--name", required=True, help="prefix for output files, e.g. kg or rule")
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    idx = list(range(len(rows)))
    random.Random(args.seed).shuffle(idx)
    n_test = round(len(rows) * args.test_ratio)
    test = [rows[i] for i in idx[:n_test]]
    train = [rows[i] for i in idx[n_test:]]

    out = resolve(load_yaml("paths")["splits_dir"])
    write_jsonl(out / f"{args.name}_train.jsonl", train)
    write_jsonl(out / f"{args.name}_test.jsonl", test)
    print(f"{args.name}: train {len(train):,} / test {len(test):,} -> {out}")


if __name__ == "__main__":
    main()
