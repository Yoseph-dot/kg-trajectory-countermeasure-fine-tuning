"""Step 7. Automatic evaluation: BERTScore F1 and cosine similarity (Section 5.2).

Scores each prediction against the reference answer of the same held-out set.

Usage: python src/evaluate_similarity.py --predictions outputs/M4_kg_test.jsonl
Writes <predictions>_scores.csv (per sample) and <predictions>_summary.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import load_yaml, read_jsonl, resolve


def bertscore_f1(cands, refs, cfg):
    from bert_score import score

    _, _, f1 = score(cands, refs, model_type=cfg["model_type"], lang=cfg["lang"],
                     batch_size=cfg["batch_size"], verbose=False)
    return f1.numpy()


def cosine(cands, refs, cfg):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cfg["model_name"])
    a = model.encode(cands, batch_size=cfg["batch_size"], normalize_embeddings=True, convert_to_numpy=True)
    b = model.encode(refs, batch_size=cfg["batch_size"], normalize_embeddings=True, convert_to_numpy=True)
    return np.sum(a * b, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    args = ap.parse_args()
    cfg = load_yaml("eval")

    rows = [r for r in read_jsonl(args.predictions) if r.get("reference")]
    cands = [r["prediction"] for r in rows]
    refs = [r["reference"] for r in rows]

    df = pd.DataFrame({"id": [r["id"] for r in rows]})
    df["bertscore_f1"] = bertscore_f1(cands, refs, cfg["bertscore"])
    df["cosine_similarity"] = cosine(cands, refs, cfg["cosine"])

    stem = resolve(args.predictions).with_suffix("")
    df.to_csv(f"{stem}_scores.csv", index=False, encoding="utf-8-sig")
    summary = {
        "n_samples": len(df),
        "bertscore_f1_mean": round(float(df["bertscore_f1"].mean()), 4),
        "cosine_similarity_mean": round(float(df["cosine_similarity"].mean()), 4),
        "bertscore_model": cfg["bertscore"]["model_type"],
        "cosine_model": cfg["cosine"]["model_name"],
    }
    with open(f"{stem}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
