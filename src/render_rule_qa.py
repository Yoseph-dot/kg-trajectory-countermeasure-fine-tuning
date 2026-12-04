"""Step 3b. Build the rule-based QA dataset (Section 3.3.1, Appendices A and B).

COSAS rows: each accident type (a combination of road type, accident object, situation,
violation and optional attributes) becomes one question; its mapped countermeasures are
grouped into road geometry / traffic safety facilities / traffic operations.

Seoul records: each identified site problem becomes one question; the countermeasure that
was actually implemented is the answer.

Templates produce the draft text. With `llm_rendering.enabled: true` in configs/qa.yaml the
draft is rewritten into fluent Korean by an LLM (the paper used GPT-5) under a system prompt
that forbids adding, inferring or selecting content. Set OPENAI_API_KEY in the environment.

A random sample, stratified by source (COSAS / Seoul), is written out for manual inspection of
countermeasure labels in the question field, as is done for the trajectory-based data.

Usage: python src/render_rule_qa.py
"""
from __future__ import annotations

import argparse
import json
import os
from collections import OrderedDict

import pandas as pd

from common import load_yaml, read_table, resolve, to_chat, write_jsonl

COSAS_KEYS = ["type_id", "road_type", "accident_object", "accident_situation", "law_violation"]
COSAS_OPTIONAL = ["accident_factor", "victim_characteristics", "environment", "road_characteristics"]


def cosas_pairs(df: pd.DataFrame, cfg: dict):
    for col in COSAS_KEYS + ["countermeasure", "category"]:
        if col not in df.columns:
            raise KeyError(f"cosas_rules is missing column '{col}' (see data/README.md)")
    for type_id, g in df.groupby("type_id", sort=False):
        first = g.iloc[0]
        opt = [str(first[c]).strip() for c in COSAS_OPTIONAL if c in g.columns and str(first[c]).strip()]
        optional = (" " + ", ".join(opt) + ".") if opt else ""
        q = cfg["cosas_question_template"].format(
            road_type=first["road_type"],
            accident_object=first["accident_object"],
            accident_situation=first["accident_situation"],
            law_violation=first["law_violation"],
            optional=optional,
        )
        groups: "OrderedDict[str, list[str]]" = OrderedDict((k, []) for k in cfg["cosas_answer_categories"])
        for r in g.itertuples(index=False):
            cat = r.category if r.category in groups else None
            if cat and r.countermeasure not in groups[cat]:
                groups[cat].append(r.countermeasure)
        a = ". ".join(
            f"{cfg['cosas_answer_categories'][k]}: {', '.join(v)}" for k, v in groups.items() if v
        )
        yield {"source": "COSAS", "id": type_id, "question": q, "answer": a,
               "fields": {**first.to_dict(), "countermeasures": dict(groups)}}


def seoul_pairs(df: pd.DataFrame, cfg: dict):
    for col in ["problem", "countermeasure"]:
        if col not in df.columns:
            raise KeyError(f"seoul_records is missing column '{col}' (see data/README.md)")
    for i, r in enumerate(df.drop_duplicates(["problem", "countermeasure"]).itertuples(index=False)):
        yield {"source": "Seoul", "id": i,
               "question": cfg["seoul_question_template"].format(problem=r.problem),
               "answer": cfg["seoul_answer_template"].format(countermeasure=r.countermeasure),
               "fields": {"problem": r.problem, "countermeasure": r.countermeasure}}


def llm_render(item: dict, client, model: str, system_prompt: str) -> tuple[str, str]:
    user = json.dumps(
        {"fields": item["fields"], "draft_question": item["question"], "draft_answer": item["answer"]},
        ensure_ascii=False,
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
    )
    out = json.loads(resp.choices[0].message.content)
    return out["question"], out["answer"]


def inspection_sample(items: list[dict], questions: list[str], answers: list[str], size: int, seed: int) -> pd.DataFrame:
    """Random sample stratified by source (COSAS / Seoul) for manual inspection."""
    all_cms: set[str] = set()
    for it in items:
        cms = it["fields"].get("countermeasures")
        if isinstance(cms, dict):
            all_cms.update(c for v in cms.values() for c in v)
        else:
            all_cms.add(str(it["fields"].get("countermeasure", "")))
    df = pd.DataFrame(
        {
            "source": [it["source"] for it in items],
            "question": questions,
            "answer": answers,
            "auto_flag_label_in_question": [";".join(sorted(c for c in all_cms if c and c in q)) for q in questions],
        }
    )
    frac = min(1.0, size / max(len(df), 1))
    return pd.concat([g.sample(frac=frac, random_state=seed) for _, g in df.groupby("source")])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    paths, qa = load_yaml("paths"), load_yaml("qa")
    cfg = qa["rule_based"]

    items = list(cosas_pairs(read_table(paths["raw"]["cosas_rules"]), cfg))
    n_cosas = len(items)
    items += list(seoul_pairs(read_table(paths["raw"]["seoul_records"]), cfg))

    llm = cfg["llm_rendering"]
    client = None
    if llm["enabled"]:
        from openai import OpenAI

        if not os.environ.get("OPENAI_API_KEY"):
            raise EnvironmentError("Set OPENAI_API_KEY to use LLM rendering.")
        client = OpenAI()
        system_prompt = resolve(llm["system_prompt_file"]).read_text(encoding="utf-8")

    rows, questions, answers = [], [], []
    for it in items:
        q, a = it["question"], it["answer"]
        if client is not None:
            q, a = llm_render(it, client, llm["model"], system_prompt)
        rows.append(to_chat(q, a))
        questions.append(q)
        answers.append(a)
    n = write_jsonl(paths["processed"]["qa_rule"], rows)
    print(f"rule-based QA pairs: {n:,} (COSAS {n_cosas:,}, Seoul {n - n_cosas:,})")

    sample = inspection_sample(items, questions, answers, cfg["inspection_sample_size"], qa["seed"])
    sample.to_csv(resolve(paths["processed"]["inspection_sample_rule"]), index=False, encoding="utf-8-sig")
    flagged = int((sample["auto_flag_label_in_question"] != "").sum())
    print(f"inspection sample: {len(sample):,} rows -> {paths['processed']['inspection_sample_rule']} "
          f"({flagged:,} with a countermeasure string in the question; check manually)")


if __name__ == "__main__":
    main()
