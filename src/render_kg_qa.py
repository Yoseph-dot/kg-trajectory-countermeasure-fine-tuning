"""Step 3a. Render KG trajectories as QA pairs (Section 3.3.2, Appendix C).

Each QA pair combines several site problems. For every problem one trajectory supplies the
accident context (accident factor, accident situation, law violation),
and the answer lists, per problem, the countermeasures linked to the problem in the KG.
Countermeasure labels appear only in the answer.

The Appendix C template produces the draft text. With `kg_trajectory.llm_rendering.enabled`
the draft is rewritten into fluent Korean by an LLM (the paper used GPT-5) under a system
prompt that forbids adding or selecting content. Set OPENAI_API_KEY in the environment.

A stratified sample is written out for manual inspection of label leakage into questions.

Usage: python src/render_kg_qa.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict

import pandas as pd

from common import load_yaml, read_jsonl, resolve, to_chat, write_jsonl


def numbered(items):
    return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))


def render(trajs: list[dict], cfg: dict, seed: int):
    rng = random.Random(seed)
    site = [t for t in trajs if t["pattern"] == "site_linked"]
    if not site:
        raise ValueError("No site-linked trajectories found; run build_kg.py and extract_trajectories.py first.")

    by_problem: dict[str, list[dict]] = defaultdict(list)
    cms_by_problem: dict[str, list[str]] = defaultdict(list)
    for t in site:
        p, c = t["nodes"][3], t["nodes"][4]
        by_problem[p].append(t)
        if c not in cms_by_problem[p]:
            cms_by_problem[p].append(c)
    problems = sorted(by_problem)
    all_cms = {c for cs in cms_by_problem.values() for c in cs}

    lo, hi = cfg["problems_per_question"]
    hi = min(hi, len(problems))
    lo = min(lo, hi)
    n_target = cfg["n_samples"]
    seen, rows = set(), []
    attempts, max_attempts = 0, n_target * 50

    while len(rows) < n_target and attempts < max_attempts:
        attempts += 1
        m = rng.randint(lo, hi)
        chosen = rng.sample(problems, m)
        picked = [rng.choice(by_problem[p]) for p in chosen]

        patterns = []
        for t in picked:
            factor, situation, violation = t["nodes"][:3]
            pats = [f"{factor} {situation}", violation]
            for pat in pats:
                if pat not in patterns:
                    patterns.append(pat)
        patterns = patterns[: cfg["max_accident_patterns"]]

        question = cfg["question_template"].format(patterns=", ".join(patterns), problems=numbered(chosen))
        answer = cfg["answer_template"].format(
            countermeasures=numbered([", ".join(cms_by_problem[p]) for p in chosen])
        )
        if question in seen:
            continue
        seen.add(question)
        leaked = sorted(c for c in all_cms if c and c in question)
        rows.append(
            {
                "qa": to_chat(question, answer),
                "meta": {
                    "fields": {"accident_patterns": patterns, "site_problems": chosen,
                               "countermeasures": {p: cms_by_problem[p] for p in chosen}},
                    "n_problems": m,
                    "trajectory_ids": [t["trajectory_id"] for t in picked],
                    "label_in_question": leaked,
                },
            }
        )
    if len(rows) < n_target:
        print(f"[warn] only {len(rows):,} unique QA pairs could be generated (target {n_target:,}).")
    return rows


def inspection_sample(rows: list[dict], size: int, seed: int) -> pd.DataFrame:
    """Stratified (by number of problems) random sample for manual inspection."""
    df = pd.DataFrame(
        {
            "n_problems": [r["meta"]["n_problems"] for r in rows],
            "question": [r["qa"]["conversations"][0]["content"] for r in rows],
            "answer": [r["qa"]["conversations"][1]["content"] for r in rows],
            "auto_flag_label_in_question": [";".join(r["meta"]["label_in_question"]) for r in rows],
        }
    )
    frac = min(1.0, size / max(len(df), 1))
    return pd.concat([g.sample(frac=frac, random_state=seed) for _, g in df.groupby("n_problems")])


def llm_render(rows: list[dict], cfg: dict) -> None:
    """Rewrite template drafts into fluent text with an LLM, in place."""
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("Set OPENAI_API_KEY to use LLM rendering.")
    client = OpenAI()
    system_prompt = resolve(cfg["system_prompt_file"]).read_text(encoding="utf-8")
    for r in rows:
        conv = r["qa"]["conversations"]
        user = json.dumps({"fields": r["meta"]["fields"], "draft_question": conv[0]["content"],
                           "draft_answer": conv[1]["content"]}, ensure_ascii=False)
        resp = client.chat.completions.create(
            model=cfg["model"],
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        out = json.loads(resp.choices[0].message.content)
        conv[0]["content"], conv[1]["content"] = out["question"], out["answer"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    paths, qa = load_yaml("paths"), load_yaml("qa")
    trajs = read_jsonl(paths["processed"]["trajectories"])
    rows = render(trajs, qa["kg_trajectory"], qa["seed"])
    if qa["kg_trajectory"]["llm_rendering"]["enabled"]:
        llm_render(rows, qa["kg_trajectory"]["llm_rendering"])
        all_cms = {c for r in rows for cs in r["meta"]["fields"]["countermeasures"].values() for c in cs}
        for r in rows:
            q = r["qa"]["conversations"][0]["content"]
            r["meta"]["label_in_question"] = sorted(c for c in all_cms if c and c in q)
    n = write_jsonl(paths["processed"]["qa_kg"], [r["qa"] for r in rows])

    sample = inspection_sample(rows, qa["kg_trajectory"]["inspection_sample_size"], qa["seed"])
    sample.to_csv(resolve(paths["processed"]["inspection_sample"]), index=False, encoding="utf-8-sig")
    flagged = sum(bool(r["meta"]["label_in_question"]) for r in rows)
    print(f"KG trajectory QA pairs: {n:,}")
    print(f"inspection sample: {len(sample):,} rows -> {paths['processed']['inspection_sample']}")
    print(f"pairs whose question contains a countermeasure string (check manually): {flagged:,}")


if __name__ == "__main__":
    main()
