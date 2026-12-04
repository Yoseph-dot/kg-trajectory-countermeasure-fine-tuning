"""Step 6. Generate countermeasure recommendations (Section 4.1 inference settings).

Input JSONL rows are either conversation-format QA pairs (held-out test sets; the reference
answer is kept for scoring) or plain {"id": ..., "question": ...} rows (site queries).

  M2 (pretrained baseline):
    python src/generate.py --input data/splits/kg_test.jsonl --output outputs/M2_kg_test.jsonl
  M3 / M4 (fine-tuned):
    python src/generate.py --adapter outputs/M4_kg_trajectory/lora_adapter \
        --input data/splits/kg_test.jsonl --output outputs/M4_kg_test.jsonl

Requires a CUDA GPU.
"""
from __future__ import annotations

import argparse

from tqdm import tqdm

from common import load_yaml, read_jsonl, resolve, set_seed, write_jsonl


def parse_row(i: int, row: dict) -> tuple[str, str, str | None]:
    if "conversations" in row:
        conv = row["conversations"]
        return str(i), conv[0]["content"], conv[1]["content"]
    return str(row.get("id", i)), row["question"], row.get("reference")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory; omit for the pretrained baseline (M2)")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N rows")
    args = ap.parse_args()

    qcfg, gcfg = load_yaml("qlora"), load_yaml("generation")
    set_seed(gcfg["seed"])

    import torch
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template

    model, tokenizer = FastModel.from_pretrained(
        model_name=str(resolve(args.adapter)) if args.adapter else qcfg["model"]["name"],
        max_seq_length=qcfg["model"]["max_seq_length"],
        load_in_4bit=qcfg["model"]["load_in_4bit"],
    )
    tokenizer = get_chat_template(tokenizer, chat_template=qcfg["model"]["chat_template"])
    model.eval()

    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[: args.limit]

    out = []
    for i, row in enumerate(tqdm(rows)):
        rid, question, reference = parse_row(i, row)
        messages = [{"role": "user", "content": [{"type": "text", "text": question}]}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        with torch.no_grad():
            ids = model.generate(
                **inputs,
                max_new_tokens=gcfg["max_new_tokens"],
                temperature=gcfg["temperature"],
                top_p=gcfg["top_p"],
                do_sample=gcfg["do_sample"],
            )
        gen = ids[0, inputs["input_ids"].shape[1]:]
        prediction = tokenizer.decode(gen, skip_special_tokens=True).strip()
        out.append({"id": rid, "question": question, "reference": reference, "prediction": prediction})

    write_jsonl(args.output, out)
    print(f"{len(out):,} predictions -> {args.output}")


if __name__ == "__main__":
    main()
