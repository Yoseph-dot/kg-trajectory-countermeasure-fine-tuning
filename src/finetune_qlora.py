"""Step 5. QLoRA fine-tuning of Gemma-3 27B (Section 4.1, Appendix Table D.3).

The same configuration (configs/qlora.yaml) is used for both models:
  M3: python src/finetune_qlora.py --train data/splits/rule_train.jsonl --output_dir outputs/M3_rule_based
  M4: python src/finetune_qlora.py --train data/splits/kg_train.jsonl   --output_dir outputs/M4_kg_trajectory

Requires a CUDA GPU with 24 GB memory (tested configuration: one NVIDIA RTX 3090).
"""
from __future__ import annotations

import argparse
import json

from common import load_yaml, resolve, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="training JSONL in conversation format")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--config", default="qlora")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])

    # Unsloth must be imported before transformers/trl
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, standardize_data_formats, train_on_responses_only
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    m, lora, tr = cfg["model"], cfg["lora"], cfg["training"]

    model, tokenizer = FastModel.from_pretrained(
        model_name=m["name"],
        max_seq_length=m["max_seq_length"],
        load_in_4bit=m["load_in_4bit"],
        load_in_8bit=False,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=lora["finetune_vision_layers"],
        finetune_language_layers=lora["finetune_language_layers"],
        finetune_attention_modules=lora["finetune_attention_modules"],
        finetune_mlp_modules=lora["finetune_mlp_modules"],
        r=lora["r"],
        lora_alpha=lora["lora_alpha"],
        lora_dropout=lora["lora_dropout"],
        bias=lora["bias"],
        random_state=cfg["seed"],
    )
    tokenizer = get_chat_template(tokenizer, chat_template=m["chat_template"])

    dataset = load_dataset("json", data_files=str(resolve(args.train)), split="train")
    dataset = standardize_data_formats(dataset)

    def to_text(example):
        user = example["conversations"][0]["content"]
        assistant = example["conversations"][1]["content"]
        return {
            "text": f"<start_of_turn>user\n{user}<end_of_turn>\n"
            f"<start_of_turn>model\n{assistant}<end_of_turn>"
        }

    dataset = dataset.map(to_text, batched=False)

    out_dir = resolve(args.output_dir)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=None,
        args=SFTConfig(
            output_dir=str(out_dir / "checkpoints"),
            dataset_text_field="text",
            per_device_train_batch_size=tr["per_device_train_batch_size"],
            gradient_accumulation_steps=tr["gradient_accumulation_steps"],
            num_train_epochs=tr["num_train_epochs"],
            learning_rate=float(tr["learning_rate"]),
            warmup_steps=tr["warmup_steps"],
            optim=tr["optim"],
            weight_decay=tr["weight_decay"],
            lr_scheduler_type=tr["lr_scheduler_type"],
            logging_steps=tr["logging_steps"],
            save_strategy=tr["save_strategy"],
            save_total_limit=tr["save_total_limit"],
            seed=cfg["seed"],
            report_to="none",
            dataset_num_proc=1,
        ),
    )
    # Compute the loss on the model's answer only
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )
    stats = trainer.train()

    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    with open(out_dir / "train_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": stats.metrics, "config": cfg, "train_file": args.train}, f, indent=2, ensure_ascii=False)
    print(f"saved adapter -> {adapter_dir}")


if __name__ == "__main__":
    main()
