# kg-trajectory-countermeasure

Code for "Constructing Training Data from Knowledge-Graph Trajectories for Traffic Safety Countermeasure Recommendation" (Lee et al., under review).

The paper compares two ways of building fine-tuning data from the same two sources, the COSAS accident-type–countermeasure table and Seoul's accident-prone site improvement records, and fine-tunes the same model on each under identical QLoRA settings:

- **M3, rule-based data**: each crash condition or site problem is paired directly with its countermeasures (94,155 QA pairs).
- **M4, KG trajectory-based data**: the sources are merged into a knowledge graph, and domain-defined paths through it are rendered as QA pairs that combine several site problems with their accident context (21,432 QA pairs).

This repository holds the data-construction pipeline, the fine-tuning and generation scripts, and the evaluation scripts.

## Data

The source tables and the generated QA datasets are not distributed, because the source records belong to the Korea Transportation Safety Authority and the Seoul Metropolitan Government. `data/README.md` describes the expected input format, and `tests/make_synthetic_data.py` creates small placeholder tables so the data-processing steps can be run end to end.

## Pipeline

| step | script | paper |
|---|---|---|
| 1. build the knowledge graph | `src/build_kg.py` | Section 3.3.2, Eq. 1; Appendix Table D.2 |
| 2. extract trajectories | `src/extract_trajectories.py` | Section 3.3.2, Eq. 2 |
| 3a. render trajectory-based QA (M4 data) | `src/render_kg_qa.py` | Section 3.3.2; Appendix C |
| 3b. render rule-based QA (M3 data) | `src/render_rule_qa.py` | Section 3.3.1; Appendices A, B |
| 4. split 8:2 | `src/split_dataset.py` | Section 5.1 |
| 5. QLoRA fine-tuning | `src/finetune_qlora.py` | Section 4.1; Appendix Table D.3 |
| 6. generation | `src/generate.py` | Section 4.1 |
| 7. BERTScore and cosine similarity | `src/evaluate_similarity.py` | Section 5.2 |
| 8. expert evaluation statistics | `src/expert_stats.py`, `src/expert_agreement.py` | Section 5.3.3; Appendix Tables D.4, D.5 |
| Figure 3 | `figures/plot_fig3_expert_eval.py` | Figure 3 |

```bash
pip install -r requirements.txt

python src/build_kg.py
python src/extract_trajectories.py
python src/render_kg_qa.py
python src/render_rule_qa.py
python src/split_dataset.py --input data/processed/qa_kg_trajectory.jsonl --name kg
python src/split_dataset.py --input data/processed/qa_rule_based.jsonl --name rule

python src/finetune_qlora.py --train data/splits/kg_train.jsonl --output_dir outputs/M4
python src/generate.py --adapter outputs/M4/lora_adapter --input data/splits/kg_test.jsonl --output outputs/M4_test.jsonl
python src/evaluate_similarity.py --predictions outputs/M4_test.jsonl
```

Settings are in `configs/` and follow the paper: 21,432 trajectory-based QA pairs (17,146 for training and 4,286 held out), a 94,155-pair rule-based dataset (75,324 and 18,831), LoRA rank 8 with alpha 6, learning rate 1e-4, and 30 epochs. Fine-tuning and generation need a CUDA GPU (an RTX 3090 with 24 GB was used). `src/render_*_qa.py` write template drafts by default; set `llm_rendering.enabled: true` in `configs/qa.yaml` and `OPENAI_API_KEY` to rewrite them into fluent text as in the paper. Both scripts also write a stratified sample of 500 pairs (`data/processed/qa_inspection_sample*.csv`) for manual inspection of countermeasure labels in the questions.

The expert statistics are reproduced from `results/expert_eval_panel_means.csv` (query-level means over the four evaluators) by `python src/expert_stats.py`. `src/expert_agreement.py` computes the evaluator-level table and the ICC values from the individual ratings, which are not distributed.
