"""Shared helpers: config loading, table I/O, JSONL I/O, seeding."""
from __future__ import annotations

import json
import random
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Iterable

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(name: str) -> dict:
    """Load configs/<name>.yaml (or an explicit path)."""
    path = Path(name)
    if not path.suffix:
        path = ROOT / "configs" / f"{name}.yaml"
    elif not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_table(path: str | Path) -> pd.DataFrame:
    """Read .xlsx/.xls/.csv into a DataFrame of strings."""
    p = resolve(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. The source data are not distributed; see data/README.md "
            "for the expected schema, or run tests/make_synthetic_data.py for a dry run."
        )
    if p.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(p, dtype=str)
    else:
        df = pd.read_csv(p, dtype=str)
    return df.fillna("")


def rename_columns(df: pd.DataFrame, mapping: dict[str, str], optional: dict[str, str] | None = None) -> pd.DataFrame:
    """Rename source columns to canonical names; mapping is canonical -> source.
    Optional columns are kept when present and filled with "" otherwise."""
    missing = [src for src in mapping.values() if src not in df.columns]
    if missing:
        raise KeyError(f"Missing columns {missing}; available: {list(df.columns)}")
    optional = optional or {}
    out = df.rename(columns={src: canon for canon, src in {**mapping, **optional}.items()})
    for canon in optional:
        if canon not in out.columns:
            out[canon] = ""
    return out[list(mapping.keys()) + list(optional.keys())]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with open(resolve(path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def round_half_up(x: float, ndigits: int = 2) -> float:
    """Round half up on the decimal representation (the paper reports 3.425 as 3.43; Python's
    round() would give 3.42)."""
    q = Decimal(1).scaleb(-ndigits)
    return float(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def node_id(node_type: str, label: str) -> str:
    return f"{node_type}::{label}"


def to_chat(question: str, answer: str) -> dict:
    """QA pair in the conversation format consumed by finetune_qlora.py."""
    return {
        "conversations": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }
