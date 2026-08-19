"""Local benchmark loading for the GSI reproduction."""
from __future__ import annotations

import json
import random
from pathlib import Path

EXPECTED_ROWS = {"math500": 500, "olympiad": 674, "minerva": 272}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("sample_id", "problem", "answer"):
                if key not in row:
                    raise ValueError(f"{path}:{line_number}: missing {key}")
            rows.append(row)
    return rows


def load_dataset(root: Path, name: str, seed: int) -> list[dict]:
    if name not in EXPECTED_ROWS:
        raise ValueError(f"unsupported dataset: {name}")
    path = root / "datasets" / f"{name}.jsonl"
    rows = load_jsonl(path)
    if name == "math500":
        if len(rows) < 500:
            raise ValueError(f"MATH500 requires 500 rows, found {len(rows)}")
        return rows[:500]
    if name == "minerva":
        if len(rows) < 272:
            raise ValueError(f"Minerva requires 272 rows, found {len(rows)}")
        return rows[:272]
    if len(rows) < 500:
        raise ValueError(f"OlympiadBench requires at least 500 rows, found {len(rows)}")
    # Paper v3 says the 500-example subset is randomly selected.
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    return [rows[i] for i in indices[:500]]


def system_prompt(name: str) -> str:
    base = "Please reason step by step, and put your final answer within \\boxed{}."
    if name == "minerva":
        return (
            base
            + " Do not include units in your final answer. For example, if the "
              "answer is `5 m/s`, write `\\boxed{5}`."
        )
    return base
