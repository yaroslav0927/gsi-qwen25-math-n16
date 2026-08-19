#!/usr/bin/env python3
"""Stage immutable public models and normalized benchmark JSONL files.

Run this script on a machine with network access before building the task image.
Runtime inference uses only the local staged files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import snapshot_download

ASSETS = {
    "draft_model": {
        "repo_id": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "revision": "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35",
        "dir": "models/qwen2.5-math-1.5b-instruct",
    },
    "target_model": {
        "repo_id": "Qwen/Qwen2.5-Math-7B-Instruct",
        "revision": "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d",
        "dir": "models/qwen2.5-math-7b-instruct",
    },
    "reward_model": {
        "repo_id": "Qwen/Qwen2.5-Math-PRM-7B",
        "revision": "0610740060112df12585d00a1c5f4624d2f59051",
        "dir": "models/qwen2.5-math-prm-7b",
    },
}

DATASETS = {
    "math500": {
        "repo_id": "HuggingFaceH4/MATH-500",
        "revision": "2cd6fe926f1203a15d19f73c9a329cbe62b806fd",
        "config": None,
        "split": None,
    },
    "olympiad": {
        "repo_id": "Hothan/OlympiadBench",
        "revision": "91184b52131e7fc9455fef848035173aea8cc01a",
        "config": "OE_TO_maths_en_COMP",
        "split": "train",
    },
    "minerva": {
        "repo_id": "math-ai/minervamath",
        "revision": "ad41a9f4fe5c12ae951df153543fe408685ad0ed",
        "config": None,
        "split": "test",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_split(ds: Any, preferred: str | None):
    if preferred and preferred in ds:
        return ds[preferred]
    if "test" in ds:
        return ds["test"]
    if "train" in ds:
        return ds["train"]
    return ds[next(iter(ds.keys()))]


def normalize_row(name: str, row: dict[str, Any], index: int) -> dict[str, Any]:
    if name == "math500":
        question = row["problem"]
        answer = row["answer"]
    elif name == "olympiad":
        question = row["question"]
        final = row["final_answer"]
        answer = final[0] if isinstance(final, list) else final
    elif name == "minerva":
        question = row["question"]
        answer = row["answer"]
    else:
        raise ValueError(name)
    return {
        "sample_id": f"{name}:{index:04d}",
        "problem": str(question),
        "answer": str(answer),
        "source_index": index,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--models-only", action="store_true")
    ap.add_argument("--datasets-only", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    lock: dict[str, Any] = {"schema_version": "1.0", "models": {}, "datasets": {}}

    if not args.datasets_only:
        for name, spec in ASSETS.items():
            dest = root / spec["dir"]
            dest.mkdir(parents=True, exist_ok=True)
            print(f"[assets] downloading {spec['repo_id']} @ {spec['revision']}")
            snapshot_download(
                repo_id=spec["repo_id"],
                revision=spec["revision"],
                local_dir=str(dest),
            )
            lock["models"][name] = {
                "repo_id": spec["repo_id"],
                "revision": spec["revision"],
                "path": str(Path(spec["dir"])),
            }

    if not args.models_only:
        out_dir = root / "datasets"
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, spec in DATASETS.items():
            print(f"[assets] loading {spec['repo_id']} @ {spec['revision']}")
            ds = load_dataset(
                spec["repo_id"],
                spec["config"],
                revision=spec["revision"],
            )
            split = select_split(ds, spec["split"])
            out_path = out_dir / f"{name}.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for i, row in enumerate(split):
                    f.write(json.dumps(normalize_row(name, row, i), ensure_ascii=False) + "\n")
            lock["datasets"][name] = {
                "repo_id": spec["repo_id"],
                "revision": spec["revision"],
                "rows": len(split),
                "path": str(out_path.relative_to(root)),
                "sha256": sha256(out_path),
            }

    (root / "ASSET_LOCK.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"[assets] wrote {root / 'ASSET_LOCK.json'}")


if __name__ == "__main__":
    main()
