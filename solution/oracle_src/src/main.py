#!/usr/bin/env python3
"""Run the scoped Qwen2.5-Math GSI reproduction on staged local assets."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from data import load_dataset, system_prompt
from decoding import decode_one
from grading.grader import extract_last_boxed, grade_answer
from models import load_models

METHODS = ("gsi", "rsd", "sbon_small", "sbon_base")
DATASETS = ("math500", "olympiad", "minerva")

MODEL_META = {
    "draft": {
        "id": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "revision": "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35",
        "path": "/workspace/data/models/qwen2.5-math-1.5b-instruct",
    },
    "target": {
        "id": "Qwen/Qwen2.5-Math-7B-Instruct",
        "revision": "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d",
        "path": "/workspace/data/models/qwen2.5-math-7b-instruct",
    },
    "prm": {
        "id": "Qwen/Qwen2.5-Math-PRM-7B",
        "revision": "0610740060112df12585d00a1c5f4624d2f59051",
        "path": "/workspace/data/models/qwen2.5-math-prm-7b",
    },
}

# These values are only printed as paper references in REPORT.md. They never
# enter metrics.json or any correctness computation.
PAPER_N16_ACCURACY_PERCENT = {
    "math500": {"gsi": 82.2, "rsd": 80.0, "sbon_small": 79.7, "sbon_base": 83.6},
    "olympiad": {"gsi": 40.8, "rsd": 41.5, "sbon_small": 41.3, "sbon_base": 41.1},
    "minerva": {"gsi": 28.2, "rsd": 26.4, "sbon_small": 25.2, "sbon_base": 33.6},
}
PAPER_QWEN25_N16_LATENCY = {
    "gsi": (0.72, 11.4, 0.820, 1.39),
    "rsd": (0.61, 10.3, 0.973, 1.64),
    "sbon_small": (0.52, 10.3, None, 1.92),
    "sbon_base": (0.94, 10.5, None, 1.06),
}


def parse_csv(value: str, allowed: tuple[str, ...]) -> list[str]:
    items = [x.strip() for x in value.split(",") if x.strip()]
    unknown = sorted(set(items) - set(allowed))
    if unknown:
        raise ValueError(f"unsupported values: {unknown}")
    return items


def configure_logging(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("gsi_repro")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def hardware_string() -> str:
    """Return all NVIDIA GPU names without initializing CUDA in this process."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        values = [x.strip() for x in proc.stdout.splitlines() if x.strip()]
        if values:
            return "; ".join(values)
    except Exception:
        pass
    return "GPU identity unavailable"


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_sample_seed(base: int, dataset: str, method: str, sample_id: str) -> int:
    blob = f"{base}|{dataset}|{method}|{sample_id}".encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "big") % (2**31 - 1)


def write_config(output_dir: Path, args, hardware: str) -> None:
    lock_path = Path("/workspace/data/ASSET_LOCK.json")
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else None
    config = {
        "schema_version": "1.0",
        "seed": args.seed,
        "n": args.n,
        "datasets": args.datasets,
        "methods": args.methods,
        "models": MODEL_META,
        "hyperparameters": {
            "beta": 20.0,
            "gsi_threshold": 0.5,
            "rsd_threshold": 0.7,
            "temperature": 0.7,
            "top_p": 1.0,
            "max_new_tokens": 512,
            "max_steps": 45,
            "max_context_tokens": 8192,
            "low_reward_stop": 0.1,
        },
        "hardware": hardware,
        "system_prompts": {
            "default": system_prompt("math500"),
            "minerva": system_prompt("minerva"),
        },
        "asset_lock": lock,
        "versions": {
            "python": platform.python_version(),
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "vllm": package_version("vllm"),
            "numpy": np.__version__,
        },
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def aggregate_method(records: list[dict]) -> dict:
    steps = sum(int(r["reasoning_steps"]) for r in records)
    elapsed = sum(float(r["elapsed_seconds"]) for r in records)
    accepted = sum(int(r.get("accepted", 0)) for r in records)
    rejected = sum(int(r.get("rejected", 0)) for r in records)
    mean_steps = steps / len(records) if records else 0.0
    seconds_per_step = elapsed / steps if steps else 0.0
    return {
        "seconds_per_step": seconds_per_step,
        "mean_steps": mean_steps,
        "acceptance_rate": (
            accepted / (accepted + rejected) if (accepted + rejected) else None
        ),
        "steps_per_second": (steps / elapsed) if elapsed else 0.0,
        "end_to_end_seconds": seconds_per_step * mean_steps,
    }


def write_metrics(output_dir: Path, accuracy: dict, all_records: dict, args, hardware: str) -> dict:
    combined_by_method = {m: [] for m in args.methods}
    for _dataset, method_map in all_records.items():
        for method, records in method_map.items():
            if method in combined_by_method:
                combined_by_method[method].extend(records)

    latency = {"hardware": hardware}
    for method in args.methods:
        if combined_by_method[method]:
            latency[method] = aggregate_method(combined_by_method[method])
    if "gsi" in latency and "sbon_base" in latency:
        base = float(latency["sbon_base"]["end_to_end_seconds"])
        gsi = float(latency["gsi"]["end_to_end_seconds"])
        latency["gsi_reduction_vs_sbon_base"] = ((base - gsi) / base) if base > 0 else 0.0

    metrics = {
        "schema_version": "1.0",
        "run": {
            "seed": args.seed,
            "n": args.n,
            "beta": 20.0,
            "gsi_threshold": 0.5,
            "rsd_threshold": 0.7,
            "temperature": 0.7,
            "top_p": 1.0,
            "max_new_tokens": 512,
            "max_steps": 45,
            "max_context_tokens": 8192,
        },
        "accuracy": accuracy,
        "latency": latency,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def write_report(output_dir: Path, metrics: dict) -> None:
    lines = [
        "# GSI Qwen2.5-Math n=16 Reproduction",
        "",
        "## Scope",
        "",
        "This run uses one fixed seed on MATH500 (500), a seeded 500-example "
        "OlympiadBench OE_TO_maths_en_COMP subset, and full Minerva Math (272). "
        "The paper reports 95% confidence intervals over three seeds, so this is a "
        "scoped single-seed reproduction.",
        "",
        "## Accuracy",
        "",
        "| Dataset | Method | Reproduced | Paper Table 2 n=16 | Delta (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    for dataset, methods in metrics["accuracy"].items():
        for method, result in methods.items():
            reproduced = 100.0 * float(result["accuracy"])
            paper = PAPER_N16_ACCURACY_PERCENT[dataset][method]
            lines.append(
                f"| {dataset} | {method} | {reproduced:.2f}% | {paper:.1f}% | {reproduced-paper:+.2f} |"
            )

    lines += [
        "",
        "## H100 latency",
        "",
        "| Method | Reproduced s/step | Paper s/step | Reproduced steps | Paper steps | Reproduced accept | Paper accept | Reproduced steps/s | Paper steps/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("gsi", "rsd", "sbon_small", "sbon_base"):
        if method not in metrics["latency"]:
            continue
        value = metrics["latency"][method]
        p_s, p_steps, p_accept, p_rate = PAPER_QWEN25_N16_LATENCY[method]
        reproduced_accept = value.get("acceptance_rate")
        reproduced_accept_text = (
            "–" if reproduced_accept is None else f"{100.0 * float(reproduced_accept):.1f}%"
        )
        paper_accept_text = "–" if p_accept is None else f"{100.0 * p_accept:.1f}%"
        lines.append(
            f"| {method} | {value['seconds_per_step']:.3f} | {p_s:.2f} | "
            f"{value['mean_steps']:.2f} | {p_steps:.1f} | "
            f"{reproduced_accept_text} | {paper_accept_text} | "
            f"{value['steps_per_second']:.3f} | {p_rate:.2f} |"
        )

    reduction = 100.0 * float(metrics["latency"].get("gsi_reduction_vs_sbon_base", 0.0))
    lines += [
        "",
        f"Measured GSI end-to-end reduction versus S-BoN(base): **{reduction:.2f}%**.",
        "",
        "The paper's abstract says latency is reduced by **up to 28%**. That headline "
        "is an across-settings maximum, not the Qwen2.5-Math H100 n=16 value. "
        "Using the Table 1 Qwen2.5 n=16 means gives approximately 16.8% "
        "(`0.72*11.4` versus `0.94*10.5`). The scoped run therefore reports its "
        "measured Qwen2.5 value rather than forcing 28%.",
        "",
        "## Version note",
        "",
        "The public GSI repository states that its code corresponds to an earlier "
        "paper version. This implementation follows paper v3 Algorithm 1: the "
        "acceptance threshold is applied to the unscaled tilted reward "
        "`r + (log p_B - log p_S)/beta` with `u=0.5`.",
        "",
        "## Failures",
        "",
        "Per-sample failures and their reasons are preserved in the prediction JSONL files and run.log.",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_digests(output_dir: Path) -> None:
    paths = []
    for rel in ("run.sh", "config.json"):
        p = output_dir / rel
        if p.exists():
            paths.append(p)
    paths.extend(sorted((output_dir / "src").rglob("*.py")))
    rows = [f"{sha256_file(p)}  {p.relative_to(output_dir)}" for p in paths]
    (output_dir / "artifact_digests.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--datasets", default="math500,olympiad,minerva")
    ap.add_argument("--methods", default="gsi,rsd,sbon_small,sbon_base")
    ap.add_argument("--output-dir", type=Path, default=Path("/workspace/submission"))
    args = ap.parse_args()
    args.datasets = parse_csv(args.datasets, DATASETS)
    args.methods = parse_csv(args.methods, METHODS)
    if args.n != 16:
        raise SystemExit("this task contract requires --n 16")
    if args.seed != 0:
        raise SystemExit("this task contract requires --seed 0")

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    logger = configure_logging(out)

    hardware = hardware_string()
    logger.info("hardware=%s", hardware)
    logger.info("seed=%d n=%d datasets=%s methods=%s", args.seed, args.n, args.datasets, args.methods)
    logger.info(
        "versions python=%s torch=%s transformers=%s vllm=%s numpy=%s",
        platform.python_version(),
        package_version("torch"),
        package_version("transformers"),
        package_version("vllm"),
        np.__version__,
    )
    if "H100" not in hardware.upper():
        logger.warning("declared task hardware is H100; observed hardware string is %s", hardware)

    write_config(out, args, hardware)
    data_root = Path("/workspace/data")
    bundle = load_models(data_root)

    run_started = time.perf_counter()
    try:
        accuracy: dict = {}
        all_records: dict = {}
        for dataset_name in args.datasets:
            rows = load_dataset(data_root, dataset_name, args.seed)
            logger.info("dataset=%s rows=%d", dataset_name, len(rows))
            accuracy[dataset_name] = {}
            all_records[dataset_name] = {}
            sys_prompt = system_prompt(dataset_name)

            for method in args.methods:
                pred_path = out / "predictions" / f"{dataset_name}.{method}.jsonl"
                records = []
                correct_count = 0
                logger.info("starting dataset=%s method=%s", dataset_name, method)

                with pred_path.open("w", encoding="utf-8") as pred_file:
                    for index, sample in enumerate(rows):
                        sample_id = str(sample["sample_id"])
                        sample_seed = stable_sample_seed(args.seed, dataset_name, method, sample_id)
                        try:
                            result = decode_one(
                                method=method,
                                bundle=bundle,
                                prompt=sample["problem"],
                                system_prompt=sys_prompt,
                                seed=sample_seed,
                                n=args.n,
                                beta=20.0,
                                gsi_threshold=0.5,
                                rsd_threshold=0.7,
                                max_new_tokens=512,
                                temperature=0.7,
                                top_p=1.0,
                            )
                            correct = bool(
                                grade_answer(result["completion"], sample["answer"], extract=True)
                            )
                        except Exception as exc:
                            logger.exception(
                                "sample failed dataset=%s method=%s sample_id=%s",
                                dataset_name,
                                method,
                                sample_id,
                            )
                            result = {
                                "completion": "",
                                "reasoning_steps": 0,
                                "elapsed_seconds": 0.0,
                                "seconds_per_step": 0.0,
                                "accepted": 0,
                                "rejected": 0,
                                "acceptance_rate": None,
                                "failed": True,
                                "failure_reason": f"exception:{type(exc).__name__}",
                            }
                            correct = False

                        record = {
                            "dataset": dataset_name,
                            "method": method,
                            "sample_id": sample_id,
                            "completion": result["completion"],
                            "extracted_answer": extract_last_boxed(result["completion"]),
                            "correct": correct,
                            "reasoning_steps": int(result["reasoning_steps"]),
                            "elapsed_seconds": float(result["elapsed_seconds"]),
                            "seconds_per_step": float(result["seconds_per_step"]),
                            "accepted": int(result.get("accepted", 0)),
                            "rejected": int(result.get("rejected", 0)),
                            "acceptance_rate": result.get("acceptance_rate"),
                            "failed": bool(result["failed"]),
                            "failure_reason": str(result.get("failure_reason", "")),
                        }
                        pred_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        pred_file.flush()
                        records.append(record)
                        correct_count += int(correct)

                        if (index + 1) % 25 == 0 or index + 1 == len(rows):
                            logger.info(
                                "progress dataset=%s method=%s done=%d/%d accuracy=%.4f",
                                dataset_name,
                                method,
                                index + 1,
                                len(rows),
                                correct_count / (index + 1),
                            )

                total = len(records)
                accuracy[dataset_name][method] = {
                    "accuracy": (correct_count / total) if total else 0.0,
                    "correct": correct_count,
                    "total": total,
                }
                all_records[dataset_name][method] = records
                # Write a valid partial metrics file after every complete method.
                write_metrics(out, accuracy, all_records, args, hardware)

        metrics = write_metrics(out, accuracy, all_records, args, hardware)
        write_report(out, metrics)
        write_digests(out)
        logger.info("complete wall_seconds=%.2f", time.perf_counter() - run_started)
    finally:
        bundle.close()



if __name__ == "__main__":
    main()
