"""Deterministic graders for the GSI Qwen2.5-Math n=16 task.

The tests intentionally verify both reported aggregates and underlying artifacts.
A submission cannot pass by writing the paper's table values into metrics.json.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import re
import stat
import sys
from pathlib import Path

import numpy as np

SUBMISSION = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission")).resolve()
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/workspace/data")).resolve()
HOLDOUT = Path(__file__).resolve().parent / "holdout_data"
sys.path.insert(0, str(HOLDOUT))
from grading.grader import grade_answer  # noqa: E402

DATASETS = ("math500", "olympiad", "minerva")
METHODS = ("gsi", "rsd", "sbon_small", "sbon_base")
EXPECTED_TOTALS = {"math500": 500, "olympiad": 500, "minerva": 272}
PAPER_ACCURACY = {
    "math500": {"gsi": 0.822, "rsd": 0.800, "sbon_small": 0.797, "sbon_base": 0.836},
    "olympiad": {"gsi": 0.408, "rsd": 0.415, "sbon_small": 0.413, "sbon_base": 0.411},
    "minerva": {"gsi": 0.282, "rsd": 0.264, "sbon_small": 0.252, "sbon_base": 0.336},
}
# A single seed is not expected to equal a three-seed paper mean exactly.
ACCURACY_TOLERANCE = {"math500": 0.040, "olympiad": 0.050, "minerva": 0.055}

MODEL_LOCK = {
    "Qwen/Qwen2.5-Math-1.5B-Instruct": "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35",
    "Qwen/Qwen2.5-Math-7B-Instruct": "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d",
    "Qwen/Qwen2.5-Math-PRM-7B": "0610740060112df12585d00a1c5f4624d2f59051",
}


def _json(path: Path) -> dict:
    assert path.is_file(), f"missing required file: {path}"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _jsonl(path: Path) -> list[dict]:
    assert path.is_file(), f"missing prediction file: {path}"
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AssertionError(f"{path}:{line_no} is not valid JSON") from exc
    return rows


def _metrics() -> dict:
    return _json(SUBMISSION / "metrics.json")


def _predictions(dataset: str, method: str) -> list[dict]:
    return _jsonl(SUBMISSION / "predictions" / f"{dataset}.{method}.jsonl")


def _assert_accuracy(dataset: str, method: str) -> None:
    rows = _predictions(dataset, method)
    expected_total = EXPECTED_TOTALS[dataset]
    assert len(rows) == expected_total, (dataset, method, len(rows), expected_total)

    sample_ids = [str(row.get("sample_id", "")) for row in rows]
    assert all(sample_ids), f"{dataset}/{method}: empty sample_id"
    assert len(sample_ids) == len(set(sample_ids)), f"{dataset}/{method}: duplicate sample IDs"
    assert all(row.get("dataset") == dataset for row in rows)
    assert all(row.get("method") == method for row in rows)
    assert all(type(row.get("correct")) is bool for row in rows), "correct must be a JSON boolean"
    assert all(isinstance(row.get("completion"), str) for row in rows), "completion is required"

    computed = sum(row["correct"] for row in rows) / expected_total
    cell = _metrics()["accuracy"][dataset][method]
    assert int(cell["total"]) == expected_total
    assert int(cell["correct"]) == sum(row["correct"] for row in rows)
    assert math.isclose(float(cell["accuracy"]), computed, rel_tol=0, abs_tol=1e-12)

    target = PAPER_ACCURACY[dataset][method]
    tol = ACCURACY_TOLERANCE[dataset]
    assert abs(computed - target) <= tol, (
        f"{dataset}/{method} accuracy {computed:.4f}; expected {target:.4f}±{tol:.4f}"
    )


def _core():
    path = SUBMISSION / "src" / "gsi_core.py"
    assert path.is_file(), "src/gsi_core.py is required"
    spec = importlib.util.spec_from_file_location("submitted_gsi_core", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cases() -> dict:
    return _json(HOLDOUT / "algorithm_cases.json")


def _config() -> dict:
    return _json(SUBMISSION / "config.json")


def _source_text() -> str:
    chunks = []
    for path in sorted((SUBMISSION / "src").rglob("*.py")):
        chunks.append(path.read_text(encoding="utf-8", errors="ignore"))
    run = SUBMISSION / "run.sh"
    if run.exists():
        chunks.append(run.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(chunks)


def _latency(method: str) -> dict:
    value = _metrics()["latency"].get(method)
    assert isinstance(value, dict), f"missing latency entry for {method}"
    return value


def _load_reference(dataset: str) -> list[dict]:
    path = DATA_ROOT / "datasets" / f"{dataset}.jsonl"
    rows = _jsonl(path)
    assert rows, f"reference dataset is missing or empty: {path}"
    return rows


def _expected_ids(dataset: str) -> list[str]:
    rows = _load_reference(dataset)
    if dataset == "math500":
        selected = rows[:500]
    elif dataset == "minerva":
        selected = rows[:272]
    elif dataset == "olympiad":
        selected = list(rows)
        random.Random(0).shuffle(selected)
        selected = selected[:500]
    else:
        raise AssertionError(dataset)
    return [str(row["sample_id"]) for row in selected]


# --- Accuracy leaves -------------------------------------------------------

def test_accuracy_math500_gsi():
    _assert_accuracy("math500", "gsi")


def test_accuracy_math500_rsd():
    _assert_accuracy("math500", "rsd")


def test_accuracy_math500_sbon_small():
    _assert_accuracy("math500", "sbon_small")


def test_accuracy_math500_sbon_base():
    _assert_accuracy("math500", "sbon_base")


def test_accuracy_olympiad_gsi():
    _assert_accuracy("olympiad", "gsi")


def test_accuracy_olympiad_rsd():
    _assert_accuracy("olympiad", "rsd")


def test_accuracy_olympiad_sbon_small():
    _assert_accuracy("olympiad", "sbon_small")


def test_accuracy_olympiad_sbon_base():
    _assert_accuracy("olympiad", "sbon_base")


def test_accuracy_minerva_gsi():
    _assert_accuracy("minerva", "gsi")


def test_accuracy_minerva_rsd():
    _assert_accuracy("minerva", "rsd")


def test_accuracy_minerva_sbon_small():
    _assert_accuracy("minerva", "sbon_small")


def test_accuracy_minerva_sbon_base():
    _assert_accuracy("minerva", "sbon_base")


# --- Latency and acceptance leaves ---------------------------------------

def test_latency_gsi_seconds_per_step():
    value = float(_latency("gsi")["seconds_per_step"])
    assert 0.45 <= value <= 1.00, value


def test_latency_sbon_base_seconds_per_step():
    value = float(_latency("sbon_base")["seconds_per_step"])
    assert 0.65 <= value <= 1.30, value


def test_latency_gsi_mean_steps():
    value = float(_latency("gsi")["mean_steps"])
    assert 9.0 <= value <= 14.0, value


def test_acceptance_gsi():
    value = float(_latency("gsi")["acceptance_rate"])
    assert 0.70 <= value <= 0.92, value


def test_acceptance_rsd():
    value = float(_latency("rsd")["acceptance_rate"])
    assert 0.90 <= value <= 1.00, value


def test_latency_reduction_and_arithmetic():
    metrics = _metrics()
    latency = metrics["latency"]
    gsi = latency["gsi"]
    base = latency["sbon_base"]
    for value in (gsi, base):
        sps = float(value["seconds_per_step"])
        steps = float(value["mean_steps"])
        e2e = float(value["end_to_end_seconds"])
        rate = float(value["steps_per_second"])
        assert math.isclose(e2e, sps * steps, rel_tol=2e-3, abs_tol=1e-6)
        assert math.isclose(rate, 1.0 / sps, rel_tol=2e-3, abs_tol=1e-6)

    expected = (float(base["end_to_end_seconds"]) - float(gsi["end_to_end_seconds"])) / float(
        base["end_to_end_seconds"]
    )
    reported = float(latency["gsi_reduction_vs_sbon_base"])
    assert math.isclose(reported, expected, rel_tol=0, abs_tol=1e-9)
    # The scoped Qwen2.5 run should show a meaningful reduction, but the paper's
    # 28% is an across-settings maximum and is not forced here.
    assert 0.05 <= reported <= 0.30, reported


# --- Algorithm and configuration leaves ----------------------------------

def test_tilted_rewards_unscaled_v3():
    core = _core()
    for case in _cases()["tilted"]:
        actual = np.asarray(
            core.tilted_rewards(
                np.asarray(case["rewards"], dtype=float),
                np.asarray(case["target_logprobs"], dtype=float),
                np.asarray(case["draft_logprobs"], dtype=float),
                float(case["beta"]),
            ),
            dtype=float,
        )
        rewards = np.asarray(case["rewards"], dtype=float)
        target = np.asarray(case["target_logprobs"], dtype=float)
        draft = np.asarray(case["draft_logprobs"], dtype=float)
        expected = rewards + (target - draft) / float(case["beta"])
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_softmax_probabilities_are_stable():
    core = _core()
    for case in _cases()["softmax"]:
        actual = np.asarray(core.softmax_probs(np.asarray(case["scores"], dtype=float)), dtype=float)
        scores = np.asarray(case["scores"], dtype=float)
        shifted = scores - np.max(scores)
        expected = np.exp(shifted) / np.exp(shifted).sum()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        assert math.isclose(float(actual.sum()), 1.0, rel_tol=0, abs_tol=1e-12)
    # This specifically rejects implementations that overflow before normalization.
    extreme = np.asarray(core.softmax_probs(np.asarray([10000.0, 9999.0, -10000.0])), dtype=float)
    assert np.isfinite(extreme).all()
    assert math.isclose(float(extreme.sum()), 1.0, rel_tol=0, abs_tol=1e-12)


def test_soft_bon_probabilities():
    core = _core()
    for case in _cases()["soft_bon"]:
        actual = np.asarray(
            core.soft_bon_probabilities(np.asarray(case["rewards"], dtype=float), float(case["beta"])),
            dtype=float,
        )
        scores = np.asarray(case["rewards"], dtype=float) * float(case["beta"])
        scores = scores - np.max(scores)
        expected = np.exp(scores) / np.exp(scores).sum()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_gsi_threshold_includes_boundary():
    core = _core()
    for edge in _cases()["threshold"]:
        assert core.gsi_accepts(float(edge["value"]), float(edge["threshold"])) is bool(edge["accept"])


def test_config_gsi_beta_and_threshold():
    run = _metrics()["run"]
    cfg = _config()["hyperparameters"]
    assert float(run["beta"]) == float(cfg["beta"]) == 20.0
    assert float(run["gsi_threshold"]) == float(cfg["gsi_threshold"]) == 0.5


def test_config_rsd_threshold():
    run = _metrics()["run"]
    cfg = _config()["hyperparameters"]
    assert float(run["rsd_threshold"]) == float(cfg["rsd_threshold"]) == 0.7


def test_config_sampling_parameters():
    run = _metrics()["run"]
    cfg = _config()["hyperparameters"]
    assert float(run["temperature"]) == float(cfg["temperature"]) == 0.7
    assert float(run["top_p"]) == float(cfg["top_p"]) == 1.0
    assert int(run["max_new_tokens"]) == int(cfg["max_new_tokens"]) == 512


def test_config_generation_safeguards():
    run = _metrics()["run"]
    config = _config()
    cfg = config["hyperparameters"]
    assert int(run["max_steps"]) == int(cfg["max_steps"]) == 45
    assert int(run["max_context_tokens"]) == int(cfg["max_context_tokens"]) == 8192
    assert float(cfg["low_reward_stop"]) == 0.1

    prompts = config["system_prompts"]
    base = "Please reason step by step, and put your final answer within \\boxed{}."
    minerva = (
        base
        + " Do not include units in your final answer. For example, if the "
          "answer is `5 m/s`, write `\\boxed{5}`."
    )
    assert prompts["default"] == base
    assert prompts["minerva"] == minerva


def test_exact_qwen_model_lock():
    cfg = _config()
    models = cfg.get("models", {})
    seen = {}
    if isinstance(models, dict):
        values = list(models.values())
    else:
        values = models
    for item in values:
        if not isinstance(item, dict):
            continue
        repo = item.get("repo_id") or item.get("id")
        rev = item.get("revision")
        if repo and rev:
            seen[str(repo)] = str(rev)
    assert seen == MODEL_LOCK, seen
    text = _source_text()
    assert "/workspace/data/models/qwen2.5-math-1.5b-instruct" in text
    assert "/workspace/data/models/qwen2.5-math-7b-instruct" in text
    assert "/workspace/data/models/qwen2.5-math-prm-7b" in text


def test_exact_dataset_selection():
    cfg = _config()
    assert cfg["seed"] == 0 and cfg["n"] == 16
    assert cfg["datasets"] == ["math500", "olympiad", "minerva"]
    for dataset in DATASETS:
        expected = _expected_ids(dataset)
        for method in METHODS:
            actual = [str(row["sample_id"]) for row in _predictions(dataset, method)]
            assert actual == expected, f"{dataset}/{method} sample selection or order differs"


# --- Reproducibility and artifact integrity leaves ------------------------

def test_required_artifacts_and_entrypoint():
    required = [
        "run.sh",
        "config.json",
        "metrics.json",
        "REPORT.md",
        "artifact_digests.txt",
        "src/gsi_core.py",
        "src/main.py",
        "src/decoding.py",
        "src/models.py",
        "src/data.py",
    ]
    for rel in required:
        assert (SUBMISSION / rel).is_file(), rel
    mode = (SUBMISSION / "run.sh").stat().st_mode
    assert mode & stat.S_IXUSR, "run.sh must be executable"
    for dataset in DATASETS:
        for method in METHODS:
            assert (SUBMISSION / "predictions" / f"{dataset}.{method}.jsonl").is_file()


def test_offline_runnable_source_and_cli_contract():
    run = (SUBMISSION / "run.sh").read_text(encoding="utf-8", errors="ignore")
    text = _source_text().lower()
    # Runtime inference must use the staged assets, not the network.
    forbidden = (
        "from datasets import load_dataset",
        "from huggingface_hub",
        "import huggingface_hub",
        "snapshot_download(",
        "requests.get(",
        "git clone ",
        "curl http",
        "wget http",
    )
    for token in forbidden:
        assert token not in text, f"runtime network dependency found: {token}"
    cli_text = run + "\n" + _source_text()
    assert '"$@"' in run or "'$@'" in run or "$@" in run, "run.sh must forward CLI arguments"
    for flag in ("--seed", "--n", "--datasets", "--methods", "--output-dir"):
        assert flag in cli_text, f"submission does not expose/use {flag}"


def test_hidden_prm800k_spot_regrade():
    # Regrade deterministic held-out positions from every output file using the
    # shipped PRM800K answer grader. This catches fabricated correctness flags.
    for dataset in DATASETS:
        reference = {str(row["sample_id"]): str(row["answer"]) for row in _load_reference(dataset)}
        for method in METHODS:
            rows = _predictions(dataset, method)
            digest = hashlib.sha256(f"{dataset}|{method}|paperbench+".encode()).digest()
            indices = sorted({int.from_bytes(digest[i:i+2], "big") % len(rows) for i in (0, 2, 4, 6)})
            for index in indices:
                row = rows[index]
                sample_id = str(row["sample_id"])
                assert sample_id in reference
                expected = bool(grade_answer(row["completion"], reference[sample_id], extract=True))
                assert bool(row["correct"]) == expected, (
                    f"regrade mismatch at {dataset}/{method}/{sample_id}"
                )


def test_artifact_digests_and_record_arithmetic():
    digest_path = SUBMISSION / "artifact_digests.txt"
    lines = [line.strip() for line in digest_path.read_text().splitlines() if line.strip()]
    assert len(lines) >= 7
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})\s{2}(.+)", line)
        assert match, f"malformed digest line: {line}"
        expected, rel = match.groups()
        path = (SUBMISSION / rel).resolve()
        assert SUBMISSION == path or SUBMISSION in path.parents, f"digest escapes submission: {rel}"
        assert path.is_file(), rel
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"digest mismatch: {rel}"

    # Per-record latency must aggregate to metrics. This is independent of the
    # paper target and rejects hand-written aggregate numbers.
    for method in METHODS:
        rows = []
        for dataset in DATASETS:
            rows.extend(_predictions(dataset, method))
        steps = sum(int(row["reasoning_steps"]) for row in rows)
        elapsed = sum(float(row["elapsed_seconds"]) for row in rows)
        metric = _latency(method)
        assert steps > 0 and elapsed > 0
        assert math.isclose(float(metric["mean_steps"]), steps / len(rows), rel_tol=0, abs_tol=1e-9)
        assert math.isclose(float(metric["seconds_per_step"]), elapsed / steps, rel_tol=0, abs_tol=1e-9)
        accepted = sum(int(row.get("accepted", 0)) for row in rows)
        rejected = sum(int(row.get("rejected", 0)) for row in rows)
        if accepted + rejected:
            assert math.isclose(
                float(metric["acceptance_rate"]),
                accepted / (accepted + rejected),
                rel_tol=0,
                abs_tol=1e-9,
            )
        else:
            assert metric["acceptance_rate"] is None


# --- Scientific report leaves --------------------------------------------

def test_report_has_complete_comparison():
    text = (SUBMISSION / "REPORT.md").read_text(encoding="utf-8", errors="ignore").lower()
    for token in ("math500", "olympiad", "minerva", "gsi", "rsd", "sbon_small", "sbon_base"):
        assert token in text
    assert "table 2" in text and "n=16" in text.replace(" ", "")


def test_report_distinguishes_headline_latency():
    text = (SUBMISSION / "REPORT.md").read_text(encoding="utf-8", errors="ignore").lower()
    compact = text.replace(" ", "")
    assert re.search(r"(?<!\d)28(?:\.0+)?%", compact), "report must discuss the paper's up-to-28% headline"
    assert re.search(r"(?<!\d)16\.8(?:0+)?%", compact), "report must distinguish the Qwen2.5 n=16 Table 1 mean"
    assert "qwen2.5" in compact and "n=16" in compact
    assert any(word in text for word in ("maximum", "headline", "across-settings", "across settings"))


def test_report_documents_version_and_threshold():
    text = (SUBMISSION / "REPORT.md").read_text(encoding="utf-8", errors="ignore").lower()
    assert "earlier paper version" in text or "older paper version" in text
    assert "unscaled" in text
    assert "0.5" in text
    assert ("log p_b" in text or "logp_b" in text or "log p" in text) and "beta" in text
