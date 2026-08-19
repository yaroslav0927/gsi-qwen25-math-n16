"""Generic PaperBench+ weighted-rubric evaluator.

Task-specific behavior belongs in test_outputs.py and rubrics.json. This module
walks hierarchical sibling-normalized weights, runs supported graders, and writes
the per-leaf score breakdown consumed by test.sh.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib import error, request

TESTS_DIR = Path(__file__).resolve().parent
TASK_DIR = TESTS_DIR.parent

# Text and binary suffixes used to build bounded LLM-judge context.
TEXT_SUFFIXES = {".py", ".sh", ".md", ".json", ".yaml", ".yml", ".txt", ".log", ".toml"}
BINARY_SUFFIXES = {".bin", ".pt", ".pth", ".safetensors", ".npz", ".npy", ".pdf"}


def post_json(url, payload, headers, timeout=90):
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=data, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"http {e.code} from {url}: {body}") from e


class Evaluator:
    def __init__(self, submission: Path, rubric: Path, output: Path):
        self.submission = submission
        self.rubric = rubric
        self.output = output
        self.unit_cache: dict[str, tuple[float, bool, str]] = {}
        self.llm_mode = os.environ.get("LLM_JUDGE_MODE", "auto")
        # Load rubric
        with rubric.open(encoding="utf-8") as f:
            self.rubric_tree = json.load(f)
        # Flatten leaves
        self.leaves = self._flatten(self.rubric_tree)
        self._validate_rubric()

    def _flatten(self, node, leaves=None, inherited_weight=1.0, is_root=True, depth=0):
        if leaves is None:
            leaves = []
        node_weight = 1.0 if is_root else float(node.get("weight", 0) or 0)
        effective_weight = inherited_weight * node_weight
        if not node.get("children"):
            leaf = dict(node)
            leaf["_effective_weight"] = effective_weight
            leaf["_depth"] = depth
            leaves.append(leaf)
        else:
            for c in node["children"]:
                self._flatten(c, leaves, effective_weight, False, depth + 1)
        return leaves

    def _validate_rubric(self) -> None:
        errors: list[str] = []

        def check_weights(node, path="root"):
            children = node.get("children") or []
            if not children:
                return
            total = sum(float(child.get("weight", 0) or 0) for child in children)
            if abs(total - 1.0) > 1e-6:
                errors.append(f"{path} child weights sum to {total}, not 1")
            for index, child in enumerate(children):
                check_weights(child, f"{path}.{index}")

        check_weights(self.rubric_tree)
        if len(self.leaves) < 25:
            errors.append(f"rubric has {len(self.leaves)} leaves; at least 25 required")
        if max((leaf["_depth"] for leaf in self.leaves), default=0) < 2:
            errors.append("rubric depth must be at least 2")
        deterministic = sum(
            1
            for leaf in self.leaves
            if (leaf.get("grader_spec") or {}).get("type")
            in {"unit_test", "regex_numeric", "shell_exit_code"}
        )
        if self.leaves and deterministic / len(self.leaves) < 0.2:
            errors.append("deterministic grader coverage is below 20%")
        if errors:
            raise ValueError("invalid rubrics.json: " + "; ".join(errors))

    def submission_context(self) -> str:
        max_chars = int(os.environ.get("LLM_JUDGE_CONTEXT_CHARS", "30000"))
        chunks: list[str] = []
        if self.submission.exists():
            files = [p for p in self.submission.rglob("*") if p.is_file()]
            files.sort(key=lambda p: (self._priority(p), str(p)))
            for path in files:
                if path.suffix.lower() in BINARY_SUFFIXES:
                    continue
                if path.suffix.lower() not in TEXT_SUFFIXES and path.stat().st_size > 750_000:
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rel = path.relative_to(self.submission)
                chunks.append(f"# === /workspace/submission/{rel} ===\n{text[:6000]}")
                if sum(len(c) for c in chunks) >= max_chars:
                    break
        return "\n\n".join(chunks) or "(no readable submission artifacts found)"

    @staticmethod
    def _priority(path: Path) -> int:
        name = path.name.lower()
        # Narrative artifacts first, then source code
        if name in {"report.md", "metrics.json", "channel_analysis.json", "run.log", "reproduction_plan.json"}:
            return 0
        if path.suffix.lower() == ".py":
            return 1
        return 2

    def call_openai_compatible(self, prompt: str, provider: str) -> str:
        model = os.environ.get("LLM_JUDGE_MODEL") or "gpt-5.4"
        # A DEDICATED judge key fully isolates the judge from the *agent's*
        # OPENAI_* env (which the harness reassigns per agent provider, e.g.
        # an openai/* agent points OPENAI_BASE_URL at portkey). When set, we
        # do NOT inherit OPENAI_BASE_URL — default to OpenAI unless the run
        # explicitly pins LLM_JUDGE_BASE_URL.
        judge_key = os.environ.get("LLM_JUDGE_API_KEY")
        if judge_key:
            api_key = judge_key
            base_url = os.environ.get("LLM_JUDGE_BASE_URL", "https://api.openai.com/v1")
        else:
            api_key = os.environ.get("OPENAI_API_KEY")
            base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        # A real User-Agent is REQUIRED: the portkey gateway blocks the
        # default "Python-urllib/x.y" UA and (misleadingly) returns 403 code
        # 1010, which looks like an auth failure but is bot-protection.
        headers = {"Content-Type": "application/json",
                   "User-Agent": "paperbench-verifier/1.0"}
        if provider == "portkey":
            base_url = os.environ.get("PORTKEY_GATEWAY_URL", "https://api.portkey.ai/v1")
            api_key = os.environ.get("PORTKEY_API_KEY")
            headers["x-portkey-api-key"] = os.environ["PORTKEY_API_KEY"]
            for env_name, header in (
                ("PORTKEY_PROVIDER", "x-portkey-provider"),
                ("PORTKEY_CONFIG", "x-portkey-config"),
                ("PORTKEY_VIRTUAL_KEY", "x-portkey-virtual-key"),
                ("PORTKEY_METADATA", "x-portkey-metadata"),
            ):
                if os.environ.get(env_name):
                    headers[header] = os.environ[env_name]
        if not api_key:
            raise RuntimeError(f"missing api key for {provider}")
        headers["Authorization"] = f"Bearer {api_key}"
        max_tokens_key = "max_completion_tokens" if any(s in model.lower() for s in ("gpt-5", "o1", "o3", "o4")) else "max_tokens"
        payload = {
            "model": model,
            max_tokens_key: int(os.environ.get("LLM_JUDGE_MAX_TOKENS", "1024")),
            "messages": [
                {"role": "system", "content": "You are a strict but fair ML replication rubric judge."},
                {"role": "user", "content": prompt},
            ],
        }
        # NB: do not force temperature. Newer models (gpt-5*, claude-opus-4-8,
        # claude-fable-5, ...) reject a temperature override ("deprecated for
        # this model"); the judge prompt already constrains output to JSON.
        data = post_json(f"{base_url.rstrip('/')}/chat/completions", payload, headers)
        return data["choices"][0]["message"]["content"]

    def pending_llm_result(self, note: str):
        return 0.0, False, True, f"PENDING_JUDGE: {note}"

    def run_llm_judge(self, leaf, spec):
        if self.llm_mode == "off":
            return self.pending_llm_result("llm_mode=off")
        provider = os.environ.get("LLM_JUDGE_PROVIDER", "").strip().lower()
        if not provider:
            if os.environ.get("LLM_JUDGE_API_KEY"):
                provider = "openai"  # dedicated judge key -> openai-compatible
            elif os.environ.get("PORTKEY_API_KEY"):
                provider = "portkey"
            elif os.environ.get("OPENAI_API_KEY"):
                provider = "openai"
            elif os.environ.get("ANTHROPIC_API_KEY"):
                provider = "anthropic"
        if not provider:
            return self.pending_llm_result("no judge api key configured")
        prompt = (
            "You are grading a PaperBench-style ML reproduction rubric leaf. "
            "Use only the evidence in the supplied submission artifacts and paper excerpt. "
            "Return compact JSON with keys score, passed, and justification. "
            "score must be a number from 0 to 1; passed should be true only for score >= 0.5.\n\n"
            f"Leaf id: {leaf.get('id', '')}\n"
            f"Criterion: {leaf.get('criterion', '')}\n"
            f"Judge prompt: {spec.get('prompt', '')}\n\n"
            "--- EVIDENCE ---\n"
            f"{self.submission_context()}"
        )
        try:
            text = self.call_openai_compatible(prompt, provider)
        except Exception as e:
            return self.pending_llm_result(f"judge_call_failed: {e!r}")
        score, passed, justification = _parse_judge_response(text)
        return score, passed, False, f"[judge: {provider}] {justification[:600]}"

    def run_unit_test(self, spec):
        target = spec.get("target", "")
        if not target:
            return 0.0, False, "no target specified"
        if target in self.unit_cache:
            return self.unit_cache[target][:3]
        # Resolve the "tests/<file>.py::node" target to an absolute path
        # against this tests dir, so it works regardless of pytest's cwd.
        resolved = target
        if "::" in target:
            relpath, node = target.split("::", 1)
            cand = (TESTS_DIR / Path(relpath).name)
            if cand.exists():
                resolved = f"{cand}::{node}"
        try:
            # Symlink /workspace/submission -> self.submission so any test
            # that hardcodes /workspace/submission still works (local runs).
            # In the modal shared verifier the submission already IS
            # /workspace/submission, so NEVER symlink a path to itself
            # (that creates an ELOOP and crashes the whole verifier).
            symlink_target = Path("/workspace/submission")
            sub_resolved = self.submission.resolve()
            if (sub_resolved != symlink_target
                    and not symlink_target.exists()
                    and not symlink_target.is_symlink()):
                try:
                    symlink_target.symlink_to(sub_resolved)
                except (OSError, PermissionError):
                    pass  # best-effort; SUBMISSION_DIR is also passed to tests
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-x", "-q", resolved, "-c", "/dev/null", "-p", "no:cacheprovider"],
                capture_output=True, text=True,
                # GPU behavioural leaves load real models + run held-out eval;
                # the per-leaf budget must accommodate a model load + inference
                # while staying under the verifier timeout_sec (task.toml).
                timeout=int(os.environ.get("UNIT_TEST_TIMEOUT_SEC", "3300")),
                # cwd is the submission dir when it exists; fall back to the
                # tests dir if the agent produced no submission (a missing
                # cwd raises FileNotFoundError and would crash the verifier).
                cwd=str(self.submission if self.submission.exists() else TESTS_DIR),
                env={**os.environ,
                     "PYTHONPATH": str(self.submission),
                     "SUBMISSION_DIR": str(self.submission)},
            )
        except subprocess.TimeoutExpired:
            return 0.0, False, f"unit test timeout: {target}"
        ok = proc.returncode == 0
        tail = (proc.stdout[-900:] + ("\n--STDERR--\n" + proc.stderr[-500:] if proc.stderr else "")).strip()
        result = (1.0 if ok else 0.0, ok, f"target={target}; exit={proc.returncode}; {tail}")
        self.unit_cache[target] = result
        return result[:3]

    def run_regex_numeric(self, spec):
        pattern = spec.get("pattern", "")
        path = self.submission / spec.get("path", "metrics.json")
        flags = re.MULTILINE | re.DOTALL
        if not path.exists():
            return 0.0, False, f"path not found: {path}"
        text = path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(pattern, text, flags)
        if not m:
            return 0.0, False, f"pattern not found: {pattern[:80]}"
        raw = m.group(1) if m.lastindex else m.group(0)
        try:
            value = float(raw)
        except ValueError:
            return 0.0, False, f"matched value is not numeric: {raw[:80]}"
        minimum = float(spec.get("min", "-inf"))
        maximum = float(spec.get("max", "inf"))
        ok = minimum <= value <= maximum
        return (
            1.0 if ok else 0.0,
            ok,
            f"value={value}; expected [{minimum}, {maximum}]",
        )

    def run_shell_exit_code(self, spec):
        cmd = spec.get("command", "")
        if not cmd:
            return 0.0, False, "no command specified"
        try:
            proc = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=600,
                cwd=str(self.submission.parent),
            )
            ok = proc.returncode == 0
            return (1.0 if ok else 0.0, ok, f"exit={proc.returncode}; stdout={proc.stdout[-200:]}")
        except subprocess.TimeoutExpired:
            return 0.0, False, f"timeout: {cmd[:80]}"

    def grade_leaf(self, leaf):
        required = {
            "criterion", "weight", "grader_spec", "type",
            "importance", "is_positive", "rationale",
        }
        missing = sorted(required - leaf.keys())
        if missing:
            return {
                "id": leaf.get("id", ""),
                "criterion": leaf.get("criterion", ""),
                "weight": float(leaf.get("weight", 0) or 0),
                "effective_weight": float(leaf.get("_effective_weight", 0) or 0),
                "grader_type": "invalid_leaf",
                "score": 0.0,
                "passed": False,
                "pending": False,
                "notes": f"missing required leaf fields: {', '.join(missing)}",
                "duration_sec": 0.0,
                "grader_spec": leaf.get("grader_spec", {}),
            }
        spec = leaf.get("grader_spec", {}) or {}
        gtype = spec.get("type", "missing")
        if gtype == "unit_test":
            score, passed, notes = self.run_unit_test(spec)
            pending = False
        elif gtype == "regex_numeric":
            score, passed, notes = self.run_regex_numeric(spec)
            pending = False
        elif gtype == "shell_exit_code":
            score, passed, notes = self.run_shell_exit_code(spec)
            pending = False
        elif gtype == "llm_judge":
            score, passed, pending, notes = self.run_llm_judge(leaf, spec)
        else:
            score, passed, notes = 0.0, False, f"unknown_grader_type: {gtype}"
            pending = False
        return {
            "id": leaf.get("id", ""),
            "criterion": leaf.get("criterion", ""),
            "weight": float(leaf.get("weight", 0) or 0),
            "effective_weight": float(leaf.get("_effective_weight", 0) or 0),
            "grader_type": gtype,
            "score": score,
            "passed": passed,
            "pending": pending,
            "notes": notes,
            "duration_sec": 0.0,
            "grader_spec": spec,
        }

    def run(self):
        graded = [self.grade_leaf(leaf) for leaf in self.leaves]
        total_w = sum(g.get("effective_weight", 0) for g in graded)
        total_s = sum(g.get("effective_weight", 0) * g.get("score", 0) for g in graded)
        new_total = (total_s / total_w) if total_w else 0.0
        output = {
            "score": new_total,
            "points_awarded": total_s,
            "points_possible": total_w,
            "pending_llm_policy": "zero",
            "grader_counts": {
                "unit_test": sum(1 for g in graded if g["grader_type"] == "unit_test"),
                "regex_numeric": sum(1 for g in graded if g["grader_type"] == "regex_numeric"),
                "llm_judge": sum(1 for g in graded if g["grader_type"] == "llm_judge"),
                "shell_exit_code": sum(1 for g in graded if g["grader_type"] == "shell_exit_code"),
                "invalid_leaf": sum(1 for g in graded if g["grader_type"] == "invalid_leaf"),
            },
            "pending_llm_judges": sum(1 for g in graded if g.get("pending")),
            "leaves": graded,
        }
        self.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
        return output


def _parse_judge_response(text):
    text = text.strip()
    try:
        d = json.loads(text)
        score = float(d.get("score", 0))
        passed = bool(d.get("passed", score >= 0.5))
        justification = str(d.get("justification", ""))
        return max(0.0, min(1.0, score)), passed, justification
    except Exception:
        pass
    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            score = float(d.get("score", 0))
            passed = bool(d.get("passed", score >= 0.5))
            justification = str(d.get("justification", ""))
            return max(0.0, min(1.0, score)), passed, justification
        except Exception:
            pass
    return 0.0, False, f"PARSE_FAILED: {text[:200]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--rubric", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    e = Evaluator(Path(args.submission), Path(args.rubric), Path(args.output))
    out = e.run()
    print(f"[evaluate] score={out['score']:.4f} points={out['points_awarded']:.3f}/{out['points_possible']:.0f}")
    print(f"[evaluate] pending_llm_judges={out['pending_llm_judges']}")
    print(f"[evaluate] wrote {args.output}")


if __name__ == "__main__":
    main()
