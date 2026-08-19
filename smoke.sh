#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 - "$TASK_DIR" <<'PY'
from __future__ import annotations

import compileall
import json
import sys
import tomllib
from pathlib import Path

task = Path(sys.argv[1])
required = [
    "environment/Dockerfile",
    "environment/paper/paper.pdf",
    "environment/paper/paper.md",
    "environment/data/MANIFEST.json",
    "instruction.md",
    "network_blacklist.txt",
    "solution/solve.sh",
    "tests/evaluate.py",
    "tests/rubrics.json",
    "tests/test.sh",
    "task.toml",
]
missing = [name for name in required if not (task / name).is_file()]
if missing:
    raise SystemExit(f"missing required files: {missing}")

with (task / "task.toml").open("rb") as f:
    config = tomllib.load(f)
if "difficulty" in config.get("metadata", {}):
    raise SystemExit("metadata.difficulty must not be included before packaging")

rubric = json.loads((task / "tests/rubrics.json").read_text())
leaves = []

def walk(node, inherited=1.0):
    if isinstance(node, list):
        for child in node:
            walk(child, inherited)
        return
    weight = float(node.get("weight", 1.0))
    effective = inherited * weight
    children = node.get("children", [])
    if children:
        total = sum(float(child.get("weight", 1.0)) for child in children)
        if abs(total - 1.0) > 1e-9:
            raise SystemExit(
                f"sibling rubric weights do not sum to 1 under {node.get('id')}: {total}"
            )
        for child in children:
            walk(child, effective)
    else:
        leaves.append((node.get("id"), effective))

walk(rubric)
if len(leaves) < 25:
    raise SystemExit(f"rubric has only {len(leaves)} leaves")
if abs(sum(weight for _, weight in leaves) - 1.0) > 1e-9:
    raise SystemExit("effective rubric weights do not sum to 1")

docker_lines = [
    line.strip().lower()
    for line in (task / "environment/Dockerfile").read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]
for forbidden in ("copy tests", "copy solution", "add tests", "add solution"):
    if any(line.startswith(forbidden) for line in docker_lines):
        raise SystemExit(f"Dockerfile contains forbidden content: {forbidden}")

if not compileall.compile_dir(
    str(task / "solution/oracle_src/src"),
    quiet=1,
    force=True,
):
    raise SystemExit("oracle source does not compile")
if not compileall.compile_file(
    str(task / "tests/test_outputs.py"),
    quiet=1,
    force=True,
):
    raise SystemExit("tests do not compile")

holdout_files = [
    p for p in (task / "tests/holdout_data").rglob("*")
    if p.is_file() and "__pycache__" not in p.parts
]
if not holdout_files:
    raise SystemExit("tests/holdout_data is empty")

print(f"static smoke passed: {len(leaves)} rubric leaves, {len(holdout_files)} holdout files")
PY

bash -n "$TASK_DIR/solution/solve.sh"
bash -n "$TASK_DIR/solution/oracle_src/run.sh"
bash -n "$TASK_DIR/tests/test.sh"

echo "smoke.sh: PASS"
