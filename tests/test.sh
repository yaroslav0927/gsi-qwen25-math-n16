#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${PYTHON_BIN:-}" ]; then
    PYTHON_RUNNER="$PYTHON_BIN"
elif [ -x /opt/tbench-testing/bin/python ]; then
    PYTHON_RUNNER=/opt/tbench-testing/bin/python
else
    PYTHON_RUNNER=python3
fi

# Test-only dependencies belong here, never in environment/Dockerfile.
if ! "$PYTHON_RUNNER" -c "import pytest" >/dev/null 2>&1; then
    "$PYTHON_RUNNER" -m pip install --quiet pytest==8.4.1
fi

if [ -n "${VERIFIER_LOG_DIR:-}" ]; then
    mkdir -p "$VERIFIER_LOG_DIR"
    LOG_DIR="$VERIFIER_LOG_DIR"
elif mkdir -p /logs/verifier 2>/dev/null; then
    LOG_DIR=/logs/verifier
else
    LOG_DIR="$SCRIPT_DIR"
fi

OUTPUT_PATH="${SCORE_BREAKDOWN_OUTPUT:-$LOG_DIR/score_breakdown.json}"
SUBMISSION_DIR="${SUBMISSION_DIR:-/workspace/submission}"
RUBRIC_PATH="$SCRIPT_DIR/rubrics.json"

# `|| status=$?` keeps `set -e` from aborting before we write a reward file:
# a crashing verifier must still emit reward.txt (score 0) rather than leave
# harbor with RewardFileNotFoundError and a hard trial error.
status=0
"$PYTHON_RUNNER" "$SCRIPT_DIR/evaluate.py" \
    --submission "$SUBMISSION_DIR" \
    --rubric "$RUBRIC_PATH" \
    --output "$OUTPUT_PATH" || status=$?

if [ -f "$OUTPUT_PATH" ]; then
    "$PYTHON_RUNNER" - "$OUTPUT_PATH" "$LOG_DIR/reward.txt" <<'PY'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
Path(sys.argv[2]).write_text(f"{float(data.get('score', 0.0)):.12g}\n", encoding="utf-8")
PY
else
    echo 0 > "$LOG_DIR/reward.txt"
fi

exit "$status"
