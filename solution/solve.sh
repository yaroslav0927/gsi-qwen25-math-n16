#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMISSION=/workspace/submission

rm -rf "$SUBMISSION"
mkdir -p "$SUBMISSION"
cp -a "$SCRIPT_DIR/oracle_src/." "$SUBMISSION/"
chmod +x "$SUBMISSION/run.sh"

"$SUBMISSION/run.sh" \
  --seed 0 \
  --n 16 \
  --datasets math500,olympiad,minerva \
  --methods gsi,rsd,sbon_small,sbon_base \
  --output-dir "$SUBMISSION"
