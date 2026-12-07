#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# export-requirements.sh
#
# Regenerates requirements/*.txt from uv.lock, for people who don't use uv.
#
# Source of truth: pyproject.toml + uv.lock
# The generated files are OUTPUT. Never edit them by hand.
#
# Usage (from anywhere inside the repo):
#   bash scripts/export-requirements.sh
#
# Produces:
#   requirements/requirements.txt      -> runtime deps only (pip install -r ...)
#   requirements/requirements-dev.txt  -> runtime + dev deps (pytest, ruff, jupyter...)
# -----------------------------------------------------------------------------
set -euo pipefail

# Resolve repo root from this script's location, so it works from any cwd
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="requirements"   # relative, so generated headers do not leak your local path

cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv not found. Install it: https://docs.astral.sh/uv/" >&2
  exit 1
fi

if [[ ! -f pyproject.toml ]]; then
  echo "error: pyproject.toml not found in $ROOT" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

# Make sure uv.lock matches pyproject.toml (no-op if already in sync)
uv lock --quiet

COMMON_FLAGS=(--frozen --no-hashes --no-emit-project --quiet)

# Runtime only
uv export "${COMMON_FLAGS[@]}" --no-dev \
  --output-file "$OUT_DIR/requirements.txt"

# Runtime + dev group
uv export "${COMMON_FLAGS[@]}" \
  --output-file "$OUT_DIR/requirements-dev.txt"

count() { grep -cE '^[A-Za-z0-9]' "$1" || true; }

echo "✔ requirements/requirements.txt      ($(count "$OUT_DIR/requirements.txt") packages)"
echo "✔ requirements/requirements-dev.txt  ($(count "$OUT_DIR/requirements-dev.txt") packages)"