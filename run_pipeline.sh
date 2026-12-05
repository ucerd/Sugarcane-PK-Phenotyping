#!/usr/bin/env bash
set -euo pipefail
ROOT="${SUGARCANE_PK_ROOT:?Set SUGARCANE_PK_ROOT to extracted dataset root}"
OUT="${1:-outputs/paper}"
shift || true
python -m sugarcane run --data-root "$ROOT" --out-dir "$OUT" --strict-paper "$@"
