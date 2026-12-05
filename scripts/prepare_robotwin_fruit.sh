#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/robotwin_fruit_env.sh

INPUT_ROOT="${1:-${ROBOTWIN_INPUT_ROOT:-}}"
if [[ -z "$INPUT_ROOT" ]]; then
  echo "Usage: $0 <robotwin_episode_root> [extra convert args...]  (or set ROBOTWIN_INPUT_ROOT)" >&2
  exit 1
fi
shift || true

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
exec "$PYTHON_BIN" scripts/convert_robotwin_panthera_to_lerobot.py \
  --input-root "$INPUT_ROOT" \
  --output-root "$HF_LEROBOT_HOME" \
  --repo-id "${OPENPI_DATASET_REPO:-robotwin_fruit_panthera}" \
  --fps "${ROBOTWIN_FPS:-30}" \
  "$@"
