#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
        PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
    else
        PYTHON_BIN="$(command -v python)"
    fi
fi
cd "$PROJECT_ROOT"

# 参数直接传给转换脚本，例如 --raw /path/raw --out /path/lerobot。
exec "$PYTHON_BIN" "$SCRIPT_DIR/convert_to_lerobot.py" "$@"
