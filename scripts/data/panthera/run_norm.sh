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

CONFIG_NAME="${CONFIG_NAME:-pi05_panthera}"
# 无参数时沿用默认配置；也可传 --config-name pi05_panthera_lora。
# 请通过环境变量 HF_LEROBOT_HOME 指定 LeRobot 数据根目录。
if [[ $# -eq 0 ]]; then
    set -- --config-name "$CONFIG_NAME"
fi
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/compute_norm_stats.py" "$@"
