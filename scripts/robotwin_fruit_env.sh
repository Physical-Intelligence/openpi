#!/usr/bin/env bash
# Source this file before openpi data conversion, norm-stat computation, or training.
_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export OPENPI_DATASET_REPO="${OPENPI_DATASET_REPO:-robotwin_fruit_panthera}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$_REPO_ROOT/data/lerobot}"
export OPENPI_DATA_ROOT="${OPENPI_DATA_ROOT:-$HF_LEROBOT_HOME/$OPENPI_DATASET_REPO}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
