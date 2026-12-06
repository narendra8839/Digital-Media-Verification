#!/usr/bin/env bash
set -e
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR"
exec "${DMV_WSL_PYTHON:-$HOME/venvs/dmv-gpu/bin/python}" "$@"
