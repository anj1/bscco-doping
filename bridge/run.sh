#!/usr/bin/env bash
# Resolve the repository inputs and both levels of Python imports from any cwd.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/bridge:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
script=${1:?usage: bridge/run.sh SCRIPT.py [args...]}
shift
exec "${PYTHON:-python}" "bridge/$script" "$@"
