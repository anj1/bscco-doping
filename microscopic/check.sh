#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${LEAN_PROJECT:-$HOME/src/lean/physlib}
export LEAN_PATH="$(cd "$root" && lake env printenv LEAN_PATH)"
if [[ $# -gt 0 ]]; then
    lean "$@"
else
    for file in lean/*.lean; do
        echo "Checking $file"
        lean "$file"
    done
fi
