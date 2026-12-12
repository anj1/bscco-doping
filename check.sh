#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=${LEAN_PROJECT:-$HOME/src/lean/physlib}
export LEAN_PATH="$(cd "$root" && lake env printenv LEAN_PATH)"
lean Sign.lean
lean Charge.lean
lean Box.lean
lean Filter.lean
lean Local.lean
