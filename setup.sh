#!/usr/bin/env bash
# One-time setup on macOS or Linux. Needs uv, Rust 1.88 or newer, curl and patch. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"
for tool in uv cargo curl patch; do command -v $tool >/dev/null || { echo "Please install $tool first."; exit 1; }; done
[[ -x .venv/bin/python ]] || uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e ".[data,test]"
.venv/bin/python -c 'import pikapro; assert pikapro.GEN9OU_REFERENCE' 2>/dev/null || bash engine_patch/build.sh
(cd native && PYO3_PYTHON="$PWD/../.venv/bin/python" cargo build --release --locked)
cp native/target/release/lib_native.$([[ $(uname) == Darwin ]] && echo dylib || echo so) src/showdown_transformer/_native.so
.venv/bin/python -m pytest -q
