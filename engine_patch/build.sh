#!/usr/bin/env bash
# Download pikapro 0.3.0, check it, apply the patch and install it into the project's environment.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
python="$root/.venv/bin/python"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
curl --fail --silent --show-error --location --retry 2 \
  https://files.pythonhosted.org/packages/a8/2b/7fdb0211e7c1749456c413d923e280abf6ceeccb333d58d5a5cf19384422/pikapro-0.3.0.tar.gz -o source.tar.gz
echo '8ec1ba8f11d2c552dad1257b80059bb01282ee9889ea10d0d4893f7c47954d18  source.tar.gz' | shasum -a 256 --check
tar xf source.tar.gz
cd pikapro-0.3.0
patch -p1 < "$here/gen9ou-0.11.11.patch"
# The published lock includes omitted workspace crates. Prune them while
# checking that every external crate keeps its original version and checksum.
cp Cargo.lock ../original.lock
cargo fetch
"$python" - <<'PY'
import pathlib, tomllib
def external(path):
    pkgs = tomllib.loads(pathlib.Path(path).read_text())["package"]
    return {(p["name"], p["version"], p["source"], p.get("checksum")) for p in pkgs if "source" in p}
if external("Cargo.lock") - external("../original.lock"):
    raise SystemExit("unexpected dependency change")
PY
uvx --from maturin==1.16.0 maturin build --locked -i "$python"
uv pip install --python "$python" --reinstall --no-deps target/wheels/*.whl
cd "$root"
"$python" -B -c 'import pikapro; assert pikapro.GEN9OU_REFERENCE == "pokemon-showdown@0.11.11"; print(pikapro.__file__)'
