#!/bin/sh
# Builds the release files. The model converter needs Python and NumPy and downloads pinned weights into build/source.
set -eu
cd "$(dirname "$0")"
mkdir -p dist
(cd core && cargo build --release --locked --target wasm32-unknown-unknown)
cp core/target/wasm32-unknown-unknown/release/cq_login_core.wasm dist/cq_login.wasm
python3 tools/build_model.py build/source dist/model.cqm
(cd dist && sha256sum cq_login.wasm model.cqm > SHA256SUMS)
