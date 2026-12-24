#!/bin/sh
# Builds the WASM core, the model file and the wheel. Needs Rust with wasm32-unknown-unknown, and Python with
# numpy and build. The first run downloads the pinned model weights (470 MB) into build/source.
set -eu
cd "$(dirname "$0")"
(cd core && cargo build --release --locked --target wasm32-unknown-unknown)
cp core/target/wasm32-unknown-unknown/release/cq_login_core.wasm python/cq_login/cq_login.wasm
python3 tools/build_model.py build/source python/cq_login/model.cqm
python3 -m build --wheel --outdir dist .
