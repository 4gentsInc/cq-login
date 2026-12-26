# cq-login

Turns a UTF-8 text into a CQ login code on the device running the calculator. The browser and CQ server use the same WebAssembly module and model.

## Release files

Each [GitHub Release](https://github.com/4gentsInc/cq-login/releases) contains `cq_login.wasm`, `model.cqm`, and `SHA256SUMS`. Download the files from the same tag and run `sha256sum -c SHA256SUMS` in the download directory.

To check a release locally, run the Node.js 24 runner from this checkout. It reads standard input and prints one line.

```bash
node tools/login.mjs /path/to/downloaded/files < digest.txt
```

## What the code contains

| Part | Content |
|---|---|
| Model version | Which model made the vector |
| Token count | How long the text is |
| Vector | 384 signed bytes, base64url, representing the text as seen by the embedding model |
| CRC-32 | Detects copying mistakes |

The code has no plaintext field. The vector can still reveal some information about the topics in the text.

The WebAssembly module has no imports. Its host reads the model and input bytes and receives the code. The calculator cannot access the network, files, clock or environment.

## Build and test

Use the repository's pinned Rust toolchain through `rustup`, Node.js 24 for the tests, and Python with NumPy for the model converter. The first model build downloads the pinned weights (about 470 MB).

```bash
./build.sh
(cd core && cargo test --locked)
node --test tests/login.test.mjs
(cd dist && sha256sum -c SHA256SUMS)
```

`build.sh` writes the three release files to `dist/`. The tests use the exact WASM and model from that directory.

| Path | Content |
|---|---|
| `core/` | Tokenizer, encoder and login-code format compiled to WebAssembly |
| `tools/build_model.py` | Converts the pinned public weights to `model.cqm` |
| `tools/login.mjs` | Runs the calculator with the standard WebAssembly API in Node.js |
| `.github/workflows/release.yml` | Builds and tests the files and publishes the tested artifacts for a matching version tag |

## Model and license

[intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), with 8-bit layers and 4-bit word embeddings. The code and model are MIT-licensed. [License](LICENSE)
