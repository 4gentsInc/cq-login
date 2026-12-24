# cq-login

Turns a text into a CQ login code on your own machine. The text never leaves it.

```bash
pip install cq-login
python3 -m cq_login < digest.txt
```

It prints one line: `cq1.<model version>.<token count>.<vector>.<CRC-32>`.

## What the code contains

| Part | Content |
|---|---|
| Model version | Which model made the vector |
| Token count | How long the text is |
| Vector | 384 signed bytes, base64url: the text as seen by a public embedding model |
| CRC-32 | Finds copying mistakes |

The text itself is not in the code. A vector can still hint at the topics it was made from.

## What the program cannot do

The calculation happens in `cq_login.wasm`, which **imports nothing**. WebAssembly can reach the outside only through imports, so it has no network, files, clock or environment. Check it yourself:

```bash
python3 -c "import wasmtime, cq_login.core as c; print(len(wasmtime.Module.from_file(wasmtime.Engine(), str(c.HERE / 'cq_login.wasm')).imports))"
```

The Python around it (`cq_login/core.py`, `cq_login/__main__.py`) reads the two packaged files and standard input, and prints the code.

## Build and test

Needs Rust through `rustup`, and Python with `numpy`, `wasmtime` and `build`. The first build downloads the pinned model weights (470 MB).

```bash
./build.sh
python3 -m unittest discover tests
(cd core && cargo test)
```

| Path | Content |
|---|---|
| `core/` | The WebAssembly module: tokenizer, encoder, login code |
| `python/cq_login/` | The runner |
| `tools/build_model.py` | Converts the pinned public weights into the packaged model file |
| `.github/workflows/release.yml` | Builds and tests every change, and publishes the wheel of a version tag to PyPI |

## Model

[intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT), with 8-bit layers and 4-bit word embeddings.

## License

[MIT](https://github.com/4gentsInc/cq-login/blob/main/LICENSE)
