"""Builds the model file of cq-login from the pinned public weights.

    python tools/build_model.py <download directory> <output file>

Needs numpy only. Downloads intfloat/multilingual-e5-small (MIT) when the files are not in the directory yet, checks
their SHA-256, and writes 8-bit layers, 4-bit word embeddings and the vocabulary in one file.
"""
import hashlib
import json
import pathlib
import struct
import sys
import urllib.request

import numpy as np

SOURCE = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/"
FILES = {"model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477", "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"}
MODEL_ID = "e5s1"
PREFIX = "query:"  # How this model expects a text to be introduced.
DIM, HIDDEN, LAYERS, HEADS, WINDOW = 384, 1536, 12, 12, 512


def fetch(folder):
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists():
            urllib.request.urlretrieve(SOURCE + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} is not the pinned file")


def tensors(path):
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    index = json.loads(raw[8 : 8 + size])
    kinds = {"F32": np.float32, "F16": np.float16}
    out = {}
    for name, info in index.items():
        if name == "__metadata__" or info["dtype"] not in kinds:
            continue
        start, end = (8 + size + x for x in info["data_offsets"])
        out[name.removeprefix("bert.")] = np.frombuffer(raw[start:end], kinds[info["dtype"]]).reshape(info["shape"]).astype(np.float32)
    return out


def floats(a):
    return np.asarray(a, "<f4").tobytes()


def short(text):
    raw = text.encode()
    return bytes([len(raw)]) + raw


def build(folder):
    t = tensors(folder / "model.safetensors")
    vocab = json.loads((folder / "tokenizer.json").read_text("utf-8"))["model"]["vocab"]
    words = t["embeddings.word_embeddings.weight"][: len(vocab)]

    def linear(name):
        w = t[name + ".weight"]
        scale = np.maximum(np.abs(w).max(1), 1e-9) / 127
        return floats(scale) + np.rint(w / scale[:, None]).astype(np.int8).tobytes() + floats(t[name + ".bias"])

    def norm(name):
        return floats(t[name + ".weight"]) + floats(t[name + ".bias"])

    out = [b"CQM1", short(MODEL_ID), short(PREFIX), struct.pack("<6I", len(vocab), DIM, HEADS, HIDDEN, LAYERS, WINDOW)]
    for piece, score in vocab:
        out.append(short(piece) + struct.pack("<f", score))
    scale = np.maximum(np.abs(words).max(1), 1e-9) / 7
    nibbles = (np.rint(words / scale[:, None]) + 8).astype(np.uint8)
    out += [floats(scale), (nibbles[:, 0::2] | nibbles[:, 1::2] << 4).tobytes()]
    # Every token has type 0, so its embedding is folded into the positions.
    out.append(floats(t["embeddings.position_embeddings.weight"][:WINDOW] + t["embeddings.token_type_embeddings.weight"][0]))
    out.append(norm("embeddings.LayerNorm"))
    for i in range(LAYERS):
        p = f"encoder.layer.{i}."
        out += [linear(p + "attention.self." + n) for n in ("query", "key", "value")]
        out += [linear(p + "attention.output.dense"), norm(p + "attention.output.LayerNorm")]
        out += [linear(p + "intermediate.dense"), linear(p + "output.dense"), norm(p + "output.LayerNorm")]
    return b"".join(out)


if __name__ == "__main__":
    folder, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    fetch(folder)
    target.write_bytes(build(folder))
    print(target, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest())
