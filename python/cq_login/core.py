"""Runs cq_login.wasm. The module gets no imports, so it cannot reach the network, files, clock or environment."""
import pathlib

import wasmtime

HERE = pathlib.Path(__file__).parent


class Core:
    def __init__(self):
        self._store = wasmtime.Store()
        module = wasmtime.Module.from_file(self._store.engine, str(HERE / "cq_login.wasm"))
        # An instance with an empty import list: loading fails if the module ever asks for anything.
        self._exports = wasmtime.Instance(self._store, module, []).exports(self._store)
        if not self._call("load", (HERE / "model.cqm").read_bytes()):
            raise RuntimeError("The model file is damaged.")

    def _call(self, name, data):
        at = self._exports["alloc"](self._store, len(data))
        self._exports["memory"].write(self._store, data, at)
        return self._exports[name](self._store, at, len(data))

    def login_code(self, text):
        memory = self._exports["memory"]
        at = self._call("run", text)
        size = int.from_bytes(memory.read(self._store, at, at + 4), "little")
        code = bytes(memory.read(self._store, at + 4, at + 4 + size)).decode()
        self._exports["release"](self._store, at, size + 4)
        return code
