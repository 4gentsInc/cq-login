"""Tests of the built package: run ./build.sh first, then `python -m unittest discover tests`."""
import base64
import pathlib
import subprocess
import sys
import unittest
import zlib

import wasmtime

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "python"))
from cq_login.core import HERE, Core

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
JAZZ = (FIXTURES / "jazz.ko.txt").read_bytes()
core = Core()


class Login(unittest.TestCase):
    def test_the_module_imports_nothing(self):
        module = wasmtime.Module.from_file(wasmtime.Engine(), str(HERE / "cq_login.wasm"))
        self.assertEqual(len(module.imports), 0)

    def test_the_command_prints_the_recorded_login_code(self):
        """The same text gives the same code on every machine."""
        run = subprocess.run([sys.executable, "-m", "cq_login"], input=JAZZ, capture_output=True, cwd=ROOT / "python", check=True)
        self.assertEqual(run.stdout.decode(), (FIXTURES / "jazz.login-code.txt").read_text())

    def test_the_format(self):
        code = core.login_code(JAZZ)
        self.assertRegex(code, r"^cq1\.e5s1\.609\.[\w-]{512}\.[0-9a-f]{8}$")
        body, checksum = code.rsplit(".", 1)
        self.assertEqual(int(checksum, 16), zlib.crc32(body.encode()))
        vector = base64.urlsafe_b64decode(body.rsplit(".", 1)[1])
        self.assertEqual((len(vector), max(min(b, 256 - b) for b in vector)), (384, 127))

    def test_any_input_gives_a_code(self):
        for text, tokens in ((b"", 0), (b" \n", 0), (b"\xff\xfe", 2), (JAZZ * 4, 609 * 4)):
            self.assertEqual(core.login_code(text).split(".")[2], str(tokens))


if __name__ == "__main__":
    unittest.main()
