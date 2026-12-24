"""python3 -m cq_login < digest.txt

Prints a login code for the UTF-8 text on standard input. The text is never stored and never sent.
"""
import sys

from .core import Core

print(Core().login_code(sys.stdin.buffer.read()))
