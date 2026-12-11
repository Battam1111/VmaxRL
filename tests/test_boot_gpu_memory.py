"""boot.configure(gpu_mem_fraction=..., preallocate=...): the GPU memory policy for a shared
card, set before jax creates its backends, refused after.

Each case runs in a FRESH interpreter (configure() writes os.environ).
  * before any jax computation: the two variables are set as asked;
  * a value exported in the shell wins (setdefault), and the returned dict says so;
  * after jax has created its backends: RuntimeError, instead of a setting that silently
    does nothing;
  * out-of-range fraction: ValueError.
"""
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")

BEFORE = r'''
import json, os
from vmaxrl import boot
d = boot.configure(gpu_mem_fraction=0.3, preallocate=False)
print(json.dumps(d["gpu_memory"]))
'''

AFTER = r'''
import jax
jax.devices()
from vmaxrl import boot
try:
    boot.configure(gpu_mem_fraction=0.3)
    print("NO-ERROR")
except RuntimeError as e:
    print("RuntimeError")
'''

BAD = r'''
from vmaxrl import boot
try:
    boot.configure(gpu_mem_fraction=1.5)
    print("NO-ERROR")
except ValueError:
    print("ValueError")
'''

_CLEARED = ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE")


def run(code, **over):
    env = {k: v for k, v in os.environ.items() if k not in _CLEARED}
    env["PYTHONPATH"] = os.pathsep.join([SRC] + ([env["PYTHONPATH"]]
                                                 if env.get("PYTHONPATH") else []))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["GRID_BOOT_QUIET"] = "1"
    env["GRID_CACHE_SEED"] = "0"
    env.update(over)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stdout + p.stderr)
    return p.stdout.strip().splitlines()[-1]


class TestGpuMemoryPolicy(unittest.TestCase):

    def test_set_before_backends(self):
        d = json.loads(run(BEFORE))
        self.assertEqual(d["XLA_PYTHON_CLIENT_MEM_FRACTION"], "0.3")
        self.assertEqual(d["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")
        self.assertFalse(d["backends_initialized_at_configure"])

    def test_shell_export_wins(self):
        d = json.loads(run(BEFORE, XLA_PYTHON_CLIENT_MEM_FRACTION="0.25"))
        self.assertEqual(d["XLA_PYTHON_CLIENT_MEM_FRACTION"], "0.25")
        self.assertEqual(d["requested"]["gpu_mem_fraction"], 0.3)

    def test_refused_after_backends(self):
        self.assertEqual(run(AFTER), "RuntimeError")

    def test_bad_fraction(self):
        self.assertEqual(run(BAD), "ValueError")


if __name__ == "__main__":
    unittest.main()
