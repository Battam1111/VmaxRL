"""Where the persistent compilation cache goes by default: one directory per user.

Until 2026-10-05 boot.configure() defaulted to the literal /tmp/jax_cache_local, which every
user of a machine shared, so one user's runs wrote into another user's cache.  The default is
now $XDG_CACHE_HOME/vmaxrl/jax, or ~/.cache/vmaxrl/jax when
XDG_CACHE_HOME is unset; GRID_CACHE_DIR and JAX_COMPILATION_CACHE_DIR still override it,
and the reuse store of exe_reuse.py follows the cache (<cache>_executables).

Only the location moves, never the program: the cache directory is excluded from the reuse
key and jax keys its cache on the lowered program, not on where the cache lives.

Each case runs configure() in a FRESH interpreter, because configure() writes os.environ
(XLA_FLAGS, the cache variables) and must not leak into the rest of the suite.  jax-free.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")

PROBE = r'''
import json, os, sys
from vmaxrl import boot, exe_reuse
before = exe_reuse.default_dir()
decided = boot.configure()
print(json.dumps({"cache": decided["compilation_cache_dir"],
                  "env": os.environ["JAX_COMPILATION_CACHE_DIR"],
                  "exe_before_configure": before,
                  "exe_after_configure": exe_reuse.default_dir(),
                  "exists": os.path.isdir(decided["compilation_cache_dir"])}))
'''

_CLEARED = ("GRID_CACHE_DIR", "JAX_COMPILATION_CACHE_DIR", "XDG_CACHE_HOME",
            "GRID_CACHE_SEED_FROM", "GRID_CACHE_SEED")


def probe(home, **env_over):
    env = {k: v for k, v in os.environ.items() if k not in _CLEARED}
    env["HOME"] = home
    env["USERPROFILE"] = home          # what os.path.expanduser reads on Windows
    env["PYTHONPATH"] = os.pathsep.join(
        [SRC] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(env_over)
    p = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError("probe failed:\n" + p.stdout + p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])


def same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class TestDefaultCacheIsPerUser(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vmaxrl_cache_loc_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = os.path.join(self.tmp, "home")
        os.makedirs(self.home)

    def test_xdg_cache_home_set(self):
        xdg = os.path.join(self.tmp, "xdg")
        r = probe(self.home, XDG_CACHE_HOME=xdg)
        want = os.path.join(xdg, "vmaxrl", "jax")
        self.assertTrue(same(r["cache"], want), r)
        self.assertTrue(same(r["env"], want), r)
        self.assertTrue(r["exists"], "seeding (on by default) creates the nested directory")
        self.assertTrue(same(r["exe_after_configure"], want + "_executables"), r)
        self.assertTrue(same(r["exe_before_configure"], want + "_executables"), r)

    def test_xdg_cache_home_unset_uses_home_dot_cache(self):
        r = probe(self.home)
        want = os.path.join(self.home, ".cache", "vmaxrl", "jax")
        self.assertTrue(same(r["cache"], want), r)
        self.assertTrue(same(r["exe_after_configure"], want + "_executables"), r)

    def test_xdg_cache_home_empty_counts_as_unset(self):
        r = probe(self.home, XDG_CACHE_HOME="")
        self.assertTrue(same(r["cache"], os.path.join(self.home, ".cache", "vmaxrl", "jax")), r)

    def test_relative_xdg_cache_home_counts_as_unset(self):
        """The XDG Base Directory specification: a relative path in XDG_CACHE_HOME is invalid
        and must be ignored (work order K2, 2026-10-05)."""
        r = probe(self.home, XDG_CACHE_HOME=os.path.join("relative", "cache"))
        self.assertTrue(same(r["cache"], os.path.join(self.home, ".cache", "vmaxrl", "jax")), r)
        self.assertTrue(same(r["exe_after_configure"],
                             os.path.join(self.home, ".cache", "vmaxrl", "jax") + "_executables"),
                        r)

    def test_never_the_shared_tmp_directory(self):
        r = probe(self.home)
        self.assertNotIn("jax_cache_local", r["cache"], r)

    def test_grid_cache_dir_still_wins(self):
        mine = os.path.join(self.tmp, "explicit_grid")
        r = probe(self.home, XDG_CACHE_HOME=os.path.join(self.tmp, "xdg"), GRID_CACHE_DIR=mine)
        self.assertTrue(same(r["cache"], mine), r)
        self.assertTrue(same(r["exe_after_configure"], mine + "_executables"), r)

    def test_jax_compilation_cache_dir_still_wins(self):
        mine = os.path.join(self.tmp, "explicit_jax")
        r = probe(self.home, XDG_CACHE_HOME=os.path.join(self.tmp, "xdg"),
                  JAX_COMPILATION_CACHE_DIR=mine)
        self.assertTrue(same(r["cache"], mine), r)
        self.assertTrue(same(r["exe_before_configure"], mine + "_executables"), r)

    def test_grid_cache_dir_beats_jax_compilation_cache_dir(self):
        a = os.path.join(self.tmp, "grid")
        b = os.path.join(self.tmp, "jaxdir")
        r = probe(self.home, GRID_CACHE_DIR=a, JAX_COMPILATION_CACHE_DIR=b)
        self.assertTrue(same(r["cache"], a), r)


if __name__ == "__main__":
    unittest.main()
