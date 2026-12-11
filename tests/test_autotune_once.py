"""GRID_AUTOTUNE=once (work order AT1, 2026-10-06): tune the GEMM autotuner once, keep its
choices in XLA's per-fusion autotune store, and load them in every later process.

What is checked here is the part that needs no GPU: which flags configure() writes, where the
store lives and how it is keyed (GPU model, driver, jax / jaxlib / CUDA-plugin versions, CUDA
library versions, the other XLA_FLAGS), that the compilation cache and exe_reuse's directory
and keys follow the store's contents (merge ruling item 1), that a contradictory or unknown
setting is refused, that a GPU whose model cannot be read is refused rather than keyed
blindly, and that the status (entries at start and now, and the count of new ones) is counted
and reaches exe_reuse's records.  Whether XLA really writes and
reads the store, and whether the loaded choices give one digest across processes, is
measured on GPU, in work order AT1's record of its GPU runs.

Each case runs configure() in a FRESH interpreter with a stand-in `nvidia-smi` first on PATH,
because configure() writes os.environ.  jax-free, except TestCompiledProgramsFollowStore,
which compiles a small program on CPU and is skipped where jax is not installed.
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

FAKE_SMI = r'''#!%s
import os, sys
a = sys.argv[1:]
with open(os.environ["AT1_FAKE_SMI_LOG"], "a") as f:
    f.write(" ".join(a) + "\n")
idx = a[a.index("-i") + 1] if "-i" in a else "0"
print("%%s, %%s" %% (os.environ.get("AT1_FAKE_GPU", "NVIDIA GeForce RTX 4090") + ("" if idx == "0" else " #" + idx),
                    os.environ.get("AT1_FAKE_DRIVER", "535.261.03")))
'''

PROBE = r'''
import json, os, sys
from vmaxrl import boot, exe_reuse
try:
    decided = boot.configure()
except Exception as e:
    print(json.dumps({"error": "%s: %s" % (type(e).__name__, e)}))
    sys.exit(0)
st = decided["autotune"]
add = int(os.environ.get("AT1_ADD_ENTRIES", "0"))
for i in range(add):
    with open(os.path.join(st["dir"], "added_%d.textproto" % i), "w") as f:
        f.write("x")
again = boot.configure()["autotune"] if os.environ.get("AT1_CONFIGURE_TWICE") else None
print(json.dumps({"flags": os.environ["XLA_FLAGS"], "autotune": st, "again": again,
                  "status": boot.autotune_store_status(),
                  "cache_env": os.environ["JAX_COMPILATION_CACHE_DIR"],
                  "decided_cache": decided["compilation_cache_dir"],
                  "exe_dir": exe_reuse.default_dir(), "key_fact": boot.autotune_key_fact(),
                  "records": exe_reuse.Store(os.environ["AT1_REUSE"]).records()["autotune_store"]}))
'''

_CLEARED = ("GRID_CACHE_DIR", "JAX_COMPILATION_CACHE_DIR", "XDG_CACHE_HOME", "XLA_FLAGS",
            "GRID_CACHE_SEED_FROM", "GRID_AUTOTUNE", "GRID_AUTOTUNE_PIN", "GRID_AUTOTUNE_DIR",
            "GRID_COMMAND_BUFFERS", "CUDA_VISIBLE_DEVICES", "GRID_EXE_REUSE_DIR")


@unittest.skipIf(os.name == "nt", "the stand-in nvidia-smi is a POSIX script")
class TestAutotuneOnce(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vmaxrl_at1_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.bin)
        smi = os.path.join(self.bin, "nvidia-smi")
        with open(smi, "w") as f:
            f.write(FAKE_SMI % sys.executable)
        os.chmod(smi, 0o755)
        self.cache = os.path.join(self.tmp, "cache", "jax")
        self.smi_log = os.path.join(self.tmp, "smi.log")

    def probe(self, path=None, **over):
        env = {k: v for k, v in os.environ.items() if k not in _CLEARED}
        env["PATH"] = path if path is not None else self.bin + os.pathsep + env.get("PATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            [SRC] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env.update(PYTHONDONTWRITEBYTECODE="1", GRID_CACHE_DIR=self.cache, GRID_CACHE_SEED="0",
                   GRID_BOOT_QUIET="1", AT1_FAKE_SMI_LOG=self.smi_log,
                   AT1_REUSE=os.path.join(self.tmp, "reuse"))
        env.update(over)
        p = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True,
                           text=True)
        if p.returncode != 0:
            raise AssertionError("probe failed:\n" + p.stdout + p.stderr)
        self.stdout = p.stdout
        return json.loads([x for x in p.stdout.splitlines() if x.startswith("{")][-1])

    def test_default_is_pinned_and_unchanged(self):
        r = self.probe()
        self.assertEqual(r["autotune"], {"mode": "pin"})
        self.assertIn("--xla_gpu_autotune_level=0", r["flags"].split())
        self.assertIn("--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL",
                      r["flags"].split())
        self.assertNotIn("per_fusion_autotune_cache_dir", r["flags"])
        self.assertFalse(os.path.exists(self.smi_log), "pin mode must not query the GPU")
        self.assertEqual(r["records"], {"mode": "pin"})

    def test_explicit_pin_value_is_the_default(self):
        r = self.probe(GRID_AUTOTUNE="pin")
        self.assertEqual(r["autotune"], {"mode": "pin"})
        self.assertIn("--xla_gpu_autotune_level=0", r["flags"].split())

    def test_once_unpins_and_points_at_a_keyed_store(self):
        r = self.probe(GRID_AUTOTUNE="once")
        st = r["autotune"]
        self.assertNotIn("xla_gpu_autotune_level", r["flags"])
        self.assertIn("--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL",
                      r["flags"].split())
        root = self.cache + "_autotune"
        self.assertEqual(os.path.dirname(st["dir"]), root)
        self.assertEqual(os.path.basename(st["dir"]), st["key"])
        self.assertIn("--xla_gpu_per_fusion_autotune_cache_dir=" + st["dir"], r["flags"].split())
        self.assertTrue(os.path.isdir(st["dir"]))
        self.assertEqual(st["key_facts"]["gpu"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(st["key_facts"]["driver"], "535.261.03")
        for k in ("jax", "jaxlib", "cuda_plugin", "cuda_pjrt", "cuda_libraries", "xla_flags"):
            self.assertIn(k, st["key_facts"])
        with open(os.path.join(st["dir"], "key.json")) as f:
            kj = json.load(f)
        self.assertEqual(kj["key"], st["key"])
        self.assertEqual(kj["gpu"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(st["entries_at_start"], 0)

    def test_same_machine_same_store_other_driver_other_store(self):
        a = self.probe(GRID_AUTOTUNE="once")["autotune"]
        b = self.probe(GRID_AUTOTUNE="once")["autotune"]
        c = self.probe(GRID_AUTOTUNE="once", AT1_FAKE_DRIVER="550.54.15")["autotune"]
        d = self.probe(GRID_AUTOTUNE="once", AT1_FAKE_GPU="NVIDIA H100 80GB HBM3")["autotune"]
        self.assertEqual(a["dir"], b["dir"])
        self.assertEqual(len({a["dir"], c["dir"], d["dir"]}), 3)

    def _fake_dist(self, root, name, version):
        d = os.path.join(root, "%s-%s.dist-info" % (name.replace("-", "_"), version))
        os.makedirs(d)
        with open(os.path.join(d, "METADATA"), "w") as f:
            f.write("Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (name, version))

    def test_cuda_library_versions_are_in_the_key(self):
        # merge ruling item 2: a store tuned under one cuBLAS is not handed to another
        sites = []
        for v in ("12.6.4.1", "12.8.3.14"):
            site = os.path.join(self.tmp, "site_" + v)
            self._fake_dist(site, "nvidia-cublas-cu12", v)
            sites.append(site)
        pp = [SRC + os.pathsep + x for x in sites]
        a = self.probe(GRID_AUTOTUNE="once", PYTHONPATH=pp[0])["autotune"]
        b = self.probe(GRID_AUTOTUNE="once", PYTHONPATH=pp[0])["autotune"]
        c = self.probe(GRID_AUTOTUNE="once", PYTHONPATH=pp[1])["autotune"]
        self.assertEqual(a["key_facts"]["cuda_libraries"]["pip"]["nvidia-cublas-cu12"],
                         "12.6.4.1")
        self.assertEqual(c["key_facts"]["cuda_libraries"]["pip"]["nvidia-cublas-cu12"],
                         "12.8.3.14")
        self.assertEqual(a["dir"], b["dir"])
        self.assertNotEqual(a["dir"], c["dir"])

    def test_system_cuda_library_files_are_in_the_key(self):
        dirs = []
        for v in ("12.6.4.1", "12.8.3.14"):
            d = os.path.join(self.tmp, "lib_" + v)
            os.makedirs(d)
            real = os.path.join(d, "libcublas.so." + v)
            open(real, "w").close()
            os.symlink(real, os.path.join(d, "libcublas.so.12"))
            dirs.append(d)
        a = self.probe(GRID_AUTOTUNE="once", LD_LIBRARY_PATH=dirs[0])["autotune"]
        c = self.probe(GRID_AUTOTUNE="once", LD_LIBRARY_PATH=dirs[1])["autotune"]
        self.assertIn("libcublas.so.12.6.4.1", a["key_facts"]["cuda_libraries"]["system"])
        self.assertNotIn("libcublas.so.12", a["key_facts"]["cuda_libraries"]["system"])
        self.assertNotEqual(a["dir"], c["dir"])

    def test_xla_flags_are_in_the_key_normalised(self):
        base = self.probe(GRID_AUTOTUNE="once")["autotune"]
        one = self.probe(GRID_AUTOTUNE="once",
                         XLA_FLAGS="--xla_gpu_foo=1 --xla_gpu_bar=2")["autotune"]
        same = self.probe(GRID_AUTOTUNE="once",
                          XLA_FLAGS="--xla_gpu_bar=2  --xla_gpu_foo=0 --xla_gpu_foo=1")["autotune"]
        other = self.probe(GRID_AUTOTUNE="once",
                           XLA_FLAGS="--xla_gpu_foo=0 --xla_gpu_bar=2")["autotune"]
        self.assertIn("--xla_gpu_foo=1", one["key_facts"]["xla_flags"])
        self.assertIn("--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL",
                      one["key_facts"]["xla_flags"])
        self.assertEqual(one["dir"], same["dir"])
        self.assertEqual(len({base["dir"], one["dir"], other["dir"]}), 3)
        self.assertFalse(any("per_fusion_autotune_cache_dir" in t
                             for t in one["key_facts"]["xla_flags"]))

    def test_first_visible_card_is_the_one_keyed(self):
        r = self.probe(GRID_AUTOTUNE="once", CUDA_VISIBLE_DEVICES="2,3")
        self.assertEqual(r["autotune"]["key_facts"]["gpu"], "NVIDIA GeForce RTX 4090 #2")
        with open(self.smi_log) as f:
            self.assertIn("-i 2", f.read())

    def test_new_entries_are_reported_as_a_count(self):
        r = self.probe(GRID_AUTOTUNE="once", AT1_ADD_ENTRIES="3", GRID_BOOT_QUIET="")
        s = r["status"]
        self.assertEqual((s["entries_at_start"], s["entries_now"], s["new_entries"]), (0, 3, 3))
        self.assertNotIn("freshly_tuned", s)
        self.assertNotIn("store_empty_at_start", s)
        self.assertEqual(r["records"], s, "exe_reuse records carry the same status")
        self.assertIn("entries 0 -> 3, 3 new (tuned by this process or another one using the "
                      "same store)", self.stdout)
        self.assertNotIn("FRESHLY", self.stdout)

    def test_no_new_entries_reports_no_tuning(self):
        self.probe(GRID_AUTOTUNE="once", AT1_ADD_ENTRIES="3")
        r = self.probe(GRID_AUTOTUNE="once", GRID_BOOT_QUIET="")
        s = r["status"]
        self.assertEqual((s["entries_at_start"], s["entries_now"], s["new_entries"]), (3, 3, 0))
        self.assertIn("entries 3 -> 3, no new entries", self.stdout)
        self.assertNotIn("tuned", self.stdout)
        self.assertNotIn("FRESHLY", self.stdout)

    def test_key_file_and_temporaries_are_not_entries(self):
        st = self.probe(GRID_AUTOTUNE="once")["autotune"]
        for n in (".hidden", "x.tmp"):
            open(os.path.join(st["dir"], n), "w").close()
        self.assertEqual(self.probe(GRID_AUTOTUNE="once")["autotune"]["entries_at_start"], 0)

    def test_once_with_pin_on_is_refused(self):
        r = self.probe(GRID_AUTOTUNE="once", GRID_AUTOTUNE_PIN="1")
        self.assertIn("ValueError", r["error"])
        r = self.probe(GRID_AUTOTUNE="once", GRID_AUTOTUNE_PIN="0")
        self.assertEqual(r["autotune"]["mode"], "once")

    def test_unknown_mode_is_refused(self):
        r = self.probe(GRID_AUTOTUNE="twice")
        self.assertIn("ValueError", r["error"])
        self.assertIn("GRID_AUTOTUNE", r["error"])

    def test_unreadable_gpu_is_refused_not_keyed_blindly(self):
        empty = os.path.join(self.tmp, "empty_bin")
        os.makedirs(empty)
        r = self.probe(path=empty, GRID_AUTOTUNE="once")
        self.assertIn("RuntimeError", r["error"])
        self.assertIn("GRID_AUTOTUNE", r["error"])
        self.assertFalse(os.path.exists(self.cache + "_autotune"))

    def test_operator_store_flag_wins(self):
        mine = os.path.join(self.tmp, "mine")
        os.makedirs(mine)
        r = self.probe(GRID_AUTOTUNE="once",
                       XLA_FLAGS="--xla_gpu_per_fusion_autotune_cache_dir=" + mine)
        self.assertEqual(r["autotune"]["dir"], mine)
        self.assertEqual(r["flags"].count("per_fusion_autotune_cache_dir"), 1)
        self.assertFalse(os.path.exists(os.path.join(mine, "key.json")))

    def test_store_root_override(self):
        root = os.path.join(self.tmp, "store_root")
        st = self.probe(GRID_AUTOTUNE="once", GRID_AUTOTUNE_DIR=root)["autotune"]
        self.assertEqual(os.path.dirname(st["dir"]), root)
        self.assertEqual(st["dir_source"], "GRID_AUTOTUNE_DIR")

    def test_compile_cache_follows_store_contents(self):
        a = self.probe(GRID_AUTOTUNE="once")
        st = a["autotune"]
        self.assertEqual(a["cache_env"], self.cache + "_at-" + st["store_digest"][:16])
        self.assertEqual(a["decided_cache"], a["cache_env"])
        self.assertEqual(st["compile_cache_base"], self.cache)
        self.assertEqual(st["compile_cache_dir"], a["cache_env"])
        self.assertEqual(a["exe_dir"], a["cache_env"] + "_executables")
        self.assertEqual(a["key_fact"], st["store_digest"])
        self.assertEqual(os.path.dirname(st["dir"]), self.cache + "_autotune")
        self.assertEqual(self.probe(GRID_AUTOTUNE="once")["cache_env"], a["cache_env"])
        entry = os.path.join(st["dir"], "fusion_1.textproto")
        with open(entry, "w") as f:
            f.write("choice A")
        b = self.probe(GRID_AUTOTUNE="once")
        with open(entry, "w") as f:
            f.write("choice B")
        c = self.probe(GRID_AUTOTUNE="once")
        self.assertEqual(b["autotune"]["dir"], st["dir"], "same store, other contents")
        self.assertEqual(len({a["cache_env"], b["cache_env"], c["cache_env"]}), 3)
        self.assertEqual(len({a["exe_dir"], b["exe_dir"], c["exe_dir"]}), 3)
        self.assertEqual(len({a["key_fact"], b["key_fact"], c["key_fact"]}), 3)
        with open(entry, "w") as f:
            f.write("choice A")
        self.assertEqual(self.probe(GRID_AUTOTUNE="once")["cache_env"], b["cache_env"])

    def test_pin_mode_keeps_the_cache_dir_and_keys(self):
        r = self.probe()
        self.assertEqual(r["cache_env"], self.cache)
        self.assertEqual(r["decided_cache"], self.cache)
        self.assertEqual(r["exe_dir"], self.cache + "_executables")
        self.assertIsNone(r["key_fact"])
        r = self.probe(GRID_CACHE_DIR="", JAX_COMPILATION_CACHE_DIR=self.cache + "/")
        self.assertEqual(r["cache_env"], self.cache + "/", "pin mode leaves the path as given")

    def test_inherited_digest_suffix_is_not_nested(self):
        a = self.probe(GRID_AUTOTUNE="once")
        b = self.probe(GRID_AUTOTUNE="once", GRID_CACHE_DIR="",
                       JAX_COMPILATION_CACHE_DIR=a["cache_env"])
        self.assertEqual(b["cache_env"], a["cache_env"])
        self.assertEqual(b["autotune"]["compile_cache_base"], self.cache)
        self.assertEqual(b["autotune"]["dir"], a["autotune"]["dir"])

    def test_configure_called_twice_keeps_the_store_state(self):
        r = self.probe(GRID_AUTOTUNE="once", AT1_ADD_ENTRIES="2", AT1_CONFIGURE_TWICE="1",
                       GRID_BOOT_QUIET="")
        self.assertEqual(r["again"], r["autotune"])
        self.assertEqual(r["cache_env"], r["autotune"]["compile_cache_dir"],
                         "the cache directory stays the one chosen at process start")
        self.assertEqual(r["key_fact"], r["autotune"]["store_digest"])
        self.assertEqual(r["again"]["dir_source"], "next to the compilation cache")
        self.assertEqual(r["again"]["entries_at_start"], 0)
        self.assertEqual(r["flags"].count("per_fusion_autotune_cache_dir"), 1)
        self.assertEqual(r["status"]["new_entries"], 2)
        self.assertEqual(self.stdout.count("autotune store at exit"), 1)


JAX_SCRIPT = r'''
import json, os, sys
from vmaxrl import boot
decided = boot.configure()
import jax, jax.numpy as jnp
import numpy as np
from vmaxrl import exe_reuse
s = exe_reuse.Store(sys.argv[1], max_bytes=-1)
f = jax.jit(lambda x, w: jnp.tanh(x @ w).sum(axis=0))
x = jnp.linspace(-1.0, 1.0, 64).reshape(8, 8)
y = s.wrap(f, "f")(x, x)
print(json.dumps({"status": s.records()["programs"][0]["status"],
                  "cache": os.environ["JAX_COMPILATION_CACHE_DIR"],
                  "fact": s._env()[0].get("autotune_store_digest"),
                  "digest": decided["autotune"].get("store_digest"),
                  "store": decided["autotune"].get("dir"),
                  "y": np.asarray(y).tobytes().hex()}))
'''


def _have_jax():
    try:
        import jax  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipIf(os.name == "nt", "the stand-in nvidia-smi is a POSIX script")
@unittest.skipUnless(_have_jax(), "needs jax (CPU is enough)")
class TestCompiledProgramsFollowStore(unittest.TestCase):
    """Merge ruling item 1: with one exe_reuse directory shared by every run, a program stored
    while the autotune store held A is loaded again under A, and is NOT loaded when the same
    store holds B; jax's persistent cache directory differs between A and B as well."""

    setUp = TestAutotuneOnce.setUp

    def run_jax(self):
        env = {k: v for k, v in os.environ.items() if k not in _CLEARED}
        env["PATH"] = self.bin + os.pathsep + env.get("PATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            [SRC] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env.update(PYTHONDONTWRITEBYTECODE="1", GRID_CACHE_DIR=self.cache, GRID_CACHE_SEED="0",
                   GRID_BOOT_QUIET="1", AT1_FAKE_SMI_LOG=self.smi_log, GRID_AUTOTUNE="once",
                   JAX_PLATFORMS="cpu")
        p = subprocess.run([sys.executable, "-c", JAX_SCRIPT, os.path.join(self.tmp, "exe")],
                           env=env, capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError("jax run failed:\n" + p.stdout + p.stderr)
        return json.loads([x for x in p.stdout.splitlines() if x.startswith("{")][-1])

    def test_other_store_contents_compile_again(self):
        a1 = self.run_jax()
        self.assertEqual(a1["status"], "compiled_and_stored")
        self.assertEqual(a1["fact"], a1["digest"])
        a2 = self.run_jax()
        self.assertEqual(a2["status"], "hit")
        entry = os.path.join(a1["store"], "fusion_1.textproto")
        with open(entry, "w") as f:
            f.write("other choice")
        b1 = self.run_jax()
        self.assertEqual(b1["store"], a1["store"])
        self.assertEqual(b1["status"], "compiled_and_stored", "never the program stored under A")
        self.assertNotEqual(b1["cache"], a1["cache"])
        self.assertNotEqual(b1["fact"], a1["fact"])
        os.remove(entry)
        a3 = self.run_jax()
        self.assertEqual(a3["status"], "hit", "back to A loads A's program")
        self.assertEqual(a3["cache"], a1["cache"])
        self.assertEqual(len({a1["y"], a2["y"], b1["y"], a3["y"]}), 1)


if __name__ == "__main__":
    unittest.main()
