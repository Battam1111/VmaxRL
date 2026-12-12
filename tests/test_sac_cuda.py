"""vmaxrl.sac_cuda on a machine without a CUDA GPU: everything that can be checked without running a kernel.

  * import inertness: `import vmaxrl` does not import vmaxrl.sac_cuda, and vmaxrl.sac_cuda imports no jax;
  * probe() / backend_mode() / resolve_mode() and make_algo's cuda_kernels on CPU: "auto" falls back to the
    jax update (the same function, so the same bits as "off"), "on" raises RuntimeError with the reason,
    VMAXRL_SAC_CUDA overrides "auto";
  * build.py's search orders (nvcc, prebuilt directory, cache) with temporary directories and fake files;
  * gg_ops' configuration table against the static checks of sac_gg.cu;
  * the bfloat16 main loop of sac_gg.cu (BfLoader's copies into the bfloat16 tiles, frag_bf's ldmatrix /
    ldmatrix.trans reads, m16n8k16, the epilogue's element map, the float32 column sums) against an emulation
    of ldmatrix and mma.sync written from the PTX ISA tables, for every operand orientation, unaligned K, split
    A, KW 2 and odd n8 counts, with faults it must catch, plus the cvt.rn.bf16x2.f32 operand order;
  * the statements the kernels reproduce, emulated in numpy against jax 0.12.x on CPU: the replay sampling
    (sac_samp.cu) bit for bit against jax.random with jax_threefry_partitionable off, the actor head's clip
    gradient (sac_gg.cu EPI_AHEAD) against jax.grad(jnp.clip), the balanced min gradient, and the bfloat16
    q-head backward (sac_lsr.cu lowp) against the bfloat16 compute mode's own gradient;
  * jax tracing (jax.make_jaxpr / jax.eval_shape / jax.vmap / lax.scan) of every op and of the whole CUDA
    update with the libraries' setup replaced by a no-op, for bfloat16 and float32, freeze_alpha on and off,
    log_std_max 1.5, target_entropy -4.0, with the sampling kernel and without it;
  * the package data of pyproject.toml and the absence of internal names in the package's files.
The kernels themselves are checked on a GPU by the project's acceptance run, kept with its records.
"""
import contextlib
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

PKG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "vmaxrl")
SAC_CUDA_DIR = os.path.join(PKG_DIR, "sac_cuda")
PYPROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")


@contextlib.contextmanager
def env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


# ======================================================================================
class TestImportInert(unittest.TestCase):

    def test_import_vmaxrl_does_not_import_sac_cuda_or_jax(self):
        r = _run("import sys, vmaxrl; print('vmaxrl.sac_cuda' in sys.modules, 'jax' in sys.modules)")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "False False", r.stdout)

    def test_import_sac_cuda_imports_no_jax(self):
        r = _run("import sys, vmaxrl.sac_cuda as s; print('jax' in sys.modules, 'jaxlib' in sys.modules, "
                 "s.backend_mode())")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "False False auto", r.stdout)


# ======================================================================================
class TestModes(unittest.TestCase):

    def test_backend_mode_values(self):
        from vmaxrl import sac_cuda
        for raw, want in (("auto", "auto"), ("", "auto"), ("on", "on"), ("1", "on"), ("ON", "on"),
                          ("off", "off"), ("0", "off"), (" Off ", "off")):
            with env(VMAXRL_SAC_CUDA=raw):
                self.assertEqual(sac_cuda.backend_mode(), want, raw)
        with env(VMAXRL_SAC_CUDA=None):
            self.assertEqual(sac_cuda.backend_mode(), "auto")
        with env(VMAXRL_SAC_CUDA="maybe"):
            with self.assertRaises(ValueError):
                sac_cuda.backend_mode()

    def test_resolve_mode(self):
        from vmaxrl import sac_cuda
        with env(VMAXRL_SAC_CUDA=None):
            self.assertEqual(sac_cuda.resolve_mode("auto")[0], "auto")
            self.assertEqual(sac_cuda.resolve_mode(None)[0], "auto")
            self.assertEqual(sac_cuda.resolve_mode(True)[0], "on")
            self.assertEqual(sac_cuda.resolve_mode("on")[0], "on")
            self.assertEqual(sac_cuda.resolve_mode("1")[0], "on")
            self.assertEqual(sac_cuda.resolve_mode(False)[0], "off")
            self.assertEqual(sac_cuda.resolve_mode("off")[0], "off")
            self.assertEqual(sac_cuda.resolve_mode("0")[0], "off")
            for bad in ("yes", 2, "cuda"):
                with self.assertRaises(ValueError):
                    sac_cuda.resolve_mode(bad)
        with env(VMAXRL_SAC_CUDA="off"):
            m, origin = sac_cuda.resolve_mode("auto")
            self.assertEqual(m, "off")
            self.assertIn("VMAXRL_SAC_CUDA=off", origin)
            self.assertEqual(sac_cuda.resolve_mode("on")[0], "on")   # explicit beats the environment


# ======================================================================================
@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed")
class TestProbeAndFallbackOnCpu(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import jax
        if jax.default_backend() != "cpu":
            raise unittest.SkipTest("the CPU fallback is checked on CPU")

    def test_probe_structure_and_unavailable(self):
        from vmaxrl import sac_cuda
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "nvcc")
            with open(fake, "w") as f:
                f.write("#!/bin/sh\nexit 1\n")
            os.chmod(fake, 0o755)
            for nv in (None, fake):
                with env(VMAXRL_NVCC=nv):
                    p = sac_cuda.probe()
                self.assertEqual(set(p), {"available", "reason", "mode", "arch", "nvcc", "cxx", "ffi_include_ok",
                                          "prebuilt_dir"})
                self.assertFalse(p["available"])
                self.assertEqual(p["mode"], "unavailable")
                self.assertIsNone(p["arch"])
                self.assertIn("cpu", p["reason"])
                if nv:
                    self.assertEqual(p["nvcc"], fake)
        self.assertFalse(sac_cuda.is_available())
        ok, why = sac_cuda.can_accelerate(27, 8, 256)
        self.assertFalse(ok)
        self.assertIn("cpu", why)
        self.assertFalse(sac_cuda.can_accelerate(27, 8, 128)[0])
        self.assertFalse(sac_cuda.can_accelerate(27, 8, 256, hidden=512)[0])

    def _pool(self, algos_sac, obs, act, rows=600, seed=11):
        import jax.numpy as jnp
        r = np.random.default_rng(seed)
        f32 = lambda *s: jnp.asarray(r.standard_normal(s), dtype=jnp.float32)
        return algos_sac.ReplayBuffer(
            obs=f32(rows, obs), action=jnp.asarray(np.tanh(r.standard_normal((rows, act))), jnp.float32),
            reward=f32(rows), next_obs=f32(rows, obs), done=jnp.asarray(r.random(rows) < 0.1, jnp.float32),
            position=jnp.array(rows, jnp.int32), size=jnp.array(rows, jnp.int32))

    def test_auto_falls_back_and_matches_off_bit_for_bit(self):
        import jax
        from vmaxrl import algos_sac
        for cd in ("bfloat16", "float32"):
            with env(VMAXRL_SAC_CUDA=None):
                auto = algos_sac.make_algo("sac", 5, 3, compute_dtype=cd, cuda_kernels="auto")
                off = algos_sac.make_algo("sac", 5, 3, compute_dtype=cd, cuda_kernels="off")
            self.assertFalse(auto["cuda_kernels_active"])
            self.assertFalse(off["cuda_kernels_active"])
            self.assertIn("XLA update", auto["cuda_kernels_reason"])
            self.assertIn("switched off", off["cuda_kernels_reason"])
            self.assertEqual(auto["header"](), off["header"]())
            self.assertFalse(any("CUDA" in h for h in auto["header"]()))
            outs = []
            for core in (auto, off):
                st = core["init_state"](3)._replace(buffer=self._pool(algos_sac, 5, 3))
                outs.append(jax.jit(core["update"])(st))
            la, ta = jax.tree_util.tree_flatten(outs[0])
            lb, tb = jax.tree_util.tree_flatten(outs[1])
            self.assertEqual(ta, tb)
            for x, y in zip(la, lb):
                x, y = np.asarray(x), np.asarray(y)
                self.assertEqual((x.dtype, x.shape, x.tobytes()), (y.dtype, y.shape, y.tobytes()), cd)

    def test_on_raises_with_reason(self):
        from vmaxrl import algos_sac
        for v in ("on", True, "1"):
            with self.assertRaises(RuntimeError) as cm:
                algos_sac.make_algo("sac", 5, 3, cuda_kernels=v)
            msg = str(cm.exception)
            self.assertIn("unavailable", msg)
            self.assertIn("cpu", msg)

    def test_environment_overrides_auto(self):
        from vmaxrl import algos_sac
        with env(VMAXRL_SAC_CUDA="off"):
            core = algos_sac.make_algo("sac", 5, 3)
        self.assertFalse(core["cuda_kernels_active"])
        self.assertIn("VMAXRL_SAC_CUDA=off", core["cuda_kernels_reason"])
        with env(VMAXRL_SAC_CUDA="on"):
            with self.assertRaises(RuntimeError):
                algos_sac.make_algo("sac", 5, 3)
            core = algos_sac.make_algo("sac", 5, 3, cuda_kernels="off")   # explicit off still wins
            self.assertFalse(core["cuda_kernels_active"])
        with env(VMAXRL_SAC_CUDA="garbage"):
            with self.assertRaises(ValueError):
                algos_sac.make_algo("sac", 5, 3)
        with self.assertRaises(ValueError):
            algos_sac.make_algo("sac", 5, 3, cuda_kernels="sometimes")

    def test_adapter_forwards_cuda_kernels(self):
        from vmaxrl import algos
        from vmaxrl.api import STATIC
        self.assertIn("cuda_kernels", algos.SACAdapter._make_algo_keys)
        a = algos.SACAdapter()
        self.assertEqual(a.hp_schema()["cuda_kernels"], STATIC)

        class Spec:
            def __init__(self, shape):
                self.shape = shape
        a.build(Spec((5,)), Spec((3,)), {})
        self.assertFalse(a.spec["cuda_kernels_active"])
        b = algos.SACAdapter()
        b.build(Spec((5,)), Spec((3,)), {"cuda_kernels": "off"})
        self.assertIn("switched off", b.spec["cuda_kernels_reason"])
        c = algos.SACAdapter()
        with self.assertRaises(RuntimeError):
            c.build(Spec((5,)), Spec((3,)), {"cuda_kernels": "on"})


# ======================================================================================
def _fake_exe(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("#!/bin/sh\nexit 0\n")
    os.chmod(path, 0o755)
    return path


class TestBuildSearch(unittest.TestCase):

    def test_find_nvcc_order(self):
        from vmaxrl.sac_cuda import build
        own = os.path.join(os.path.dirname(sys.executable), "nvcc")
        with tempfile.TemporaryDirectory() as d:
            sp = os.path.join(d, "site-packages")
            cu13 = _fake_exe(os.path.join(sp, "nvidia", "cu13", "bin", "nvcc"))
            cunv = _fake_exe(os.path.join(sp, "nvidia", "cuda_nvcc", "bin", "nvcc"))
            onpath = _fake_exe(os.path.join(d, "path", "nvcc"))
            vm = _fake_exe(os.path.join(d, "vm", "nvcc"))
            nv = _fake_exe(os.path.join(d, "nv", "nvcc"))
            noexec = os.path.join(d, "noexec", "nvcc")
            os.makedirs(os.path.dirname(noexec))
            open(noexec, "w").close()
            orig = build._site_dirs
            build._site_dirs = lambda: [sp]
            try:
                with env(VMAXRL_NVCC=vm, NVCC=nv, PATH=os.path.dirname(onpath)):
                    self.assertEqual(build.find_nvcc(), vm)
                    c = build.nvcc_candidates()
                    self.assertEqual(c[:3], [vm, nv, own])
                    self.assertLess(c.index(cu13), c.index(cunv))
                    self.assertLess(c.index(cunv), c.index("/usr/local/cuda/bin/nvcc"))
                    self.assertEqual(c[-1], onpath)
                with env(VMAXRL_NVCC=noexec, NVCC=nv, PATH=os.path.dirname(onpath)):
                    self.assertEqual(build.find_nvcc(), nv)     # a non-executable file is skipped
                if not os.path.exists(own):
                    with env(VMAXRL_NVCC=None, NVCC=None, PATH=os.path.dirname(onpath)):
                        self.assertEqual(build.find_nvcc(), cu13)
                    os.remove(cu13)
                    with env(VMAXRL_NVCC=None, NVCC=None, PATH=os.path.dirname(onpath)):
                        self.assertEqual(build.find_nvcc(), cunv)
                    os.remove(cunv)
                    if not os.path.exists("/usr/local/cuda/bin/nvcc"):
                        with env(VMAXRL_NVCC=None, NVCC=None, PATH=os.path.dirname(onpath)):
                            self.assertEqual(build.find_nvcc(), onpath)
                        with env(VMAXRL_NVCC=None, NVCC=None, PATH=os.path.join(d, "empty")):
                            self.assertIsNone(build.find_nvcc())
            finally:
                build._site_dirs = orig

    def test_find_cxx(self):
        from vmaxrl.sac_cuda import build
        with tempfile.TemporaryDirectory() as d:
            cxx = _fake_exe(os.path.join(d, "my-g++"))
            with env(CXX=cxx):
                self.assertEqual(build.find_cxx(), cxx)
            with env(CXX=None, PATH=d):
                self.assertIsNone(build.find_cxx())
            gpp = _fake_exe(os.path.join(d, "g++"))
            with env(CXX=None, PATH=d):
                self.assertEqual(build.find_cxx(), gpp)

    def test_find_prebuilt_dir_and_cache(self):
        from vmaxrl.sac_cuda import build
        with tempfile.TemporaryDirectory() as d:
            pkg = os.path.join(d, "pkg")
            os.makedirs(os.path.join(pkg, "_prebuilt"))
            envd = os.path.join(d, "env_prebuilt")
            os.makedirs(envd)
            orig = build.HERE
            try:
                build.HERE = os.path.join(d, "nopkg")
                with env(VMAXRL_SAC_CUDA_PREBUILT_DIR=None):
                    self.assertIsNone(build.find_prebuilt_dir())
                build.HERE = pkg
                with env(VMAXRL_SAC_CUDA_PREBUILT_DIR=envd):
                    self.assertEqual(build.find_prebuilt_dir(), envd)
                with env(VMAXRL_SAC_CUDA_PREBUILT_DIR=os.path.join(d, "missing")):
                    self.assertEqual(build.find_prebuilt_dir(), os.path.join(pkg, "_prebuilt"))
                with env(VMAXRL_SAC_CUDA_PREBUILT_DIR=None):
                    self.assertEqual(build.find_prebuilt_dir(), os.path.join(pkg, "_prebuilt"))
            finally:
                build.HERE = orig
            with env(VMAXRL_SAC_CUDA_CACHE_DIR=os.path.join(d, "c")):
                self.assertEqual(build.cache_dir(), os.path.join(d, "c"))
            with env(VMAXRL_SAC_CUDA_CACHE_DIR=None):
                self.assertEqual(build.cache_dir(), os.path.join(os.path.expanduser("~"), ".cache", "vmaxrl",
                                                                 "sac_cuda"))

    def test_lib_names_and_lookup_order(self):
        from vmaxrl.sac_cuda import build, gg_ops
        d1 = gg_ops.defines(5, gg_ops.MASK_BF16)
        n = build.lib_name("sac_gg", d1, "80", api="0.5")
        self.assertRegex(n, r"^sac_gg_sm80_[0-9a-f]{16}\.so$")
        self.assertEqual(n, build.lib_name("sac_gg", d1, "80", api="0.5"))
        self.assertNotEqual(n, build.lib_name("sac_gg", gg_ops.defines(5, gg_ops.MASK_F32), "80", api="0.5"))
        self.assertNotEqual(n, build.lib_name("sac_gg", d1, "86", api="0.5"))
        self.assertNotEqual(n, build.lib_name("sac_gg", d1, "80", api="0.6"))
        with tempfile.TemporaryDirectory() as d:
            pre, cache = os.path.join(d, "pre"), os.path.join(d, "cache")
            os.makedirs(pre)
            os.makedirs(cache)
            name = build.lib_name("sac_opt", (), "80")
            open(os.path.join(cache, name), "w").close()
            with env(VMAXRL_SAC_CUDA_PREBUILT_DIR=pre, VMAXRL_SAC_CUDA_CACHE_DIR=cache):
                self.assertEqual(build.ensure_lib("sac_opt", (), "80")["origin"], "cache")
                open(os.path.join(pre, name), "w").close()
                got = build.ensure_lib("sac_opt", (), "80")
                self.assertEqual((got["origin"], got["so"]), ("prebuilt", os.path.join(pre, name)))
            self.assertFalse(build.prebuilt_has_arch(pre, "80"))   # only one of the four sources
            for s in ("sac_gg", "sac_samp", "sac_lsr"):
                open(os.path.join(pre, "%s_sm80_0123456789abcdef.so" % s), "w").close()
            self.assertTrue(build.prebuilt_has_arch(pre, "80"))
            self.assertFalse(build.prebuilt_has_arch(pre, "90"))

    def test_all_builds(self):
        from vmaxrl.sac_cuda import build, gg_ops
        allb = build.all_builds("all")
        nb, nf = len(gg_ops.site_cfgs(gg_ops.MASK_BF16)), len(gg_ops.site_cfgs(gg_ops.MASK_F32))
        self.assertEqual(len(allb), nb + nf + 3)
        self.assertEqual(len(build.all_builds("bfloat16")), nb + 3)
        self.assertEqual(len(build.all_builds("float32")), nf + 3)
        self.assertTrue(all(os.path.isfile(os.path.join(build.CUDA_DIR, s + ".cu")) for s, _ in allb))


# ======================================================================================
class TestGGConfigs(unittest.TestCase):

    def test_every_row_passes_the_static_checks(self):
        from vmaxrl.sac_cuda import gg_ops as K
        for mask in (K.MASK_F32, K.MASK_BF16):
            sc, sl = K.tables(mask)
            for c in K.site_cfgs(mask):
                self.assertIsNone(K.cfg_ok(K.CFGS[c], mask), (c, K.CFGS[c], mask))
            self.assertEqual(set(sc), set(K.SITES))
            for site in K.SITES:
                self.assertIn(sc[site], K.CFGS)
                alt = K.site_alt(site, mask)
                self.assertEqual(len(alt) % 2, 0)
                for c in alt[1::2]:
                    self.assertIn(c, K.CFGS)
            for L, t in sl.items():
                for site, c in t.items():
                    self.assertIn(site, K.SITES)
                    self.assertIn(c, K.CFGS)
                    # the same k order per output element as the site's row: same KW, and with ACC2 the same
                    # parity split; the qpart sites keep their partial width; the column-sum sites their slice
                    # depth and compensation (cs_slice sums per BK slice)
                    base = K.CFGS[sc[site]]
                    row = K.CFGS[c]
                    f = lambda r, i: r[i] if len(r) > i else 0
                    self.assertEqual(base[5], row[5], (site, L, mask))
                    self.assertEqual(f(base, 9), f(row, 9), (site, L, mask))
                    if site in ("cL1q", "nL1q"):
                        self.assertEqual(K.qwidth(base), K.qwidth(row), (site, L, mask))
                    if site in ("cwg", "awg"):
                        self.assertEqual((base[2], f(base, 10)), (row[2], f(row, 10)), (site, L, mask))
        self.assertIsNotNone(K.cfg_ok((64, 64, 16, 2, 2, 1, 40, 1)))   # ring too large
        self.assertIsNotNone(K.cfg_ok((64, 64, 12, 2, 2, 1, 2, 1)))    # k split
        bf = K.MASK_BF16
        self.assertIsNone(K.cfg_ok((64, 64, 32, 2, 2, 1, 2, 1, 8), bf))
        self.assertIn("k steps of 16", K.cfg_ok((16, 16, 32, 1, 1, 4, 3, 1), bf))      # KS 8
        self.assertIn("PIPE bits", K.cfg_ok((64, 32, 16, 2, 2, 1, 3, 1, 6, 0, 1), bf))  # PERM bits
        self.assertIn("PIPE bits", K.cfg_ok((64, 64, 32, 2, 2, 1, 3, 1, 9), bf))        # the TF32 PLOOP
        self.assertIn("loader", K.cfg_ok((32, 64, 48, 1, 1, 3, 2, 1), bf))              # 96 threads, BN 64
        self.assertIn("smem", K.cfg_ok((128, 128, 64, 2, 4, 1, 2, 1, 8), bf))           # "tn": 2 stages + aux
        self.assertIsNone(K.cfg_ok((128, 128, 32, 2, 4, 1, 4, 1, 8), bf))              # STAGES unused
        for mask in (K.MASK_F32, K.MASK_BF16):
            self.assertTrue(K.one_ntile("ahead", 8, mask))
            self.assertTrue(K.one_ntile("ahead", 16, mask))
        self.assertFalse(K.one_ntile("ahead", 61, K.MASK_F32))

    def test_defines(self):
        from vmaxrl.sac_cuda import gg_ops as K
        d = K.defines(15, K.MASK_BF16)
        self.assertIn("VMAXRL_GG_CARVE=64", d)
        self.assertIn("VMAXRL_GG_QSEG=1", d)
        self.assertIn("VMAXRL_GG_PRECS=4", d)
        self.assertIn("VMAXRL_GG_CARVE=-1", K.defines(2, K.MASK_F32))
        self.assertEqual(K.precs_for("bfloat16"), 4)
        self.assertEqual(K.precs_for("float32"), 3)
        self.assertEqual(K.precs_for(None), 3)
        with open(os.path.join(SAC_CUDA_DIR, "cuda", "sac_gg.cu")) as f:
            src = f.read()
        for name in K.FIELDS:
            self.assertIn("VMAXRL_GG_%s" % name, src)
        self.assertIn("VMAXRL_GG_PRECS", src)
        self.assertIn('.Attr<float>("lsmax")', src)
        self.assertRegex(src, r"constexpr int MAXG = 4, NX = 6, NF = %d;" % K.NF)


# ======================================================================================
# bfloat16 helpers and an emulation of the tensor-core instructions, from the PTX ISA tables
def bf16_bits(x):
    """float32 -> bfloat16 bits, round to nearest even (NaN kept as a quiet NaN)."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    nan = np.isnan(np.asarray(x, np.float32))
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    r = np.where(nan, (u >> 16) | 0x40, r)
    return r.astype(np.uint32)


def bf16(x):
    return (bf16_bits(x) << 16).astype(np.uint32).view(np.float32)


def _halves(r):
    """(lower half, upper half) of a 32-bit register of two bfloat16 values, as float32."""
    r = int(r)
    return (np.array([(r & 0xFFFF) << 16], np.uint32).view(np.float32)[0],
            np.array([(r >> 16) << 16], np.uint32).view(np.float32)[0])


def _reg(lo_bits, hi_bits):
    return (int(hi_bits) << 16) | int(lo_bits)


def ldmatrix(stage, addrs, num, trans):
    """ldmatrix.sync.aligned.m8n8.x{num}[.trans].shared.b16 over one warp, from the PTX ISA text: lanes 8i .. 8i + 7
    give the byte addresses of rows 0..7 of matrix i (16 bytes each, 16-byte aligned); lane l receives in register i
    the elements (row l / 4, columns 2 (l % 4), 2 (l % 4) + 1) of matrix i, or with .trans (rows 2 (l % 4),
    2 (l % 4) + 1, column l / 4); the first of the two in the lower half.  stage: uint16 array (the shared bytes as
    bfloat16 bit patterns).  Returns regs[lane][i]."""
    mats = []
    for i in range(num):
        rows = []
        for r in range(8):
            ad = addrs[8 * i + r]
            assert ad % 16 == 0, "ldmatrix row address not 16-byte aligned: %d" % ad
            rows.append(stage[ad // 2: ad // 2 + 8])
        mats.append(np.array(rows, np.uint32))
    out = []
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        out.append([_reg(m[2 * t, g], m[2 * t + 1, g]) if trans else _reg(m[g, 2 * t], m[g, 2 * t + 1]) for m in mats])
    return out


def mma_bf16(c, a_regs, b_regs):
    """mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 over one warp.  a_regs[lane] (4 registers), b_regs[lane]
    (2), c[lane][4] float64 accumulators (updated).  Element maps of the PTX ISA (g = lane >> 2, t = lane & 3; the
    element with the smaller index in the lower half of its register):
      A: a_i, i = 0..7: row g for i in {0, 1, 4, 5}, else g + 8; column 2t + (i & 1) + 8 (i >= 4)
      B: b_i, i = 0..3: row 2t + (i & 1) + 8 (i >= 2); column g
      C: c_i: row g (i < 2) or g + 8; column 2t + (i & 1)."""
    A = np.full((16, 16), np.nan)
    B = np.full((16, 8), np.nan)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        ae = []
        for r in a_regs[lane]:
            lo, hi = _halves(r)
            ae += [lo, hi]
        for i, v in enumerate(ae):
            row = g if i in (0, 1, 4, 5) else g + 8
            col = 2 * t + (i & 1) + (8 if i >= 4 else 0)
            assert np.isnan(A[row, col])
            A[row, col] = v
        be = []
        for r in b_regs[lane]:
            lo, hi = _halves(r)
            be += [lo, hi]
        for i, v in enumerate(be):
            B[2 * t + (i & 1) + (8 if i >= 2 else 0), g] = v
    assert not np.isnan(A).any() and not np.isnan(B).any()
    D = A @ B
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for i in range(4):
            c[lane][i] += D[g if i < 2 else g + 8, 2 * t + (i & 1)]


class Bf16Block:
    """One block of sac_gg.cu's PREC 2 main loop (mainloop_bf), emulated: BfLoader's copies of each slice from
    the global float32 operands into the bfloat16 stage (TileBf16; out-of-range elements 0), frag_bf's ldmatrix
    reads of every warp's fragments, the m16n8k16 MMAs, the in-block split-K sum and the epilogue's element map
    (row_off / col_off without PERM bits); the column sums of natural B by cs_slice over the float32 slice.
    The addresses and offsets are the source's formulas (test_source_uses_the_emulated_formulas pins them).
    bad: a deliberate fault ("swap12": matrices 1 and 2 of every x4 read exchanged, "trans": the .trans flag of
    every read flipped) for the instrument check."""

    def __init__(self, row, A_T, B_T):
        self.BM, self.BN, self.BK, self.WM, self.WN, self.KW = row[:6]
        self.CS2 = row[10] if len(row) > 10 else 0
        self.A_T, self.B_T = A_T, B_T
        self.NTHR = 32 * self.WM * self.WN * self.KW
        self.WTM, self.WTN = self.BM // self.WM, self.BN // self.WN
        self.MT, self.NT8, self.KS = self.WTM // 16, self.WTN // 8, self.BK // self.KW
        self.A_ROWS, self.A_COLS = (self.BK, self.BM + 8) if A_T else (self.BM, self.BK + 8)
        self.B_ROWS, self.B_COLS = (self.BN, self.BK + 8) if B_T else (self.BK, self.BN + 8)
        self.A_HALVES = self.A_ROWS * self.A_COLS
        self.STAGE = self.A_HALVES + self.B_ROWS * self.B_COLS

    def copies(self, rows, cols, W):
        """BfOp: (tid, r, c0) of every copy of a rows x cols tile with W-element copies."""
        CA = cols // W
        RPI = self.NTHR // CA
        assert self.NTHR % CA == 0
        n = (rows + RPI - 1) // RPI
        out = []
        for tid in range(self.NTHR):
            r0, c0 = tid // CA, (tid % CA) * W
            for it in range(n):
                if not (rows % RPI == 0 or r0 + it * RPI < rows):
                    break
                out.append((tid, r0 + it * RPI, c0))
        return out

    def stage(self, opA, opB, m0, n0, k0, K, M, N, WA, WB, split=None):
        """The bfloat16 stage of the slice at k0 (uint16 bits) and the float32 natural-B slice (aux).
        opA(m, k), opB(k, n): global float32 elements; split = (A2 reader, asp): A's split column (k on "nn",
        m on "tn") from A2."""
        st = np.zeros(self.STAGE, np.uint16)
        aux = np.zeros((self.BK, self.BN + 8), np.float32)
        krem = K - k0
        seen = set()
        for tid, r, c0 in self.copies(self.A_ROWS, self.BM if self.A_T else self.BK, WA):
            for e in range(WA):
                if self.A_T:     # rows k, columns m; in range: column m0 + c0 < M (W 4: M % 4 == 0) and row < krem
                    ok = m0 + c0 < M and r < krem
                    m, k = m0 + c0 + e, k0 + r
                else:            # rows m, columns k; in range: row < M - m0 and column c0 < krem (W 4: K % 4 == 0)
                    ok = r < M - m0 and c0 < krem
                    m, k = m0 + r, k0 + c0 + e
                v = 0.0
                if ok:
                    if split is not None and (k if not self.A_T else m) >= split[1]:
                        v = split[0](m, k)
                    else:
                        v = opA(m, k)
                key = ("a", r, c0 + e)
                assert key not in seen
                seen.add(key)
                st[r * self.A_COLS + c0 + e] = bf16_bits(np.float32(v))
        for tid, r, c0 in self.copies(self.B_ROWS, self.BK if self.B_T else self.BN, WB):
            for e in range(WB):
                if self.B_T:     # rows n, columns k
                    ok = r < N - n0 and c0 < krem
                    k, n = k0 + c0 + e, n0 + r
                else:            # rows k, columns n
                    ok = n0 + c0 < N and r < krem
                    k, n = k0 + r, n0 + c0 + e
                v = np.float32(opB(k, n)) if ok else np.float32(0)
                key = ("b", r, c0 + e)
                assert key not in seen
                seen.add(key)
                st[self.A_HALVES + r * self.B_COLS + c0 + e] = bf16_bits(v)
                if not self.B_T:
                    aux[r, c0 + e] = v
        # every element of both tiles (the padding excluded) written exactly once
        assert len(seen) == self.A_ROWS * (self.BM if self.A_T else self.BK) + self.B_ROWS * (self.BK if self.B_T else self.BN)
        return st, aux

    def frags(self, st, kk, wm, wn, bad=None):
        """frag_bf: af[lane][i] (4 registers), bf[lane][j] (2) of one warp's k16 step at slice offset kk."""
        A_COLS, B_COLS, sB = self.A_COLS, self.B_COLS, 2 * self.A_HALVES
        flip = bad == "trans"
        order = [0, 2, 1, 3] if bad == "swap12" else [0, 1, 2, 3]
        af = [[None] * self.MT for _ in range(32)]
        bf = [[None] * self.NT8 for _ in range(32)]
        for i in range(self.MT):
            mr = wm * self.WTM + i * 16
            ad = []
            for lane in range(32):
                lq, lr = lane >> 3, lane & 7
                if not self.A_T:
                    ad.append(2 * ((mr + lr + (lq & 1) * 8) * A_COLS + kk + (lq >> 1) * 8))
                else:
                    ad.append(2 * ((kk + (lq >> 1) * 8 + lr) * A_COLS + mr + (lq & 1) * 8))
            regs = ldmatrix(st, ad, 4, self.A_T != flip)
            for lane in range(32):
                af[lane][i] = [regs[lane][q] for q in order]
        for j in range(0, self.NT8 - 1, 2):
            nc = wn * self.WTN + j * 8
            ad = []
            for lane in range(32):
                lq, lr = lane >> 3, lane & 7
                if self.B_T:
                    ad.append(sB + 2 * ((nc + (lq >> 1) * 8 + lr) * B_COLS + kk + (lq & 1) * 8))
                else:
                    ad.append(sB + 2 * ((kk + (lq & 1) * 8 + lr) * B_COLS + nc + (lq >> 1) * 8))
            regs = ldmatrix(st, ad, 4, (not self.B_T) != flip)
            for lane in range(32):
                r = [regs[lane][q] for q in order]
                bf[lane][j], bf[lane][j + 1] = [r[0], r[1]], [r[2], r[3]]
        if self.NT8 % 2:
            nc = wn * self.WTN + (self.NT8 - 1) * 8
            ad = []
            for lane in range(32):
                h, lr = (lane >> 3) & 1, lane & 7
                if self.B_T:
                    ad.append(sB + 2 * ((nc + lr) * B_COLS + kk + h * 8))
                else:
                    ad.append(sB + 2 * ((kk + h * 8 + lr) * B_COLS + nc))
            regs = ldmatrix(st, ad, 2, (not self.B_T) != flip)
            for lane in range(32):
                bf[lane][self.NT8 - 1] = regs[lane]
        return af, bf

    def gemm(self, opA, opB, M, N, K, WA, WB, split=None, cs=False, bad=None):
        """Every block of the grid: C [M, N] and the column sums (the m-tile-0 blocks', as docs)."""
        C = np.full((M, N), np.nan)
        sums = [None] * N
        for m0 in range(0, M, self.BM):
            for n0 in range(0, N, self.BN):
                t, cl = self.run(opA, opB, M, N, K, WA, WB, m0, n0, split, cs and m0 == 0, bad)
                mm, nn = min(self.BM, M - m0), min(self.BN, N - n0)
                C[m0:m0 + mm, n0:n0 + nn] = t[:mm, :nn]
                if cs and m0 == 0:
                    sums[n0:n0 + nn] = cl[:nn]
        assert not np.isnan(C).any()
        return C, sums

    def run(self, opA, opB, M, N, K, WA, WB, m0=0, n0=0, split=None, cs=False, bad=None):
        """One block's output tile [BM, BN] (float64; rows / columns past M, N included) and its column sums."""
        acc = {}
        csum = [(np.float32(0), np.float32(0)) for _ in range(self.BN)]
        for k0 in range(0, K, self.BK):
            st, aux = self.stage(opA, opB, m0, n0, k0, K, M, N, WA, WB, split)
            if cs:
                csum = [cs_slice(aux[:, c], csum[c][0], csum[c][1], self.CS2) for c in range(self.BN)]
            for kw in range(self.KW):
                for wm in range(self.WM):
                    for wn in range(self.WN):
                        a = acc.setdefault((kw, wm, wn), [[[[0.0] * 4 for _ in range(self.NT8)] for _ in range(self.MT)] for _ in range(32)])
                        for s in range(self.KS // 16):
                            af, bf = self.frags(st, kw * self.KS + 16 * s, wm, wn, bad)
                            for i in range(self.MT):
                                for j in range(self.NT8):
                                    cl = [a[lane][i][j] for lane in range(32)]
                                    mma_bf16(cl, [af[lane][i] for lane in range(32)], [bf[lane][j] for lane in range(32)])
        out = np.full((self.BM, self.BN), np.nan)
        for wm in range(self.WM):
            for wn in range(self.WN):
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    for i in range(self.MT):
                        for j in range(self.NT8):
                            for q in range(4):
                                r = wm * self.WTM + i * 16 + g + 8 * (q >> 1)
                                c = wn * self.WTN + j * 8 + 2 * t + (q & 1)
                                assert np.isnan(out[r, c])
                                out[r, c] = sum(acc[(kw, wm, wn)][lane][i][j][q] for kw in range(self.KW))
        assert not np.isnan(out).any()
        return out, [s + c if np.isfinite(s) else s for s, c in csum]


def cs_slice(col, s, c, cs2):
    """sac_gg.cu cs_slice on one float32 column of a BK slice: eight interleaved partials, a pairwise tree, a
    Neumaier add of the slice total into (s, c); with CS2 every add as TwoSum, the errors into c."""
    f = np.float32
    col = col.astype(np.float32)
    BK = col.size

    def two_sum(a, b):
        t = f(a + b)
        bb = f(t - a)
        return t, f(f(a - f(t - bb)) + f(b - bb))

    q = [col[j] for j in range(8)]
    if cs2:
        e = f(0)
        for kk in range(8, BK):
            q[kk & 7], r = two_sum(q[kk & 7], col[kk])
            e = f(e + r)
        w = 1
        while w < 8:
            for j in range(0, 8, 2 * w):
                q[j], r = two_sum(q[j], q[j + w])
                e = f(e + r)
            w *= 2
        t, r = two_sum(s, q[0])
        return t, f(c + f(e + r))
    for kk in range(8, BK):
        q[kk & 7] = f(q[kk & 7] + col[kk])
    x = f(f(f(q[0] + q[1]) + f(q[2] + q[3])) + f(f(q[4] + q[5]) + f(q[6] + q[7])))
    t = f(s + x)
    c = f(c + (f(f(s - t) + x) if abs(s) >= abs(x) else f(f(x - t) + s)))
    return t, c


class TestBf16Path(unittest.TestCase):
    """sac_gg.cu's PREC 2 main loop (BfLoader, TileBf16, frag_bf with ldmatrix / ldmatrix.trans, m16n8k16, the
    epilogue map) emulated from the PTX ISA tables, against bf16(A) @ bf16(B)."""

    # (tile row, A_T, B_T, M, N, K, split column or None): every operand orientation, aligned and unaligned K
    # (27, 35, 8, 61, 151, 256), partial tiles, the split A of "nn" (k) and "tn" (m, one group), KW 2, an odd n8
    # tile count (x2 reads)
    CASES = (
        ((32, 32, 32, 2, 2, 1, 2, 4, 8), False, False, 40, 20, 27, None),     # nn, unaligned K
        ((32, 32, 32, 2, 2, 1, 2, 4, 8), False, False, 32, 32, 35, 27),       # nn, split A at k 27 (cL0)
        ((32, 32, 32, 2, 2, 1, 2, 4, 8), False, False, 24, 32, 256, None),    # nn, K 256 (aligned: 16-byte copies)
        ((32, 16, 32, 2, 1, 1, 2, 1), False, True, 32, 8, 61, None),          # nt, N 8, K 61
        ((16, 16, 32, 1, 1, 2, 2, 1), False, True, 16, 16, 8, None),          # nt, KW 2 (ahead), K 8
        ((32, 32, 32, 2, 2, 1, 2, 4, 8), False, True, 32, 28, 151, None),     # nt, K 151
        ((32, 32, 32, 2, 2, 1, 2, 1, 8, 0, 1), True, False, 35, 32, 64, 27),  # tn, split A at m 27 (cwg, 1 group)
        ((32, 32, 32, 2, 2, 1, 2, 1, 8, 0, 1), True, False, 27, 20, 61, None),  # tn, M 27, N 20
        ((32, 16, 32, 2, 2, 1, 2, 1), True, False, 32, 16, 32, None),         # tn, odd n8 count (x2.trans)
        ((32, 16, 32, 2, 2, 1, 2, 1), False, True, 32, 16, 32, None),         # nt, odd n8 count (x2)
        ((32, 32, 32, 2, 2, 1, 2, 1), True, True, 32, 32, 35, None),          # A_T x B_T (the fourth combination)
    )

    def _operands(self, case, seed=0):
        row, A_T, B_T, M, N, K, sp = case
        rng = np.random.default_rng(seed + M + N + K)
        A = rng.standard_normal((M, K)).astype(np.float32)
        Bm = rng.standard_normal((K, N)).astype(np.float32)
        # global storage and the 16-byte-copy choice of run_raw (v4): leading dimension and the copied extent
        # a multiple of 4, and no split
        WA = 4 if (sp is None and (M if A_T else K) % 4 == 0) else 1
        WB = 4 if ((K if B_T else N) % 4 == 0) else 1
        if A_T:
            if sp is None:
                opA = lambda m, k: A[m, k]
                split = None
            else:
                g1, g2 = A[:sp].T.copy(), A[sp:].T.copy()         # [K, sp], [K, M - sp]: A given as [K, M] in two parts
                opA = lambda m, k: g1[k, m]
                split = (lambda m, k: g2[k, m - sp], sp)
        else:
            if sp is None:
                opA = lambda m, k: A[m, k]
                split = None
            else:
                g1, g2 = A[:, :sp].copy(), A[:, sp:].copy()        # [M, sp] and [M, K - sp]
                opA = lambda m, k: g1[m, k]
                split = (lambda m, k: g2[m, k - sp], sp)
        opB = lambda k, n: Bm[k, n]
        return A, Bm, opA, opB, WA, WB, split

    def _run(self, case, bad=None, cs=False):
        row, A_T, B_T, M, N, K, sp = case
        A, Bm, opA, opB, WA, WB, split = self._operands(case)
        blk = Bf16Block(row, A_T, B_T)
        got, csum = blk.gemm(opA, opB, M, N, K, WA, WB, split=split, cs=cs, bad=bad)
        want = bf16(A).astype(np.float64) @ bf16(Bm).astype(np.float64)
        err = np.abs(got - want).max()
        return err, got, csum, Bm

    def test_ldmatrix_emulation_reads_the_ptx_tables(self):
        """The instrument first: four 8x8 matrices of distinct values; every lane's register i holds (row l/4,
        columns 2(l%4), +1) of matrix i, or with .trans (rows 2(l%4), +1, column l/4)."""
        st = np.arange(4 * 64, dtype=np.uint16)        # matrix i, row r, column c at 64 i + 8 r + c
        addrs = [2 * (64 * (l >> 3) + 8 * (l & 7)) for l in range(32)]
        for trans in (False, True):
            regs = ldmatrix(st, addrs, 4, trans)
            for lane in range(32):
                g, t = lane >> 2, lane & 3
                for i in range(4):
                    lo, hi = regs[lane][i] & 0xFFFF, regs[lane][i] >> 16
                    if trans:
                        self.assertEqual((lo, hi), (64 * i + 8 * 2 * t + g, 64 * i + 8 * (2 * t + 1) + g))
                    else:
                        self.assertEqual((lo, hi), (64 * i + 8 * g + 2 * t, 64 * i + 8 * g + 2 * t + 1))
        with self.assertRaises(AssertionError):
            ldmatrix(st, [a + 2 for a in addrs], 4, False)     # misaligned row address

    def test_block_tiles_match_the_reference(self):
        for case in self.CASES:
            err, _, _, _ = self._run(case)
            self.assertLess(err, 1e-9, case)

    def test_the_emulation_sees_swapped_matrices_and_a_flipped_trans(self):
        """A fault in the fragment reads must fail the check: matrices 1 and 2 of the x4 reads exchanged, or the
        .trans flag flipped, for every operand orientation."""
        for case in (self.CASES[0], self.CASES[3], self.CASES[7], self.CASES[10]):
            for bad in ("swap12", "trans"):
                err, _, _, _ = self._run(case, bad=bad)
                self.assertGreater(err, 1e-2, (case, bad))

    def test_column_sums_read_the_float32_slice(self):
        """docs ("tn", blockIdx.y 0): the bias gradients are cs_slice over the float32 natural-B slice, not over
        its bfloat16 copy, with and without CS2."""
        for case in (self.CASES[6], self.CASES[7]):
            for cs2 in (0, 1):
                row = tuple(case[0][:10]) + (cs2,)
                c2 = (row,) + case[1:]
                _, _, csum, Bm = self._run(c2, cs=True)
                N = case[4]
                exact = Bm.astype(np.float64).sum(0)
                got = np.array(csum[:N], np.float64)
                self.assertLess(np.abs(got - exact).max(), 1e-5 * np.abs(Bm).sum(0).max(), (case, cs2))
                rounded = bf16(Bm).astype(np.float64).sum(0)
                self.assertGreater(np.abs(got - rounded).max(), 1e-4, (case, cs2))

    def test_loader_covers_every_tile_element_once(self):
        """BfOp's copies of every bfloat16 table row: each element of each operand tile written by exactly one
        copy (the assertion inside Bf16Block.stage), for both copy widths and every operand orientation."""
        from vmaxrl.sac_cuda import gg_ops as K
        for c in K.site_cfgs(K.MASK_BF16):
            row = K.CFGS[c]
            for A_T, B_T in ((False, False), (False, True), (True, False)):
                blk = Bf16Block(row, A_T, B_T)
                for W in (1, 4):
                    for rows, cols in ((blk.A_ROWS, blk.BM if A_T else blk.BK), (blk.B_ROWS, blk.BK if B_T else blk.BN)):
                        cp = blk.copies(rows, cols, W)
                        cells = [(r, c0 + e) for _, r, c0 in cp for e in range(W)]
                        self.assertEqual(len(cells), len(set(cells)), (c, A_T, B_T, W))
                        self.assertEqual(set(cells), {(r, x) for r in range(rows) for x in range(cols)}, (c, A_T, B_T, W))

    def test_bf16_rounding_is_round_to_nearest_even(self):
        import jax.numpy as jnp
        x = np.concatenate([np.random.default_rng(0).standard_normal(4096).astype(np.float32),
                            np.array([1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, -1.0 - 2 ** -8, 0.0, -0.0, 3e38,
                                      1e-40, np.inf, -np.inf], np.float32)])
        want = np.asarray(jnp.asarray(x).astype(jnp.bfloat16).astype(jnp.float32))
        np.testing.assert_array_equal(bf16(x).view(np.uint32), want.view(np.uint32))

    def test_source_uses_the_emulated_formulas(self):
        """The emulation above reads the source's own expressions; pin them, and the operand order of
        cvt.rn.bf16x2.f32 (hi as %1, the upper half; lo as %2, the lower half)."""
        with open(os.path.join(SAC_CUDA_DIR, "cuda", "sac_mma.cuh")) as f:
            mma = f.read()
        m = re.search(r"uint32_t f2bf16x2\(float lo, float hi\) \{\s*uint32_t r;\s*"
                      r'asm\("cvt\.rn\.bf16x2\.f32 %0, %1, %2;" : "=r"\(r\) : "f"\(hi\), "f"\(lo\)\);', mma)
        self.assertIsNotNone(m, "f2bf16x2 must pass hi as %1 (upper half) and lo as %2 (lower half)")
        for want in ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
                     "ldmatrix.sync.aligned.m8n8.x4.shared.b16", "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
                     "ldmatrix.sync.aligned.m8n8.x2.shared.b16", "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16",
                     "static constexpr int A_COLS = A_T ? BM + 8 : BK + 8;",
                     "static constexpr int B_COLS = B_T ? BK + 8 : BN + 8;",
                     "uint16_t f2bf16(float x) { return (uint16_t)(f2bf16x2(x, 0.f) & 0xffffu); }"):
            self.assertIn(want, mma)
        self.assertNotIn("m16n8k8.row.col.f32.bf16", mma)
        with open(os.path.join(SAC_CUDA_DIR, "cuda", "sac_gg.cu")) as f:
            gg = f.read()
        body = gg[gg.index("__device__ __forceinline__ void frag_bf("):gg.index("// The MMAs of one slice")]
        for want in ("vs::ldsm_x4_b16(f.a[i], sA + 2u * ((mr + lr + (lq & 1) * 8) * H::A_COLS + kk + (lq >> 1) * 8));",
                     "vs::ldsm_x4_trans(f.a[i], sA + 2u * ((kk + (lq >> 1) * 8 + lr) * H::A_COLS + mr + (lq & 1) * 8));",
                     "vs::ldsm_x4_b16(r, sB + 2u * ((nc + (lq >> 1) * 8 + lr) * H::B_COLS + kk + (lq & 1) * 8));",
                     "vs::ldsm_x4_trans(r, sB + 2u * ((kk + (lq & 1) * 8 + lr) * H::B_COLS + nc + (lq >> 1) * 8));",
                     "f.b[j][0] = r[0]; f.b[j][1] = r[1]; f.b[j + 1][0] = r[2]; f.b[j + 1][1] = r[3];",
                     "vs::ldsm_x2_b16(r, sB + 2u * ((nc + lr) * H::B_COLS + kk + h * 8));",
                     "vs::ldsm_x2_trans(r, sB + 2u * ((kk + h * 8 + lr) * H::B_COLS + nc));"):
            self.assertIn(want, body)
        op = gg[gg.index("struct BfOp {"):gg.index("struct BfLoader {")]
        for want in ("CA = COLS / W, RPI = NTHR / CA", "r0 = tid / CA; c0 = (tid % CA) * W;",
                     "if constexpr (KCOL) return r < lim && c0 < krem;", "else return lim && r < krem;",
                     "lim = MN - mn0;", "lim = mn0 + c0 < MN;", "uint16_t* h0 = h + r0 * HC + c0;",
                     "ROWS % RPI == 0 || r0 + it * RPI < ROWS"):
            self.assertIn(want, op)
        ld = gg[gg.index("struct BfLoader {"):gg.index("// Compensated dot")]
        for want in ("const bool hi = m >= d.asp;", "const bool lo = k < asp;",
                     "a.p = lo ? As + (size_t)mrow * lda + k : A2s + (size_t)mrow * lda2 + (k - asp);"):
            self.assertIn(want, ld)
        # the epilogue's plain map (no PERM bits with PREC 2) is the one Bf16Block.run reads acc with
        self.assertIn("return i * 16 + g + 8 * h;", gg)
        self.assertIn("return j * 8 + g;", gg)
        self.assertIn("static_assert((PRECS & 4) == 0 || (KS % 16 == 0 && !PERM_A && !PERM_B && !PLOOP)", gg)

    def test_one_group_tn_split_takes_the_split_kernel(self):
        """run_raw routes a "tn" call with a split group to the SA 2 kernel also when it is the only group
        (nsp == G == 1), and SA 1 only for "nn"; the emulated one-group "tn" split block is CASES[6]."""
        with open(os.path.join(SAC_CUDA_DIR, "cuda", "sac_gg.cu")) as f:
            gg = f.read()
        self.assertIn("sa = (layout == 0 && nsp == G) ? 1 : 2;", gg)
        self.assertIn("if (sa == 2 && layout == 2 && epi == EPI_STORE) return launch<true, false, PREC, EPI_STORE, 4, 2>", gg)
        for G, layout, want in ((1, 2, 2), (4, 2, 2), (4, 0, 1), (1, 0, 1)):
            nsp = G if layout == 0 else min(G, 2)
            self.assertEqual(1 if (layout == 0 and nsp == G) else 2, want)
        err, _, _, _ = self._run(self.CASES[6])
        self.assertLess(err, 1e-9)


# ======================================================================================
def _tf(k0, k1, x0, x1):
    """threefry2x32, 20 rounds (sac_samp.cu tf), numpy uint32."""
    k0, k1 = np.uint32(k0), np.uint32(k1)
    x0, x1 = np.asarray(x0, np.uint32).copy(), np.asarray(x1, np.uint32).copy()
    k2 = np.uint32(k0 ^ k1 ^ np.uint32(0x1BD11BDA))
    ks = (k0, k1, k2)
    rot = ((13, 15, 26, 6), (17, 29, 16, 24))
    with np.errstate(over="ignore"):
        x0 = x0 + k0
        x1 = x1 + k1
        for blk in range(5):
            for r in rot[blk % 2]:
                x0 = x0 + x1
                x1 = (x1 << np.uint32(r)) | (x1 >> np.uint32(32 - r))
                x1 = x1 ^ x0
            x0 = x0 + ks[(blk + 1) % 3]
            x1 = x1 + ks[(blk + 2) % 3] + np.uint32(blk + 1)
    return x0, x1


def _bits(key, n):
    h = (n + 1) // 2
    p = np.arange(h, dtype=np.uint32)
    x1 = np.where(p + h < n, p + h, 0).astype(np.uint32)
    o0, o1 = _tf(key[0], key[1], p, x1)
    out = np.empty(2 * h, np.uint32)
    out[:h], out[h:] = o0, o1
    return out[:n]


def samp_emulate(rng, size, B, A):
    """The statements of sac_samp.cu (both launches) for one lane: rng', idx, u1, u2."""
    o0, o1 = _tf(rng[0], rng[1], np.arange(4, dtype=np.uint32), np.arange(4, 8, dtype=np.uint32))
    rng2 = np.array([o0[0], o0[1]], np.uint32)
    ks, kt, ka = (o0[2], o0[3]), (o1[0], o1[1]), (o1[2], o1[3])
    q0, q1 = _tf(ks[0], ks[1], np.arange(2, dtype=np.uint32), np.arange(2, 4, dtype=np.uint32))
    k1, k2 = (q0[0], q0[1]), (q1[0], q1[1])
    hi, lo = _bits(k1, B), _bits(k2, B)
    span = np.uint32(1 if size <= 0 else size)
    with np.errstate(over="ignore"):
        m = np.uint32(np.uint32(65536) % span)
        m = np.uint32((m * m) % span)
        idx = (((hi % span) * m + lo % span) % span).astype(np.int32)

    def unif(b):
        f = ((b >> np.uint32(9)) | np.uint32(0x3F800000)).view(np.float32) - np.float32(1.0)
        lo_u = np.float32(-0.99999994)
        return np.maximum(lo_u, f * np.float32(2.0) + lo_u).astype(np.float32)
    return rng2, idx, unif(_bits(kt, B * A)).reshape(B, A), unif(_bits(ka, B * A)).reshape(B, A)


@contextlib.contextmanager
def partitionable(v):
    import jax
    old = jax.config.jax_threefry_partitionable
    jax.config.update("jax_threefry_partitionable", v)
    try:
        yield
    finally:
        jax.config.update("jax_threefry_partitionable", old)


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed")
class TestKernelStatementsAgainstJax(unittest.TestCase):

    def test_sampling_reproduces_jax_random(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import algos_sac
        from vmaxrl.sac_cuda import samp_ops as SM
        N, O, A = 3000, 4, 3
        r = np.random.default_rng(1)
        with partitionable(False):
            self.assertTrue(SM.supported()[0])
            for seed, size, B in ((0, 3000, 256), (7, 1, 256), (123, 2999, 255), (5, 70000 % 3000, 9)):
                buf = algos_sac.ReplayBuffer(
                    obs=jnp.asarray(r.standard_normal((N, O)), jnp.float32),
                    action=jnp.asarray(r.standard_normal((N, A)), jnp.float32),
                    reward=jnp.asarray(r.standard_normal(N), jnp.float32),
                    next_obs=jnp.asarray(r.standard_normal((N, O)), jnp.float32),
                    done=jnp.asarray(r.random(N) < .1, jnp.float32),
                    position=jnp.array(0, jnp.int32), size=jnp.array(size, jnp.int32))
                key = jax.random.PRNGKey(seed)
                ref = SM.reference(key, buf, B, A)
                rng2, idx, u1, u2 = samp_emulate(np.asarray(key), size, B, A)
                np.testing.assert_array_equal(np.asarray(ref[0]), rng2)
                np.testing.assert_array_equal(np.asarray(ref[1]), np.asarray(buf.obs)[idx])
                np.testing.assert_array_equal(np.asarray(ref[6]).view(np.uint32), u1.view(np.uint32))
                np.testing.assert_array_equal(np.asarray(ref[7]).view(np.uint32), u2.view(np.uint32))
                # the update's draws: jax.random.normal(kt) is normal(u1), bit for bit
                _, ks, kt, ka = jax.random.split(key, 4)
                np.testing.assert_array_equal(
                    np.asarray(jax.random.normal(kt, (B, A))).view(np.uint32),
                    np.asarray(SM.normal(jnp.asarray(u1))).view(np.uint32))
                np.testing.assert_array_equal(
                    np.asarray(jax.random.randint(ks, (B,), 0, buf.size)), idx)
        with partitionable(True):
            self.assertFalse(SM.supported()[0])

    def test_actor_head_clip_gradient(self):
        """sac_gg.cu EPI_AHEAD: cg = bal(ls, -20, y) * bal(y, lsmax, min(lsmax, y)), y = max(-20, ls), equals
        d clip(ls, -20, lsmax) / d ls as jax computes it, ties included."""
        import jax
        import jax.numpy as jnp

        def bal(x, o, ans):
            return np.where(x == ans, np.where(o == ans, 0.5, 1.0), 0.0)
        for lsmax in (2.0, 1.5, -3.0):
            ls = np.array([-25.0, -20.0, -19.5, 0.0, lsmax - 0.25, lsmax, lsmax + 0.5, 40.0], np.float32)
            y = np.maximum(np.float32(-20.0), ls)
            cg = bal(ls, np.float32(-20.0), y) * bal(y, np.float32(lsmax), np.minimum(np.float32(lsmax), y))
            want = np.asarray(jax.vmap(jax.grad(lambda x: jnp.clip(x, -20.0, lsmax)))(jnp.asarray(ls)))
            np.testing.assert_array_equal(cg.astype(np.float32), want, str(lsmax))

    def test_balanced_min_gradient(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl.sac_cuda.update import _balanced
        a = jnp.asarray([1.0, 2.0, 3.0, -1.0], jnp.float32)
        b = jnp.asarray([1.0, 1.0, 4.0, -1.0], jnp.float32)
        ga, gb = jax.grad(lambda x, y: jnp.sum(jnp.minimum(x, y)), argnums=(0, 1))(a, b)
        m = jnp.minimum(a, b)
        np.testing.assert_array_equal(np.asarray(_balanced(a, b, m)), np.asarray(ga))
        np.testing.assert_array_equal(np.asarray(_balanced(b, a, m)), np.asarray(gb))

    def test_bf16_q_head_backward(self):
        """sac_lsr.cu with lowp: dz1 = h1c > 0 ? r(r(dq) * r(W2)) : 0 (bit for bit) and
        dW2 = sum_b r(h1c) * r(dq) (to float32 summation order), against the bfloat16 mode's own gradient
        of q = Dense(1)(relu(z1).astype(bfloat16))."""
        import jax
        import jax.numpy as jnp
        from vmaxrl.algos_ppo import lowp_matmul
        r = np.random.default_rng(3)
        Bn, Hn = 256, 256
        z1 = jnp.asarray(r.standard_normal((Bn, Hn)), jnp.float32)
        W2 = jnp.asarray(r.standard_normal((Hn, 1)) * 0.1, jnp.float32)
        dq = jnp.asarray(r.standard_normal(Bn) / Bn, jnp.float32)

        def q(z, w):
            return lowp_matmul(jax.nn.relu(z).astype(jnp.bfloat16), w)[:, 0]
        _, vjp = jax.vjp(q, z1, W2)
        dz, dw = vjp(dq)
        h1 = np.maximum(np.asarray(z1), 0)
        want_dz = np.where(np.asarray(z1) > 0, bf16(bf16(np.asarray(dq))[:, None] * bf16(np.asarray(W2)[:, 0])[None]), 0)
        np.testing.assert_array_equal(np.asarray(dz).view(np.uint32), want_dz.astype(np.float32).view(np.uint32))
        want_dw = (bf16(h1).astype(np.float64) * bf16(np.asarray(dq)).astype(np.float64)[:, None]).sum(0)
        np.testing.assert_allclose(np.asarray(dw)[:, 0], want_dw, rtol=2e-5, atol=1e-7)

    def test_bf16_hidden_layer_input_gradient_is_rounded(self):
        """The mask epilogue's rounding (sac_gg.cu PREC 2): the bfloat16 mode hands a hidden layer's input
        gradient back as r(sum_k r(dz_k) * r(W_jk)), within one bfloat16 step of the emulation (float32
        summation order)."""
        import jax
        import jax.numpy as jnp
        from vmaxrl.algos_ppo import lowp_matmul
        r = np.random.default_rng(4)
        x = jnp.asarray(r.standard_normal((64, 256)), jnp.float32)
        W = jnp.asarray(r.standard_normal((256, 256)) * 0.05, jnp.float32)
        g = jnp.asarray(r.standard_normal((64, 256)) * 0.01, jnp.float32)
        _, vjp = jax.vjp(lambda xb: lowp_matmul(xb, W), x.astype(jnp.bfloat16))
        (dx,) = vjp(g)
        self.assertEqual(dx.dtype, jnp.bfloat16)
        emu = bf16(bf16(np.asarray(g)).astype(np.float64) @ bf16(np.asarray(W)).astype(np.float64).T)
        got = np.asarray(dx.astype(jnp.float32))
        ax = np.abs(emu).astype(np.float64)
        ulp = np.where(ax > 0, 2.0 ** (np.floor(np.log2(np.where(ax > 0, ax, 1.0))) - 7), 1e-38)
        self.assertLessEqual(float(np.max(np.abs(got - emu) / ulp)), 1.0 + 1e-6)


# ======================================================================================
@contextlib.contextmanager
def no_setup():
    """Replace the libraries' setup by a no-op, so the ops trace on a machine without a GPU or nvcc."""
    from vmaxrl.sac_cuda import gg_ops, opt_ops, samp_ops, lsr_ops
    saved = [(m, m.setup) for m in (gg_ops, opt_ops, samp_ops, lsr_ops)]
    try:
        for m, _ in saved:
            m.setup = lambda *a, **k: {}
        yield
    finally:
        for m, f in saved:
            m.setup = f


def _lanes(tree, L):
    import jax
    return jax.tree.map(lambda s: jax.ShapeDtypeStruct((L,) + tuple(s.shape), s.dtype), tree)


def _ffi_calls(jaxpr):
    """(name, params) of every ffi_call and every vmaxrl primitive in a closed jaxpr, nested jaxprs included."""
    out = []

    def walk(j):
        for e in j.eqns:
            nm = e.primitive.name
            if nm == "ffi_call" or nm.startswith("vmaxrl_"):
                out.append((e.params.get("target_name", nm), e.params))
            for v in e.params.values():
                for sub in (v if isinstance(v, (list, tuple)) else [v]):
                    if hasattr(sub, "jaxpr") and hasattr(sub.jaxpr, "eqns"):
                        walk(sub.jaxpr)
                    elif hasattr(sub, "eqns"):
                        walk(sub)
    walk(jaxpr.jaxpr)
    return out


def _attr(params, k):
    v = params.get(k)
    if v is None and "attributes" in params:
        v = dict(params["attributes"]).get(k)
    return v


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed")
class TestTracing(unittest.TestCase):

    OBS, ACT = 27, 8

    def test_ops_trace_under_vmap(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl.sac_cuda import gg_ops as K, opt_ops as OP, samp_ops as SM, lsr_ops as LS
        from vmaxrl import algos_sac
        B, H, O, A = 256, 256, self.OBS, self.ACT
        f = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
        with no_setup():
            def g_nn(x, w, b, x2):
                return K.gg("nn", "relu", [dict(a=(x, 0, O), a2=(x2, 0, A, O), b=(w, 0, H), M=B, N=H, K=O + A,
                                                bias=(b, 0), c=(0, 0, H))], [(B, H)], site="cL0", prec=2)
            jp = jax.make_jaxpr(jax.vmap(g_nn))(f(4, B, O), f(4, O + A, H), f(4, H), f(4, B, A))
            calls = _ffi_calls(jp)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "vmaxrl_sac_gg_c%d_p4" % K.SITE_CFG_BF16["cL0"])
            out = jax.eval_shape(jax.vmap(g_nn), f(4, B, O), f(4, O + A, H), f(4, H), f(4, B, A))
            self.assertEqual(out[0].shape, (4, B, H))

            def g_tn(h0, dz):
                return K.gg("tn", "store", [dict(a=(h0, 0, H), b=(dz, 0, H), M=H, N=H, K=B, c=(0, 0, H),
                                                 cs=(1, 0))], [(H, H), (H,)], site="cwg", prec=0)
            out = jax.eval_shape(jax.vmap(g_tn), f(8, B, H), f(8, B, H))
            self.assertEqual([o.shape for o in out], [(8, H, H), (8, H)])

            def g_ahead(ndz0, w, a, e, s, l, al, k1, k2):
                return K.gg("nt", "ahead", [dict(a=(ndz0, j * B * H, H), b=(w, O * H, H), M=B, N=A, K=H,
                                                 c=(0, 0, 2 * A)) for j in range(2)], [(B, 2 * A)], sumg=True,
                            bsz=B, site="ahead", x=[(a, 0), (e, 0), (s, 0), (l, B * A), (al, 0)],
                            kill=(k1, k2), kmode=1, prec=2, lsmax=1.5)
            jp = jax.make_jaxpr(jax.vmap(g_ahead))(f(2, 2, B, H), f(2, O + A, H), f(2, B, A), f(2, B, A),
                                                   f(2, B, A), f(2, 2 * B, A), f(2), f(2, 2, B, H), f(2, 2, B, H))
            (nm, p), = _ffi_calls(jp)
            self.assertEqual(float(_attr(p, "lsmax")), 1.5)
            self.assertEqual(int(_attr(p, "prec")), 2)
            self.assertEqual(int(_attr(p, "nkill")), 2)

            # optimizer: the critic call with the target, copies, aux and the temperature step
            core = algos_sac.make_algo("sac", O, A, cuda_kernels="off")
            st = jax.eval_shape(core["init_state"], 0)
            gr = st.critic_params
            cpi = OP.leaf_indices(st.critic_params, lambda pa: pa[-1] == "bias" and pa[-2] in ("Dense_2", "Dense_5"))
            self.assertEqual(len(cpi), 2)

            def opt(g, p, o, t, la, ao, k):
                sc = jnp.zeros((), jnp.float32)
                return OP.clip_adam(g, p, o, 3e-4, target=t, tau=0.005, kill=(k,), copy=cpi,
                                    aux=(sc, sc, sc, 256), alf=(sc, la, ao))
            args = _lanes((gr, st.critic_params, st.critic_opt_state, st.target_critic_params, st.aux_param,
                           st.aux_opt_state, f(B, H)), 4)
            out = jax.eval_shape(jax.vmap(opt), *args)
            self.assertEqual(jax.tree.structure(out[0]), jax.tree.structure(st.critic_params))
            self.assertEqual(jax.tree.structure(out[1]), jax.tree.structure(st.critic_opt_state))
            self.assertEqual(out[3].shape, (4, 2))
            self.assertEqual(out[1][1][0].count.dtype, jnp.int32)
            self.assertEqual(jax.tree.structure(out[7]), jax.tree.structure(st.aux_opt_state))
            jp = jax.make_jaxpr(jax.vmap(opt))(*args)
            self.assertEqual([c[0] for c in _ffi_calls(jp)], ["vmaxrl_sac_opt"])

            # sampling
            buf = algos_sac.ReplayBuffer(obs=f(1000, O), action=f(1000, A), reward=f(1000), next_obs=f(1000, O),
                                         done=f(1000), position=jax.ShapeDtypeStruct((), jnp.int32),
                                         size=jax.ShapeDtypeStruct((), jnp.int32))

            def samp(rng, b, gs, la, c1, c2):
                return SM.sample(rng, b, B, A, gs, la=la, copies=(c1, c2))
            args = _lanes((jax.ShapeDtypeStruct((2,), jnp.uint32), buf, jax.ShapeDtypeStruct((), jnp.int32),
                           f(), f(1), f(1)), 3)
            out = jax.eval_shape(jax.vmap(samp), *args)
            self.assertEqual([o.shape for o in out], [(3, 2), (3, B, O), (3, B, A), (3, B), (3, B, O), (3, B),
                                                      (3, B, A), (3, B, A), (3,), (3,), (3, 2)])

            # critic loss backward
            def lsr(h1c, d, k0, k1):
                return LS.loss_back(h1c, d, k0, k1, lowp=True)
            out = jax.eval_shape(jax.vmap(lsr), f(2, 2, B, H), f(2, 2, B), f(2, H, 1), f(2, H, 1))
            self.assertEqual([o.shape for o in out], [(2, 2, B, H), (2, H), (2, H), (2,), (2,), (2,), (2,)])

            def lsr2(h1c, parts, b2, rew, done, s1, s2, al, k0, k1):
                return LS.loss_back2(h1c, parts, b2, rew, done, s1, s2, al, k0, k1, 0.99, lowp=True)
            out = jax.eval_shape(jax.vmap(lsr2), f(2, 2, B, H), f(2, 4, 4, B), f(2, 4), f(2, B), f(2, B),
                                 f(2, B), f(2, B), f(2), f(2, H, 1), f(2, H, 1))
            self.assertEqual(out[0].shape, (2, 2, B, H))

    def _state(self, core, L, rows=1000):
        import jax
        import jax.numpy as jnp
        from vmaxrl import algos_sac
        st = jax.eval_shape(core["init_state"], 0)
        f = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
        buf = algos_sac.ReplayBuffer(obs=f(rows, self.OBS), action=f(rows, self.ACT), reward=f(rows),
                                     next_obs=f(rows, self.OBS), done=f(rows),
                                     position=jax.ShapeDtypeStruct((), jnp.int32),
                                     size=jax.ShapeDtypeStruct((), jnp.int32))
        return _lanes(st._replace(buffer=buf), L)

    def test_whole_update_traces_like_the_jax_update(self):
        import jax
        from vmaxrl import algos_sac
        from vmaxrl.sac_cuda import update as U
        variants = (
            dict(compute_dtype="bfloat16"),
            dict(compute_dtype="float32"),
            dict(compute_dtype="bfloat16", freeze_alpha=True, log_std_max=1.5, target_entropy=-4.0),
            dict(compute_dtype="float32", freeze_alpha=False, log_std_max=1.5, target_entropy=-4.0),
            dict(compute_dtype="float32", freeze_alpha=True),
        )
        for part in (False, True):
            with partitionable(part):
                for kw in variants:
                    core = algos_sac.make_algo("sac", self.OBS, self.ACT, cuda_kernels="off", **kw)
                    with no_setup():
                        upd = U.make_update(self.OBS, self.ACT, compute_dtype=kw["compute_dtype"],
                                            target_entropy=kw.get("target_entropy"),
                                            log_std_max=kw.get("log_std_max", 2.0),
                                            freeze_alpha=kw.get("freeze_alpha", False), do_setup=False)
                        st = self._state(core, 8)
                        got = jax.eval_shape(jax.vmap(upd), st)
                        want = jax.eval_shape(jax.vmap(core["update"]), st)
                        self.assertEqual(jax.tree.structure(got), jax.tree.structure(want), (part, kw))
                        for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
                            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), (part, kw))
                        # the engine's form: lax.scan of updates inside the vmap over lanes
                        scan = lambda s: jax.lax.scan(lambda c, _: upd(c), s, None, length=2)
                        jp = jax.make_jaxpr(jax.vmap(scan))(st)
                        calls = _ffi_calls(jp)
                    names = [c[0] for c in calls]
                    gg = [c for c in calls if c[0].startswith("vmaxrl_sac_gg_")]
                    self.assertEqual(len(gg), 14, names)
                    self.assertEqual(names.count("vmaxrl_sac_opt"), 2)
                    self.assertEqual(names.count("vmaxrl_sac_lsr"), 1)
                    self.assertEqual(names.count("vmaxrl_sac_samp"), 0 if part else 1)
                    want_prec = (2,) if kw["compute_dtype"] == "bfloat16" else (0,)
                    self.assertEqual(sorted(set(int(_attr(p, "prec")) for _, p in gg)), list(want_prec), kw)
                    suffix = "_p4" if kw["compute_dtype"] == "bfloat16" else "_p3"
                    self.assertTrue(all(n.endswith(suffix) for n, _ in gg), names)
                    ahead = [p for _, p in gg if int(_attr(p, "epi")) == 4]
                    self.assertEqual(len(ahead), 1)
                    self.assertEqual(float(_attr(ahead[0], "lsmax")), kw.get("log_std_max", 2.0))
                    (lsr,) = [p for n, p in calls if n == "vmaxrl_sac_lsr"]
                    self.assertEqual(int(_attr(lsr, "lowp")), 1 if kw["compute_dtype"] == "bfloat16" else 0)
                    opt_aux = sorted(int(p["aux"]) for n, p in calls if n == "vmaxrl_sac_opt")
                    temp_in_kernel = not part and not kw.get("freeze_alpha", False)
                    self.assertEqual(opt_aux, [0, 2] if temp_in_kernel else [0, 1], kw)

    def test_highest_precision_is_read_at_trace_time(self):
        import jax
        from vmaxrl import algos_sac
        from vmaxrl.sac_cuda import update as U
        core = algos_sac.make_algo("sac", self.OBS, self.ACT, compute_dtype="float32", cuda_kernels="off")
        with no_setup():
            upd = U.make_update(self.OBS, self.ACT, compute_dtype="float32", do_setup=False)
            st = self._state(core, 2)
            with jax.default_matmul_precision("highest"):
                jp = jax.make_jaxpr(jax.vmap(upd))(st)
        precs = set(int(_attr(p, "prec")) for n, p in _ffi_calls(jp) if n.startswith("vmaxrl_sac_gg_"))
        self.assertEqual(precs, {1})

    def test_whole_update_lowers_for_cuda(self):
        """The CUDA lowering rules (ffi_lowering with operand-output aliases, lanes-minor layouts, the int64,
        float and array attributes) run on a CPU-only machine through cross-platform lowering: the update,
        in the engine's form (lax.scan inside the vmap over lanes), lowered for platform "cuda"."""
        import jax
        from vmaxrl import algos_sac
        from vmaxrl.sac_cuda import update as U
        for part, kw in ((False, dict(compute_dtype="bfloat16", log_std_max=1.5, target_entropy=-4.0)),
                         (False, dict(compute_dtype="float32", freeze_alpha=True)),
                         (True, dict(compute_dtype="bfloat16"))):
            with partitionable(part):
                core = algos_sac.make_algo("sac", self.OBS, self.ACT, cuda_kernels="off", **kw)
                with no_setup():
                    upd = U.make_update(self.OBS, self.ACT, compute_dtype=kw["compute_dtype"],
                                        target_entropy=kw.get("target_entropy"),
                                        log_std_max=kw.get("log_std_max", 2.0),
                                        freeze_alpha=kw.get("freeze_alpha", False), do_setup=False)
                    st = self._state(core, 8)
                    scan = lambda s: jax.lax.scan(lambda c, _: upd(c), s, None, length=2)
                    tr = jax.jit(jax.vmap(scan)).trace(st)
                    try:
                        txt = tr.lower(lowering_platforms=("cuda",)).as_text()
                    except TypeError as e:  # a jax without cross-platform lowering
                        self.skipTest("cross-platform lowering unavailable: %s" % e)
            calls = [ln for ln in txt.splitlines() if "stablehlo.custom_call @vmaxrl_" in ln]
            gg = [ln for ln in calls if "@vmaxrl_sac_gg_" in ln]
            self.assertEqual(len(gg), 14, kw)
            suffix = "_p4(" if kw["compute_dtype"] == "bfloat16" else "_p3("
            self.assertTrue(all(suffix in ln for ln in gg), kw)
            opt = [ln for ln in calls if "@vmaxrl_sac_opt(" in ln]
            self.assertEqual(len(opt), 2)
            self.assertTrue(all("output_operand_alias" in ln for ln in opt))
            samp = [ln for ln in calls if "@vmaxrl_sac_samp(" in ln]
            self.assertEqual(len(samp), 0 if part else 1)
            self.assertTrue(all("output_operand_alias" in ln for ln in samp))
            lsr = [ln for ln in calls if "@vmaxrl_sac_lsr(" in ln]
            self.assertEqual(len(lsr), 1)
            self.assertIn("lowp = %d : i64" % (1 if kw["compute_dtype"] == "bfloat16" else 0), lsr[0])
            lsm = kw.get("log_std_max", 2.0)
            ahead = [ln for ln in gg if "epi = 4 : i64" in ln]
            self.assertEqual(len(ahead), 1)
            self.assertRegex(ahead[0], r"lsmax = %s : f32" % re.escape("%.6e" % lsm))

    def test_asymmetric_actor_obs_dim_jax_and_cuda_tracing(self):
        """v0.2 asymmetric actor-critic: actor reads obs[..., :actor_obs_dim] (zero privilege
        leakage), critic reads all obs_dim; CUDA update traces and lowers cleanly with ld=obs_dim
        and K/M=actor_obs_dim for realistic G1 sizes (103/220 and 499/620)."""
        import jax
        import jax.numpy as jnp
        from vmaxrl import algos, algos_sac
        from vmaxrl.api import Spec, MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EXPLORE
        from vmaxrl.sac_cuda import update as U

        # 1. Zero privilege leakage on CPU JAX path (perturbing privileged tail leaves actor bit-identical)
        O, O_a, A = 31, 13, 6
        core = algos_sac.make_algo("sac", O, A, compute_dtype="bfloat16", cuda_kernels="off",
                                   actor_obs_dim=O_a)
        st = core["init_state"](0)
        self.assertEqual(st.actor_params["params"]["Dense_0"]["kernel"].shape, (O_a, 256))
        self.assertEqual(st.critic_params["params"]["Dense_0"]["kernel"].shape, (O + A, 256))
        obs1 = jax.random.normal(jax.random.PRNGKey(1), (8, O))
        obs2 = obs1.at[:, O_a:].set(obs1[:, O_a:] * 100.0 + 7.5)
        np.testing.assert_array_equal(np.asarray(core["det_action"](st.actor_params, obs1)),
                                      np.asarray(core["det_action"](st.actor_params, obs2)))
        np.testing.assert_array_equal(
            np.asarray(core["mean_action"](st.actor_params, obs1, jax.random.PRNGKey(2))),
            np.asarray(core["mean_action"](st.actor_params, obs2, jax.random.PRNGKey(2))))
        np.testing.assert_array_equal(
            np.asarray(core["sample_action"](st.actor_params, obs1, jax.random.PRNGKey(3))),
            np.asarray(core["sample_action"](st.actor_params, obs2, jax.random.PRNGKey(3))))
        # Live control: perturbing actor prefix must change action
        obs3 = obs1.at[:, :O_a].set(obs1[:, :O_a] + 1.0)
        self.assertGreater(float(jnp.max(jnp.abs(
            core["det_action"](st.actor_params, obs1) - core["det_action"](st.actor_params, obs3)))), 0.0)
        # SACAdapter self_check passes with actor_obs_dim
        ad = algos.SACAdapter()
        ad.build(Spec((O,)), Spec((A,), low=-1.0, high=1.0),
                 dict(cuda_kernels="off", actor_obs_dim=O_a))
        ad.self_check({})
        ad_st = ad.init(jax.random.PRNGKey(0), Spec((O,)), Spec((A,), low=-1.0, high=1.0), {})
        np.testing.assert_array_equal(
            np.asarray(ad.act(ad_st, obs1, jax.random.PRNGKey(4), MODE_EVAL_DET, {})),
            np.asarray(ad.act(ad_st, obs2, jax.random.PRNGKey(4), MODE_EVAL_DET, {})))
        # Invalid actor_obs_dim rejected
        for bad in (0, -1, O + 1, True, 1.5):
            with self.assertRaises(ValueError):
                algos_sac.make_algo("sac", O, A, cuda_kernels="off", actor_obs_dim=bad)

        # 2. CUDA update tracing & cross-platform CUDA lowering for both compact (103/220) and
        # K=4 history (499/620) G1 asymmetric shapes
        f = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
        for O_full, O_act, A_dim in ((220, 103, 29), (620, 499, 29)):
            c2 = algos_sac.make_algo("sac", O_full, A_dim, compute_dtype="bfloat16",
                                     cuda_kernels="off", actor_obs_dim=O_act)
            st0 = jax.eval_shape(c2["init_state"], 0)
            buf = algos_sac.ReplayBuffer(
                obs=f(1000, O_full), action=f(1000, A_dim), reward=f(1000),
                next_obs=f(1000, O_full), done=f(1000),
                position=jax.ShapeDtypeStruct((), jnp.int32),
                size=jax.ShapeDtypeStruct((), jnp.int32))
            st_lanes = _lanes(st0._replace(buffer=buf), 8)
            with partitionable(False), no_setup():
                upd = U.make_update(O_full, A_dim, compute_dtype="bfloat16",
                                    actor_obs_dim=O_act, do_setup=False)
                got = jax.eval_shape(jax.vmap(upd), st_lanes)
                want = jax.eval_shape(jax.vmap(c2["update"]), st_lanes)
                self.assertEqual(jax.tree.structure(got), jax.tree.structure(want))
                for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
                    self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
                scan = lambda s: jax.lax.scan(lambda c, _: upd(c), s, None, length=2)
                tr = jax.jit(jax.vmap(scan)).trace(st_lanes)
                try:
                    txt = tr.lower(lowering_platforms=("cuda",)).as_text()
                except TypeError:
                    txt = None
                if txt is not None:
                    gg = [ln for ln in txt.splitlines() if "stablehlo.custom_call @vmaxrl_sac_gg_" in ln]
                    self.assertEqual(len(gg), 14)

    def test_bf16_block_emulation_with_strided_actor_slice(self):
        """BfLoader / BfOp with lda > K (nn, aL0) and lda > M (tn, awg) matches dense slice matmul."""
        from vmaxrl.sac_cuda import gg_ops as K
        rng = np.random.default_rng(2026)
        O_full, O_act, B, H = 220, 103, 256, 256
        obs_full = rng.standard_normal((B, O_full)).astype(np.float32)
        W0 = rng.standard_normal((O_act, H)).astype(np.float32)
        dz0 = rng.standard_normal((B, H)).astype(np.float32)

        # aL0: nn [B, O_act] @ [O_act, H], reading prefix of obs_full (ld = O_full)
        blk_nn = Bf16Block(K.CFGS[K.SITE_CFG_BF16["aL0"]], A_T=False, B_T=False)
        got_nn, _ = blk_nn.gemm(lambda m, k: obs_full[m, k], lambda k, n: W0[k, n],
                                B, H, O_act, WA=1, WB=4)
        want_nn = bf16(obs_full[:, :O_act]).astype(np.float64) @ bf16(W0).astype(np.float64)
        self.assertLess(np.abs(got_nn - want_nn).max(), 1e-9)

        # awg: tn [O_act, B] @ [B, H], A stored [B, O_full] (ld = O_full); Bf16Block passes (m, k)
        blk_tn = Bf16Block(K.CFGS[K.SITE_CFG_BF16["awg"]], A_T=True, B_T=False)
        got_tn, _ = blk_tn.gemm(lambda m, k: obs_full[k, m], lambda k, n: dz0[k, n],
                                O_act, H, B, WA=1, WB=4, cs=True)
        want_tn = bf16(obs_full[:, :O_act]).T.astype(np.float64) @ bf16(dz0).astype(np.float64)
        self.assertLess(np.abs(got_tn - want_tn).max(), 1e-9)


# ======================================================================================
class TestPackaging(unittest.TestCase):

    def test_package_data_covers_the_cuda_sources(self):
        with open(PYPROJECT) as f:
            txt = f.read()
        m = re.search(r'\[tool\.setuptools\.package-data\]\s*\n"vmaxrl\.sac_cuda" = \[([^\]]*)\]', txt)
        self.assertIsNotNone(m, "pyproject.toml has no package-data for vmaxrl.sac_cuda")
        globs = re.findall(r'"([^"]+)"', m.group(1))
        self.assertIn("cuda/*.cu", globs)
        self.assertIn("cuda/*.cuh", globs)
        import fnmatch
        files = sorted(os.listdir(os.path.join(SAC_CUDA_DIR, "cuda")))
        self.assertEqual(files, ["sac_gg.cu", "sac_lsr.cu", "sac_mma.cuh", "sac_opt.cu", "sac_samp.cu"])
        for fn in files:
            self.assertTrue(any(fnmatch.fnmatch("cuda/" + fn, g) for g in globs), fn)

    def test_no_internal_names(self):
        bad = re.compile(r"\bas1\w*|\bAS1\b|[Ww]ork order|工单|\bANSWER_\d|\bRULING_|\bUPDATE_\d|"
                         r"yanjun|relay|\bb(?!16\b|32\b|64\b)\d{2,3}\b|cbreg|\bTAC\b")   # b16 / b32 / b64: PTX types
        checked = []
        for root, _, files in os.walk(SAC_CUDA_DIR):
            for fn in files:
                if fn.endswith((".py", ".cu", ".cuh")):
                    p = os.path.join(root, fn)
                    with open(p, encoding="utf-8") as f:
                        for i, ln in enumerate(f, 1):
                            self.assertIsNone(bad.search(ln), "%s:%d: %s" % (p, i, ln.strip()))
                    checked.append(fn)
        self.assertGreaterEqual(len(checked), 13, checked)


if __name__ == "__main__":
    unittest.main()
