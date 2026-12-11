"""boot: command-buffer type numbers are decoded by the RUNNING jaxlib's own enum (work order ER1).

XLA's DebugOptions.CommandBufferCmdType is compiled into jaxlib and was renumbered between the
jaxlib this campaign certified on (0.4.34, under jax 0.4.35) and jaxlib 0.10.2: the number 7 is
CUBLASLT on the first and CUSTOM_CALL on the second.  CB_TYPES (the 0.4.34 numbering) decoded 7
as CUBLASLT everywhere.  Since UPDATE_3 (2026-10-08) pin_numerics() reads the enum's names from
the xla/xla.proto descriptor embedded in the running jaxlib and admits by name; the hand tables
CB_TYPES_BY_JAXLIB are the cross-check.  Cases:

  * the two recorded hand tables, a few numbers each, give the names in xla/xla.proto at the
    XLA commit each jax tag pins (sources in boot.py next to CB_TYPES_BY_JAXLIB);
  * a version without a hand table gives "未知编号 N", never a guessed name;
  * CB_TYPES itself keeps its value (other callers import it);
  * the descriptor reader on synthetic shared libraries: the enum nested in a message or at
    file level, bytes after the descriptor, disagreeing copies, nothing found;
  * in a fresh process with the installed jaxlib: the enum read from it equals the hand table
    for its version, pin_numerics() admits by those names (on 0.10.2 exactly FUSION, CUBLAS,
    CUSTOM_CALL: CUBLASLT is withheld, RULING_2 item 3), names offenders from it, reports a
    mismatch with the hand table, falls back to the hand table when the enum cannot be read,
    and admits nothing, with the reason, when there is neither.
"""
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from vmaxrl import boot  # noqa: E402  (importing boot does not import jax)

CLEAN = ("--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL "
         "--xla_gpu_autotune_level=0")

CHILD = r'''
import json, sys, warnings
from vmaxrl import boot
cfg = json.loads(sys.argv[1])
if "version" in cfg:
    boot._jaxlib_version = lambda: cfg["version"]
real_read = boot._cb_types_from_jaxlib()
if "runtime" in cfg:
    rt = cfg["runtime"]
    if rt is None:
        boot._cb_types_from_jaxlib = lambda: (None, "unreadable in this test")
    else:
        t = {int(k): v for k, v in rt.items()}
        boot._cb_types_from_jaxlib = lambda: (dict(t), "table given by the test")
import jax, jaxlib
from jaxlib import version as jv
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    m = boot.pin_numerics(strict=False, quiet=True)
cb = [v for v in m["violations"] if v["flag"] == "xla_gpu_enable_command_buffer"]
print(json.dumps({"jaxlib": jaxlib.__version__, "jaxlib_version_module": jv.__version__,
                  "boot_reads": boot._jaxlib_version(),
                  "real_read": [None if real_read[0] is None else
                                {str(k): v for k, v in sorted(real_read[0].items())},
                                real_read[1]],
                  "table": m["cb_types_table"], "admitted": m["cb_types_admitted"],
                  "withheld": m["cb_types_withheld"],
                  "mismatch": m["cb_types_table_mismatch"],
                  "warnings": [str(w.message) for w in caught],
                  "cb_effective": m["effective"]["xla_gpu_enable_command_buffer"],
                  "name_7": boot.cb_type_name(7),
                  "offending": cb[0]["offending_types"] if cb else [],
                  "no_table": cb[0].get("no_table") if cb else None}))
'''


def run(xla_flags, **cfg):
    env = {k: v for k, v in os.environ.items()
           if k not in ("XLA_FLAGS", "VMAXRL_NUMERICS_OVERRIDE")}
    env["PYTHONPATH"] = os.pathsep.join([SRC] + ([env["PYTHONPATH"]]
                                                 if env.get("PYTHONPATH") else []))
    env.update(PYTHONDONTWRITEBYTECODE="1", GRID_BOOT_QUIET="1", GRID_CACHE_SEED="0",
               JAX_PLATFORMS="cpu", XLA_FLAGS=xla_flags)
    p = subprocess.run([sys.executable, "-c", CHILD, json.dumps(cfg)], env=env,
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stdout + p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])


def _have_jax():
    try:
        import importlib.util
        return importlib.util.find_spec("jax") is not None
    except Exception:                            # noqa: BLE001
        return False


class TestTables(unittest.TestCase):

    def test_jaxlib_0_4_34(self):
        for n, name in ((1, "FUSION"), (2, "CUBLAS"), (3, "CUDNN"), (5, "CONDITIONALS"),
                        (6, "CUSTOM_CALL"), (7, "CUBLASLT")):
            self.assertEqual(boot.cb_type_name(n, "0.4.34"), name)
        self.assertEqual(boot.cb_type_name(8, "0.4.34"), "未知编号 8")

    def test_jaxlib_0_10_2(self):
        for n, name in ((1, "FUSION"), (2, "CUBLAS"), (5, "CONDITIONAL"), (6, "WHILE"),
                        (7, "CUSTOM_CALL"), (8, "CUBLASLT"), (9, "DYNAMIC_SLICE_FUSION"),
                        (11, "CONVOLUTION")):
            self.assertEqual(boot.cb_type_name(n, "0.10.2"), name)
        self.assertEqual(boot.cb_type_name(10, "0.10.2"), "未知编号 10")   # reserved

    def test_the_number_7_differs(self):
        self.assertEqual(boot.cb_type_name(7, "0.4.34"), "CUBLASLT")
        self.assertEqual(boot.cb_type_name(7, "0.10.2"), "CUSTOM_CALL")

    def test_unknown_jaxlib_gives_no_name(self):
        self.assertIsNone(boot.cb_types_for("9.9.9"))
        for n in (1, 7, 11):
            self.assertEqual(boot.cb_type_name(n, "9.9.9"), "未知编号 %d" % n)

    def test_cb_types_keeps_its_value(self):
        self.assertEqual(boot.CB_TYPES, {1: "FUSION", 2: "CUBLAS", 3: "CUDNN",
                                         4: "COLLECTIVES", 5: "CONDITIONALS",
                                         6: "CUSTOM_CALL", 7: "CUBLASLT"})
        self.assertEqual(boot.cb_types_for("0.4.34"), boot.CB_TYPES)

    def test_table_is_a_copy(self):
        t = boot.cb_types_for("0.10.2")
        t[7] = "X"
        self.assertEqual(boot.cb_type_name(7, "0.10.2"), "CUSTOM_CALL")


# ---- the descriptor reader, on synthetic bytes (jax-free) ----------------------------------
def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _ld(fno, payload):
    return _varint(fno << 3 | 2) + _varint(len(payload)) + payload


def _vi(fno, n):
    return _varint(fno << 3) + _varint(n)


def _enum(name, values):
    return _ld(1, name.encode()) + b"".join(
        _ld(2, _ld(1, vname.encode()) + _vi(2, num)) for num, vname in values)


def _file(enum_values, nested=True, enum_name="CommandBufferCmdType"):
    """A FileDescriptorProto for xla/xla.proto: name, package, an unrelated message, then the
    enum nested in DebugOptions (or at file level), then a syntax string."""
    other = _ld(1, b"CompileOptions") + _ld(2, _ld(1, b"x") + _vi(3, 1) + _vi(4, 1))
    e = _enum(enum_name, enum_values)
    body = (_ld(1, b"xla/xla.proto") + _ld(2, b"xla") + _ld(4, other)
            + (_ld(4, _ld(1, b"DebugOptions") + _ld(4, e)) if nested else _ld(5, e))
            + _ld(12, b"proto3"))
    assert body.startswith(boot._XLA_PROTO_MARKER)
    return body


V_OLD = ((0, "INVALID"), (1, "FUSION"), (2, "CUBLAS"), (6, "CUSTOM_CALL"), (7, "CUBLASLT"))
V_NEW = ((0, "INVALID"), (1, "FUSION"), (2, "CUBLAS"), (7, "CUSTOM_CALL"), (8, "CUBLASLT"))
JUNK = b"\x00\x01binary\xff\xfe" * 7


class TestDescriptorReader(unittest.TestCase):

    def test_nested_enum_with_bytes_after(self):
        blob = JUNK + _file(V_NEW) + b"\xff\xff\xff\x07" + JUNK
        at = blob.index(boot._XLA_PROTO_MARKER)
        self.assertEqual(boot._cb_enum_in_descriptor(blob, at), dict(V_NEW))

    def test_file_level_enum(self):
        blob = _file(V_OLD, nested=False) + JUNK
        self.assertEqual(boot._cb_enum_in_descriptor(blob, 0), dict(V_OLD))

    def test_other_enum_is_not_taken(self):
        blob = _file(V_OLD, enum_name="SomethingElse") + JUNK
        self.assertIsNone(boot._cb_enum_in_descriptor(blob, 0))


class TestReaderOnLibraries(unittest.TestCase):
    """_cb_types_from_jaxlib() over a stand-in jaxlib directory of .so files."""

    def setUp(self):
        import tempfile
        import types
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = sys.modules.get("jaxlib")
        fake = types.ModuleType("jaxlib")
        fake.__file__ = os.path.join(self.tmp.name, "__init__.py")
        sys.modules["jaxlib"] = fake
        boot._CB_RUNTIME.clear()

    def tearDown(self):
        if self.saved is None:
            sys.modules.pop("jaxlib", None)
        else:
            sys.modules["jaxlib"] = self.saved
        boot._CB_RUNTIME.clear()
        self.tmp.cleanup()

    def _so(self, name, payload):
        with open(os.path.join(self.tmp.name, name), "wb") as f:
            f.write(payload)

    def test_reads_and_drops_invalid(self):
        self._so("libfake.so", JUNK + _file(V_NEW) + JUNK)
        self._so("notes_plain", _file(V_OLD))               # not a shared library: not read
        t, how = boot._cb_types_from_jaxlib()
        self.assertEqual(t, {1: "FUSION", 2: "CUBLAS", 7: "CUSTOM_CALL", 8: "CUBLASLT"})
        self.assertIn("libfake.so", how)
        boot._CB_RUNTIME.clear()

    def test_copies_that_disagree_give_none(self):
        self._so("liba.so", JUNK + _file(V_NEW) + JUNK)
        self._so("libb.so.1", JUNK + _file(V_OLD) + JUNK)
        t, how = boot._cb_types_from_jaxlib()
        self.assertIsNone(t)
        self.assertIn("disagree", how)

    def test_copies_that_agree(self):
        self._so("liba.so", JUNK + _file(V_NEW) + JUNK)
        self._so("libb.so", _file(V_NEW))
        t, _ = boot._cb_types_from_jaxlib()
        self.assertEqual(t[7], "CUSTOM_CALL")

    def test_nothing_found_gives_the_reason(self):
        self._so("libfake.so", JUNK)
        t, how = boot._cb_types_from_jaxlib()
        self.assertIsNone(t)
        self.assertIn("no CommandBufferCmdType", how)

    def test_cached_per_process(self):
        self._so("libfake.so", _file(V_NEW))
        first = boot._cb_types_from_jaxlib()
        os.remove(os.path.join(self.tmp.name, "libfake.so"))
        self.assertIs(boot._cb_types_from_jaxlib(), first)


# ---- the running jaxlib (fresh processes, jax on CPU) --------------------------------------
SCHEDULING_PROVEN = [n for n, v in boot.CB_TYPE_VERDICT.items() if v == "scheduling-proven"]


@unittest.skipUnless(_have_jax(), "jax not installed")
class TestRunningJaxlib(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.real = run(CLEAN)

    def _expected_admitted(self, table, version):
        held = boot.CB_WITHHELD_BY_JAXLIB.get(version, {})
        return [table[n] for n in sorted(table)
                if table[n] in SCHEDULING_PROVEN and table[n] not in held]

    def test_reads_the_running_jaxlib_enum(self):
        r = self.real
        self.assertEqual(r["boot_reads"], r["jaxlib"])
        self.assertEqual(r["boot_reads"], r["jaxlib_version_module"])
        self.assertIsNotNone(r["real_read"][0], r["real_read"][1])
        self.assertTrue(r["table"].startswith("read from jaxlib %s: descriptor in "
                                              % r["jaxlib"]), r["table"])
        hand = boot.cb_types_for(r["jaxlib"])
        if hand is None:
            self.skipTest("no hand table for jaxlib %s to compare with" % r["jaxlib"])
        # the cross-check on the installed jaxlib: the enum read equals the hand table
        self.assertEqual({int(k): v for k, v in r["real_read"][0].items()}, hand)
        self.assertIsNone(r["mismatch"])
        self.assertEqual(r["warnings"], [])
        self.assertEqual(r["name_7"], hand[7])

    def test_admits_by_name(self):
        r = self.real
        self.assertEqual([r["real_read"][0][str(v)] for v in r["cb_effective"]],
                         ["FUSION", "CUBLAS", "CUSTOM_CALL"])
        self.assertEqual(r["offending"], [])
        if r["jaxlib"] == "0.4.34":
            self.assertEqual(r["admitted"], ["FUSION", "CUBLAS", "CUSTOM_CALL", "CUBLASLT"])
        elif r["jaxlib"] == "0.10.2":
            self.assertEqual(r["admitted"], ["FUSION", "CUBLAS", "CUSTOM_CALL"])
            self.assertIn("CUBLASLT", r["withheld"])

    def test_cublaslt_alone(self):
        r = run("--xla_gpu_enable_command_buffer=CUBLASLT --xla_gpu_autotune_level=0")
        if r["jaxlib"] == "0.10.2":
            self.assertEqual(r["offending"], ["CUBLASLT"])          # withheld (RULING_2 item 3)
        elif r["jaxlib"] == "0.4.34":
            self.assertEqual(r["offending"], [])

    def test_offender_is_named_from_the_running_enum(self):
        r = run("--xla_gpu_enable_command_buffer=FUSION,CUDNN --xla_gpu_autotune_level=0")
        self.assertEqual(r["offending"], ["CUDNN"])

    def test_0_10_2_admits_exactly_three(self):
        r = run(CLEAN, version="0.10.2",
                runtime={str(k): v for k, v in boot.CB_TYPES_BY_JAXLIB["0.10.2"].items()})
        self.assertEqual(r["admitted"], ["FUSION", "CUBLAS", "CUSTOM_CALL"])
        self.assertEqual(sorted(r["withheld"]), ["CUBLASLT"])
        self.assertIsNone(r["mismatch"])

    def test_mismatch_is_reported_and_names_read_win(self):
        hand = boot.cb_types_for(self.real["jaxlib"])
        if hand is None:
            self.skipTest("no hand table for jaxlib %s" % self.real["jaxlib"])
        swapped = dict(hand)
        n_cl = [n for n, v in hand.items() if v == "CUBLASLT"][0]
        n_cc = [n for n, v in hand.items() if v == "CUSTOM_CALL"][0]
        swapped[n_cl], swapped[n_cc] = "CUSTOM_CALL", "CUBLASLT"
        r = run(CLEAN, runtime={str(k): v for k, v in swapped.items()})
        self.assertEqual(r["mismatch"]["hand_table"], {str(k): v for k, v in hand.items()})
        self.assertEqual(r["mismatch"]["read_from_jaxlib"],
                         {str(k): v for k, v in swapped.items()})
        self.assertTrue(any("differs from the hand table" in w for w in r["warnings"]),
                        r["warnings"])
        self.assertEqual(r["admitted"], self._expected_admitted(swapped, r["jaxlib"]))

    def test_unreadable_falls_back_to_the_hand_table(self):
        hand = boot.cb_types_for(self.real["jaxlib"])
        if hand is None:
            self.skipTest("no hand table for jaxlib %s" % self.real["jaxlib"])
        r = run(CLEAN, runtime=None)
        self.assertTrue(r["table"].startswith("hand table for jaxlib %s" % r["jaxlib"]),
                        r["table"])
        self.assertIn("unreadable in this test", r["table"])
        self.assertEqual(r["admitted"], self.real["admitted"])
        self.assertEqual(r["offending"], [])

    def test_no_table_at_all_is_closed_with_the_reason(self):
        r = run(CLEAN, version="9.9.9", runtime=None)
        self.assertTrue(r["table"].startswith("因无此版本的表而关"), r["table"])
        self.assertIn("unreadable in this test", r["table"])
        self.assertEqual(r["admitted"], [])
        self.assertEqual(r["offending"], ["未知编号 %d" % v for v in r["cb_effective"]])
        self.assertEqual(r["no_table"], r["table"])

    def test_unknown_version_readable_admits_by_name(self):
        r = run(CLEAN, version="9.9.9")
        self.assertTrue(r["table"].startswith("read from jaxlib 9.9.9"), r["table"])
        self.assertIsNone(r["mismatch"])
        table = {int(k): v for k, v in r["real_read"][0].items()}
        self.assertEqual(r["admitted"], self._expected_admitted(table, "9.9.9"))
        self.assertEqual(r["offending"], [])


if __name__ == "__main__":
    unittest.main()
