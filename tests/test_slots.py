"""Slots (CONTRACT.md section 10, A11): integer task weights and integer task sampling.

What is checked, each as an exact statement:
  * quantize_weights sums to EXACTLY 2**24, is deterministic, and is the largest-remainder
    rounding (checked on a case worked by hand).
  * bucket() lands on the right task at r = 0, r = 2**24 - 1 and at every cumulative boundary,
    and never selects a zero-weight task.
  * the 24-bit draw depends on the key only: one key under two weight vectors draws the same r.
  * folded (weights compiled in) and passed (weights a program input) select the same task for
    every key.
  * frequencies: weights (1/2, 1/2, 0, ...) select only tasks 0 and 1, evenly within a
    binomial bound; all weight on task 5 selects only task 5.
  * bit_diff tells +0.0 from -0.0 (max|a-b| does not).
  * (K3 9) the binary search over the cumulative weights picks the same task as the count it
    replaced, on zero-weight tasks, both ends of the draw range, both edges of every task's
    interval and random draws, P from 1 to 65536; and the compiled search compares no
    (P,)-shaped array.

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl import slots as S


class TestQuantize(unittest.TestCase):

    def test_sums_exactly_and_is_deterministic(self):
        rng = np.random.default_rng(0)
        for n in (1, 2, 3, 7, 256, 1000):
            p = rng.random(n) + 1e-3
            a, b = S.quantize_weights(p), S.quantize_weights(p)
            self.assertEqual(int(a.astype(np.int64).sum()), S.WEIGHT_TOTAL)
            self.assertEqual(a.dtype, np.int32)
            self.assertTrue(np.array_equal(a, b))

    def test_largest_remainder_by_hand(self):
        # 2**24 / 3 = 5592405.33..; one unit is left over and goes to the lowest index on a tie
        self.assertEqual(S.quantize_weights([1, 1, 1]).tolist(), [5592406, 5592405, 5592405])
        # 0.7 * 2**24 = 11744051.2 -> 11744051 ; 0.3 * 2**24 = 5033164.8 -> 5033165 (larger rem)
        self.assertEqual(S.quantize_weights([0.7, 0.3]).tolist(), [11744051, 5033165])

    def test_refuses_bad_input(self):
        for bad in ([], [0, 0], [-1, 2], [np.nan, 1.0]):
            with self.assertRaises(ValueError):
                S.quantize_weights(bad)

    def test_slotspec_weights(self):
        spec = S.SlotSpec("w", "int32", (3,), S.uniform_weights(3), kind="weights")
        self.assertEqual(int(spec.check([0.5, 0.5, 0.0]).sum()), S.WEIGHT_TOTAL)
        with self.assertRaises(ValueError):
            spec.check(np.array([1, 2, 3], np.int32))           # wrong sum
        with self.assertRaises(ValueError):
            spec.check(S.uniform_weights(4))                     # wrong shape

    def test_slotspec_bounds(self):
        spec = S.SlotSpec("t", "int32", (), 250, low=1, high=250)
        self.assertEqual(int(spec.check(37)), 37)
        for bad in (0, 251):
            with self.assertRaises(ValueError):
                spec.check(bad)
        f = S.SlotSpec("f", "float32", (), 0.0)
        with self.assertRaises(ValueError):
            f.check(float("inf"))


class TestBucket(unittest.TestCase):

    def test_boundaries(self):
        w = np.array([3, 0, 5, S.WEIGHT_TOTAL - 8], np.int32)
        b = jax.jit(S.bucket)
        cases = {0: 0, 2: 0, 3: 2, 7: 2, 8: 3, S.WEIGHT_TOTAL - 1: 3}
        for r, want in cases.items():
            self.assertEqual(int(b(jnp.uint32(r), w)), want, "r=%d" % r)

    def test_zero_weight_never_selected(self):
        w = np.zeros(6, np.int32)
        w[5] = S.WEIGHT_TOTAL
        b = jax.jit(S.bucket)
        for r in (0, 1, 12345, S.WEIGHT_TOTAL - 1):
            self.assertEqual(int(b(jnp.uint32(r), w)), 5)


class TestSampleIndex(unittest.TestCase):

    def setUp(self):
        self.keys = jax.random.split(jax.random.PRNGKey(3), 4096)

    def test_draw_independent_of_weights(self):
        w1 = S.uniform_weights(8)
        w2 = S.quantize_weights([1, 2, 3, 4, 5, 6, 7, 8])
        f = jax.jit(jax.vmap(S.sample_index, in_axes=(0, None)))
        i1, r1 = f(self.keys, w1)
        i2, r2 = f(self.keys, w2)
        self.assertTrue(np.array_equal(np.asarray(r1), np.asarray(r2)))
        self.assertFalse(np.array_equal(np.asarray(i1), np.asarray(i2)))   # live control
        self.assertTrue(int(np.asarray(r1).max()) < S.WEIGHT_TOTAL)

    def test_folded_equals_passed(self):
        w = S.quantize_weights(np.arange(1, 33, dtype=np.float64) ** 2)
        passed = jax.jit(jax.vmap(S.sample_index, in_axes=(0, None)))(self.keys, w)
        wc = jnp.asarray(w)
        folded = jax.jit(jax.vmap(lambda k: S.sample_index(k, wc)))(self.keys)
        self.assertEqual(S.bit_diff(passed, folded)["differing_elements"], 0)

    def test_frequencies(self):
        n = 100_000
        keys = jax.random.split(jax.random.PRNGKey(11), n)
        w = np.zeros(8, np.int32)
        w[0] = w[1] = S.WEIGHT_TOTAL // 2
        idx, _ = jax.jit(jax.vmap(S.sample_index, in_axes=(0, None)))(keys, w)
        idx = np.asarray(idx)
        self.assertEqual(set(np.unique(idx).tolist()), {0, 1})
        k = int((idx == 0).sum())
        z = abs(k - n / 2) / np.sqrt(n / 4)
        self.assertLess(z, 3.29, "two-sided p < 1e-3: %d of %d" % (k, n))
        w5 = np.zeros(8, np.int32)
        w5[5] = S.WEIGHT_TOTAL
        idx5, _ = jax.jit(jax.vmap(S.sample_index, in_axes=(0, None)))(keys[:2000], w5)
        self.assertTrue(np.all(np.asarray(idx5) == 5))


class TestBinarySearchEqualsCount(unittest.TestCase):
    """K3 9: the binary search over the cumulative weights picks the SAME task as the count
    sum(cdf <= r) it replaced, for every draw tested: zero-weight tasks (adjacent equal
    cumulative values, at the start, in runs, at the end), r = 0 and r = 2**24 - 1, both edges
    of every task's interval, and random draws; P from 1 to 65536; both search methods."""

    @staticmethod
    def old_bucket(r, weights):            # the count, as slots.bucket computed it before K3
        cdf = jnp.cumsum(jnp.asarray(weights).astype(jnp.int32))
        return jnp.sum((cdf <= jnp.asarray(r).astype(jnp.int32)).astype(jnp.int32))

    @staticmethod
    def weight_cases():
        rng = np.random.default_rng(9)
        out = {"one task": np.array([S.WEIGHT_TOTAL], np.int32),
               "zeros at both ends and in a run": np.array(
                   [0, 0, 3, 0, 0, 0, 5, 1, 0, S.WEIGHT_TOTAL - 9, 0, 0], np.int32),
               "hand case": np.array([3, 0, 5, S.WEIGHT_TOTAL - 8], np.int32),
               "uniform 256": S.uniform_weights(256)}
        for P in (7, 1000, 65536):
            p = rng.random(P)
            p[rng.random(P) < 0.3] = 0.0               # about 30% zero-weight tasks
            p[0] = p[-1] = 0.0
            out["random %d with zeros" % P] = S.quantize_weights(p)
        return out

    def draws(self, w):
        cdf = np.cumsum(w.astype(np.int64))
        left = np.concatenate([[0], cdf[:-1]])         # first r of each task's interval
        right = cdf - 1                                 # last r of each task's interval
        rnd = np.random.default_rng(1).integers(0, S.WEIGHT_TOTAL, 4096)
        r = np.concatenate([[0, S.WEIGHT_TOTAL - 1], left, right, rnd])
        r = r[(r >= 0) & (r < S.WEIGHT_TOTAL)]
        return jnp.asarray(r.astype(np.uint32))

    def test_same_task_for_every_draw(self):
        report = []
        old_fn = jax.jit(jax.vmap(self.old_bucket, in_axes=(0, None)))
        for name, w in self.weight_cases().items():
            r = self.draws(w)
            # old_bucket broadcasts (chunk, P) in int32; at P=65536 and ~135k draws one vmap
            # allocates ~35 GiB, exceeding 16 GiB CPU CI runners.  Chunking preserves every
            # draw and every weight case identically with ~0.5 GiB peak.
            chunk = 2048
            old = np.concatenate([
                np.asarray(old_fn(r[i:i + chunk], w)) for i in range(0, int(r.shape[0]), chunk)
            ])
            cdf = jax.jit(S.task_cdf)(w)
            for method in ("scan_unrolled", "scan"):
                f = lambda rr, c: jnp.searchsorted(c, rr.astype(jnp.int32), side="right",
                                                   method=method).astype(jnp.int32)
                got = np.asarray(jax.jit(jax.vmap(f, in_axes=(0, None)))(r, cdf))
                self.assertTrue(np.array_equal(got, old), "%s, %s" % (name, method))
            new = np.asarray(jax.jit(jax.vmap(S.bucket_cdf, in_axes=(0, None)))(r, cdf))
            via_bucket = np.asarray(jax.jit(jax.vmap(S.bucket, in_axes=(0, None)))(r, w))
            self.assertTrue(np.array_equal(new, old), name)
            self.assertTrue(np.array_equal(via_bucket, old), name)
            zero = np.flatnonzero(w == 0)
            self.assertFalse(np.isin(new, zero).any(), "%s: a zero-weight task drawn" % name)
            report.append((name, len(w), int(r.shape[0]), int(zero.size)))
        self.assertEqual(S.SEARCH_METHOD, "scan_unrolled")
        print("\n[K3 binary search == count] (case, P, draws, zero-weight tasks): %s" % report)

    def test_sample_index_with_cdf_is_bit_identical(self):
        keys = jax.random.split(jax.random.PRNGKey(5), 8192)
        w = self.weight_cases()["random 65536 with zeros"]
        a = jax.jit(jax.vmap(S.sample_index, in_axes=(0, None)))(keys, w)
        cdf = S.task_cdf(w)
        b = jax.jit(jax.vmap(lambda k, c: S.sample_index(k, cdf=c), in_axes=(0, None)))(keys, cdf)
        old = jax.jit(jax.vmap(lambda k: (self.old_bucket(S.draw24(k), w), S.draw24(k))))(keys)
        self.assertEqual(S.bit_diff(a, b)["differing_elements"], 0)
        self.assertEqual(S.bit_diff(a, old)["differing_elements"], 0)

    def test_program_is_logarithmic(self):
        """The compiled draw no longer reads every cumulative weight: the old count compares
        against a (P,)-shaped array, the search compares scalars."""
        cdf = S.task_cdf(S.uniform_weights(65536))
        txt = jax.jit(S.bucket_cdf).lower(jnp.uint32(5), cdf).as_text()
        old = jax.jit(lambda r, c: jnp.sum((c <= r.astype(jnp.int32)).astype(jnp.int32))
                      ).lower(jnp.uint32(5), cdf).as_text()
        cmp_wide = lambda t: [l for l in t.splitlines() if "compare" in l and "65536" in l]
        self.assertEqual(cmp_wide(txt), [], "the search compares a (65536,) array")
        self.assertGreater(len(cmp_wide(old)), 0, "live control: the count must show one")


class TestBitDiff(unittest.TestCase):

    def test_signed_zero_is_a_difference(self):
        a = {"x": np.array([0.0, 1.0], np.float32)}
        b = {"x": np.array([-0.0, 1.0], np.float32)}
        d = S.bit_diff(a, b)
        self.assertEqual(d["differing_elements"], 1)
        self.assertEqual(d["max_abs"], 0.0)
        self.assertEqual(S.bit_diff(a, a)["differing_elements"], 0)


if __name__ == "__main__":
    unittest.main()
