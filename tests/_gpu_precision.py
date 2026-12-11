"""highest_off_cpu(): matrix-product precision "highest" on any backend but CPU, nothing on a CPU.

WHAT IT IS FOR.  A test that computes its expected value in ANOTHER program (its own jit, its
own numpy-side arithmetic, a reference implementation's network) and compares the number the
code under test produced against it.  On a GPU, float32 matrix products at jax's default
precision run as TF32, and which kernel a product gets depends on the program around it, so
two programs computing the same product can round apart (measured on an RTX 4090: 7.1e-5 in
the logged value loss of test_ppo_through_engine's bootstrap test, 1.3e-4 in test_ppo_cat's
value-clip check, up to 5.1e-4 in ppo_cat's recomputed statistics against purejaxrl).  Every
such test compares on a GPU through this context manager, at precision "highest", for the
same reason the contract compares gate S at "highest" on a GPU (CONTRACT.md section 9.0).
The same holds on every other non-CPU backend (a TPU's default float32 matrix-product
precision is lower still), so the rule is "everything but CPU" (controller, 2026-10-06 01:3x);
only a CPU's default is full float32.

Wrap BOTH sides: the run of the code under test and the computation of the expected value.
On a CPU the context manager does nothing, so a CPU run compiles and computes exactly what it
did without it.

Not part of the library (it lives in tests/, not src/), so it is in no program digest.
"""
import contextlib

import jax

def off_cpu():
    return jax.default_backend() != "cpu"


@contextlib.contextmanager
def highest_off_cpu():
    if off_cpu():
        with jax.default_matmul_precision("highest"):
            yield
    else:
        yield
