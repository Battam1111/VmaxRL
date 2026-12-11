"""CRN paired differences: turn two arms' per-seed scores into ONE CS input.

The observation unit of the P4 protocol is a comparison c = (env, arm_i vs
arm_j), and its increment is the per-seed difference

    D_s = R_{i,s} - R_{j,s},        s ranging over seeds run in BOTH arms.

Pairing is not cosmetic.  Writing R_{i,s} = mu_i + b_s + e_{i,s} with b_s the
seed/common-random-number effect shared by both arms,

    Var(D) = Var(R_i) + Var(R_j) - 2 Cov(R_i, R_j) = 2 sigma_e^2,

so the seed effect b_s cancels exactly and the variance reduction factor is

    VRF = ( Var(R_i) + Var(R_j) ) / Var(D)  =  1 / (1 - corr),

which is the multiplier on effective sample size the CS gets for free.  This
module computes D and reports VRF from the data instead of assuming it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np

__all__ = ["PairedDelta", "paired_delta"]


@dataclass
class PairedDelta:
    seeds: list
    delta: np.ndarray
    a: np.ndarray
    b: np.ndarray
    n: int
    mean: float
    sd_delta: float
    sd_a: float
    sd_b: float
    corr: float
    vrf: float
    unpaired_sd: float
    dropped_a: list = field(default_factory=list)
    dropped_b: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n": self.n, "seeds": self.seeds, "mean": self.mean,
            "sd_delta": self.sd_delta, "sd_a": self.sd_a, "sd_b": self.sd_b,
            "corr": self.corr, "vrf": self.vrf,
            "unpaired_sd": self.unpaired_sd,
            "dropped_a": self.dropped_a, "dropped_b": self.dropped_b,
            "notes": self.notes,
        }


def paired_delta(
    arm_a: Mapping,
    arm_b: Mapping,
    seed_order: Optional[Sequence] = None,
) -> PairedDelta:
    """Align two seed->score maps and return the paired difference D = a - b.

    arm_a, arm_b : mapping seed -> scalar score (final evaluation of one cell).
    seed_order   : the order seeds ENTER the confidence sequence.  Default is
                   ascending seed id, which is deterministic and therefore
                   replayable; it is NOT the arrival order of the original
                   campaign, and the order does matter for a stopping time
                   (not for validity).  Pass the real launch order when you
                   have it.

    Seeds present in only one arm are dropped and listed: an unpaired score
    cannot enter a paired CS without destroying the very cancellation that
    makes pairing worth doing.
    """
    ka, kb = set(arm_a), set(arm_b)
    shared = ka & kb
    if seed_order is None:
        order = sorted(shared)
    else:
        order = [s for s in seed_order if s in shared]
        missing = shared - set(order)
        if missing:
            order = order + sorted(missing)
    if not order:
        raise ValueError("paired_delta: the two arms share no seeds")

    a = np.array([float(arm_a[s]) for s in order], dtype=np.float64)
    b = np.array([float(arm_b[s]) for s in order], dtype=np.float64)
    d = a - b
    n = d.size

    def _sd(v):
        return float(np.std(v, ddof=1)) if v.size >= 2 else float("nan")

    sd_a, sd_b, sd_d = _sd(a), _sd(b), _sd(d)
    if n >= 2 and sd_a > 0 and sd_b > 0:
        corr = float(np.corrcoef(a, b)[0, 1])
    else:
        corr = float("nan")
    unpaired_var = (sd_a ** 2 + sd_b ** 2) if n >= 2 else float("nan")
    unpaired_sd = float(np.sqrt(unpaired_var)) if unpaired_var == unpaired_var else float("nan")
    vrf = float(unpaired_var / sd_d ** 2) if (sd_d and sd_d > 0) else float("inf")

    notes = []
    if n < 5:
        notes.append(
            f"n={n} paired seeds: at alpha=0.05, rho=1 the t-CS is unbounded "
            "below n=5, so no anytime-valid rejection is possible here"
        )
    if sd_d == 0.0:
        notes.append("all paired differences identical (zero spread) -- degenerate")

    return PairedDelta(
        seeds=list(order), delta=d, a=a, b=b, n=n,
        mean=float(d.mean()), sd_delta=sd_d, sd_a=sd_a, sd_b=sd_b,
        corr=corr, vrf=vrf, unpaired_sd=unpaired_sd,
        dropped_a=sorted(ka - shared), dropped_b=sorted(kb - shared),
        notes=notes,
    )
