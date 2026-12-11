"""avstat.dual -- TRANSITIONAL DUAL BOUNDARY: report t_cs and the rho-mixture together.

STATUS: ADOPTED FOR A TWO-WINDOW TRANSITION (driver's ruling, 2026-08-10).  This is not
the promotion of `mix_t_cs` to the protocol's boundary; it is the instrument that MEASURES
whether that promotion is safe, by running the incumbent and the challenger side by side on
the same data and counting the times they disagree.  `cs.py` is still untouched, and `t_cs`
is still the arbiter everywhere it has anything to say.  See STAT_PROTOCOL section 6.

------------------------------------------------------------------------------------------
THE ARBITRATION RULE, AND WHY IT IS SPLIT AT n = 5
------------------------------------------------------------------------------------------
The split is not a tuning choice.  It is read off the incumbent's own algebra: at alpha =
0.05, rho = 1, `t_cs` is unbounded for n <= 4 and first becomes finite at n = 5 (measured by
`first_finite_n`, which recomputes it rather than quoting it).  So:

    n < 5   the e-process LEADS.  Not because it is better here, but because the incumbent
            is SILENT here -- (-inf, +inf) is not a competing answer, it is the absence of
            one.  Nothing is being overruled.
    n >= 5  `t_cs` ARBITRATES, and keeps arbitrating until the two boundaries have been
            shown to agree across the transition.  The challenger is reported, and its
            disagreements are counted, but it does not decide.

------------------------------------------------------------------------------------------
THE ONE PLACE THIS MODULE MAKES A JUDGMENT CALL, SAID OUT LOUD
------------------------------------------------------------------------------------------
The ruling's promotion criterion is "zero conflicts across two windows".  Taken literally
over every time index, that criterion is UNSATISFIABLE BY CONSTRUCTION: at n < 5 the
incumbent is unbounded, so the moment the mixture excludes 0 the two "disagree", and they
will disagree every single time the new boundary does the exact job it was built to do.  A
criterion that fires on success is not a criterion.

So this module counts two DIFFERENT things and never adds them up:

    conflicts            both boundaries are FINITE at that time and their exclude-0
                         decisions differ.  This is the real disagreement, and this is the
                         number the two-window promotion criterion is about.
    silent_region_gains  the incumbent is unbounded and the mixture is finite.  EXPECTED.
                         This is the earliness the change was made for, not a conflict.

A `conflict` is therefore always a genuine contradiction between two boundaries that both
claim to know something.  That reading is recorded here rather than in a report, because a
definition that lives only in prose is a definition that drifts.

------------------------------------------------------------------------------------------
WHAT WOULD FALSIFY THE PROMOTION
------------------------------------------------------------------------------------------
Any `conflicts > 0` at all.  There is no tolerance band and no "small enough" here: the two
boundaries are estimates of the same quantity under the same alpha, so a single crossing is
evidence that one of them is wrong about a decision someone might act on.  The zero-tolerance
shape is inherited deliberately from the R1 ledger rule adopted the same day; both are
"one event stops the promotion and forces a re-characterisation", not a rate to be averaged.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .cs import CSResult, t_cs
from .cs_mix import mix_t_cs

__all__ = ["DualReport", "dual_report", "T_CS_FIRST_FINITE_N"]

# The incumbent's first finite n at (alpha=0.05, rho=1).  Named, not inlined as a bare 5,
# so the one place that has to change if the incumbent's rho is ever retuned is this line.
T_CS_FIRST_FINITE_N = 5


def _excludes_zero(lo: float, hi: float) -> Optional[bool]:
    """True/False if the interval is finite and decides; None if it is uninformative."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return bool(lo > 0.0 or hi < 0.0)


@dataclass
class DualReport:
    """Both boundaries, the per-time arbiter, and the disagreement ledger."""
    n: int
    alpha: float
    incumbent: CSResult                 # t_cs
    challenger: CSResult                # mix_t_cs
    arbiter: List[str]                  # per time: "e-process" | "t_cs"
    decision: List[Optional[bool]]      # per time: the ARBITER's exclude-0 call
    conflicts: List[int]                # 1-based n where both finite and decisions differ
    silent_region_gains: List[int]      # 1-based n where incumbent silent, challenger finite
    first_decision_n: Optional[int]     # earliest n at which the arbiter excludes 0

    @property
    def agrees(self) -> bool:
        """The two-window promotion criterion, evaluated on this one comparison."""
        return not self.conflicts

    def __str__(self) -> str:
        head = (f"[dual n={self.n} alpha={self.alpha:g}] conflicts={len(self.conflicts)} "
                f"silent_region_gains={len(self.silent_region_gains)}")
        if self.first_decision_n is None:
            return head + "  no decision"
        who = self.arbiter[self.first_decision_n - 1]
        return head + f"  first decision at n={self.first_decision_n} by {who}"


def dual_report(x: Sequence[float], alpha: float = 0.05) -> DualReport:
    """Run the incumbent and the challenger on the same stream and arbitrate per the ruling.

    Returns every number both boundaries produced.  Nothing is summarised away: the caller
    logs the whole DualReport, because the point of the transition is the COMPARISON, and a
    transition that only records the winner cannot be audited afterwards.
    """
    inc = t_cs(x, alpha=alpha)
    cha = mix_t_cs(x, alpha=alpha)
    n = inc.n
    if cha.n != n:
        raise ValueError(f"dual_report: boundaries disagree on n ({n} vs {cha.n})")

    arbiter: List[str] = []
    decision: List[Optional[bool]] = []
    conflicts: List[int] = []
    gains: List[int] = []
    first: Optional[int] = None

    for i in range(n):
        m = i + 1
        d_inc = _excludes_zero(inc.lo[i], inc.hi[i])
        d_cha = _excludes_zero(cha.lo[i], cha.hi[i])

        who = "e-process" if m < T_CS_FIRST_FINITE_N else "t_cs"
        arbiter.append(who)
        d = d_cha if who == "e-process" else d_inc
        decision.append(d)

        if d_inc is None and d_cha is not None:
            gains.append(m)
        elif d_inc is not None and d_cha is not None and d_inc != d_cha:
            conflicts.append(m)

        if first is None and d:
            first = m

    return DualReport(n=n, alpha=float(alpha), incumbent=inc, challenger=cha,
                      arbiter=arbiter, decision=decision, conflicts=conflicts,
                      silent_region_gains=gains, first_decision_n=first)
