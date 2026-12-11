"""avstat -- anytime-valid statistics for the upstream experiment pipeline.

Reusable core for P4 protocol v0: confidence sequences that stay valid at ANY
stopping time, so a campaign may look at its comparisons whenever it likes,
stop the settled ones early, and spend the freed budget on the borderline ones.

    from avstat import paired_delta, stop_rule, t_cs, power_calc

    d = paired_delta(arm_a_scores, arm_b_scores)      # seed -> score maps
    r = stop_rule(d.delta, method="t", budget=12)     # exclude 0 => stop
    print(r)                                          # verdict / n_stop / interval

Everything here is mechanical.  Nothing decides whether a verdict MEANS
anything; that stays with the reader.

v0.2.0 adds the DISTRIBUTION half.  A mean-CS gate can only say "the average
moved"; quantile.py estimates the whole CDF with one band valid at every time
AND every quantile level, so the distribution gate finally tests distributions:

    from avstat import quantile_band
    g = quantile_band(a_stream, b_stream, t_min=64, margin=0.10)
    print(g)   # [DIFFERENT ] n=134  KS=0.4478  thr=0.4449  sup|Fa-Fb| <= 0.8926

report.py adds rliable's robust aggregates (IQM, stratified bootstrap) for the
POST-HOC report, and smallsample.py measures what each instrument actually
covers at n = 3, 5, 7, 10 so the n >= 5 floor is a measured region rather than
one number.
"""

from .cs import (
    CSResult,
    empirical_bernstein_cs,
    get_cs,
    robbins_cs,
    t_cs,
)
from .cs_mix import DEFAULT_RHO_GRID, DEFAULT_WEIGHTS, first_finite_n, mix_t_cs
from .dual import T_CS_FIRST_FINITE_N, DualReport, dual_report
from .paired import PairedDelta, paired_delta
from .power import n_drift_robbins, n_drift_t, n_floor_t, power_calc
from .quantile import (
    BandDecision,
    QuantileCSResult,
    double_stitching_radius,
    empirical_process_lil_radius,
    quantile_band,
    quantile_cs,
    zeta,
)
from .report import (
    BootstrapCI,
    DEFAULT_REPS,
    bootstrap_reps_jitter,
    equivalence_trichotomy,
    iqm,
    mean_over_tasks,
    paired_diff_bootstrap_ci,
    stratified_bootstrap_ci,
    trim_mean,
)
from .smallsample import (
    HONEST_REGION,
    HONEST_REGION_PROVENANCE,
    Routing,
    agreement,
    measure_honest_region,
    route,
)
from .stopping import StopDecision, equivalence_rule, stop_rule

__version__ = "0.3.0"

__all__ = [
    "CSResult", "robbins_cs", "empirical_bernstein_cs", "t_cs", "get_cs",
    "PairedDelta", "paired_delta",
    "StopDecision", "stop_rule", "equivalence_rule",
    "power_calc", "n_drift_robbins", "n_drift_t", "n_floor_t",
    # v0.2.0 -- quantile / distribution
    "QuantileCSResult", "BandDecision", "quantile_cs", "quantile_band",
    "empirical_process_lil_radius", "double_stitching_radius", "zeta",
    # v0.2.0 -- report layer (rliable interop)
    "BootstrapCI", "DEFAULT_REPS", "iqm", "trim_mean", "mean_over_tasks",
    "stratified_bootstrap_ci", "paired_diff_bootstrap_ci",
    "equivalence_trichotomy", "bootstrap_reps_jitter",
    # v0.2.0 -- small-sample honest region
    "HONEST_REGION", "HONEST_REGION_PROVENANCE", "Routing", "route",
    "agreement", "measure_honest_region",
    # v0.3.0 -- the rho-mixture challenger and the transitional dual boundary.
    # Exported because it is now in service under the two-window transition; the
    # arbiter is still t_cs wherever t_cs has anything to say (see dual.py).
    "mix_t_cs", "first_finite_n", "DEFAULT_RHO_GRID", "DEFAULT_WEIGHTS",
    "DualReport", "dual_report", "T_CS_FIRST_FINITE_N",
    "__version__",
]
