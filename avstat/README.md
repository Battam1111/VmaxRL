# avstat v0.2.0 — anytime-valid statistics for the upstream pipeline

> **Not carried by the public tree.** This README names two files the package itself does
> not carry: `results_index.jsonl`, the campaign index the calibration study reads, and
> `testlog_server_linux.txt`, the Linux run of the test suite. Each **does not ship with
> the public tree**: both are internal measurement records kept in the private repository.
> The names are kept rather than removed, because a study and a log that cannot be named
> are numbers without a caliber.

A reusable library for experiments that stay valid **at any stopping time**: look at a
comparison whenever you like, stop the settled ones early, spend the freed budget on the
borderline ones. Plus the calibration study that measures what it is worth on the real
campaign archive, and where it stops being trustworthy.

Pure CPU, numpy only (no scipy, no jax). Nothing here touches the server or a GPU.

**What v0.2.0 adds.** v0.1.0 estimated a **mean**. A gate built on it can only say "the
average moved", so a change that reshapes the distribution while holding the mean (a
fatter p99 step time, a bimodal return, a tail that grew while the body shrank) walked
straight through a component we were calling a *distribution gate*. That was a naming
error, and sec. 6 is the repair: `quantile_band` compares whole empirical CDFs against a
band valid at every time **and** every quantile level. Measured: it catches a change of
law that preserves both mean and variance **100%** of the time while the mean CS catches
it **2%** of the time (sec. 6.3). Sec. 7 adds rliable's robust aggregates for the
post-hoc report with the division of labour written down, and sec. 8 replaces the
single-point `n >= 5` floor with a measured region.

```
avstat/         the library
  cs.py         robbins_cs, empirical_bernstein_cs, t_cs          (mean, anytime-valid)
  paired.py     paired_delta        (CRN paired differences + variance-reduction diagnostics)
  stopping.py   stop_rule           (exclude-0 => stop; budget exhausted => UNDECIDED)
                equivalence_rule    (CS fits inside +/- margin => EQUIVALENT)
  power.py      power_calc          (seeds needed for a target power; n_floor / n_drift / n_power)
  quantile.py   quantile_cs         (CS for the p-quantile)                        [v0.2.0]
                quantile_band       (THE DISTRIBUTION GATE: two streams, whole CDFs)
  report.py     iqm, stratified_bootstrap_ci, paired_diff_bootstrap_ci             [v0.2.0]
                equivalence_trichotomy      (rliable interop -- POST-HOC only)
  smallsample.py HONEST_REGION, route, agreement   (what covers what at n=3..10)   [v0.2.0]
tests/          Monte-Carlo unit tests; run_all.py runs them all
calib/          the calibration study against results_index.jsonl
```

Quick use:

```python
import sys; sys.path.insert(0, ".../infra/core/avstat")
from avstat import paired_delta, stop_rule, power_calc

d = paired_delta(arm_a_scores, arm_b_scores)     # two {seed: score} maps
r = stop_rule(d.delta, method="t", budget=12)    # walk the seeds, stop when the CS clears 0
print(r)     # [UNDECIDED] n=12 (budget)  CS=(-1.012, +1.063)  point=+0.0123

# the equivalence reading of the same sequence, same alpha:
e = equivalence_rule(d.delta, margin=1.0, budget=12)   # EQUIVALENT / DIFFERENT / UNDECIDED

power_calc(effect=0.75, sigma=1.0, method="t")["n_power"]   # -> 29 seeds
```

v0.2.0, the distribution half:

```python
from avstat import quantile_band, quantile_cs, route, stratified_bootstrap_ci

# THE DISTRIBUTION GATE. t_min is required: it declares, before the data, the
# sample size at which you want the band tightest.
g = quantile_band(a_stream, b_stream, t_min=64, margin=0.10)
print(g)   # [DIFFERENT ] n=134  KS=0.4478  thr=0.4449  sup|Fa-Fb| <= 0.8926

# one quantile, continuously monitored (p99 step time, latency, ...)
q = quantile_cs(stream, p=0.99, t_min=64)
q.final()   # (lo, hi); +inf when the band runs off the end of the sample, which
            # is the honest small-t report rather than an extrapolation

# which instrument is admissible at this sample size, and on what evidence
print(route(7))   # n=7: use cs  [measured OK; NO published evidence at this n]

# the POST-HOC report (rliable's IQM + stratified bootstrap). Not a stopping rule:
ci = stratified_bootstrap_ci(scores)   # scores is (runs x tasks); anytime_valid=False
```

## 1. What each confidence sequence assumes, and what it costs

| | assumption | null coverage, Gaussian | seeds to 80% power at 1.0 sd |
|---|---|---|---|
| `robbins_cs` | sigma-sub-Gaussian, **sigma known a priori** | 0.0288 | 14 |
| `t_cs` | Gaussian increments, variance unknown | 0.0328 | 18 |
| `empirical_bernstein_cs` | observations in a **known box** | 0.0003 | 82 (box ±7 sd) |
| *naive z, peeked every step* | — | **0.4770** | 8 |
| *Robbins with plug-in sigma* | — | **0.2765** | — |

All at alpha = 0.05, monitored at every step, N = 4000 runs, T = 400
(`tests/test_cs_coverage.py`). The last two rows are why the library exists and why
`robbins_cs` refuses to estimate its own sigma.

Centering is checked separately at `mu != 0` (part D, `mu = 3.0`, `sigma = 2.0`,
N = 2000), because null coverage at 0 cannot see a centering bug:
`robbins_cs` **0.0295**, `t_cs` **0.0320**, `empirical_bernstein_cs` **0.0000**
(band 0.0646). Re-measured 2026-08-04; an earlier report quoted 0.0280 / 0.0285 for the
first two, which no longer matched the code.

**`empirical_bernstein_cs`'s variance penalty is now falsifiable.** Every EB number in
this file is 0.0000: the estimator is so conservative on ordinary data that deleting its
entire `sum v_i * psi_i` term left the whole suite green, i.e. nothing was testing it.
Part E4 gates it in the one regime where it bites, observations sitting on the box edges
where the variance proxy is maximal: two-point `+/-1` on box `[-1, 1]`, shipped EB
**0.0020** vs the penalty-deleted mutant **0.2035** (band 0.0646). The gate asserts both
that the shipped form holds and that the mutant breaks.

Price of anytime-validity vs a fixed-sample z-test: **1.8x to 2.3x the seeds** for
`t_cs` / `robbins_cs`, 5x to 10x for `empirical_bernstein_cs`.

## 2. Two defects the stress tests found and how they were fixed

Both were in `t_cs`, both found by running non-Gaussian increments through it, neither
visible from the formula alone.

**(a) Ties read as sigma = 0.** A zero-spread sample collapses the interval to a point,
and the running intersection makes that collapse permanent. Fixed by reporting
`(-inf, +inf)` at zero-spread times. This is validity-preserving for free (widening any
CS_m can only shrink the escape event that alpha bounds) and forfeits only rejections
that were artifacts of ties. It matters: two envs in that archive (`BallInCup`,
`CartpoleSwingupSparse`) have every logged eval episode equal to 0.
Measured: spike-law ever-escape **0.8973 -> 0.0717**, Gaussian control unchanged at 0.0327.

**(b) Catastrophic cancellation in the scatter.** `V_n = sum x^2 - n*xbar^2` loses its
significant digits when the mean is large next to the spread. Fixed by the shifted-data
form `V_n = sum y^2 - n*ybar^2` with `y = x - x_1`, which is also exact on ties.
Measured relative error against the exact two-pass `V` (`tests/test_cs_coverage.py`
part E1):

| data | textbook `V` | shifted `V` |
|---|---|---|
| `N(0,1)` | 4.3e-16 | 3.9e-15 |
| gym_humanoid-ish `4000 +/- 500` | 5.6e-14 | 3.5e-16 |
| `1e6 + N(0,1)` | **1.6e-03** | 2.2e-16 |
| `1e8 + N(0,1)` | **2.9e+00** | 1.7e-15 |

**Attribution, corrected 2026-08-04.** These two were reported in the other order, with
the **0.8973 -> 0.0717** spike-law gain credited to the shifted form. That credit was
wrong. Decomposed on the same sample (part C2, all four arms printed):

| `V` form | tie rule | spike-law ever-escape |
|---|---|---|
| textbook | off | 0.8973 |
| shifted | off | 0.8973 |
| textbook | on | 0.0717 |
| shifted | on | 0.0717 (shipped) |

The shifted form contributes **0.0000** there; the tie rule contributes **0.8257**, all
of it. The spike law never exercised the cancellation because its values sit at O(1).
The shifted form is load-bearing on a different axis (the table above), and part E1 gates
both directions: the shifted form must stay at machine precision *and* the textbook form
must still break somewhere, so that test cannot go quietly vacuous.

A third defect was in the *documentation*, not the code: `n_drift` was described as a
hard floor. It is not (a lucky path crosses far earlier: at 0.5 sd, `n_drift` = 45 while
the earliest of 1500 realisations stopped at n = 5). `n_floor_t` is the real floor and is
now a separate function. `power_calc` also claimed in a comment to count only
sign-correct stops without doing so; it now does.

## 3. Calibration against the campaign archive

Two studies: a **replay** (real-data null coverage, effect sizes, CRN) and a **tail check**
(return-distribution shape against the CS assumptions).

Source: the campaign's `results_index.jsonl`, 462 rows.

> **The calibration study is not in this release.** It reads that 462-row campaign index,
> which is internal measurement data, so the scripts cannot run for anyone outside the
> building and shipping them would hand you a study that fails on its first line. The
> package and its test suite below are self-contained and DO run on a fresh clone. What the
> calibration found is reported here in full, including the parts that went against us.

### 3.1 Two schema decisions that change the answer

- **Training length is part of the arm.** `variant_params["steps"]` is the requested
  argument and is unreliable (`h1-run/l002/s42` records `steps=2000000` while
  `last_step=10000384`). The arm key uses `last_step` bucketed to 0.5M. Without this a
  2M run and a 10M run of the same variant and seed collide.
- **(arm, seed) is not unique.** 55 groups are *exact repeats*: same bench, env, algo,
  variant, step bucket **and seed**, rerun in a different wave. They are replicates, not
  duplicates, and they are the archive's only direct measurement of same-seed run-to-run
  noise, so they are averaged for the score and kept separately as null draws.

After that: 175 arms, 366 distinct cells, **median 2 seeds per arm, max 5**,
191 comparisons with >= 3 shared seeds (median 3, only 4 with 5).

**191 vs 189.** The replay covers all 191. The two statistics that divide by `sd(D)`,
the standardized effect size (sec. 3.4) and the CRN correlation (sec. 3.5), are undefined
on the 2 comparisons where every shared seed produced the identical difference, so those
quote **189**. The drop used to be silent; the script now prints the count and the
reason on both lines.

### 3.2 The replay result

**`t_cs` would have stopped 0 of 191 comparisons — and could not have stopped any.**
The structural floor `n_floor_t(0.05, 1) = 5`: below 5 observations the interval is
infinite, whatever the seeds say. **187/191 (98%) of historical comparisons sit below
that floor.** This is a property of the archive's seed budget, not of the estimator.

`robbins_cs` with an env-prior sigma did claim 61 verdicts, at stop times 1, 2 and 3 —
i.e. bought entirely by the assumed sigma. Applying the same env-prior recipe to true
nulls built from the same arms rejects **13.35%** of them (nominal 5%), and **14.25%**
on the non-degenerate N4b variant. Those 61 verdicts are artifacts of an under-estimated
sigma and should not be used. (Earlier drafts wrote 13.2% in one place and 13.4% in
another for this same N4 number. It is 0.1335, as printed by the replay study.)

The naive alternative — a fixed-level paired z checked at every seed — would have
claimed 90 of 191, with a measured false-positive rate of **0.22 to 0.36** on real
true-null data at stream length 5, rising to **0.49** at length 40.

### 3.3 Coverage on real data (four null constructions, none synthetic)

| construction | length | `t_cs` | robbins, external sigma | robbins, in-sample | EB | naive z |
|---|---|---|---|---|---|---|
| N1 same-config reruns | 5 | 0.0015 | 0.0540 | 0.0260 | 0.0000 | 0.3605 |
| N2 arm vs seed-permutation *(sum-zero)* | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2825 |
| N2b arm vs resampled partner | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3640 |
| N3 bootstrap from N1 | 10 | 0.0080 | **0.0930** | 0.0150 | 0.0000 | 0.4315 |
| N3 | 20 | 0.0110 | **0.0785** | 0.0240 | 0.0000 | 0.4485 |
| N3 | 40 | 0.0170 | **0.1005** | 0.0475 | 0.0000 | 0.4930 |
| N4 env-prior sigma recipe *(sum-zero)* | 5 | 0.0000 | **0.1335** | 0.0000 | 0.0000 | 0.2184 |
| N4b same recipe, resampled partner | 5 | 0.0000 | **0.1425** | 0.0000 | 0.0000 | 0.2251 |

Band = alpha + 3 se = 0.065. `t_cs` and `empirical_bernstein_cs` hold on real noise;
`robbins_cs` does not, at any sigma tried.

**Read N2 and N4 with their asterisk.** Both pair an arm against a *permutation* of
itself, so every stream sums to exactly zero and its running mean is pinned to 0 at full
length: a 0.0000 there is partly the construction talking, not only the estimator. They
are kept, being the honest same-arm null, but on their own they are **not** coverage
evidence. N2b and N4b are the companions that repair it: the partner is resampled with
replacement instead of permuted, so the stream is free to drift and a false rejection is
actually possible. `run_null` now prints the sum-zero share of every construction
(N2/N4 = 100%, N2b = 5%, N4b = 21%, N1/N3 = 0%) so the caveat travels with the number.
The conclusion survives the repair and gets stronger: the env-prior robbins recipe
rejects **0.1425** of non-degenerate true nulls, worse than the 0.1335 the degenerate
construction showed.

The "in-sample sigma" column looks acceptable here purely by luck: on real heavy-tailed
data the in-sample sd is often inflated by an outlier. The same plug-in gives **0.2765**
on Gaussian increments. Neither number is a guarantee.

### 3.4 How under-seeded the campaign was

Standardized paired effect `|mean(D)|/sd(D)` across 191 comparisons: p25 = 0.41,
**median 0.77**, p75 = 1.29. At the median effect, `t_cs` needs **28 seeds** for 80%
power. Median budget available: **3**. Roughly an order of magnitude short.

| effect (sd) | `t_cs` n | `robbins` n | fixed-z n | price |
|---|---|---|---|---|
| 0.25 | 259 | 248 | 126 | 2.06x |
| 0.50 | 61 | 56 | 32 | 1.91x |
| 0.75 | 29 | 25 | 14 | 2.07x |
| 1.00 | 18 | 14 | 8 | 2.25x |
| 1.50 | 11 | 7 | 4 | 2.75x |

### 3.5 The CRN dividend is not there yet

Median `corr(arm_i, arm_j)` across shared seeds: **-0.094**. Median variance-reduction
factor: **0.94x** — pairing by seed id currently buys nothing.

Why: the archive's own exact reruns show **same-seed rerun CV 0.337 vs between-seed CV
0.281** (ratio 1.20). Re-running the *same* seed moves the score about as much as
changing the seed does, so there is no shared per-seed component to cancel. These runs
were not executed under common random numbers and the index carries no CRN flag.

What it would be worth if it were there (`tests/test_paired.py`, at a 0.5-sd effect,
40-seed budget): with a seed-share of 0.9, paired reaches a verdict on 27.1% of
comparisons vs 3.9% unpaired — a 7x difference. Measured VRF tracks 1/(1-corr) to within
7%. **Deterministic re-runs are a prerequisite for the pairing dividend, not a nicety.**

## 4. Honest boundary — where the real distributions break the assumptions

Measured by the tail check described in section 3.

**Episode level.** 402 cells with a full eval summary. Gaussian reference at 100
episodes: `E[(max-mean)/sd] ~ 2.37`. Observed p50 = 1.86 but **p90 = 4.90, max = 8.79**;
18.4% of cells exceed 1.5x the Gaussian expectation. The worst are sparse-reward cells
(`AcrobotSwingupSparse`: mean 0.38, sd 2.69, max 22) — near-Bernoulli returns, exactly
the "spike" law that broke `t_cs` before fix (a).

**Seed level** (the increments the CS actually eats — 366 mirrored same-config
differences): skewness 0 by construction, **excess kurtosis +41.3**, Jarque-Bera 25999
against a 5% critical value of 5.99. Not Gaussian. The shape is leptokurtic: `P(|z|>1.96)`
= 0.016 (0.3x Gaussian, a *thin* shoulder) but `P(|z|>3.29)` = 0.016 (**16.4x** Gaussian),
largest `|z|` = 7.9 where a Gaussian pool of 366 would reach 3.4.

**So why does `t_cs` still hold its level on real nulls?** Because it fails on *skew*,
not on symmetric heavy tails. Unit-test evidence: symmetric `t_3` gives 0.0220 (fine),
skewed lognormal gives **0.2683** (broken). The real pooled null is symmetric by
exchangeability of two reruns; an individual comparison need not be. Skew is a checkable
per-comparison property, not a leap of faith.

**Boundedness for `empirical_bernstein_cs`.** A ±8 sd box is the narrowest that the
existing data does not already violate. Cost at a 1.0-sd effect: 95 seeds (±8 sd) or 135
(±12 sd), against 18 for `t_cs`. Defensible boxes come from the env's own observed return
range, listed by the tail check.

**Where the noise lives.** In units of the env's typical score:

| source | n | median | p90 |
|---|---|---|---|
| eval noise (se of the 100-episode mean) | 402 | 0.055 | 0.191 |
| same-seed rerun sd (training nondeterminism) | 55 | 0.285 | 0.753 |
| between-seed sd | 79 | 0.272 | 1.490 |

Eval noise is 5x smaller than same-seed rerun noise. **More eval episodes cannot buy a
decision; only more runs can.**

## 5. Recommendations for protocol v0

1. **Default to `t_cs`.** It needs no sigma, which dissolves the protocol's open
   `[to-calibrate]` question about the sigma-hat convention (sec. 2) rather than answering
   it. It held its level on every real-data null tested.
2. **Do not use `robbins_cs` without an externally justified sigma.** On this archive no
   such sigma existed; the plausible-looking env-prior recipe rejects 13.35% of true
   nulls (14.25% on the non-degenerate N4b variant).
3. **Budget at least 5 seeds per comparison, and plan for ~28** at the archive's median
   effect size. Below 5 the answer is structurally "undecided" and no amount of looking
   changes that. `power_calc` sizes this per comparison.
4. **Make reruns deterministic** before claiming a CRN dividend. Today re-running a seed
   is as noisy as changing it.
5. **Reach for `empirical_bernstein_cs` only as a last resort**, when a comparison's
   differences look skewed *and* a defensible box exists, accepting roughly 5x the seeds
   (95 at 1.0 sd for the narrowest box this archive does not already violate, against 18
   for `t_cs`). This recommendation is deliberately weaker than it was. EB's measured
   coverage is 0.0000 on every real-data null tried, which is not reassurance but a
   symptom: at these stream lengths it sits so far inside its own guarantee that it is
   barely a measurement, and until part E4 no test in this package could have noticed its
   variance penalty going missing. Treat an EB verdict as a claim about the box you chose
   at least as much as about the data.
6. **Sec. 4.5's 二级等价闸 asks an equivalence question, so use `equivalence_rule`,
   not `stop_rule`.** A CS answers both readings with one alpha: it excludes 0 (a
   difference) or fits inside ±margin (equivalence). Its n=6 clears the n_floor of 5 by a
   single observation, so a verdict is *possible* but only for a large effect; the
   section's own "功效诚实声明" is correct and this calibration supports it — n=6 is a
   smoke-level check, not a decision. Measured false-equivalence rate with the true
   effect sitting exactly on the margin: 0.0120 at a nominal 0.05.

## 6. The distribution gate (v0.2.0)

`tests/test_quantile.py`, 22 gated checks.

### 6.1 What it is

Two radii are ported from Howard & Ramdas, *Sequential estimation of quantiles*
(arXiv:1906.09712), as implemented in confseq's `src/confseq/uniform_boundaries.h`. Both
are transcriptions; the numbers below are the only reason to trust them.

| | radius in quantile space | tuning constants | sup-over-x (KS) reading |
|---|---|---|---|
| `empirical_process_lil_radius` (Thm 2) | **constant** in `p` | `t_min`, `A` | yes: this *is* a sequential KS band |
| `double_stitching_radius` (Thm 3) | **varies**, tighter in the tails | `t_opt`, `delta`, `s`, `eta` | **refused** |

The refusal is deliberate. A sup over `x` needs a radius that does not depend on the
quantile level; double stitching's does, and combining them is a statement this package
has no citation for. It is offered for a **fixed** quantile, which is what confseq's own
`demo/quantiles.py` does, and that is where it earns its keep: at `t = 1000`,
`t_opt = 100` it is **6.8x tighter than the constant-radius band at p = 0.99** and 3.2x
at p = 0.01 (the asymmetry is real; the bound's `c = (1-2p)/3` term is not symmetric).
For a p99 step-time gate that is the useful direction.

`t_min` is a **required argument with no default**, like `robbins_cs`'s `sigma` and
`empirical_bernstein_cs`'s `bounds`. It declares where you want the band tightest and
must be fixed before the data. It is not a formality: at `t = 1000` the radius moves
`0.0858 -> 0.0766` (−10.7%) as `t_min` goes 1 → 1000, and is `+inf` below `t_min`.

### 6.2 The radius is right, and the test can tell

Uniform(0,1) streams, so the KS statistic against the true CDF is exact. N = 2000 runs,
T = 200 steps, `t_min = 10`, monitored at **every** step, band = `alpha + 3se` = 0.0646:

| radius scale | 1.00 | 0.80 | 0.70 | 0.60 | 0.50 | 0.40 |
|---|---|---|---|---|---|---|
| ever-escape | **0.0000** | 0.0075 | 0.0450 | **0.1610** | 0.4545 | 0.8670 |

The gate asserts both directions: the shipped radius holds, **and** the 0.6x mutant
breaks. The shipped radius carries roughly **1.4x slack** over the smallest radius this
Monte Carlo still accepts.

That slack has a consequence worth stating, because it cost a test: **an off-by-one in
the order-statistic index is invisible to coverage** (p = 0.5 ever-escape is 0.0000 both
for the shipped index and for one shifted inward). A simulated index test would have been
a test that cannot fail, the same trap part E4 caught in `empirical_bernstein_cs`. The
indices are therefore gated **exactly** instead, against a brute-force enumeration of the
band's own exclusion rule: 0 mismatches in 20000 random `(t, p, r)` triples. One
characterised edge, recorded rather than left to be rediscovered: when `t*(p-r)` is
exactly an integer the transcribed `floor(t(p-r)+1)` is one order statistic tighter than
the strict inversion `ceil(t(p-r))` (t=100, p=0.5, r=0.2 gives 31 vs 30). It is
unreachable in practice because `r` involves `sqrt` and `log` and is generically
irrational, and 0 of the 20000 triples hit it.

**`A = 0.85` is confirmed, not inherited.** Sweeping A over 0.72 … 1.50 (re-solving the
tuning constant `C` for each) puts the optimum at A ≈ 0.90–0.95 and A = 0.85 within
**0.9%** of it, on an objective whose full sweep spans 15%. `C` itself is checked two
ways: it solves its own defining equation to 1.5e-13, and an independent 2-D grid scan
over `(C, eta)`, with no bisection, lands within 1%.

### 6.3 The capability claim, measured

Arm A is `N(0,1)`. Arm B is a two-point `±1` law: **same mean, same variance**, different
distribution (KS distance ≈ 0.34). N = 200 runs, T = 600, `t_min = 32`, band 0.0962:

| arm B | distribution gate | median stop | mean CS |
|---|---|---|---|
| `N(0,1)` (H0: same law) | 0.0000 | n/a | 0.0450 |
| two-point `±1` | **1.0000** | n = 199 | **0.0200** |

The mean CS is not broken on the second row: it is **blind by construction**, there
being no mean difference to find. That is the capability the phrase "distribution gate"
was previously claiming without having. All three rows are gated, including the last one:
if the mean CS ever starts detecting this case, the demonstration is not showing a new
capability and the suite says so.

`quantile_band` returns three verdicts, not two: `different`, `equivalent` (the whole-CDF
distance is certified below a pre-declared `margin`, which the same band gives for free),
and `undecided`, never to be read as "the distributions are the same".

**On F-14 (differences, not overlapping error bars).** In CDF space the two readings
coincide here, because the radii are deterministic and additive: "the bands are disjoint
at `x`" *is* "the difference exceeds `r_a + r_b`". The trap is real in **value** space,
where the per-quantile intervals are order statistics and their disjointness is strictly
weaker. Measured over 120 shifted-mean pairs: the CDF-space criterion fires alone **55**
times, the value-space criterion fires alone **0** times. So the per-quantile intervals
are returned for *localisation* only and the verdict is always the CDF-space statistic.

## 7. Report layer: rliable interop (v0.2.0)

`tests/test_report.py`, 17 gated checks.

### 7.1 The division of labour: read this before using either

| | rliable | avstat |
|---|---|---|
| **when** | post-hoc, after the runs are finished | in flight, while runs arrive |
| **what** | robust summary of a (runs × tasks) score matrix | a decision at a stopping time |
| **interval** | fixed-sample percentile bootstrap CI | confidence sequence |
| **valid for** | **one** look, at a sample size fixed in advance | **any** number of looks, any stopping time |
| **price** | narrower | ~2x the seeds (sec. 1) |

Credit where it is due: the IQM and the stratified bootstrap are Agarwal et al.,
*Deep Reinforcement Learning at the Edge of the Statistical Precipice*, NeurIPS 2021
(arXiv:2108.13264), and this module is a numpy re-implementation of their estimators, not
an invention. What is **not** borrowed is the decision philosophy: their sec. 2 Remark
declines significance tests on principle, and a gate must return a bit, so the estimator
is taken and the philosophy is not.

**Why the split matters, measured.** 400 true-null streams, nominal alpha 0.05: one look
at n = 40 gives a **0.0575** error rate; peeking at every n from 3 to 40 gives
**0.5625**. Every `BootstrapCI` therefore carries `anytime_valid=False`.

### 7.2 Four corrections applied to the source

1. **`reps`.** rliable defaults to 50000 in `get_interval_estimates` and 2000 in
   `create_performance_profile`, two orders of magnitude apart with no stated reason.
   Neither is inherited. `DEFAULT_REPS = 16000` is set from the fitted law
   `jitter ≈ C/sqrt(reps)` (fitted exponents −0.498 / −0.450 / −0.523 against the
   theoretical −0.5), with `C = 0.80` the worst over three score-matrix shapes, a 1%
   tolerance, and a 2x margin. **This gate has already refused two values**: the first
   draft inherited 2000 and failed at 0.0178, the second tried 8000 and failed at 0.0119.
   The margin exists because the jitter estimator's own noise (~18% at 16 seeds) will
   otherwise flip a threshold-crossing gate on re-measurement.
2. **RNG.** rliable's `StratifiedBootstrap.update_indices` accepts a `random_state` and
   then calls the **global** `np.random.choice`. Everything here takes an explicit
   `np.random.Generator`; the test sets `np.random.seed()` to three different values and
   asserts the interval does not move.
3. **Overlap.** The decision entry point is `paired_diff_bootstrap_ci`, which resamples
   both arms with the **same** indices. Measured over 300 CRN-paired arm pairs (true
   difference −0.30, seed sd 1.0, within-seed sd 0.15): the marginal CIs overlap while
   the difference CI excludes 0 in **98.3%** of cases. Reading two error bars against
   each other throws away a real verdict almost every time.
4. **Dichotomy.** `equivalence_trichotomy(lo, hi, delta)` returns one of `worse` /
   `equivalent` / `better` / `insufficient` against a **pre-declared** margin. Intervals
   touching `±delta` exactly resolve to the conservative side.

### 7.3 One finding that falls out of the trim convention

`iqm` uses scipy's (and rliable's) convention: cut `int(0.25*n)` from each end. At
**n = 3 that is zero**, so the IQM *is* the arithmetic mean, bit for bit. A 3-seed
campaign reporting IQM for robustness has bought nothing; the trimming switches on at
n ≥ 4.

## 8. The honest region: what actually covers what at n = 3 … 10 (v0.2.0)

`tests/test_smallsample.py`, 17 gated checks. This is F-19, and it is a **formal
challenge to this package's own `n >= 5` floor**.

`n_floor_t = 5` is structural and correct as far as it goes: below 5 the t-CS is
unbounded whatever the data. But rliable's sec. 4.1 Figure 6 reports percentile CIs good
"for as few as N = 10 runs" and anti-conservative at N = 3, which leaves n = 5…9 an
**unendorsed strip that nobody's published evidence covers**, exactly where this
pipeline has been standing. `HONEST_REGION` replaces the single number with a measured
table; `tests/test_smallsample.py` re-runs the Monte Carlo and fails on drift, so the
constant cannot wander away from its evidence.

Nominal coverage 0.95, n_mc = 2000, one task (the shape a per-comparison decision has):

| law | n | bootstrap (mean) | bootstrap (IQM) | t_cs at n | zero-width frac |
|---|---|---|---|---|---|
| gaussian | 3 | 0.7725 | 0.7730 | 1.0000 *(interval is infinite)* | 0.0000 |
| gaussian | 5 | 0.8305 | 0.8895 | 0.9995 | 0.0000 |
| gaussian | 7 | 0.8725 | 0.9165 | 0.9915 | 0.0000 |
| gaussian | 10 | 0.9075 | 0.9430 | 0.9935 | 0.0000 |
| t3 | 10 | 0.8850 | 0.9295 | 0.9925 | 0.0000 |
| spike | 5 | *1.0000* | *1.0000* | 1.0000 | **0.9050** |
| lognormal | 5 | 0.7280 | n/a | 0.9730 | 0.0000 |
| lognormal | 7 | 0.7705 | n/a | **0.9115** | 0.0000 |
| lognormal | 10 | 0.8065 | n/a | **0.8770** | 0.0000 |

Four things to read off it, all gated:

- **rliable's N = 3 warning reproduces, and it is large**: 0.7725 against a nominal 0.95.
- **The N = 10 endorsement does not transfer to our shape.** At n = 10 with one task the
  bootstrap covers 0.9075; with **10 tasks** the same construction reaches 0.9280
  (IQM 0.9320). rliable's endorsement was established on a many-task IQM, and a
  per-comparison decision here is a single `(env, arm-pair)` cell. That is a scope
  difference, not a contradiction, which is why `n_tasks` is a dimension of the study
  rather than a detail. It is also why the router marks the bootstrap at n ≥ 10 as
  admissible for the **report** and never as the gate.
- **The spike rows are degenerate, not covering.** 90% of those intervals have exactly
  zero width, so `1.0000` is the construction talking. Reported next to the coverage so
  the caveat cannot be separated from the number: the same correction sec. 3.3 already
  had to make once for the sum-zero nulls.
- **Under skew, nothing in the tested set holds.** At n = 10 on lognormal increments the
  t-CS covers 0.8770 and the bootstrap 0.8065. So `n >= 5` is not merely unendorsed, it
  is **measurably insufficient for a skewed comparison**, a stronger and less
  comfortable statement than F-19 asked for, so it is gated rather than narrated. Skew is
  a checkable per-comparison property (sec. 4), and `route(n, law=...)` surfaces the
  warning.

### 8.1 The routing rule

| n | decision instrument | published evidence at this n? | cross-check |
|---|---|---|---|
| `n < n_floor_t` (= 5) | **none**: no anytime-valid verdict exists | no | n/a |
| 5 ≤ n < 10 | CS only | **no** (the unendorsed strip) | n/a |
| n ≥ 10 | CS decides; bootstrap may be **reported** | yes | **required** |

`route()` keeps "did *our* measurement show the instrument holding" and "does anyone's
*published* evidence cover this n" as two separate fields, because an earlier draft
conflated them into one `endorsed` flag and printed `endorsed=True` directly above a note
calling the same n unendorsed. In the overlap zone `agreement()` asserts the two
intervals intersect: two intervals for the same quantity that do not intersect is an
implementation bug or a violated assumption, **not** a statistical event.

## 9. Reproducing

```bash
cd .../infra/core/avstat
python tests/run_all.py            # 7 test scripts, 124 gated checks, ~225 s wall
                                   # exit 0 iff all pass AND every script reported
                                   # a non-empty roster of evaluated checks
```

The two calibration studies took ~7 s and ~6 s respectively on the same machine; they need
the campaign index and are not part of this release (section 3).

**Cross-platform check (2026-08-05).** The whole suite was run on two different
interpreters (Windows / CPython 3.13.3 and Linux / CPython 3.11.15 / numpy 2.4.6) and
the two logs are **byte-identical apart from wall-time lines**: all 124 gated checks and
every printed Monte-Carlo number reproduce exactly. That covers the `HONEST_REGION` drift
gate, so the shipped table is not an artifact of one machine. Logs:
`fleet/staging/infra/exwave/avstat_ex09/testlog_v0.2.0_124checks.txt` and
`testlog_server_linux.txt`.

Every number in this file is printed by one of those three commands. Nothing was
transcribed from a previous run.

**Constants not computed by the script that uses them** (the complete list, so "nothing
transcribed" is not read more broadly than it holds):

| where | constant | source | status |
|---|---|---|---|
| the tail check | `N_EVAL_EPISODES = 100` | EXPERIMENT_PROTOCOL / STAT_PROTOCOL.md sec. 4.5 | a protocol fact, not a measurement; wrong if the eval budget ever changes |
| the tail check | `T_CS_N_AT_1SD` | used to be the literal `18`, copied by hand from `tests/test_power.py` | **fixed 2026-08-04**: now `power_calc(effect=1.0, sigma=1.0, method="t")["n_power"]`, so it cannot drift from the row it quotes |
| the calibration loader | `INDEX` | used to be a hard-coded absolute path to one developer's Desktop | **fixed 2026-08-05**: `resolve_index()` tries `$AVSTAT_INDEX`, then a walk up from the file, then the cwd, and RAISES listing every path it tried rather than silently reading the wrong archive. Verified from three different working directories |
| the calibration loader | `STEP_BUCKET_M = 0.5` | a declared schema choice (sec. 3.1) | a decision, not a transcription |
| the replay study | `MIN_SHARED = 3` | a declared inclusion rule | a decision, not a transcription |
| `avstat/quantile.py` | `A = 0.85` | confseq's default for the Thm 2 bound | **measured near-optimal** (within 0.9% of the sweep minimum, sec. 6.2), not inherited on faith |
| `avstat/quantile.py` | `delta=0.5, s=1.4, eta=2` | confseq's defaults for the Thm 3 bound | **transcribed, not derived.** They are shape parameters of a bound this package uses only for fixed-quantile statements; the shape claim they produce is gated (sec. 6.1) but the specific values are not independently justified here |
| `avstat/quantile.py` | `t_min` / `t_opt` | (no source) | **no default, required argument.** A pre-registration, not a constant |
| `avstat/report.py` | `DEFAULT_REPS = 16000` | (no source) | **derived**: fitted `C/sqrt(reps)` law + 1% reproducibility tolerance + 2x margin (sec. 7.2). Re-derived and gated on every test run |
| `avstat/report.py` | 1% jitter tolerance | (no source) | a **declaration** with a stated rationale (reproducibility across bootstrap seeds), not a measurement |
| `avstat/smallsample.py` | `STUDY_REPS = 2000` | (no source) | **derived**: coverage is measured insensitive to reps (worst spread 0.0060 over a 16x sweep, inside its own MC noise 0.0252), so the study need not pay `DEFAULT_REPS`. Gated in part S3 |
| `avstat/smallsample.py` | `N_BOOTSTRAP_ENDORSED = 10` | rliable arXiv:2108.13264 sec. 4.1 Figure 6 caption | a **citation**, labelled as such everywhere it is used. Our own measurement at that n disagrees for the one-task shape and rides alongside it (sec. 8) |
| `avstat/smallsample.py` | `HONEST_REGION` | (no source) | a **measured table**; `measure_honest_region()` reproduces it and part S1 fails on drift |

An earlier version of this note listed two of these and missed `T_CS_N_AT_1SD`.
