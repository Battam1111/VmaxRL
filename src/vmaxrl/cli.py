#!/usr/bin/env python
"""
cli.py -- CLI over the universal core (packaged; began as the campaign's grid_train.py).
Canonical here since 2026-10-05: edit HERE; its md5 is pinned in the engine sync tool.

This file used to BE the trainer.  It is now a thin deployment layer: it parses the
campaign's flags, looks up an AlgoAdapter and an EnvAdapter in the EXPLICITLY populated
registry, builds the FILING_STANDARD sink, and calls core.engine.run.  Every line of
algorithm and simulator logic moved behind the two adapter contracts; what is left here is
naming, filing and the protocol eval -- i.e. exactly the deployment-specific part the
contract says must NOT live in the core.

The CLI surface is ADDITIVE on purpose: equiv_gate_t1.py and the upstream CI gate drive
this file by flags, and a gate you have to edit to keep running is not a gate.  Every flag
below still means what it meant; --algo's default moved (see below) and --adapter is new.

NO ALGORITHM IS NAMED IN THIS FILE (2026-08-04).  It used to test `args.algo ==
"tac_kappa"` in five places to decide which hyperparameters to pass, how to name a
checkpoint, and which flags the protocol eval needs.  That hardcoded one lab's family into
the product.  Each of those tests now asks the ADAPTER what it accepts -- `algo.hp_schema()`
is the contract's own self-description -- and the CLI simply offers a superset of
hyperparameters that each family takes what it declares from.  The strings a run produces
are unchanged for every family (the tier-1 gate compares them to the digit); what changed
is that adding a family no longer means editing this file.

  --algo NAME               any REGISTERED algo (default sac).  Not an argparse choices
                            list: the registry's own lookup miss names what IS registered,
                            and a hardcoded list here would silently exclude --adapter's.
  --adapter M               (repeatable) import an out-of-tree adapter module -- a module
                            name or a .py path -- and call its register().  This is how a
                            family that does not ship with the core enters the registry;
                            the campaign's own tac_kappa comes in this way
                            (private_adapters/tac_kappa_adapter.py).  Recorded in the run
                            manifest, because registration you cannot audit from a
                            manifest is the thing CORE_API section 2 forbids.
  --env-family brax         second environment family (playground is the default)
  --explore-scales a,b,c    a traced, NON-DOSE lane axis (see core/algos.py)
  --report-json PATH        write the RunReport

OUTPUT (unchanged): per lane, in --results-root,
  <cid>.manifest.json  <cid>.DONE  <cid>.summ.txt  <cid>.train.log
  <cid>.eval_det.json  <cid>.eval_mean.json   ckpt/<cid>/<stem>_final.pkl
  cid = {env}_{algo}a{alpha}_s{seed}_gridv1, alpha dot-free (0.01 -> 0p01).
  A run with a log_std_max other than 2.0 writes no .eval_mean.json (see eval_modes).
"""
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))   # the package dir
# DEPLOYMENT PATH, NOT A PACKAGE CONSTANT (see the GRID_BENCH_DIR note in algos.py).
# The bundled `ref/` fallback is unchanged; what is gone is the box-specific default.
_BENCH_DIR = os.environ.get('GRID_BENCH_DIR', '')
if not os.path.isdir(_BENCH_DIR):
    _alt = os.path.join(_THIS_DIR, 'ref')
    if os.path.isdir(_alt):
        _BENCH_DIR = _alt
if _BENCH_DIR:
    os.environ['GRID_BENCH_DIR'] = _BENCH_DIR
    if _BENCH_DIR not in sys.path:
        sys.path.insert(0, _BENCH_DIR)

# startup stamps (startup_clock.py): jax-free, so it may come before boot
from . import startup_clock as _startup_clock   # noqa: E402
_startup_clock.current().mark("cli_entered")

# engine startup environment -- MUST run before anything imports jax (see core/boot.py)
from . import boot as _boot                      # noqa: E402
_BOOT = _boot.configure(bench_dir=_BENCH_DIR)
_startup_clock.current().mark("boot_configured")

import argparse
import glob
import hashlib
import json
import math
import subprocess
import time

_T0 = time.time()

from . import ENGINE_VERSION                     # noqa: E402
from . import registry, engine                   # noqa: E402
from .api import LaneSpec, RunCfg, TRACED      # noqa: E402
from .sinks import FilingSink, _wpickle         # noqa: E402
_startup_clock.current().mark("core_imported")
_startup_clock.current().listen()

GRID_TAG = "gridv1"
CODE_FILES = ["bench_algos.py", "fast2/train_fc2.py", "eval_bench.py"]
CORE_FILES = ["cli.py", "engine.py", "algos.py", "envs.py",
              "api.py", "sinks.py", "registry.py", "version.py",
              "algos_sac.py", "startup_clock.py", "exe_reuse.py",
              "slots.py", "envs_taskpool.py", "_vendor/jaxued_maze.py",
              "algos_ppo_cat.py", "session.py"]


def alpha_tag(a):
    """0.01 -> '0p01'.  Dot-free so a cell id never collides with the '<cid>.<suffix>'
    filing convention (os.path.splitext / harvest globbing)."""
    return ("%g" % float(a)).replace(".", "p").replace("-", "m")


def cell_id_for(env_id, algo, alpha, seed):
    return "%s_%sa%s_s%d_%s" % (env_id, algo, alpha_tag(alpha), int(seed), GRID_TAG)


def make_cell_ids(env_id, algo, lane_list):
    """A DUPLICATE (seed, hp) lane is legal -- it is the identical-twin control that
    isolates float-order noise from a systematic bias -- so repeats get a _l<k> suffix
    instead of silently clobbering each other's artifacts."""
    base = [cell_id_for(env_id, algo, h.get("kl_alpha", 0.0), s) for s, h in lane_list]
    seen = {}
    for b in base:
        seen[b] = seen.get(b, 0) + 1
    return [("%s_l%d" % (b, k)) if seen[b] > 1 else b for k, b in enumerate(base)]


def derive_stem(env_id, algo, seed, dual, readout, target_kappa, cov_rank, hp):
    """Reproduce train_fc2's ckpt stem for the v1 config surface, so tooling that expects
    `<stem>_final.pkl` inside ckpt/<cid>/ keeps working.

    `hp` is the hyperparameter dict the ADAPTER actually accepted (see main): a suffix is
    appended only for a knob the family declared, so a family that has no `dual` gets the
    bare `<env>_<algo>_s<seed>` stem it always got.  That test replaces `algo ==
    "tac_kappa"`, and produces the identical string for every existing family."""
    if "target_kappa" in hp and abs(float(target_kappa) - 2.3) > 1e-9:
        stem = "%s_%s_k%s_s%d" % (env_id, algo,
                                  ("%.1f" % float(target_kappa)).replace(".", ""), int(seed))
    else:
        stem = "%s_%s_s%d" % (env_id, algo, int(seed))
    if "dual" in hp and dual == "kl_reg":
        stem += "_klreg"
        if int(cov_rank) > 0:
            stem += "_covr%d" % int(cov_rank)
    if "readout" in hp and readout == "tent":
        stem += "_tent"
    if "readout" in hp and readout == "tri":
        stem += "_tri"
    return stem


def code_md5():
    out = {}
    for rel in CODE_FILES:
        try:
            out[rel] = hashlib.md5(open(os.path.join(_BENCH_DIR, rel), "rb").read()).hexdigest()
        except Exception as e:
            out[rel] = "unreadable:%r" % e
    for rel in CORE_FILES:
        try:
            out[rel] = hashlib.md5(open(os.path.join(_THIS_DIR, rel), "rb").read()).hexdigest()
        except Exception as e:
            out[rel] = "unreadable:%r" % e
    return out


class _StemSink(FilingSink):
    """FilingSink whose final/mid ckpt filenames follow the reference stem convention."""

    def __init__(self, *a, **kw):
        self.stems = kw.pop("stems", None) or {}
        super().__init__(*a, **kw)

    def lane_ckpt(self, lane, tag, state):
        if self.dump_dir and tag.startswith("it"):
            return super().lane_ckpt(lane, tag, state)
        d = os.path.join(self.root, "ckpt", self.lane_name(lane))
        os.makedirs(d, exist_ok=True)
        _wpickle(os.path.join(d, "%s_%s.pkl"
                              % (self.stems.get(lane, self.lane_name(lane)), tag)), state)


def _eval_flags(args, hp):
    """The extra flags the PROTECTED eval_bench.py needs to rebuild the same policy.
    They exist only for a family that declared these knobs -- same test as derive_stem,
    same output as the `algo != "tac_kappa"` guard it replaces."""
    if "dual" not in hp:
        return []
    return ["--dual", args.dual,
            "--readout", ("tent" if args.readout == "tri" else args.readout),
            "--cov-rank", str(args.cov_rank), "--kl-floor", "%g" % args.kl_floor]


# The protected eval_bench.py rebuilds the actor through the reference's make_algo, whose
# log_std clip ceiling is the constant 2.0; its mean action integrates tanh(mu + std * eps)
# with that clip, so for a run trained with another log_std_max it would score a different
# policy.  Such a run gets the deterministic eval (tanh(mu) does not depend on the clip) and
# no mean_action eval, and its lane manifests say so (work order IA1, ruling r1).
EVAL_MODES = (("deterministic", ".eval_det.json"), ("mean_action", ".eval_mean.json"))
REF_LOG_STD_MAX = 2.0


def eval_modes(hp):
    """(modes, reason): the eval_bench.py modes to run after training, and why mean_action is
    left out ("" when it is not).  Unset or an explicit 2.0 runs both modes, as before."""
    v = hp.get("log_std_max")
    if v is None or float(v) == REF_LOG_STD_MAX:
        return EVAL_MODES, ""
    return EVAL_MODES[:1], ("log_std_max=%r is not %r, the clip ceiling the protected "
                            "eval_bench.py rebuilds the actor with" % (v, REF_LOG_STD_MAX))


def resolved_compute_dtype(algo, hp):
    """The compute_dtype the run trains with, as a value, never "unset" (work order BD1,
    ruling r1 item 3): the hp's own value when the run sets one, else the family's default.
    For a family that forwards compute_dtype to its make_algo (sac) that default is read off
    make_algo's signature, so sac's is algos_sac.DEFAULT_COMPUTE_DTYPE; the other builtin
    families (ppo, ppo_cat, td3, dqn) treat an unset hp as "float32" (algos_ppo.compute_dtype_of).
    A family whose schema has no compute_dtype gets "undeclared": its precision is its own."""
    if "compute_dtype" not in algo.hp_schema():
        return "undeclared"
    v = hp.get("compute_dtype")
    if v is None and "compute_dtype" in getattr(algo, "_make_algo_keys", ()):
        import inspect
        p = inspect.signature(algo._math().make_algo).parameters.get("compute_dtype")
        if p is not None and p.default is not inspect.Parameter.empty:
            v = p.default
    return "float32" if v is None else v


def compute_dtype_record(algo, hp, eval_on, eval_every):
    """The manifest's two precision fields, train and eval, resolved (work order BD1, ruling
    r1 items 2 and 3).  eval has one entry per evaluator the CLI runs: `eval_bench`, the
    protocol eval after training (the .eval_det/.eval_mean.json files and the summ line),
    which rebuilds the actor through the reference's make_algo and so always runs the
    float32 forward pass; and `engine_eval`, the engine's in-run eval every --eval-every
    steps (the eval_* fields of the lane log), which acts through the trained family itself
    and so runs the training precision.  An evaluator the run does not use reads "not_run"."""
    train = resolved_compute_dtype(algo, hp)
    return dict(compute_dtype_train=train,
                compute_dtype_eval=dict(eval_bench="float32" if eval_on else "not_run",
                                        engine_eval=train if eval_every > 0 else "not_run"))


def load_adapters(specs):
    """Import each --adapter and call its register().  A module NAME goes through the
    normal import system; a path ending in .py is loaded from that file.  Failure is loud
    and immediate: a run that silently continued without the family it was told to load
    would fail later, in the registry, with a much worse message."""
    import importlib
    import importlib.util
    loaded = []
    for spec in specs:
        if spec.endswith(".py"):
            p = os.path.abspath(spec)
            if not os.path.exists(p):
                raise SystemExit("--adapter %s: no such file" % p)
            name = os.path.splitext(os.path.basename(p))[0]
            s = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(s)
            sys.modules[name] = mod
            s.loader.exec_module(mod)
            origin = p
        else:
            mod = importlib.import_module(spec)
            origin = getattr(mod, "__file__", spec)
        if not hasattr(mod, "register"):
            raise SystemExit("--adapter %s: module has no register()" % spec)
        mod.register()
        loaded.append({"spec": spec, "module": mod.__name__, "origin": origin,
                       "md5": hashlib.md5(open(origin, "rb").read()).hexdigest()
                              if os.path.exists(origin) else "unreadable"})
    return loaded


def main():
    ap = argparse.ArgumentParser(description="grid CLI over the universal core")
    ap.add_argument("--env", required=True)
    ap.add_argument("--env-family", default="playground", help="playground | brax")
    ap.add_argument("--algo", default="sac",
                    help="any REGISTERED algo name (see --adapter). No choices list: the "
                         "registry's lookup miss already names what IS registered, and a "
                         "list here would exclude every out-of-tree family by definition.")
    ap.add_argument("--adapter", action="append", default=[], metavar="MODULE_OR_PATH",
                    help="repeatable: import an out-of-tree adapter module and call its "
                         "register(). E.g. --adapter private_adapters/tac_kappa_adapter.py")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--alphas", default="0.01", help="kl_alpha doses (a kl_reg dual)")
    ap.add_argument("--explore-scales", default="",
                    help="TRACED NON-DOSE lane axis: per-lane exploration noise scale. "
                         "1.0 is bit-identical to the reference sampler.")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--utd", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--eval-episodes", type=int, default=8,
                    help="in-run monitor eval width per column per lane")
    ap.add_argument("--dual", default="kl_reg")
    ap.add_argument("--kl-direction", default="haar", choices=["fwd", "rev", "haar"])
    ap.add_argument("--readout", default="tri", choices=["cos", "tent", "tri"])
    ap.add_argument("--cov-rank", type=int, default=0)
    ap.add_argument("--kl-floor", type=float, default=1.0)
    ap.add_argument("--target-kappa", type=float, default=2.3)
    ap.add_argument("--kappa-floor", type=float, default=1.6)
    ap.add_argument("--target-ent-offset", type=float, default=1.0)
    ap.add_argument("--target-entropy", type=float, default=None)
    ap.add_argument("--init-alpha", type=float, default=None,
                    help="SAC: the temperature's starting value (> 0; unset = 1.0, the "
                         "reference's); the learned log-temperature starts at its log")
    ap.add_argument("--log-std-max", type=float, default=None,
                    help="SAC: upper end of the actor's log_std clip (> -20; unset = 2.0, "
                         "the reference's); the lower end stays -20")
    ap.add_argument("--freeze-alpha", action="store_true", default=None,
                    help="SAC: never update the temperature; it stays at --init-alpha "
                         "(unset: tuned automatically, the reference's)")
    ap.add_argument("--gym-backend", default="mjx", choices=["mjx", "generalized"])
    ap.add_argument("--brax-backend", default="mjx")
    ap.add_argument("--brax-ep-len", type=int, default=1000)
    ap.add_argument("--results-root", default=os.path.join(_THIS_DIR, "results_grid_dev"))
    ap.add_argument("--wave", default="GRID_DEV")
    ap.add_argument("--ckpt-policy", default="mid_final",
                    choices=["mid_final", "final", "none"])
    ap.add_argument("--force-traced-alpha", action="store_true")
    ap.add_argument("--dump-iters", default="")
    ap.add_argument("--dump-dir", default="")
    ap.add_argument("--no-eval-bench", action="store_true")
    ap.add_argument("--log-every-iters", type=int, default=10)
    ap.add_argument("--allow-existing", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--report-json", default="")
    ap.add_argument("--preview", action="store_true",
                    help="print the full lane expansion and exit without launching "
                         "(F-35: a dangerous expansion's zero-cost preview)")
    ap.add_argument("--no-reuse-executables", action="store_true",
                    help="compile every program the ordinary way instead of loading the "
                         "executable a previous start stored (reuse is on by default; see "
                         "exe_reuse.py)")
    ap.add_argument("--reuse-executables", action="store_true",
                    help="reuse is on by default; this flag is still accepted so that older "
                         "command lines keep working")
    ap.add_argument("--reuse-executables-dir", default="",
                    help="where the executables are kept (default: $GRID_EXE_REUSE_DIR, else "
                         "next to the persistent compilation cache)")
    args = ap.parse_args()
    if args.no_reuse_executables and (args.reuse_executables or args.reuse_executables_dir):
        ap.error("--no-reuse-executables contradicts --reuse-executables / "
                 "--reuse-executables-dir")

    # ---- EXPLICIT registration (CORE_API section 2) ---------------------------------
    reg = registry.load_builtins()
    adapters = load_adapters(args.adapter)
    _startup_clock.current().mark("registry_loaded")
    if adapters:
        reg["algos"] = registry.algos()
    print("[registry] algos=%s envs=%s%s%s"
          % (reg["algos"], reg["envs"],
             ("  adapters=%s" % [a["spec"] for a in adapters]) if adapters else "",
             ("  unavailable=%s" % reg["unavailable"]) if reg["unavailable"] else ""))

    # ---- the adapter declares what it takes; the CLI offers a superset ---------------
    # This replaces every `args.algo == "tac_kappa"` test in this file.  hp_schema() is
    # the contract's own self-description (core/api.py), so the CLI never has to know a
    # family by name to know which of its flags mean anything to it.
    algo = registry.get_algo(args.algo)
    schema = algo.hp_schema()
    # work order IA1: refuse a meaningless value, or a family that does not take the option,
    # before anything is allocated (make_algo refuses the value too, later, at build)
    for flag, key, ok, rule in (
            ("--init-alpha", "init_alpha", lambda x: math.isfinite(x) and x > 0.0,
             "a finite number > 0"),
            ("--log-std-max", "log_std_max", lambda x: math.isfinite(x) and x > -20.0,
             "a finite number > -20 (the lower end of the log_std clip)"),
            ("--freeze-alpha", "freeze_alpha", lambda x: x is True, "a flag")):
        v = getattr(args, key)
        if v is None:
            continue
        if key not in schema:
            ap.error("%s: algo %r does not take %s" % (flag, args.algo, key))
        if not ok(v):
            ap.error("%s must be %s, got %r" % (flag, rule, v))

    def offer(**kw):
        """Keep only the hyperparameters this family declared."""
        return {k: v for k, v in kw.items() if k in schema}

    hp = offer(target_ent_offset=args.target_ent_offset, target_kappa=args.target_kappa,
               dual=args.dual, kappa_floor=args.kappa_floor, cov_rank=args.cov_rank,
               kl_floor=args.kl_floor, readout=args.readout,
               kl_direction=args.kl_direction)

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    escales = [float(x) for x in args.explore_scales.split(",") if x.strip()]

    grid = {}
    if schema.get("kl_alpha") == TRACED:
        hp["kl_alpha"] = alphas[0]
        grid["kl_alpha"] = alphas
    if escales:
        grid["explore_scale"] = escales
    lanes = LaneSpec(seeds=seeds, traced_hp_grid=grid)
    lane_list = lanes.lanes()
    L = len(lane_list)
    if L == 0:
        raise SystemExit("empty lane set")

    # F-35: print the FULL expansion (every lane, the projected fan-out, the pre-check
    # inputs) before anything is allocated, and stop here when --preview is given.
    # NOTE: cleanrl's rule is that the zero-cost preview is the DEFAULT; flipping the
    # default here would change the launch contract of campaigns that are already in
    # flight, so this wave stages it as opt-in and leaves the default flip as a separate,
    # deliberate decision (see MERGE_MANIFEST.md S6).
    print("=" * 78)
    print("LANE EXPANSION PREVIEW: %d lanes x %d envs = %d environments, %d steps/lane"
          % (L, args.envs, L * args.envs, args.steps))
    for _k, (_s, _hp) in enumerate(lane_list):
        print("  k=%-3d seed=%-6d %s" % (_k, _s, _hp if _hp else "(no traced axis)"))
    print("=" * 78)
    if getattr(args, "preview", False):
        raise SystemExit("--preview given: nothing was launched (F-35 dry run).")

    R = os.path.abspath(args.results_root)
    os.makedirs(R, exist_ok=True)
    cids = make_cell_ids(args.env, args.algo, lane_list)
    stems = {k: derive_stem(args.env, args.algo, lane_list[k][0], args.dual,
                            args.readout, args.target_kappa, args.cov_rank, hp)
             for k in range(L)}
    if os.path.basename(R) == "fleet_final":
        print("!" * 78)
        print("WRITING INTO THE CAMPAIGN RESULTS ROOT (%s). append-only rules apply." % R)
        print("!" * 78)

    tag = "[%s-%s]" % (args.env, args.algo)
    sink = _StemSink(R, {k: cids[k] for k in range(L)}, engine_ver=ENGINE_VERSION,
                     tag_line=lambda k: tag,
                     eval_tag_line=lambda k: "[EVAL %s-%s]" % (args.env, args.algo),
                     append_only=not args.allow_existing,
                     dump_dir=args.dump_dir, stems=stems)

    env = registry.get_env(
        args.env_family,
        **(dict(env_id=args.env, gym_backend=args.gym_backend)
           if args.env_family == "playground"
           else dict(env_id=args.env, backend=args.brax_backend, ep_len=args.brax_ep_len)))
    _startup_clock.current().mark("env_built")

    if args.target_entropy is not None and "target_entropy" in schema:
        hp["target_entropy"] = args.target_entropy
    # work order IA1: only when given, so an unset flag leaves hp, the config hash and the
    # program exactly as before (validated above, right after the schema is read)
    if args.init_alpha is not None:
        hp["init_alpha"] = args.init_alpha
    if args.log_std_max is not None:
        hp["log_std_max"] = args.log_std_max
    if args.freeze_alpha is not None:
        hp["freeze_alpha"] = True
    # attribution arm: thread the dose as a TRACED scalar even when it does not vary, so
    # the traced-vs-static cost can be priced.  Never a math change (tier-1 TRACED = 0).
    if args.force_traced_alpha and schema.get("kl_alpha") == TRACED:
        hp["_force_axes"] = ("kl_alpha",)

    cfg = RunCfg(total_steps=args.steps, n_envs_per_lane=args.envs, utd=args.utd,
                 eval_every=args.eval_every, eval_episodes=args.eval_episodes,
                 ckpt_policy=args.ckpt_policy, log_every_iters=args.log_every_iters,
                 allow_cpu=args.allow_cpu,
                 dump_iters=tuple(int(x) for x in args.dump_iters.split(",") if x.strip()))

    eval_on = not args.no_eval_bench and args.env_family == "playground"
    modes, skip_mean = eval_modes(hp)
    # recorded only when the mean_action eval is left out, so every other manifest is as before
    skip_rec = (dict(eval_mean_action_skipped="mean_action eval skipped: " + skip_mean)
                if eval_on and skip_mean else {})
    report = engine.run(algo, env, lanes, cfg, sink, hp=hp,
                        log_name="engine.log",
                        extra_manifest=dict(
                            wave=args.wave, kind=GRID_TAG, cell_id_map=cids,
                            stem_map=stems, code_md5=code_md5(),
                            train_flags=sys.argv[1:], eval_flags=_eval_flags(args, hp),
                            force_traced_alpha=bool(args.force_traced_alpha),
                            adapters=adapters,
                            engine_boot=_BOOT, **skip_rec,
                            **compute_dtype_record(algo, hp, eval_on, args.eval_every)),
                        exe_reuse=(False if args.no_reuse_executables
                                   else (args.reuse_executables_dir or True)))

    # ---- per-lane protocol eval through the PROTECTED eval_bench.py -------------------
    if eval_on:
        ef = _eval_flags(args, hp)
        for k in range(L):
            final = os.path.join(R, "ckpt", cids[k], stems[k] + "_final.pkl")
            if not os.path.exists(final):
                hits = sorted(glob.glob(os.path.join(R, "ckpt", cids[k], "*_final.pkl")))
                final = hits[0] if hits else ""
            if not final:
                print("[eval] lane %d: no final ckpt, skipped" % k)
                continue
            if skip_mean:
                print("[eval] lane %d mean_action skipped: %s" % (k, skip_mean))
            for mode, suf in modes:
                out = os.path.join(R, cids[k] + suf)
                cmd = [sys.executable, "eval_bench.py", "--ckpt", final, "--env", args.env,
                       "--algo", args.algo, "--mode", mode, "--episodes",
                       str(args.episodes), "--out", out] + ef
                print("[eval] lane %d %s" % (k, mode))
                rc = subprocess.call(cmd, cwd=_BENCH_DIR)
                if rc != 0:
                    print("[eval] lane %d %s FAILED rc=%d" % (k, mode, rc))

    # ---- summ lines + finalise --------------------------------------------------------
    def rj(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return {}

    for k in range(L):
        det = rj(os.path.join(R, cids[k] + ".eval_det.json"))
        mea = {} if skip_rec else rj(os.path.join(R, cids[k] + ".eval_mean.json"))
        dm, mm = det.get("mean", float("nan")), mea.get("mean", float("nan"))
        ss = (mea.get("spread_summary") or det.get("spread_summary") or {})
        kap = ss.get("mean") if ss.get("kind") == "kappa" else None
        try:
            dma = "%.3f" % abs(float(dm) - float(mm))
        except Exception:
            dma = "n/a"
        line = ("%-34s kind=%-9s env=%-13s seed=%d  algo=%-9s det=%.2f  mean_action=%.2f  "
                "|det-ma|=%s  final_kappa=%s  [%s]"
                % (cids[k], GRID_TAG, args.env, lane_list[k][0], args.algo, dm, mm, dma,
                   ("%.3f" % kap) if isinstance(kap, (int, float)) else "n/a",
                   " ".join("%s=%s" % kv for kv in sorted(lane_list[k][1].items()))))
        sink.lane_final(k, dict(report.lanes[k], _summ_line=line,
                                eval_det_mean=dm, eval_mean_mean=mm,
                                engine_version=ENGINE_VERSION))
        print(line)

    report.timing["proc_wall_s"] = time.time() - _T0
    report.notes.append("engine_boot=%s" % _BOOT)
    rp = args.report_json or os.path.join(R, "RunReport.json")
    with open(rp, "w") as f:
        json.dump(report.to_dict(), f, indent=2, default=str)
    t = report.throughput
    print("\n[RunReport] engine=%s lanes=%d | steady/lane=%s steady/grid=%s | "
          "loop/lane=%s | proc/lane=%s"
          % (report.engine_version, report.n_lanes, t.get("steady_lane_fps"),
             t.get("steady_grid_fps"), t.get("loop_lane_fps"), t.get("proc_lane_fps")))
    if t.get("consistency_violations"):
        print("[RunReport] !! %s" % t["consistency_violations"])
    print("[RunReport] %s" % rp)


if __name__ == '__main__':
    main()
