"""startup_clock -- where a run's fixed startup cost goes, stamped segment by segment.

A run's wall clock is a fixed startup cost plus the training loop.  At the published 200k-step
caliber the fixed part was more than half of the whole, and only two of its pieces (tracing and
lowering to HLO) had ever been measured.  This module stamps the rest, on every run, from the
moment the PROCESS was created:

    process created -> package entered -> boot configured -> core imported (jax comes up here)
    -> registry loaded -> environment built -> engine entered -> algorithm built
    -> lanes initialised -> env reset compiled -> first iteration done
    -> first gradient-update iteration done -> log points (from which steady state is read)

Between the marks it attributes jax's OWN monitoring events -- the durations jax itself records
for tracing to a jaxpr, lowering to an MLIR module, backend compilation and persistent-cache
reads -- so the compile work is split by phase without wrapping, patching or re-running any
part of the compiler.

IT OBSERVES AND NEVER ACTS.  No compiled program depends on it, and no value a run computes
does.  The one behavioural difference when it is on: the engine waits for the device twice per
run (after the first iteration and after the first gradient-update iteration), so that "done"
means the results exist rather than that the work was queued.  Two waits per run, never one per
iteration.  Off with GRID_STARTUP_CLOCK=0, which removes the waits as well.

PROCESS START.  Read from /proc/self/stat (start time in clock ticks since boot) against
CLOCK_BOOTTIME, which keeps the tick resolution (10 ms at the usual 100 Hz).  /proc/stat's btime
is whole seconds and would add up to one second of error, so it is not used.  Elsewhere psutil
is tried, and failing that the start is recorded as unavailable rather than guessed.
"""
import os
import time

ENV_SWITCH = "GRID_STARTUP_CLOCK"

# jax's own duration events (recorded by jax's dispatch and compilation-cache modules), grouped into the
# four phases the report splits by.  Matched by substring so that a renamed suffix shows up as
# an UNCLASSIFIED event in the report instead of silently vanishing.
PHASES = (
    ("trace", ("jaxpr_trace_duration",)),
    ("lower", ("jaxpr_to_mlir_module_duration",)),
    ("compile", ("backend_compile_duration",)),
    ("cache_read", ("cache_retrieval_time_sec",)),
)


def _truthy(v, default=True):
    if v is None:
        return default
    return str(v).strip().lower() not in ("0", "false", "no", "off", "")


def enabled():
    return _truthy(os.environ.get(ENV_SWITCH), True)


def process_start_epoch():
    """(epoch seconds at which this process was created, how it was read)."""
    try:
        with open("/proc/self/stat") as f:
            s = f.read()
        # fields after the parenthesised command name; field 22 (starttime) is index 19 here
        start_ticks = int(s[s.rindex(")") + 2:].split()[19])
        hz = os.sysconf("SC_CLK_TCK")
        now_epoch = time.time()
        since_boot = time.clock_gettime(time.CLOCK_BOOTTIME)
        return now_epoch - (since_boot - start_ticks / float(hz)), "proc_stat_boottime"
    except Exception:
        pass
    try:
        import psutil
        return float(psutil.Process().create_time()), "psutil"
    except Exception:
        return None, "unavailable"


def _phase_of(event):
    for phase, keys in PHASES:
        if any(k in event for k in keys):
            return phase
    return None


class StartupClock:
    """One per process.  Marks are (name, epoch); events are jax's own durations."""

    def __init__(self, on=True):
        self.on = bool(on)
        self.t_proc, self.proc_source = process_start_epoch() if on else (None, "off")
        self.t_created = time.time()
        self.marks = []
        self.events = {}          # event name -> [count, total seconds]
        self.counters = {}        # jax record_event names (cache hits/misses) -> count
        self.timeline = []        # (epoch at which the event ended, phase, seconds)
        self.log_points = []      # (iteration, env steps per lane, epoch)
        self._listening = False

    # ---- recording ------------------------------------------------------------------------
    def mark(self, name):
        if self.on:
            self.marks.append((name, time.time()))

    def has_mark(self, name):
        return any(n == name for n, _ in self.marks)

    def log_point(self, it, steps, t):
        if self.on:
            self.log_points.append((int(it), int(steps), float(t)))

    def listen(self):
        """Subscribe to jax's monitoring events.  Idempotent; call only after jax is importable
        and after boot.configure() has run (importing jax earlier would freeze XLA_FLAGS)."""
        if not self.on or self._listening:
            return
        import jax.monitoring as mon
        mon.register_event_duration_secs_listener(self._on_duration)
        mon.register_event_listener(self._on_event)
        self._listening = True
        self.mark("jax_listening")

    def _on_duration(self, event, duration, *a, **kw):
        c = self.events.setdefault(event, [0, 0.0])
        c[0] += 1
        c[1] += float(duration)
        self.timeline.append((time.time(), _phase_of(event), float(duration)))

    def _on_event(self, event, *a, **kw):
        self.counters[event] = self.counters.get(event, 0) + 1

    # ---- reporting ------------------------------------------------------------------------
    def _origin(self):
        return self.t_proc if self.t_proc is not None else self.t_created

    def segments(self):
        """Consecutive mark-to-mark segments, each with the jax phase time that ENDED inside it.
        An event is attributed by its end time, so a compile straddling a mark is counted in
        the segment where it finished."""
        out = []
        prev_name, prev_t = "process_start", self._origin()
        for name, t in self.marks:
            seg = {"from": prev_name, "to": name, "wall_s": round(t - prev_t, 4)}
            for phase, _ in PHASES:
                seg[phase + "_s"] = 0.0
                seg["n_" + phase] = 0
            for te, phase, d in self.timeline:
                if phase and prev_t < te <= t:
                    seg[phase + "_s"] += d
                    seg["n_" + phase] += 1
            for phase, _ in PHASES:
                seg[phase + "_s"] = round(seg[phase + "_s"], 4)
            out.append(seg)
            prev_name, prev_t = name, t
        return out

    def snapshot(self):
        """What is known so far.  Used for the lane manifests, which are written before the
        training loop starts, so they carry the pre-loop part only."""
        if not self.on:
            return {"enabled": False, "switch": ENV_SWITCH}
        o = self._origin()
        totals = {}
        for phase, _ in PHASES:
            ds = [d for _, p, d in self.timeline if p == phase]
            totals[phase] = {"n": len(ds), "total_s": round(sum(ds), 4)}
        unclassified = {k: {"n": v[0], "total_s": round(v[1], 4)}
                        for k, v in self.events.items() if _phase_of(k) is None}
        return {
            "enabled": True,
            "switch": ENV_SWITCH,
            "process_start_source": self.proc_source,
            "process_start_epoch": self.t_proc,
            "marks_s": {n: round(t - o, 4) for n, t in self.marks},
            "segments": self.segments(),
            "jax_phase_totals": totals,
            "jax_unclassified_events": unclassified,
            "jax_event_counters": dict(self.counters),
        }

    def report(self, t_loop_start=None, steady_n=None):
        """The full record, for the RunReport and the per-lane final records.

        Steady state is read with the throughput module's OWN rule rather than a new one: the
        steady window is its last `steady_n` log samples (steady_n is what it reported), so the
        steady window begins at the log point just before the first of those samples."""
        d = self.snapshot()
        if not self.on:
            return d
        o = self._origin()
        lp = self.log_points
        d["log_points_s"] = [[it, st, round(t - o, 4)] for it, st, t in lp]
        steady = {"rule": "start of the steady window used by fps_metrics (its last "
                          "steady_n periodic samples)", "steady_n": steady_n}
        if steady_n and lp and t_loop_start is not None and 0 < int(steady_n) <= len(lp):
            k = len(lp) - int(steady_n)          # first steady sample spans lp[k-1] -> lp[k]
            t0 = t_loop_start if k == 0 else lp[k - 1][2]
            steady["window_start_s"] = round(t0 - o, 4)
            steady["window_start_iteration"] = 0 if k == 0 else lp[k - 1][0]
        d["steady"] = steady
        return d


_CLOCK = None


def current():
    """The process clock, created on first use (on or off according to GRID_STARTUP_CLOCK)."""
    global _CLOCK
    if _CLOCK is None:
        _CLOCK = StartupClock(on=enabled())
    return _CLOCK
