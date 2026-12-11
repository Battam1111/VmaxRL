"""core.sinks -- ArtifactSink implementations (CORE_API section 4).

  LocalDirSink   the default: one directory, JSON + pkl, nothing deployment-specific.
  FilingSink     the FILING_STANDARD five-piece layout used by the upstream research
                 pipeline, as an ADAPTER on top of
                 LocalDirSink.  It lives here rather than in the core proper because the
                 contract says so: the filing standard is a deployment's convention, not
                 the engine's.

WRITE RESILIENCE is the sink's obligation, not the contract's.  Both sinks stage every
write to a temp file on the SAME filesystem and os.replace() it into position, so a reader
never sees a half-written artifact, and an ENOSPC leaves the previous good file intact.
The shared /code volume on this box oscillates full, so this is not hypothetical.
`lane_final` landing IS lane completion -- it is written last, after the ckpt and the
manifest update, for exactly that reason.
"""
import datetime
import errno
import json
import os
import pickle
import time


def _atomic_write(path, write_fn, retries=3, backoff=1.5):
    """Stage next to the target (same filesystem, so replace is atomic), then move in.
    ENOSPC is retried: on the shared volume it is usually transient."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, ".%s.tmp%d" % (os.path.basename(path), os.getpid()))
    last = None
    for i in range(retries):
        try:
            with open(tmp, "wb") as f:
                write_fn(f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            return True
        except OSError as e:
            last = e
            try:
                os.unlink(tmp)
            except OSError:
                pass
            if e.errno != errno.ENOSPC or i == retries - 1:
                break
            time.sleep(backoff ** i)
    raise IOError("could not write %s: %r" % (path, last))


def _wjson(path, obj):
    _atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2, default=str).encode()))


def _wpickle(path, obj):
    _atomic_write(path, lambda f: pickle.dump(obj, f))


# ======================================================================================
class LocalDirSink:
    """Default sink: <root>/lane<k>.{manifest.json,log.jsonl,final.json} + ckpt/lane<k>/."""

    def __init__(self, root, lane_ids=None, engine_ver="", dump_dir=""):
        self.root = os.path.abspath(root)
        self.lane_ids = lane_ids or {}
        self.engine_ver = engine_ver
        self.dump_dir = os.path.abspath(dump_dir) if dump_dir else ""
        os.makedirs(self.root, exist_ok=True)
        self._logs = {}
        self._last_hb = 0.0

    def lane_name(self, lane):
        return self.lane_ids.get(lane, "lane%d" % lane)

    def _p(self, lane, suffix):
        return os.path.join(self.root, self.lane_name(lane) + suffix)

    # ---- contract -------------------------------------------------------------------
    def lane_manifest(self, lane, cfg_hash, host, engine_ver, extra=None):
        m = dict(lane=lane, lane_id=self.lane_name(lane), cfg_hash=cfg_hash, host=host,
                 engine_version=engine_ver, written_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        if extra:
            m.update(extra)
        _wjson(self._p(lane, ".manifest.json"), m)

    def lane_log(self, lane, step, metrics):
        p = self._p(lane, ".log.jsonl")
        fh = self._logs.get(lane)
        if fh is None:
            fh = self._logs[lane] = open(p, "a", buffering=1)
        fh.write(json.dumps(dict(step=int(step), **metrics), default=str) + "\n")

    def lane_ckpt(self, lane, tag, state):
        if self.dump_dir and tag.startswith("it"):
            # gate ladder dumps: flat, lane-indexed, in the dump dir the gate reads
            os.makedirs(self.dump_dir, exist_ok=True)
            _wpickle(os.path.join(self.dump_dir, "lane%d_%s.pkl" % (lane, tag)), state)
            return
        d = os.path.join(self.root, "ckpt", self.lane_name(lane))
        os.makedirs(d, exist_ok=True)
        _wpickle(os.path.join(d, "%s_%s.pkl" % (self.lane_name(lane), tag)), state)

    def run_log_path(self, name):
        return os.path.join(self.root, name)

    def lane_final(self, lane, eval_report):
        _wjson(self._p(lane, ".final.json"), eval_report)

    def heartbeat(self, progress):
        # contract requires <= 120 s cadence; the engine calls at cfg.heartbeat_s
        #
        # KEY NAMES ARE PART OF THE CONTRACT.  The deadman watchdog (CORE_API section 5)
        # reads `updated_epoch` (numeric) and `updated_at` (ISO); this sink used to write
        # only `unix` / `at`, so the watchdog fell back to file mtime -- which works until
        # the heartbeat is written through a path that does not bump mtime, and which
        # cannot be cross-checked against the writer's own clock.  The fix belongs HERE,
        # on the contract side, not in the watchdog's alias table: a sink that speaks the
        # documented key names needs no special case in its monitor.
        #
        # `updated_at` carries an explicit UTC offset (2026-08-04T16:14:10+08:00).  A bare
        # local-time ISO string is unusable to a reader in another zone, and the watchdog
        # now REFUSES timezone-less ISO rather than guessing (see watchdog W-2).
        # `unix` / `at` are kept so that anything already parsing them keeps working.
        self._last_hb = time.time()
        stamp = datetime.datetime.fromtimestamp(self._last_hb).astimezone()
        _wjson(os.path.join(self.root, "HEARTBEAT.json"),
               dict(pid=os.getpid(), at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    unix=self._last_hb,
                    updated_epoch=self._last_hb,
                    updated_at=stamp.isoformat(timespec="seconds"),
                    engine_version=self.engine_ver, **progress))

    def close(self):
        for fh in self._logs.values():
            try:
                fh.close()
            except Exception:
                pass
        self._logs.clear()


# ======================================================================================
class FilingSink(LocalDirSink):
    """FILING_STANDARD five-piece (an upstream deployment convention):
    <cid>.manifest.json / .DONE / .summ.txt /
    .train.log / ckpt/<cid>/.  A deployment adapter, deliberately outside the core.

    The train.log is written in the REFERENCE line format (the same `[env-algo] step=...`
    shape train_fc2 emits) so every existing parser -- summ builders, phase diagnostics,
    fps_metrics -- keeps working against a grid lane without modification.
    """

    def __init__(self, root, lane_ids, engine_ver="", tag_line=None, eval_tag_line=None,
                 append_only=True, dump_dir=""):
        super().__init__(root, lane_ids, engine_ver, dump_dir=dump_dir)
        self.tag_line = tag_line or (lambda lane: "[grid]")
        self.eval_tag_line = eval_tag_line or (lambda lane: "[EVAL grid]")
        self._train_logs = {}
        if append_only:
            self._refuse_existing()

    def _refuse_existing(self):
        clash = []
        for lane, cid in self.lane_ids.items():
            for suf in (".manifest.json", ".DONE", ".summ.txt", ".train.log"):
                if os.path.exists(os.path.join(self.root, cid + suf)):
                    clash.append(cid + suf)
        if clash:
            raise SystemExit("APPEND-ONLY REFUSAL: %d artifact(s) already exist, e.g. %s"
                             % (len(clash), clash[:4]))

    def train_log(self, lane):
        fh = self._train_logs.get(lane)
        if fh is None:
            fh = self._train_logs[lane] = open(
                os.path.join(self.root, self.lane_name(lane) + ".train.log"),
                "a", buffering=1)
        return fh

    def lane_log(self, lane, step, metrics):
        super().lane_log(lane, step, metrics)
        line = metrics.pop("_line", None)
        if line is not None:
            self.train_log(lane).write(line + "\n")

    def lane_final(self, lane, eval_report):
        super().lane_final(lane, eval_report)
        summ = eval_report.get("_summ_line")
        if summ:
            _atomic_write(self._p(lane, ".summ.txt"), lambda f: f.write((summ + "\n").encode()))
        # DONE is written LAST: its existence is the completion predicate downstream
        _atomic_write(self._p(lane, ".DONE"),
                      lambda f: f.write(("%s DONE @ %s\n" % (
                          self.lane_name(lane),
                          time.strftime("%Y-%m-%dT%H:%M:%S"))).encode()))

    def close(self):
        for fh in self._train_logs.values():
            try:
                fh.close()
            except Exception:
                pass
        self._train_logs.clear()
        super().close()
