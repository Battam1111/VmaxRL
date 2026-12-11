"""core.registry -- EXPLICIT adapter registration (CORE_API section 2).

THE RULE: nothing registers itself at import time.  A caller either invokes
`load_builtins()` -- one deterministic, cwd-independent call site -- or imports an adapter
module and calls its own `register()`.

WHY THE RULE EXISTS (the case it was written against): a sitecustomize-style implicit
import registered environments as a side effect of the interpreter starting, so which
environment names existed depended on the working directory, and the same env id resolved
differently on two instances.  Registration that happens "somewhere during import" cannot
be audited from a manifest.  Registration that happens at a named call can.

`get_*` failure is loud and lists what IS registered, because the failure mode this
replaces was silent.
"""
from typing import Any, Callable, Dict, List

_ALGOS: Dict[str, Callable[[], Any]] = {}
_ENVS: Dict[str, Callable[..., Any]] = {}
_LOADED = False


class NotRegistered(KeyError):
    pass


def register_algo(name: str, factory: Callable[[], Any], overwrite: bool = False) -> None:
    if name in _ALGOS and not overwrite:
        raise ValueError("algo %r already registered (pass overwrite=True to replace)" % name)
    _ALGOS[name] = factory


def register_env(name: str, factory: Callable[..., Any], overwrite: bool = False) -> None:
    if name in _ENVS and not overwrite:
        raise ValueError("env family %r already registered (pass overwrite=True)" % name)
    _ENVS[name] = factory


def get_algo(name: str):
    if name not in _ALGOS:
        raise NotRegistered(
            "algo %r is not registered. Registered: %s. Did you call "
            "core.registry.load_builtins()?" % (name, sorted(_ALGOS)))
    return _ALGOS[name]()


def get_env(family: str, **kwargs):
    return env_factory(family)(**kwargs)


def env_factory(family: str) -> Callable[..., Any]:
    """The registered factory ITSELF, un-called.

    A caller that holds a menu of possible construction kwargs (the CLI does) has to know
    which ones this family accepts before it calls.  Handing back the factory lets it ask
    the signature instead of guessing from the family's NAME -- the guess that made every
    family except two unlaunchable (F2)."""
    if family not in _ENVS:
        raise NotRegistered(
            "env family %r is not registered. Registered: %s. Did you call "
            "core.registry.load_builtins()?" % (family, sorted(_ENVS)))
    return _ENVS[family]


def algos() -> List[str]:
    return sorted(_ALGOS)


def envs() -> List[str]:
    return sorted(_ENVS)


def load_builtins(overwrite: bool = False) -> Dict[str, List[str]]:
    """The ONE explicit call that populates the builtin adapters.  Idempotent.

    Imports live inside the function BY DESIGN: `import core` must have no side effect, so
    the adapter modules (which import jax, mujoco_playground, brax ...) are only pulled in
    when a caller has actually asked for them.  Import failures are reported per family
    rather than aborting: a box without brax should still be able to run playground."""
    global _LOADED
    problems = {}
    from . import algos as _algos_mod
    # An algorithm family whose reference implementation is absent is REPORTED, exactly like
    # an env family whose simulator is absent.  Before this, one missing private module made
    # load_builtins() raise and took the whole registry with it.
    problems.update(_algos_mod.register(overwrite=overwrite) or {})
    from . import envs as _envs_mod
    problems.update(_envs_mod.register(overwrite=overwrite) or {})
    # PACKAGED ONLY (a DERIVED rule in this package's engine-sync tool).  Upstream the
    # builtins are the ENGINE's, and that is right there.  This package additionally ships
    # families algos.py does not register, and the manifest is what knows which: ask it, so
    # that the roster this call reports is every family a public install can construct
    # (shipped.publicly_constructible(), the set the release check reads).  Disjoint from
    # the algos.py registration above by MODULE (that one takes the families whose module is
    # algos.py, this one every other), so no family can be registered twice and neither path
    # has to check for the other.  Split by provenance until 2026-10-05 (work order M2).
    from . import shipped as _shipped_mod
    problems.update(_shipped_mod.register_package(overwrite=overwrite))
    _LOADED = True
    return {"algos": algos(), "envs": envs(), "unavailable": problems}


def loaded() -> bool:
    return _LOADED
