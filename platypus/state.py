"""Explicit RunState and MemoryState facades over Platypus's live mutable state containers.

Rather than forcing callers, diagnostics, or checkpoints to know which module owns each
mutable global dictionary, `MemoryState` and `RunState` expose named properties backed by
the live containers (zero-copy aliases) plus PyTorch-style `state_dict()` / `load_state_dict()`.
"""
import importlib
import sys


# (attribute_name, module_path, symbol_name)
_MEMORY_SLOTS = (
    ("fast_store", "platypus.inference.store", "_INFM"),
    ("probes", "platypus.inference.probes", "_INF"),
    ("premises", "platypus.inference.premises", "_PM"),
    ("namemem", "platypus.inference.namemem", "_NM"),
    ("epimem", "platypus.inference.epimem", "_EPI"),
    ("units", "platypus.inference.units", "_UNITS"),
    ("bytenames", "platypus.inference.bytenames", "_BY"),
    ("carry", "platypus.inference.carry", "_CL"),
    ("links", "platypus.inference.links", "_LM"),
    ("realchain", "platypus.inference.realchain", "_RC"),
    ("distill_gate", "platypus.inference.distill", "_DWG"),
    ("trunk_vc", "platypus.inference.trunk_vc", "_TVC"),
)

_RUNTIME_SLOTS = (
    ("carry", "platypus.layers", "_CARRY"),
    ("adapters", "platypus.layers", "_ADPT"),
    ("fact_units", "platypus.layers", "_FU"),
    ("film", "platypus.protection", "_FILM"),
    ("kalman", "platypus.protection", "_KF"),
    ("muon", "platypus.protection", "_MU"),
    ("xdg", "platypus.private", "_XDG"),
    ("hcap", "platypus.private", "_HCAP"),
    ("conduit_graphs", "platypus.conduit", "_CDG"),
    ("conduit_cg5", "platypus.conduit", "_CG5"),
    ("conduit_stats", "platypus.conduit", "_CDT"),
    ("fails", "platypus.common", "_FAILS"),
)


def _lookup(mod_path, sym, load=False):
    mod = sys.modules.get(mod_path)
    if mod is None and load:
        mod = importlib.import_module(mod_path)
    if mod is None:
        return None
    return getattr(mod, sym, None)


class _SlotFacade:
    """Base facade exposing live module-level containers by semantic attribute name."""

    _SLOTS = ()

    def __getattr__(self, name):
        for attr, mod_path, sym in self._SLOTS:
            if attr == name:
                return _lookup(mod_path, sym, load=False)
        raise AttributeError(name)

    def loaded_slots(self):
        """Return {attr: live_container} for every slot whose owning module is loaded."""
        out = {}
        for attr, mod_path, sym in self._SLOTS:
            val = _lookup(mod_path, sym, load=False)
            if val is not None:
                out[attr] = val
        return out

    def summary(self):
        """Return {attr: len(container)} for loaded slots (useful for telemetry/debugging)."""
        out = {}
        for attr, val in self.loaded_slots().items():
            try:
                out[attr] = len(val)
            except TypeError:
                out[attr] = 1
        return out


class MemoryState(_SlotFacade):
    """Unified view of all continual-learning memory and sleep-inference state containers."""

    _SLOTS = _MEMORY_SLOTS

    def state_dict(self):
        from platypus.checkpoint import _ck_snap
        return {attr: _ck_snap(val) for attr, val in self.loaded_slots().items()}

    def load_state_dict(self, state):
        from platypus.checkpoint import _ck_fill
        slot_map = {attr: (mod_path, sym) for attr, mod_path, sym in self._SLOTS}
        for attr, snap in state.items():
            if attr not in slot_map:
                continue
            mod_path, sym = slot_map[attr]
            live = _lookup(mod_path, sym, load=True)
            if live is not None:
                _ck_fill(live, snap)


class RunState(_SlotFacade):
    """Unified view of runtime training, protection, conduit, and memory state."""

    _SLOTS = _RUNTIME_SLOTS

    def __init__(self):
        self.memory = MemoryState()

    def state_dict(self, cfg=None, model=None, run_locals=None, loaders=None):
        """Capture a complete serializable snapshot (config, model, module state, and RNGs)."""
        from platypus.checkpoint import state_dict as _ck_state_dict
        return _ck_state_dict(cfg=cfg, model=model, run_locals=run_locals, loaders=loaders)

    def load_state_dict(self, state, cfg=None, model=None):
        """Restore a snapshot produced by `state_dict(...)` into live objects in place."""
        from platypus.checkpoint import load_state_dict as _ck_load_state_dict
        _ck_load_state_dict(state, cfg=cfg, model=model)
