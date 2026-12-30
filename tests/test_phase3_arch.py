"""Phase 3 architecture tests: no _LATE/_order, typed Config dataclasses, RunState/MemoryState, state_dict."""
import ast
import dataclasses
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_isolated(mod_name, rel_path):
    """Load a platypus submodule directly by file path without importing torch via platypus/__init__."""
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    fp = os.path.join(ROOT, *rel_path.split("/"))
    spec = importlib.util.spec_from_file_location(mod_name, fp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_no_late_tables_anywhere_in_package():
    """No module in platypus/ defines a _LATE wiring table."""
    pkg_dir = os.path.join(ROOT, "platypus")
    offenders = []
    for dirpath, _, files in os.walk(pkg_dir):
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            fp = os.path.join(dirpath, fn)
            with open(fp, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=fp)
            for n in tree.body:
                if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_LATE" for t in n.targets):
                    offenders.append(os.path.relpath(fp, ROOT))
    assert offenders == [], f"Unexpected _LATE tables found in: {offenders}"


def test_typed_config_sections_and_flat_compat():
    """Config is backed by 5 disjoint typed dataclasses with bidirectional flat attribute access."""
    injected_torch = False
    if "torch" not in sys.modules:
        sys.modules["torch"] = types.ModuleType("torch")
        injected_torch = True
    try:
        sec_mod = _load_isolated("platypus.config_sections", "platypus/config_sections.py")
        cfg_mod = _load_isolated("platypus.config", "platypus/config.py")
        Config = cfg_mod.Config

        seen = set()
        for sec_name, sec_cls in sec_mod.SECTIONS:
            assert dataclasses.is_dataclass(sec_cls), f"{sec_cls} must be a dataclass"
            for f in dataclasses.fields(sec_cls):
                assert f.name not in seen, f"Duplicate field {f.name!r} across sections"
                seen.add(f.name)
        assert len(seen) == len(cfg_mod._CONFIG_DEFAULTS)

        cfg = Config(d_model=64, lr=1e-3, inf_distill_wake=0.25, custom_extra=42)
        assert cfg.d_model == 64 and cfg.model.d_model == 64
        assert cfg.lr == 1e-3 and cfg.optim.lr == 1e-3
        assert cfg.inf_distill_wake == 0.25 and cfg.inference.inf_distill_wake == 0.25
        assert cfg.custom_extra == 42

        # Mutating section updates flat view and vice versa
        cfg.model.d_model = 96
        assert cfg.d_model == 96
        cfg.inf_gist = 1
        assert cfg.inference.inf_gist == 1

        # Class-level setattr updates default without breaking instance descriptors
        orig_tl = Config.theta_low
        try:
            setattr(Config, "theta_low", 0.9)
            assert Config.theta_low == 0.9
            assert cfg.theta_low == orig_tl
        finally:
            setattr(Config, "theta_low", orig_tl)

        # Round-trip to_dict / update_from_dict / from_dict
        flat = cfg.to_dict()
        assert flat["d_model"] == 96 and flat["custom_extra"] == 42
        cfg2 = Config.from_dict(flat)
        assert cfg2.d_model == 96 and cfg2.model.d_model == 96 and cfg2.custom_extra == 42
    finally:
        if injected_torch:
            sys.modules.pop("torch", None)
            sys.modules.pop("platypus.config", None)
            sys.modules.pop("platypus.config_sections", None)


def test_state_facade_structure_no_torch():
    """RunState and MemoryState slot registries are cleanly structured and importable."""
    state_mod = _load_isolated("platypus.state", "platypus/state.py")
    rs = state_mod.RunState()
    assert isinstance(rs.memory, state_mod.MemoryState)
    mem_attrs = [a for a, _, _ in state_mod._MEMORY_SLOTS]
    run_attrs = [a for a, _, _ in state_mod._RUNTIME_SLOTS]
    assert len(mem_attrs) == len(set(mem_attrs))
    assert len(run_attrs) == len(set(run_attrs))
    assert isinstance(rs.summary(), dict)
    assert isinstance(rs.memory.summary(), dict)


def test_run_state_and_checkpoint_state_dict_roundtrip():
    """Full state_dict / load_state_dict round-trip with live Config, Model, and MemoryState."""
    pytest.importorskip("torch")
    import platypus
    from platypus import Config, RunState
    from platypus.inference import store

    rs = RunState()
    assert rs.memory.fast_store is store._INFM

    cfg = Config(d_model=48, lr=5e-4, inf_distill_wake=0.3)

    class _DummyModel:
        pass

    m = _DummyModel()
    m.step = 11

    orig_wpos = store._INFM.get("wpos")
    try:
        store._INFM["wpos"] = 777
        sd = rs.state_dict(cfg=cfg, model=m)
        assert sd["cfg"]["d_model"] == 48
        assert sd["cfg"]["inf_distill_wake"] == 0.3

        # Mutate live state then restore
        cfg.d_model = 16
        cfg.inf_distill_wake = 0.0
        m.step = 0
        store._INFM["wpos"] = 0

        rs.load_state_dict(sd, cfg=cfg, model=m)
        assert cfg.d_model == 48 and cfg.model.d_model == 48
        assert cfg.inf_distill_wake == 0.3 and cfg.inference.inf_distill_wake == 0.3
        assert m.step == 11
        assert store._INFM["wpos"] == 777
    finally:
        if orig_wpos is None:
            store._INFM.pop("wpos", None)
        else:
            store._INFM["wpos"] = orig_wpos
        assert platypus is not None
