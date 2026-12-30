"""Shared imports, the device, and the helpers that keep module-level names consistent across modules."""
import os as _os0
_os0.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')   # less fragmentation (only takes effect before CUDA starts)
import math
import torch

DEVICE="cuda" if torch.cuda.is_available() else "cpu"


def _diag_readout(name):
    """8 Dec kra91: a DIAGNOSTIC readout - skipped when cfg.diag_level is 0 (release presets keep only the core readouts); when it runs,
    every random state (torch CPU and CUDA, numpy, python) is restored afterwards, so running it or not leaves training identical"""
    import functools, random as _r, numpy as _np
    def deco(fn):
        @functools.wraps(fn)
        def wrap(*a, **k):
            cfg = a[1] if len(a) > 1 else k.get('cfg')
            if cfg is not None and int(getattr(cfg, 'diag_level', 1)) <= 0: return None
            st = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, _np.random.get_state(), _r.getstate())
            try: return fn(*a, **k)
            finally:
                torch.set_rng_state(st[0])
                if st[1] is not None: torch.cuda.set_rng_state_all(st[1])
                _np.random.set_state(st[2]); _r.setstate(st[3])
        return wrap
    return deco
_PKG_MODULES=[]          # the package modules in load order (filled by platypus/__init__.py)
def _set_global(name, value):
    """rebind a module-level name everywhere it is held (the defining module and every module that imported it)"""
    for d_ in ([m_.__dict__ for m_ in _PKG_MODULES] or [globals()]):
        if name in d_: d_[name]=value
def _pkg_globals():
    """all module-level names and their current values across loaded package modules"""
    if not _PKG_MODULES: return globals()
    out = {}
    for m_ in _PKG_MODULES:
        for n_, v_ in m_.__dict__.items():
            if not n_.startswith('__') and getattr(v_, '__module__', None) == m_.__name__:
                out[n_] = v_
    return out
# CLEAN EVALUATION (inf_clean): wordings the system never writes (conclusions are written as "So A is connected to C.", typed
#   "A r1 someone who r2 C."); the fit wording measures schema fit with a prompt different from every test prompt
_HO_TWO=("{A} is tied to ","The one tied to {A} is ")
_HO_TYPED="{A} {r0} a person who {r1} "
_FIT_W="{A} keeps company with "
# cg27a CONCLUSIONS IN SEVERAL WORDINGS (inf_conc_wordings): wordings conclusions may be WRITTEN in (trunk replay, store writes, closed-form
#   edit keys). None overlaps a test wording: the held-out ones above, the reworded / context / pronoun two-hop probes ("it turns out",
#   "The weather was mild", "Consider A. They are"), the closed-form readout wordings _CF_VARY ("has a connection with", "One of the people
#   connected to"), or "So the one who". FWD: the answer (C) is the second name; REV: the reverse direction; CF: prefixes that end where C starts
#   and continue with "." (the first is the original wording)
_CONC_FWD=("So {A} is connected to {C}.","There is a connection between {A} and {C}.","Among the connections of {A} is {C}.",
           "Follow the links from {A} and you reach {C}.","{A} and {C} are connected.","{A} counts {C} among their connections.")
_CONC_REV=("So {C} is connected to {A}.","There is a connection between {C} and {A}.","{C} and {A} are connected.")
_CONC_CF=("So {A} is connected to ","There is a connection between {A} and ","Among the connections of {A} is ","Follow the links from {A} and you reach ")
def _nslots(cfg):
    """slots the router may open (infer_slots; default: one per domain)"""
    from platypus.config import PILE_DOMAINS
    return max(len(PILE_DOMAINS),int(getattr(cfg,"infer_slots",0) or 0))
LOG2=math.log(2)
def _gpu_adam(params, lr=1e-3, **kw):
    """torch.optim.Adam using the fused CUDA kernel automatically when all parameters are floating CUDA tensors."""
    ps = list(params)
    if torch.cuda.is_available() and ps and kw.get('fused') is not False:
        if all((isinstance(p, dict) and all(t.is_cuda and t.is_floating_point() for t in p.get('params', ())))
               or (torch.is_tensor(p) and p.is_cuda and p.is_floating_point()) for p in ps):
            try: return torch.optim.Adam(ps, lr=lr, fused=True, **kw)
            except Exception: pass
    return torch.optim.Adam(ps, lr=lr, **kw)
_FAILS=[]                                    # issue #28: every print-and-continue exception handler records here; the run summary prints FAILURES: n
def _fail(where):
    import sys as _s9
    e_=_s9.exc_info()[1]; _FAILS.append((where,type(e_).__name__ if e_ is not None else '?',str(e_)[:160] if e_ is not None else ''))
