"""Named regions for the one-off GPU profile."""
import os
import contextlib
import torch
from platypus.common import (
    _pkg_globals, _set_global,
)


# ---------------- PROFILING LABELS: named regions for the one-off GPU profile (profile_visit); no effect otherwise ----------------
_PRF={'on':False}
def _rf(name):
    """v9.8: a named region in the one-off GPU profile (no effect otherwise)"""
    return torch.profiler.record_function('R:'+name) if _PRF['on'] else contextlib.nullcontext()
def _labelled(fn,name):
    import functools
    @functools.wraps(fn)
    def g(*a,**k):
        if not _PRF['on']: return fn(*a,**k)
        with torch.profiler.record_function('R:'+name): return fn(*a,**k)
    return g
def _label_regions():
    """label the named regions (called by platypus/__init__.py once every module is loaded)"""
    for _nm in ['_cd_gen', '_cd_encode', '_cd_mis', '_cd_rows', '_cd_cat', '_recon_loss_mark', '_rs_rowloss', '_rs_pick', '_fgram', '_kw_par', '_delta_core', 'muon_prep', 'varpro_old_refit', 'varpro_refit', 'pu_term', 'film_mod', 'ngram_embed', 'ngp_vec', 'priv', 'bank_dream_batch', '_kf_hook', 'apply_update_gate', 'dctl_rate', '_kf_apply', '_ns5_batch', '_ns5_gram_batch', 'muon_apply', 'ngp_step', 'head_center_']:
        if _nm in _pkg_globals(): _set_global(_nm,_labelled(_pkg_globals()[_nm],_nm))


# ---------------- cg26q FUNCTION TIMES (PLATYPUS_FNTIME=1): wall-clock seconds per sleep and readout function, to find what to run less often ----------------
_FT={'on':False,'run':True,'mem':False,'mst':[],'pm':{},'t':{},'stk':[],'tot':{},'nm':[],'wc':{},'wr':[0,0,0.0],'wd':{}}   # 12 Dec kra112: nm = wrapped-name stack, wc = trunk calls (_ws_run) by caller
_FT_MODULES=('inference.audit','inference.closed_form','inference.decay','inference.evaluate','inference.infer','inference.jepa','inference.ledger',
             'inference.mixing','inference.need','inference.readouts','inference.rem','inference.selftaught','inference.sentences','inference.sleep',
             'diagnostics','importance','meta','dream_bank','orth')
def _timed(fn,name):
    import functools, time
    @functools.wraps(fn)
    def g(*a,**k):
        if not _FT['run']: return fn(*a,**k)                                  # kra179: profiler idle (no GPU sync) before PLATYPUS_FNTIME_FROM
        mm_=_FT['mem'] and torch.cuda.is_available()                          # kra181 NEW MEMORY HIGHS per wrapped function: the high-water mark before and after
        if mm_:                                                               #   the call (never reset here: the memory guard and stage readouts read it)
            try: m0_=torch.cuda.max_memory_allocated()
            except Exception: mm_=False
        t0=time.perf_counter(); _FT['stk'].append(0.0); _FT['nm'].append(name)
        try: return fn(*a,**k)
        finally:
            if torch.cuda.is_available():
                try: torch.cuda.synchronize()
                except Exception: pass
            dt=time.perf_counter()-t0; ch=_FT['stk'].pop(); _FT['nm'].pop()
            if mm_:
                try:
                    m1_=torch.cuda.max_memory_allocated()
                    if m1_>m0_: w_=_FT['pm'].setdefault(name,[0.0,0]); w_[0]=max(w_[0],m1_/2**30); w_[1]+=1   # this call (or one it made) set a new high
                except Exception: pass
            if name=='_ws_run':
                cl=_FT['nm'][-1] if _FT['nm'] else '(top)'; w=_FT['wc'].setdefault(cl,[0,0.0,0]); w[0]+=1; w[1]+=dt
                try:                                                          # 12 Dec kra118: the PYTHON caller (nested functions are not wrapped, so the wrapped
                    import sys as _s8                                         #   name hides them: GPU kra115, 'distill_wake_sleep' 24,000 passes a visit)
                    f8=_s8._getframe(1)
                    while f8 is not None and f8.f_code.co_name in ('g','_ws_run'): f8=f8.f_back
                    if f8 is not None:
                        k8=f"{f8.f_code.co_name}@{f8.f_code.co_filename.rsplit('/',1)[-1]}:{f8.f_lineno}"; v8=_FT['wd'].setdefault(k8,[0,0.0,0]); v8[0]+=1; v8[1]+=dt
                        try: v8[2]+=int(a[1].shape[0])
                        except Exception: pass
                except Exception: pass
                try: w[2]+=int(a[1].shape[0])
                except Exception: pass
                try:
                    import sys as _s9; cf9=_s9.modules.get('platypus.inference.closed_form'); r9=bool(cf9 and cf9._WSREP['last'])
                    _FT['wr'][0]+=1; _FT['wr'][1]+=r9; _FT['wr'][2]+=dt*r9
                except Exception: pass
            v=_FT['t'].setdefault(name,[0,0.0,0.0]); v[0]+=1; v[1]+=dt; v[2]+=dt-ch
            if _FT['stk']: _FT['stk'][-1]+=dt
    g._ft_inner=fn
    return g
def _time_functions():
    """wrap every module-level function of the sleep, readout and diagnostic modules (called once at import when PLATYPUS_FNTIME=1)"""
    import sys, inspect
    _FT['on']=True; n_=0
    try:
        import platypus.inference.closed_form as cf9; cf9._WSREP['on']=True                 # kra115: repeat-pass measurement with the function times
    except Exception: pass
    import os                                                                 # 5 Dec kra75: functions on the FORWARD path (store and name-memory hooks) are not
    skip_=set(os.environ.get('PLATYPUS_FNTIME_SKIP','_nm_active,_nm_hook,_nm_boost,_nm_regs,_infm_head_corr,_infm_keys,_infm_ids,_infm_bytes,'   #   wrapped: the
                             '_infm_corr,_infm_sparse,_infm_latch,_infm_nrm,_head_fwd_m,_model_fwd_m,_cl_hook').split(','))   #   wrapper's GPU sync inside a forward
    #   pass charged the pass's own GPU work to the hook (kra74 GPU: '_nm_active' 206 s over 68,606 calls; it costs microseconds) and stalled the queue
    mods_=list(_FT_MODULES)+sorted(k[len('platypus.'):] for k in sys.modules if k.startswith('platypus.inference.') and k[len('platypus.'):] not in _FT_MODULES)   # 4 Dec kra74: EVERY inference module (distill, kmem, namemem, jmem, ... were not timed)
    for m in mods_:
        mod=sys.modules.get('platypus.'+m)
        if mod is None: continue
        for name,obj in list(vars(mod).items()):
            if inspect.isfunction(obj) and obj.__module__==mod.__name__ and not hasattr(obj,'_ft_inner') and name not in skip_:
                if name==os.environ.get('PLATYPUS_CPROF',''): obj=_cprof(obj)   # 5 Dec kra77: line-level profile of ONE function (PLATYPUS_CPROF=<name>)
                _set_global(name,_timed(obj,name)); n_+=1
    return n_
_CP={'p':None}
def _cprof(f):
    import cProfile,functools
    @functools.wraps(f)
    def w(*a,**k):
        if _CP['p'] is None: _CP['p']=cProfile.Profile()
        _CP['p'].enable()
        try: return f(*a,**k)
        finally: _CP['p'].disable()
    return w
def _ft_arm(vi):
    """kra179 (PLATYPUS_FNTIME_FROM=k, default 0 = every visit): the function times - and their GPU synchronise after every wrapped call and the
    repeat-pass hash - only from visit index k on; before it the wrappers call straight through (the sleep's own timing lines still print)"""
    import os
    try: fr=int(os.environ.get('PLATYPUS_FNTIME_FROM','0') or 0)
    except Exception: fr=0
    _FT['run']=bool(vi>=fr); _FT['mem']=bool(int(os.environ.get('PLATYPUS_FNMEM','1') or 0))   # kra181: per-function peak memory with the function times
    try:
        import platypus.inference.closed_form as cf9; cf9._WSREP['on']=bool(_FT['on'] and _FT['run'])
    except Exception: pass
    if _FT['on'] and fr>0 and vi==fr: print(f"  [FUNCTION TIMES] (PLATYPUS_FNTIME_FROM {fr}) profiler on from this visit; earlier visits ran without its GPU synchronises",flush=True)
def _ft_report(tag,top=30):
    """print and reset the function times since the last report (exclusive = without the wrapped functions it calls)"""
    if not _FT['on'] or not _FT['t']: return
    T=_FT['t']; tot=sum(v[2] for v in T.values())
    for k,v in T.items(): w=_FT['tot'].setdefault(k,[0,0.0]); w[0]+=v[0]; w[1]+=v[2]
    it=sorted(T.items(),key=lambda kv:-kv[1][2])[:top]
    print(f"  [FUNCTION TIMES | {tag}] {tot:.1f} s in wrapped functions | exclusive s (calls, inclusive s): "
          +" | ".join(f"{k} {v[2]:.1f} ({v[0]}, {v[1]:.1f})" for k,v in it),flush=True)
    if _FT['wc']:                                                             # 12 Dec kra112: where the trunk passes come from (GPU kra106: _ws_run 270-380 s a visit,
        wc=sorted(_FT['wc'].items(),key=lambda kv:-kv[1][1])[:12]            #   42,000 calls of about one sequence each) - the batching targets
        print(f"  [FUNCTION TIMES, TRUNK PASSES BY CALLER | {tag}] _ws_run s (calls, sequences per call): "
              +" | ".join(f"{k} {v[1]:.1f} ({v[0]}, {v[2]/max(1,v[0]):.1f})" for k,v in wc)
              +(f" || REPEAT PASSES (same input, slot, weights, memory state; kra115, upper bound for a cache): {_FT['wr'][1]} of {_FT['wr'][0]} calls, {_FT['wr'][2]:.1f} s" if _FT['wr'][0] else ''),flush=True)
        wd=sorted(_FT['wd'].items(),key=lambda kv:-kv[1][1])[:25]           # kra179: 25 call sites (was 10)
        if wd: print(f"  [FUNCTION TIMES, TRUNK PASSES BY CALL SITE | {tag}] _ws_run s (calls, sequences per call): "
                     +" | ".join(f"{k} {v[1]:.1f} ({v[0]}, {v[2]/max(1,v[0]):.1f})" for k,v in wd),flush=True)
        _FT['wc']={}; _FT['wr']=[0,0,0.0]; _FT['wd']={}
        try:
            import sys as _s9; cf9=_s9.modules.get('platypus.inference.closed_form')
            if cf9: cf9._WSREP['seen']=set()
        except Exception: pass
    if _FT['pm']:                                                             # kra181: where the GPU memory peaks come from
        pm=sorted(_FT['pm'].items(),key=lambda kv:-kv[1][0])[:20]
        print(f"  [PEAK GPU MEMORY BY FUNCTION | {tag}] calls that set a NEW high-water mark of allocated GPU memory (GB reached, nested calls included; such calls): "+" | ".join(f"{k} {v[0]:.1f} ({v[1]})" for k,v in pm),flush=True)
        _FT['pm']={}
    _FT['t']={}
def _ft_total(top=25):
    if not _FT['on']: return
    _ft_report('last visit')
    T=_FT['tot']; tot=sum(v[1] for v in T.values())
    it=sorted(T.items(),key=lambda kv:-kv[1][1])[:top]
    print(f"  [FUNCTION TIMES | WHOLE RUN] {tot/60:.1f} min in wrapped functions | exclusive min (calls): "+" | ".join(f"{k} {v[1]/60:.2f} ({v[0]})" for k,v in it),flush=True)
    if _CP['p'] is not None:
        import pstats,io
        for key in ('tottime','cumulative'):
            b=io.StringIO(); pstats.Stats(_CP['p'],stream=b).sort_stats(key).print_stats(30)
            print(f"  [CPROFILE {os.environ.get('PLATYPUS_CPROF')} | by {key}]\n"+'\n'.join(l for l in b.getvalue().split('\n') if l.strip()),flush=True)
