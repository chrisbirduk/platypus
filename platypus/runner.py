"""run(cfg): the whole continual-learning run."""
from platypus.common import _fail
import numpy as np
import os
import sys
import time
import torch
from platypus import checkpoint as _ckpt
from platypus.common import (
    DEVICE,
)
from platypus.config import (
    BASE_DOMAINS, Config, DOMAIN_DIFFICULTY, PILE_DOMAINS,
)
from platypus.gating import (
    _DSPLIT, _NOISE,
)
from platypus.protection import (
    _DP2,
    _FILM,
    _HJ,
    _STF,
    probe_post,
    probe_pre,
    proj_setup,
)
from platypus.private import (
    _XDG, ngp_init,
)
from platypus.slots import (
    _ReplayGet,
    _slot_score,
    infer_slot,
    slot_ref,
)
from platypus.layers import (
    setup_kernel,
)
from platypus.capacity import (
    Reserve, Uniq, _lab,
)
from platypus.dream_bank import (
    bank_refresh,
)
from platypus.ngrams import (
    _new_opt, setup_compile,
)
from platypus.model import (
    Model,
)
from platypus.meta import (
    MetaController,
)
from platypus.importance import (
    fold_domain_covariance, install_cov_hooks, rebuild_old_cov, revisit_begin, revisit_end, update_importance,
)
from platypus.data import (
    _RUN_T0,
    _using_hf_stream,
    locality_metrics,
    make_loader,
    overlap_check,
    prefetch_pile,
    stream_bytes,
)
from platypus.heads import (
    bpc_inferred_modes,
    mix_text_eval,
)
from platypus.train import (
    calibrate_affinity, train_domain,
)
from platypus.orth import (
    orth_summary, print_orth,
)
from platypus.conduit import (
    lora_merge,
    set_seed,
)
from platypus.inference.store import (
    bpc, bpc_weights,
)
from platypus.inference.probes import (
    inf_plant,
)
from platypus.inference.sentences import (
    _inf_store,
)
from platypus.inference.evaluate import (
    inf_eval,
)
from platypus.inference.sleep import (
    inf_sleep,
)
from platypus.inference.readouts import (
    inf_final_bpc,
)
from platypus.inference.need import (
    pu_consolidate,
)
from platypus.losses import (
    recon_fidelity,
    replay_diag,
)

# CHECKPOINTS (PLATYPUS_CKPT, see checkpoint.py): the run() locals that carry from one visit to the next. A new local
#   that a later visit (or the end of the run) reads must be added here, or a resumed run will not see it.
CK_LOCALS=('opt','meta','meta_opt','kl_log','dream_log','fd_log','fd_snaps','battr_log','topic_log','prior_buffer','fz_tok','bpc_m','post',
           'last_visit','post_hist','pre_visit','pass_log','locality_log','prior_imp','orth_log','alt_m','pre_lock','post_lock','zeroshot',
           '_pend','_seen_true','_init_sd','post_w')

def run(cfg):
    for k in ('theta_low','theta_high','theta_dist','theta_sigma','theta_reserve','drive_ema','drive_slow','peak_decay','route_width','hebb_rate'): setattr(Config,k,getattr(cfg,k))  # buffers read class attrs
    if int(getattr(cfg,'bl_plain',0)):                                       # 14 Nov BASELINES: the system's own protections off (platypus.baselines)
        for k_,v_ in dict(dream=False,dream_bank=0,pmuon=False,shunt=False,shunt_old_weight=0.0,lwf_posterior=False,ngram_protect=0.0,recon_w=0.0,cd_w=0.0,
                          inf_on=False,use_write_threshold=False,channel_thresholds=False,kf_dream=0.0,borrow_w=0.0,feat_anchor=0.0,strand_anchor=0.0).items():
            if hasattr(cfg,k_): setattr(cfg,k_,v_)
        print(f"  [BASELINE] plain: dreams, Fisher-whitened Muon, current-batch KL, n-gram protection, reconstruction, conduit replay, write gates and the sleep "
              f"layer OFF | EWC {float(getattr(cfg,'bl_ewc',0.0))} | stored-example replay {float(getattr(cfg,'bl_er',0.0))} x {int(cfg.replay_buffer_batches)} batches "
              f"per visit | adapters rank {int(getattr(cfg,'bl_adapter',0))}", flush=True)
    set_seed(cfg.seed)
    _NOISE['gen']=torch.Generator().manual_seed(cfg.seed+12345)
    for fn in ('_prev_bpc','_plateau_count','_avg_difficulty'):
        if hasattr(train_domain,fn): delattr(train_domain,fn)
    print(f"Run | threshold_mode={cfg.threshold_mode} drive_ref={cfg.drive_ref} use_sens={cfg.use_sens} seed={cfg.seed}")
    PILE_DOMAINS[:]=BASE_DOMAINS+[d for d in cfg.extra_domains if d not in BASE_DOMAINS]   # before the heads are built
    model=Model(cfg).to(DEVICE)
    if getattr(model,'_ng_cur',None) is not None:
        model.__dict__['_ng_cur']=[t_.to(DEVICE) for t_ in model._ng_cur]; model.__dict__['_ng_old']=[t_.to(DEVICE) for t_ in model._ng_old]
    opt=_new_opt(model,cfg)
    for nm_ in ('dream_route','strand_route'):
        r_=getattr(cfg,nm_)
        if r_ is not None:
            if len(r_)!=len(model.blocks)+1: raise ValueError(f"{nm_} needs {len(model.blocks)+1} values (emb, b0..b{len(model.blocks)-1}), got {r_}")
            if any(r_[j]>0 and r_[j+1]<=0 for j in range(len(r_)-1)): print(f"  [route] note: {nm_} {r_}: a part below a zero-weight part gets no dream gradient")
    setup_kernel(model, cfg); setup_compile(model, cfg); _t_run=time.perf_counter()
    _STF['on']=False
    proj_setup(model, cfg)
    _XDG.update(on=cfg.xdg>0,keep=1.0,seed=int(cfg.seed),masks={},cur=None,rows=None,tagon=(cfg.pu_k>0 or cfg.cgate>0 or cfg.film_k>0))
    _FILM['codes']=getattr(model,'film_codes',None) if int(cfg.film_k)>0 else None   # film_k 0: FiLM off
    _HJ.update(on=int(getattr(cfg,'inf_hjepa',0)) if int(cfg.film_k)>0 else 0,a=float(getattr(cfg,'hj_alpha',0.0625)),P={},mu={},c={},st={},win=[],wdom=[],seen=0,fits=0,rec=False,cap=None)
    if int(getattr(cfg,'inf_hjepa',0)):                                # HIERARCHICAL JEPA KEY: python-side state per block -> no CUDA graphs
        if int(cfg.film_k)<=0: print('  [hierarchical key] inf_hjepa needs film_k > 0: OFF')
        else:
            for i_,b_ in enumerate(model.blocks): b_._hj_i=i_
            _HJ.update(nb=len(model.blocks),det_on=bool(int(getattr(cfg,'hj_detect',0))),true_sw=None)
            from platypus.protection import _HJ as _HJ9
            _HJ9['fast']=bool(int(getattr(cfg,'hj_fast',0))); _HJ9['graphs']=bool(int(getattr(cfg,'hj_graphs',0)))   # kra163f
            if not _HJ9['graphs']:                                           # (hj_graphs 1: generation graphs stay on - the key's parameters and the
                for k_ in ('cd_graph','samp_graph'):                         #   sampler's carried state live in persistent buffers updated in place;
                    if getattr(cfg,k_,False): setattr(cfg,k_,False)          #   the graphs' own self-checks fall back to eager on any mismatch)
            print(f"  [hierarchical key] on (inf_hjepa {int(cfg.inf_hjepa)}: {({1:'the key replaces the domain label code',2:'key + label code',3:'key observed only, FiLM keeps the label'}).get(int(cfg.inf_hjepa),'?')}; "
                  f"k {int(cfg.film_k)}, rate {float(cfg.hj_alpha):.3f}, past {int(cfg.hj_past)} / future {int(cfg.hj_fut)}, first fit at step {int(cfg.hj_warm)}, "
                  f"{int(cfg.hj_res)} windows; fast key {int(getattr(cfg,'hj_fast',0))}; CUDA graphs {'ON (in-place key buffers)' if int(getattr(cfg,'hj_graphs',0)) else 'off'})")
    _DP2['on']=int(cfg.dp_steps)>=2
    if cfg.pu_k>0: print(f"  [private trunk units] {cfg.pu_k} private MLP units per domain in every block")
    for i_,b in enumerate(model.blocks): b.__dict__['_xdg_i']=i_
    ngp_init(model, cfg); print(f"  [private n-grams] per-domain hashed tables, orders {tuple(cfg.ngp)}, {cfg.ngp_rows} rows each, before each domain's own head" if cfg.ngp else "  [private n-grams] none (ngp=())")
    try:                                                                         # PARAMETER COUNT (issue #23): shared trunk vs the parts private to each slot
        nps_=lambda ps_: int(sum(p_.numel() for p_ in ps_))
        pu1_=sum(int(b.pu_in[0].numel()+b.pu_b[0].numel()+b.pu_out[0].numel()) for b in model.blocks if hasattr(b,'pu_in'))
        ng1_=len(tuple(cfg.ngp))*int(cfg.ngp_rows)*int(cfg.d_model) if cfg.ngp else 0
        hd1_=0 if cfg.shared_head else nps_(model.heads[0].parameters()); fc1_=int(model.film_codes[0].numel()) if hasattr(model,'film_codes') else 0; ns_=len(model.heads)
        tot_=nps_(model.parameters()); shng_=nps_(model.ngram.parameters()) if hasattr(model,'ngram') else 0
        priv_reg_=ns_*(hd1_+fc1_+pu1_)                                         # registered private parameters (the private n-gram tables live outside .parameters())
        print(f"  [parameters] shared trunk {(tot_-priv_reg_-shng_)/1e6:.1f}M + shared input n-gram tables {shng_/1e6:.1f}M | PRIVATE per slot {(pu1_+ng1_+hd1_+fc1_)/1e6:.1f}M "
              f"(trunk units {pu1_/1e6:.1f}M, n-gram tables {ng1_/1e6:.1f}M, head {hd1_/1e6:.2f}M{' - ONE SHARED HEAD (shared_head), counted in the trunk' if cfg.shared_head else ''}, FiLM code {fc1_} numbers{' - FiLM OFF (film_k 0)' if not fc1_ else ''}), x {ns_} slots = {ns_*(pu1_+ng1_+hd1_+fc1_)/1e6:.1f}M",flush=True)
    except Exception as e_: _fail('runner:123'); print(f"  [parameters] unavailable ({type(e_).__name__}: {e_})")
    for b in model.blocks: b._surp_on=bool(cfg.surprise_mod); b.__dict__['_lean']=bool(cfg.lean_stats)
    _DSPLIT['on']=bool(cfg.dream_mom>0 or cfg.muon_mom_dream>0)
    _init_sd=None
    model._reserve=None
    object.__setattr__(model,'_replay_buffer',[])
    install_cov_hooks(model, cfg)
    kl_log={}; dream_log={}; fd_log={}; fd_snaps={}; battr_log={}
    cap_s=cfg.d_state*cfg.reserve_mult; cap_m=2*cfg.d_model*cfg.reserve_mult
    def _fx(li,base):                                # 'fresh' extra units held in reserve for later domains
        e=0.0
        return int(round(base*e))
    ns0_=int(round(cfg.d_state*cfg.init_state_mult)); nm0_=int(round(2*cfg.d_model*cfg.init_mlp_mult))
    model._reserve=[Reserve(cfg.d_model, max(0,cap_s-b.d_state)+_fx(li,ns0_), max(0,cap_m-b.mlp_hidden)+_fx(li,nm0_), DEVICE)
                    for li,b in enumerate(model.blocks)]
    print("  [capacity] "+("wider from the start")
                              +": "+" ".join(f"b{li} state {b.d_state}+{R.Wk.shape[0]} MLP {b.mlp_hidden}+{R.min.shape[0]}" for li,(b,R) in enumerate(zip(model.blocks,model._reserve))))
    model._uniq=[Uniq(cfg.d_model, DEVICE) for _ in model.blocks]; model._rgen=torch.Generator().manual_seed(cfg.seed+777)
    model._recruit_log={}
    for b in model.blocks: b._store_uniq=True
    cfg.log_locality=False
    print(f"  [reserve] capacity x{cfg.reserve_mult}: state {cap_s}, MLP {cap_m} per block; initially active "
          f"state {model.blocks[0].d_state}, MLP {model.blocks[0].mlp_hidden}")
    cfg.route_writes=(cfg.route_mode=='write')
    if cfg.unit_budget is None: cfg.unit_budget=cfg.write_budget
    if cfg.channel_budget is None: cfg.channel_budget=cfg.write_budget
    if cfg.channel_gate_mode is None: cfg.channel_gate_mode=cfg.gate_mode
    for b in model.blocks:
        b.route_in_forward=(cfg.route_mode=='forward'); b.write_routed=(cfg.route_mode=='write')
    meta=MetaController().to(DEVICE); meta_opt=torch.optim.Adam(meta.parameters(),lr=cfg.meta_lr)
    npass_=max(1,cfg.n_passes); fresh_=bool(cfg.pass_fresh_data) and npass_>1
    vseed_=(lambda i: 17777+i) if fresh_ else (lambda i: 7777+i); tseed_=(lambda i: 11000+i) if fresh_ else (lambda i: 1000+i)
    shard_=int(cfg.pass_shard_bytes)
    if cfg.no_revisit:                                   # a visit must not run out of fresh windows: steps x batch x (seq_len+1), +1% for the
        shard_=max(shard_,int(cfg.steps_per_task*cfg.batch_size*(cfg.seq_len+1)*1.01))      # document joins
    TRN_=shard_*(npass_ if fresh_ else 1)
    if _using_hf_stream():                           # new domains (fresh-pass data: ALL domains) collected together in one streaming pass
        prefetch_pile([(d,(d,vseed_(i),500_000),(d,tseed_(i),TRN_)) for i,d in enumerate(PILE_DOMAINS)])   # issue #30: every domain document-disjoint (base domains too)
    if fresh_:                                       # UNSEEN TEXT EVERY PASS: disjoint shards, loaders built per pass
        raw_tr_=[stream_bytes(d,tseed_(i),TRN_) for i,d in enumerate(PILE_DOMAINS)]; trp_={}
        print("  [data] fresh text every pass: per domain "+", ".join(f"{d[:10]} {len(r)//npass_/1e6:.1f}MB x{npass_}" for d,r in zip(PILE_DOMAINS,raw_tr_)))
        def train_of(t,p):
            if (t,p) not in trp_:
                for k_ in [k_ for k_ in trp_ if k_[1]<p]: del trp_[k_]               # earlier passes' shards are never used again
                sh_=len(raw_tr_[t])//npass_; trp_[(t,p)]=make_loader((inf_plant(raw_tr_[t][p*sh_:(p+1)*sh_],cfg,t,p) if cfg.inf_on else raw_tr_[t][p*sh_:(p+1)*sh_]),cfg,no_revisit=cfg.no_revisit,lanes=bool(cfg.ctx_carry or cfg.ctx_lanes),jump=int(cfg.ctx_jump),keep=bool(cfg.ctx_jump_keep))
            return trp_[(t,p)]
        trains=None
    else:
        trains=[make_loader((inf_plant(stream_bytes(d,tseed_(i),TRN_),cfg,i,0) if cfg.inf_on else stream_bytes(d,tseed_(i),TRN_)),cfg,no_revisit=cfg.no_revisit,lanes=bool(cfg.ctx_carry or cfg.ctx_lanes),jump=int(cfg.ctx_jump),keep=bool(cfg.ctx_jump_keep)) for i,d in enumerate(PILE_DOMAINS)]
        train_of=lambda t,p: trains[t]
    vals=[make_loader(stream_bytes(d,vseed_(i),500_000),cfg,fixed_seed=4242+i,span=1+int(cfg.eval_ctx)) for i,d in enumerate(PILE_DOMAINS)]
    if int(getattr(cfg,'data_overlap_check',1)):                                 # issue #30: validation text must not appear in the training text
        try:
            ov_=[(d,)+overlap_check(stream_bytes(d,vseed_(i),500_000),(raw_tr_[i] if fresh_ else stream_bytes(d,tseed_(i),TRN_))) for i,d in enumerate(PILE_DOMAINS)]
            import platypus.inference.kunits as _kuz_; _kuz_._DUP = {i for i,(d,h_,n_) in enumerate(ov_) if h_>0.001*max(1,n_)}   # 16 Nov: readouts report totals without them
            print("  [data] train/validation overlap (128-byte training chunks also found in the validation text): "
                  +", ".join(f"{d[:10]} {h_}/{n_}" for d,h_,n_ in ov_)+f" | total {sum(x_[1] for x_ in ov_)} of {sum(x_[2] for x_ in ov_)} ({'NONE' if not sum(x_[1] for x_ in ov_) else ('boilerplate level' if sum(x_[1] for x_ in ov_)<=0.001*max(1,sum(x_[2] for x_ in ov_)) else 'LEAK: validation text is in the training text')})",flush=True)
        except Exception as e_: _fail('runner:overlap'); print(f"  [data] train/validation overlap check unavailable ({type(e_).__name__}: {e_})")
    NDOM=len(PILE_DOMAINS); schedule=[d for _ in range(max(1,cfg.n_passes)) for d in range(NDOM)]     # REPEATED PASSES over all domains
    if cfg.pass_shuffle:
        _rp=np.random.RandomState(cfg.seed*7919+13); schedule=list(range(NDOM))+[int(d) for _ in range(max(1,cfg.n_passes)-1) for d in _rp.permutation(NDOM)]
        print(f"  [pass shuffle] visit order: "+' '.join(str(d) for d in schedule))
    _t2s=model.__dict__.setdefault('_t2s',{})                      # LABEL-FREE: true domain -> the slot its text was routed to (evaluation only)
    _S=(lambda q: _t2s.get(q,q)) if cfg.infer_ctx else (lambda q: q)
    bpc_m=[[None]*NDOM for _ in range(len(schedule))]; post=[None]*NDOM; post_w=[None]*NDOM; prior_buffer=[]; fz_tok={}
    last_visit={}; post_hist={}; pre_visit={d:{} for d in range(NDOM)}; pass_log=[]
    locality_log=[]; prior_imp=[np.zeros(b.mlp_hidden) for b in model.blocks]
    model._orth=None; orth_log={}
    alt_m={}
    pre_lock=post_lock=None
    zeroshot=[None]*len(PILE_DOMAINS)
    _src=(None); _pend=None; _seen_true=set()   # NO VISIT BOUNDARIES
    _ck_from=-1; _ck_id=_ckpt.ck_build_id(cfg) if _ckpt.ck_folder() else None   # CHECKPOINTS: resume after the last saved visit
    if _ck_id is not None:
        _ckp=_ckpt.ck_load(cfg,model,_ck_id)
        if _ckp is not None:
            _ckpt.ck_restore(_ckp,cfg,model)
            for k_ in _ckp['loaders'].get('trp',{}): train_of(*k_)   # rebuild the saved loaders' text
            _ckpt.ck_restore(_ckp,cfg,model)                   # again: rebuilding a loader may draw random numbers or touch module state
            L_=_ckp['locals']
            opt=L_['opt']; meta=L_['meta']; meta_opt=L_['meta_opt']; kl_log=L_['kl_log']; dream_log=L_['dream_log']; fd_log=L_['fd_log']
            fd_snaps=L_['fd_snaps']; battr_log=L_['battr_log']; prior_buffer=L_['prior_buffer']; fz_tok=L_['fz_tok']; bpc_m=L_['bpc_m']
            post=L_['post']; last_visit=L_['last_visit']; post_hist=L_['post_hist']; pre_visit=L_['pre_visit']; pass_log=L_['pass_log']
            locality_log=L_['locality_log']; prior_imp=L_['prior_imp']; orth_log=L_['orth_log']; alt_m=L_['alt_m']; pre_lock=L_['pre_lock']
            post_lock=L_['post_lock']; zeroshot=L_['zeroshot']; _pend=L_['_pend']; _seen_true=L_['_seen_true']; _init_sd=L_['_init_sd']; post_w=L_['post_w']
            if 'topic_log' in L_: topic_log=L_['topic_log']
            LS_=_ckp['loaders']
            for f_,s_ in zip(vals,LS_['vals']): _ckpt.ck_set_loader_state(f_,s_)
            for k_,s_ in LS_.get('trp',{}).items(): _ckpt.ck_set_loader_state(trp_[k_],s_)
            for f_,s_ in zip(trains or [],LS_.get('trains',[])): _ckpt.ck_set_loader_state(f_,s_)
            _t2s=model.__dict__.setdefault('_t2s',{}); _t_run=time.perf_counter()-_ckp['wall_run']; _ck_from=_ckp['visit']
            print(f"  [checkpoint] resumed after visit {_ck_from} of {len(schedule)} from {_ckp['path']} ({_ckp.get('ids_remapped',0)} containers with id() keys remapped)",flush=True)
            del _ckp,L_,LS_
            if os.environ.get('PLATYPUS_DRIFT_DUMP'):                        # 21 Dec kra163c: trunk states for the drift test (drift_dump.py), then exit
                from platypus.drift_dump import run as _ddump
                _ddump(model,cfg); sys.stdout.flush(); os._exit(0)
            if os.environ.get('PLATYPUS_ROUTER_STRESS'):                     # 19 Dec kra156: router stress test on the resumed model, then exit
                from platypus.router_stress import run as _rstress
                _rstress(model,cfg,train_of,PILE_DOMAINS,_ck_from+1); sys.stdout.flush(); os._exit(0)
    for vi,t in enumerate(schedule):                     # v = visit (position in the stream), t = domain (head) being trained
        if vi<=_ck_from: continue                         # CHECKPOINTS: visits done before the resume
        pass_i=vi//NDOM; seen_d=sorted(set(schedule[:vi+1]))
        _lev=int(getattr(cfg,'inf_lean_every',0) or 0)                     # 15 Dec LEAN READOUT SCHEDULE: the heavy readout-only diagnostics run on every
        if _lev>0:                                                       #   inf_lean_every-th visit and the last visit; on the others they are switched off
            _lk=[k_.strip() for k_ in str(getattr(cfg,'inf_lean_keys','')).split(',') if k_.strip()]   #   (the model is unchanged: readout-only options)
            _lsv=model.__dict__.setdefault('_lean_saved',{k_:getattr(cfg,k_,0) for k_ in _lk})
            _lst=int(os.environ.get('PLATYPUS_STOP_AFTER_VISITS','0') or 0) or len(schedule)
            _full=((vi+1)%_lev==0) or (vi+1>=min(_lst,len(schedule)))
            for k_ in _lk: setattr(cfg,k_,_lsv[k_] if _full else 0)
            print(f"  [LEAN READOUTS | visit {vi+1}] (inf_lean_every {_lev}) {'FULL diagnostics this visit' if _full else 'lean visit: off ' + ', '.join(k_ for k_ in _lk if _lsv[k_])}",flush=True)
        _eo=False
        _src9=train_of(t,pass_i); _swf9=float(getattr(cfg,'hj_switch_frac',0.0) or 0.0)
        if _swf9>0 and vi>0:                                                 # kra150 UNANNOUNCED SWITCH: the visit continues the previous domain first
            from platypus.slots import _SwitchGet
            _src9=_SwitchGet(train_of(schedule[vi-1],(vi-1)//NDOM),_src9,(int(cfg.infer_batches) if cfg.infer_ctx else 0)+int(_swf9*int(cfg.steps_per_task)),_lab(cfg,schedule[vi-1]),_lab(cfg,t))
        ts,_b0=infer_slot(model,cfg,_src9,t,vi) if cfg.infer_ctx else (t,[])
        _gv=_ReplayGet(_src9,_b0,cfg.infer_batches) if cfg.infer_ctx else _src9
        _tsp_=_t2s.get(t) if cfg.infer_ctx else None                        # FIX (review): the slot before this visit's routing (for 'before relearning')
        if cfg.infer_ctx and not _eo: _t2s[t]=ts
        shist_=model.__dict__.setdefault('_slot_hist',[]) if cfg.infer_ctx else None
        olds=[]
        for d_ in reversed(shist_ if cfg.infer_ctx else schedule[:vi]):
            if d_!=ts and d_ not in olds: olds.append(d_)
        olds=olds[::-1]                                  # least -> most recently visited (single pass: range(t))
        model.__dict__['_self_slot']=None
        if (cfg.self_dream_nreal and cfg.real_w_pass and float(cfg.real_w_pass[min(pass_i,len(cfg.real_w_pass)-1)])==0.0
                and ts in (shist_ if cfg.infer_ctx else schedule[:vi]) and ts not in olds): olds.append(ts)   # cg26i ORDER-SAFE: slots seen, not domain ids   # NO-REAL-TEXT PASS: the visited domain is protected by its OWN dreams too
        object.__setattr__(model,'_olds',olds); object.__setattr__(model,'_visit',vi); model.__dict__['_cur_dom']=int(t); model.__dict__['_cur_slot']=int(ts)   # 13 Nov: slot for the surprise gate
        _sinf_=bool(int(getattr(cfg,'inf_sleep_inferred',0))) and bool(cfg.infer_ctx)
        if _sinf_: model.__dict__['_cur_dom']=int(ts); model.__dict__.setdefault('_s2t',{})[int(ts)]=int(t)   # cg26i SLEEP KEYED BY THE INFERRED DOMAIN: the store records the routed slot
        if cfg.n_passes>1 and cfg.data_free and not cfg.topic_mode and not _eo: rebuild_old_cov(model, olds)   # protect OTHER domains only
        if vi>0 and t in pre_visit:                                                       # before relearning (repeat visits)
            pre_visit[t][pass_i]=bpc_m[vi-1][t] if (bpc_m[vi-1][t] is not None or t not in schedule[:vi]) else bpc(model,vals[t],(_tsp_ if _tsp_ is not None else _S(t)))
        _pf9=__import__('sys').modules.get('platypus.profiling')
        if _pf9 is not None and vi>0: _pf9._ft_report(f"visit {vi-1} and its sleep")
        print(f"\n=== Phase {vi+1}: {PILE_DOMAINS[t]}"+(f" (pass {pass_i+1}/{cfg.n_passes})" if cfg.n_passes>1 else "")+f" === [elapsed {(time.time()-_RUN_T0)/60:.1f} min]", flush=True)
        model._curve_val=None
        # PROACTIVE difficulty-based widening: before training a HARD domain, open up
        # the shared manifold proportional to how much harder it is than the easiest
        # domain (measured difficulty). ArXiv (2.66, hardest) gets the most room; easy
        # domains get none. New units unfrozen (for this domain), old units protected.
        easiest=min(DOMAIN_DIFFICULTY.values())
        # every domain gets a minimum fresh block (so later domains write to NEW units,
        # not earlier domains') + extra proportional to difficulty (hard domains more)
        extra=cfg.min_fresh + int((DOMAIN_DIFFICULTY.get(PILE_DOMAINS[t],easiest)-easiest)*cfg.widen_per_difficulty)
        added=0
        while added<extra and model.blocks[0].d_state < cfg.d_state_max and not cfg.reserve_mult:
            model.widen_all(cfg.widen_chunk); added+=cfg.widen_chunk
        if added>0:
            opt=_new_opt(model,cfg)
            print(f"  [proactive widen] {PILE_DOMAINS[t]} difficulty={DOMAIN_DIFFICULTY[PILE_DOMAINS[t]]:.2f} -> +{added} units (d_state={model.blocks[0].d_state})")
        train_domain._prev_bpc=None; train_domain._plateau_count=0   # reset per domain
        if cfg.log_locality:
            W0=[(b.mlp_in.weight.detach().cpu().numpy().copy(), b.mlp_out.weight.detach().cpu().numpy().copy()) for b in model.blocks]
        model.__dict__['_first_visit']=(model._slot_log[-1][3]=='new') if cfg.infer_ctx else (t not in schedule[:vi])
        if (cfg.imp_revisit or cfg.imp_combine=='max') and not _eo and revisit_begin(model,cfg,ts) and cfg.imp_revisit:
            print(f"  [revisit gates] {PILE_DOMAINS[t]}'s own earlier importance taken out for this visit")
        if not cfg.joint_train and not _eo:
            model.__dict__['_s0_train']=None
            _pb=None
            try:
                model.__dict__['_pass_lr']=(1.0)
                model.__dict__['_dwp']=(1.0)   # cg14
                model.__dict__['_real_w']=float(cfg.real_w_pass[min(pass_i,len(cfg.real_w_pass)-1)]) if cfg.real_w_pass else 1.0
                model.__dict__['_pass_i']=int(pass_i)
                _prb=probe_pre(model,cfg,olds,t,vals) if (vi in tuple(cfg.probe_visits) and olds and cfg.dream_bank and cfg.bank_targets) else None
                if cfg.cd_teacher=='domain' and float(model.__dict__.get('_real_w',1.0))==0.0 and ts in model.__dict__.get('_dom_P',{}):
                    dv_=model.embed.weight.device; model.__dict__['_cd_P']={k_:v_.to(dv_) for k_,v_ in model.__dict__['_dom_P'][ts].items()}
                    print(f"  [teacher] slot {ts}: the conduit teacher is the model saved at the end of this slot's last visit")
                _les_=bool(cfg.trace_lesion) and pass_i>=int(cfg.trace_lesion_pass) and int(t) in tuple(int(z_) for z_ in cfg.trace_lesion)
                if _les_: print(f"  [trace lesion] {_lab(cfg,t)}: visit SKIPPED (no traces, no replay; its old dreams stay)")
                if int(getattr(cfg,'bl_adapter',0))>0 and model.__dict__.get('_bl_first_done'):   # 14 Nov BASELINE: per-episode adapters, trunk frozen after the first visit
                    from platypus.baselines import ad_train
                    ad_train(model, cfg, _gv, ts)
                else:
                    if vi==0 and int(getattr(cfg,'inf_copy_warm',0))>0 and not _les_:   # 15 Dec kra129: COPY WARM-UP before the first visit
                        try:
                            from platypus.inference.distill import copy_warmup
                            copy_warmup(model,cfg,ts,get=_gv)
                        except Exception as e_cw: print(f"  [COPY WARM-UP] unavailable ({type(e_cw).__name__}: {e_cw})"[:240],flush=True)
                    opt=(opt if _les_ else train_domain(model, None, meta_opt, opt, _gv, ts, prior_buffer, cfg))
                    if float(getattr(cfg,'inf_copy_protect',0.0) or 0.0)>0 or str(getattr(cfg,'inf_win_sched','') or ''):
                        try:
                            from platypus.inference.distill import copy_protect_report
                            copy_protect_report(model,cfg,vi+1)
                            if model.__dict__.get('_winsched'): print(f"  [STARTING SMALL | visit {vi+1}] (inf_win_sched) steps at each cut window length: {dict(sorted(model.__dict__.pop('_winsched').items()))}",flush=True)
                        except Exception as e_pr: print(f"  [COPY PROTECT] report unavailable ({type(e_pr).__name__}: {e_pr})"[:240],flush=True)
                    if float(getattr(cfg,'inf_rt_rename',0.0) or 0.0)>0:
                        try:
                            from platypus.inference.rtread import rt_rename_report
                            rt_rename_report(model,cfg,vi+1)
                        except Exception as e_rr: print(f"  [CONSISTENT RENAMING] report unavailable ({type(e_rr).__name__}: {e_rr})"[:240],flush=True)
                    if float(getattr(cfg,'inf_copy_keep',0.0) or 0.0)>0:
                        try:
                            from platypus.inference.distill import copy_keep_report
                            copy_keep_report(model,cfg,vi+1)
                        except Exception as e_ck: print(f"  [COPY KEEP] report unavailable ({type(e_ck).__name__}: {e_ck})"[:240],flush=True)
                model.__dict__['_bl_first_done']=True
                if float(getattr(cfg,'bl_ewc',0.0))>0:                           # 14 Nov BASELINE: online EWC anchor and Fisher at the visit's end
                    from platypus.baselines import ewc_update
                    ewc_update(model, cfg, train_of(t,pass_i), ts)
                if int(cfg.pu_cons_steps)>0 and not _les_ and float(model.__dict__.get('_real_w',1.0))==0.0:   # cg19 CONSOLIDATION PHASE
                    _sd_=set(int(z_) for z_ in schedule[:vi]); pu_consolidate(model,cfg,t,ts,vals,[(d_,_S(d_)) for d_ in range(NDOM) if d_!=t and d_ in _sd_],_S)
                if cfg.inf_on and not _les_ and _sinf_:                         # cg26i SLEEP KEYED BY THE INFERRED DOMAIN: sleep sees slots only - the current slot, the other slots
                    s2t_=model.__dict__['_s2t']; sl_=[int(z_) for z_ in dict.fromkeys(shist_) if int(z_)!=int(ts) and int(z_) in s2t_]   #   visited, identity slot map; held-out
                    vs_={s0_:vals[s2t_[s0_]] for s0_ in list(sl_)+[int(ts)]}                    #   text for the brakes is that of the text last routed to each slot
                    print(f"  [inference SLEEP KEYED BY SLOT] slot {int(ts)} (routed text: {PILE_DOMAINS[t][:10]}), other slots {sl_}",flush=True)
                    inf_sleep(model,cfg,int(ts),int(ts),vs_,[(s0_,s0_) for s0_ in sl_],lambda q_: q_)
                elif cfg.inf_on and not _les_: inf_sleep(model,cfg,t,ts,vals,[(d_,_S(d_)) for d_ in range(NDOM) if d_!=t and d_ in set(int(z_) for z_ in schedule[:vi])],_S)   # cg20
                if cfg.cd_teacher=='domain':                                    # PER-DOMAIN TEACHER: save the model as it was at this visit's end
                    model.__dict__.setdefault('_dom_P',{})[ts]={k_:(p_.detach().to('cpu',copy=True) if p_.is_cuda else p_.detach().clone()) for k_,p_ in model.named_parameters()}
                if _prb is not None: probe_post(model,cfg,_prb,vi,vals)
            finally:
                if _pb is not None: cfg.batch_size,cfg.steps_per_task,cfg.dream_batch,cfg.lr,cfg.dream_early_steps=_pb
            if cfg.infer_ctx: _les_ or slot_ref(model,cfg,(_gv.last),ts); shist_.append(ts)
            if cfg.slot_mem and model.__dict__.get('_smem',{}).get(ts):
                print("  [slot memory] slot "+str(ts)+": mean |S_d| per head, per block: "+' '.join(f"{float(v_.norm(dim=(1,2)).mean()):.2f}" for v_ in model._smem[ts].values())+f" | slots with memory {len(model._smem)}")
            model.__dict__['_s0_train']=None
            if int(cfg.lm_rank)>=0 and float(model.__dict__.get('_real_w',1.0))==0.0: lora_merge(model, cfg, olds, ts)   # REM-like DREAM MERGE
            if cfg.dream_bank and cfg.dream and vi<len(schedule)-1:
                bank_refresh(model, cfg, ts)
                if int(getattr(cfg,'infer_drift_fix',0)) and ts in model.__dict__.get('_bank',{}):   # cg20x: drift reference for routing
                    Xr_=model.__dict__['_bank'][ts][:16].long().to(model.embed.weight.device)
                    model.__dict__.setdefault('_bank_ref',{})[ts]=_slot_score(model,[Xr_[:,:-1]],[Xr_[:,1:]],ts)[0]   # the domain's dreams (v9h: not after the final visit - never read)
        object.__setattr__(model,'_live_dom',None)
        # add this domain's examples to the prior buffer (for future forgetting signal) - none when data_free
        for _ in range(0):
            bx,by=train_of(t,pass_i)(); prior_buffer.append((bx,by,t))
        if cfg.data_free and not cfg.topic_mode and not _eo: fold_domain_covariance(model, (ts) if cfg.n_passes>1 else None)                 # running input covariance -> 'old domains'
        for _ in range(cfg.replay_buffer_batches):          # separate, larger REPLAY store (bytes: stored compactly)
            bx,by=train_of(t,pass_i)(); model._replay_buffer.append((bx.to(torch.uint8),by.to(torch.uint8),(ts if float(getattr(cfg,'bl_er',0.0))>0 else t)))   # (ER baseline: by slot)
        # snapshot this domain's usage as "home" (polarization feature = deviation from it)
        with torch.no_grad():
            for b in model.blocks:
                b.unit_home.copy_(b.unit_usage); b.mlp_home.copy_(b.mlp_usage)
        if cfg.log_locality:
            dom_use=[b.mlp_usage.detach().cpu().numpy().copy() for b in model.blocks]
            if t>0:
                ms=[locality_metrics(W0[i][0],b.mlp_in.weight.detach().cpu().numpy(),W0[i][1],
                                     b.mlp_out.weight.detach().cpu().numpy(),dom_use[i],prior_imp[i],cfg.locality_k)
                    for i,b in enumerate(model.blocks)]
                avg={key:float(np.mean([m[key] for m in ms])) for key in ms[0]}
                locality_log.append(avg)
                print(f"  [locality] cluster={avg['cluster']:+.3f} damage_locality={avg['damage_locality']:+.3f} "
                      f"neigh_R2_gain={avg['neigh_r2_gain']:+.3f} own_neigh_corr={avg['own_neigh_corr']:+.2f}")
            for i in range(len(model.blocks)):
                u=dom_use[i]; prior_imp[i]=prior_imp[i]+u/(u.mean()+1e-8)
        if cfg.use_write_threshold and not cfg.topic_mode and not _eo: update_importance(model, cfg)
        if (cfg.imp_revisit or cfg.imp_combine=='max') and not _eo: revisit_end(model,cfg,ts)
        if t==cfg.lock_after_domains-1 and cfg.route_mode=='none':
            model.lock_distinctness()   # no routing: lock is a no-op for computation; skip switch-cost evals
            pre_lock=post_lock=[bpc_m_q for bpc_m_q in [None]*(t+1)]
        elif t==cfg.lock_after_domains-1:
            # ROUTING-SWITCH COST: the lock switches routing from uniform to distinctness-based.
            # Score every trained domain just before and just after it. Eval passes nudge the
            # (not-yet-locked) distinctness scale, so snapshot/restore it: training is unchanged.
            fs=model.feat_scale.clone()
            pre_lock=[bpc(model,vals[q],q) for q in range(t+1)]
            model.feat_scale.copy_(fs)
            model.lock_distinctness()   # freeze reference (= prose cluster over first domains)
            if cfg.route_writes: calibrate_affinity(model, cfg, t+1)
            post_lock=[bpc(model,vals[q],q) for q in range(t+1)]
            for q in range(t+1):
                print(f"  [routing switch] {PILE_DOMAINS[q][:12]:12} pre-lock {pre_lock[q]:.3f} -> post-lock "
                      f"{post_lock[q]:.3f} (switch cost {post_lock[q]-pre_lock[q]:+.3f})")
            print(f"  [distinctness reference LOCKED after {cfg.lock_after_domains} domains - routing now stable, reference=prose cluster]")
        with torch.no_grad():
            for b in model.blocks:
                b.unit_usage.zero_(); b.mlp_usage.zero_()
        end_pass=(vi%NDOM==NDOM-1)
        for prev in (seen_d if (end_pass or not cfg.lean or cfg.fz_diag or cfg.sim_diag) else [t]): bpc_m[vi][prev]=bpc(model,vals[prev],_S(prev))   # lean: all domains at pass ends
        from platypus.inference.readouts import _gpu_mem_line                   # 9 Nov: where GPU memory goes outside PyTorch's allocator (a leak of ~78 GiB by the end)
        _gpu_mem_line(f"visit {vi+1}")
        if int(getattr(cfg,'sticky_router_eval',0)) and end_pass:              # 9 Nov STICKY ROUTING on mixed held-out streams, with the rule cascade's signals as gates (readout)
            from platypus.inference.sticky import sticky_router_readout
            sticky_router_readout(model,cfg,lambda: [stream_bytes(d,vseed_(i),500_000) for i,d in enumerate(PILE_DOMAINS)],sorted(set(seen_d)),_S,f"visit {vi+1}")
        if int(getattr(cfg,'inf_open_diag',0)) and cfg.inf_on:                 # OPEN-ENDED READOUTS: why held-out wordings fail open-ended; rung 3 keys at pass ends
            from platypus.inference.openread import open_diag
            open_diag(model,cfg,_inf_store(model),_S,f"visit {vi+1}",keys=end_pass)
        if int(getattr(cfg,'inf_preq',0)) and cfg.inf_on:                       # 13 Nov PREQUENTIAL BITS ON KNOWLEDGE (inference.compress; readout)
            from platypus.inference.compress import preq_bits
            preq_bits(model,cfg,vals,sorted(set(seen_d)),(schedule[vi+1] if vi+1<len(schedule) else None),_S,_inf_store(model),f"visit {vi+1}")
        if int(getattr(cfg,'inf_ku',0)):                                        # 16 Nov KEYED CONTINUATION UNITS (inference.kunits): store this visit's text, then the readout
            try:
                from platypus.inference.kunits import ku_fill, ku_readout
                raw_=raw_tr_[t][pass_i*(len(raw_tr_[t])//npass_):(pass_i+1)*(len(raw_tr_[t])//npass_)] if fresh_ else stream_bytes(PILE_DOMAINS[t],tseed_(t),TRN_)
                ku_fill(model,cfg,raw_); ku_readout(model,cfg,vals,sorted(set(seen_d)),(schedule[vi+1] if vi+1<len(schedule) else None),_S,f"visit {vi+1}")
            except Exception as e9_: _fail('runner:ku'); print(f"  [KEYED UNITS] unavailable ({type(e9_).__name__}: {e9_})"[:240],flush=True)
        if int(getattr(cfg,'grad_eval',0))>=2 and not (cfg.n_passes>1 and end_pass):   # cg27a GRADUATION SERIES: reliance on the private parts per domain after every visit
            from platypus.inference.residual import grad_readout                  #   (all on vs all off; the full breakdown at pass ends)
            grad_readout(model,cfg,vals,sorted(set(seen_d)),_S,f"visit {vi+1}",lite=True)
        if cfg.head_select_eval:                         # label-free: every seen domain at pass ends (single pass: every visit, or with
            for prev in (seen_d if ((cfg.n_passes==1 and not cfg.diag_light) or end_pass) else [t]):     # diag_light current + end only)
                for mode,r_ in bpc_inferred_modes(model,vals[prev],_S(prev),len(model._slots) if cfg.infer_ctx else len(seen_d),tuple(cfg.head_select_eval),cfg).items():
                    alt_m.setdefault(mode,{})[(vi,prev)]=r_
        if int(getattr(cfg,'mix_eval',0)) and end_pass:   # MIXED-TEXT READOUT: several slots active at once (readout only)
            try: mix_text_eval(model,vals,seen_d,_S,cfg,tag=f' | visit {vi+1}')
            except Exception as e_: _fail('runner:368'); print(f"  [mixed text] skipped: {repr(e_)[:160]}")
        post[t]=bpc_m[vi][t]; last_visit[t]=vi; post_hist.setdefault(pass_i,{})[t]=post[t]
        post_w[t]=bpc_weights(model,vals[t],_S(t))                             # the same domain, fast store off (weights only): the headline
        print(f"  post-train BPC: {post[t]:.3f}  (width {model.blocks[0].d_state})"
              +(f" | before this visit {pre_visit[t][pass_i]:.3f}, after previous visit {post_hist[pass_i-1][t]:.3f}" if (pass_i>0 and pass_i in pre_visit.get(t,{}) and t in post_hist.get(pass_i-1,{})) else ""))
        cl=(getattr(model,'_cross_log',None) or {}).get(t)
        if cl: print('  [cross] mean |gain| on each earlier domain\'s specific shunt: '+' '.join(f'{PILE_DOMAINS[j][:6]} {g:.3f}' for j,g in zip(sorted(model._spec)[:len(cl)],cl)))
        if getattr(model,'_spec',None) and t in model._spec:
            nz=sum(int((v!=0).sum()) for v in model._spec[t].values()); print(f'  [specific shunt] {nz/1e6:.2f}M weights kept for this domain')
        dsn=model.__dict__.pop('_dreamstat',None)
        if dsn: dsn={d:[(float(a) if torch.is_tensor(a) else a) for a in v] for d,v in dsn.items()}; dsn={d:v[:4]+[int(round(v[4]))] for d,v in dsn.items()}
        if dsn:
            dream_log[vi]={d:w_[0]/max(w_[1],1) for d,w_ in dsn.items()}
            rbl=[r for r in (getattr(model,'_rb_log',None) or []) if r[0]==t]
            print('  [dream outliers] batches with dream KL > 1 / robust mean KL: '+' '.join(f'{_lab(cfg,d)} {v[4]}/{v[1]} {v[3]/max(v[1],1):.4f}' for d,v in sorted(dsn.items())))
            for d,(kw,txt,lmin,pr) in sorted((model.__dict__.pop('_dworst',None) or {}).items()):
                if kw>1.0:
                    print(f'  [worst dream] {_lab(cfg,d)} batch KL {kw:.1f}, live min log-prob {lmin:.0f}: '+repr(txt[:100]))
                    if pr: print('      max |.| per block (input, gate pre-act, SSM pred, gated, MLP act): '
                                 +' | '.join(f'{a:.0f} {g:.0f} {q:.0f} {z:.0f} {m_:.0f}' for a,g,q,z,m_ in pr[:-1])
                                 +f' || final features {pr[-1][0]:.0f}, logit range {pr[-1][1]:.0f}')
            print('  [dream KL] mean KL to main weights on each old domain\'s DREAMS (weight %.1f): '%cfg.dream_weight
                  +' '.join(f'{_lab(cfg,d)} {w_:.4f}' for d,w_ in sorted(dream_log[vi].items())))
            if int(getattr(cfg,'dream_forget_readout',0)):                   # kra167 readout: the label-free forgetting signal per old domain
                try:
                    RK9_=model.__dict__.get('_rowkl',{}); PS9_=model.__dict__.pop('_pool_stat',{}) or {}; SS9_=model.__dict__.pop('_shoff_stat',None)
                    SL9_=model.__dict__.get('_share_last',{}) or {}; tp9_=max(1,sum(PS9_.values()))
                    def _rk9(d):
                        v_=RK9_.get(d)
                        if v_ is None: return 'n/a'
                        v_=v_[torch.isfinite(v_)]; return f"{float(v_.mean()):.4f} ({int(v_.numel())} rows scored)" if v_.numel() else 'n/a'
                    print('  [FORGETTING SIGNAL | visit %d] per old domain: dream KL %s | mean row KL to stored targets, share of the domain draw, share of the POOLED rows: '%(vi+1,'(above)')
                          +' | '.join(f"{_lab(cfg,d)} {_rk9(d)}, {SL9_.get(d,float('nan')):.2f}, {PS9_.get(d,0)/tp9_:.2f}" for d in sorted(dream_log[vi]))
                          +(f" || SHARED-TRUNK REPLAY rows (private parts off): {SS9_[0]} of {SS9_[1]} ({SS9_[0]/max(1,SS9_[1]):.2f})" if SS9_ else ''),flush=True)
                except Exception as e9_: print(f"  [FORGETTING SIGNAL] unavailable ({type(e9_).__name__}: {e9_})"[:200],flush=True)
            if cfg.share_mode=='kl':                                         # cg10: next visits' dream shares follow the smoothed dream KL
                SG_=model.__dict__.setdefault('_share_sig',{})
                for d,w_ in dream_log[vi].items():
                    if d==model.__dict__.get('_self_slot'): continue           # cg15b: self-KL includes this visit's learning, not drift
                    SG_[d]=float(w_) if d not in SG_ else 0.5*SG_[d]+0.5*float(w_)
        ks=model.__dict__.pop('_klstat',None)
        if ks: ks={d:[(float(a) if torch.is_tensor(a) else a) for a in v] for d,v in ks.items()}
        if ks:
            kl_log[vi]={d:(w_[0]/max(w_[2],1),w_[1]/max(w_[2],1)) for d,w_ in ks.items()}
            print('  [shunt KL] mean KL to main weights / mean weight per old domain: '+' '.join(f'{_lab(cfg,d)} {a:.4f}/{w:.2f}' for d,(a,w) in kl_log[vi].items()))
        if getattr(model,'_reserve',None):
            ev=model._recruit_log.get(t,[])
            print(f"  [reserve] {PILE_DOMAINS[t]}: activated state {sum(e[1] for e in ev)} / MLP {sum(e[2] for e in ev)} units in {len(ev)} "
                  f"block-events | active per block state "+",".join(str(b.d_state) for b in model.blocks)
                  +" MLP "+",".join(str(b.mlp_hidden) for b in model.blocks)
                  +f" | reserve left state {model._reserve[0].Wk.shape[0]} MLP {model._reserve[0].min.shape[0]} (block 0)")
        # update running difficulty average (for the difficulty-relative widening trigger)
        seen=[post[k] for k in dict.fromkeys(int(z_) for z_ in schedule[:vi+1]) if post[k] is not None]   # cg26i ORDER-SAFE: the domains seen so far, not 0..t
        train_domain._avg_difficulty=float(np.mean(seen))
        if model._orth is not None and t>0:
            orth_log[t]=orth_summary(model._orth.log, t, cfg.orth_energies)
            if orth_log[t] is not None: print_orth(orth_log[t], PILE_DOMAINS[t], cfg.orth_energies)
        rcs=model.__dict__.pop('_recon_stat',None)
        if rcs: model.__dict__.setdefault('_recon_log',{})[t]={li:v[0]/max(v[1],1e-12) for li,v in rcs.items()}
        rsh=model.__dict__.pop('_recon_share',None)
        if rcs: print('  [reconsolidation] mean squared output error on dreams before each correction, relative to the output energy: '
                      +' '.join(f'b{li} {v[0]/max(v[1],1e-12):.4f}' for li,v in sorted(rcs.items()))
                      +(f' | dream tokens corrected (one-sided) {rsh[0]/max(rsh[1],1):.2f}' if rsh else ''))
        ba=model.__dict__.pop('_battr_acc',None)
        if ba:
            battr_log[t]={g:(v[0]/v[2],v[1]/v[2],v[3]/v[2]) for g,v in ba.items()}
            order=[g for g in ['emb']+[f'b{i}' for i in range(len(model.blocks))]+['all'] if g in battr_log[t]]
            print('  [block attribution] this domain\'s learning, each part alone on the main weights (data-free): benefit (current-loss '
                  'drop) / change (old heads\' dream KL) / SIGNED harm (old heads\' loss change on samples from their byte-pair statistics): '
                  +' | '.join(f"{g} {battr_log[t][g][0]:+.4f}/{battr_log[t][g][1]:.4f}/{battr_log[t][g][2]:+.4f}" for g in order)
                  +(''))
        if cfg.n_passes>1 and end_pass:                 # PASS SUMMARY
            fin_=[bpc_m[vi][d] for d in range(NDOM)]; po_=[post_hist.get(pass_i,{}).get(d,post[d] if post[d] is not None else fin_[d]) for d in range(NDOM)]
            fg_=[fin_[d]-po_[d] for d in range(NDOM) if d!=t]
            al_={m:float(np.mean([alt_m[m][(vi,d)][0] for d in range(NDOM)])) for m in cfg.head_select_eval}
            pass_log.append({'pass':pass_i,'final':fin_,'post':po_,'bpc':float(np.mean(fin_)),'forget':float(np.mean(fg_)),'alt':al_,
                             'pre':[pre_visit.get(d,{}).get(pass_i) for d in range(NDOM)]})
            print(f"\n  ===== PASS {pass_i+1} SUMMARY: mean BPC {np.mean(fin_):.3f} | mean forgetting since each domain's visit {np.mean(fg_):+.3f} | label-free "
                  +" ".join(f"{m} {x_:.3f}" for m,x_ in al_.items())+" =====")
            if 'heads' in al_:                                                     # issue #23: inferred - given, with its sign, and the spread over domains
                dl_=[alt_m['heads'][(vi,d)][0]-fin_[d] for d in range(NDOM)]
                print(f"    [label-free] INFERRED - GIVEN: mean {np.mean(dl_):+.4f} (range {min(dl_):+.4f} to {max(dl_):+.4f}) | per domain "
                      +" ".join(f"{PILE_DOMAINS[d][:6]} {dl_[d]:+.4f}" for d in range(NDOM)),flush=True)
            if int(getattr(cfg,'grad_eval',0)):                                  # cg27a GRADUATION at each pass end
                from platypus.inference.residual import grad_readout
                grad_readout(model,cfg,vals,sorted(set(seen_d)),_S,f"PASS {pass_i+1}")
            if int(getattr(cfg,'inf_resid',0)) and cfg.inf_on:
                from platypus.inference.residual import resid_readout
                resid_readout(model,cfg,_inf_store(model),[stream_bytes(d,vseed_(i),500_000) for i,d in enumerate(PILE_DOMAINS)],sorted(set(seen_d)),_S,f"PASS {pass_i+1}")
            CLp_=[r_ for r_ in model.__dict__.get('_pucons_log',[])]
            if CLp_:
                print(f"    [consolidation] so far: {len(CLp_)} phases | median gap recovered {100*np.median([r_[5] for r_ in CLp_]):.0f}% | held-out with private units "
                      f"{np.mean([r_[2]-r_[1] for r_ in CLp_]):+.4f} per phase | old domains {np.nanmean([r_[7]-r_[6] for r_ in CLp_]):+.4f} per phase | "
                      f"retired {sum(r_[8] for r_ in CLp_)}, evicted {sum(r_[9] for r_ in CLp_)}")
            if cfg.trace_lesion and pass_i>=int(cfg.trace_lesion_pass):
                LS_=[int(z_) for z_ in cfg.trace_lesion]; pv_=pass_i-1
                ch_=[(d,fin_[d]-post_hist.get(pv_,{}).get(d,float('nan'))) for d in LS_]
                wt_=[pre_visit.get(d,{}).get(pass_i)-post_hist.get(pv_,{}).get(d,float('nan')) for d in range(NDOM) if d not in LS_ and pre_visit.get(d,{}).get(pass_i) is not None and d in post_hist.get(pv_,{})]
                print(f"    [trace lesion] pass {pass_i+1}, no visit: "+" | ".join(f"{_lab(cfg,d)} {post_hist.get(pv_,{}).get(d,float('nan')):.3f} -> {fin_[d]:.3f} ({c_:+.3f})" for d,c_ in ch_)
                      +f" || the other domains while WAITING for their visit: mean {np.mean(wt_) if wt_ else float('nan'):+.3f} (max {max(wt_) if wt_ else float('nan'):+.3f})")
            for d in range(NDOM):
                pv=pre_visit.get(d,{}).get(pass_i)
                print(f"    {PILE_DOMAINS[d][:18]:18} end of pass {fin_[d]:.3f} | post-train {po_[d]:.3f}"
                      +(f" (pass {pass_i}: {post_hist[pass_i-1][d]:.3f}, {po_[d]-post_hist[pass_i-1][d]:+.3f})" if (pass_i>0 and d in post_hist.get(pass_i-1,{})) else "")
                      +(f" | before relearning {pv:.3f} (forgotten since last visit {pv-post_hist[pass_i-1][d]:+.3f})" if (pv is not None and d in post_hist.get(pass_i-1,{})) else "")
                      +f" | forgetting {fin_[d]-po_[d]:+.3f}")
        if _ck_id is not None and ((vi+1)%_ckpt.ck_every()==0 or vi==len(schedule)-1):   # CHECKPOINTS: the state after this visit
            _lv=locals(); ldr_={'vals':[_ckpt.ck_loader_state(f_) for f_ in vals]}
            if trains is None: ldr_['trp']={k_:_ckpt.ck_loader_state(f_) for k_,f_ in trp_.items()}
            else:
                ldr_['trains']=[_ckpt.ck_loader_state(f_) for f_ in trains]
            try:
                sz_,sec_=_ckpt.ck_save(vi,len(schedule),cfg,model,{k_:_lv[k_] for k_ in CK_LOCALS if k_ in _lv},ldr_,time.perf_counter()-_t_run,_ck_id)
                print(f"  [checkpoint] saved after visit {vi} of {len(schedule)}: {sz_/2**20:.0f} MB in {sec_:.1f}s",flush=True)
            except Exception as e_:
                if os.environ.get('PLATYPUS_CKPT_STRICT','0')=='1': raise
                print(f"  [checkpoint] NOT saved after visit {vi} ({repr(e_)[:300]}); the run goes on without a new checkpoint",flush=True)
            del _lv,ldr_
            if _ckpt.ck_stop_after(vi):
                print(f"  [checkpoint] PLATYPUS_CKPT_STOP_AFTER={vi}: stopping here (exit 75)",flush=True); sys.stdout.flush(); os._exit(75)
        _sv9=os.environ.get('PLATYPUS_STOP_AFTER_VISITS','').strip()             # 1 Dec kra67: end the run cleanly after N visits (sleeps included), no checkpoints needed
        if _sv9.isdigit() and int(_sv9)>0 and vi+1==int(_sv9):
            if _pf9 is not None: _pf9._ft_total()                              # 4 Dec kra74: the function times of the last visit and the whole run before an early stop
            print(f"  [run] PLATYPUS_STOP_AFTER_VISITS={_sv9}: stopping after visit {vi+1} of {len(schedule)} (exit 0)",flush=True); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
    alt={}
    for mode,M in alt_m.items():
        L_=len(PILE_DOMAINS)-1; VL=len(schedule)-1; lastd=schedule[-1]
        fin=[M[(VL,q)][0] for q in range(L_+1)]; pst=[M.get((last_visit.get(q,VL),q),M[(VL,q)])[0] for q in range(L_+1)]
        acc=[M[(VL,q)][1] for q in range(L_+1)]
        alt[mode]={'final':fin,'post':pst,'bpc':float(np.mean(fin)),'forget':float(np.mean([fin[q]-pst[q] for q in range(L_+1) if q!=lastd])),'acc':acc}
        print(f"  [inferred heads: {mode}] final BPC {alt[mode]['bpc']:.3f} forget {alt[mode]['forget']:+.3f} | "
              f"domain inferred correctly (token share, final): "+" ".join(f"{PILE_DOMAINS[q][:6]} {acc[q]:.2f}" for q in range(L_+1)))
    print("\n=== REAL FORGETTING ===")
    fg=[]
    for p in range(len(PILE_DOMAINS)):
        final=bpc_m[-1][p]; post[p]=final if post[p] is None else post[p]; f=final-post[p]
        if p!=schedule[-1]: fg.append(f)
        print(f"  {PILE_DOMAINS[p][:12]:12} | post {post[p]:.3f} | final {final:.3f} | forget {f:+.3f}")
    mf=float(np.mean(fg)); mb=float(np.mean([bpc_m[-1][p] for p in range(len(PILE_DOMAINS))]))
    fin_w=[bpc_weights(model,vals[p],_S(p)) for p in range(len(PILE_DOMAINS))]; fgw=[]   # WEIGHTS ONLY (fast store off): the headline; the table above has the store on
    print("\n=== REAL FORGETTING, WEIGHTS ONLY (fast store off; the table above has the store on) ===")
    for p in range(len(PILE_DOMAINS)):
        pw_=fin_w[p] if post_w[p] is None else post_w[p]; f=fin_w[p]-pw_
        if p!=schedule[-1]: fgw.append(f)
        print(f"  {PILE_DOMAINS[p][:12]:12} | post {pw_:.3f} | final {fin_w[p]:.3f} | forget {f:+.3f} | store on: final {bpc_m[-1][p]:.3f}")
    mfw=float(np.mean(fgw)); mbw=float(np.mean(fin_w))
    print(f"HEADLINE WEIGHTS ONLY (fast store off): FORGETTING {mfw:+.3f} | FINAL BPC {mbw:.3f} || with the fast store on: FORGETTING {mf:+.3f} | FINAL BPC {mb:.3f}",flush=True)
    from platypus.inference.readouts import _gpu_mem_mark, _gpu_mem_report
    _gpu_mem_report('end of training, before freeing generation graphs')
    from platypus.conduit import release_gen_graphs
    n9g_=release_gen_graphs('end of training'); print(f"  [GPU MEMORY] generation graphs released at the end of training ({n9g_[0]} sets, {n9g_[1]} slot graphs); generation runs eager from here",flush=True)
    _gpu_mem_report('end of training, after freeing generation graphs')
    if cfg.inf_on: inf_eval(model,cfg,_inf_store(model),"END OF RUN"); _gpu_mem_mark('after END eval'); inf_final_bpc(model,cfg,vals,_S); _gpu_mem_mark('after final BPC and CLS probes')
    if int(getattr(cfg,'inf_open_diag',0)) and cfg.inf_on:
        from platypus.inference.openread import open_diag
        open_diag(model,cfg,_inf_store(model),_S,"END OF RUN",keys=True); _gpu_mem_mark('after open diagnostic')
    if int(getattr(cfg,'inf_resid',0)) and cfg.inf_on:                          # cg27a MEMORY RESIDUAL (no gist): what the trunk still cannot predict of what the store holds
        from platypus.inference.residual import resid_readout
        resid_readout(model,cfg,_inf_store(model),[stream_bytes(d,vseed_(i),500_000) for i,d in enumerate(PILE_DOMAINS)],sorted(set(schedule)),_S,"END OF RUN"); _gpu_mem_mark('after memory residual')
    if int(getattr(cfg,'inf_selcmp',0)) and cfg.inf_on:                          # SELECTOR COMPARISON: trained JEPA selector against CCA / SFA / TF-IDF
        from platypus.inference.selcmp import selector_compare
        selector_compare(model,cfg,_inf_store(model),_S,"END OF RUN"); _gpu_mem_mark('after selector comparison')
    if int(getattr(cfg,'inf_rdr_judge',0)):                                      # cg27a RELATION JUDGE ON PROSE (Re-DocRED pairs, trunk alone)
        from platypus.inference.residual import pair_judge_readout
        pair_judge_readout(model,cfg,_S,"END OF RUN"); _gpu_mem_mark('after relation judge')
    if int(getattr(cfg,'grad_eval',0)):                                          # cg27a GRADUATION: private parts off, per slot
        from platypus.inference.residual import grad_readout
        grad_readout(model,cfg,vals,sorted(set(schedule)),_S,"END OF RUN"); _gpu_mem_mark('after graduation')
    _pf9=__import__('sys').modules.get('platypus.profiling')
    if _pf9 is not None: _pf9._ft_total()
    dc9_=model.__dict__.pop('_deferred_ceiling',None)                           # 9 Nov: the composition-ceiling tests run LAST (they can fill the GPU)
    if dc9_ is not None:
        try: dc9_()
        except Exception as e9_: print(f"  [inference CEILING] unavailable ({type(e9_).__name__}: {e9_})"[:200],flush=True)
    print(f"\nMEAN FORGETTING: {mf:+.3f} | MEAN FINAL BPC: {mb:.3f}")
    _F9=__import__('platypus.common',fromlist=['_FAILS'])._FAILS                  # issue #28: every print-and-continue handler that fired during the run
    if _F9:
        cnt9_={}
        for w_,t_,m_ in _F9: cnt9_.setdefault((w_,t_),[0,m_])[0]+=1
        print(f"FAILURES: {len(_F9)} ({len(cnt9_)} distinct) - "+" | ".join(f"{w_} {t_} x{c_[0]}: {c_[1][:80]}" for (w_,t_),c_ in sorted(cnt9_.items(),key=lambda x_: -x_[1][0])[:20]),flush=True)
    else: print("FAILURES: none",flush=True)
    if 'heads' in alt:                                                            # HEADLINE (issue #23): the slot inferred from the text itself
        dl9_=[alt['heads']['final'][q]-bpc_m[-1][q] for q in range(len(PILE_DOMAINS))]
        print(f"  [label-free] INFERRED - GIVEN at the end: mean {np.mean(dl9_):+.4f} (range {min(dl9_):+.4f} to {max(dl9_):+.4f}) | per domain "
              +" ".join(f"{PILE_DOMAINS[q][:6]} {dl9_[q]:+.4f}" for q in range(len(PILE_DOMAINS))),flush=True)
        print(f"HEADLINE (label-free: each test window's slot inferred from the text, heads posterior): FORGETTING {alt['heads']['forget']:+.3f} | FINAL BPC {alt['heads']['bpc']:.3f} "
              f"|| with the slot given (task-incremental): {mf:+.3f} / {mb:.3f}",flush=True)
    if cfg.recon_diag: (replay_diag if cfg.recon_mark else recon_fidelity)(model,cfg,vals,NDOM,_S)
    orc_=None
    interf=None; hc_=getattr(model,'_hconf_last',None)
    wall_run=time.perf_counter()-_t_run; tl_=getattr(model,'_timing_log',{})
    if tl_: print(f"RUN WALL-CLOCK: {wall_run/60:.1f} min in total (training {sum(v['wall'] for v in tl_.values())/60:.1f} min, of which dream sampling "
                  f"{sum(v['dream'] for v in tl_.values())/60:.1f} min; evaluation and diagnostics the rest) | {np.mean([v['ms'] for v in tl_.values()]):.0f} ms per regular step")
    vl_=getattr(model,'_vlog',None)
    if vl_: print("  [visit length] steps per visit: "+" ".join(f"{PILE_DOMAINS[d][:6]} {L_}" for d,(g_,L_,b_) in sorted(vl_.items()))
                  +f" | total {sum(L_ for g_,L_,b_ in vl_.values())+cfg.steps_per_task*(NDOM-len(vl_))} vs {cfg.steps_per_task*NDOM} budget")
    return {'_model':model,'_slot':_S,'_vals':vals,'_raw_vals':(lambda: [stream_bytes(d,vseed_(i),500_000) for i,d in enumerate(PILE_DOMAINS)]),'_schedule':list(schedule),'oracle':orc_,'vlen':vl_,'cov':getattr(model,'_cov_log',{}),'fsplit':getattr(model,'_fsplit_log',{}),'interf':interf,'hconf':(None if hc_ is None else (hc_[0],hc_[1].tolist())),'fdrift':getattr(model,'_fdrift_log',{}),
            'klpos':getattr(model,'_klpos_log',{}),'wall_run':wall_run,'forget':mf,'bpc':mb,'forget_w':mfw,'bpc_w':mbw,'per_domain':[bpc_m[-1][p]-post[p] for p in range(len(PILE_DOMAINS)) if p!=schedule[-1] and post[p] is not None],'passes':pass_log,'domains':list(PILE_DOMAINS),
            'gut_after_wiki':(bpc_m[1][0]-post[0]) if (len(bpc_m)>1 and bpc_m[1][0] is not None) else None,'locality':locality_log,'orth':orth_log,
            'post':list(post),'alt':alt,'topics':(({})),'kl':kl_log,'dream':dream_log,'fdiag':fd_log,'stale':getattr(model,'_stale_log',{}),'beta':getattr(model,'_beta_log',{}),'timing':getattr(model,'_timing_log',{}),'recon':getattr(model,'_recon_log',{}),'sleep':getattr(model,'_sleep_log',{}),'battr':battr_log,'bw_dyn':getattr(model,'_bw_dyn',None),'tbirths':getattr(model,'_tspawn_log',[]),'tcombine':getattr(model,'_tcombine_log',[]),'tmerges':getattr(model,'_tmerge_log',[]),'treuse':getattr(model,'_tswitch_log',[]),'rollbacks':getattr(model,'_rb_log',[]),'cross':{int(k):v for k,v in (getattr(model,'_cross_log',None) or {}).items()},'zeroshot':zeroshot,'curve':getattr(model,'_curve',{}),'width':model.blocks[0].d_state,'mlp_width':model.blocks[0].mlp_hidden,
            'recruit':getattr(model,'_recruit_log',{}),'merges':getattr(model,'_merge_log',[]),
            'final':[bpc_m[-1][q] for q in range(len(PILE_DOMAINS))],
            # decomposition (lock after domain L): for domains <=L, measure interference from the
            # post-lock score, so the one-off routing switch isn't counted as forgetting
            **({'switch_gut':post_lock[0]-pre_lock[0], 'wiki_on_gut':pre_lock[0]-post[0],
                'wiki_true_post':pre_lock[1] if len(pre_lock)>1 else float('nan'),
                'interf_forget':float(np.mean([bpc_m[-1][q]-(post_lock[q] if q<len(post_lock) else post[q])
                                              for q in range(len(PILE_DOMAINS)-1)]))}
               if (pre_lock is not None and pre_lock[0] is not None) else
               {'switch_gut':0.0,'wiki_on_gut':float('nan'),'wiki_true_post':float('nan'),'interf_forget':mf})}
