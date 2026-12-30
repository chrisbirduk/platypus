"""Weight protection: replay stiffness, projections, Kalman/Fisher factors, protected Muon, varpro head refits, probes."""
import math
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import weakref as _weakref
from platypus.common import (
    LOG2,
)
from platypus.gating import (
    _f32,
)


# ---------------- REPLAY-DRIVEN STIFFNESS (split weight-gradient multiply) ----------------
_STF={'on':False,'B':None,'ns':None,'dream_call':False}
_lin_fwd0=nn.Linear.forward
def stiff_mods(model): return [m for m in model.blocks.modules() if isinstance(m,nn.Linear) and type(m) is nn.Linear]
@torch.no_grad()
def stiff_post(sv):
    for p,p0,f in sv: p.copy_(p0+(p-p0)*f.to(p.dtype))

# ---------------- BACKPROP REDUCTION: closed-form protection, selective steps, prioritised bank rows, freezing, closed-form heads ----------------
_PJ={'on':False,'ns':None,'B':None,'dream_call':False}
def _pj_hook(mod,inp):
    if not _PJ['on'] or _PJ['ns'] is None: return
    x=inp[0]; B=_PJ['B']
    if x.dim()>=3 and x.shape[0]==B: xd=x[_PJ['ns']:]
    elif x.dim()==2 and B and x.shape[0]%B==0: xd=x[(x.shape[0]//B)*_PJ['ns']:]
    else: return
    xd=xd.detach().reshape(-1,x.shape[-1]).float()
    if xd.shape[0]==0: return
    C=xd.t().matmul(xd)/xd.shape[0]; d_=mod.__dict__; C0=d_.get('_pjC'); e=_PJ['eps']
    d_['_pjC']=C if C0 is None else C0.mul_(1-e).add_(C,alpha=e)
def proj_setup(model,cfg):
    _PJ['on']=bool(cfg.proj_lambda>0); _PJ['eps']=float(cfg.proj_eps)
    if not _PJ['on']: return
    for m in stiff_mods(model):
        if not m.__dict__.get('_pj_h'): m.register_forward_pre_hook(_pj_hook); m.__dict__['_pj_h']=True
    print(f"  [projection] closed-form protection on {len(stiff_mods(model))} trunk Linear layers, lambda {cfg.proj_lambda}"+(f" (+ dream KL every {max(1,cfg.dream_every)} steps)"))
@torch.no_grad()
def proj_post(sv,model,step):
    sh=[]
    for W,W0,P in sv:
        dW=W-W0; dP=dW.matmul(P.to(dW.dtype)); W.copy_(W0+dP)
        if step%90==0: sh.append(float(dP.norm()/dW.norm().clamp(min=1e-12)))
    if sh: print(f"      [projection] update norm kept after projection: mean {np.mean(sh):.3f} (min {np.min(sh):.3f}) over {len(sh)} layers")
def _ns5(G,steps=5):
    """Newton-Schulz orthogonalisation (Muon's quintic iteration); zero rows / columns are preserved."""
    a,b,c=3.4445,-4.7750,2.0315; X=G.to(torch.bfloat16) if G.is_cuda else G.float(); tr_=X.shape[0]>X.shape[1]   # bf16 on GPU (as in Muon)
    if tr_: X=X.t()
    X=X/(X.norm()+1e-7)
    for _ in range(steps): A=X@X.t(); X=a*X+(b*A+c*(A@A))@X
    X=X.float(); return X.t() if tr_ else X
def _ns5_batch(Zs,steps=5):
    """_ns5 for a list of SAME-SHAPE matrices in one batched call (per-matrix normalisation, identical iteration)."""
    a,b,c=3.4445,-4.7750,2.0315; X=torch.stack(Zs); X=X.to(torch.bfloat16) if X.is_cuda else X.float(); tr_=X.shape[1]>X.shape[2]
    if tr_: X=X.transpose(1,2)
    X=X/(X.norm(dim=(1,2),keepdim=True)+1e-7)
    for _ in range(steps): A=X@X.transpose(1,2); X=a*X+(b*A+c*(A@A))@X
    X=X.float(); X=X.transpose(1,2) if tr_ else X
    return list(X.unbind(0))
_MU={'gram':False}
def _ns5_gram_batch(Zs,steps=5,restart=3):
    """GRAM NEWTON-SCHULZ (Dao lab 2026): the same quintic iteration run on the small n x n Gram matrix R = X X^T (n = short side):
    Z = b R + c R^2, Q <- Q Z + a Q, R <- Z R Z (+ a terms in fp32), polar(X) = Q X; ONE RESTART before iteration `restart` (X <- Q X,
    R <- X X^T, Q <- I) keeps rounding's spurious negative eigenvalues bounded. fp16 GEMMs (values stay O(1)), fp32 accumulation and
    a-terms. Rectangular products: 4 instead of 10."""
    a,b,c=3.4445,-4.7750,2.0315; X=torch.stack(Zs).float(); tr_=X.shape[1]>X.shape[2]
    if tr_: X=X.transpose(1,2)
    dt=torch.float16 if X.is_cuda else torch.float32
    mm=lambda p,q: torch.matmul(p.to(dt),q.to(dt)).float()               # small n x n products: fp16 GEMM, fp32 result
    X=(X/(X.norm(dim=(1,2),keepdim=True)+1e-7)).to(dt)                     # the big matrix is cast ONCE and stays in fp16
    R=torch.matmul(X,X.transpose(1,2)).float(); Q=None; I=torch.eye(X.shape[1],device=X.device)
    for t in range(1,steps+1):
        if t==restart and Q is not None: X=torch.matmul(Q.to(dt),X); R=torch.matmul(X,X.transpose(1,2)).float(); Q=None
        Z=b*R+c*mm(R,R)
        Q=(Z+a*I) if Q is None else mm(Q,Z)+a*Q
        RZ=mm(R,Z)+a*R; R=mm(Z,RZ)+a*RZ
    X=torch.matmul(Q.to(dt),X).float(); X=X.transpose(1,2) if tr_ else X
    return list(X.unbind(0))
_KF={'on':False,'acc':None}
def _kf_hook(mod,inp,out):
    if not _KF['on'] or not out.requires_grad: return
    A_=_KF['acc']; k_=id(mod); nr_=_KF.get('nreal'); md_=_KF['maxdim']
    shc_=_KF.get('share')                                                 # SHARED INPUT: one covariance per input tensor (kf_share_a)
    def _cov(rows_,tag_):
        if shc_ is not None:
            e0_=shc_.get((id(inp[0]),tag_))
            if e0_ is not None and e0_[0]() is inp[0]: return e0_[1]
        r0_=rows_.detach().reshape(-1,inp[0].shape[-1]); ck_=int(_KF.get('chunk',0) or 0)
        if ck_>0 and r0_.shape[0]>ck_:                                    # 27 Dec kra190 (kf_chunk): the fp32 copy made a chunk of rows at a time, so
            c0_=None                                                       #   the hook never holds a whole fp32 copy of a wide input (GPU kra188 visit 5
            for i0_ in range(0,r0_.shape[0],ck_):                          #   OOM: a 1.59 GiB square of the 13056-wide input); same sums, other order
                a0_=r0_[i0_:i0_+ck_].float(); t0_=(a0_.t()@a0_) if a0_.shape[1]<=md_ else a0_.pow(2).sum(0)
                c0_=t0_ if c0_ is None else c0_.add_(t0_)
        else:
            a0_=r0_.float(); c0_=(a0_.t()@a0_) if a0_.shape[1]<=md_ else (a0_*a0_).sum(0)
        if shc_ is not None: shc_[(id(inp[0]),tag_)]=(_weakref.ref(inp[0]),c0_)
        return c0_
    if _KF.get('dream') and nr_ and inp[0].shape[0]>nr_:                   # LIVE OLD-DOMAIN KEYS: input factor of the dream rows (current network)
        nd_=(inp[0].shape[0]-nr_)*(inp[0].numel()//(inp[0].shape[0]*inp[0].shape[-1]))   # kra190: the row count only (was a whole fp32 copy of the dream rows)
        sd_=_cov(inp[0][nr_:],'d')
        D_=_KF['dacc'].setdefault(k_,{'A':None,'n':0}); D_['A']=sd_ if D_['A'] is None else D_['A']+sd_; D_['n']+=nd_
    if _KF.get('real_off'): return
    ck_=int(_KF.get('chunk',0) or 0); rr_=(inp[0][:nr_] if nr_ else inp[0]).detach().reshape(-1,inp[0].shape[-1])
    a_=rr_.float() if (ck_<=0 or getattr(mod,'_kf_last',False)) else rr_    # kra190 (kf_chunk): no whole fp32 copy unless kept (lasta); bf16 -> fp32 is exact
    e_=A_.setdefault(k_,{'A':None,'nA':0,'G':None,'nG':0,'sA':None})
    if not _KF.get('no_a'):                                               # v9.8 (g3): stored input factors unused at kf_dream 1 -> not collected
        s_=_cov(inp[0][:nr_] if nr_ else inp[0],'r')
        e_['A']=s_ if e_['A'] is None else e_['A']+s_
    e_['nA']+=a_.shape[0]
    if a_.shape[1]>md_ and _KF.get('sketch',0)>0:                         # LOW-RANK SKETCH of a wide input factor: Y += a' (a Omega)
        r_=min(int(_KF['sketch']),a_.shape[1]); OM_=_KF.setdefault('om',{}); ky_=(a_.shape[1],r_,str(a_.device)); Om_=OM_.get(ky_)
        if Om_ is None:
            g_=torch.Generator(device='cpu'); g_.manual_seed(7919+a_.shape[1])
            Om_=OM_[ky_]=torch.randn(a_.shape[1],r_,generator=g_).to(torch.bfloat16).float().to(a_.device)   # bf16-exact: same Omega in both precisions
        ns_=int(_KF.get('sk_tok',4096)); as_=a_[::-(-a_.shape[0]//ns_)] if a_.shape[0]>ns_ else a_; as_=as_.float()
        if as_.is_cuda: ab_=as_.to(torch.bfloat16); y_=(ab_.t()@(ab_@Om_.to(torch.bfloat16))).float()
        else: y_=as_.t()@(as_@Om_)
        e_['Y']=y_ if e_.get('Y') is None else e_['Y']+y_; e_['nY']=e_.get('nY',0)+as_.shape[0]; e_['Om']=Om_
    if getattr(mod,'_kf_last',False): _KF.setdefault('lasta',{})[k_]=a_
    if a_.dtype==torch.float32 or ck_<=0: cs_=a_.float().sum(0)
    else: cs_=sum(a_[i0_:i0_+ck_].float().sum(0) for i0_ in range(0,a_.shape[0],ck_))   # kra190: chunked (same sum, other order)
    e_['sA']=cs_ if e_.get('sA') is None else e_['sA']+cs_
    def gh_(g):
        with torch.autocast(device_type=g.device.type, enabled=False):                 # fp32 statistics (never bf16)
            gr_=(g[:nr_] if nr_ else g).detach().reshape(-1,g.shape[-1])
            if ck_>0 and gr_.shape[0]>ck_:                                 # kra190 (kf_chunk): chunked fp32 statistics of the output gradient
                t_=None
                for i0_ in range(0,gr_.shape[0],ck_):
                    g_=gr_[i0_:i0_+ck_].float(); u_=(g_.t()@g_) if g_.shape[1]<=md_ else g_.pow(2).sum(0); t_=u_ if t_ is None else t_.add_(u_)
            else: g_=gr_.float(); t_=(g_.t()@g_) if g_.shape[1]<=md_ else (g_*g_).sum(0)
            e_['G']=t_ if e_['G'] is None else e_['G']+t_; e_['nG']+=gr_.shape[0]
    out.register_hook(gh_)
def _kf_mods(model):
    return [m for b in model.blocks for m in b.modules() if isinstance(m,nn.Linear) and m.weight.requires_grad]
def kf_register(model):
    for m_ in _kf_mods(model):
        if not getattr(m_,'_kf_h',False): m_.register_forward_hook(_f32(_kf_hook)); m_._kf_h=True
def kf_main_on(model,cfg,nreal):
    kf_register(model); _KF['acc']=model.__dict__.setdefault('_kf_cur',{}); _KF['maxdim']=int(cfg.kf_maxdim); _KF['nreal']=int(nreal); _KF['on']=True
    _KF['no_a']=bool(float(getattr(cfg,'kf_dream',0.0))>=1.0 and getattr(cfg,'kf_drop_a',True)); _KF['chunk']=int(getattr(cfg,'kf_chunk',0) or 0)
    _KF['share']={} if cfg.kf_share_a else None
    _KF['sketch']=0; _KF['sk_tok']=int(cfg.kf_sketch_tok)
def kf_collect(model,cfg,x,d):
    """Real batch, labels sampled from the model: Kronecker factors of the true Fisher of every block weight (accumulated over the visit)."""
    M_=_kf_mods(model)
    for m_ in M_:
        if not getattr(m_,'_kf_h',False): m_.register_forward_hook(_f32(_kf_hook)); m_._kf_h=True
    cur_=model.__dict__.setdefault('_kf_cur',{}); _KF['acc']=cur_; _KF['maxdim']=int(cfg.kf_maxdim); _KF['nreal']=None; _KF['sketch']=0
    was_=model.training; model.eval(); fs_=model.feat_scale.clone(); _KF['on']=True
    try:
        z_=model(x,d).float().reshape(-1,256)
        with torch.no_grad(): ys_=torch.multinomial(F.softmax(z_,-1),1).squeeze(-1)
        torch.autograd.grad(F.cross_entropy(z_,ys_,reduction='sum'),[m_.weight for m_ in M_],allow_unused=True)
    finally:
        _KF['on']=False; model.feat_scale.copy_(fs_); model.train(was_)
def sim_diag(model,cfg,seen,tag):
    """Data-free cross-domain similarity from the dream banks (pass ends): output affinity, representation CKA, Fisher overlap."""
    from platypus.diagnostics import _cka
    BK=model.__dict__.get('_bank',{}); ds=[d for d in seen if d in BK]
    if len(ds)<2: return
    dev=model.embed.weight.device; Pp=min(int(cfg.dream_stream_prompt),8); n_=int(cfg.sim_rows); OUT={}; ST={}
    sv_=model.__dict__.pop('_kf_cur',None)
    for d in ds:
        X_=BK[d][:n_].long().to(dev); x_,y_=X_[:,:-1],X_[:,1:]
        ch_=max(1,min(x_.shape[0],int(cfg.batch_size)//2))            # chunks of half a training batch (GPU memory: the Fisher pass keeps a graph)
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        with torch.no_grad():
            was_=model.training; model.eval(); fs_=model.feat_scale.clone()
            for e in ds:
                tot_=0.0
                for c0 in range(0,x_.shape[0],ch_):
                    z_=model(x_[c0:c0+ch_],e).float()[:,Pp:]; tot_+=float(F.cross_entropy(z_.reshape(-1,256),y_[c0:c0+ch_,Pp:].reshape(-1),reduction='sum'))
                OUT[(d,e)]=tot_/(x_.shape[0]*(x_.shape[1]-Pp))/LOG2
            model.feat_scale.copy_(fs_); model.train(was_)
        model.__dict__['_kf_cur']={}
        for c0 in range(0,x_.shape[0],ch_): kf_collect(model,cfg,x_[c0:c0+ch_],d)
        C_=model.__dict__.pop('_kf_cur',{}); S_={}
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        for k_,e_ in C_.items():
            if e_['G'] is None or e_['nG']==0: continue
            m_=e_['sA']/e_['nA']; A_=e_['A']/e_['nA']; A_=(A_-torch.outer(m_,m_)) if A_.dim()==2 else (A_-m_*m_)
            S_[k_]=(A_,e_['G']/e_['nG'])
        ST[d]=S_
    if sv_ is not None: model.__dict__['_kf_cur']=sv_
    REP={}; FIS={}
    for i,d in enumerate(ds):
        for e in ds[i+1:]:
            ks_=[k for k in ST[d] if k in ST[e]]
            ca_=[_cka(ST[d][k][0],ST[e][k][0]) for k in ks_]; cg_=[_cka(ST[d][k][1],ST[e][k][1]) for k in ks_]
            REP[(d,e)]=float(np.mean(ca_)) if ca_ else float('nan'); FIS[(d,e)]=float(np.mean([a*b for a,b in zip(ca_,cg_)])) if ca_ else float('nan')
    import json as _js
    print("  [simjson] "+_js.dumps({'tag':tag,'doms':ds,'out':{f"{d},{e}":v for (d,e),v in OUT.items()},
                                     'rep':{f"{d},{e}":v for (d,e),v in REP.items()},'fis':{f"{d},{e}":v for (d,e),v in FIS.items()}}))
_FILM={'mask':None}
_DP2={'on':False}
@torch.no_grad()
def aff_weights(model,cfg,x,y,olds,tau):
    """Old heads' bits on a real batch -> weights n_old softmax(-bits / tau) (mean 1)."""
    was_=model.training; model.eval(); fs_=model.feat_scale.clone()
    b_=torch.tensor([float(F.cross_entropy(model(x,d).float().reshape(-1,256),y.reshape(-1)))/LOG2 for d in olds])
    model.feat_scale.copy_(fs_); model.train(was_)
    w_=torch.softmax(-(b_-b_.min())/tau,0)*len(olds); return {d:float(w_[i]) for i,d in enumerate(olds)},{d:float(b_[i]) for i,d in enumerate(olds)}
def film_mod(b,hn,ns_=None):
    from platypus.private import _XDG
    C=_FILM.get('codes')
    if C is None or getattr(b,'film_g',None) is None: return hn
    hj_=int(_HJ['on'])
    if hj_:                                                                  # HIERARCHICAL JEPA KEY (inf_hjepa): the FiLM code from the slow code
        z_=hj_key(b,hn,ns_=ns_)                                              #   of this block's own states (causal), not from the domain label
        if z_ is not None:
            gk_=z_@b.film_g.t().float(); ok_=z_@b.film_b.t().float()
            if hj_==1: return hn*(1.0+gk_.to(hn.dtype))+ok_.to(hn.dtype)
            if hj_==3: z_=None                                               # inf_hjepa 3: OBSERVE ONLY (the key is fitted and watched; FiLM keeps the label)
        elif hj_==1: return hn                                               # before the first fit: no modulation (no label either)
    tag=_XDG['rows'] if _XDG['rows'] is not None else _XDG['cur']
    if tag is None: return hn
    if isinstance(tag,(list,tuple)):
        RI_=_XDG.get('rows_ix')
        if RI_ is not None and RI_.shape[0]==hn.shape[0]: ix=RI_                    # SAMPLER: row index built once per sampling call
        else:
            cur=_XDG['cur'] if _XDG['cur'] is not None else 0
            ix=torch.tensor([d if d is not None else cur for d in tag],device=hn.device)
        if ix.shape[0]!=hn.shape[0]: return hn
        c_=C[ix]; g_=(c_@b.film_g.t())[:,None,:]; o_=(c_@b.film_b.t())[:,None,:]
    else:
        c_=C[tag]; g_=c_@b.film_g.t(); o_=c_@b.film_b.t()
    if hj_==2 and z_ is not None: g_=g_+gk_; o_=o_+ok_                       # inf_hjepa 2: label code + key
    return hn*(1.0+g_.to(hn.dtype))+o_.to(hn.dtype)


# ---------------- HIERARCHICAL JEPA KEY (inf_hjepa, 18 Dec kra149) ----------------
# Level 2 of a two-level JEPA: the slow (predictable) part of each block's states, found in closed form. CCA between the mean of
# the last hj_past states and the mean of the next hj_fut states (a whitened linear JEPA = CCA between the two views) gives
# film_k directions P (d x k) per block; the key at position t is a causal two-stage exponential average (rate hj_alpha) of
# (h - mu) P over the positions up to t, scaled to unit variance. It replaces (inf_hjepa 1) or is added to (2) the domain label
# code as the FiLM input of that block's MLP; the key is detached (the FiLM weights learn, the key is closed-form).
# REFIT: after hj_warm steps of the first visit and at every visit end, on a reservoir of hj_res raw training windows recomputed
# with the current weights (keys recomputed from stored text, not frozen); with hj_remap the new key is mapped onto the old key
# coordinates by least squares on the same windows (the FiLM weights keep their meaning). Readouts: canonical correlations,
# how well the keys separate the domains (readout only: the windows' domains are kept for this report and to run the windows
# through the label-keyed private parts, which phase 1 keeps), the remap fit, and the key norm.
_HJ={'det_on':False,'nb':0,'on':0,'P':{},'mu':{},'c':{},'a':0.0625,'rec':False,'st':{},'win':[],'wdom':[],'seen':0,'K':{},'cap':None,'fits':0}
def _hj_kernel(T,a,device):
    """(T x T) causal two-stage exponential average with bias correction: z = D K D K y, K[t,s] = a (1-a)^(t-s), D = 1 / (1-(1-a)^(t+1))."""
    k_=(T,float(a),str(device)); K_=_HJ['K'].get(k_)
    if K_ is None:
        t_=torch.arange(T,dtype=torch.float64); d_=(t_[:,None]-t_[None,:])
        Kr=torch.where(d_>=0,a*(1.0-a)**d_.clamp(min=0),torch.zeros((),dtype=torch.float64))
        w_=1.0-(1.0-a)**(t_+1.0); D_=torch.diag(1.0/w_)
        K_=(D_@Kr@D_@Kr).float().to(device); _HJ['K'][k_]=(K_,Kr.float().to(device),w_.float().to(device)); K_=_HJ['K'][k_]
    return K_
def _hj_ema(y,a,C=64):
    """21 Dec kra163f FAST KEY (hj_fast): e_t = (1-a) e_(t-1) + a y_t (e_(-1) = 0) for y (B, T, k), EXACT, in chunks of C positions:
    a C x C kernel inside each chunk plus the carried state between chunks (an n x n decay matrix over the chunk ends) - O(T C k)
    instead of the (T x T) kernel's O(T^2 k), and no T x T matrix per window length."""
    B_,T,k=y.shape; n=(T+C-1)//C; pad=n*C-T; dev=y.device
    kk=('ema',C,float(a),str(dev),n); Z=_HJ['K'].get(kk)
    if Z is None:
        i_=torch.arange(C,dtype=torch.float64); d_=i_[:,None]-i_[None,:]
        Kc=torch.where(d_>=0,a*(1.0-a)**d_.clamp(min=0),torch.zeros((),dtype=torch.float64)).float().to(dev)
        dec=((1.0-a)**(i_+1.0)).float().to(dev)                                # carry-in weight at each position of a chunk
        j_=torch.arange(n,dtype=torch.float64); e_=j_[:,None]-1.0-j_[None,:]        # chunk c receives chunk c' < c's end with (1-a)^(C (c-1-c'))
        M=torch.where(e_>=0,(1.0-a)**(C*e_.clamp(min=0)),torch.zeros((),dtype=torch.float64)).float().to(dev)
        Z=(Kc,dec,M); _HJ['K'][kk]=Z
    Kc,dec,M=Z
    yp=torch.nn.functional.pad(y,(0,0,0,pad)).view(B_,n,C,k)
    loc=torch.einsum('ij,bnjk->bnik',Kc,yp)                                     # zero carry-in
    car=torch.einsum('cd,bdk->bck',M,loc[:,:,-1])                              # state entering each chunk (exact: ends compose)
    return (loc+dec[None,None,:,None]*car[:,:,None,:]).reshape(B_,n*C,k)[:,:T]
def _hj_apply(y,a):
    """the two-stage bias-corrected average z = D K D K y, by the chunked scan (hj_fast) or the (T x T) kernel; also (e1, w, e2) for
    the recurrent sampler's state"""
    T=y.shape[1]
    if _HJ.get('fast'):
        kw=('w',T,float(a),str(y.device)); W=_HJ['K'].get(kw)
        if W is None:
            w_=1.0-(1.0-a)**(torch.arange(T,device=y.device,dtype=torch.float32)+1.0)
            W=(w_,(1.0/w_)[None,:,None]); _HJ['K'][kw]=W
        w_,inv_w=W
        e1=_hj_ema(y,a); e2=_hj_ema(e1*inv_w,a); return e2*inv_w,e1,w_,e2
    K_,Kr,w_=_hj_kernel(T,a,y.device); inv_w=(1.0/w_)[None,:,None]
    e1=torch.einsum('ts,bsk->btk',Kr,y); e2=torch.einsum('ts,bsk->btk',Kr,e1*inv_w); return e2*inv_w,e1,w_,e2
def hj_key(b,hn,P=None,mu=None,c=None,ns_=None):
    """The key of block b for every position of hn (B, T, d) -> (B, T, k), or None before the first fit. In the recurrent sampler
    (_HJ['rec']) the two averages are carried from step to step (in-place, per block)."""
    bi=getattr(b,'_hj_i',None)
    if P is None: P=_HJ['P'].get(bi); mu=_HJ['mu'].get(bi); c=_HJ['c'].get(bi)
    if P is None: return None
    cap_=_HJ['cap']
    if cap_ is not None: cap_.setdefault(bi,[]).append(hn.detach().float())
    y=(hn.detach().float()-mu)@P; Bn,T,_=y.shape; a=_HJ['a']
    if _HJ['rec']:
        st=_HJ['st'].get(bi)
        if T==1 and st is not None and st[0].shape[0]==Bn:
            e1,w,e2=st; e1.mul_(1.0-a).add_(y[:,0],alpha=a); w.mul_(1.0-a).add_(a); e2.mul_(1.0-a).add_(e1/w,alpha=a)
            return ((e2/w)+c)[:,None,:]
        z0,e1,w_,e2=_hj_apply(y,a)
        if _HJ.get('graphs'):                                                    # kra163f: the carried state in PERSISTENT buffers per (block, rows),
            bf=_HJ.setdefault('stbuf',{}); kb=(bi,Bn,int(y.shape[-1]),str(y.device))   #   filled in place, so a recorded sampler graph
            if kb not in bf: bf[kb]=(torch.zeros(Bn,y.shape[-1],device=y.device),torch.zeros(Bn,1,device=y.device),torch.zeros(Bn,y.shape[-1],device=y.device))
            s0,s1,s2=bf[kb]; s0.copy_(e1[:,-1]); s1.fill_(float(w_[-1])); s2.copy_(e2[:,-1]); _HJ['st'][bi]=(s0,s1,s2)   #   updates live state
        else: _HJ['st'][bi]=(e1[:,-1].clone(),torch.full((Bn,1),float(w_[-1]),device=y.device),e2[:,-1].clone())
        return z0+c
    z=_hj_apply(y,a)[0]+c
    w_=int(_HJ.get('want',0) or 0)
    if w_>0 and _HJ.get('det_on') and bi==_HJ.get('nb',0)-1 and torch.is_grad_enabled() and cap_ is None and T>=8 and Bn>=w_:   # SWITCH DETECTOR: the
        _HJ['live']=z[:w_,T//2:].mean((0,1)).detach(); _HJ['want']=0      #   step's MAIN forward only (its first rows are the real batch; later forwards
    return z
def hj_collect(model,cfg,x,dom):
    """Reservoir (hj_res) of raw real training windows across the run; their domains are kept for the readout and the forward pass."""
    n_=int(cfg.hj_res); xs_=x.detach()[:2].cpu()
    for r_ in xs_:
        _HJ['seen']+=1
        if len(_HJ['win'])<n_: _HJ['win'].append(r_.clone()); _HJ['wdom'].append(int(dom))
        else:
            j_=int(torch.randint(_HJ['seen'],(1,)).item())
            if j_<n_: _HJ['win'][j_]=r_.clone(); _HJ['wdom'][j_]=int(dom)
@torch.no_grad()
def hj_fit(model,cfg,tag=''):
    """Refit every block's key on the reservoir (closed-form CCA), remap onto the old key coordinates, print the readout."""
    from platypus.private import _XDG
    from platypus.conduit import _carry_save,_carry_load
    from platypus.layers import _CARRY
    if len(_HJ['win'])<16: return
    k_=int(cfg.film_k); L0=int(cfg.hj_past); dev=model.embed.weight.device
    for i_,b_ in enumerate(model.blocks): b_._hj_i=i_
    X=torch.stack(_HJ['win']).to(dev); Dm=torch.tensor(_HJ['wdom']).to(dev); T=X.shape[1]; W=max(2,min(int(cfg.hj_fut),T//4))
    if T<L0+W+2: print(f"  [hierarchical key{tag}] windows too short ({T}) for past {L0} + future {W}: no fit"); return
    was_=model.training; model.eval(); fs_=model.feat_scale.clone(); sv_=_carry_save(); _CARRY.update(on=False,st={},new={})
    cur0_=_XDG['cur']; rec0_=_HJ['rec']; _HJ['rec']=False; H={}
    try:
        for d_ in sorted(set(Dm.tolist())):
            ix_=(Dm==d_).nonzero().flatten()
            for j0 in range(0,len(ix_),32):
                _HJ['cap']={}; _XDG['cur']=int(d_)
                model(X[ix_[j0:j0+32]],int(d_))
                for bi,L_ in _HJ['cap'].items(): H.setdefault(bi,[]).append((ix_[j0:j0+32],L_[0]))
                _HJ['cap']=None
    finally:
        _HJ['cap']=None; _XDG['cur']=cur0_; _HJ['rec']=rec0_; model.feat_scale.copy_(fs_); _carry_load(sv_); model.train(was_)
    if not H and _HJ.get('boot'): _HJ.pop('boot',None); print(f"  [hierarchical key{tag}] no block states captured (FiLM off?): no fit"); return
    if not H:                                                             # no capture: the key is not running yet (first fit)
        for i_,b_ in enumerate(model.blocks):
            _HJ['P'][i_]=torch.zeros(b_.film_g.shape[0],k_,device=dev); _HJ['mu'][i_]=torch.zeros(b_.film_g.shape[0],device=dev); _HJ['c'][i_]=torch.zeros(k_,device=dev)
        _HJ['boot']=True; return hj_fit(model,cfg,tag)
    rep=[]; g_=torch.Generator().manual_seed(1234+_HJ['fits'])
    for bi in sorted(H):
        order_=torch.cat([a_ for a_,_ in H[bi]]); Hs=torch.cat([h_ for _,h_ in H[bi]])[torch.argsort(order_)]   # (N, T, d) in reservoir order
        N,_,d=Hs.shape; ts=torch.arange(L0-1,T-W)
        npk=min(32,len(ts)); pick=ts[torch.stack([torch.randperm(len(ts),generator=g_)[:npk] for _ in range(N)])].to(dev)   # up to 32 positions a window
        cs=torch.cumsum(torch.cat([torch.zeros(N,1,d,device=dev),Hs],1),1)
        rows=torch.arange(N,device=dev)[:,None]
        past=(cs[rows,pick+1]-cs[rows,pick+1-L0])/L0; fut=(cs[rows,pick+1+W]-cs[rows,pick+1])/W
        Xp=past.reshape(-1,d).double(); Yf=fut.reshape(-1,d).double(); mu=Hs.reshape(-1,d).mean(0)
        Xc=Xp-Xp.mean(0); Yc=Yf-Yf.mean(0); n_=Xc.shape[0]; rg=float(cfg.hj_ridge)
        Cxx=Xc.T@Xc/n_; Cyy=Yc.T@Yc/n_; Cxy=Xc.T@Yc/n_
        def isq(C):
            e,V=torch.linalg.eigh(C+rg*torch.eye(d,dtype=C.dtype,device=C.device)*float(C.diagonal().mean())); return V@torch.diag(e.clamp(min=1e-12)**-0.5)@V.T
        Sx=isq(Cxx); U,sv,_=torch.linalg.svd(Sx@Cxy@isq(Cyy))
        Pn=(Sx@U[:,:k_]).float()
        zn=_hj_apply((Hs-mu)@Pn,_HJ['a'])[0]
        sd=zn.reshape(-1,k_).std(0).clamp(min=1e-6); Pn=Pn/sd; zn=zn/sd; cn=torch.zeros(k_,device=dev)
        r2=float('nan')
        if int(cfg.hj_remap) and bi in _HJ['P'] and not _HJ.get('boot'):
            zo=hj_key(model.blocks[bi],Hs,_HJ['P'][bi],_HJ['mu'][bi],_HJ['c'][bi])
            zn_f=zn.reshape(-1,k_); zo_f=zo.reshape(-1,k_)
            zm_=zn_f.mean(0); om_=zo_f.mean(0); Znc=zn_f-zm_; Zoc=zo_f-om_
            tf32_=torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
            if torch.cuda.is_available(): torch.backends.cuda.matmul.allow_tf32=False
            try: G_=(Znc.T@Znc).double(); R_=(Znc.T@Zoc).double()
            finally:
                if torch.cuda.is_available(): torch.backends.cuda.matmul.allow_tf32=tf32_
            W_=torch.linalg.lstsq(G_,R_).solution; c_=(om_.double()-zm_.double()@W_)
            Pn=(Pn.double()@W_).float(); cn=c_.float()
            zn=(zn_f@W_.float()+cn).reshape(N,T,k_)
            r2=1.0-float(((zn.reshape(-1,k_)-zo_f)**2).sum()/((zo_f-om_)**2).sum().clamp(min=1e-12))
        if _HJ.get('graphs') and bi in _HJ['P'] and _HJ['P'][bi].shape==Pn.shape and not _HJ.get('boot'):   # kra163f: refit IN PLACE, so recorded
            _HJ['P'][bi].copy_(Pn); _HJ['mu'][bi].copy_(mu); _HJ['c'][bi].copy_(cn)   #   generation graphs read the new key
        else: _HJ['P'][bi]=Pn; _HJ['mu'][bi]=mu; _HJ['c'][bi]=cn
        _HJ.setdefault('r2',{})[bi]=r2
        zm=zn[:,T//2:].mean(1).double(); doms=sorted(set(Dm.tolist())); acc=float('nan')     # READOUT: nearest domain centroid, two halves
        if len(doms)>1:
            hA=torch.arange(N,device=dev)%2==0; hits=0; tot=0
            for tr_,te_ in ((hA,~hA),(~hA,hA)):
                cen=torch.stack([zm[tr_&(Dm==d_)].mean(0) if bool((tr_&(Dm==d_)).any()) else torch.full((k_,),1e9,dtype=zm.dtype,device=zm.device) for d_ in doms])
                pr=torch.cdist(zm[te_],cen).argmin(1); hits+=int((torch.tensor(doms,device=dev)[pr]==Dm[te_]).sum()); tot+=int(te_.sum())
            acc=hits/max(1,tot)
        rep.append(f"b{bi}: canon corr {' '.join(f'{float(v):.2f}' for v in sv[:4])} | domain from the key {acc:.2f} (chance {1/max(1,len(doms)):.2f}) | remap R2 {r2:.2f} | key norm {float(zn.reshape(-1,k_).norm(dim=1).mean()):.2f}")
    _HJ.pop('boot',None); _HJ['fits']+=1
    print(f"  [HIERARCHICAL KEY{tag}] fit {_HJ['fits']} on {len(_HJ['win'])} windows ({len(set(Dm.tolist()))} domains among them; past {L0}, future {W}, k {k_}, "
          f"rate {_HJ['a']:.3f}, mode {({1:'key replaces the label code',2:'key + label code',3:'key observed only'}).get(int(cfg.inf_hjepa),'?')}) || "+" || ".join(rep),flush=True)

# ---------------- KEY SWITCH DETECTOR (hj_detect, 18 Dec kra150) ----------------
# Boundary-free stage A: each training step's key (deepest block, the real rows' second half-windows, averaged) is compared with the
# running mean and spread of the keys since the last change (Welford, per dimension); a change is flagged when the mean squared
# standardised distance exceeds hj_det_thr for hj_det_run steps in a row (after hj_det_min steps of reference). hj_detect 1: readout
# only (the model is unchanged). The test environment hj_switch_frac makes the switches unannounced (see runner).
def hj_det_reset(step=0):
    G0=_HJ.get('seg')                                                       # kra152: keep the ending context's reference to size the change
    _HJ['prev']=((G0['m'].clone(),G0['s2']/max(1,G0['n']-1)) if (G0 is not None and G0.get('m') is not None and G0.get('n',0)>=10) else None)
    _HJ['szacc']=[]; _HJ['szsc']=1.0; _HJ['szlog']=[]
    _HJ['dsm']=None; _HJ['seg']={'n':0,'m':None,'s2':None,'run':0,'t0':int(step)}; _HJ['det']=[]; _HJ['dmax']=[0.0,0.0]; _HJ.pop('live',None)
def hj_detect_step(model,cfg,step):
    u=_HJ.pop('live',None)
    if u is None: return
    u=u.float().cpu(); G=_HJ.get('seg')
    if G is None: hj_det_reset(step); G=_HJ['seg']
    sw=_HJ.get('true_sw'); after=sw is not None and step>=sw
    if _HJ.get('prev') is not None:                                         # kra152: size of the change at a visit start (vs the last context)
        m0_,v0_=_HJ['prev']; v0_=v0_.clamp(min=float(v0_.mean())*0.05+1e-6)
        _HJ.setdefault('szacc',[]).append(float(((u-m0_)**2/v0_).mean()))
        if len(_HJ['szacc'])>=int(getattr(cfg,'ema_adapt_sn',8) or 8):
            _HJ['prev']=None; hj_set_size(cfg,sum(_HJ['szacc'])/len(_HJ['szacc']),'visit start',step)
    if G['n']>=int(cfg.hj_det_min):
        v_=(G['s2']/max(1,G['n']-1)); v_=v_.clamp(min=float(v_.mean())*0.05+1e-6)
        d_=float(((u-G['m'])**2/v_).mean()); i_=1 if after else 0; _HJ['dmax'][i_]=max(_HJ['dmax'][i_],d_)
        _HJ['dsm']=d_ if _HJ.get('dsm') is None else 0.9*_HJ['dsm']+0.1*d_     # smoothed surprise (adaptive tail, ema_adapt 3)
        if d_>float(cfg.hj_det_thr):
            G['run']+=1; G.setdefault('rd',[]).append(d_)
            if G['run']>=int(cfg.hj_det_run):
                _HJ['det'].append(int(step)-int(cfg.hj_det_run)+1); rd_=G.get('rd') or [d_]; G.update(n=0,m=None,s2=None,run=0,t0=int(step),rd=[])
                _HJ['prev']=None; hj_set_size(cfg,sum(rd_)/len(rd_),'detected',_HJ['det'][-1])
        else: G['run']=0; G['rd']=[]
    if G['m'] is None: G['m']=u.clone(); G['s2']=torch.zeros_like(u); G['n']=1
    else:
        G['n']+=1; dl=u-G['m']; G['m']+=dl/G['n']; G['s2']+=dl*(u-G['m'])
def hj_set_size(cfg,sz,src,step):
    """kra152 SWITCH-SIZED PROTECTION: the measured size of a context change sets the adaptive tail's span multiplier _HJ['szsc']
    (clip(size / ref, slo, shi); ref = ema_adapt_sref, or the mean of the earlier sizes in this run - the first change gets x1)."""
    H_=_HJ.setdefault('szh',[]); sref_=float(getattr(cfg,'ema_adapt_sref',0.0) or 0.0)
    ref_=sref_ if sref_>0 else (sum(H_)/len(H_) if H_ else float(sz))
    sc_=min(float(getattr(cfg,'ema_adapt_shi',2.0)),max(float(getattr(cfg,'ema_adapt_slo',0.5)),float(sz)/max(1e-6,ref_)))
    H_.append(float(sz)); _HJ['szsc']=sc_; _HJ.setdefault('szlog',[]).append((src,int(step),float(sz),float(ref_),sc_))
    return sc_
def hj_detect_report(model,cfg,vi):
    sw=_HJ.get('true_sw'); D=list(_HJ.get('det',[])); dm=_HJ.get('dmax',[0.0,0.0])
    if sw is not None:
        hit=[d_ for d_ in D if d_>=sw]; fa=[d_ for d_ in D if d_<sw]
        print(f"  [KEY SWITCH DETECTOR | visit {vi+1}] UNANNOUNCED switch at step {sw} ({_HJ.get('sw_from','?')} -> {_HJ.get('sw_to','?')}) | detected at {D if D else 'never'} | "
              f"delay {(hit[0]-sw) if hit else 'missed'} steps | false alarms before it {len(fa)} | largest distance before {dm[0]:.2f} / after {dm[1]:.2f} (threshold {float(cfg.hj_det_thr):.1f})",flush=True)
    else:
        print(f"  [KEY SWITCH DETECTOR | visit {vi+1}] no switch inside this visit | detections (false alarms) {len(D)}{' at '+str(D) if D else ''} | largest distance {dm[0]:.2f} (threshold {float(cfg.hj_det_thr):.1f})",flush=True)
    _HJ['true_sw']=None

def kf_store(model,d):
    from platypus.capacity import _lab
    cur_=model.__dict__.pop('_kf_cur',None)
    if not cur_: return
    D_=model.__dict__.setdefault('_kf_dom',{}).setdefault(d,{})
    for k_,e_ in cur_.items():
        if e_['G'] is None or e_['nG']==0 or not bool((e_['G']!=0).any()): continue   # FIX (review): skip all-zero G (closed-loop visits)
        A_=(e_['A']/e_['nA']) if e_['A'] is not None else None; G_=e_['G']/e_['nG']; ok9_=True
        if k_ in D_:                                                    # revisit: average with the stored factors
            G_=0.5*(D_[k_][1]+G_); A_=(0.5*(D_[k_][0]+A_)) if (A_ is not None and D_[k_][0] is not None) else A_
        D_[k_]=(A_,G_)
    nv_=model.__dict__.setdefault('_kf_nv',{})
    if any(e_['G'] is not None and e_['nG']>0 and bool((e_['G']!=0).any()) for e_ in cur_.values()): nv_[d]=nv_.get(d,0)+1   # FIX (review): only visits with evidence
    else: return
    tr_=lambda X: float(X.diagonal().sum() if X.dim()==2 else X.sum())
    if cur_:                                                               # FLATNESS proxy: sum over weights of tr(A) tr(G) on this visit's real rows
        fl_=sum(tr_(e_['A']/e_['nA'])*tr_(e_['G']/e_['nG']) for e_ in cur_.values() if e_['G'] is not None and e_['nG']>0 and e_['A'] is not None and e_['nA']>0)
        if fl_: model.__dict__.setdefault('_flat',{})[(d,nv_[d])]=fl_; print(f"    [flatness] {_lab(model.cfg,d)}: Fisher-trace proxy sum tr(A) tr(G) {fl_:.4g} (visit {nv_[d]})")
def _proj_apply(PJ,u):
    """u P for a projector: full matrix, coordinate mask (vector) or ('lr', U): u - (u U) U'."""
    if isinstance(PJ,tuple):
        U_=PJ[1]
        if U_.dtype==torch.bfloat16: return u-((u.to(torch.bfloat16)@U_)@U_.t()).float()     # GPU: bf16 matmuls (as Newton-Schulz)
        return u-(u@U_)@U_.t()
    return (u@PJ) if PJ.dim()==2 else u*PJ[None,:]
_KFR={'r':0}
def _isqrt(X,lam):
    """(I + X / (lam mean eig X))^-1/2 for a PSD factor X (vector = diagonal). Eigenvalues of X clamped at 0, so every entry of the
    result is in (0, 1]: the whitening can only shrink a step, never enlarge it."""
    X=X.double()
    if X.dim()==1: X=X.clamp(min=0); return (1.0+X/(lam*float(X.mean())+1e-30)).rsqrt().float()
    w_,V_=torch.linalg.eigh(0.5*(X+X.t())); w_=w_.clamp(min=0)
    r_=int(_KFR['r'])
    if 0<r_<w_.shape[0]: w_=w_.clone(); w_[:-r_]=w_[:-r_].mean()             # LOW-RANK + ISOTROPIC: top r kept (ascending order), rest = its mean
    return ((V_*(1.0+w_/(lam*float(w_.mean())+1e-30)).rsqrt())@V_.t()).float()
def _isqrt_ns_batch(Xs,lams):
    """Batched (I + X / (lam mean eig X))^-1/2 for same-shape PSD factors by the COUPLED NEWTON-SCHULZ iteration (Higham): B scaled by
    1.1 x a power-iteration estimate of its top eigenvalue (all eigenvalues of B are >= 1, so the iteration count follows from that bound);
    Y -> (B/s)^1/2, Z -> (B/s)^-1/2. fp32 products with TF32 off (the factors' condition number reaches ~1e3)."""
    X=torch.stack([x.double() for x in Xs]); n=X.shape[-1]; X=0.5*(X+X.transpose(1,2)); dev=X.device
    c=torch.tensor([float(l) for l in lams],dtype=torch.float64,device=dev)[:,None,None]*(torch.diagonal(X,dim1=1,dim2=2).sum(-1)/n).clamp(min=1e-30)[:,None,None]
    B=(torch.eye(n,dtype=torch.float64,device=dev)+X/c).float(); del X
    pv_=torch.backends.cuda.matmul.allow_tf32 if dev.type=='cuda' else None
    if pv_ is not None: torch.backends.cuda.matmul.allow_tf32=False
    try:
        g_=torch.Generator(device='cpu'); g_.manual_seed(97); v=torch.randn(B.shape[0],n,1,generator=g_).to(dev)
        for _ in range(12): v=B@v; v=v/v.norm(dim=1,keepdim=True)
        s=(1.1*(v.transpose(1,2)@B@v).squeeze(-1).squeeze(-1)).clamp(min=1.0)
        it=int(min(60,math.ceil(math.log(float(s.max()))/math.log(1.5))+6)); s=s[:,None,None]
        Y=B/s; Z=torch.eye(n,device=dev).expand_as(Y).clone(); I3=3.0*torch.eye(n,device=dev)
        for _ in range(it): T=0.5*(I3-Z@Y); Y=Y@T; Z=T@Z
    finally:
        if pv_ is not None: torch.backends.cuda.matmul.allow_tf32=pv_
    return list((Z/s.sqrt()).unbind(0))
def kf_live_warmup(model,cfg,olds):
    """v9.8 (g3 without stored input factors): the dream rows' CURRENT input factors from one forward pass at visit start"""
    from platypus.dream_bank import stream_batch
    if not getattr(model,'_dsq',None): return None
    acc_=model.__dict__.setdefault('_kf_dacc',{}); was_=model.training; fs_=model.feat_scale.clone()
    for _ in range(max(1,int(getattr(cfg,'kf_warm_batches',8)))):           # several dream batches: a stable estimate of the input statistics
        sb_=stream_batch(model,cfg,olds)
        if sb_ is None: break
        xd,_,dm_,_=sb_
        kf_main_on(model,cfg,1); _KF['dream']=True; _KF['real_off']=True; _KF['dacc']=acc_
        model.eval(); model.__dict__['_s0_dom']=list(dm_)+[None]*(xd.shape[0]-len(dm_))
        try:
            with torch.enable_grad(): model.features(xd)                   # (graph discarded: the hooks only read the inputs)
        finally:
            _KF['on']=False; _KF['dream']=False; _KF['real_off']=False; model.__dict__['_s0_dom']=None; model.feat_scale.copy_(fs_); model.train(was_)
    return {k_:e_['A']/max(1,e_['n']) for k_,e_ in acc_.items() if e_['A'] is not None} or None
def kf_build(model,cfg,d,live=None,quiet=False):
    """Visit start: preconditioners from the OTHER domains' stored factors, keyed by weight id. live = {module id: current input factor of the
    dream rows} (old domains' keys as the network sees them NOW): input side (1 - kf_dream) * sum(stored A) + kf_dream * n_old * A_live."""
    _KF['wbf16']=bool(getattr(cfg,'whiten_bf16',False)); t0_=time.time(); nsj_={}; _KFR['r']=int(cfg.kf_rank); ekc_=[]; isc_=[]
    D_=model.__dict__.get('_kf_dom',{}); P_={}
    for m_ in _kf_mods(model):
        W_=model.__dict__.get('_kf_wt') or {}                           # EARLY DRIFT GUARD: flagged domains' factors weighted up
        k_=id(m_); Gs_=[D_[j][k_][1]*float(W_.get(j,1.0)) for j in D_ if j!=d and k_ in D_[j]]
        if not Gs_: continue
        nA_=len(Gs_); As_=[(D_[j][k_][0])*float(W_.get(j,1.0)) for j in D_ if j!=d and k_ in D_[j] and D_[j][k_][0] is not None]
        if not As_:                                                     # v9.8 (g3): no stored input factors -> the live dream factor alone
            if not (live and k_ in live): continue
            As_=[live[k_].float()*float(nA_)]
        elif live and k_ in live and live[k_].shape==As_[0].shape:
            mx_=float(cfg.kf_dream); As_=[a_*(1.0-mx_) for a_ in As_]+[live[k_].to(As_[0].device,As_[0].dtype)*(mx_*len(As_))]
        lam_=cfg.kf_lam
        nv_=sum(v_ for j_,v_ in model.__dict__.get('_kf_nv',{}).items() if j_!=d); nv_=min(nv_,cfg.kf_kalman_max)
        lam_=cfg.kf_lam*cfg.kf_kalman/max(1,nv_)
        PO_=model.__dict__.get('_kf_P',{}).get(id(m_.weight)) if live else None    # live-key rebuild: gradient side unchanged -> reused
        XA_=sum(As_); ZA_=None
        if cfg.kf_share_a:                                          # identical input factor (shared input) -> the same whitening
            ZA_=next((h_[2] for h_ in isc_ if h_[0].shape==XA_.shape and h_[1]==lam_ and torch.equal(h_[0],XA_)),None)
        if ZA_ is None:
            ZA_=_isqrt(XA_,lam_).float()
            if cfg.kf_share_a: isc_.append((XA_,lam_,ZA_))
        P_[id(m_.weight)]=(PO_[0] if PO_ is not None else _isqrt(sum(Gs_),lam_).float(),ZA_)
    if nsj_:
        for jb_ in nsj_.values():
            for (k_,si_,_,_),Z_ in zip(jb_,_isqrt_ns_batch([j_[2] for j_ in jb_],[j_[3] for j_ in jb_])): P_[k_][si_]=Z_.float()
        P_={k_:tuple(v_) for k_,v_ in P_.items()}
    if _KF.get('wbf16'):                                               # pre-cast K-FAC factors to bf16 ONCE per build (avoids 48 casts/step)
        P_={k_:(tuple(t_.to(torch.bfloat16) if (torch.is_tensor(t_) and t_.is_cuda and t_.is_floating_point()) else t_ for t_ in v_)) for k_,v_ in P_.items()}
    if P_ and next(iter(P_.values()))[-1].is_cuda: torch.cuda.synchronize()
    st_=model.__dict__.setdefault('_kfbt',[0.0,0]); st_[0]+=time.time()-t0_; st_[1]+=1
    model.__dict__['_kf_P']=P_
    model.__dict__.pop('_kf_K',None)
    model.__dict__.pop('_kf_proj',None)
    if P_ and not quiet:
        sh_=[(float(v_[3].mean()) if v_[0]=='ek' else float((v_[0].diagonal() if v_[0].dim()==2 else v_[0]).mean()*(v_[1].diagonal() if v_[1].dim()==2 else v_[1]).mean())) for v_ in P_.values()]
        print(f"    [protected muon] {len(P_)} weights whitened by {len([j for j in D_ if j!=d])} other domains' Fisher factors (mean diagonal shrink {np.mean(sh_):.3f})")
def _kf_apply(P,u):
    if P[0]=='ek':                                                      # EKFAC: rotate, scale per entry, rotate back
        _,UG_,UA_,W_=P; lp_=_KF.get('wbf16') and u.is_cuda; dt_=torch.bfloat16 if lp_ else u.dtype
        x=u.to(dt_)
        if UG_ is not None: x=UG_.t().to(dt_)@x
        if UA_ is not None: x=x@UA_.to(dt_)
        x=(x.float()*W_).to(dt_)
        if UG_ is not None: x=UG_.to(dt_)@x
        if UA_ is not None: x=x@UA_.t().to(dt_)
        return x.float()
    PG_,PA_=P
    if _KF.get('wbf16') and u.is_cuda:                                  # bf16 whitening (tensor cores), fp32 result
        x=u.to(torch.bfloat16)
        pg=PG_ if PG_.dtype==torch.bfloat16 else PG_.to(torch.bfloat16)
        pa=PA_ if PA_.dtype==torch.bfloat16 else PA_.to(torch.bfloat16)
        x=(pg@x) if pg.dim()==2 else pg[:,None]*x
        return ((x@pa) if pa.dim()==2 else x*pa[None,:]).float()
    pg=PG_.float() if PG_.dtype!=u.dtype else PG_
    pa=PA_.float() if PA_.dtype!=u.dtype else PA_
    u=(pg@u) if pg.dim()==2 else pg[:,None]*u
    return (u@pa) if pa.dim()==2 else u*pa[None,:]
def _kf_apply_batch(Ps, Us):
    """Batched equivalent of [_kf_apply(P, u) for P, u in zip(Ps, Us)] for same-shape matrices Us."""
    if len(Us)==1 or any(P is None or P[0]=='ek' for P in Ps):
        return [(_kf_apply(P, u) if P is not None else u) for P, u in zip(Ps, Us)]
    gdims={P[0].dim() for P in Ps}; adims={P[1].dim() for P in Ps}
    if len(gdims)!=1 or len(adims)!=1:
        return [_kf_apply(P, u) for P, u in zip(Ps, Us)]
    use_bf=bool(_KF.get('wbf16') and Us[0].is_cuda); dt=torch.bfloat16 if use_bf else torch.float32
    X=torch.stack(Us).to(dt)
    PG=torch.stack([P[0] if P[0].dtype==dt else P[0].to(dt) for P in Ps])
    PA=torch.stack([P[1] if P[1].dtype==dt else P[1].to(dt) for P in Ps])
    X=torch.bmm(PG, X) if PG.dim()==3 else PG[:,:,None]*X
    X=torch.bmm(X, PA) if PA.dim()==3 else X*PA[:,None,:]
    return list(X.float().unbind(0))
def muon_prep(model,cfg):
    """Before opt.step(): Muon directions for the blocks' 2-D weights; their grads are cleared so Adam skips them."""
    out=[]; pend_=[]; ps_=[p for b in model.blocks for p in b.parameters() if p.ndim==2 and p.requires_grad and p.grad is not None]
    if not ps_: return out
    st_=model.__dict__.setdefault('_muB',{}); mu_=float(cfg.muon_mom); kfP_=model.__dict__.get('_kf_P',{})
    gs_=[p_.grad.float() for p_ in ps_]; bfs_=[]
    for p_,g_ in zip(ps_,gs_):
        bf_=st_.get(id(p_))
        if bf_ is None or bf_.shape!=g_.shape: bf_=st_[id(p_)]=torch.zeros_like(g_)
        bfs_.append(bf_)
    try:
        torch._foreach_mul_(bfs_, mu_); torch._foreach_add_(bfs_, gs_)
        us_=torch._foreach_add(gs_, bfs_, alpha=mu_)
    except Exception:
        us_=[]
        for bf_,g_ in zip(bfs_,gs_): bf_.mul_(mu_).add_(g_); us_.append(g_+mu_*bf_)
    for p_ in ps_: p_.grad=None
    outside_=bool(getattr(cfg,'pmuon_outside',0))
    for p_,u_ in zip(ps_,us_): pend_.append((p_,u_,kfP_.get(id(p_))))
    if pend_:                                                                         # one batched whiten + Newton-Schulz + whiten per matrix shape
        grp_={}
        for e_ in pend_: grp_.setdefault(tuple(e_[1].shape),[]).append(e_)
        for G_ in grp_.values():
            Zs_=[e_[1] for e_ in G_]; Ps_=[e_[2] for e_ in G_]
            if not outside_ and any(P_ is not None for P_ in Ps_): Zs_=_kf_apply_batch(Ps_, Zs_)
            ns_=_ns5_gram_batch if (cfg.muon_gram and min(Zs_[0].shape)*2<=max(Zs_[0].shape)) else _ns5_batch   # Gram NS for rectangular weights (>= 2:1)
            Os_=ns_(Zs_, steps=int(cfg.muon_ns_steps))                                # cg12a: muon_ns_steps (5 = Muon default)
            if any(P_ is not None for P_ in Ps_): Os_=_kf_apply_batch(Ps_, Os_)
            for (p_,_,_),o_ in zip(G_,Os_):
                out.append((p_,o_*(0.2*math.sqrt(max(p_.shape)))))
    return out
def _cnt_ctx(X):
    """Context hashes ending at each position: order 1 (exact), 2 (8192), 3 (16384)."""
    b=F.pad(X,(1,0))[:,:-1]; c=F.pad(X,(2,0))[:,:-2]; M=4294967296
    return [X,(((b*256+X)*2654435761)%M)>>19,((((c*256+b)*256+X)*2654435761)%M)>>18]
@torch.no_grad()
def _probe_lq(model,cfg,X,d):
    from platypus.private import priv
    was=model.training; model.eval(); fs=model.feat_scale.clone(); out=[]
    for c0 in range(0,X.shape[0],16):
        Xc=X[c0:c0+16]; out.append(F.log_softmax(model.heads[d](priv(model,Xc,model.features(Xc),d)).float()/cfg.shunt_T,-1))
    model.feat_scale.copy_(fs); model.train(was); return torch.cat(out)
def _kl_topk(lq,V,I):
    """THE stored-target KL, per position: KL(top-k log-probs V at bytes I + one rest bin || student log-probs lq). Every user of the
    stored targets (dream loss, probes, sensors, noise scales, hybrid rows) calls this one function."""
    pk_=V.exp(); r_=(1-pk_.sum(-1)).clamp(min=1e-8)
    mk_=torch.ones_like(lq,dtype=torch.bool).scatter_(-1,I,False); lr_=lq.masked_fill(~mk_,float('-inf')).logsumexp(-1)   # student's log-mass outside the top-k
    return (pk_*(V-lq.gather(-1,I))).sum(-1)+r_*(r_.log()-lr_)
@torch.no_grad()
def _probe_kl(lq,V,I,Pp,k_):
    """per-row KL(stored top-k + rest bin || current) over positions >= Pp"""
    return _kl_topk(lq,V,I)[:,Pp:].mean(-1)
@torch.no_grad()
def _probe_real(model,cfg,X,d):
    """count-table log-likelihood per row (realism of a dream row for domain d)"""
    C=model.__dict__.get('_cnt',{}).get(d)
    if C is None: return None
    Xl=X.long(); hs=_cnt_ctx(Xl[:,:-1]); y=Xl[:,1:]; m_=5.0; lp=torch.zeros_like(y,dtype=torch.float32); done=torch.zeros_like(y,dtype=torch.bool)
    for o in (2,1,0):
        T_=C[o].view(-1,256)[hs[o]]; tot=T_.sum(-1); ok=(tot>=m_)&~done
        lp=torch.where(ok,(T_.gather(-1,y[...,None]).squeeze(-1)+0.5).log()-(tot+128).log(),lp); done|=ok
    return lp.mean(-1)
def probe_pre(model,cfg,olds,t,vals):
    from platypus.capacity import dream_sample
    from platypus.inference.store import bpc
    BK=model.__dict__.get('_bank',{}); TV=model.__dict__.get('_bank_tv',{}); k_=int(cfg.bank_targets); dev=model.embed.weight.device; P={'olds':[],'t':t}
    xb_=[]; g_=vals[t]
    if hasattr(g_,'reset'): g_.reset()
    for _ in range(4): xb_.append(g_()[0])
    XB=torch.cat(xb_).long().to(dev)[:64]; P['XB']=XB
    for d in olds:
        if d not in BK or d not in TV: continue
        X=BK[d].long().to(dev); V,I=TV[d]; V=V.to(dev).float(); I=I.to(dev).long(); Pp=min(cfg.dream_stream_prompt,X.shape[1]//2)
        e={'d':d,'bpc':bpc(model,vals[d],d),'X':X,'V':V,'I':I,'Pp':Pp,'klA':_probe_kl(_probe_lq(model,cfg,X,d),V,I,Pp,k_)}
        lB=_probe_lq(model,cfg,XB,d); vB,iB=lB.topk(k_,-1); e['B']=(vB,iB)
        XC=dream_sample(model,d,64,X.shape[1],cfg.dream_temp).long(); lC=_probe_lq(model,cfg,XC,d); vC,iC=lC.topk(k_,-1); e['C']=(XC,vC,iC)
        e['real']=_probe_real(model,cfg,X,d)
        P['olds'].append(e)
    return P
def probe_post(model,cfg,P,vi,vals):
    from platypus.inference.store import bpc
    import json as _js
    k_=int(cfg.bank_targets); rows=[]
    for e in P['olds']:
        d=e['d']; b1=bpc(model,vals[d],d); dR=(b1-e['bpc'])*math.log(2)          # real damage in nats / byte
        klA=_probe_kl(_probe_lq(model,cfg,e['X'],d),e['V'],e['I'],e['Pp'],k_); dA=klA-e['klA']
        vB,iB=e['B']; dB=float(_probe_kl(_probe_lq(model,cfg,P['XB'],d),vB,iB,0,k_).mean())
        XC,vC,iC=e['C']; dC=float(_probe_kl(_probe_lq(model,cfg,XC,d),vC,iC,e['Pp'],k_).mean())
        r_=e['real']; dD=dDm=float('nan')
        if r_ is not None:
            o_=torch.argsort(r_,descending=True); h_=len(o_)//2; dD=float(dA[o_[:h_]].mean()); dDm=float(dA[o_[h_:]].mean())
        rows.append({'vi':vi,'d':d,'real':dR,'A':float(dA.mean()),'B':dB,'C':dC,'D':dD,'Dm':dDm})
    for r in rows: print("  [probe] "+_js.dumps(r))
def muon_apply(out,lr):
    if not out: return
    with torch.no_grad():
        by_dt={}
        for p_,u_ in out: by_dt.setdefault(p_.dtype,([],[])); by_dt[p_.dtype][0].append(p_); by_dt[p_.dtype][1].append(u_.to(p_.dtype))
        for ps_,us_ in by_dt.values():
            try: torch._foreach_add_(ps_, us_, alpha=-lr)
            except Exception:
                for p_,u_ in zip(ps_,us_): p_.add_(u_,alpha=-lr)
def _spd_solve(A, B):
    """Exact SPD linear solve via Cholesky (2x faster than LU solve_ex, zero host sync)."""
    L,_=torch.linalg.cholesky_ex(A)
    return torch.cholesky_solve(B, L)
def _vp_inv(model,cfg,k_,C_):
    IC_=model.__dict__.setdefault('_vpI',{}); n_=model.__dict__.setdefault('_vpIn',{}); n_[k_]=n_.get(k_,0)+1
    if k_ not in IC_ or (n_[k_]-1)%max(1,int(cfg.varpro_inv_every))==0:
        IC_[k_]=torch.linalg.inv_ex(C_+torch.diagonal(C_).mean()*cfg.varpro_lam*torch.eye(C_.shape[0],device=C_.device))[0]
    return IC_[k_]
@torch.no_grad()
def varpro_old_refit(model,cfg,xd,hfd,spans,Pp,vi_,tgt_d):
    """Gauss-Newton refit of every OLD head on its own dream rows (positions after the prompt) towards their targets."""
    from platypus.private import priv
    CG_=model.__dict__.setdefault('_vpC',{}); BA_=[]; BR_=[]; BH_=[]
    k_v=max(1,int(model.__dict__.get('_vpo_k',1))); vlr_=cfg.varpro_lr if k_v==1 else 1.0-(1.0-float(cfg.varpro_lr))**k_v   # k damped steps in one (head_dream_k)
    cur_=model.__dict__.get('_live_dom')                                     # the visited domain's head is trained normally this step
    for d,a,b in spans:
        if (cfg.self_dream_nreal or cfg.self_prot_w>0) and cur_ is not None and int(d)==int(cur_): continue
        hd_=model.heads[d]
        Hd_=(priv(model,xd[a:b],hfd[a:b].detach(),d))[:,Pp:].float()
        Hd_=Hd_.reshape(-1,Hd_.shape[-1]); n_=Hd_.shape[0]
        if vi_ is not None:                                                    # stored top-k + rest bin -> dense target
            V_,I_=vi_[0][a:b,Pp:].float(),vi_[1][a:b,Pp:]; pk_=V_.exp(); r_=(1-pk_.sum(-1,keepdim=True)).clamp(min=0)
            T_=(r_/(256-I_.shape[-1])).expand(*I_.shape[:-1],256).clone(); T_.scatter_(-1,I_,pk_); T_=T_.reshape(-1,256)
        elif tgt_d is not None: T_=tgt_d[a:b,Pp:].float().exp().reshape(-1,256)
        else: continue
        Ha_=torch.cat([Hd_,torch.ones(n_,1,device=Hd_.device)],1); Cb_=Ha_.t()@Ha_/n_; k_=('dream',d)
        CG_[k_]=Cb_ if k_ not in CG_ else cfg.varpro_beta*CG_[k_]+(1.0-cfg.varpro_beta)*Cb_
        model.__dict__['_vpo_n']=model.__dict__.get('_vpo_n',0)+1
        E_=F.softmax(hd_(Hd_.to(hd_.weight.dtype)).float()/cfg.shunt_T,-1)-T_; C_=CG_[k_]
        BA_.append(C_+(torch.diagonal(C_).mean()*cfg.varpro_lam).clamp(min=1e-6)*torch.eye(C_.shape[0],device=C_.device)); BR_.append(Ha_.t()@E_/n_); BH_.append(hd_)
        continue
        Ai_=_vp_inv(model,cfg,k_,CG_[k_])
        for _ in range(max(1,cfg.varpro_k)):
            E_=F.softmax(hd_(Hd_.to(hd_.weight.dtype)).float()/cfg.shunt_T,-1)-T_
            dW_=-(Ai_@(Ha_.t()@E_)/n_).t()*vlr_
            hd_.weight.add_(dW_[:,:-1].to(hd_.weight.dtype)); hd_.bias.add_(dW_[:,-1].to(hd_.bias.dtype))
    if BA_:                                                                    # ONE batched Cholesky solve for every old head of this step (no host sync)
        X_=_spd_solve(torch.stack(BA_),torch.stack(BR_))
        for hd_,x_ in zip(BH_,X_):
            dW_=-x_.t()*vlr_; hd_.weight.add_(dW_[:,:-1].to(hd_.weight.dtype)); hd_.bias.add_(dW_[:,-1].to(hd_.bias.dtype))
@torch.no_grad()
def head_center_(model):
    ws=[hd_.weight for hd_ in model.heads]; bs=[hd_.bias for hd_ in model.heads if hd_.bias is not None]
    try:
        if ws: torch._foreach_sub_(ws, [w.mean(0,keepdim=True) for w in ws])
        if bs: torch._foreach_sub_(bs, [b.mean() for b in bs])
    except Exception:
        for hd_ in model.heads:
            hd_.weight.sub_(hd_.weight.mean(0,keepdim=True))
            if hd_.bias is not None: hd_.bias.sub_(hd_.bias.mean())
def varpro_refit(model,cfg,opt,x,y,h,d):
    """VarPro (head first): refit the current head on this batch's detached features before the trunk gradient is taken."""
    from platypus.private import priv
    hd_=model.heads[d]
    with torch.no_grad(): hv_=(priv(model,x,h.detach(),d)).reshape(-1,h.shape[-1]).float()
    yv_=y.reshape(-1); lr0_=opt.param_groups[0]['lr']
    Ha_=torch.cat([hv_,torch.ones(hv_.shape[0],1,device=hv_.device)],1); n_=Ha_.shape[0]
    CG_=model.__dict__.setdefault('_vpC',{}); Cb_=Ha_.t()@Ha_/n_
    CG_[d]=Cb_ if d not in CG_ else cfg.varpro_beta*CG_[d]+(1.0-cfg.varpro_beta)*Cb_
    Ai_=None
    with torch.no_grad():
        for _ in range(cfg.varpro_k):
            P_=F.softmax(hd_(hv_.to(hd_.weight.dtype)).float(),-1); P_[torch.arange(n_),yv_]-=1.0           # P - Y
            if Ai_ is None:                                                                                    # direct SPD solve (Cholesky)
                C_=CG_[d]; dW_=-_spd_solve(C_+(torch.diagonal(C_).mean()*cfg.varpro_lam).clamp(min=1e-6)*torch.eye(C_.shape[0],device=C_.device),Ha_.t()@P_/n_).t()*cfg.varpro_lr
            else: dW_=-(Ai_@(Ha_.t()@P_)/n_).t()*cfg.varpro_lr                                               # (256, D+1)
            hd_.weight.add_(dW_[:,:-1].to(hd_.weight.dtype)); hd_.bias.add_(dW_[:,-1].to(hd_.bias.dtype))
def noise_diag(model,cfg,x,y,d,olds):
    """GRADIENT NOISE SCALES of the two parts of the step (McCandlish et al. 2018), on the trunk: two independent half batches of each part
    give per-row noise tr(Sigma) = b |g1-g2|^2 / 2 and signal |G|^2 = |g1+g2|^2/4 - tr(Sigma)/(2b); B_noise = tr(Sigma)/|G|^2 is the batch
    beyond which more rows of that part stop paying per step. NEYMAN allocation of a fixed row budget between the real loss and the
    w-weighted dream loss: n_dream / n_real = w sigma_dream / sigma_real * sqrt(c_real / c_dream). Accumulated per visit, printed at its end."""
    from platypus.private import priv
    BK=model.__dict__.get('_bank',{}); TV=model.__dict__.get('_bank_tv',{}); ol=[j for j in olds if j in BK and j in TV]
    if not ol or x.shape[0]<4: return
    dev=model.embed.weight.device; P_=[p for b in model.blocks for p in b.parameters() if p.requires_grad]
    h=x.shape[0]//2; k_=int(cfg.bank_targets); was_=model.training; model.eval(); fs_=model.feat_scale.clone()
    sv_=model.__dict__.get('_s0_dom')
    def grads(loss_fn):
        with torch.enable_grad():
            l_=loss_fn(); g_=torch.autograd.grad(l_,P_,allow_unused=True)
        return [gg.detach().float() if gg is not None else torch.zeros_like(pp,dtype=torch.float32) for gg,pp in zip(g_,P_)]
    def real(i):
        model.__dict__['_s0_dom']=d
        z_=model(x[i*h:(i+1)*h],d).float(); return F.cross_entropy(z_.reshape(-1,256),y[i*h:(i+1)*h].reshape(-1))
    r_=np.random.RandomState(int(model.__dict__.get('_gstep',0))+977)
    dm=sorted(ol[i] for i in r_.randint(len(ol),size=2*h)); ri=[r_.randint(BK[j].shape[0]) for j in dm]
    X=torch.stack([BK[j][i] for j,i in zip(dm,ri)]).long().to(dev)
    V=torch.stack([TV[j][0][i] for j,i in zip(dm,ri)]).to(dev).float(); I=torch.stack([TV[j][1][i] for j,i in zip(dm,ri)]).to(dev).long()
    Pp=min(cfg.dream_stream_prompt,X.shape[1]//2)
    def dream(i):
        sl=slice(i*h,(i+1)*h); Xs,Vs,Is,ds=X[sl],V[sl],I[sl],dm[sl.start:sl.stop]
        model.__dict__['_s0_dom']=list(ds); hf=model.features(Xs); out=[]; a=0
        for j in sorted(set(ds)):
            b_=a+sum(1 for q in ds if q==j); out.append(F.log_softmax(model.heads[j](priv(model,Xs[a:b_],hf[a:b_],j)).float()/cfg.shunt_T,-1)); a=b_
        return _kl_topk(torch.cat(out),Vs,Is)[:,Pp:].mean()
    try:
        R1,R2=grads(lambda: real(0)),grads(lambda: real(1)); D1,D2=grads(lambda: dream(0)),grads(lambda: dream(1))
    finally:
        model.__dict__['_s0_dom']=sv_; model.feat_scale.copy_(fs_); model.train(was_)
    dot=lambda A,B: float(sum((a*b).sum() for a,b in zip(A,B)))
    def stats(A,B):
        dd=dot(A,A)+dot(B,B)-2*dot(A,B); ss=dot(A,A)+dot(B,B)+2*dot(A,B); tr=h*dd/2; G2=ss/4-tr/(2*h); return tr,G2
    trR,GR=stats(R1,R2); trD,GD=stats(D1,D2)
    SR_=[a+b for a,b in zip(R1,R2)]; SD_=[a+b for a,b in zip(D1,D2)]                 # raw cosine of the two mean gradients (bounded; noise
    cos=dot(SR_,SD_)/max(1e-30,(dot(SR_,SR_)*dot(SD_,SD_))**0.5)                       #   biases it towards 0 - the signal estimate can be < 0)
    A_=model.__dict__.setdefault('_ndiag',[]); A_.append((trR,GR,trD,GD,cos))
@torch.no_grad()
def noise_report(model,cfg,dom_id):
    A_=model.__dict__.pop('_ndiag',None)
    if not A_: return
    trR=np.mean([a[0] for a in A_]); GR=np.mean([a[1] for a in A_]); trD=np.mean([a[2] for a in A_]); GD=np.mean([a[3] for a in A_]); cs=np.mean([a[4] for a in A_])
    P_=model.__dict__.get('_sleepP',{}); w=float(cfg.dream_weight)*(float(cfg.sleep_fixed))
    ratio=w*math.sqrt(max(trD,0)/max(trR,1e-30))*math.sqrt(1.0/1.5)                     # dream row ~1.5x the cost of a real row
    print(f"  [noise scales] {len(A_)} probes: per-row gradient noise real {trR:.3e} / dream {trD:.3e} | signal |G|^2 real {GR:.3e} / dream {GD:.3e} | "
          f"B_noise (rows) real {trR/max(GR,1e-30):.0f} / dream {trD/max(GD,1e-30):.0f} | cos(G_real, G_dream) {cs:+.2f} | "
          f"Neyman dream rows for {cfg.batch_size} real rows at weight {w:.2f}: {ratio*cfg.batch_size:.0f}")
