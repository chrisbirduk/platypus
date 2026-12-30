"""KEYED MEMORY (readout, 15 Nov 2026; inf_kmem): a sparse key-to-key memory addressed by the SUBJECT NAME and a JEPA WORDING KEY.

Offline (tools/jepa_mem.py, frozen stand-in trunk, Re-DocRED facts): taught facts recalled in an unseen wording at rank 0.93-1.00; two
relations of one subject kept apart only with the wording half; two-hop answers for chains never taught 0.73-0.97 (first hop decoded to
a known name); retraction EXACT by erasing the slots a fact's own questions reach (recall to 0.00, bystanders within 0.04, also with the
memory nearly full); refresh (a quarter of each write batch re-writing earlier facts) holds old facts. This readout asks the same at GPU
scale, on the system's own question pool (the taught facts and the written real-text inferences), with the trunk TRAINING underneath.

  NAME KEY     the trunk's last block over the name in 'About NAME.' (distill._name_codes: mean, centred, unit length), recomputed at
               every readout (the trunk moves)
  WORDING KEY  the last block over the question prefix with the subject replaced by 'someone', mean and last byte; a small head trained
               JEPA/InfoNCE-style so the system's TRAINING frames of one relation meet. The test wording ('It is on record that someone
               r ') and the paraphrases (_DT_PARA) are never seen by the head
  MEMORY       product keys n x n (inf_kmem_n), top 8 per read; half 1 = a fixed projection of the subject's name key, half 2 = the
               wording key; every slot's VALUE lives in name-key space. Writing = gradient on the values of the slots a fact's queries
               reach (nothing else changes); the loss puts the read nearest the object's name key among all known names
  READ         test-wording query -> value -> nearest name: OPEN (exact among every known name) and RANK (the answer first among itself and
               9 other answers; chance 0.10)

Two memories: PERSISTENT (kept across readouts: new facts written with inf_kmem_rows rows each, plus a share inf_kmem_replay of each write
batch re-writing earlier facts; read with today's keys, so key drift as the trunk trains shows as recall by the readout a fact was
written at) and REBUILT (written afresh from the whole pool at this readout: what the memory can hold at this scale). Groups: the pool's
facts (taught vs held back - held-back facts are never written: the control), the written real-text inferences RIGHT / WRONG, the
PARAPHRASED relation phrase, TWO-HOP chains of taught facts (decoded through the nearest name), and ERASE: on a copy of the rebuilt
memory, the slots reached by the WRONG inferences' (ORACLE: the labels pick them - the mechanism, not a trigger) and, if any, the
retraction trigger's FLAGGED inferences' training-frame questions are set to zero: their recall before -> after, and the bystanders'.
Training is not changed (own parameters, forked RNG)."""
from platypus.common import _diag_readout
import math, collections
import numpy as np
import torch
import torch.nn.functional as F

_KM_DK = 32
_KM_KK = 8


def _km_prefix_states(model, texts):
    """last block over each text: (mean over its bytes, the last byte's state)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    cap = {}; h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach())); M_, L_ = [], []
    try:
        for i0 in range(0, len(texts), 64):
            ch = [t.encode('latin-1', 'replace') for t in texts[i0:i0 + 64]]; X, _ = _ws_batch(model, ch)
            with torch.no_grad(): _ws_run(model, X, 0)
            h = cap['h'].float()
            for j, b in enumerate(ch):
                n = max(1, min(len(b) - 1, h.shape[1])); M_.append(h[j, :n].mean(0)); L_.append(h[j, n - 1].clone())
    finally: h9.remove()
    return torch.stack(M_), torch.stack(L_)


def _first(sc):
    """the answer (index 0) strictly above every other candidate: an erased read (all zeros) ties and does NOT count"""
    return int(bool(sc[0] > sc[1:].max()))


class _KMem:
    def __init__(s, n, d, dev, seed, lr):
        g = torch.Generator(device='cpu').manual_seed(seed); s.n = n
        s.k1 = F.normalize(torch.randn(n, _KM_DK, generator=g), dim=-1).to(dev); s.k2 = F.normalize(torch.randn(n, _KM_DK, generator=g), dim=-1).to(dev)
        s.R1 = (torch.randn(d, _KM_DK, generator=g) / math.sqrt(d)).to(dev)
        s.v = torch.zeros(n * n, d, device=dev, requires_grad=True); s.opt = torch.optim.Adam([s.v], lr=lr); s.touched = set()
    def read(s, nk, wk):
        q1 = F.normalize(nk @ s.R1, dim=-1); a1, i1 = (q1 @ s.k1.t()).topk(_KM_KK, -1); a2, i2 = (wk @ s.k2.t()).topk(_KM_KK, -1)
        sc = (a1[:, :, None] + a2[:, None, :]).flatten(1); ix = (i1[:, :, None] * s.n + i2[:, None, :]).flatten(1)
        top, j = sc.topk(_KM_KK, -1); idx = ix.gather(-1, j); w = F.softmax(top / 0.05, -1)
        return (w[..., None] * s.v[idx]).sum(1), idx


@_diag_readout('kmem_readout')
def kmem_readout(model, cfg, S_, S_slot, ents, held, vis):
    from platypus.inference.distill import _name_codes, _dt_forms, _DT_PARA
    fs = [e for e in ents if e['key'][0] == 'fact']; hf = [e for e in held if e['key'][0] == 'fact']
    if len(fs) < 16:
        print(f"  [KEYED MEMORY | visit {vis + 1}] too few taught facts ({len(fs)})", flush=True); return
    dev = model.embed.weight.device; seed = int(cfg.seed) + 9191; FR = _dt_forms(cfg); TI = len(FR)
    n_ = int(getattr(cfg, 'inf_kmem_n', 128)); rows_ = int(getattr(cfg, 'inf_kmem_rows', 20)); rep_ = float(getattr(cfg, 'inf_kmem_replay', 0.25))
    lr_ = float(getattr(cfg, 'inf_kmem_lr', 0.05))
    names = sorted({e['A'] for e in fs + hf} | {e['ans'] for e in fs + hf}); ix = {n: i for i, n in enumerate(names)}
    NK = _name_codes(model, names); d = NK.shape[1]
    rels = sorted({e['r'] for e in fs + hf})
    tx = [f.format(A='someone', r=r) for r in rels for f in FR] + [f"It is on record that someone {r} " for r in rels] \
        + [f"someone {_DT_PARA.get(r, r)} " for r in rels]
    pm, pl = _km_prefix_states(model, tx); PC = torch.cat([pm, pl], -1); PC = (PC - PC.mean(0)) / (PC.std(0) + 1e-6)
    NR = len(rels); fi_ = lambda r, k: rels.index(r) * TI + k; ti_ = lambda r: NR * TI + rels.index(r); pi_ = lambda r: NR * TI + NR + rels.index(r)
    torch.manual_seed(seed + vis); g = np.random.RandomState(seed + vis)
    head = torch.nn.Sequential(torch.nn.Linear(PC.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, _KM_DK)).to(dev)
    oh = torch.optim.Adam(head.parameters(), lr=1e-3)
    if NR >= 2 and TI >= 2:
        for st in range(1500):
            f1 = g.randint(0, TI, NR); f2 = (f1 + g.randint(1, TI, NR)) % TI
            z1 = F.normalize(head(PC[[r * TI + int(a) for r, a in enumerate(f1)]]), dim=-1); z2 = F.normalize(head(PC[[r * TI + int(b) for r, b in enumerate(f2)]]), dim=-1)
            lo = F.cross_entropy(z1 @ z2.t() / 0.1, torch.arange(NR, device=dev)); oh.zero_grad(); lo.backward(); oh.step()
    with torch.no_grad(): WK = F.normalize(head(PC), dim=-1)
    def wacc(rows_ix):
        tr = torch.stack([WK[[fi_(r, k) for k in range(TI)]].mean(0) for r in rels]); return float(((WK[rows_ix] @ tr.t()).argmax(-1) == torch.arange(NR, device=dev)).float().mean())
    w_te, w_pa = wacc([ti_(r) for r in rels]), wacc([pi_(r) for r in rels])
    ans_pool = sorted({e['ans'] for e in fs + hf})
    def write(M, facts, steps, old=()):
        nb = 256; nrp = int(nb * rep_) if old else 0
        for st in range(steps):
            fb = [facts[g.randint(len(facts))] for _ in range(nb - nrp)] + [old[g.randint(len(old))] for _ in range(nrp)]; ks = g.randint(0, TI, nb)
            val, idx = M.read(NK[[ix[e['A']] for e in fb]], WK[[fi_(e['r'], int(k)) for e, k in zip(fb, ks)]])
            lo = F.cross_entropy(F.normalize(val, dim=-1) @ NK.t() / 0.05, torch.tensor([ix[e['ans']] for e in fb], device=dev))
            M.opt.zero_grad(); lo.backward(); M.opt.step(); M.touched.update(idx.flatten().tolist())
    @torch.no_grad()
    def recall(M, facts, wk_of, nmax=400):
        facts = facts[:nmax]
        if not facts: return float('nan'), float('nan'), 0
        val, _ = M.read(NK[[ix[e['A']] for e in facts]], WK[[wk_of(e) for e in facts]]); vn = F.normalize(val, dim=-1)
        op = (vn @ NK.t()).argmax(-1).tolist(); oe = np.mean([names[o] == e['ans'] for o, e in zip(op, facts)]); rr = np.random.RandomState(seed + 7 + vis); hit = []
        for k, e in enumerate(facts):
            alts = [x for x in ans_pool if x not in (e['ans'], e['A'])]
            if len(alts) < 9: continue
            cs = [e['ans']] + [alts[j] for j in rr.choice(len(alts), 9, replace=False)]; hit.append(_first(vn[k] @ NK[[ix[c] for c in cs]].t()))
        return oe, (np.mean(hit) if hit else float('nan')), len(facts)
    te = lambda e: ti_(e['r']); pa = lambda e: pi_(e['r'])
    fmt = lambda x: f"{x[0]:.2f} / {x[1]:.2f} ({x[2]})" if x[2] else "- (0)"
    RTI_R = 'is connected to'
    from platypus.inference.premises import is_rti as _is_rti            # 16 Nov: typed writes ('head wording tail') are inferences too
    kind = lambda L, t=None: [e for e in L if (not _is_rti(e) if t == 'fact' else (_is_rti(e) and e.get('truth') is t))]
    # REBUILT: the whole pool written afresh
    M = _KMem(n_, d, dev, seed, lr_); steps = max(300, int(math.ceil(rows_ * len(fs) / 256))); write(M, fs, steps)
    rf, rh = recall(M, kind(fs, 'fact'), te), recall(M, kind(hf, 'fact'), te)
    rr_, rw_ = recall(M, kind(fs, True), te), recall(M, kind(fs, False), te)
    hr_, hw_ = recall(M, kind(hf, True), te), recall(M, kind(hf, False), te)
    pf = recall(M, [e for e in kind(fs, 'fact') if e['r'] in _DT_PARA], pa); pr = recall(M, [e for e in kind(fs, True) + kind(fs, False) if e['r'] in _DT_PARA], pa)
    byA = {}
    for e in fs: byA.setdefault(e['A'], []).append(e)
    direct = {(e['A'], e['ans']) for e in fs + hf}
    ch = [(a, b) for a in fs for b in byA.get(a['ans'], []) if b['ans'] != a['A'] and (a['A'], b['ans']) not in direct][:400]
    two = "no chains"
    if ch:
        with torch.no_grad():
            v1, _ = M.read(NK[[ix[a['A']] for a, b in ch]], WK[[te(a) for a, b in ch]]); bn = (F.normalize(v1, dim=-1) @ NK.t()).argmax(-1)
            v2, _ = M.read(NK[bn], WK[[te(b) for a, b in ch]]); vn = F.normalize(v2, dim=-1); rr = np.random.RandomState(seed + 8 + vis); hit = []
            op = (vn @ NK.t()).argmax(-1).tolist(); oe = np.mean([names[o] == b['ans'] for o, (a, b) in zip(op, ch)])
            for k, (a, b) in enumerate(ch):
                alts = [x for x in ans_pool if x not in (b['ans'], a['A'])]
                if len(alts) >= 9:
                    cs = [b['ans']] + [alts[j] for j in rr.choice(len(alts), 9, replace=False)]; hit.append(_first(vn[k] @ NK[[ix[c] for c in cs]].t()))
            hop1 = np.mean([names[int(bn[k])] == a['ans'] for k, (a, b) in enumerate(ch)])
        two = f"open {oe:.2f} / rank {np.mean(hit) if hit else float('nan'):.2f} (n {len(ch)}; first hop decoded right {hop1:.2f})"
    print(f"  [KEYED MEMORY | visit {vis + 1}] name x JEPA-wording key memory ({n_}x{n_} slots, top {_KM_KK}; {len(names)} names, {len(rels)} relations; wording head: "
          f"test wording's relation {w_te:.2f}, paraphrase {w_pa:.2f}) || REBUILT from {len(fs)} taught facts ({steps} write steps, {len(M.touched)} slots written), "
          f"open / rank (chance 0.10) in the TEST wording: facts TAUGHT {fmt(rf)} vs HELD BACK {fmt(rh)} | inferences RIGHT {fmt(rr_)} / WRONG {fmt(rw_)} vs held back "
          f"{fmt(hr_)} / {fmt(hw_)} | PARAPHRASED relation: facts {fmt(pf)}, inferences {fmt(pr)} | TWO-HOP, chain never taught: {two}", flush=True)
    # ERASE on a copy: oracle (the WRONG inferences) and the trigger's flags
    snap = M.v.detach().clone(); out = []
    for tag, X_ in (('ORACLE: the WRONG inferences', kind(fs, False)), ('FLAGGED by the trigger', [e for e in fs if e.get('flag')])):
        if not X_: continue
        Xk = {repr(e['key']) for e in X_}; keep_f = kind(fs, 'fact'); keep_r = [e for e in kind(fs, True) if repr(e['key']) not in Xk]
        b4 = [recall(M, X_, te), recall(M, keep_r, te), recall(M, keep_f, te)]
        with torch.no_grad():
            _, idx = M.read(NK[[ix[e['A']] for e in X_ for k in range(TI)]], WK[[fi_(e['r'], k) for e in X_ for k in range(TI)]])
            ids = torch.unique(idx.flatten()); M.v[ids] = 0.0
        af = [recall(M, X_, te), recall(M, keep_r, te), recall(M, keep_f, te)]
        out.append(f"{tag} ({len(X_)}; {len(ids)} slots): {fmt(b4[0])} -> {fmt(af[0])} | bystanders: RIGHT inferences {fmt(b4[1])} -> {fmt(af[1])}, facts {fmt(b4[2])} -> {fmt(af[2])}")
        with torch.no_grad(): M.v.copy_(snap)
    if out: print(f"  [KEYED MEMORY, ERASE | visit {vis + 1}] slots reached by the retracted facts' training-frame questions set to zero (a copy): " + " || ".join(out), flush=True)
    # PERSISTENT: new facts written, earlier ones refreshed; recall by the readout they were written at
    K = model.__dict__.get('_kmem')
    if K is None: K = model.__dict__['_kmem'] = dict(M=_KMem(n_, d, dev, seed + 1, lr_), when={})
    if K['M'].v.shape[1] != d: return
    new = [e for e in fs if repr(e['key']) not in K['when']]; old = [e for e in fs if repr(e['key']) in K['when']]
    if new: write(K['M'], new, max(50, int(math.ceil(rows_ * len(new) / (256 * (1 - rep_ if old else 1))))), old)
    for e in new: K['when'][repr(e['key'])] = vis
    ages = sorted({K['when'][repr(e['key'])] for e in fs}); parts = []
    for a in ages:
        L = [e for e in fs if K['when'].get(repr(e['key'])) == a]; parts.append(f"written at visit {a + 1}: {fmt(recall(K['M'], L, te))}")
    print(f"  [KEYED MEMORY, PERSISTENT | visit {vis + 1}] kept across readouts, read with today's keys ({len(new)} new facts written, {len(old)} refreshed at "
          f"{rep_:.0%} of each batch; {len(K['M'].touched)} of {n_ * n_} slots written), open / rank in the test wording by when written: " + " | ".join(parts), flush=True)


# ======================================================================================================================================
# 15 Nov: THE KEYED MEMORY INTEGRATED ON THE QUESTION ROWS (inf_kmi; MODEL CHANGE of cg27a_kmi). The system's own question rows (the pool's
# wake rows and the written inferences' dose rows) READ the memory where their answers are predicted: the read (a logit vector over bytes)
# is ADDED to the trunk's logits there, so the model's answer to a question is trunk + memory. The address comes from the row's own bytes:
# SUBJECT = the latest completed capitalised run of 3+ bytes in the question; WORDING = the question with that subject replaced by
# 'someone', through the trunk (last block, mean + last byte) and a JEPA head trained on the system's own frames (warm-started at every
# readout so the keys stay put); OFFSET = which answer byte. The memory learns from the same rows: cross-entropy of (trunk logits,
# DETACHED, + memory read) on the answer bytes, its own optimiser - so the trunk's training is exactly as without it (its losses, its
# gradients, its random stream) and the memory learns what the trunk does not yet know. Ordinary text never reads it.
# Offline (tools/int_mem.py, tools/jepa_mem.py; inference.kmem readout on the GPU, cg27a_kmem): taught facts 0.68-0.92 open in an unseen
# wording against the trunk's 0.06-0.25; erase exact.
# ======================================================================================================================================
import re as _re
_KMI_RUN = _re.compile(rb"[A-Z][A-Za-z0-9'\-\.]*(?: [A-Z][A-Za-z0-9'\-\.]*)*")
_KMI_MAXO = 31


def _kmi_subject(pb):
    """the latest capitalised run of 3+ bytes that is complete before the prompt's end (its next byte is read), or None"""
    best = None
    for m in _KMI_RUN.finditer(pb):
        if m.end() - m.start() >= 3 and m.end() < len(pb): best = m
    return pb[best.start():best.end()].decode('latin-1') if best else None


def _kmi_state(model, cfg, V):
    K = model.__dict__.get('_kmi')
    if K is None:
        dev = model.embed.weight.device; d = int(model.embed.weight.shape[1]); n = int(getattr(cfg, 'inf_kmi_n', 128)); g = torch.Generator(device='cpu').manual_seed(int(cfg.seed) + 5151)
        K = dict(n=n, d=d, V=V, k1=F.normalize(torch.randn(n, _KM_DK, generator=g), dim=-1).to(dev), k2=F.normalize(torch.randn(n, _KM_DK, generator=g), dim=-1).to(dev),
                 R1=(torch.randn(d, _KM_DK, generator=g) / math.sqrt(d)).to(dev), EOFF=F.normalize(torch.randn(_KMI_MAXO + 1, _KM_DK, generator=g), dim=-1).to(dev),
                 v=torch.zeros(n * n, V, device=dev, requires_grad=True), head=None, mu=None, nk={}, wk={}, nmu=None, steps=0, rows=0, hit=0, loss=[], touched=set())
        from platypus.common import _gpu_adam
        K['opt'] = _gpu_adam([K['v']], lr=float(getattr(cfg, 'inf_kmi_lr', 0.02))); model.__dict__['_kmi'] = K
        K['namekey'] = str(getattr(cfg, 'inf_kmi_namekey', 'trunk')); K['HN'] = 1 << 16; K['gate'] = int(getattr(cfg, 'inf_kmi_gate', 0))
        K['allt'] = int(getattr(cfg, 'inf_kma', 0)); K['gatew'] = float(getattr(cfg, 'inf_kmi_gatew', 0.5))   # 15 Nov ALL-TEXT address; gate weight
        if K['allt']: K['namekey'] = 'hash'                                     #   (all text: the identity hash, never the trunk's moving name codes)
        K['HR'] = F.normalize(torch.randn(K['HN'], d, generator=g), dim=-1).to(dev) if K['namekey'] == 'hash' else None
    return K


def _kmi_hash_key(K, n):
    """15 Nov: a NAME-IDENTITY key independent of the trunk: the sum of fixed random vectors of the name's byte 3-grams (lower case, with
    boundary marks), unit length - one name always the same key, different names nearly orthogonal, spelling variants close. GPU cg27a_kmem:
    the trunk's name codes DRIFT as it trains (facts written at visit 2 read 0.58 -> 0.49 -> 0.20 open by visit 4) and CROWD (written
    inferences 0.57 -> 0.05 open as the trunk learned them, while the trunk itself reached 0.75-0.88 rank)"""
    b = (' ' + n.lower() + ' ').encode('latin-1', 'replace'); ids = [((b[i] * 65599 + b[i + 1]) * 65599 + b[i + 2]) % K['HN'] for i in range(len(b) - 2)] or [0]
    return F.normalize(K['HR'][ids].sum(0), dim=-1)


def _kmi_name(model, K, names):
    from platypus.inference.distill import _name_codes
    if K.get('namekey') == 'hash':
        for n in dict.fromkeys(names):
            if n not in K['nk']: K['nk'][n] = _kmi_hash_key(K, n)
        return torch.stack([K['nk'][n] for n in names])
    new = [n for n in dict.fromkeys(names) if n not in K['nk']]
    if new:
        from platypus.inference.closed_form import _ws_batch, _ws_run
        cap = {}; h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
        try:
            for i0 in range(0, len(new), 64):
                ch = new[i0:i0 + 64]; X, _ = _ws_batch(model, [f"About {n}.".encode('latin-1', 'replace') for n in ch])
                with torch.no_grad(): _ws_run(model, X, 0)
                for j, n in enumerate(ch): K['nk'][n] = cap['h'][j, 5:5 + len(n.encode('latin-1', 'replace'))].float().mean(0)
        finally: h9.remove()
    E = torch.stack([K['nk'][n] for n in names])
    return F.normalize(E - (K['nmu'] if K['nmu'] is not None else E.mean(0)), dim=-1)


def _kmi_wording(model, K, masked):
    new = [m for m in dict.fromkeys(masked) if m not in K['wk']]
    if new and K['head'] is not None:
        pm, pl = _km_prefix_states(model, new); Z = torch.cat([pm, pl], -1)
        with torch.no_grad(): W = F.normalize(K['head']((Z - K['mu'][0]) / K['mu'][1]), dim=-1)
        for m, w in zip(new, W): K['wk'][m] = w
    return torch.stack([K['wk'][m] for m in masked]) if all(m in K['wk'] for m in masked) else None


def _kmi_read(K, nk, wk, offs):
    q1 = F.normalize(nk @ K['R1'], dim=-1); w2 = F.normalize(wk + 0.5 * K['EOFF'][offs], dim=-1)
    a1, i1 = (q1 @ K['k1'].t()).topk(_KM_KK, -1); a2, i2 = (w2 @ K['k2'].t()).topk(_KM_KK, -1); n = K['n']
    sc = (a1[:, :, None] + a2[:, None, :]).flatten(1); ix = (i1[:, :, None] * n + i2[:, None, :]).flatten(1)
    top, j = sc.topk(_KM_KK, -1); idx = ix.gather(-1, j); w = F.softmax(top / 0.05, -1)
    K['_w'] = w                                                                 # the read weights of the last read (the gate uses them)
    return (w[..., None] * K['v'][idx]).sum(1), idx


def _kmi_addr(model, K, prompts, ns):
    """per row (prompt bytes, answer length): (name keys, wording keys, offsets, row index, position) of every addressed answer byte"""
    rows = []
    for r, (pb, n_) in enumerate(zip(prompts, ns)):
        A = _kmi_subject(pb)
        if A is None or n_ <= 0: continue
        rows.append((r, A, pb.decode('latin-1').replace(A, 'someone'), n_))
    if not rows: return None
    W = _kmi_wording(model, K, [m for _, _, m, _ in rows])
    if W is None: return None
    N = _kmi_name(model, K, [A for _, A, _, _ in rows]); nk, wk, off, rr, pp = [], [], [], [], []; K['_subj'] = []
    for k, (r, A, m, n_) in enumerate(rows):
        for j in range(n_): nk.append(N[k]); wk.append(W[k]); off.append(min(j, _KMI_MAXO)); rr.append(r); pp.append(j); K['_subj'].append(A)
    return torch.stack(nk), torch.stack(wk), torch.tensor(off, device=N.device), rr, pp


# ======================================================================================================================================
# 15 Nov ALL-TEXT ADDRESSING (inf_kma; MODEL CHANGE when on, cg27a_kma): the memory's address is computed at EVERY byte of ANY text from
# the trunk's own forward pass - no separate masked pass, no question template - so the model (trunk + gated memory) predicts all text
# through it; the memory still WRITES only on the answer bytes of question rows.
#   SUBJECT   the latest COMPLETED capitalised run of 3+ bytes (causal: a run followed by a space stays open one byte longer - the next
#             byte may continue it - so the address never depends on the byte being predicted); its key is the byte 3-gram identity hash
#   WORDING   the bytes from the subject's end to the current position - or, inside a capitalised run that began after the subject (a
#             name being spelled), to that run's start; key = a small head over the MIDDLE block's states on those bytes (mean + last),
#             trained JEPA/InfoNCE-style so the training frames of one relation meet across subjects (in context: the subject is NOT masked)
#   OFFSET    bytes of the name being spelled so far (0 at its first byte), added to the wording key
#   GATE      (inf_kmi_gate) the subject was written AND inf_kmi_gatew of the read weight lies on written slots; a name being spelled takes
#             its first byte's decision
# Offline (tools/int_mem.py IM_GATE=1, stand-in trunk): gated reading on all text cost wiki +0.000-0.001 / dev +0.015-0.036 bits with recall
# unchanged (rank 1.00, exact 0.69-0.77); writes on answer bytes only (here) remove the frame words from the gate's subject index.
# ======================================================================================================================================
_KMA_MAXW = 96


def _kma_parse(b):
    """per state index i (it has read b[:i+1]): (i, subjects, wording start, wording end, offset) for every addressed position, or None"""
    runs = [(m.start(), m.end()) for m in _KMI_RUN.finditer(b)]
    if not runs: return None
    S0 = np.array([s for s, e in runs]); E0 = np.array([e for s, e in runs]); nb = len(b)
    ext = E0 + np.array([int(e < nb and b[e] == 32) for e in E0])              # a run followed by a space may go on: open one byte longer
    el = np.where(E0 - S0 >= 3)[0]
    if not len(el): return None
    t = np.arange(1, nb + 1)
    k = np.searchsorted(ext[el] + 1, t, 'right') - 1                          # the latest eligible run completed by t
    j = np.searchsorted(S0, t, 'left') - 1                                     # the latest run begun before t
    sj = el[np.maximum(k, 0)]; ws = E0[sj]; jj = np.maximum(j, 0)
    cur = (j >= 0) & (t <= ext[jj]) & (S0[jj] > ws)                            # a name being spelled after the subject
    we = np.where(cur, S0[jj], t); off = np.where(cur, t - S0[jj], 0)
    ok = (k >= 0) & (we - ws >= 1) & (we - ws <= _KMA_MAXW) & (off <= _KMI_MAXO)
    i = np.where(ok)[0]
    if not len(i): return None
    return i, [b[S0[s]:E0[s]].decode('latin-1') for s in sj[i]], ws[i], we[i], off[i]


def _kma_run(model, X, sl, grad=False):
    """the trunk's logits of X[:, :-1] and the middle block's states (detached, float), one forward"""
    from platypus.inference.closed_form import _ws_run
    cap = {}; blk = model.blocks[len(model.blocks) // 2]
    h9 = blk.register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', (o_[0] if isinstance(o_, tuple) else o_).detach()))
    try: lg = _ws_run(model, X, int(sl or 0), grad)
    finally: h9.remove()
    return lg, cap['h'].float()


def _kma_feats(X, H, spans=None):
    """addressed positions of every row of X (bytes read: X[:, :T], T = H's length) and their wording features (middle states, mean + last)"""
    T = H.shape[1]; Xc = X[:, :T].detach().cpu().numpy().astype(np.uint8); R, I, S, WS, WE, OF = [], [], [], [], [], []
    for r in range(Xc.shape[0]):
        if spans is not None and r not in spans: continue
        a = _kma_parse(bytes(Xc[r]))
        if a is None: continue
        i, sj, ws, we, off = a
        if spans is not None:
            m = (i >= spans[r][0]) & (i < spans[r][1])
            if not m.any(): continue
            i, ws, we, off = i[m], ws[m], we[m], off[m]; sj = [s for s, q in zip(sj, m) if q]
        R.append(np.full(len(i), r)); I.append(i); S += sj; WS.append(ws); WE.append(we); OF.append(off)
    if not S: return None
    R, I, WS, WE, OF = map(np.concatenate, (R, I, WS, WE, OF)); dev = H.device; C = H.cumsum(1)
    rt = torch.as_tensor(R, device=dev); a_ = torch.as_tensor(WS, device=dev); b_ = torch.as_tensor(WE, device=dev)
    Z = torch.cat([(C[rt, b_ - 1] - C[rt, a_ - 1]) / (b_ - a_).float()[:, None], H[rt, b_ - 1]], -1)
    return dict(r=R, i=I, s=S, ws=WS, we=WE, off=OF, Z=Z, offt=torch.as_tensor(OF, device=dev))


def _kma_keys(model, K, a):
    if len(K['nk']) > 200000: K['nk'] = {}                                      # the hash keys are a cache (never move): bounded
    with torch.no_grad(): a['wk'] = F.normalize(K['head']((a['Z'] - K['mu'][0]) / K['mu'][1]), dim=-1)
    a['nk'] = _kmi_name(model, K, a['s']); return a


def _kma_gate(K, a, idx, no_rti=False):
    """open where the subject was written and inf_kmi_gatew of the read weight is on written slots; a name being spelled follows its first byte"""
    wm = K.get('wmask'); dev = idx.device
    if wm is None: return torch.zeros(len(a['s']), dtype=torch.bool, device=dev)
    wf = (K['_w'] * wm[idx].float()).sum(-1); subj = K.get('subj', set())
    ok = (wf >= float(K.get('gatew', 0.5))).cpu().numpy() & np.array([s in subj for s in a['s']])
    if no_rti and K.get('wmask_rti') is not None:                              # 15 Nov GATE RULE (readout): reads that fall mostly on the untyped
        ok &= ((K['_w'] * K['wmask_rti'][idx].float()).sum(-1) < 0.5).cpu().numpy()   #   inferences' slots stay shut on text
    sp = np.where(a['off'] > 0)[0]
    if len(sp):
        key = {(int(r), int(i)): q for q, (r, i) in enumerate(zip(a['r'], a['i']))}
        for q in sp:
            q0 = key.get((int(a['r'][q]), int(a['we'][q]) - 1))
            if q0 is not None: ok[q] = ok[q0]
    return torch.as_tensor(ok, device=dev)


def kma_logits(model, K, X, lg, H, gate=None, no_rti=False):
    """the model's logits: trunk + the (gated) memory read at EVERY addressed byte; also (row, state index) -> open, addressed and open counts"""
    out = lg.clone().float(); a = _kma_feats(X, H)
    if a is None: return out, {}, 0, 0
    _kma_keys(model, K, a); mv, idx = _kmi_read(K, a['nk'], a['wk'], a['offt'])
    g_ = K.get('gate') if gate is None else gate
    ok = _kma_gate(K, a, idx, no_rti) if g_ else torch.ones(len(a['s']), dtype=torch.bool, device=out.device)
    rt = torch.as_tensor(a['r'], device=out.device); it = torch.as_tensor(a['i'], device=out.device)
    if bool(ok.any()): out = out.index_put((rt[ok], it[ok]), mv[ok].to(out.dtype), accumulate=True)
    okl = ok.tolist(); return out, {(int(r), int(i)): o for r, i, o in zip(a['r'], a['i'], okl)}, len(okl), int(sum(okl))


def _kma_addr_rows(model, K, X, sl, p0s, ns):
    """as _kmi_addr, from the all-text address: the answer bytes of each row (state p0 + j predicts answer byte j)"""
    _, H = _kma_run(model, X, sl); spans = {r: (p0, p0 + n) for r, (p0, n) in enumerate(zip(p0s, ns)) if n > 0}
    a = _kma_feats(X, H, spans)
    if a is None: return None
    _kma_keys(model, K, a); K['_subj'] = list(a['s'])
    return a['nk'], a['wk'], a['offt'], [int(r) for r in a['r']], [int(i) - p0s[int(r)] for r, i in zip(a['r'], a['i'])]


def _kmi_track(K, items, rr, z, mv, tg):
    """15 Nov READOUT (Go-CLS, Sun et al. 2023: consolidate what is PREDICTABLE; learning speed as its estimate): per written inference,
    the memory's loss on its answer bytes each time it is learned, and the trunk's own loss on them (how predictable it was without it)"""
    try:
        from platypus.inference.premises import _RTI_R
        with torch.no_grad():
            cm = F.cross_entropy(z.detach() + mv.detach(), tg, reduction='none'); ct = F.cross_entropy(z.detach(), tg, reduction='none')
        acc = {}
        for q, r in enumerate(rr): acc.setdefault(r, []).append(q)
        L = K.setdefault('ls', {})
        for r, qs in acc.items():
            k = str(items[r][3]) if len(items[r]) > 3 else ''
            if _RTI_R not in k: continue
            key = __import__('ast').literal_eval(k); kk = (key[1], key[3])
            if len(L.get(kk, ())) < 64: L.setdefault(kk, []).append((K['steps'], float(cm[qs].mean()), float(ct[qs].mean())))
    except Exception:
        pass


def kmi_rows_loss(model, cfg, items, lg, X, sl=None):
    """the memory learns from question rows (items: (prompt, answer, ...)); lg: the trunk's logits for X = prompt + answer; trunk untouched"""
    if not int(getattr(cfg, 'inf_kmi', 0)): return
    K = _kmi_state(model, cfg, int(lg.shape[-1]))
    if K['head'] is None: return
    if K.get('allt'):                                                          # 15 Nov ALL-TEXT ADDRESS (inf_kma): from the rows' own forward
        try:
            p0s = [len(it[0]) - 1 for it in items]; ns = [max(0, min(len(it[1]), lg.shape[1] - p0)) for it, p0 in zip(items, p0s)]
            a = _kma_addr_rows(model, K, X, sl, p0s, ns); K['rows'] += len(items)
            if a is None: return
            nk, wk, off, rr, pp = a; K['hit'] += len(set(rr)); dev = lg.device
            rt = torch.as_tensor(rr, device=dev); it_ = torch.as_tensor([p0s[r] + j for r, j in zip(rr, pp)], device=dev)
            z = lg[rt, it_].detach().float(); tg = X[rt, it_ + 1]
            mv, idx = _kmi_read(K, nk, wk, off); lo = F.cross_entropy(z + mv, tg); _kmi_track(K, items, rr, z, mv, tg)
            K['opt'].zero_grad(); lo.backward()
            if int(getattr(cfg, 'inf_kmi_train', 1)): K['opt'].step()          # 15 Nov CONTROL (inf_kmi_train 0): everything computed, the values never move
            K['steps'] += 1; K['loss'].append(float(lo.detach())); K.setdefault('subj', set()).update(K['_subj'])
            if 'wmask' not in K: K['wmask'] = torch.zeros(K['n'] ** 2, dtype=torch.bool, device=idx.device)
            K['wmask'][idx.flatten()] = True
            try:                                                               # 15 Nov: the slots written by the untyped inferences' rows (gate-rule readout)
                from platypus.inference.premises import _RTI_R
                ri = [q for q, r in enumerate(rr) if len(items[r]) > 3 and _RTI_R in str(items[r][3])]
                if ri:
                    if 'wmask_rti' not in K: K['wmask_rti'] = torch.zeros(K['n'] ** 2, dtype=torch.bool, device=idx.device)
                    K['wmask_rti'][idx[ri].flatten()] = True
            except Exception: pass
            if len(K['touched']) < 10 ** 6: K['touched'].update(idx.flatten().tolist())
        except Exception:
            from platypus.common import _fail
            _fail('inference.kmem:kma_rows')
        return
    try:
        p0s = [len(it[0]) - 1 for it in items]; ns = [min(len(it[1]), lg.shape[1] - p0) for it, p0 in zip(items, p0s)]
        a = _kmi_addr(model, K, [bytes(it[0]) if not isinstance(it[0], bytes) else it[0] for it in items], ns)
        K['rows'] += len(items)
        if a is None: return
        nk, wk, off, rr, pp = a; K['hit'] += len(set(rr))
        z = torch.stack([lg[r, p0s[r] + j].detach().float() for r, j in zip(rr, pp)]); tg = torch.stack([X[r, p0s[r] + 1 + j] for r, j in zip(rr, pp)])
        mv, idx = _kmi_read(K, nk, wk, off); lo = F.cross_entropy(z + mv, tg); _kmi_track(K, items, rr, z, mv, tg)
        K['opt'].zero_grad(); lo.backward()
        if int(getattr(cfg, 'inf_kmi_train', 1)): K['opt'].step()              # 15 Nov CONTROL (inf_kmi_train 0): everything computed, the values never move
        K['steps'] += 1; K['loss'].append(float(lo.detach()))
        K.setdefault('subj', set()).update(K['_subj'])                          # 15 Nov GATE: the subjects written, and the slots written
        if 'wmask' not in K: K['wmask'] = torch.zeros(K['n'] ** 2, dtype=torch.bool, device=idx.device)
        K['wmask'][idx.flatten()] = True
        if len(K['touched']) < 10 ** 6: K['touched'].update(idx.flatten().tolist())
    except Exception:
        from platypus.common import _fail
        _fail('inference.kmem:kmi_rows')


def kmi_logits(model, K, prompts_b, X, lg, sl=None):
    """the model's logits WITH the memory for rows whose question is prompts_b[r] (answer bytes after it): lg + memory read at answer positions"""
    p0s = [len(pb) - 1 for pb in prompts_b]; ns = [lg.shape[1] - p0 for p0 in p0s]
    if K.get('allt'):                                                          # 15 Nov ALL-TEXT: the read at every addressed byte of the row
        _, H = _kma_run(model, X, sl); out, opn, _, _ = kma_logits(model, K, X, lg, H)
        K['_open'] = {r: bool(opn.get((r, p0), False)) for r, p0 in enumerate(p0s)}
        return out
    a = _kmi_addr(model, K, prompts_b, [min(n, _KMI_MAXO + 1) for n in ns])
    if a is None: return lg
    nk, wk, off, rr, pp = a; mv, idx = _kmi_read(K, nk, wk, off); out = lg.clone().float(); subj = K['_subj']
    if K.get('gate'):                                                           # 15 Nov GATE (inf_kmi_gate): read only where the address is one the memory has
        wm = K.get('wmask'); wf = (K['_w'] * wm[idx].float()).sum(-1) if wm is not None else torch.zeros(len(rr), device=out.device)   # written: the
        ok = [(s_ in K.get('subj', ())) and float(wf[k]) >= 0.5 for k, s_ in enumerate(subj)]   #   subject was written AND half the read weight is on written slots
        first = {}
        for k, r in enumerate(rr): first.setdefault(r, ok[k])                   # the decision is the answer's FIRST byte's, for the whole answer
        K['_open'] = first
        for k, (r, j) in enumerate(zip(rr, pp)):
            if first[r]: out[r, p0s[r] + j] += mv[k]
        return out
    for k, (r, j) in enumerate(zip(rr, pp)): out[r, p0s[r] + j] += mv[k]
    return out


def _kma_refresh(model, cfg, K, fs, FR, vis, S_slot):
    """ALL-TEXT wording head: InfoNCE over the middle block's states at the end of each training frame WITH its real subject - one relation's
    frames meet across subjects and frames (anchor and positive differ in both); warm start after the first readout"""
    from platypus.inference.closed_form import _ws_batch
    dev = model.embed.weight.device; g = np.random.RandomState(int(cfg.seed) + 5252 + vis); by = {}
    for e in fs: by.setdefault(e['r'], {}).setdefault(e['A'], e['d'])
    rels = [r for r in sorted(by) if len(by[r]) >= 2]
    if len(rels) < 2: return
    pre = []
    for ri, r in enumerate(rels):
        As = sorted(by[r]); As = [As[q] for q in g.choice(len(As), min(12, len(As)), replace=False)]
        for A in As:
            for k, f in enumerate(FR): pre.append((f.format(A=A, r=r).encode('latin-1', 'replace'), ri, A, k, int(S_slot(by[r][A])) if S_slot else 0))
    Z, lab = [], []
    for sl in sorted({p[4] for p in pre}):
        P_ = [p for p in pre if p[4] == sl]
        for i0 in range(0, len(P_), 64):
            ch = P_[i0:i0 + 64]; X, _ = _ws_batch(model, [p[0] + b'x' for p in ch])
            with torch.no_grad(): _, H = _kma_run(model, X, sl)
            a = _kma_feats(X, H, {q: (len(p[0]) - 1, len(p[0])) for q, p in enumerate(ch)})
            if a is None: continue
            for q, r in enumerate(a['r']): Z.append(a['Z'][q]); lab.append(ch[int(r)][1:4])
    if len(Z) < 8: return
    FT = torch.stack(Z)
    if K['head'] is None:
        K['mu'] = (FT.mean(0), FT.std(0) + 1e-6)
        from platypus.common import _gpu_adam
        K['head'] = torch.nn.Sequential(torch.nn.Linear(FT.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, _KM_DK)).to(dev); K['hopt'] = _gpu_adam(K['head'].parameters(), lr=1e-3)
    FTn = (FT - K['mu'][0]) / K['mu'][1]; idx = {}
    for q, (ri, A, k) in enumerate(lab): idx.setdefault(ri, []).append(q)
    RL = [ri for ri in idx if len({lab[q][1] for q in idx[ri]}) >= 2]
    if len(RL) < 2: return
    for st in range(1500 if 'trained' not in K else 300):
        a_, b_ = [], []
        for ri in RL:
            q = idx[ri][g.randint(len(idx[ri]))]; c = [p for p in idx[ri] if lab[p][1] != lab[q][1] and lab[p][2] != lab[q][2]] or [p for p in idx[ri] if lab[p][1] != lab[q][1]]
            a_.append(q); b_.append(c[g.randint(len(c))])
        z1 = F.normalize(K['head'](FTn[a_]), dim=-1); z2 = F.normalize(K['head'](FTn[b_]), dim=-1)
        lo = F.cross_entropy(z1 @ z2.t() / 0.1, torch.arange(len(RL), device=dev)); K['hopt'].zero_grad(); lo.backward(); K['hopt'].step()
    K['trained'] = True; K['hloss'] = float(lo.detach()); K['hrels'] = len(RL)


def kmi_refresh(model, cfg, ents, held, vis, S_slot=None):
    """at every readout: the name keys (the trunk moved) and the JEPA wording head (warm start) over the pool's relations and frames"""
    from platypus.inference.distill import _dt_forms, _DT_PARA
    fs = [e for e in ents + held if e['key'][0] == 'fact']
    if not fs: return None
    K = _kmi_state(model, cfg, int(cfg.vocab)); dev = model.embed.weight.device; FR = _dt_forms(cfg); TI = len(FR)
    if K.get('allt'):
        _kma_refresh(model, cfg, K, fs, FR, vis, S_slot); return K
    rels = sorted({e['r'] for e in fs}); NR = len(rels)
    if K.get('namekey') != 'hash':                                             # trunk name codes move with the trunk: recomputed; hashed keys never move
        K['nk'] = {}; names = sorted({e['A'] for e in fs} | {e['ans'] for e in fs}); _kmi_name(model, K, names); K['nmu'] = torch.stack([K['nk'][n] for n in names]).mean(0)
    tx = [f.format(A='someone', r=r) for r in rels for f in FR]; pm, pl = _km_prefix_states(model, tx); PC = torch.cat([pm, pl], -1)
    if K['head'] is None:
        K['mu'] = (PC.mean(0), PC.std(0) + 1e-6)
        from platypus.common import _gpu_adam
        K['head'] = torch.nn.Sequential(torch.nn.Linear(PC.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, _KM_DK)).to(dev); K['hopt'] = _gpu_adam(K['head'].parameters(), lr=1e-3)
    PCn = (PC - K['mu'][0]) / K['mu'][1]; g = np.random.RandomState(int(cfg.seed) + 5252 + vis)
    if NR >= 2 and TI >= 2:
        for st in range(1500 if vis == 0 or 'trained' not in K else 300):
            f1 = g.randint(0, TI, NR); f2 = (f1 + g.randint(1, TI, NR)) % TI
            z1 = F.normalize(K['head'](PCn[[r * TI + int(a) for r, a in enumerate(f1)]]), dim=-1); z2 = F.normalize(K['head'](PCn[[r * TI + int(b) for r, b in enumerate(f2)]]), dim=-1)
            lo = F.cross_entropy(z1 @ z2.t() / 0.1, torch.arange(NR, device=dev)); K['hopt'].zero_grad(); lo.backward(); K['hopt'].step()
        K['trained'] = True
    K['wk'] = {}
    _kmi_wording(model, K, tx + [f"It is on record that someone {r} " for r in rels] + [f"someone {_DT_PARA[r]} " for r in rels if r in _DT_PARA])
    return K


@_diag_readout('_kmi_status_readout')
def _kmi_status_readout(model, cfg, K, fs, score, te, vis):
    """15 Nov READOUTS. BY STATUS: the written inferences split by consolidation status (judged and KEPT - taught to the trunk; FLAGGED - never
    taught; AWAITING judgement - memory only) and by truth, WITH the memory vs the trunk: kept ones should reach the trunk, flagged and
    awaiting ones should not; also by the visit written (a fresh batch is not yet in the memory). LEARNING SPEED AS A JUDGE (Go-CLS):
    per inference, the memory's loss at its first and latest learning and the trunk's own loss at its first (predictability), AUC right vs
    wrong (label-free signals; the labels only score them)"""
    from platypus.inference.premises import _PM, _RTI_R, rti_ent, is_rti, rti_wkey
    from platypus.inference.compress import _cg_auc
    W = _PM.get('rti') or {}
    if not W: return
    inf_ = [e for e in fs if is_rti(e) and rti_wkey(e) in W]
    st = lambda e: W[rti_wkey(e)]
    grp = [('KEPT right', lambda w: w.get('judged') is not None and not w.get('flag') and w['truth']), ('KEPT wrong', lambda w: w.get('judged') is not None and not w.get('flag') and not w['truth']),
           ('FLAGGED right', lambda w: w.get('flag') and not w.get('ret') and w['truth']), ('FLAGGED wrong', lambda w: w.get('flag') and not w.get('ret') and not w['truth']),
           ('RETRACTED (removed from the memory)', lambda w: bool(w.get('ret'))),
           ('AWAITING (memory only)', lambda w: w.get('judged') is None)]
    seen = {rti_wkey(e) for e in inf_}                                         # retracted inferences leave the taught pool: take them from the ledger
    inf_ = inf_ + [rti_ent((A, C), w) for (A, C), w in W.items() if w.get('ret') and (A, C) not in seen]
    parts = [f"{nm} {score([e for e in inf_ if f(st(e))], te, 30, False)}" for nm, f in grp]
    vs = sorted({st(e).get('vis') for e in inf_ if st(e).get('vis') is not None})
    parts += [f"written at visit {v + 1}: {score([e for e in inf_ if st(e).get('vis') == v], te, 30, False)}" for v in vs[-2:]]
    print(f"  [INTEGRATED KEYED MEMORY, BY STATUS | visit {vis + 1}] written inferences, rank among 10 WITH the memory vs the trunk alone || " + " | ".join(parts), flush=True)
    L = K.get('ls') or {}; rows = []
    for kk, h in L.items():
        if kk in W and len(h) >= 4: rows.append((bool(W[kk]['truth']), h))
    if len(rows) >= 20 and any(t for t, h in rows) and any(not t for t, h in rows):
        y = np.array([t for t, h in rows])
        sig = {'memory loss at first learning (low = predictable)': np.array([-np.mean([x[1] for x in h[:2]]) for t, h in rows]),
               'memory loss now (low = learned)': np.array([-np.mean([x[1] for x in h[-2:]]) for t, h in rows]),
               'LEARNING SPEED (loss first - now)': np.array([np.mean([x[1] for x in h[:2]]) - np.mean([x[1] for x in h[-2:]]) for t, h in rows]),
               "TRUNK's own loss at first (predictability)": np.array([-np.mean([x[2] for x in h[:2]]) for t, h in rows])}
        print(f"  [LEARNING SPEED AS A JUDGE (Go-CLS) | visit {vis + 1}] {len(rows)} written inferences learned 4+ times (right {y.mean():.2f}); AUC right vs wrong "
              f"(label-free signals; 0.5 = none; the current judge 0.64): " + " | ".join(f"{k} {_cg_auc(v[y], v[~y]):.3f}" for k, v in sig.items()), flush=True)


def _kma_twohop(model, cfg, K, S_slot, fs, pool, te, vis, cap=30, memonly=False):
    """15 Nov READOUT, TWO-HOP THROUGH THE MEMORY (after REMERGE, Kumaran & McClelland 2012: the hippocampus's output fed back as the next
    query): chains of TAUGHT facts A r1 B, B r2 C never taught as a chain. The model decodes B greedily after 'It is on record that A r1 ', then
    is asked 'So B' r2 ' with its OWN decoded B' - with the all-text address the decoded name becomes the next subject. WITH the memory (gated)
    vs the trunk alone (each decodes its own B'): first hop exact, and C's rank among 10 (chance 0.10); also with the TRUE B given (ceiling)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.premises import _RTI_R, is_rti, rti_wkey
    if memonly:                                                                # 15 Nov: chains with a hop ONLY the memory holds (an inference awaiting
        from platypus.inference.premises import _PM                            #   judgement: never taught to the trunk) - composition through the memory
        W = _PM.get('rti') or {}; MO = [e for e in fs if is_rti(e) and (W.get(rti_wkey(e)) or {}).get('judged', 0) is None]
        F0 = [e for e in fs if not is_rti(e)] + MO; mo = {id(e) for e in MO}; byA = {}
        for e in F0: byA.setdefault(e['A'], []).append(e)
        ch = [(e1, e2) for e1 in F0 for e2 in byA.get(e1['ans'], ()) if e2['ans'] not in (e1['A'], e1['ans']) and (id(e1) in mo or id(e2) in mo)]
    else:
        F_ = [e for e in fs if not is_rti(e)]; byA = {}
        for e in F_: byA.setdefault(e['A'], []).append(e)
        ch = [(e1, e2) for e1 in F_ for e2 in byA.get(e1['ans'], ()) if e2['ans'] not in (e1['A'], e1['ans'])]
    tag = 'TWO-HOP, MEMORY-ONLY HOP' if memonly else 'TWO-HOP'
    if len(ch) < 5:
        print(f"  [INTEGRATED KEYED MEMORY, {tag} | visit {vis + 1}] too few chains ({len(ch)})", flush=True); return
    rs = np.random.RandomState(int(cfg.seed) + 5858 + vis); ch = [ch[i] for i in rs.choice(len(ch), min(cap, len(ch)), replace=False)]
    def dec(pb, sl, use, n):
        o = b''
        for _ in range(n):
            Xg, _ = _ws_batch(model, [pb + o + b' ']); zg = _ws_run(model, Xg, sl).float()
            if use: zg = kmi_logits(model, K, [pb + o], Xg, zg, sl)
            q = len(pb) + len(o) - 1
            if q >= zg.shape[1]: break
            o += bytes([int(zg[0, q].argmax())])
        return o
    def rank(pb, C, sl, use):
        alts = [x for x in pool if x != C]
        if len(alts) < 9: return None
        cs = [C] + [alts[j] for j in rs.choice(len(alts), 9, replace=False)]; cb = [(c + '.').encode('latin-1', 'replace') for c in cs]
        X, _ = _ws_batch(model, [pb + c for c in cb]); z = _ws_run(model, X, sl).float()
        if use: z = kmi_logits(model, K, [pb] * len(cb), X, z, sl)
        lp = F.log_softmax(z, -1); p0 = len(pb) - 1; sc = []
        from platypus.inference.closed_form import _vec_on, _vals
        if _vec_on(model):                                                     # kra179: the same per-row means, one copy
            v9 = _vals([lp[j, torch.arange(p0, p0 + n_, device=lp.device), X[j, p0 + 1:p0 + 1 + n_]].mean() if n_ > 0 else None for j, n_ in enumerate([min(len(c), lp.shape[1] - p0) for c in cb])])
            sc = [float(x) if x is not None else -1e9 for x in v9]; return int(sc[0] > max(sc[1:]))
        for j, c in enumerate(cb):
            n_ = min(len(c), lp.shape[1] - p0); sc.append(float(lp[j, torch.arange(p0, p0 + n_, device=lp.device), X[j, p0 + 1:p0 + 1 + n_]].mean()) if n_ > 0 else -1e9)
        return int(sc[0] > max(sc[1:]))
    res = {True: [[], [], []], False: [[], [], []]}
    with torch.no_grad():
        for e1, e2 in ch:
            sl = int(S_slot(e1['d'])); pb = te(e1).encode('latin-1', 'replace'); B = e1['ans'].encode('latin-1', 'replace')
            for use in (True, False):
                o = dec(pb, sl, use, len(B)); res[use][0].append(int(o == B))
                b2 = o.decode('latin-1').strip() or 'someone'
                r2 = rank(f"It is on record that {b2} {e2['r']} ".encode('latin-1', 'replace'), e2['ans'], int(S_slot(e2['d'])), use)
                r3 = rank(te(e2).encode('latin-1', 'replace'), e2['ans'], int(S_slot(e2['d'])), use)
                if r2 is not None: res[use][1].append(r2)
                if r3 is not None: res[use][2].append(r3)
    m = lambda L: f"{np.mean(L):.2f}" if L else '-'
    print(f"  [INTEGRATED KEYED MEMORY, {tag} | visit {vis + 1}] {len(ch)} chains {'with a hop ONLY the memory holds (an inference awaiting judgement)' if memonly else 'of taught facts'} (A r1 B, B r2 C; never taught as a chain), the model's OWN decoded B "
          f"asked next: WITH the memory first hop exact {m(res[True][0])}, C rank among 10 {m(res[True][1])} (true B given {m(res[True][2])}) | trunk alone "
          f"{m(res[False][0])}, {m(res[False][1])} (true B {m(res[False][2])}) (chance 0.10)", flush=True)


def _kma_ptr_reads(model, K, prompts, sl):
    """the memory's read at the FIRST answer byte of each prompt: (slot indices, read weights) per prompt (None where unaddressed)"""
    from platypus.inference.closed_form import _ws_batch
    out = [None] * len(prompts)
    for i0 in range(0, len(prompts), 64):
        ch = prompts[i0:i0 + 64]; X, _ = _ws_batch(model, [pb + b'x' for pb in ch]); p0s = [len(pb) - 1 for pb in ch]
        a = _kma_addr_rows(model, K, X, sl, p0s, [1] * len(ch))
        if a is None: continue
        nk, wk, off, rr, pp = a; _, idx = _kmi_read(K, nk, wk, off); w = K['_w']
        for k, (r, j) in enumerate(zip(rr, pp)):
            if j == 0: out[i0 + r] = (idx[k].tolist(), w[k].tolist())
    return out


def _kma_tcode(model, K, names):
    """the trunk's own code of each name (last block, mean over the name's bytes in 'About <name>.'), unit length - the LEARNED key of route C"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    C = K.setdefault('tcode', {}); new = [n for n in dict.fromkeys(names) if n not in C]
    if new:
        cap = {}; h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
        try:
            for i0 in range(0, len(new), 64):
                ch = new[i0:i0 + 64]; X, _ = _ws_batch(model, [f"About {n}.".encode('latin-1', 'replace') for n in ch])
                with torch.no_grad(): _ws_run(model, X, 0)
                for j, n in enumerate(ch): C[n] = cap['h'][j, 5:5 + len(n.encode('latin-1', 'replace'))].float().mean(0)
        finally: h9.remove()
    return torch.stack([C[n] for n in names])


def _gist_z(model, cfg, K, names):
    """kra175: the GIST's codes - the trunk's name codes, CENTRED like route J's when inf_gist_centre (minus their mean; a large trunk's raw codes
    share one big direction), unit length. The mean is kept for the wake (model._gist_mu)."""
    R = _kma_tcode(model, K, names).float()
    if int(getattr(cfg, 'inf_gist_centre', 0)): mu = R.mean(0); model.__dict__['_gist_mu'] = mu.detach(); R = R - mu
    return F.normalize(R, dim=-1)


def _gist_best(sc, pool_ix, a):
    """kra175 READOUT FIX: argmax over the pool with the SUBJECT ITSELF masked (as in training; the residual z + UV^T z otherwise lands on it)"""
    if a in pool_ix: sc = sc.clone(); sc[..., pool_ix[a]] = float('-inf')
    return int(sc.argmax())


def _kma_twohop_key(model, cfg, K, S_slot, fs, pool, vis, cap=60):
    """16 Nov READOUT, A MEMORY THAT RETURNS KEYS (route C, tools/key_return.py; inf_kmc_keyread): every written entry's slot address at its
    answer's first byte records the ANSWER NAME (a pointer table beside the slots' byte values); a read returns a DISTRIBUTION over answer names
    (route A); hop 2 asks about each of the top KR names with its weight - and, for a name that is not a written subject, about the nearest
    written subject by the trunk's own name code (route C's learned fallback: aliases). Chains A r1 B, B r2 C of entries in the memory (facts
    and inferences), never taught as a chain: first hop (the pointer's best name = B), C's rank among 10 by the composed score, and C top-1 among
    every answer name - vs the model decoding B and asking next (the TWO-HOP readout above)."""
    from platypus.inference.premises import is_rti
    te = lambda A, r: f"It is on record that {A} {r} ".encode('latin-1', 'replace')
    by_d = {}
    for e in fs: by_d.setdefault(int(S_slot(e['d'])), []).append(e)
    PTR = {}
    for sl, L in by_d.items():                                                 # the pointer table: slot -> {answer name: read weight}
        rd = _kma_ptr_reads(model, K, [te(e['A'], e['r']) for e in L], sl)
        for e, x in zip(L, rd):
            if x is None: continue
            for s, w in zip(*x): d_ = PTR.setdefault(s, {}); d_[e['ans']] = d_.get(e['ans'], 0.0) + w
    subj = sorted({e['A'] for e in fs})
    if not PTR or len(subj) < 5:
        print(f"  [KEY-RETURNING MEMORY, TWO-HOP | visit {vis + 1}] too few entries", flush=True); return
    SC = F.normalize(_kma_tcode(model, K, subj), dim=-1); SI = {n: i for i, n in enumerate(subj)}
    def dist(prompts, sl):
        res = []
        for x in _kma_ptr_reads(model, K, prompts, sl):
            d_ = {}
            if x is not None:
                for s, w in zip(*x):
                    for n, v in PTR.get(s, {}).items(): d_[n] = d_.get(n, 0.0) + w * v
            z = sum(d_.values()); res.append({n: v / z for n, v in d_.items()} if z > 0 else {})
        return res
    byA = {}
    for e in fs: byA.setdefault(e['A'], []).append(e)
    ch = [(e1, e2) for e1 in fs for e2 in byA.get(e1['ans'], ()) if e2['ans'] not in (e1['A'], e1['ans'])]
    if len(ch) < 5:
        print(f"  [KEY-RETURNING MEMORY, TWO-HOP | visit {vis + 1}] too few chains ({len(ch)})", flush=True); return
    rs = np.random.RandomState(int(cfg.seed) + 6161 + vis); ch = [ch[i] for i in rs.choice(len(ch), min(cap, len(ch)), replace=False)]
    KR = int(getattr(cfg, 'inf_kmc_keyread_k', 5)); res = {m: [[], [], []] for m in ('A', 'C')}; nfb = 0; ninf = 0
    with torch.no_grad():
        for e1, e2 in ch:
            ninf += int(is_rti(e1) or is_rti(e2)); d1 = dist([te(e1['A'], e1['r'])], int(S_slot(e1['d'])))[0]
            Bs = sorted(d1, key=d1.get, reverse=True)[:KR]; alts = [x for x in pool if x != e2['ans']]
            if len(alts) < 9: continue
            cs = [e2['ans']] + [alts[j] for j in rs.choice(len(alts), 9, replace=False)]
            for m in ('A', 'C'):
                qs = []
                for b in Bs:
                    q = b
                    if m == 'C' and b not in SI:                               # route C: not a written subject -> the nearest written subject by the trunk's code
                        v = F.normalize(_kma_tcode(model, K, [b]), dim=-1)[0]; q = subj[int((SC @ v).argmax())]; nfb += 1
                    qs.append(q)
                d2s = dist([te(q, e2['r']) for q in qs], int(S_slot(e2['d']))) if qs else []
                sc = {}
                for b, d2 in zip(Bs, d2s):
                    for n, v in d2.items(): sc[n] = sc.get(n, 0.0) + d1[b] * v
                res[m][0].append(int(bool(Bs) and Bs[0] == e1['ans']))
                s10 = [sc.get(c, 0.0) for c in cs]; res[m][1].append(int(s10[0] > max(s10[1:])))
                res[m][2].append(int(bool(sc) and max(sc, key=sc.get) == e2['ans']))
    mm = lambda L: f"{np.mean(L):.2f}" if L else '-'
    print(f"  [KEY-RETURNING MEMORY, TWO-HOP | visit {vis + 1}] {len(ch)} chains of entries in the memory ({ninf} with an inference hop; never taught as a chain), "
          f"pointer table over {len(PTR)} slots, top {KR} names carried to hop 2 || ROUTE A (pointers): first hop {mm(res['A'][0])}, C rank among 10 {mm(res['A'][1])}, "
          f"C top-1 among all answers {mm(res['A'][2])} | ROUTE C (pointers + the trunk's name code for names that are not written subjects; {nfb} fallbacks): "
          f"{mm(res['C'][0])}, {mm(res['C'][1])}, {mm(res['C'][2])} (compare TWO-HOP: the model decoding B and asking next; chance 0.10)", flush=True)


def kma_compose_write(model, cfg, K, S_slot, fs, vis):
    """17 Nov THE COMPOSING BUILD (inf_kmc_compose; ONE model change): the key-returning memory WRITES two-hop conclusions. For entries
    A r1 B in the memory (facts and kept inferences), the read for (A, r1) returns a distribution over answer names (pointer table, route A);
    each top name B - or, if B is not a written subject, the nearest written subject by the trunk's own name code (route C) - is asked with
    each wording r2 the memory holds about it; the best answer C gives the conclusion 'A r2 C' (typed by the second hop's relation; score =
    p(B) x p(C)). Pairs already written, or stated in the memory either way, are skipped; the top inf_kmc_compose_n are written to the
    inference ledger like the fact-table code's writes - judged by later reading, kept by the keep rule, taught (consolidated) only if kept."""
    import platypus.inference.premises as pm
    from platypus.inference.premises import is_rti
    W = pm._PM.setdefault('rti', {}); LAB = pm._PM.get('LAB') or set()
    te = lambda A, r: f"It is on record that {A} {r} ".encode('latin-1', 'replace')
    rmode = str(getattr(cfg, 'inf_kmc_compose_rule', 'any'))                 # 17 Nov (kcp on the GPU: copying r2 wrote 'A r2 C' for any r1, r2 - wrong in
    par9 = {}                                                                  #   general): 'rules' = only relation pairs the relational module verified
    for a9, b9 in (model.__dict__.get('_rm_merged') or ()): par9[str(a9).strip()] = str(b9).strip()   #   (r1 o r2 -> r3), 'same' = r o r -> r,
    def canon(r):                                                              #   'same+rules' = both; paraphrases merged by the module count as one
        r = str(r).strip(); seen9 = set()
        while r in par9 and r not in seen9: seen9.add(r); r = par9[r]
        return r
    RM = {}
    if 'rules' in rmode:
        for r1_, r2_, r3_ in list(rm_rules_all(model)) + list(model.__dict__.get('_rm_rules_real') or []): RM[(canon(r1_), canon(r2_))] = r3_
    def rule3(r1, r2):
        if rmode == 'any': return r2
        c1, c2 = canon(r1), canon(r2)
        if (c1, c2) in RM: return RM[(c1, c2)]
        return str(r1).strip() if ('same' in rmode and c1 == c2) else None
    try:                                                                       # RULE-WORLD TRUTH for composed writes about its names (the distant labels
        from platypus.inference.probes import inf_rule_world, _RW_REL           #   cannot judge them): grand = parent o parent, skip = mgr o mgr
        RW9 = inf_rule_world(cfg); ph9 = {k: v.split('{a} ')[1].split(' {b}')[0] for k, v in _RW_REL.items()}
        tmap9 = {ph9['grand']: RW9.get('parent', {}), ph9['skip']: RW9.get('mgr', {})}; rwn9 = set(RW9.get('parent', {})) | set(RW9.get('mgr', {})) | set(RW9.get('parent', {}).values()) | set(RW9.get('mgr', {}).values())
    except Exception:
        tmap9 = {}; rwn9 = set()
    def rwtruth(A, r3, C):                                                     # True / False for rule-world names, None otherwise
        if A not in rwn9: return None
        m = tmap9.get(canon(r3)) or tmap9.get(str(r3).strip())
        if m is None: return False
        return m.get(m.get(A)) == C
    by_d = {}
    for e in fs: by_d.setdefault(int(S_slot(e['d'])), []).append(e)
    PTR = {}
    for sl, L in by_d.items():
        for e, x in zip(L, _kma_ptr_reads(model, K, [te(e['A'], e['r']) for e in L], sl)):
            if x is None: continue
            for s_, w_ in zip(*x): d_ = PTR.setdefault(s_, {}); d_[e['ans']] = d_.get(e['ans'], 0.0) + w_
    subj = {}
    for e in fs: subj.setdefault(e['A'], []).append(e)
    sl_of = {e['A']: int(S_slot(e['d'])) for e in fs}
    if not PTR or len(subj) < 5:
        print(f"  [COMPOSED WRITES | visit {vis + 1}] too few entries", flush=True); return
    SN = sorted(subj); SC = F.normalize(_kma_tcode(model, K, SN), dim=-1)
    def dist(prompts, sl):
        res = []
        for x in _kma_ptr_reads(model, K, prompts, sl):
            d_ = {}
            if x is not None:
                for s_, w_ in zip(*x):
                    for n, v in PTR.get(s_, {}).items(): d_[n] = d_.get(n, 0.0) + w_ * v
            z = sum(d_.values()); res.append({n: v / z for n, v in d_.items()} if z > 0 else {})
        return res
    stated = {frozenset((e['A'], e['ans'])) for e in fs}; done = {frozenset(k) for k in W}
    rs = np.random.RandomState(int(cfg.seed) + 7171 + vis); E1 = list(fs)
    if len(E1) > int(getattr(cfg, 'inf_kmc_compose_src', 3000)): E1 = [E1[i] for i in rs.choice(len(E1), int(getattr(cfg, 'inf_kmc_compose_src', 3000)), replace=False)]
    h1 = {}                                                                   # hop 1, by slot
    for sl in sorted({int(S_slot(e['d'])) for e in E1}):
        L = [e for e in E1 if int(S_slot(e['d'])) == sl]
        for e, d1 in zip(L, dist([te(e['A'], e['r']) for e in L], sl)): h1[id(e)] = d1
    q2 = {}; nfb = 0                                                          # hop 2 prompts: (B as asked, r2) -> its slot
    for e in E1:
        for b in sorted(h1[id(e)], key=h1[id(e)].get, reverse=True)[:3]:
            q = b
            if q not in subj:
                if rmode != 'any': continue                                    # rule-based composing: exact chains only (no stand-in subject)
                v = F.normalize(_kma_tcode(model, K, [b]), dim=-1)[0]; q = SN[int((SC @ v).argmax())]; nfb += 1
            for r2 in list(dict.fromkeys(x['r'] for x in subj[q]))[:4]: q2[(q, r2)] = sl_of[q]
    a2 = {}
    for sl in sorted(set(q2.values())):
        ks = [k for k, v in q2.items() if v == sl]
        for k, d2 in zip(ks, dist([te(*k) for k in ks], sl)): a2[k] = d2
    cand = {}; nrej = 0
    for e in E1:
        d1 = h1[id(e)]
        for b in sorted(d1, key=d1.get, reverse=True)[:3]:
            if b not in subj and rmode != 'any': continue
            q = b if b in subj else SN[int((SC @ F.normalize(_kma_tcode(model, K, [b]), dim=-1)[0]).argmax())]
            for r2 in list(dict.fromkeys(x['r'] for x in subj[q]))[:4]:
                d2 = a2.get((q, r2)) or {}
                if not d2: continue
                r3 = rule3(e['r'], r2)
                if r3 is None: nrej += 1; continue
                c = max(d2, key=d2.get); sc = d1[b] * d2[c]; A = e['A']
                if c in (A, b, q) or frozenset((A, c)) in stated or frozenset((A, c)) in done: continue
                if sc > cand.get((A, c), (0,))[0]: cand[(A, c)] = (sc, r3, b, e)
    top = sorted(cand.items(), key=lambda x: -x[1][0])[:int(getattr(cfg, 'inf_kmc_compose_n', 100))]; ndv = int(pm._PM.get('ndv_now', 0)); ys = []
    yr = []
    for i, ((A, c), (sc, r2, b, e)) in enumerate(top):
        k = tuple(sorted((A, c))); t9 = rwtruth(A, r2, c); y = bool(t9) if t9 is not None else frozenset((A, c)) in LAB; ys.append(y)
        if t9 is not None: yr.append(bool(t9))
        W[k] = dict(vis=vis, d=int(e['d']), truth=bool(y), bridges=1, rank=i, novel=True, code=float(sc), ndv=ndv, prem=[b], rule='compose', score=float(sc),
                    state='inferred', th=A, tw=r2, tt=c, comp=True)
    print(f"  [COMPOSED WRITES | visit {vis + 1}] the memory's key reads over {len(E1)} entries ({sum(1 for x in E1 if is_rti(x))} inferences) -> {len(cand)} two-hop "
          f"conclusions never stated ({nfb} hop-2 names by the trunk's code; relation pairs: {rmode}, {len(RM)} verified rules, {nrej} chains with no rule skipped); "
          f"WROTE the top {len(top)}: right {np.mean(ys) if ys else float('nan'):.3f} (rule-world names by the rule world's truth: {np.mean(yr) if yr else float('nan'):.3f} of "
          f"{len(yr)}; others by distant labels, which undercount) - judged, kept and taught like any inference || "
          + " | ".join(f"{A} {r2} {c} via {b} ({'right' if (rwtruth(A, r2, c) if rwtruth(A, r2, c) is not None else frozenset((A, c)) in LAB) else 'wrong'})"
          for (A, c), (sc, r2, b, e) in top[:5]), flush=True)


@_diag_readout('kma_probe_twohop')
def kma_probe_twohop(model, cfg, K, S_slot, fs, vis):
    """17 Nov READOUT (inf_kmc_probe2; a PREDICTION-TIME option, nothing trained): the standard TWO-HOP PROBE QUESTIONS ('So A is connected
    to' C, the same chains as the inference eval, C among 20 probe names, chance 0.05) answered by the key-returning memory: hop 1 reads
    (A, r1) -> a distribution over answer names (pointer table); hop 2 reads (B, r2) for each of the top 5 names B; the candidates are ranked
    by sum over B of p(B) p(C | B). Chains with both facts in visited domains; coverage = both facts are entries in the memory."""
    from platypus.inference.probes import inf_probes
    te = lambda A, r: f"It is on record that {A} {r} ".encode('latin-1', 'replace')
    by_d = {}
    for e in fs: by_d.setdefault(int(S_slot(e['d'])), []).append(e)
    PTR = {}
    for sl, L in by_d.items():
        for e, x in zip(L, _kma_ptr_reads(model, K, [te(e['A'], e['r']) for e in L], sl)):
            if x is None: continue
            for s_, w_ in zip(*x): d_ = PTR.setdefault(s_, {}); d_[e['ans']] = d_.get(e['ans'], 0.0) + w_
    def dist(prompts, sl):
        res = []
        for x in _kma_ptr_reads(model, K, prompts, sl):
            d_ = {}
            if x is not None:
                for s_, w_ in zip(*x):
                    for n, v in PTR.get(s_, {}).items(): d_[n] = d_.get(n, 0.0) + w_ * v
            z = sum(d_.values()); res.append({n: v / z for n, v in d_.items()} if z > 0 else {})
        return res
    seen = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys())
    ch = [c for c in inf_probes(cfg) if len(c['names']) >= 3 and all(int(d) in seen for d in c['doms'][:2])]
    if not ch or not PTR:
        print(f"  [TWO-HOP PROBES THROUGH THE MEMORY | visit {vis + 1}] nothing to ask ({len(ch)} chains, {len(PTR)} pointer slots)", flush=True); return
    alln = [n for c in inf_probes(cfg) for n in c['names']]; have = {(e['A'], str(e['r']).strip(), e['ans']) for e in fs}
    rs = np.random.RandomState(77); KR = 5; h1 = {}
    for sl in sorted({int(S_slot(c['doms'][0])) for c in ch}):
        L = [c for c in ch if int(S_slot(c['doms'][0])) == sl]
        for c, d1 in zip(L, dist([te(c['names'][0], c['rels'][0]) for c in L], sl)): h1[id(c)] = d1
    q2 = {}
    for c in ch:
        for b in sorted(h1[id(c)], key=h1[id(c)].get, reverse=True)[:KR]: q2[(b, c['rels'][1], int(S_slot(c['doms'][1])))] = None
    for sl in sorted({k[2] for k in q2}):
        ks = [k for k in q2 if k[2] == sl]
        for k, d2 in zip(ks, dist([te(k[0], k[1]) for k in ks], sl)): q2[k] = d2
    ok, ok1, cov, okc = [], [], [], []
    for c in ch:
        A, B, C = c['names'][:3]; d1 = h1[id(c)]
        oth = [x for x in rs.choice(alln, min(len(alln), 60), replace=False) if x not in (A, B, C)][:19]; cs = [C] + oth
        sc = np.zeros(len(cs))
        for b in sorted(d1, key=d1.get, reverse=True)[:KR]:
            d2 = q2.get((b, c['rels'][1], int(S_slot(c['doms'][1])))) or {}
            sc += d1[b] * np.array([d2.get(x, 0.0) for x in cs])
        r_ = bool(sc.max() > 0 and int(np.argmax(sc)) == 0); ok.append(r_)
        ok1.append(bool(d1) and max(d1, key=d1.get) == B)
        cv = (A, str(c['rels'][0]).strip(), B) in have and (B, str(c['rels'][1]).strip(), C) in have; cov.append(cv)
        if cv: okc.append(r_)
    print(f"  [TWO-HOP PROBES THROUGH THE MEMORY | visit {vis + 1}] PREDICTION-TIME (nothing trained): {len(ch)} two-hop probe chains in visited domains, "
          f"C among 20 probe names (chance 0.05) || C ranked first {np.mean(ok):.2f} | first hop right (B the top name) {np.mean(ok1):.2f} | both facts in the memory "
          f"{np.mean(cov):.2f}; C first on those {np.mean(okc) if okc else float('nan'):.2f} (n {len(okc)}) | compare 'inference eval' two-hop FROM THE WEIGHTS", flush=True)


def rm_rules_all(model):
    """2 Dec kra69: the relational module's rules + the rules ADOPTED from route J's latent program search (inf_kmc_rulej_adopt; a composite
    relation r3 = r1 o r2 found on its recorded examples, kept while it holds); the module's rule wins for the same r3"""
    out, seen = [], set()
    for t in (model.__dict__.get('_rm_rules') or []): out.append(tuple(t[:3])); seen.add(str(t[2]).strip())
    for r3, v in (model.__dict__.get('_rj_rules') or {}).items():
        if r3 not in seen: out.append((v[0], v[1], r3))
    return out


def kma_rule_compose(model, cfg, K, S_slot, fs, vis):
    """18 Nov READOUT, ROUTE A (inf_kmc_rulecomp; PREDICTION-TIME, nothing trained): COMPOSITION INSIDE THE MODEL through the key-returning
    memory - a question with a composite relation ('A is a grandchild of') is answered by TWO READS of the memory: the relational module's
    verified rule r3 = r1 o r2 gives the two relations; read 1 (A, r1) returns a distribution over names B; read 2 (B, r2) for the top 5 B
    returns C; C is ranked among the rule world's names. On the rule world's composites NEVER planted - and separately on the PURE families
    (inf_rule_world_pure: no composite planted in the family) where the trunk's own forward pass got 0 of 81 on the GPU (cg27a_kcr3). With no
    learned rule yet, the true rule (ORACLE) is used and labelled as such."""
    from platypus.inference.probes import inf_rule_world, _RW_REL
    W = inf_rule_world(cfg)
    if not W.get('held'): return
    ph = {k: v.split('{a} ')[1].split(' {b}')[0] for k, v in _RW_REL.items()}
    rules = {str(t[2]).strip(): (str(t[0]).strip(), str(t[1]).strip()) for t in rm_rules_all(model)}
    src = ('LEARNED rules' + (' (incl. latent search)' if model.__dict__.get('_rj_rules') else '')) if rules else 'ORACLE rules (none learned yet)'
    if not rules: rules = {ph['grand']: (ph['parent'], ph['parent']), ph['skip']: (ph['mgr'], ph['mgr'])}
    te = lambda A, r: f"It is on record that {A} {r} ".encode('latin-1', 'replace')
    by_d = {}; seen = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys()); fs = [e for e in fs if 'chain' not in e]; fs0 = list(fs)   # 19 Nov: chain-form written composites are not recorded facts
    model.__dict__['_rec_fs'] = list(fs0)                                    # 27 Nov kra62d: the facts the READER recorded, for the JEPA memory's inf_jmem_src
    if int(getattr(cfg, 'inf_kmc_rulecomp', 0)) >= 2:                         # mode 2: the pointer table also covers every rule-world PREMISE the model has READ
        fs += [{'d': d_, 'A': a_, 'r': ph[k_], 'ans': b_} for (d_, s_, k_, a_, b_) in W['planted'] if int(d_) in seen and k_ in ('parent', 'mgr')]   # (the memory is written on every byte of read text; only the decoding table is extended)
    for e in fs: by_d.setdefault(int(S_slot(e['d'])), []).append(e)
    PTR = {}
    for sl, L in by_d.items():
        for e, x in zip(L, _kma_ptr_reads(model, K, [te(e['A'], e['r']) for e in L], sl)):
            if x is None: continue
            for s_, w_ in zip(*x): d_ = PTR.setdefault(s_, {}); d_[e['ans']] = d_.get(e['ans'], 0.0) + w_
    def dist(prompts, sl, P_=None):
        P_ = PTR if P_ is None else P_; res = []
        for x in _kma_ptr_reads(model, K, prompts, sl):
            d_ = {}
            if x is not None:
                for s_, w_ in zip(*x):
                    for n, v in P_.get(s_, {}).items(): d_[n] = d_.get(n, 0.0) + w_ * v
            z = sum(d_.values()); res.append({n: v / z for n, v in d_.items()} if z > 0 else {})
        return res
    pure = W.get('pure') or set()
    have = {(e['A'], str(e['r']).strip(), e['ans']) for e in fs}; par = {**W.get('parent', {}), **W.get('mgr', {})}
    tg = [(d, l, r3, C) for (d, sent, k, l, C) in W['held'] if int(d) in seen and ph.get(k) in rules for r3 in [ph.get(k)]]
    if not tg or not PTR:
        print(f"  [ROUTE A: COMPOSITION THROUGH THE MEMORY | visit {vis + 1}] nothing to ask ({len(tg)} composites, {len(PTR)} pointer slots)", flush=True); return
    names = sorted(set(par) | set(par.values())); KR = int(getattr(cfg, 'inf_kmc_rulecomp_k', 5)); out = {'all': [], 'pure': [], 'cov': [], 'covpure': []}; first = []; dg = {'hop2': [], 'top1': [], 'conf': []}
    for sl in sorted({int(S_slot(d)) for d, _, _, _ in tg}):
        L = [t for t in tg if int(S_slot(t[0])) == sl]
        d1s = dist([te(l, rules[r3][0]) for d, l, r3, C in L], sl); q2 = {}
        for (d, l, r3, C), d1 in zip(L, d1s):
            for b in sorted(d1, key=d1.get, reverse=True)[:KR]: q2[(b, rules[r3][1])] = None
        ks = list(q2)
        for k, d2 in zip(ks, dist([te(b, r) for b, r in ks], sl)): q2[k] = d2
        tb = list({(par.get(l), rules[r3][1]) for d, l, r3, C in L if par.get(l)})       # DIAGNOSTIC: the second hop alone, from the TRUE B
        tbd = dict(zip(tb, dist([te(b_, r_) for b_, r_ in tb], sl)))
        for (d, l, r3, C), d1 in zip(L, d1s):
            d2t = tbd.get((par.get(l), rules[r3][1])) or {}; h2 = bool(d2t) and max(d2t, key=d2t.get) == C; dg['hop2'].append(h2)
            b1 = max(d1, key=d1.get) if d1 else None; d21 = q2.get((b1, rules[r3][1])) or {}
            dg['top1'].append(bool(d21) and max(d21, key=d21.get) == C); dg.setdefault(('dom', int(d)), []).append(h2)
            sc = {}
            for b in sorted(d1, key=d1.get, reverse=True)[:KR]:
                for n, v in (q2.get((b, rules[r3][1])) or {}).items(): sc[n] = sc.get(n, 0.0) + d1[b] * v
            ok = bool(sc) and max(sc, key=sc.get) == C; dg['conf'].append((max(sc.values()) if sc else 0.0, ok)); first.append(bool(d1) and max(d1, key=d1.get) == par.get(l))
            cov = (l, rules[r3][0], par.get(l)) in have and (par.get(l), rules[r3][1], C) in have
            out['all'].append(ok); dg.setdefault(('f1', first[-1]), []).append(ok); dg.setdefault(('d', int(d)), []).append(ok)
            if l in pure: out['pure'].append(ok)
            if cov: out['cov'].append(ok)
            if cov and l in pure: out['covpure'].append(ok)
    m = lambda v: f"{np.mean(v):.2f} (n {len(v)})" if v else "n/a"
    print(f"  [ROUTE A: COMPOSITION THROUGH THE MEMORY | visit {vis + 1}] PREDICTION-TIME, {src}, pointer table over {'every premise read' if int(getattr(cfg, 'inf_kmc_rulecomp', 0)) >= 2 else 'pool facts'}: composites NEVER planted, asked with the composite "
          f"relation, answered by two memory reads (C first among {len(names)} rule-world names, chance {1 / max(1, len(names)):.3f}) || ALL {m(out['all'])} | "
          f"PURE FAMILIES {m(out['pure'])} | first hop right {np.mean(first) if first else float('nan'):.2f} || both premises in the memory: ALL {m(out['cov'])}, "
          f"PURE {m(out['covpure'])} | compare the trunk alone on pure-family held-back composites (RELATIONAL MODULE WRITES, PURE FAMILIES)", flush=True)
    if int(getattr(cfg, 'inf_kmc_rulecomp_write', 0)) and not int(getattr(cfg, 'inf_kmc_rulecomp_dwrite', 0)) and not int(getattr(cfg, 'inf_kmc_rulej_write', 0)) and (src.startswith('LEARNED') or int(getattr(cfg, 'inf_kmc_rulecomp_oracle_write', 0))):
        # 18 Nov ROUTE A WRITES (MODEL CHANGE, inf_kmc_rulecomp_write): the model's own composition through two memory reads becomes what the relational
        # module writes into the question pool (instead of its symbolic chaining over stored facts). LABEL-FREE: the subjects are those with a recorded
        # r1 fact and no recorded r3 fact; the pointer table maps slots to names through the POOL'S facts only (what the reader recorded).
        PW = {}; bw = {}
        for e in fs0: bw.setdefault(int(S_slot(e['d'])), []).append(e)
        for sl, L in bw.items():
            for e, x in zip(L, _kma_ptr_reads(model, K, [te(e['A'], e['r']) for e in L], sl)):
                if x is None: continue
                for s_, w_ in zip(*x): d_ = PW.setdefault(s_, {}); d_[e['ans']] = d_.get(e['ans'], 0.0) + w_
        if int(getattr(cfg, 'inf_kmc_rulecomp_norm', 0)):                      # 18 Nov: the SLOT-NORMALISED table (crowded slots count less; local kraw visit 2:
            nW = max(2, len({n for dd in PW.values() for n in dd}))           #   first hop 0.97 vs 0.86 raw, composite 0.95 vs 0.80)
            PW = {s_: {n: v / sum(dd.values()) * np.log(1.0 + nW / len(dd)) for n, v in dd.items()} for s_, dd in PW.items()}
        hasr = {(e['A'], str(e['r']).strip()) for e in fs0}; subj = {}
        for e in fs0:
            for r3, (r1, r2) in rules.items():
                if str(e['r']).strip() == r1 and (e['A'], r3) not in hasr: subj[(e['A'], r3)] = int(S_slot(e['d']))
        thr = float(getattr(cfg, 'inf_kmc_rulecomp_wthr', 0.5)); RW = model.__dict__.setdefault('_ra_written', {}); nw = 0; ok_ = []; ngt = 0; WS = K.get('subj', set()); GV = []
        gA9, gB9, gd9 = int(getattr(cfg, 'inf_kmc_rulecomp_gA', 1)), int(getattr(cfg, 'inf_kmc_rulecomp_gB', 1)), float(getattr(cfg, 'inf_kmc_rulecomp_gd1', 0.5))
        gate9 = lambda A_, B_, p_: (A_ in WS or not gA9) and (B_ in WS or not gB9) and p_ >= gd9   # the write gate (parts switchable)
        for sl in sorted(set(subj.values())):
            Q = [(A, r3) for (A, r3), s2 in subj.items() if s2 == sl]
            d1s = dist([te(A, rules[r3][0]) for A, r3 in Q], sl, PW)
            for (A, r3), d1 in zip(Q, d1s):
                if not d1: continue
                sc = {}
                for b in sorted(d1, key=d1.get, reverse=True)[:KR]:
                    for n, v in (dist([te(b, rules[r3][1])], sl, PW)[0]).items(): sc[n] = sc.get(n, 0.0) + d1[b] * v
                if not sc: continue
                C = max(sc, key=sc.get); B1 = max(d1, key=d1.get)
                try:                                                           # 18 Nov READOUT, GATE VARIANTS (nothing changed by it): every candidate
                    m9 = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}.get(r3)   #   with its truth and which gates it passes
                    s2 = sorted(sc.values(), reverse=True); mg = s2[0] - (s2[1] if len(s2) > 1 else 0.0)
                    GV.append((C == m9.get(m9.get(A)) if m9 is not None and A in m9 else None, sc[C], mg, A in WS, B1 in WS, d1[B1], C in WS, C == A or C == B1))
                except Exception: pass
                if sc[C] < thr or C == A or C == B1: continue
                if int(getattr(cfg, 'inf_kmc_rulecomp_wgate', 0)) and not gate9(A, B1, d1[B1]): ngt += 1; continue
                if (r3, A, C) not in RW: RW[(r3, A, C)] = vis; nw += 1
                model.__dict__.setdefault('_ra_bridge', {})[(r3, A, C)] = B1   # 19 Nov: the bridge, for chain-form teaching
                m_ = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}.get(r3)   # FIX (18 Nov, labelled): a subject with NO true composite (a middle
                if m_ is not None and A in m_: ok_.append(C == m_.get(m_.get(A)))               #   name whose parent is a root) counts as WRONG, as in the relational module's line
        if int(getattr(cfg, 'inf_kmc_rulecomp_reverify', 0)) and RW:           # 18 Nov MODEL CHANGE (combined with the gate, by the user's decision): RE-VERIFY every
            WRm = model.__dict__.get('_rm_written', {}); rt_ = []; kp_ = []        #   earlier route A write at each sleep with today's memory - retracted (no longer taught)
            subj_of = {e['A']: int(S_slot(e['d'])) for e in fs0}                   #   unless the gated two reads still give the same answer
            for (r3, A, C) in list(RW):
                sl = subj_of.get(A)
                if sl is None or r3 not in rules: continue
                d1 = dist([te(A, rules[r3][0])], sl, PW)[0]; ok9 = False
                if d1:
                    B1 = max(d1, key=d1.get)
                    if gate9(A, B1, d1[B1]) and B1 != C:
                        d2 = dist([te(B1, rules[r3][1])], sl, PW)[0]; ok9 = bool(d2) and max(d2, key=d2.get) == C and d1[B1] * d2[C] >= thr
                m9 = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}.get(r3); tr9 = (C == m9.get(m9.get(A))) if m9 is not None and A in m9 else None
                if ok9: kp_.append(tr9); continue
                RW.pop((r3, A, C), None); WRm.pop((r3, A, C), None); rt_.append(tr9)
            pr = lambda L: f"{np.mean([x for x in L if x is not None]) if any(x is not None for x in L) else float('nan'):.2f}"
            print(f"  [ROUTE A RE-VERIFY | visit {vis + 1}] MODEL CHANGE: earlier route A writes checked with today's gated two reads: KEPT {len(kp_)} (right {pr(kp_)}) | "
                  f"RETRACTED {len(rt_)} (right {pr(rt_)}; no longer taught) | {len(RW)} written composites remain", flush=True)
        try:
            V = [g for g in GV if g[0] is not None and not g[7]]
            def pv(nm, f):
                L = [g[0] for g in V if f(g)]; return f"{nm} {np.mean(L) if L else float('nan'):.2f} ({len(L)})"
            print(f"  [ROUTE A, GATE VARIANTS | visit {vis + 1}] READOUT: every route A candidate this sleep (truth known, n {len(V)}), precision (n passing) under each gate || "
                  + " | ".join([pv('no gate', lambda g: True), pv('score >= 0.5', lambda g: g[1] >= 0.5), pv('score >= 0.8', lambda g: g[1] >= 0.8),
                                pv('subject written', lambda g: g[3]), pv('first-read name written', lambda g: g[4]), pv('both written', lambda g: g[3] and g[4]),
                                pv('both + first read >= 0.5 + score >= 0.5 (kra3)', lambda g: g[3] and g[4] and g[5] >= 0.5 and g[1] >= 0.5),
                                pv('kra3 + margin >= 0.3', lambda g: g[3] and g[4] and g[5] >= 0.5 and g[1] >= 0.5 and g[2] >= 0.3),
                                pv('answer NOT a written subject', lambda g: not g[6]), pv('kra3 + answer not a written subject', lambda g: g[3] and g[4] and g[5] >= 0.5 and g[1] >= 0.5 and not g[6])]), flush=True)
        except Exception as e9: print(f"  [ROUTE A, GATE VARIANTS | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:100]})", flush=True)
        print(f"  [ROUTE A WRITES | visit {vis + 1}] MODEL CHANGE, {src}, {'slot-normalised' if int(getattr(cfg, 'inf_kmc_rulecomp_norm', 0)) else 'raw'} pool table: {len(subj)} subjects with an r1 fact and no r3 fact; {nw} new composites written for the relational module's "
              f"write path (composite score >= {thr}; {len(RW)} so far; {ngt} refused by the gate: both subjects written in the memory and the first read's top name >= 0.5) | precision against the rule world's truth {np.mean(ok_) if ok_ else float('nan'):.2f} (n {len(ok_)})", flush=True)
    PN = {s_: {n: v / sum(dd.values()) * np.log(1.0 + len(names) / len(dd)) for n, v in dd.items()} for s_, dd in PTR.items()}   # DIAGNOSTIC: each slot's
    fn, cn = [], []                                                            #   names normalised and weighted by how few names share it (crowded slots count less)
    for sl in sorted({int(S_slot(d)) for d, _, _, _ in tg}):
        L = [t for t in tg if int(S_slot(t[0])) == sl]; d1s = dist([te(l, rules[r3][0]) for d, l, r3, C in L], sl, PN)
        bq = list({(max(d1, key=d1.get), rules[r3][1]) for (d, l, r3, C), d1 in zip(L, d1s) if d1}); bd = dict(zip(bq, dist([te(b_, r_) for b_, r_ in bq], sl, PN)))
        for (d, l, r3, C), d1 in zip(L, d1s):
            b1 = max(d1, key=d1.get) if d1 else None; fn.append(b1 is not None and b1 == par.get(l)); d2 = bd.get((b1, rules[r3][1])) or {}
            cn.append(bool(d2) and max(d2, key=d2.get) == C)
    sz = [len(dd) for dd in PTR.values()]
    print(f"  [ROUTE A, CROWDED SLOTS | visit {vis + 1}] names per pointer slot: median {np.median(sz):.0f}, 90th percentile {np.percentile(sz, 90):.0f}, max {max(sz)} | "
          f"SLOT-NORMALISED table: first hop {np.mean(fn):.2f} (raw {np.mean(first):.2f}) | composite, top B only {np.mean(cn):.2f} (raw {np.mean(dg['top1']):.2f})", flush=True)
    if int(getattr(cfg, 'inf_kmc_rulecomp_clarify', 0)):                      # 18 Nov READOUT, WHAT ROUTE A USES (the correction, tested): if route A is an address lookup over
        try:                                                                   #   recorded facts, (1) a table whose answers are SHUFFLED among the facts collapses it, (2) a plain
            rs8 = np.random.RandomState(7); ans8 = [e['ans'] for e in fs]; perm = rs8.permutation(len(ans8))   # dictionary over the same facts (no model at all) matches it
            PS = {}
            idx8 = {id(e): k for k, e in enumerate(fs)}
            for sl, L in by_d.items():
                for e, x in zip(L, _kma_ptr_reads(model, K, [te(e['A'], e['r']) for e in L], sl)):
                    if x is None: continue
                    a8 = ans8[perm[idx8[id(e)]]]
                    for s_, w_ in zip(*x): d_ = PS.setdefault(s_, {}); d_[a8] = d_.get(a8, 0.0) + w_
            DCT = {(e['A'], str(e['r']).strip()): e['ans'] for e in fs}; sh, dc = [], []
            for sl in sorted({int(S_slot(d)) for d, _, _, _ in tg}):
                L = [t for t in tg if int(S_slot(t[0])) == sl]; d1s = dist([te(l, rules[r3][0]) for d, l, r3, C in L], sl, PS)
                for (d, l, r3, C), d1 in zip(L, d1s):
                    b1 = max(d1, key=d1.get) if d1 else None; d2 = dist([te(b1, rules[r3][1])], sl, PS)[0] if b1 else {}
                    sh.append(bool(d2) and max(d2, key=d2.get) == C)
                    dc.append(DCT.get((DCT.get((l, rules[r3][0])), rules[r3][1])) == C)
            print(f"  [ROUTE A, WHAT IT USES | visit {vis + 1}] the same composites (n {len(tg)}): route A, top B only {np.mean(dg['top1']):.2f} | the SAME reads with the table's answers SHUFFLED among "
                  f"the facts {np.mean(sh):.2f} | a PLAIN DICTIONARY over the same recorded facts, no model at all {np.mean(dc):.2f} || route A never reads the memory's learned values: "
                  f"its answers come from the table", flush=True)
        except Exception as e9: print(f"  [ROUTE A, WHAT IT USES | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:100]})", flush=True)
    if int(getattr(cfg, 'inf_kmc_rulecomp_decode', 0)):                       # 18 Nov READOUT, ROUTE D (the honest in-model test): the TRUNK ITSELF answers the composite
        try:                                                                   #   question in two DECODING steps via the learned rule - it decodes B for 'A r1', then C for
            from platypus.inference.distill import _dw_greedy                 #   'B r2' (store and memory off; no pointer table, no recorded facts used at question time)
            rs9 = np.random.RandomState(vis); T9 = [tg[k] for k in rs9.permutation(len(tg))[:int(getattr(cfg, 'inf_kmc_rulecomp_decode', 0))]]
            o9 = {'b': [], 'c': [], 'direct': [], 'pure': [], 'pdirect': []}
            for (d, l, r3, C) in T9:
                sl = int(S_slot(d)); r1, r2 = rules[r3]
                b_ = _dw_greedy(model, te(l, r1), sl, 20); c_ = _dw_greedy(model, te(b_, r2), sl, 20) if b_ else ''
                dr = _dw_greedy(model, te(l, r3), sl, 20)
                o9['b'].append(b_ == par.get(l)); o9['c'].append(c_ == C); o9['direct'].append(dr == C)
                if l in pure: o9['pure'].append(c_ == C); o9['pdirect'].append(dr == C)
            try:
              from platypus.inference.closed_form import _ws_batch, _ws_run
              def decm(pb, sl, n=20):                                            # ROUTE E: greedy decoding WITH the integrated memory's learned values (kmi_logits)
                  o = b''
                  for _ in range(n):
                      Xg, _ = _ws_batch(model, [pb + o + b' ']); zg = _ws_run(model, Xg, sl).float(); zg = kmi_logits(model, K, [pb + o], Xg, zg, sl)
                      q = len(pb) + len(o) - 1
                      if q >= zg.shape[1]: break
                      c = int(zg[0, q].argmax())
                      if c in (46, 10): break
                      o += bytes([c])
                  return o.decode('latin-1', 'replace').strip()
              oE = {'b': [], 'c': [], 'direct': [], 'pure': []}
              for (d, l, r3, C) in T9[:int(getattr(cfg, 'inf_kmc_rulecomp_decode_e', 30))]:
                  sl = int(S_slot(d)); r1, r2 = rules[r3]; b_ = decm(te(l, r1), sl); c_ = decm(te(b_, r2), sl) if b_ else ''
                  oE['b'].append(b_ == par.get(l)); oE['c'].append(c_ == C); oE['direct'].append(decm(te(l, r3), sl) == C)
                  if l in pure: oE['pure'].append(c_ == C)
              print(f"  [ROUTE E: TWO STEPS WITH THE MEMORY'S LEARNED VALUES | visit {vis + 1}] trunk + integrated memory logits (no table): first step B right {m(oE['b'])} | "
                    f"TWO-STEP C right {m(oE['c'])} vs direct {m(oE['direct'])} | pure families two-step {m(oE['pure'])}", flush=True)
            except Exception as e8: print(f"  [ROUTE E | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:100]})", flush=True)
            try:                                                               # 18 Nov ROUTE D VARIANTS (the premise bottleneck): the READING wording ('A is a child of ',
                rd = lambda A_, r_: f"{A_} {r_} ".encode('latin-1', 'replace')   #   as the premise was read) instead of the test wording; and the composites whose
                tset = {(e['A'], str(e['r']).strip()) for e in fs0 if e.get('key', ('',))[0] == 'fact'}   #   two premises are TAUGHT pool facts
                oV = {'b': [], 'c': [], 'pure': [], 'bt': [], 'ct': [], 'nt': 0}
                for (d, l, r3, C) in T9:
                    sl = int(S_slot(d)); r1, r2 = rules[r3]; b_ = _dw_greedy(model, rd(l, r1), sl, 20); c_ = _dw_greedy(model, rd(b_, r2), sl, 20) if b_ else ''
                    oV['b'].append(b_ == par.get(l)); oV['c'].append(c_ == C)
                    if l in pure: oV['pure'].append(c_ == C)
                for (d, l, r3, C) in tg:
                    r1, r2 = rules[r3]
                    if (l, r1) in tset and (par.get(l), r2) in tset and len(oV['bt']) < 40:
                        sl = int(S_slot(d)); b_ = _dw_greedy(model, te(l, r1), sl, 20); c_ = _dw_greedy(model, te(b_, r2), sl, 20) if b_ else ''
                        oV['bt'].append(b_ == par.get(l)); oV['ct'].append(c_ == C)
                print(f"  [ROUTE D, PREMISES | visit {vis + 1}] store and memory off || READING wording ('A is a child of '): first step B {m(oV['b'])}, two-step C {m(oV['c'])}, "
                      f"pure families {m(oV['pure'])} || both premises TAUGHT pool facts (test wording): first step B {m(oV['bt'])}, two-step C {m(oV['ct'])}", flush=True)
            except Exception as e7: print(f"  [ROUTE D, PREMISES | visit {vis + 1}] unavailable ({type(e7).__name__}: {str(e7)[:100]})", flush=True)
            print(f"  [ROUTE D: THE TRUNK DECODES TWO STEPS | visit {vis + 1}] {src}; store and memory OFF, nothing looked up: composites never planted (n {len(T9)}): "
                  f"first step B right {m(o9['b'])} | TWO-STEP C right {m(o9['c'])} vs the composite asked DIRECTLY {m(o9['direct'])} || PURE FAMILIES: two-step {m(o9['pure'])} vs direct {m(o9['pdirect'])}", flush=True)
            if int(getattr(cfg, 'inf_kmc_rulecomp_dwrite', 0)) and (src.startswith('LEARNED') or int(getattr(cfg, 'inf_kmc_rulecomp_oracle_write', 0))):
                # 18 Nov MODEL CHANGE (kra4, combined by the user's decision): ROUTE D WRITES - the trunk's own two-step decoding via the learned rule is what
                # the relational module writes into the question pool. LABEL-FREE subjects (a recorded r1 fact, no recorded r3 fact); GATE: B and C must be
                # names the system has recorded (a subject or answer of a pool fact), all three different, and B decoded the same in a second wording.
                known = {e['A'] for e in fs0} | {e['ans'] for e in fs0}; hasr = {(e['A'], str(e['r']).strip()) for e in fs0}; sj = {}
                for e in fs0:
                    for r3, (r1, r2) in rules.items():
                        if str(e['r']).strip() == r1 and (e['A'], r3) not in hasr: sj[(e['A'], r3)] = int(S_slot(e['d']))
                RW = model.__dict__.setdefault('_ra_written', {}); nw = 0; ok_ = []; why = {'B unknown': 0, 'B unstable': 0, 'C unknown': 0, 'same name': 0}
                for (A, r3), sl in list(sj.items())[:int(getattr(cfg, 'inf_kmc_rulecomp_dwrite_n', 150))]:
                    r1, r2 = rules[r3]; b_ = _dw_greedy(model, te(A, r1), sl, 20)
                    if b_ not in known: why['B unknown'] += 1; continue
                    if _dw_greedy(model, f"{A} {r1} ".encode('latin-1', 'replace'), sl, 20) != b_: why['B unstable'] += 1; continue
                    if int(getattr(cfg, 'inf_kmc_rulecomp_dgate', 0)) and (b_, r2) not in hasr: why['B has no recorded r2 fact'] = why.get('B has no recorded r2 fact', 0) + 1; continue
                    c_ = _dw_greedy(model, te(b_, r2), sl, 20)
                    if c_ not in known: why['C unknown'] += 1; continue
                    if len({A, b_, c_}) < 3: why['same name'] += 1; continue
                    if (r3, A, c_) not in RW: RW[(r3, A, c_)] = vis; nw += 1
                    model.__dict__.setdefault('_ra_bridge', {})[(r3, A, c_)] = b_
                    m_ = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}.get(r3)
                    if m_ is not None and A in m_: ok_.append(c_ == m_.get(m_.get(A)))
                print(f"  [ROUTE D WRITES | visit {vis + 1}] MODEL CHANGE, {src}: {len(sj)} subjects with an r1 fact and no r3 fact (up to {int(getattr(cfg, 'inf_kmc_rulecomp_dwrite_n', 150))} asked); "
                      f"{nw} new composites written ({len(RW)} so far) | refused: " + ", ".join(f"{k} {v}" for k, v in why.items())
                      + f" | precision against the rule world's truth {np.mean(ok_) if ok_ else float('nan'):.2f} (n {len(ok_)}; a subject with no composite counts as wrong)", flush=True)
        except Exception as e9: print(f"  [ROUTE D: THE TRUNK DECODES TWO STEPS | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:100]})", flush=True)
    if int(getattr(cfg, 'inf_kmc_rulej', 0)):                                  # 18 Nov ROUTE J, THE JEPA-STYLE RELATIONAL MEMORY: one linear operator per relation on the trunk's
        try:                                                                   #   name codes, fitted (closed form, ridge) on the facts the READER RECORDED (the pool); the
            old9 = K.get('tcode'); K['tcode'] = {}                             #   composite = the learned rule's two operators applied in LATENT space (the bridge B is never
            try:                                                               #   decoded), decoded as the nearest code among ALL recorded names (no fact table at question time)
                rel9 = {}
                if int(getattr(cfg, 'inf_kmc_rulej_recent', 0)):               # 19 Nov kra9: BELIEF REVISION BY RECENCY - each (subject, relation) keeps only the answer read in
                    vo9 = {int(k): i for i, k in enumerate((model.__dict__.get('_t2s') or {}).keys())}   #   the most recently visited domain (visit order of the slots)
                    lt9 = {}
                    for e in fs0:
                        k9 = (e['A'], str(e['r']).strip()); o9 = vo9.get(int(e['d']), -1)
                        if k9 not in lt9 or o9 > lt9[k9][0]: lt9[k9] = (o9, e)
                    fsJ = [v[1] for v in lt9.values()]
                else: fsJ = fs0
                for e in fsJ: rel9.setdefault(str(e['r']).strip(), []).append((e['A'], e['ans']))
                tuJ = [(d, l, r3, C) for (d, sent, k, l, C) in W['held'] if int(d) not in seen and ph.get(k) in rules for r3 in [ph.get(k)]][:200]
                NM = sorted({e['A'] for e in fs0} | {e['ans'] for e in fs0} | {l for _, l, _, _ in tg} | {l for _, l, _, _ in tuJ})
                Z = _kma_tcode(model, K, NM).float(); Z = Z - Z.mean(0); Z = Z / (Z.norm(dim=-1, keepdim=True) + 1e-8); NI = {n: k for k, n in enumerate(NM)}
                ZA9 = float(getattr(cfg, 'inf_kmc_rulej_zema', 0.0))           # 24 Nov kra51 ANCHORED CODES: each name's code smoothed with its code from earlier sleeps
                if ZA9 > 0:                                                    #   (kra47-49: route J destabilises when the fifth domain arrives - the trunk's codes drift)
                    ZE9 = model.__dict__.setdefault('_rj_zema', {})
                    if int(getattr(cfg, 'inf_kmc_rulej_zema_align', 0)):      # 25 Dec kra175 RE-ALIGNED ANCHORS: last sleep's codes live in the OLD trunk's space;
                        try:                                                   #   smoothing them into today's codes mixes two spaces (route J chaining 0.99 -> 0.84 at
                            sh9 = [n9 for n9 in NI if n9 in ZE9 and ZE9[n9].shape == Z[NI[n9]].shape]   #   visit 3, GPU kra171c / kra173). A ridge map old -> today,
                            if len(sh9) >= 2 * Z.shape[1] // 8:                #   fitted on the names in both (as the memory keys' re-alignment; offline
                                with torch.no_grad():                          #   cca/gist_suite T2: drifted 0.87, re-aligned 0.97), moves the old codes first
                                    Xo = torch.stack([ZE9[n9].to(Z.device) for n9 in sh9]).float(); Yn = Z[[NI[n9] for n9 in sh9]]
                                    c0 = float(F.cosine_similarity(Xo, Yn, dim=-1).mean())
                                    Wz = torch.linalg.solve(Xo.t() @ Xo + 1.0 * torch.eye(Xo.shape[1], device=Z.device), Xo.t() @ Yn)
                                    Xa = F.normalize(Xo @ Wz, dim=-1); c1 = float(F.cosine_similarity(Xa, Yn, dim=-1).mean())
                                    for n9, xa in zip(sh9, Xa): ZE9[n9] = xa.detach().clone()
                                print(f"  [ROUTE J ANCHORS RE-ALIGNED | visit {vis + 1}] (kra175) {len(sh9)} names in both sleeps: old code vs today's cosine {c0:.2f} -> {c1:.2f} after the ridge map", flush=True)
                        except Exception as e9: print(f"  [ROUTE J ANCHORS RE-ALIGNED | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:120]})", flush=True)
                    with torch.no_grad():
                        for n9, i9 in NI.items():
                            if n9 in ZE9 and ZE9[n9].shape == Z[i9].shape: Z[i9] = F.normalize(ZA9 * ZE9[n9].to(Z.device) + (1 - ZA9) * Z[i9], dim=0)
                            ZE9[n9] = Z[i9].detach().clone()
                dec = {e['A'] for e in fs0} | {e['ans'] for e in fs0}; DI = torch.tensor([NI[n] for n in sorted(dec)], device=Z.device); DN = sorted(dec)
                lam = float(getattr(cfg, 'inf_kmc_rulej_lam', 0.1)); D9 = Z.shape[1]; Id = torch.eye(D9, device=Z.device)
                def fit(pairs, shuffle=False):
                    X = Z[[NI[a] for a, b in pairs]]; Y = Z[[NI[b] for a, b in pairs]]
                    if shuffle: Y = Y[torch.randperm(len(Y), generator=torch.Generator().manual_seed(5)).to(Y.device)]
                    return torch.linalg.solve(X.t() @ X + lam * Id, X.t() @ Y)
                HJ = int(getattr(cfg, 'inf_kmc_rulej_mlp', 0)); SNAP = int(getattr(cfg, 'inf_kmc_rulej_snap', 0)); DP = {n: k for k, n in enumerate(DN)}
                if HJ:                                                         # 19 Nov kra7: a JEPA-style PREDICTOR per relation (MLP, InfoNCE over the recorded names' codes,
                    Zd = Z.detach()                                            #   temperature 0.05) - the linear operator holds about D facts; the synthetic world showed the
                    OBJ = str(getattr(cfg, 'inf_kmc_rulej_obj', 'nce'))       # 23 Nov kra44: 'cos' = NON-CONTRASTIVE predictor (1 - cosine to the answer's code, no
                    def fit(pairs, shuffle=False, seed=11, obj=None, bel=(), neg=(), nul=()):    #   negatives; the trunk's codes are fixed, so nothing can collapse); 'nce' = InfoNCE (default)
                        g9 = torch.Generator().manual_seed(seed)               #   MLP holds 2,200 (first hop 1.00) and its top-1 minus top-2 margin rejects unrecorded subjects
                        TAU9 = float(getattr(cfg, 'inf_belief_tau', 0.3)); NG9 = float(getattr(cfg, 'inf_belief_neg', 0.6))   # 8 Dec kra89 BELIEF TRACES: bel = written
                        bA = torch.tensor([NI[a] for a, b in bel], device=Z.device, dtype=torch.long); bC = torch.tensor([DP[b] for a, b in bel], device=Z.device, dtype=torch.long)   #   composites
                        nA = torch.tensor([NI[a] for a, b in neg], device=Z.device, dtype=torch.long); nC = torch.tensor([DP[b] for a, b in neg], device=Z.device, dtype=torch.long)   #   (hinge to TAU9), neg = retracted (pushed above NG9)
                        uA = torch.tensor([NI[a] for a in nul], device=Z.device, dtype=torch.long)
                        with torch.random.fork_rng(devices=[]):                # a fixed init without touching the run's own random stream
                            torch.manual_seed(seed); net = torch.nn.Sequential(torch.nn.Linear(D9, HJ), torch.nn.GELU(), torch.nn.Linear(HJ, HJ), torch.nn.GELU(), torch.nn.Linear(HJ, D9)).to(Z.device)
                        A_ = torch.tensor([NI[a] for a, b in pairs], device=Z.device); yb = torch.tensor([DP[b] for a, b in pairs], device=Z.device)
                        if shuffle: yb = yb[torch.randperm(len(yb), generator=g9).to(yb.device)]
                        o9 = torch.optim.Adam(net.parameters(), lr=1e-3)
                        with torch.enable_grad():
                            for _ in range(int(getattr(cfg, 'inf_kmc_rulej_mlp_steps', 1500))):
                                k9 = torch.randint(0, len(A_), (min(256, len(A_)),), generator=g9).to(Z.device)
                                if (obj or OBJ) == 'cos': l9 = (1 - (F.normalize(net(Zd[A_[k9]]), dim=-1) * Zd[DI][yb[k9]]).sum(-1)).mean()
                                else: l9 = F.cross_entropy(F.normalize(net(Zd[A_[k9]]), dim=-1) @ Zd[DI].t() / 0.05, yb[k9])
                                if len(bA):                                    # a belief: its energy pulled down to TAU9, never below (a read fact's energy is about 0)
                                    kb = torch.randint(0, len(bA), (min(128, len(bA)),), generator=g9).to(Z.device)
                                    l9 = l9 + F.relu((1 - (F.normalize(net(Zd[bA[kb]]), dim=-1) * Zd[DI][bC[kb]]).sum(-1)) - TAU9).mean()
                                if len(nA):                                    # a retracted write: its energy pushed above NG9
                                    kn = torch.randint(0, len(nA), (min(128, len(nA)),), generator=g9).to(Z.device)
                                    l9 = l9 + 0.5 * F.relu(NG9 - (1 - (F.normalize(net(Zd[nA[kn]]), dim=-1) * Zd[DI][nC[kn]]).sum(-1))).mean()
                                if len(nul):                                   # 8 Dec kra89e: a subject the system holds NOTHING for under this relation (no record,
                                    ku = torch.randint(0, len(uA), (min(128, len(uA)),), generator=g9).to(Z.device)   #   no belief): its BEST energy over every
                                    l9 = l9 + 0.5 * F.relu(NG9 - (1 - (F.normalize(net(Zd[uA[ku]]), dim=-1) @ Zd[DI].t()).max(-1).values)).mean()   #   name pushed above NG9
                                o9.zero_grad(); l9.backward(); o9.step()
                        net.eval(); return net
                    app = lambda O_, v: O_(v)
                else: app = lambda O_, v: v @ O_
                OP = {r: fit(p) for r, p in rel9.items() if len(p) >= 5}; ON = {r: fit(p, True) for r, p in rel9.items() if len(p) >= 5}
                if HJ and int(getattr(cfg, 'inf_belief_traces', 0)):           # 8 Dec kra89 MODEL CHANGE, BELIEF TRACES (offline litests/belief_life.py, 10 sleeps: beliefs kept
                    try:                                                       #   0.67-0.70 vs 0.37-0.48 unconsolidated, FALSE MEMORY 0.00 vs 0.79-0.89 consolidated as facts):
                        RW8 = model.__dict__.get('_ra_written') or {}; RT8 = model.__dict__.get('_rj_retr') or {}   #   the composite relation's own operator is refitted on what was
                        rec8 = {(e['A'], str(e['r']).strip()) for e in fsJ}; BT8 = {}   #   READ plus every write in the ledger as a BELIEF (hinge to tau) and every retracted write
                        for r3 in rules:                                       #   as a negative; the written composites themselves are never recorded facts
                            rd8 = list(rel9.get(r3, []))
                            if int(getattr(cfg, 'inf_belief_read_ex', 0)):     # 8 Dec kra89c: the composites READ in the text of visited domains are what was read when
                                kq8 = [k for k, v in ph.items() if v == r3]; hv8 = {a for a, b in rd8}   #   the reader recorded none under r3 (kra89b local: no operator, so
                                rd8 += [(a_, b_) for (d_, s_, k_, a_, b_) in W['planted'] if k_ in kq8 and int(d_) in seen and a_ in NI and b_ in DP and a_ not in hv8]   #   no beliefs)
                                rec8 |= {(a, r3) for a, b in rd8}
                            if r3 not in OP and len(rd8) < 5: continue
                            bl = [(A, C) for (r, A, C) in RW8 if r == r3 and A in NI and C in DP and (A, r3) not in rec8]
                            ng = [(A, C) for (r, A, C) in RT8 if r == r3 and A in NI and C in DP and (r, A, C) not in RW8 and (A, r3) not in rec8]
                            nu8 = []
                            if int(getattr(cfg, 'inf_belief_null_neg', 0)):    # 8 Dec kra89e: the subjects held NOTHING for under r3 as negatives (label-free: only the
                                tst8 = {l for _, l, _, _ in tg} | {l for _, l, _, _ in tuJ}   #   system's own record and ledger decide it); the evaluation's subjects
                                hb8 = {A for A, C in bl} | {A for A, C in ng}  #   are left out, so the answer path measures generalisation to unknowns
                                nu8 = [a for a in sorted(NI) if (a, r3) not in rec8 and a not in hb8 and a not in tst8][:600]
                            if bl or ng: OP[r3] = fit(rd8, bel=bl, neg=ng, nul=nu8); BT8[r3] = (len(bl), len(ng), len(rd8), len(nu8))
                        model.__dict__['_bt_n'] = BT8
                        print(f"  [BELIEF TRACES | visit {vis + 1}] MODEL CHANGE: the composite relations' own operators refitted on what was READ (energy to 0) plus the write ledger as "
                              f"BELIEFS (energy pulled down only to {float(getattr(cfg, 'inf_belief_tau', 0.3))}) and retracted writes as NEGATIVES (pushed above {float(getattr(cfg, 'inf_belief_neg', 0.6))}) || "
                              + (" | ".join(f"'{r}': {n[0]} beliefs, {n[1]} negatives, {n[2]} read" + (f", {n[3]} subjects held nothing for (pushed above {float(getattr(cfg, 'inf_belief_neg', 0.6))})" if n[3] else '') for r, n in BT8.items()) or "no beliefs yet"), flush=True)
                    except Exception as e8: print(f"  [BELIEF TRACES | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:120]})", flush=True)
                H1R = int(getattr(cfg, 'inf_kmc_rulej_hop1_rec', 0)); REC9 = {(e['A'], str(e['r']).strip()): e['ans'] for e in fsJ}   # 25 Nov kra61
                def ovr_block(r3, A, bridge, C):                               # kra57-58 EDIT OVERRIDE / ABSTENTION; kra61: an abstaining subject (override None) may take route J's
                    ov = (model.__dict__.get('_jw_override') or {}).get((r3, A), C)   #   composite when its bridge is the edited premise the JEPA memory READ (the reader's record
                    if ov == C: return False                                   #   now agrees with the edit)
                    if ov is None and H1R:
                        rd9 = (model.__dict__.get('_jm_read') or {}).get(('parent' if r3 == ph['grand'] else 'mgr', A))
                        return not (rd9 is not None and rd9 == bridge)
                    return True
                def comp(A, r3, O):
                    if r3 not in rules: return None                            # 2 Dec kra69: learned-only rules may lack a composite (readouts ask ph['grand'] directly)
                    r1, r2 = rules[r3]
                    if r1 not in O or r2 not in O: return None
                    with torch.no_grad():
                        if H1R and REC9.get((A, r1)) in NI:                    # 25 Nov kra61 FIRST HOP FROM THE RECORD: where the reader recorded (A, r1) (the most recent reading,
                            b1 = REC9[(A, r1)]; v1 = Z[NI[b1]]; m1 = float('inf')   #   inf_kmc_rulej_recent), the bridge is that record, not the operator's guess (kra58-59 GPU: the
                        else:                                                  #   reader recorded the new premise 0.40-0.50 after an edit, route J's composite NEW 0.00)
                            v1 = app(O[r1], Z[NI[A]]); s1 = (F.normalize(v1, dim=-1) @ Z[DI].t()).sort(descending=True); b1 = DN[int(s1.indices[0])]; m1 = float(s1.values[0] - s1.values[1])
                        v2 = app(O[r2], Z[NI[b1]] if (SNAP or (H1R and m1 == float('inf'))) else v1); s2 = (F.normalize(v2, dim=-1) @ Z[DI].t()).sort(descending=True)
                    m2 = float(s2.values[0] - s2.values[1])
                    return b1, DN[int(s2.indices[0])], (min(m1, m2) if HJ else m2)
                if HJ:                                                         # 19 Nov DIAGNOSTICS for the MLP predictor: memorisation of the recorded facts it was fitted on,
                    try:                                                       #   the targets' first hops split by whether that fact was RECORDED, and the linear operator
                        with torch.no_grad():                                  #   on the same targets (kra6's route J) for a same-run comparison
                            mem9 = [DN[int((F.normalize(OP[r](Z[NI[a]]), dim=-1) @ Z[DI].t()).argmax())] == b for r, p in rel9.items() if r in OP for a, b in p[:200]]
                            hasr0 = {(e['A'], str(e['r']).strip()) for e in fs0}
                            def lfit(pairs):
                                X = Z[[NI[a] for a, b in pairs]]; Y = Z[[NI[b] for a, b in pairs]]; return torch.linalg.solve(X.t() @ X + lam * Id, X.t() @ Y)
                            OL = {r: lfit(p) for r, p in rel9.items() if len(p) >= 5}; dgJ = {'rec': [], 'unrec': [], 'lin_b': [], 'lin_c': [], 'lin_rec': []}
                            for (d, l, r3, C) in tg:
                                r1, r2 = rules[r3]
                                if r1 not in OP or r2 not in OP: continue
                                b1 = DN[int((F.normalize(OP[r1](Z[NI[l]]), dim=-1) @ Z[DI].t()).argmax())]; rc_ = (l, r1) in hasr0
                                dgJ['rec' if rc_ else 'unrec'].append(b1 == par.get(l))
                                v1 = Z[NI[l]] @ OL[r1]; bl = DN[int((F.normalize(v1, dim=-1) @ Z[DI].t()).argmax())]; dgJ['lin_b'].append(bl == par.get(l))
                                if rc_: dgJ['lin_rec'].append(bl == par.get(l))
                                dgJ['lin_c'].append(DN[int((F.normalize(v1 @ OL[r2], dim=-1) @ Z[DI].t()).argmax())] == C)
                        print(f"  [ROUTE J, MLP DIAGNOSTICS | visit {vis + 1}] recorded facts memorised {m(mem9)} || targets' first hop B: fact RECORDED {m(dgJ['rec'])}, "
                              f"NOT recorded {m(dgJ['unrec'])} || LINEAR operator, same targets: first hop {m(dgJ['lin_b'])} (recorded {m(dgJ['lin_rec'])}), composite {m(dgJ['lin_c'])}", flush=True)
                    except Exception as e8: print(f"  [ROUTE J, MLP DIAGNOSTICS | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:100]})", flush=True)
                oJ = {'b': [], 'c': [], 'pure': [], 'null': [], 'mr': [], 'mw': []}
                for (d, l, r3, C) in tg:
                    x = comp(l, r3, OP)
                    if x is None: continue
                    oJ['b'].append(x[0] == par.get(l)); oJ['c'].append(x[1] == C); (oJ['mr'] if x[1] == C else oJ['mw']).append(x[2])
                    if l in pure: oJ['pure'].append(x[1] == C)
                    y = comp(l, r3, ON); oJ['null'].append(y is not None and y[1] == C)
                mu = []                                                        # never-read subjects (families the model never read): their margins
                for (d, l, r3, C) in tuJ:
                    x = comp(l, r3, OP); mu.append(x[2] if x else 0.0)
                auc = np.mean([[float(a_ > b_) + 0.5 * (a_ == b_) for b_ in mu] for a_ in oJ['mr']]) if oJ['mr'] and mu else float('nan')
                thr9 = float(getattr(cfg, 'inf_kmc_rulej_thr', 0.05))
                if thr9 < 0:                                                   # 19 Nov: AUTO threshold, label-free - the 5th percentile of the single-hop margins of the
                    sm = []                                                    #   RECORDED facts themselves (keeps 95% of what was recorded, as in the synthetic test)
                    with torch.no_grad():
                        for r, p in rel9.items():
                            if r not in OP: continue
                            na = collections.Counter(a for a, b in p)              # subjects with ONE recorded answer only: one-to-many relations tie at the top
                            for a, b in [x for x in p if na[x[0]] == 1][:200]:
                                s9 = F.normalize(app(OP[r], Z[NI[a]]), dim=-1) @ Z[DI].t(); sv = s9.topk(2)
                                if DN[int(sv.indices[0])] == b: sm.append(float(sv.values[0] - sv.values[1]))   # only facts it reproduces: the recorded answer is known, no label needed
                    thr9 = float(np.quantile(sm, 0.05)) if sm else 0.05
                cov = np.mean([m_ >= thr9 for m_ in oJ['mr'] + oJ['mw']]) if oJ['mr'] or oJ['mw'] else float('nan')
                pg = np.mean([1.0] * sum(m_ >= thr9 for m_ in oJ['mr']) + [0.0] * sum(m_ >= thr9 for m_ in oJ['mw'])) if any(m_ >= thr9 for m_ in oJ['mr'] + oJ['mw']) else float('nan')
                print(f"  [ROUTE J: JEPA-STYLE RELATIONAL MEMORY | visit {vis + 1}] {src}; one operator per relation on the trunk's name codes, fitted on {len(fs0)} RECORDED facts "
                      f"({len(OP)} relations); composites never planted, the bridge kept LATENT, C the nearest of {len(DN)} recorded names (chance {1 / max(1, len(DN)):.3f}) || "
                      f"first hop B {m(oJ['b'])} | COMPOSITE C {m(oJ['c'])} | PURE FAMILIES {m(oJ['pure'])} | NULL (operators fitted on shuffled facts) {m(oJ['null'])} || "
                      f"margin gate >= {thr9}: answers {cov:.2f}, right when answering {pg:.2f} | NEVER-READ families: margin >= gate {np.mean([x >= thr9 for x in mu]) if mu else float('nan'):.2f} (n {len(mu)}), "
                      f"AUC right-vs-never-read {auc:.2f} | predictor {'MLP ' + str(HJ) if HJ else 'linear'}{', B snapped' if SNAP else ''}, gate {thr9:.3f}", flush=True)
                if int(getattr(cfg, 'inf_kmc_rulej_resid', 0)):                 # 24 Dec kra166b RESIDUAL ROUTE J (readout only; agreed 22 Dec after Res-JEPA, arXiv 2612.30832):
                    try:                                                       #   each relation written as A + f_r(A) (predict the CHANGE, keep the code) beside the
                        class _Res(torch.nn.Module):                           #   direct A -> f_r(A); an INVERSE head recovers the relation from the change; both on the
                            def __init__(s9, net): super().__init__(); s9.net = net   #   same facts, composites, pure families, shuffled null, never-read gate; and how each
                            def forward(s9, v): return v + s9.net(v)           #   holds as the name codes DRIFT (last sleep's operators on this sleep's codes)
                        def fit_res(pairs, shuffle=False, seed=11):
                            g9 = torch.Generator().manual_seed(seed); Zd8 = Z.detach()
                            if not HJ:
                                X = Zd8[[NI[a] for a, b in pairs]]; Y = Zd8[[NI[b] for a, b in pairs]]
                                if shuffle: Y = Y[torch.randperm(len(Y), generator=torch.Generator().manual_seed(5)).to(Y.device)]
                                return Id + torch.linalg.solve(X.t() @ X + lam * Id, X.t() @ (Y - X))   # ridge on the change: shrinks to the identity, not to zero
                            with torch.random.fork_rng(devices=[]):
                                torch.manual_seed(seed); net = torch.nn.Sequential(torch.nn.Linear(D9, HJ), torch.nn.GELU(), torch.nn.Linear(HJ, HJ), torch.nn.GELU(), torch.nn.Linear(HJ, D9)).to(Z.device)
                                torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias)   # starts as the identity: no change predicted
                            mod = _Res(net); A_ = torch.tensor([NI[a] for a, b in pairs], device=Z.device); yb = torch.tensor([DP[b] for a, b in pairs], device=Z.device)
                            if shuffle: yb = yb[torch.randperm(len(yb), generator=g9).to(yb.device)]
                            o9 = torch.optim.Adam(mod.parameters(), lr=1e-3)
                            with torch.enable_grad():
                                for _ in range(int(getattr(cfg, 'inf_kmc_rulej_mlp_steps', 1500))):
                                    k9 = torch.randint(0, len(A_), (min(256, len(A_)),), generator=g9).to(Z.device)
                                    if OBJ == 'cos': l9 = (1 - (F.normalize(mod(Zd8[A_[k9]]), dim=-1) * Zd8[DI][yb[k9]]).sum(-1)).mean()
                                    else: l9 = F.cross_entropy(F.normalize(mod(Zd8[A_[k9]]), dim=-1) @ Zd8[DI].t() / 0.05, yb[k9])
                                    o9.zero_grad(); l9.backward(); o9.step()
                            mod.eval(); return mod
                        OPr = {r: fit_res(p) for r, p in rel9.items() if len(p) >= 5}; ONr = {r: fit_res(p, True) for r, p in rel9.items() if len(p) >= 5}
                        oR = {'b': [], 'c': [], 'pure': [], 'null': [], 'mr': [], 'mw': []}
                        for (d, l, r3, C) in tg:
                            x = comp(l, r3, OPr)
                            if x is None: continue
                            oR['b'].append(x[0] == par.get(l)); oR['c'].append(x[1] == C); (oR['mr'] if x[1] == C else oR['mw']).append(x[2])
                            if l in pure: oR['pure'].append(x[1] == C)
                            y = comp(l, r3, ONr); oR['null'].append(y is not None and y[1] == C)
                        muR = [(comp(l, r3, OPr) or (0, 0, 0.0))[2] for (d, l, r3, C) in tuJ]
                        aucR = np.mean([[float(a_ > b_) + 0.5 * (a_ == b_) for b_ in muR] for a_ in oR['mr']]) if oR['mr'] and muR else float('nan')
                        RL = sorted(OPr); inv = ''                              # INVERSE head: the relation from the change (code of B - code of A), held-out fifth
                        if len(RL) >= 2:
                            pr8 = [(a, b, RL.index(r)) for r in RL for a, b in rel9[r] if a in NI and b in NI]
                            g8 = torch.Generator().manual_seed(17); pm8 = torch.randperm(len(pr8), generator=g8).tolist(); nte = max(1, len(pr8) // 5)
                            te8 = [pr8[i] for i in pm8[:nte]]; tr8 = [pr8[i] for i in pm8[nte:]]
                            dX = lambda L: torch.stack([Z[NI[b]] - Z[NI[a]] for a, b, y in L]).detach(); dY = lambda L: torch.tensor([y for a, b, y in L], device=Z.device)
                            hd8 = torch.nn.Linear(D9, len(RL)).to(Z.device); oh8 = torch.optim.Adam(hd8.parameters(), lr=1e-2)
                            with torch.enable_grad():
                                for _ in range(300): l8 = F.cross_entropy(hd8(dX(tr8)), dY(tr8)); oh8.zero_grad(); l8.backward(); oh8.step()
                            with torch.no_grad():
                                ac8 = float((hd8(dX(te8)).argmax(-1) == dY(te8)).float().mean())
                                ap8 = float(np.mean([int(int(hd8((F.normalize(OPr[RL[y]](Z[NI[a]]), dim=-1) if HJ else F.normalize(Z[NI[a]] @ OPr[RL[y]], dim=-1)) - Z[NI[a]]).argmax()) == y) for a, b, y in te8]))
                            inv = f" | INVERSE head (the relation from the change, held-out fifth n {len(te8)}): observed change {ac8:.2f}, PREDICTED change {ap8:.2f} (chance {1 / len(RL):.2f})"
                        dr = ''                                                # DRIFT: last sleep's operators on this sleep's codes
                        PV = model.__dict__.get('_rj_prev')
                        if PV:
                            oD = {'d': [], 'r': []}
                            for (d, l, r3, C) in tg:
                                xd = comp(l, r3, PV['OP']); xr = comp(l, r3, PV['OPr'])
                                if xd is not None: oD['d'].append(xd[0] == par.get(l))
                                if xr is not None: oD['r'].append(xr[0] == par.get(l))
                            dr = f" || DRIFT (last sleep's operators on this sleep's codes): first hop B direct {m(oD['d'])}, residual {m(oD['r'])}"
                        model.__dict__['_rj_prev'] = {'OP': OP, 'OPr': OPr}
                        print(f"  [ROUTE J, RESIDUAL | visit {vis + 1}] (kra166b readout) A + f_r(A) vs direct A -> f_r(A), same facts: first hop B {m(oR['b'])} (direct {m(oJ['b'])}) | "
                              f"COMPOSITE C {m(oR['c'])} (direct {m(oJ['c'])}) | PURE FAMILIES {m(oR['pure'])} (direct {m(oJ['pure'])}) | NULL {m(oR['null'])} (direct {m(oJ['null'])}) | "
                              f"AUC right-vs-never-read {aucR:.2f} (direct {auc:.2f}){inv}{dr}", flush=True)
                    except Exception as e8: print(f"  [ROUTE J, RESIDUAL | visit {vis + 1}] failed: {type(e8).__name__}: {str(e8)[:200]}", flush=True)
                if int(getattr(cfg, 'inf_kmc_rulej_excite', 0)):               # 24 Dec kra169 WORLD-MODEL READOUT: CONSEQUENCES OF COUNTERFACTUAL EDITS (readout only; offline
                    try:                                                       #   cca/excite_world: continuation 0.35 vs excitation 1.00 on synthetic codes). Chains from the
                        Zd7 = Z.detach(); g7 = torch.Generator().manual_seed(int(cfg.seed) + 7101); CH7 = []; RB7 = {}   #   RECORDED facts: A -r1-> B -r2-> C (a rule r3 = r2 o r1).
                        for ri7, (r3, (r1, r2)) in enumerate(sorted(rules.items())):   #   An EDIT sets r1(A) := B' (B' any recorded name with an r2 fact); its CONSEQUENCE is
                            if r1 not in rel9 or r2 not in rel9: continue      #   C' = r2(B'). A consequence model W(code A, code of B, rule) -> code of C (MLP, InfoNCE over
                            R2 = {}                                            #   the recorded names, tau 0.05) trained on CONTINUATION (only chains as read) or EXCITATION
                            for a, b in rel9[r2]:                              #   (half the training rows random counterfactual edits), tested on held-out subjects (a fifth)
                                if a in NI and b in DP: R2.setdefault(a, b)    #   with random edits, and on their unedited chains. Reference: route J's own operators
                            bs7 = [b for b in R2 if b in NI]                   #   applied to the edited bridge (r2's operator on B').
                            if len(bs7) < 5: continue
                            RB7[ri7] = (r2, bs7, R2)
                            CH7 += [(ri7, a, b, R2[b]) for a, b in rel9[r1] if a in NI and b in R2 and b in NI]
                        subj7 = sorted({a for ri, a, b, c in CH7}); pm7 = torch.randperm(len(subj7), generator=g7).tolist(); teS7 = {subj7[i] for i in pm7[:max(1, len(subj7) // 5)]}
                        tr7 = [x for x in CH7 if x[1] not in teS7]; te7 = [x for x in CH7 if x[1] in teS7]
                        if len(tr7) < 20 or len(te7) < 5 or not RB7: raise ValueError(f'too few chains ({len(tr7)} train, {len(te7)} test, {len(RB7)} rules)')
                        NR7 = max(RB7) + 1; DIz = Zd7[DI]
                        def inp7(ri, a, b): return torch.cat([Zd7[NI[a]], Zd7[NI[b]], F.one_hot(torch.tensor(ri), NR7).float().to(Z.device)])
                        def edit7(ri, b):                                      # a random counterfactual bridge for rule ri, not the one read
                            r2, bs, R2 = RB7[ri]
                            for _ in range(8):
                                b2 = bs[int(torch.randint(0, len(bs), (1,), generator=g7))]
                                if b2 != b: return b2
                            return None
                        def fit7(exc):
                            with torch.random.fork_rng(devices=[]):
                                torch.manual_seed(int(cfg.seed) + 7103); net = torch.nn.Sequential(torch.nn.Linear(2 * D9 + NR7, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, D9)).to(Z.device)
                            o7 = torch.optim.Adam(net.parameters(), lr=1e-3); g8 = torch.Generator().manual_seed(int(cfg.seed) + 7105)
                            with torch.enable_grad():
                                for _ in range(int(getattr(cfg, 'inf_kmc_rulej_excite_steps', 1500))):
                                    ix = torch.randint(0, len(tr7), (min(256, len(tr7)),), generator=g8).tolist(); Ri7 = []; Ai7 = []; Bi7 = []; Y7 = []
                                    for i in ix:
                                        ri, a, b, c = tr7[i]
                                        if exc and float(torch.rand(1, generator=g8)) < 0.5:
                                            b2 = edit7(ri, b)
                                            if b2 is not None: b, c = b2, RB7[ri][2][b2]
                                        Ri7.append(ri); Ai7.append(NI[a]); Bi7.append(NI[b]); Y7.append(DP[c])
                                    X7 = torch.cat([Zd7[Ai7], Zd7[Bi7], F.one_hot(torch.tensor(Ri7, device=Z.device), NR7).float()], -1)
                                    l7 = F.cross_entropy(F.normalize(net(X7), dim=-1) @ DIz.t() / 0.05, torch.tensor(Y7, device=Z.device))
                                    o7.zero_grad(); l7.backward(); o7.step()
                            net.eval(); return net
                        EDT7 = []
                        for ri, a, b, c in te7:
                            b2 = edit7(ri, b)
                            if b2 is not None: EDT7.append((ri, a, b, c, b2, RB7[ri][2][b2]))
                        def score7(f):                                         # f(ri, a, b) -> predicted name; (edits: new consequence right, still the OLD one, unedited right)
                            ne = [f(ri, a, b2) == c2 for ri, a, b, c, b2, c2 in EDT7 if c2 != c]; no = [f(ri, a, b2) == c for ri, a, b, c, b2, c2 in EDT7 if c2 != c]
                            un = [f(ri, a, b) == c for ri, a, b, c in te7]
                            return f"edits: NEW consequence {m(ne)}, still the OLD one {m(no)} | unedited {m(un)}"
                        def viaW(net): return lambda ri, a, b: DN[int((F.normalize(net(inp7(ri, a, b)[None]), dim=-1) @ DIz.t()).argmax())]
                        Wc7 = fit7(False); We7 = fit7(True)
                        with torch.no_grad():
                            sC = score7(viaW(Wc7)); sE = score7(viaW(We7))
                            def viaOP(ri, a, b):
                                r2 = RB7[ri][0]
                                if r2 not in OP: return None
                                return DN[int((F.normalize(app(OP[r2], Zd7[NI[b]]), dim=-1) @ DIz.t()).argmax())]
                            sO = score7(viaOP)
                        print(f"  [WORLD MODEL: CONSEQUENCES OF EDITS | visit {vis + 1}] (kra169 readout) {len(CH7)} recorded chains A-r1->B-r2->C over {len(RB7)} rules; held-out subjects "
                              f"{len(teS7)} ({len(te7)} chains, {len(EDT7)} random edits r1(A) := B'), C' the nearest of {len(DN)} recorded names (chance {1 / max(1, len(DN)):.3f}) || "
                              f"CONTINUATION (trained on chains as read): {sC} || EXCITATION (half the training rows counterfactual edits): {sE} || "
                              f"route J's r2 operator on the edited bridge (reference): {sO}", flush=True)
                    except Exception as e7: print(f"  [WORLD MODEL: CONSEQUENCES OF EDITS | visit {vis + 1}] failed: {type(e7).__name__}: {str(e7)[:200]}", flush=True)
                if int(getattr(cfg, 'inf_kmc_rulej_beam', 0)):                 # 24 Dec kra171 BRIDGE BEAM (readout only): the composite A -r1-> B -r2-> C summed over the
                    try:                                                       #   first hop's top-k bridges (softmax of the cosines / T over the recorded names), each
                        TB7 = float(getattr(cfg, 'inf_kmc_rulej_beam_t', 0.05))   #   through r2's operator - instead of one bridge (snapped) or the latent guess.
                        def compB(A, r3, O, k):                                #   A recorded first hop (the reader's record) stays certain.
                            if r3 not in rules: return None
                            r1, r2 = rules[r3]
                            if r1 not in O or r2 not in O: return None
                            with torch.no_grad():
                                if H1R and REC9.get((A, r1)) in NI: bs = [REC9[(A, r1)]]; ws = torch.ones(1, device=Z.device)
                                else:
                                    s1 = F.normalize(app(O[r1], Z[NI[A]]), dim=-1) @ Z[DI].t(); tk = s1.topk(min(k, s1.shape[0]))
                                    bs = [DN[int(i)] for i in tk.indices]; ws = torch.softmax(tk.values / TB7, 0)
                                pc = None
                                for b, w in zip(bs, ws):
                                    p2 = torch.softmax((F.normalize(app(O[r2], Z[NI[b]]), dim=-1) @ Z[DI].t()) / TB7, 0) * w
                                    pc = p2 if pc is None else pc + p2
                            return DN[int(pc.argmax())]
                        oB = {k: [] for k in (1, 3, 5, 10)}; oAs = []
                        for (d, l, r3, C) in tg:
                            x = comp(l, r3, OP)
                            if x is None: continue
                            oAs.append(x[1] == C)
                            for k in oB: oB[k].append(compB(l, r3, OP, k) == C)
                        print(f"  [ROUTE J, BRIDGE BEAM | visit {vis + 1}] (kra171 readout) composite C, same targets: AS RUN {m(oAs)} | ONE BRIDGE, snapped {m(oB[1])} | "
                              f"BEAM top 3 {m(oB[3])} | top 5 {m(oB[5])} | top 10 {m(oB[10])} (softmax T {TB7:g}; a recorded first hop stays certain)", flush=True)
                    except Exception as e7: print(f"  [ROUTE J, BRIDGE BEAM | visit {vis + 1}] failed: {type(e7).__name__}: {str(e7)[:200]}", flush=True)
                if int(getattr(cfg, 'inf_kmc_rulej_hop3', 0)):                 # 25 Dec kra173 READOUT: CHAINING BY RUNNING THE WORLD MODEL, THREE STEPS (offline
                    try:                                                       #   cca/gist_jepa2_test, fixed codes: iterated with a CLEAN-UP to the nearest known name
                        def it7(A, rr_, snap_):                                #   between steps 1.00 for two and three steps; without it 0.62 / 0.36): route J's
                            with torch.no_grad():                              #   operator for r1 applied three times from the subject's code, never trained as a
                                v = Z[NI[A]]                                   #   chain; the truth from the rule world (r1 of r1 of r1)
                                for r_ in rr_:
                                    v = app(OP[r_], v); s_ = F.normalize(v, dim=-1) @ Z[DI].t(); b_ = DN[int(s_.argmax())]
                                    if snap_: v = Z[NI[b_]]
                            return b_
                        h3 = {2: [], 3: [], '2u': [], '3u': []}
                        for (d, l, r3, C) in tg[:300]:
                            if r3 not in rules: continue
                            r1, r2 = rules[r3]
                            if r1 != r2 or r1 not in OP or l not in NI: continue
                            t2 = par.get(par.get(l)); t3 = par.get(t2) if t2 is not None else None
                            if t2 is None: continue
                            h3[2].append(it7(l, [r1, r1], 1) == t2); h3['2u'].append(it7(l, [r1, r1], 0) == t2)
                            if t3 is not None and t3 in DP: h3[3].append(it7(l, [r1, r1, r1], 1) == t3); h3['3u'].append(it7(l, [r1, r1, r1], 0) == t3)
                        mm7 = lambda v: f"{np.mean(v):.2f} (n {len(v)})" if v else 'n/a'
                        rc7 = ''                                               # 25 Dec kra175: CHAINS OF RECORDED FACTS over ANY relations (real-text relations
                        try:                                                   #   included; the rule world has only two generations): A -r1-> B -r2-> C (-r3-> D), every
                            M1 = {}                                            #   step a recorded fact, the chain itself never recorded; route J's operators iterated
                            for r_, p_ in rel9.items():                        #   with clean-up (offline cca/gist_suite T1: depth 2-4 1.00)
                                if r_ not in OP: continue
                                for a_, b_ in p_: M1.setdefault(a_, []).append((r_, b_))
                            g8 = torch.Generator().manual_seed(int(cfg.seed) + 175 + vis); ks8 = sorted(M1); c2 = []; c3 = []
                            for _ in range(4000):
                                if len(c3) >= 200 and len(c2) >= 200: break
                                a_ = ks8[int(torch.randint(0, len(ks8), (1,), generator=g8))]; r1_, b_ = M1[a_][int(torch.randint(0, len(M1[a_]), (1,), generator=g8))]
                                if b_ not in M1 or b_ == a_: continue
                                r2_, c_ = M1[b_][int(torch.randint(0, len(M1[b_]), (1,), generator=g8))]
                                if c_ in (a_, b_) or c_ not in DP or a_ not in NI: continue
                                if len(c2) < 200: c2.append((a_, [r1_, r2_], c_))
                                if c_ in M1 and len(c3) < 200:
                                    r3_, d_ = M1[c_][int(torch.randint(0, len(M1[c_]), (1,), generator=g8))]
                                    if d_ not in (a_, b_, c_) and d_ in DP: c3.append((a_, [r1_, r2_, r3_], d_))
                            rc7 = (f" || RECORDED-FACT CHAINS (any relations): two steps with clean-up {mm7([it7(a_, rr_, 1) == t_ for a_, rr_, t_ in c2])}, without "
                                   f"{mm7([it7(a_, rr_, 0) == t_ for a_, rr_, t_ in c2])} | THREE steps with clean-up {mm7([it7(a_, rr_, 1) == t_ for a_, rr_, t_ in c3])}, without "
                                   f"{mm7([it7(a_, rr_, 0) == t_ for a_, rr_, t_ in c3])}")
                        except Exception as e8: rc7 = f" || RECORDED-FACT CHAINS unavailable ({type(e8).__name__}: {str(e8)[:100]})"
                        st7 = ''                                               # 25 Dec kra175 STALENESS DETECTOR (readout): the gist's DIRECT composite vs the
                        try:                                                   #   ITERATED chain; where they disagree a recent change has not reached the gist
                            gp8 = model.__dict__.get('_gistP')                 #   (offline T3: disagree on edited facts 1.00, unedited 0.00) - which is right?
                            if gp8 is not None:
                                Zr8 = _gist_z(model, cfg, K, NM); agr = []; dis = []
                                for (d, l, r3, C) in tg[:300]:
                                    if r3 not in rules or r3 not in gp8['rels'] or l not in NI: continue
                                    r1, r2 = rules[r3]
                                    if r1 not in OP or r2 not in OP: continue
                                    ri8 = gp8['rels'].index(r3); U_ = gp8['U'][ri8].detach().to(Zr8.device).float(); V_ = gp8['V'][ri8].detach().to(Zr8.device).float()
                                    with torch.no_grad(): z_ = Zr8[NI[l]]; dA = DN[_gist_best(F.normalize(z_ + U_ @ (V_.t() @ z_), dim=-1) @ Zr8[DI].t(), DP, l)]
                                    iA = it7(l, [r1, r2], 1); (agr if dA == iA else dis).append((dA == C, iA == C))
                                st7 = (f" || STALENESS (gist DIRECT vs ITERATED, targets): agree {len(agr)} (right {np.mean([x[1] for x in agr]) if agr else float('nan'):.2f}) | DISAGREE {len(dis)}: "
                                       f"direct right {np.mean([x[0] for x in dis]) if dis else float('nan'):.2f}, iterated right {np.mean([x[1] for x in dis]) if dis else float('nan'):.2f}")
                            else: st7 = " || STALENESS: no gist predictor yet"
                        except Exception as e8: st7 = f" || STALENESS unavailable ({type(e8).__name__}: {str(e8)[:100]})"
                        ap7 = ''                                               # 25 Dec kra175 CHAINING ANSWER PATH (readout of the policy, not yet the live answer): answer
                        if int(getattr(cfg, 'inf_chain_answer', 0)):           #   only (1) for a FAMILIAR subject (a recorded name; offline T4: fresh names AUC 1.00,
                            try:                                               #   look-alikes 0.77, so the path sits behind the gate), (2) when every clean-up step is
                                def it7m(A, rr_):                              #   clear (margin top1 - top2 cosine >= m), (3) FAIL CLOSED AT CAPACITY: the gist's direct
                                    with torch.no_grad():                      #   answer only for a relation the MDL gate keeps; otherwise the store / abstain
                                        v = Z[NI[A]]; mg = 9.0
                                        for r_ in rr_:
                                            v = app(OP[r_], v); s_ = F.normalize(v, dim=-1) @ Z[DI].t(); t2_ = s_.topk(min(2, s_.shape[0]))
                                            b_ = DN[int(t2_.indices[0])]; mg = min(mg, float(t2_.values[0] - t2_.values[-1])); v = Z[NI[b_]]
                                    return b_, mg
                                MG7 = [float(x) for x in str(getattr(cfg, 'inf_chain_answer_m', '0,0.02,0.05,0.1')).split(',')]
                                qs7 = []                                       # (subject, relations, truth, kind)
                                for (d, l, r3, C) in tg[:300]:
                                    if r3 in rules and all(r_ in OP for r_ in rules[r3]): qs7.append((l, list(rules[r3]), C, 'rule'))
                                try: qs7 += [(a_, rr_, t_, 'rec2') for a_, rr_, t_ in c2] + [(a_, rr_, t_, 'rec3') for a_, rr_, t_ in c3]
                                except NameError: pass                         # the recorded-fact chains failed above
                                fam7 = [q for q in qs7 if q[0] in NI]; unf7 = len(qs7) - len(fam7)
                                rs7 = [(it7m(q[0], q[1]), q) for q in fam7]
                                cells7 = []
                                nv7 = []                                       # kra182: NEVER-READ families (tuJ) through the same path - what would leak past each margin
                                for (d, l, r3, C) in tuJ:
                                    if r3 in rules and l in NI and all(r_ in OP for r_ in rules[r3]): nv7.append(it7m(l, list(rules[r3]))[1])
                                for m_ in MG7:
                                    an7 = [(a_ == q[2]) for (a_, mg_), q in rs7 if mg_ >= m_]
                                    cells7.append(f"m {m_:g}: answers {len(an7)} of {len(qs7)} ({len(an7) / max(1, len(qs7)):.2f}), right {np.mean(an7) if an7 else float('nan'):.2f}"
                                                  + (f", never-read passing {np.mean([x_ >= m_ for x_ in nv7]):.2f} (n {len(nv7)})" if nv7 else ''))
                                bk7 = {k_: [(a_ == q[2]) for (a_, mg_), q in rs7 if q[3] == k_ and mg_ >= MG7[min(1, len(MG7) - 1)]] for k_ in ('rule', 'rec2', 'rec3')}
                                ml7 = float(getattr(cfg, 'inf_chain_answer_live_m', 0.0))
                                if ml7 > 0:                                    # kra177 LIVE: the chained answer for every rule-world target with a familiar subject,
                                    CA7 = {}                                   #   GATED by the clean-up margin (GPU kra176b visit 3: m 0.1 answered 0.71, right 1.00;
                                    for (d, l, r3, C) in tg:                   #   m 0.05 answered 0.94, right 0.98) - the combined answer's third tier, after route J's
                                        if r3 in rules and l in NI and all(r_ in OP for r_ in rules[r3]):   #   gated composite and the gated step by step
                                            a_, mg_ = it7m(l, list(rules[r3])); CA7[(l, r3)] = (a_, mg_ >= ml7, vis)
                                    model.__dict__['_chain_ans'] = CA7
                                    _rl7 = {' '.join(str(k_).split()): list(v_) for k_, v_ in rules.items()}; _op7 = set(OP); _ni7 = set(NI)
                                    def _cfn7(A, r3, plan=None):                # kra180: the same gated chained answer for ANY question (subject, composite
                                        rr_ = _rl7.get(' '.join(str(r3).split())) or (list(plan) if plan else None)   #   relation), its plan from route J's
                                        if not rr_ or A not in _ni7 or not all(r_ in _op7 for r_ in rr_): return None   #   rules or the caller's (kra179b:
                                        return it7m(A, rr_)                     #   the stored table matched none of the combined answer's questions)
                                    model.__dict__['_chain_fn'] = (_cfn7, ml7, vis)
                                GG7 = model.__dict__.get('_gist_gate', {}); gp7 = model.__dict__.get('_gistP'); gd7 = []; fc7 = 0
                                if gp7 is not None:
                                    Zr7 = _gist_z(model, cfg, K, NM)
                                    for (d, l, r3, C) in tg[:300]:
                                        if l not in NI or r3 not in gp7['rels']: continue
                                        if not GG7.get(r3, {}).get('on', True): fc7 += 1; continue
                                        ri7 = gp7['rels'].index(r3); U_ = gp7['U'][ri7].detach().to(Zr7.device).float(); V_ = gp7['V'][ri7].detach().to(Zr7.device).float()
                                        with torch.no_grad(): z_ = Zr7[NI[l]]; gd7.append(DN[_gist_best(F.normalize(z_ + U_ @ (V_.t() @ z_), dim=-1) @ Zr7[DI].t(), DP, l)] == C)
                                ap7 = (f" || CHAINING ANSWER PATH (familiar subjects only, clean-up margin m, fail closed at capacity): {len(qs7)} questions, UNFAMILIAR subject -> abstain "
                                       f"{unf7} | " + ' | '.join(cells7) + f" || at m {MG7[min(1, len(MG7) - 1)]:g} by kind: rules {mm7(bk7['rule'])}, recorded two steps {mm7(bk7['rec2'])}, "
                                       f"recorded three steps {mm7(bk7['rec3'])} || GIST DIRECT where the MDL gate keeps the relation {mm7(gd7)}, FAIL CLOSED (gate off -> store / abstain) {fc7}")
                            except Exception as e8: ap7 = f" || CHAINING ANSWER PATH unavailable ({type(e8).__name__}: {str(e8)[:100]})"
                        print(f"  [CHAINING BY RUNNING THE WORLD MODEL | visit {vis + 1}] (kra173) route J's first-hop operator iterated from the subject's code on the targets, "
                              f"CLEAN-UP to the nearest recorded name between steps: two steps {mm7(h3[2])}, THREE steps {mm7(h3[3])} || no clean-up: two {mm7(h3['2u'])}, three {mm7(h3['3u'])}" + rc7 + st7 + ap7, flush=True)
                    except Exception as e7: print(f"  [CHAINING BY RUNNING THE WORLD MODEL | visit {vis + 1}] unavailable ({type(e7).__name__}: {str(e7)[:160]})", flush=True)
                if int(getattr(cfg, 'inf_gist', 0)):                           # 25 Dec kra173 THE GIST JEPA (MODEL CHANGE, trained in the wake by distill.py): the
                    try:                                                       #   recorded facts (A, r, B) of every relation go to the next wake, where a rank-k latent
                        tl7 = {l for (d, l, r3_, C) in tg}; CP9 = {}           # 25 Dec: the COMPOSITES READ in visited domains' text (as inf_belief_read_ex) join the
                        for r3 in rules:                                       #   gist's facts - without them no direct composite map can form (targets excluded)
                            kq9 = [k for k, v in ph.items() if v == r3]
                            cp = [(a_, b_) for (d_, s_, k_, a_, b_) in W.get('planted', []) if k_ in kq9 and int(d_) in seen and a_ in NI and b_ in NI and a_ not in tl7]
                            if len(cp) >= 5: CP9[r3] = sorted(set(cp))
                        RG9 = {r: list(p_) for r, p_ in rel9.items()}
                        for r3, cp in CP9.items(): RG9[r3] = sorted(set(RG9.get(r3, []) + cp))
                        RL9 = sorted(r for r, p_ in RG9.items() if len(p_) >= 5)   #   predictor per relation (z + U V^T z, input noise) predicts B's trunk code from A's
                        import zlib as _z9; MD9 = int(getattr(cfg, 'inf_gist_mdl', 0)); HQ9 = float(getattr(cfg, 'inf_gist_hold', 0.2))   # 25 Dec kra174 MDL GATE: a share
                        ho9 = (lambda a, r: (_z9.crc32(f"{a}|{r}".encode('latin-1', 'replace')) % 1000) < 1000 * HQ9) if MD9 else (lambda a, r: False)   #   of each relation's facts held out
                        GG9 = model.__dict__.setdefault('_gist_gate', {})       #   of the gist (prequential probe); a relation the gist codes no better than the store is
                        GF9 = [(a, RL9.index(r), b) for r in RL9 if GG9.get(r, {}).get('on', True) for a, b in RG9[r] if a in NI and b in NI and not ho9(a, r)]   #   left to the store (kra174)
                        model.__dict__['_gist'] = {'facts': GF9, 'rels': RL9, 'names': sorted(NI), 'comp': [RL9.index(r) for r in CP9 if r in RL9]}
                        if int(getattr(cfg, 'inf_gist_chain', 0)):            # kra177 CHAINING GIST: a composite whose rule route J found (r3 = r2 of r1) is predicted by the
                            model.__dict__['_gist']['chain'] = {RL9.index(r3): (RL9.index(r1), RL9.index(r2)) for r3, (r1, r2) in rules.items()   #   single-hop predictors
                                                                if r3 in RL9 and r1 in RL9 and r2 in RL9 and r3 not in (r1, r2)}   #   applied twice, no snap (offline median rank 2 vs 4)
                        if int(getattr(cfg, 'inf_gist_hardneg', 0)):          # kra176b HARD NEGATIVES: every relation's recorded answers (other answers of the same
                            ra9 = {}                                           #   relation are the wake's hard negatives - without them the gist can win by naming
                            for a_, ri_, b_ in GF9: ra9.setdefault(ri_, set()).add(b_)   #   the relation's answer TYPE; GPU kra174 'is overseen by' 3.7 bits ~ 13 candidates)
                            model.__dict__['_gist']['ans'] = {k_: sorted(v_) for k_, v_ in ra9.items()}
                        if int(getattr(cfg, 'inf_gist_bank', 0)):             # kra175 (off by default): every recorded name's code as the wake's extra NEGATIVES
                            try:                                               #   (the test picks among all of them; the wake compared with ~48 batch names)
                                nb8 = sorted(NI)
                                if int(getattr(cfg, 'inf_gist_bank_centre', 0)):   # kra176b: RAW bank codes, centred in the wake on their OWN mean (the live codes on a
                                    model.__dict__['_gist']['bank'] = (nb8, _kma_tcode(model, K, nb8).float().detach(), 'raw')   #   running live mean): a shared shift of the
                                else: model.__dict__['_gist']['bank'] = (nb8, _gist_z(model, cfg, K, nb8).detach())   #   live codes no longer beats the sleep's stale bank
                            except Exception: pass
                        an9 = ''                                               # kra175 DIAGNOSTIC: how alike the raw codes are (offline small model 0.03)
                        try:
                            with torch.no_grad():
                                Ra9 = F.normalize(_kma_tcode(model, K, DN[:1500]).float(), dim=-1); Ca9 = Ra9 @ Ra9.t(); na9 = Ca9.shape[0]
                                Rc9 = Ra9 - Ra9.mean(0); Rc9 = F.normalize(Rc9, dim=-1); Cc9 = Rc9 @ Rc9.t()
                                an9 = (f" || CODE GEOMETRY ({na9} recorded names): mean cosine between raw codes {float((Ca9.sum() - Ca9.diag().sum()) / (na9 * na9 - na9)):.2f}, "
                                       f"centred {float((Cc9.sum() - Cc9.diag().sum()) / (na9 * na9 - na9)):.2f}; gist codes centred {'ON' if int(getattr(cfg, 'inf_gist_centre', 0)) else 'off'}")
                        except Exception as e8: an9 = f" || CODE GEOMETRY unavailable ({type(e8).__name__})"   #   trained through the predictor and noise, direct two steps on new
                        SF9 = ''; nsf9 = int(getattr(cfg, 'inf_gist_sleepfit', 0)); gpS = model.__dict__.get('_gistP')
                        if nsf9 > 0 and gpS is not None and GF9:               # kra177 SLEEP FIT (off by default): the predictor alone, fitted on FROZEN codes of every
                            try:                                               #   recorded name for nsf9 steps (the long training composition needs, at near-zero cost;
                                with torch.enable_grad():                      #   the wake keeps shaping the trunk). Relations the predictor has (by name); the subject masked.
                                    Zs9 = _gist_z(model, cfg, K, sorted(NI)).detach(); Is9 = {n: k for k, n in enumerate(sorted(NI))}; rx9 = {r: j for j, r in enumerate(gpS['rels'])}
                                    fs9 = [(Is9[a], rx9[RL9[ri]], Is9[b]) for a, ri, b in GF9 if RL9[ri] in rx9 and a in Is9 and b in Is9]
                                    chS = {rx9[r3]: (rx9[r1], rx9[r2]) for r3, (r1, r2) in rules.items() if r3 in rx9 and r1 in rx9 and r2 in rx9 and r3 not in (r1, r2)} if int(getattr(cfg, 'inf_gist_chain', 0)) else {}
                                    if fs9 and gpS['U'].shape[1] == Zs9.shape[1]:
                                        from platypus.common import _gpu_adam
                                        U_ = gpS['U']; V_ = gpS['V']; os9 = _gpu_adam(gpS['params'] if gpS.get('shared') else [U_, V_], lr=float(getattr(cfg, 'inf_gist_lr', 1e-3))); gS = torch.Generator().manual_seed(int(cfg.seed) + 177 + vis)
                                        nzS = float(getattr(cfg, 'inf_gist_noise', 0.5)); tS = float(getattr(cfg, 'inf_gist_tau', 0.1)); lS = []
                                        Ft9 = torch.tensor(fs9, device=Zs9.device)
                                        for st9 in range(nsf9):
                                            bi = Ft9[torch.randint(0, len(Ft9), (min(64, len(Ft9)),), generator=gS).to(Ft9.device)]
                                            if gpS.get('shared'): U_ = gpS['U']; V_ = gpS['V']   # kra184: the shared basis recomposed every step (live)
                                            za_ = Zs9[bi[:, 0]]; za_ = F.normalize(za_ + nzS * torch.randn(za_.shape, generator=gS).to(za_.device) / za_.shape[1] ** 0.5, dim=-1) if nzS > 0 else za_
                                            pa_ = za_ + torch.einsum('bdk,bk->bd', U_[bi[:, 1]], torch.einsum('bdk,bd->bk', V_[bi[:, 1]], za_))
                                            if chS:                            # kra177: composites by the chained single-hop predictors
                                                mS = torch.tensor([int(r_) in chS for r_ in bi[:, 1].tolist()], device=pa_.device)
                                                if bool(mS.any()):
                                                    r1S = torch.tensor([chS[int(r_)][0] for r_ in bi[mS, 1].tolist()], device=pa_.device); r2S = torch.tensor([chS[int(r_)][1] for r_ in bi[mS, 1].tolist()], device=pa_.device)
                                                    q1 = za_[mS]; q1 = F.normalize(q1 + torch.einsum('bdk,bk->bd', U_[r1S], torch.einsum('bdk,bd->bk', V_[r1S], q1)), dim=-1)
                                                    pa_ = pa_.clone(); pa_[mS] = q1 + torch.einsum('bdk,bk->bd', U_[r2S], torch.einsum('bdk,bd->bk', V_[r2S], q1))
                                            lo_ = (F.normalize(pa_, dim=-1) @ Zs9.t() / tS).masked_fill(F.one_hot(bi[:, 0], Zs9.shape[0]).bool(), float('-inf'))
                                            ls_ = F.cross_entropy(lo_, bi[:, 2]); os9.zero_grad(); ls_.backward(); os9.step(); lS.append(float(ls_.detach()))
                                        if gpS.get('shared'):
                                            for p_ in gpS['params']: p_.grad = None
                                        else: U_.grad = None; V_.grad = None
                                        SF9 = f" || SLEEP FIT (kra177): {nsf9} predictor steps on frozen codes of {Zs9.shape[0]} names, {len(fs9)} facts, loss {np.mean(lS[:50]):.3f} -> {np.mean(lS[-50:]):.3f}"
                            except Exception as e8: SF9 = f" || SLEEP FIT failed ({type(e8).__name__}: {str(e8)[:100]})"
                        GL9 = model.__dict__.get('_gist_l') or []; model.__dict__['_gist_l'] = []   #   people 0.79-0.83; fixed codes 0.06)
                        dr9 = {}                                               # READOUT, DIRECT two steps from today's codes: for each rule with recorded composites
                        for r3 in rules:                                       #   (>= 5), a ridge map r3 fitted on them (targets excluded), asked of the targets; vs
                            pr9 = [(a, b) for a, b in RG9.get(r3, []) if a in NI and b in NI]   #   route J's composition (the iterated answer, oJ above)
                            tq9 = [(l, C) for (d, l, r3_, C) in tg if r3_ == r3 and l in NI]
                            tl9 = {l for l, C in tq9}; pr9 = [(a, b) for a, b in pr9 if a not in tl9]
                            if len(pr9) < 5 or not tq9: continue
                            W9 = fit(pr9) if not HJ else None
                            with torch.no_grad():
                                if W9 is None:
                                    X_ = Z[[NI[a] for a, b in pr9]]; Y_ = Z[[NI[b] for a, b in pr9]]; W9 = torch.linalg.solve(X_.t() @ X_ + lam * Id, X_.t() @ Y_)
                                ok9 = [DN[int((F.normalize(Z[NI[l]] @ W9, dim=-1) @ Z[DI].t()).argmax())] == C for l, C in tq9]
                                gp9 = model.__dict__.get('_gistP'); okg = []; dg9 = {'U': [], 'self': [], 'top10': [], 'rank': [], 'ch': [], 'ch10': [], 'chrk': []}
                                if gp9 is not None and r3 in rules and all(r_ in gp9['rels'] for r_ in rules[r3]) and gp9['U'].shape[1] == Z.shape[1]:
                                    Zc8 = _gist_z(model, cfg, K, NM); c1, c2 = (gp9['rels'].index(r_) for r_ in rules[r3])   # kra177 READOUT: the CHAINED gist (single-hop
                                    U1, V1, U2, V2 = (gp9[k_][c_].detach().to(Z.device).float() for c_ in (c1, c2) for k_ in ('U', 'V'))   #   predictors applied twice, no snap)
                                    for l, C in tq9:
                                        z_ = Zc8[NI[l]]; p1 = F.normalize(z_ + U1 @ (V1.t() @ z_), dim=-1); p2 = p1 + U2 @ (V2.t() @ p1); sc_ = F.normalize(p2, dim=-1) @ Zc8[DI].t()
                                        dg9['ch'].append(DN[_gist_best(sc_, DP, l)] == C)
                                        if C in DP:
                                            sm_ = sc_.clone()
                                            if l in DP: sm_[DP[l]] = float('-inf')
                                            rk_ = int((sm_ > sm_[DP[C]]).sum()) + 1; dg9['chrk'].append(rk_); dg9['ch10'].append(rk_ <= 10)
                                if gp9 is not None and r3 in gp9['rels'] and gp9['U'].shape[1] == Z.shape[1]:
                                    ri9 = gp9['rels'].index(r3)                # kra174: by name (the relation list grows)
                                    if ri9 is not None:
                                        U_, V_ = gp9['U'][ri9].detach().to(Z.device).float(), gp9['V'][ri9].detach().to(Z.device).float()
                                        Zr8 = _gist_z(model, cfg, K, NM)       # kra174: the codes as the wake trains them (kra175: centred when inf_gist_centre)
                                        for l, C in tq9:                       # kra175: SUBJECT MASKED (the readout fix) + DIAGNOSTICS: unmasked, lands on the subject,
                                            z_ = Zr8[NI[l]]; v_ = z_ + U_ @ (V_.t() @ z_); sc_ = F.normalize(v_, dim=-1) @ Zr8[DI].t()   #   the truth's rank
                                            okg.append(DN[_gist_best(sc_, DP, l)] == C); g_ = int(sc_.argmax()); dg9['U'].append(DN[g_] == C); dg9['self'].append(DN[g_] == l)
                                            if C in DP:
                                                sm_ = sc_.clone()
                                                if l in DP: sm_[DP[l]] = float('-inf')
                                                rk_ = int((sm_ > sm_[DP[C]]).sum()) + 1; dg9['rank'].append(rk_); dg9['top10'].append(rk_ <= 10)
                            dr9[r3] = (np.mean(ok9), len(ok9), len(pr9), np.mean(okg) if okg else float('nan'), dg9)
                        md9 = ''
                        if MD9:                                                # kra174 MDL READOUT: bits per HELD-OUT fact under the gist (softmax over every recorded
                            try:                                               #   name's code, temperature inf_gist_tau) vs log2(names) to store it; the predictor's own
                                gp9 = model.__dict__.get('_gistP'); Zr9 = _gist_z(model, cfg, K, NM); cells9 = []; tot9 = [0.0, 0.0, 0.0]   #   cost
                                sb9 = float(np.log2(max(2, len(DN)))); tau9 = float(getattr(cfg, 'inf_gist_tau', 0.1)); kk9 = int(getattr(cfg, 'inf_gist_k', 32))
                                for r in RL9:
                                    hf9 = [(a, b) for a, b in RG9[r] if a in NI and b in NI and b in DP and ho9(a, r)]
                                    if gp9 is None or r not in gp9['rels'] or gp9['U'].shape[1] != Zr9.shape[1] or len(hf9) < 3:
                                        cells9.append(f"'{r}' n {len(hf9)}: no predictor yet"); continue
                                    ri9 = gp9['rels'].index(r); U_ = gp9['U'][ri9].detach().to(Zr9.device).float(); V_ = gp9['V'][ri9].detach().to(Zr9.device).float()
                                    with torch.no_grad():
                                        za9 = Zr9[[NI[a] for a, b in hf9]]; pa9 = za9 + (za9 @ V_) @ U_.t()
                                        lq9 = F.normalize(pa9, dim=-1) @ Zr9[DI].t() / tau9   # kra175: the subject masked (as in training)
                                        for j_, (a, b) in enumerate(hf9):
                                            if a in DP: lq9[j_, DP[a]] = float('-inf')
                                        lp9 = torch.log_softmax(lq9, -1)
                                        gb9 = float(-lp9[torch.arange(len(hf9)), torch.tensor([DP[b] for a, b in hf9], device=lp9.device)].mean()) / np.log(2)
                                    nf9 = len(RG9[r]); pb9 = (2 * Zr9.shape[1] * gp9['Us'].shape[1] * 16 / max(1, len(gp9['rels'])) + gp9['Us'].shape[1] * 16) if gp9.get('shared') else 2 * Zr9.shape[1] * kk9 * 16; sv9 = sb9 - gb9   # kra184 shared: its share of the basis + its coefficients
                                    g0 = GG9.setdefault(r, {'on': True, 'bad': 0}); g0['bad'] = (g0['bad'] + 1) if sv9 <= 0 else 0
                                    if g0['bad'] >= int(getattr(cfg, 'inf_gist_gate_strikes', 2)): g0['on'] = False   # kra176b: strikes before STORE ONLY (1 = from the first judgement)
                                    elif sv9 > 0: g0['on'] = True
                                    tot9[0] += nf9 * sb9; tot9[1] += nf9 * gb9 + pb9; tot9[2] += pb9
                                    cells9.append(f"'{r}' n {len(hf9)}: gist {gb9:.2f} vs store {sb9:.2f} bits a fact (saves {sv9:+.2f}; predictor {pb9} bits, repaid after "
                                                  + (f"{pb9 / sv9:.0f} facts" if sv9 > 0 else 'never') + f"; {nf9} facts) -> {'GIST' if g0['on'] else 'STORE ONLY (fail closed)'}"
                                                  + (f" (worse {g0['bad']} of {int(getattr(cfg, 'inf_gist_gate_strikes', 2))})" if g0['on'] and g0['bad'] else ''))
                                md9 = (" || MDL GATE (held-out share " + f"{HQ9:g}, never trained by the gist): " + ' | '.join(cells9)
                                       + (f" || DESCRIPTION LENGTH of these relations: store {tot9[0]:.0f} bits vs gist (coded facts + predictors) {tot9[1]:.0f} bits" if tot9[0] else ''))
                            except Exception as e8: md9 = f" || MDL GATE unavailable ({type(e8).__name__}: {str(e8)[:120]})"
                        GH9 = model.__dict__.setdefault('_gist_hist', [])
                        GH9.append((vis + 1, float(np.mean([v[0] for v in dr9.values()])) if dr9 else float('nan')))
                        print(f"  [GIST JEPA | visit {vis + 1}] (kra173) MODEL CHANGE: {len(GF9)} recorded facts over {len(RL9)} relations (composites read in text: " + (', '.join(f"'{r}' {len(v)}" for r, v in CP9.items()) or 'none') + f") to the next wake (rank "
                              f"{('SHARED BASIS ' + str(int(getattr(cfg, 'inf_gist_shared', 0))) + ' (kra184)') if int(getattr(cfg, 'inf_gist_shared', 0)) else int(getattr(cfg, 'inf_gist_k', 32))}, noise {float(getattr(cfg, 'inf_gist_noise', 0.5)):g}, weight {float(getattr(cfg, 'inf_gist_w', 0.1)):g}, {int(getattr(cfg, 'inf_gist_rows', 16))} a step) | "
                              f"last wake's gist loss {np.mean(GL9[:50]) if GL9 else float('nan'):.3f} (first 50 steps) -> {np.mean(GL9[-50:]) if GL9 else float('nan'):.3f} (last 50; {len(GL9)} steps) || "
                              f"DIRECT TWO STEPS from today's codes on the targets (a map fitted on recorded composites): "
                              + (' | '.join(f"'{r}': {v[0]:.2f} (n {v[1]}, fitted on {v[2]}; the gist predictor itself {v[3]:.2f} subject masked" + (f", unmasked {np.mean(v[4]['U']):.2f}, lands on the subject {np.mean(v[4]['self']):.2f}, truth in top 10 {np.mean(v[4]['top10']) if v[4]['top10'] else float('nan'):.2f}, median rank {np.median(v[4]['rank']) if v[4]['rank'] else float('nan'):.0f} of {len(DN)}" if v[4]['U'] else '') + (f"; CHAINED single-hop predictors {np.mean(v[4]['ch']):.2f}, top 10 {np.mean(v[4]['ch10']) if v[4]['ch10'] else float('nan'):.2f}, median rank {np.median(v[4]['chrk']) if v[4]['chrk'] else float('nan'):.0f}" if v[4].get('ch') else '') + ")" for r, v in dr9.items()) or 'no rule with 5+ recorded composites')
                              + " || by sleep: " + ', '.join(f"v{v_} {x_:.2f}" for v_, x_ in GH9) + md9 + an9 + SF9, flush=True)
                    except Exception as e7: print(f"  [GIST JEPA | visit {vis + 1}] unavailable ({type(e7).__name__}: {str(e7)[:160]})", flush=True)
                if int(getattr(cfg, 'inf_exc_train', 0)):                      # 24 Dec kra172 SLEEP EXCITATION (MODEL CHANGE) + THE TRUNK-ALONE CONSEQUENCE TEST
                    try:                                                       #   Chains from the RECORDED facts A -r1-> B -r2-> C (rule r3 = r2 o r1). Subjects split by
                        import zlib as _z7                                     #   hash: E/C train, T held out. Next wake's rows (cross-entropy on the answer, weight
                        from platypus.inference.closed_form import _ws_batch as _wb7, _ws_run as _wr7   #   inf_exc_w): EXCITATION arm "A r1 B'. A r3 " -> C' = r2(B') for a
                        md7 = str(getattr(cfg, 'inf_exc_mode', 'split')); K7 = int(getattr(cfg, 'inf_exc_k', 4))   #   random counterfactual B'; CONTROL arm the same edit and the
                        g7 = torch.Generator().manual_seed(int(cfg.seed) + 7301 + vis); enc7 = lambda x: str(x).encode('latin-1', 'replace')   #   same answer bytes but the PREMISE
                        dm7 = {e['A']: e.get('d') for e in fs0}               #   asked ("A r1 B'. B' r2 " -> C'): same tokens, no composition. Arms by rule (split) or
                        def sl7(a):                                            #   all one arm. TEST (trunk ALONE, store and memory off, nothing looked up): held-out
                            try: return int(S_slot(int(dm7.get(a)))) if (S_slot and dm7.get(a) is not None) else 0   #   subjects, a fixed edit each; counted only where
                            except Exception: return 0                         #   the trunk alone already answers the second hop "B' r2 " -> C'
                        CH7 = []; R2m7 = {}
                        for r3, (r1, r2) in sorted(rules.items()):
                            if r1 not in rel9 or r2 not in rel9: continue
                            R2 = {}
                            for a, b in rel9[r2]: R2.setdefault(a, b)
                            if len(R2) < 3: continue
                            R2m7[r3] = R2; CH7 += [(r3, r1, r2, a, b, R2[b]) for a, b in rel9[r1] if b in R2]
                        if not CH7: raise ValueError('no recorded chains')
                        grp7 = lambda a: 'ECT'[_z7.crc32(enc7(a)) % 3]
                        RL7 = sorted(R2m7); arm7 = lambda r3: 'E' if (md7 == 'all_e' or (md7 == 'split' and RL7.index(r3) % 2 == 0)) else 'C'   # alternate over the rules (a hash put both rules in one arm)
                        CL7 = int(getattr(cfg, 'inf_exc_clean', 0)); CX7 = int(getattr(cfg, 'inf_exc_ctx', 0))   # 25 Dec kra172c: CLEAN = the edited bridges split by hash too:
                        tb7 = (lambda x: grp7(x) == 'T') if CL7 else (lambda x: True)   #   rows use only non-T bridges, the test only T bridges (offline cca/byte_ctx_test:
                        rb7 = (lambda x: grp7(x) != 'T') if CL7 else (lambda x: True)   #   with bridges shared the trunk scored 0.98, with them held out 0.15)
                        rows7 = []
                        for (r3, r1, r2, a, b, c) in CH7:
                            if md7 == 'ctx_only': break                        # kra174: no counterfactual rows (GPU kra172c v2-v3 and offline: the trunk alone NEW 0.00)
                            if grp7(a) == 'T': continue
                            bs = [x for x in R2m7[r3] if rb7(x)]
                            if not bs: continue
                            for _ in range(K7):
                                b2 = bs[int(torch.randint(0, len(bs), (1,), generator=g7))]
                                if b2 == b: continue
                                c2 = R2m7[r3][b2]; cx = enc7(f"{a} {r1} {b2}. ")
                                rows7.append(((cx + enc7(f"{a} {r3} ")) if arm7(r3) == 'E' else (cx + enc7(f"{b2} {r2} ")), enc7(c2), sl7(a)))
                        nx7 = 0
                        if CX7:                                                # 25 Dec kra172c MANY CONTEXTS: the true premises also asked AFTER another recorded fact
                            FX7 = [(a, r1, b) for (r3, r1, r2, a, b, c) in CH7] + [(b, r2, c) for (r3, r1, r2, a, b, c) in CH7]   #   (offline: a fact learned in one prompt was
                            FX7 = sorted(set(FX7))                             #   reachable from a new context 0.00 -> 0.85-0.90 when also learned after other sentences).
                            PR7 = [(b, r2, c) for (r3, r1, r2, a, b, c) in CH7] + [(a, r1, b) for (r3, r1, r2, a, b, c) in CH7 if grp7(a) != 'T']   # never-dreamed subjects' own
                            if int(getattr(cfg, 'inf_exc_ctx_all', 0)):       # kra174: EVERY recorded fact (GPU kra172c v3: never-dreamed premises kept 0.81 vs 0.89-0.98
                                PR7 = [(a, r, b) for r, p_ in rel9.items() for a, b in p_]   #   for the subjects these rows rehearsed)
                                FX7 = sorted(set(FX7 + PR7))
                            PR7 = sorted(set(PR7)); cap7 = max(len(rows7), 1)  #   premise stays untrained (the contamination baseline); every bridge's second hop is asked
                            if md7 == 'ctx_only': cap7 = min(len(PR7), int(getattr(cfg, 'inf_exc_ctx_n', 600)))
                            PQ7 = float(getattr(cfg, 'inf_exc_ctx_para', 0.0)); EQ7 = {}; np7 = 0   # 25 Dec kra175 PARAPHRASE ROWS: a share of the many-context rows ask
                            if PQ7 > 0:                                        #   the fact in ANOTHER phrasing the relational module merged with its relation (offline
                                for a9, b9 in (model.__dict__.get('_rm_merged') or ()):   #   cca/byte_para_test: paraphrase of facts never seen in it 0.00 plain, 0.05 many
                                    a9 = str(a9).strip(); b9 = str(b9).strip()   #   contexts, 0.05 pairs, 0.63 (0.97 after a sentence) BOTH)
                                    if a9 and b9 and a9 != b9: EQ7.setdefault(a9, set()).add(b9); EQ7.setdefault(b9, set()).add(a9)
                            for j in torch.randperm(len(PR7), generator=g7)[:cap7].tolist():
                                x, r, y = PR7[j]; u, ru, v = FX7[int(torch.randint(0, len(FX7), (1,), generator=g7))]
                                if (u, ru, v) == (x, r, y): continue
                                if PQ7 > 0 and EQ7.get(r) and float(torch.rand(1, generator=g7)) < PQ7:
                                    al7 = sorted(EQ7[r]); r = al7[int(torch.randint(0, len(al7), (1,), generator=g7))]; np7 += 1
                                rows7.append((enc7(f"{u} {ru} {v}. {x} {r} "), enc7(y), sl7(x))); nx7 += 1
                        model.__dict__['_excite'] = rows7
                        def alone7(items):                                     # the trunk ALONE: every answer byte its top prediction (as self-teaching)
                            out = []
                            with torch.no_grad():
                                for j in range(0, len(items), 32):
                                    bt = items[j:j + 32]
                                    for s9 in sorted({x[2] for x in bt}):
                                        sub = [(k9, x) for k9, x in enumerate(bt) if x[2] == s9]; X, _ = _wb7(model, [q + a for k9, (q, a, s_) in sub]); lg = _wr7(model, X, s9)
                                        for r9, (k9, (q, a, s_)) in enumerate(sub):
                                            p0 = len(q) - 1; n_ = len(a)
                                            out.append((j + k9, bool(p0 >= 0 and p0 + n_ <= lg.shape[1] and bool((lg[r9, p0:p0 + n_].argmax(-1) == X[r9, p0 + 1:p0 + 1 + n_]).all()))))
                            return [v for k9, v in sorted(out)]
                        te7 = []
                        for (r3, r1, r2, a, b, c) in CH7:
                            if grp7(a) != 'T': continue
                            bs = [x for x in sorted(R2m7[r3]) if x != b and tb7(x)]
                            if not bs: continue
                            b2 = bs[_z7.crc32(enc7(a) + b'|' + enc7(r3)) % len(bs)]; c2 = R2m7[r3][b2]   # a FIXED edit per test subject, the same every sleep
                            if c2 == c: continue
                            te7.append((r3, r1, r2, a, b, c, b2, c2, sl7(a)))
                        if te7:
                            pre7 = alone7([(enc7(f"{b2} {r2} "), enc7(c2), s9) for r3, r1, r2, a, b, c, b2, c2, s9 in te7])
                            new7 = alone7([(enc7(f"{a} {r1} {b2}. {a} {r3} "), enc7(c2), s9) for r3, r1, r2, a, b, c, b2, c2, s9 in te7])
                            old7 = alone7([(enc7(f"{a} {r1} {b2}. {a} {r3} "), enc7(c), s9) for r3, r1, r2, a, b, c, b2, c2, s9 in te7])
                            une7 = alone7([(enc7(f"{a} {r3} "), enc7(c), s9) for r3, r1, r2, a, b, c, b2, c2, s9 in te7])
                            H7 = model.__dict__.setdefault('_exc_hist', {}); cells = []
                            for am in ('E', 'C'):
                                ix = [i for i, x in enumerate(te7) if arm7(x[0]) == am]
                                if not ix: continue
                                kn = [i for i in ix if pre7[i]]
                                st = (np.mean([new7[i] for i in kn]) if kn else float('nan'), np.mean([old7[i] for i in kn]) if kn else float('nan'), np.mean([une7[i] for i in ix]))
                                H7.setdefault(am, []).append((vis + 1, st[0]))
                                hs = ', '.join(f"v{v_} {x_:.2f}" for v_, x_ in H7[am])
                                cells.append(f"{'EXCITATION' if am == 'E' else 'CONTROL (premise asked, same tokens)'} rules (n {len(ix)}): second hop known by the trunk alone {len(kn) / len(ix):.2f} | "
                                             f"WHERE KNOWN (n {len(kn)}): NEW consequence {st[0]:.2f}, still the OLD one {st[1]:.2f} | unedited two hops from the weights {st[2]:.2f} || by sleep: {hs}")
                            ct7 = ''                                           # kra172b CONTAMINATION CHECK (offline cca/dream_select_test: a shared model's bare facts
                            try:                                               #   fell 0.79 -> 0.36 with counterfactual dreams): the BARE premise "A r1 " -> the TRUE B,
                                gk7 = {}                                       #   trunk alone, for DREAMED subjects (E / C arms' training subjects) vs never dreamed (T)
                                for (r3, r1, r2, a, b, c) in CH7:
                                    k9 = ('T' if grp7(a) == 'T' else arm7(r3))
                                    if len(gk7.setdefault(k9, [])) < 150: gk7[k9].append((enc7(f"{a} {r1} "), enc7(b), sl7(a)))
                                kp7 = {k9: alone7(v9) for k9, v9 in gk7.items() if v9}; HC7 = model.__dict__.setdefault('_exc_cont', {})
                                for k9, v9 in kp7.items(): HC7.setdefault(k9, []).append((vis + 1, float(np.mean(v9))))
                                nm7 = {'E': 'excitation-dreamed', 'C': 'control-dreamed', 'T': 'never dreamed'}
                                ct7 = ' || CONTAMINATION, the bare premise A r1 -> the true B (trunk alone): ' + ' | '.join(f"{nm7[k9]} {np.mean(v9):.2f} (n {len(v9)}; by sleep " + ', '.join(f"v{v_} {x_:.2f}" for v_, x_ in HC7[k9]) + ")" for k9, v9 in sorted(kp7.items()))
                            except Exception as e9: ct7 = f" || CONTAMINATION check failed: {type(e9).__name__}: {e9}"[:160]
                            print(f"  [SLEEP EXCITATION: THE TRUNK ALONE | visit {vis + 1}] (kra172) {len(CH7)} recorded chains over {len(R2m7)} rules, arms {md7}; next wake {len(rows7)} rows{f' ({nx7} many-context premise rows' + (f', {np7} of them in a merged phrasing over {len(EQ7)} phrasings' if float(getattr(cfg, 'inf_exc_ctx_para', 0.0)) > 0 else '') + ')' if CX7 else ''}; edited bridges {'HELD OUT (test bridges never in a row)' if CL7 else 'SHARED with the rows'} "
                                  f"(weight {float(getattr(cfg, 'inf_exc_w', 0.5)):g}, {int(getattr(cfg, 'inf_exc_rows', 8))} a step); TEST: {len(te7)} held-out subjects (never in a row), a fixed edit "
                                  f"each, the edit read in context, store and memory OFF || " + ' || '.join(cells) + ct7, flush=True)
                        else: print(f"  [SLEEP EXCITATION: THE TRUNK ALONE | visit {vis + 1}] (kra172) {len(CH7)} chains, {len(rows7)} rows next wake; no held-out test chains yet", flush=True)
                    except Exception as e7: print(f"  [SLEEP EXCITATION: THE TRUNK ALONE | visit {vis + 1}] failed: {type(e7).__name__}: {str(e7)[:200]}", flush=True)
                E2F = None; E2T = None
                if int(getattr(cfg, 'inf_kmc_rulej_e2', 0)):                  # 6 Dec kra82 READOUT: LATENT SEARCH BY ENERGY (offline litests/energy_select.py: never-read
                    try:                                                       #   grandchildren 0.76-0.77, after a change 0.89-1.00, against 0.11-0.15 for a direct predictor):
                        KB = int(getattr(cfg, 'inf_kmc_rulej_e2_k', 8)); Zn = F.normalize(Z[DI], dim=-1)   #   E(A, C) = min over the K most likely bridges b of
                        def e2(A, r3):                                         #   (1 - cos(f_r1(A), b)) + (1 - cos(f_r2(b), C)); the answer = the lowest-energy name; the
                            if r3 not in rules or A not in NI: return None     #   energy of the best answer decides abstention (never-read subjects should have no low path)
                            r1, r2 = rules[r3]
                            if r1 not in OP or r2 not in OP: return None
                            with torch.no_grad():
                                e1 = 1 - F.normalize(app(OP[r1], Z[NI[A]]), dim=-1) @ Zn.t(); top = torch.topk(-e1, min(KB, len(DN))).indices
                                best = torch.full((len(DN),), 9.0, device=Z.device); bb = torch.zeros(len(DN), dtype=torch.long, device=Z.device)
                                for bi in top.tolist():
                                    eb = e1[bi] + 1 - F.normalize(app(OP[r2], Zn[bi]), dim=-1) @ Zn.t(); lo = eb < best
                                    best = torch.where(lo, eb, best); bb = torch.where(lo, torch.full_like(bb, bi), bb)
                                v9, i9 = best.min(0)
                            return DN[int(i9)], float(v9), DN[int(bb[int(i9)])]   # (answer C, its energy, the bridge B on its lowest path)
                        eR = []; eW = []; okE = []; okG = []; pureE = []
                        for (d, l, r3, C) in tg:
                            x = e2(l, r3); g = comp(l, r3, OP)
                            if x is None or g is None: continue
                            okE.append(x[0] == C); okG.append(g[1] == C); (eR if x[0] == C else eW).append(x[1])
                            if l in pure: pureE.append(x[0] == C)
                        eU = [y[1] for y in (e2(l, r3) for (d, l, r3, C) in tuJ) if y is not None]
                        aucE = np.mean([[float(a_ < b_) + 0.5 * (a_ == b_) for b_ in eU] for a_ in eR]) if eR and eU else float('nan')
                        E2F = e2                                               # 7 Dec kra84: kept for ENERGY WRITES (inf_kmc_rulej_e2_write) below; the energy cut is set
                        if len(eU) >= 20: E2T = float(np.quantile(eU, float(getattr(cfg, 'inf_kmc_rulej_e2_write_q', 0.05))))   #   on NEVER-READ subjects (the model knows it never read them)
                        cut = []
                        for q9 in (0.5, 0.75, 0.9):                           # thresholds from the energies of its own answers (label-free quantiles)
                            if not (eR or eW): break
                            t9 = float(np.quantile(eR + eW, q9)); ans = [e_ <= t9 for e_ in eR + eW]; rt = sum(e_ <= t9 for e_ in eR)
                            cut.append(f"keep {q9:.0%} lowest (E <= {t9:.3f}): right when answering {rt / max(1, sum(ans)):.2f}, NEVER-READ answered {np.mean([e_ <= t9 for e_ in eU]) if eU else float('nan'):.2f}")
                        print(f"  [ROUTE J, LATENT SEARCH BY ENERGY | visit {vis + 1}] (readout) the same targets and operators; answer = argmin over C of min over the {KB} most likely "
                              f"bridges of E(A, b) + E(b, C) (route J's greedy composite: the single best bridge) || ENERGY SEARCH right {m(okE)} vs GREEDY {m(okG)} (n {len(okE)}) | "
                              f"PURE FAMILIES {m(pureE)} || ENERGY separates right answers from NEVER-READ subjects: AUC {aucE:.2f} (n {len(eU)} never-read) || " + " | ".join(cut), flush=True)
                    except Exception as e8: print(f"  [ROUTE J, LATENT SEARCH BY ENERGY | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:120]})", flush=True)
                if int(getattr(cfg, 'inf_kmc_rulej_belief', 0)):              # 7 Dec kra88 READOUT: BELIEF IN THE LATENT TRACES (offline litests/belief_toy.py, two seeds:
                    try:                                                       #   energy as belief - read facts low, derived middle, contradicted high; with the rule's
                        _belief_readout(model, cfg, vis, W, ph, seen, rules, OP, app, Z, NI, DI, DN, DP, tg, tuJ)   #   structure no false memory and never-seen composites 'probably')
                    except Exception as e8: print(f"  [ROUTE J, BELIEF IN THE TRACES | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:120]})", flush=True)
                if int(getattr(cfg, 'inf_belief_answer', 0)):                 # 8 Dec kra89 READOUT: THE SYSTEM ANSWER PATH (provenance index, then latent energy, else none)
                    try:
                        REC8 = {(e['A'], str(e['r']).strip()): e['ans'] for e in fsJ}; nr8 = 0
                        if int(getattr(cfg, 'inf_belief_rec_read', 0)):     # 8 Dec kra89b: provenance = the text READ (the reader records no composites locally)
                            for (d_, s_, k_, a_, c_) in W['planted']:
                                if k_ in ('grand', 'skip') and int(d_) in seen and (a_, ph[k_]) not in REC8: REC8[(a_, ph[k_])] = c_; nr8 += 1
                        FAM8 = ({e['A'] for e in fsJ} | {a_ for (a_, r_) in REC8}) if int(getattr(cfg, 'inf_belief_familiar', 0)) else None   # kra188: subjects with a record
                        _belief_answer(model, cfg, vis, W, ph, seen, rules, OP, app, Z, NI, DI, DN, DP, tg, tuJ, REC8, nr8, S_slot=S_slot, FAM=FAM8)
                    except Exception as e8: print(f"  [SYSTEM ANSWER PATH | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:120]})", flush=True)
                if HJ and int(getattr(cfg, 'inf_kmc_rulej_cmpobj', 0)):       # 23 Nov kra44 READOUT: the OTHER objective's route J on the same targets (InfoNCE vs
                    try:                                                       #   NON-CONTRASTIVE cosine; local lecun_steps A: non-contrastive objectives as good as InfoNCE)
                        ob2 = 'nce' if OBJ == 'cos' else 'cos'; OP2 = {r: fit(p, obj=ob2) for r, p in rel9.items() if len(p) >= 5}; o2 = {'b': [], 'c': [], 'pure': [], 'mr': [], 'mw': []}
                        for (d, l, r3, C) in tg:
                            x = comp(l, r3, OP2)
                            if x is None: continue
                            o2['b'].append(x[0] == par.get(l)); o2['c'].append(x[1] == C); (o2['mr'] if x[1] == C else o2['mw']).append(x[2])
                            if l in pure: o2['pure'].append(x[1] == C)
                        mu2 = [(lambda x: x[2] if x else 0.0)(comp(l, r3, OP2)) for (d, l, r3, C) in tuJ]
                        au2 = np.mean([[float(a_ > b_) + 0.5 * (a_ == b_) for b_ in mu2] for a_ in o2['mr']]) if o2['mr'] and mu2 else float('nan')
                        print(f"  [ROUTE J, OBJECTIVE COMPARISON | visit {vis + 1}] route J's operators refitted with '{ob2}' ({'NON-CONTRASTIVE: 1 - cosine, no negatives' if ob2 == 'cos' else 'InfoNCE'}) on the same "
                              f"recorded facts; the run uses '{OBJ}' (above) || first hop B {m(o2['b'])} | COMPOSITE C {m(o2['c'])} | PURE FAMILIES {m(o2['pure'])} | AUC right-vs-never-read {au2:.2f}", flush=True)
                    except Exception as e9: print(f"  [ROUTE J, OBJECTIVE COMPARISON | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:100]})", flush=True)
                try:                                                           # 23 Nov kra46: route J's answer and gate per composite, for the COMBINED readout
                    RJ9 = model.__dict__.setdefault('_rj_ans', {})
                    for (d, l, r3, C) in tg:
                        x = comp(l, r3, OP)
                        if x is not None: RJ9[(l, r3)] = (x[1], x[2] >= thr9, vis)
                except Exception: pass
                NE9 = int(getattr(cfg, 'inf_kmc_rulej_ens', 0))
                if HJ and NE9 > 1:                                             # 23 Nov kra44 READOUT: ENSEMBLE CONTRADICTION (local, lecun_steps B: false claims contradicted
                    try:                                                       #   1.00, true 0.00, never-read names 0.02) - route J refitted with other seeds; a claim
                        BG9 = int(getattr(cfg, 'inf_kmc_rulej_ens_bag', 0))   # 23 Nov kra45: BAGGING - each seed on a bootstrap resample of the recorded
                        bs9 = lambda p, k9: [p[i] for i in np.random.RandomState(500 + k9).randint(0, len(p), len(p))] if BG9 else p   #   facts (kra44 local:
                        OPS9 = ([] if BG9 else [OP]) + [{r: fit(bs9(p, k9), seed=11 + 100 * k9) for r, p in rel9.items() if len(p) >= 5} for k9 in range(0 if BG9 else 1, NE9)]   #   seeds alone agree by construction)   #   is CONTRADICTED when the
                        def ens9(Q):                                           #   seeds agree (>= 0.8) on another answer; unknown subjects should not be
                            out9 = []
                            for (d, l, r3, C) in Q:
                                xs = [comp(l, r3, O_) for O_ in OPS9]; ans = [x[1] for x in xs if x is not None]
                                if not ans: out9.append(None); continue
                                top = max(set(ans), key=ans.count); out9.append((top, ans.count(top) / len(OPS9), C))
                            return out9
                        rk9 = np.random.RandomState(13); ek = [x for x in ens9(tg) if x is not None]; eu = [x for x in ens9(tuJ) if x is not None]
                        fc9 = [DN[rk9.randint(len(DN))] for _ in ek]; fc9 = [f if f != C else DN[(DN.index(f) + 1) % len(DN)] for f, (t_, a_, C) in zip(fc9, ek)]
                        ctr = lambda x, claim: x[1] >= 0.8 and x[0] != claim
                        akn = [a_ for t_, a_, C in ek]; aun = [a_ for t_, a_, C in eu]
                        auc9 = np.mean([[float(a_ > b_) + 0.5 * (a_ == b_) for b_ in aun] for a_ in akn]) if akn and aun else float('nan')
                        print(f"  [ROUTE J, ENSEMBLE CONTRADICTION | visit {vis + 1}] {NE9} seeds of route J; READ families' composites (n {len(ek)}): seeds' majority right {m([t_ == C for t_, a_, C in ek])}, "
                              f"seeds agree {np.mean(akn) if akn else float('nan'):.2f} || CLAIMS: FALSE claims CONTRADICTED {m([ctr(x, f) for x, f in zip(ek, fc9)])} | TRUE claims contradicted "
                              f"{m([ctr(x, x[2]) for x in ek])} || NEVER-READ families (n {len(eu)}): seeds agree {np.mean(aun) if aun else float('nan'):.2f}, a claim called contradicted "
                              f"{m([x[1] >= 0.8 for x in eu])} (should be low: unknown, not contradicted) | AUC agreement read-vs-never-read {auc9:.2f}", flush=True)
                        if int(getattr(cfg, 'inf_kmc_rulej_ens_gate', 0)):     # 23 Nov kra46: CONTRADICTED = route J CONFIDENT (its margin gate passes) AND the seeds agree
                            gk = [(comp(l, r3, OP) or (0, 0, -9.0))[2] >= thr9 for (d, l, r3, C) in tg if ens9([(d, l, r3, C)])[0] is not None]   #   (>= 0.8) on
                            gu = [(comp(l, r3, OP) or (0, 0, -9.0))[2] >= thr9 for (d, l, r3, C) in tuJ if ens9([(d, l, r3, C)])[0] is not None]  #   another answer;
                            cg = lambda x, claim, g_: g_ and x[1] >= 0.8 and x[0] != claim                                                      #   UNKNOWN = the gate fails
                            MV9 = W.get('moves') or {}; fdm9 = {a_: int(d_) for (d_, s_, k_, a_, b_) in W['planted'] if k_ in ('parent', 'mgr')}   # kra47: the NEW parent's family read too
                            mvr = [(l, v) for l, v in MV9.items() if v['d2'] in seen and int(v['d']) in seen and l in NI and v['C_old'] != v['C_new'] and fdm9.get(v['new']) in seen]
                            r3m = lambda v: ph['grand'] if v['kind'] == 'parent' else ph['skip']
                            em = [(x, (comp(l, r3m(v), OP) or (0, 0, -9.0))[2] >= thr9, v) for (l, v) in mvr for x in [ens9([(0, l, r3m(v), v['C_new'])])[0]] if x is not None]
                            print(f"  [ROUTE J, CONTRADICTION WITH THE GATE | visit {vis + 1}] CONTRADICTED = route J's margin gate passes AND the seeds agree (>= 0.8) on another answer; "
                                  f"UNKNOWN = the gate fails || READ families: FALSE claims CONTRADICTED {m([cg(x, f, g_) for x, f, g_ in zip(ek, fc9, gk)])} | TRUE claims contradicted "
                                  f"{m([cg(x, x[2], g_) for x, g_ in zip(ek, gk)])} | called UNKNOWN {m([not g_ for g_ in gk])} || NEVER-READ families: called contradicted "
                                  f"{m([cg(x, 'Zz_none', g_) for x, g_ in zip(eu, gu)])}, called UNKNOWN {m([not g_ for g_ in gu])} (should be high) || MOVED leaves, the move read "
                                  f"({len(em)}): the OLD composite (stale) CONTRADICTED {m([cg(x, v['C_old'], g_) for x, g_, v in em])} | the NEW composite contradicted "
                                  f"{m([cg(x, v['C_new'], g_) for x, g_, v in em])}", flush=True)
                    except Exception as e9: print(f"  [ROUTE J, ENSEMBLE CONTRADICTION | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:100]})", flush=True)
                if HJ and int(getattr(cfg, 'inf_kmc_rulej_search', 0)):       # 23 Nov kra44 READOUT: LATENT PROGRAM SEARCH (local, latent_search / lecun_steps: 3-4 hops 1.00)
                    try:                                                       #   for each composite relation with recorded examples, every program of 1-2 OTHER relations
                        out9 = []                                              #   is run through route J's operators (bridge snapped) and the best on the examples kept;
                        RL9 = [r for r in OP]                                  #   found program = the learned rule? and its answers on the targets
                        ad9 = int(getattr(cfg, 'inf_kmc_rulej_adopt', 0)); RJ9 = model.__dict__.setdefault('_rj_rules', {}); nad9 = []   # 2 Dec kra69 ADOPTION
                        if ad9 >= 2: cand9 = list(rules.items()) + [(r3_, ('none', 'none')) for r3_ in RL9 if r3_ not in rules]   #   2 = ALSO every relation with 5+ recorded facts is a candidate
                        else: cand9 = list(rules.items()) + [(r3_, ('none', 'none')) for r3_ in (ph['grand'], ph['skip']) if ad9 and r3_ not in rules]   #   (no oracle list)
                        for r3, (r1g, r2g) in cand9:
                            ex = [(a, b) for a, b in rel9.get(r3, []) if a in NI and b in DP][:60]
                            FD9 = model.__dict__.setdefault('_rj_found', set()); nsh9 = int(getattr(cfg, 'inf_kmc_rulej_null_shuffles', 1) or 1)
                            if len(ex) < 5 and (int(getattr(cfg, 'inf_kmc_rulej_search', 0)) >= 2 or (nsh9 > 1 and r3 in FD9)):   # 23 Nov kra45: the composites PLANTED in the domains read (kra44 local:
                                kq = [k for k, v in ph.items() if v == r3]                         #   the reader records none under the rule's relation)
                                ex = [(a_, b_) for (d_, s_, k_, a_, b_) in W['planted'] if k_ in kq and int(d_) in seen and a_ in NI and b_ in DP][:60]
                            if len(ex) < 5: continue
                            hs = torch.tensor([NI[a] for a, b in ex], device=Z.device); ans = [b for a, b in ex]; sh = list(np.random.RandomState(3).permutation(ans))
                            shs9 = [sh] + [list(np.random.RandomState(3 + 17 * k_).permutation(ans)) for k_ in range(1, nsh9)]; bnk9 = [0.0] * nsh9   # 28 Dec kra191: nsh9 shuffles
                            best = None; bn = 0.0; n9 = 0; b19 = 0.0
                            with torch.no_grad():
                                for ra in RL9:
                                    if ra == r3: continue
                                    s1 = F.normalize(app(OP[ra], Z[hs]), dim=-1) @ Z[DI].t(); i1 = s1.argmax(-1); v1 = Z[DI][i1]
                                    for prog, vv in [((ra,), None)] + [((ra, rb), rb) for rb in RL9 if rb != r3]:
                                        if vv is None: ii = i1
                                        else: ii = (F.normalize(app(OP[vv], v1), dim=-1) @ Z[DI].t()).argmax(-1)
                                        o9 = [DN[int(i)] for i in ii.tolist()]; n9 += 1
                                        acc = np.mean([o == a for o, a in zip(o9, ans)]); bn = max(bn, np.mean([o == a for o, a in zip(o9, sh)]))
                                        if nsh9 > 1: bnk9 = [max(bk_, np.mean([o == a for o, a in zip(o9, sk_)])) for bk_, sk_ in zip(bnk9, shs9)]
                                        if best is None or acc > best[0]: best = (acc, prog)
                                        if len(prog) == 1: b19 = max(b19, acc)
                            tg3 = [(l, C) for (d, l, r3_, C) in tg if r3_ == r3 and l in NI]; rt9 = []
                            if tg3 and len(best[1]) == 2:
                                with torch.no_grad():
                                    v = Z[torch.tensor([NI[l] for l, C in tg3], device=Z.device)]
                                    for r_ in best[1]: v = Z[DI][(F.normalize(app(OP[r_], v), dim=-1) @ Z[DI].t()).argmax(-1)]
                                    rt9 = [DN[int(i)] == C for i, (l, C) in zip((F.normalize(v, dim=-1) @ Z[DI].t()).argmax(-1).tolist(), tg3)]
                            if ad9:                                            #   ADOPT a 2-relation program as the rule for r3 if it is right on 0.8+ of the recorded
                                amin9 = float(getattr(cfg, 'inf_kmc_rulej_adopt_min', 0.8)); akeep9 = float(getattr(cfg, 'inf_kmc_rulej_adopt_keep', -1.0))
                                if akeep9 >= 0 and r3 in RJ9 and tuple(RJ9[r3][:2]) == tuple(best[1]): amin9 = min(amin9, akeep9)   # 27 Dec kra189 HYSTERESIS: an adopted rule is KEPT
                                if nsh9 > 1:                                   # 28 Dec kra191 SMALL-SAMPLE NULL: the null is the best of ALL searched programs on shuffled answers, so with
                                    bn = float(np.mean(bnk9)); nul9 = max(bnk9) + 0.2 if len(ex) < 20 else 3 * max(bn, 0.05)   #   few examples it is inflated (GPU kra190 visit 2: 'grandchild'
                                else: nul9 = 3 * max(bn, 0.05)                 #   right on 9 of 9, one shuffle's null 0.56 -> refused; the combined answer fell to 0.30 at visit 3).
                                ok9 = len(best[1]) == 2 and best[0] >= amin9 and best[0] >= nul9 and best[0] >= b19 + 0.2   #   Now: the mean of nsh9 shuffles, and below 20 examples
                                if len(best[1]) == 2 and best[0] >= amin9 and best[0] >= b19 + 0.2: FD9.add(r3)   #   beat the WORST shuffle by 0.2; a relation once found stays searched
                                #   (GPU kra182/kra188 visit 3: the true rules fell to 0.72-0.79 on more examples (null 0.06-0.10), were dropped, and visit 4's combined answer fell to 0.40 answered)
                                if ok9: RJ9[r3] = (best[1][0], best[1][1], float(best[0]), vis); nad9.append(r3)   #   null and 0.2 above every single relation (a paraphrase
                                elif r3 in RJ9: RJ9.pop(r3)                    #   is not a rule); dropped when it no longer holds. Used from the next sleep on
                            if ad9 >= 2 and r3 not in rules and r3 not in nad9: continue   #   (route J writes, composing writes, step-by-step answers)
                            out9.append(f"'{r3}': found {' o '.join(best[1])} (right on {len(ex)} recorded examples {best[0]:.2f}, shuffled null {bn:.2f}, best single relation {b19:.2f}, {n9} programs) "
                                        f"{'= the learned rule' if tuple(best[1]) == (r1g, r2g) else '!= the learned rule ' + r1g + ' o ' + r2g} | on the targets {m(rt9)}")
                        print(f"  [ROUTE J, LATENT PROGRAM SEARCH | visit {vis + 1}] programs of 1-2 relations searched over route J's operators from each composite's recorded examples (no rule given) || "
                              + (" || ".join(out9) if out9 else "no composite relation with 5+ recorded examples"), flush=True)
                        if ad9:
                            tr9 = {ph['grand']: {(ph['parent'], ph['parent'])}, ph['skip']: {(ph['mgr'], ph['mgr'])}}
                            par9 = {str(a_).strip(): str(b_).strip() for a_, b_ in (model.__dict__.get('_rm_merged') or ())}
                            cn9 = lambda r_: par9.get(r_, r_)
                            def ok_(r3_, v_):                                  #   rule-world truth: grand = parent o parent, skip = mgr o mgr; '>' is the planted
                                if r3_ not in (ph['grand'], ph['skip']): return 'unknown'   #   arrow frame of BOTH premises (A > B), so '> o >' is right within a family
                                h_ = ph['parent'] if r3_ == ph['grand'] else ph['mgr']
                                return 'TRUE' if all(cn9(x) in (h_, '>') or x in (h_, '>') for x in v_[:2]) else 'FALSE'
                            print(f"  [ROUTE J, RULES ADOPTED | visit {vis + 1}] {'every relation with 5+ recorded facts searched' if ad9 >= 2 else 'the composite relations searched'}; "
                                  f"adopted now {len(nad9)}, held {len(RJ9)}: " + (" | ".join(f"'{r3_}' = '{v_[0]}' o '{v_[1]}' (right {v_[2]:.2f}, since visit {v_[3] + 1}; rule-world truth {ok_(r3_, v_)})" for r3_, v_ in RJ9.items()) or "none")
                                  + " | used from the next sleep by route J's writes, the composing writes and step-by-step answers", flush=True)
                    except Exception as e9: print(f"  [ROUTE J, LATENT PROGRAM SEARCH | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:100]})", flush=True)
                if int(getattr(cfg, 'inf_kmc_rulej_write', 0)) and (src.startswith('LEARNED') or int(getattr(cfg, 'inf_kmc_rulecomp_oracle_write', 0))):
                    hasr = {(e['A'], str(e['r']).strip()) for e in fs0}; RW = model.__dict__.setdefault('_ra_written', {}); nw = 0; ok_ = []; why = {'margin': 0, 'same name': 0, 'B has no recorded r2 fact': 0}
                    E2W = int(getattr(cfg, 'inf_kmc_rulej_e2_write', 0)); nE = 0; okE9 = []
                    AGW = int(getattr(cfg, 'inf_kmc_rulej_write_agree', 0)) if HJ else 0   # 26 Dec kra183 MODEL CHANGE, AGREEMENT GATE (offline chain_write_ens: never-read
                    TWO = int(getattr(cfg, 'inf_kmc_rulej_write_two', 0))      #   writes 0.15-0.20 at sleep 1 -> 0.00 from sleep 2 vs margin-only 0.19-0.25 every sleep,
                    OPSW = []                                                  #   precision 1.00, two seeds, random and grouped codes): AGW-1 more seeds of route J must
                    if AGW > 1:                                                #   give the SAME composite; TWO: a candidate is written only when it passed every gate in
                        try:                                                   #   TWO CONSECUTIVE sleeps (first pass: pending)
                            nd9 = {x_ for v_ in rules.values() for x_ in v_}
                            OPSW = [{r: fit(p, seed=11 + 100 * k9) for r, p in rel9.items() if len(p) >= 5 and r in nd9} for k9 in range(1, AGW)]
                        except Exception as e9: print(f"  [ROUTE J WRITES | visit {vis + 1}] agreement seeds unavailable ({type(e9).__name__}: {str(e9)[:100]}); margin gate only", flush=True); OPSW = []
                    PEND = model.__dict__.setdefault('_rj_pend', {}); okA9, okP9, okM9 = [], [], []   # precision of: refused by the seeds | waiting | margin-only (what kra182 wrote)
                    for e in fs0:
                        for r3, (r1, r2) in rules.items():
                            if str(e['r']).strip() != r1 or (e['A'], r3) in hasr: continue
                            x = comp(e['A'], r3, OP); viaE = False
                            if x is None: continue
                            if x[2] < thr9:
                                try: y9 = E2F(e['A'], r3) if (E2W and E2F is not None and E2T is not None) else None   # 7 Dec kra84 ENERGY WRITES: the greedy composite failed the margin
                                except Exception: y9 = None
                                if y9 is None or y9[1] > E2T: why['margin'] += 1; continue   #   gate; latent search proposes (B, C) on its lowest-energy path, written only
                                x = (y9[2], y9[0], 0.0); viaE = True                         #   below the never-read energy cut (abstains otherwise); the guards below still apply
                            if len({e['A'], x[0], x[1]}) < 3: why['same name'] += 1; continue
                            if (x[0], r2) not in hasr: why['B has no recorded r2 fact'] += 1; continue
                            if ovr_block(r3, e['A'], x[0], x[1]): why.setdefault('edited premise (kra57 override)', 0); why['edited premise (kra57 override)'] += 1; continue
                            m0_ = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}.get(r3)
                            tr0_ = (x[1] == m0_.get(m0_.get(e['A']))) if (m0_ is not None and e['A'] in m0_) else None   # evaluation only
                            if (r3, e['A'], x[1]) not in RW:
                                if tr0_ is not None: okM9.append(tr0_)
                                if OPSW and not viaE:
                                    ys9 = [comp(e['A'], r3, O_) for O_ in OPSW]
                                    if any(y_ is None or y_[1] != x[1] for y_ in ys9):
                                        why.setdefault('seeds disagree (kra183)', 0); why['seeds disagree (kra183)'] += 1; PEND.pop((r3, e['A'], x[1]), None)
                                        if tr0_ is not None: okA9.append(tr0_)
                                        continue
                                if TWO and PEND.get((r3, e['A'], x[1])) != vis - 1:
                                    PEND[(r3, e['A'], x[1])] = vis; why.setdefault('waiting for a second sleep (kra183)', 0); why['waiting for a second sleep (kra183)'] += 1
                                    if tr0_ is not None: okP9.append(tr0_)
                                    continue
                                PEND.pop((r3, e['A'], x[1]), None)
                            if (r3, e['A'], x[1]) not in RW: RW[(r3, e['A'], x[1])] = vis; nw += 1; nE += viaE
                            model.__dict__.setdefault('_ra_bridge', {})[(r3, e['A'], x[1])] = x[0]
                            m_ = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}.get(r3)
                            if m_ is not None and e['A'] in m_:
                                ok_.append(x[1] == m_.get(m_.get(e['A'])))
                                if viaE: okE9.append(ok_[-1])
                    print(f"  [ROUTE J WRITES | visit {vis + 1}] MODEL CHANGE, {src}: {nw} new composites written ({len(RW)} so far) | refused: " + ", ".join(f"{k} {v}" for k, v in why.items())
                          + f" | precision against the rule world's truth {np.mean(ok_) if ok_ else float('nan'):.2f} (n {len(ok_)}; a subject with no composite counts as wrong)"
                          + (f" || ENERGY WRITES (latent search where the greedy margin refused; energy <= {E2T if E2T is not None else float('nan'):.3f}, the never-read cut): "
                             f"{nE} written, precision {np.mean(okE9) if okE9 else float('nan'):.2f} (n {len(okE9)})" if E2W else '')
                          + (f" || kra183 AGREEMENT GATE ({AGW} seeds of route J must agree{', then two consecutive sleeps' if TWO else ''}): new candidates passing the margin gate (kra182 would have written them) "
                             f"{len(okM9)}, right {np.mean(okM9) if okM9 else float('nan'):.2f} | REFUSED because the seeds disagree {len(okA9)} (were right {np.mean(okA9) if okA9 else float('nan'):.2f}) | "
                             f"WAITING for a second sleep {len(okP9)} (right {np.mean(okP9) if okP9 else float('nan'):.2f}) | pending now {sum(1 for v_ in PEND.values() if v_ == vis)}" if (OPSW or TWO) else ''), flush=True)
                    MV = W.get('moves') or {}
                    def tru9(A, r3, C):                                         # truth after any move READ so far (the moved leaf's new composite)
                        mv9 = MV.get(A)
                        if mv9 and mv9['d2'] in seen: return C == mv9['C_new']
                        m9 = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}.get(r3)
                        return (C == m9.get(m9.get(A))) if m9 is not None and A in m9 else None
                    if int(getattr(cfg, 'inf_kmc_rulej_reverify', 0)) and RW:  # 19 Nov kra9 MODEL CHANGE: RE-DERIVE every earlier write with today's predictor (synthetic world:
                        WRm = model.__dict__.get('_rm_written', {}); BR = model.__dict__.setdefault('_ra_bridge', {}); kp9, rw9, rt9 = [], [], []   # check the bridge, retract,
                        SSW9 = model.__dict__.get('_ss_written') or {}; ctr9 = []
                        for (r3, A, C) in list(RW):                             #   re-derive, and write back EVERY checked composite: moved people 0.76-0.90 asked directly)
                            if r3 not in rules or A not in NI: continue
                            if ovr_block(r3, A, (comp(A, r3, OP) or (None,))[0] if (model.__dict__.get('_jw_override') or {}).get((r3, A), C) is None else None, C):   # 25 Nov kra57: a route J write contradicting an EDIT OVERRIDE is retracted
                                RW.pop((r3, A, C), None); WRm.pop((r3, A, C), None); BR.pop((r3, A, C), None); rt9.append(tru9(A, r3, C)); model.__dict__.setdefault('_rj_retr', {})[(r3, A, C)] = vis; continue
                            if (model.__dict__.get('_jw_written') or {}).get((r3, A), (None,))[0] == C: continue   # 24 Nov kra53: a JEPA MEMORY write is re-derived (and retracted on contradiction) by the JEPA memory
                            if SSW9.get((r3, A), (None,))[0] == C:              # 23 Nov kra47: a STEP-BY-STEP write is re-derived by the step-by-step route; here it is
                                if int(getattr(cfg, 'inf_kmc_rulej_retract_contra', 0)) and 'OPS9' in dir():   #   only RETRACTED ON CONTRADICTION: route J confident (gate)
                                    x = comp(A, r3, OP); xs = [comp(A, r3, O_) for O_ in OPS9]; an_ = [y[1] for y in xs if y is not None]   #   and the seeds agree
                                    if x is not None and x[2] >= thr9 and an_ and an_.count(x[1]) / len(OPS9) >= 0.8 and x[1] != C and int(getattr(cfg, 'inf_kmc_rulej_retract_both', 0)) and (model.__dict__.get('_ss_last') or {}).get((r3, A)) == C:
                                        model.__dict__.setdefault('_ss_saved86', {})[(r3, A, C)] = tru9(A, r3, C)   # 7 Dec kra86: the trunk's step-by-step still derives C - two routes
                                    elif x is not None and x[2] >= thr9 and an_ and an_.count(x[1]) / len(OPS9) >= 0.8 and x[1] != C:          #   (>= 0.8) on another C   #   disagree: KEPT, not retracted (kra83/85 GPU: 6 retracted, right 0.83; the gate they raised shut, 53 right step writes lost)
                                        cf9 = SSW9.get((r3, A), (None, None, None)); model.__dict__.setdefault('_ss_bad_conf', []).append(cf9[2]) if len(cf9) > 2 and cf9[2] is not None else None; RW.pop((r3, A, C), None); WRm.pop((r3, A, C), None); BR.pop((r3, A, C), None); SSW9.pop((r3, A), None); ctr9.append(tru9(A, r3, C)); model.__dict__.setdefault('_rj_retr', {})[(r3, A, C)] = vis
                                continue
                            sg9 = (model.__dict__.get('_ss_gated') or {}).get((r3, A))
                            if int(getattr(cfg, 'inf_kmc_rulej_stepwins', 0)) and sg9 is not None and sg9 != C:   # 7 Dec kra88 MODEL CHANGE: a route J write the trunk's GATED step by step
                                RW.pop((r3, A, C), None); WRm.pop((r3, A, C), None); BR.pop((r3, A, C), None)   #   answers differently is RETRACTED (kra85-87 visits 4-5: where the two routes
                                rt9.append(tru9(A, r3, C)); model.__dict__.setdefault('_rj_retr', {})[(r3, A, C)] = vis   #   disagree, route J right 0.00, the step by step 1.00;
                                sw9 = model.__dict__.setdefault('_rj_stepwins', {}); sw9[vis] = sw9.get(vis, []) + [tru9(A, r3, C)]; continue   #   gated step answers right 0.97-1.00)
                            x = comp(A, r3, OP); r2 = rules[r3][1]
                            ok9 = x is not None and x[2] >= thr9 and len({A, x[0], x[1]}) == 3 and (x[0], r2) in hasr
                            PD9 = model.__dict__.setdefault('_rj_pend', {})
                            if ok9 and x[1] == C: BR[(r3, A, C)] = x[0]; kp9.append(tru9(A, r3, C)); PD9.pop((r3, A, C), None); continue
                            if int(getattr(cfg, 'inf_kmc_rulej_jprotect', 0)):  # 24 Nov kra54: a write route J no longer re-derives is KEPT while the JEPA memory (its last sleep)
                                ja9 = (model.__dict__.get('_jm_ans') or {}).get((r3, A))   #   still answers the same C above its gate (kra53 cross-check: when the two
                                if ja9 and ja9[0] == C and ja9[1]:                         #   agree, right 1.00; kra52 visits 7-9: 23-40 right writes retracted by drift)
                                    kp9.append(tru9(A, r3, C)); PD9.pop((r3, A, C), None); pt9 = model.__dict__.setdefault('_rj_prot', {}); pt9[vis] = pt9.get(vis, 0) + 1
                                    model.__dict__.setdefault('_rj_prot_ok', {}).setdefault(vis, []).append(tru9(A, r3, C)); continue
                            if int(getattr(cfg, 'inf_kmc_rulej_reverify_hyst', 0)):    # 24 Nov kra51 HYSTERESIS: a write is retracted / rewritten only when it fails
                                nx9 = x[1] if ok9 else None                            #   re-derivation at TWO successive sleeps the same way (kra47-49 visit 5: 6-15
                                pd9 = PD9.get((r3, A, C))                              #   right writes retracted)
                                if pd9 is None or pd9[0] != nx9 or pd9[1] != vis - 1:
                                    PD9[(r3, A, C)] = (nx9, vis); kp9.append(tru9(A, r3, C)); hd9 = model.__dict__.setdefault('_rj_held', [0]); hd9[0] += 1; continue
                                PD9.pop((r3, A, C), None)
                            RW.pop((r3, A, C), None); WRm.pop((r3, A, C), None); BR.pop((r3, A, C), None)
                            if ok9: RW[(r3, A, x[1])] = vis; BR[(r3, A, x[1])] = x[0]; rw9.append((tru9(A, r3, C), tru9(A, r3, x[1])))
                            else: rt9.append(tru9(A, r3, C)); model.__dict__.setdefault('_rj_retr', {})[(r3, A, C)] = vis   # kra88: kept for the belief readout
                        pr9 = lambda L: f"{np.mean([v for v in L if v is not None]):.2f}" if any(v is not None for v in L) else 'n/a'
                        print(f"  [ROUTE J RE-DERIVE | visit {vis + 1}] MODEL CHANGE: every earlier route J write re-derived with today's predictor and gate: KEPT {len(kp9)} (right {pr9(kp9)}) | "
                              f"REWRITTEN {len(rw9)} (old right {pr9([a for a, b in rw9])} -> new right {pr9([b for a, b in rw9])}) | RETRACTED {len(rt9)} (were right {pr9(rt9)}) | "
                              f"{len(RW)} written composites now" + (f" | PROTECTED by the JEPA memory's agreement {(model.__dict__.get('_rj_prot') or {}).get(vis, 0)} (right {pr9((model.__dict__.get('_rj_prot_ok') or {}).get(vis, []))})" if int(getattr(cfg, 'inf_kmc_rulej_jprotect', 0)) else "") + (f" | HELD by hysteresis (first failure) {model.__dict__.get('_rj_held', [0])[0]} in all" if int(getattr(cfg, 'inf_kmc_rulej_reverify_hyst', 0)) else "") + (f" | route J writes RETRACTED because the gated step by step answers otherwise {len((model.__dict__.get('_rj_stepwins') or {}).get(vis, []))} (were right {pr9((model.__dict__.get('_rj_stepwins') or {}).get(vis, []))})" if int(getattr(cfg, 'inf_kmc_rulej_stepwins', 0)) else "") + (f" | STEP-BY-STEP writes RETRACTED ON CONTRADICTION {len(ctr9)} (were right {pr9(ctr9)})" + (f", KEPT because the step-by-step route still derives them {len(model.__dict__.get('_ss_saved86') or {})} in all (right {pr9(list((model.__dict__.get('_ss_saved86') or {}).values()))})" if int(getattr(cfg, 'inf_kmc_rulej_retract_both', 0)) else '') if int(getattr(cfg, 'inf_kmc_rulej_retract_contra', 0)) else ""), flush=True)
                    if MV:                                                      # 19 Nov kra9 READOUT: the MOVED leaves (premise changed in a domain read later)
                        hasp = collections.defaultdict(set)
                        for e in fs0: hasp[(e['A'], str(e['r']).strip())].add(e['ans'])
                        g9 = {'read': [], 'ctl': [], 'readok': []}; fd9 = {a_: int(d_) for (d_, s_, k_, a_, b_) in W['planted'] if k_ in ('parent', 'mgr')}
                        for l, mv9 in MV.items():
                            r3 = ph['grand'] if mv9['kind'] == 'parent' else ph['skip']; r1 = ph[mv9['r1']]
                            if int(mv9['d']) not in seen or l not in NI or r3 not in rules: continue
                            x = comp(l, r3, OP); rec = hasp.get((l, r1), set()); wr = [c for (q, a, c) in RW if q == r3 and a == l]
                            rw9 = (mv9['new'] in rec, mv9['old'] in rec, x is not None and x[1] == mv9['C_new'], x is not None and x[1] == mv9['C_old'], x is not None and x[2] >= thr9,
                                   mv9['C_new'] in wr, mv9['C_old'] in wr, x is not None and x[0] == mv9['new'], x is not None and x[0] == mv9['old'], REC9.get((l, r1)) == mv9['new'])   # 25 Nov: route J's first hop, the record it uses
                            if mv9['d2'] in seen and fd9.get(mv9['new']) in seen: g9['readok'].append(rw9)   # 19 Nov: the new parent's own family read too
                            g9['read' if mv9['d2'] in seen else 'ctl'].append(rw9)
                        def mm9(L, j): return f"{np.mean([t[j] for t in L]):.2f}" if L else 'n/a'
                        print(f"  [ROUTE J, PREMISE CHANGE | visit {vis + 1}] MOVED leaves (a new parent planted in another domain; truth after the move = the new family's root) || "
                              + " || ".join(f"{nm} (n {len(L)}): reader recorded NEW premise {mm9(L, 0)}, OLD {mm9(L, 1)} | route J composite NEW {mm9(L, 2)}, OLD {mm9(L, 3)}, passes gate {mm9(L, 4)} | "
                                            f"WRITTEN composite NEW {mm9(L, 5)}, OLD (stale) {mm9(L, 6)} | route J FIRST HOP NEW {mm9(L, 7)}, OLD {mm9(L, 8)}, most recent record NEW {mm9(L, 9)}" for nm, L in (('MOVE READ', g9['read']), ('MOVE READ AND THE NEW PARENT\'S FAMILY READ', g9['readok']), ('MOVE NOT YET READ (control)', g9['ctl']))), flush=True)
                    if MV and int(getattr(cfg, 'inf_mquake_readout', 0)):            # 25 Nov kra55 READOUTS (readout only): MQuAKE-STYLE EDIT PROPAGATION - after a premise
                        try:                                                    #   is edited (the moved leaf's new parent read), does EVERY route's two-hop answer
                            SSWq = model.__dict__.get('_ss_written') or {}; JWq = model.__dict__.get('_jw_written') or {}; JAq = model.__dict__.get('_jm_ans') or {}   #   follow it?
                            def ans_q(r3, A):                                   # combined: route J write, else a step write, else a JEPA write
                                rj = [c for (q, a, c) in RW if q == r3 and a == A and SSWq.get((r3, A), (None,))[0] != c and JWq.get((r3, A), (None,))[0] != c]   # 25 Nov: step / JEPA writes attributed to their own route
                                if rj: return rj[0], 'J'
                                if (r3, A) in SSWq: return SSWq[(r3, A)][0], 'S'
                                if (r3, A) in JWq: return JWq[(r3, A)][0], 'M'
                                return None, None
                            gq = {'read': [], 'readok': [], 'ctl': [], 'of': [], 'nf': [], 'ofr': []}
                            voq = {int(k_): i_ for i_, k_ in enumerate((model.__dict__.get('_t2s') or {}).keys())}   # 28 Nov kra62h: the visit order of the domains
                            for l, mv9 in MV.items():
                                r3 = ph['grand'] if mv9['kind'] == 'parent' else ph['skip']
                                if int(mv9['d']) not in seen: continue
                                c_, src_ = ans_q(r3, l); ja_ = JAq.get((r3, l)); row = (c_ == mv9['C_new'], c_ == mv9['C_old'], c_ is None, src_,
                                    ja_ is not None and ja_[1] and ja_[0] == mv9['C_new'], ja_ is not None and ja_[1] and ja_[0] == mv9['C_old'])
                                gq['read' if mv9['d2'] in seen else 'ctl'].append(row)
                                if mv9['d2'] in seen and fd9.get(mv9['new']) in seen: gq['readok'].append(row)
                                if mv9['d2'] in seen:                           # 28 Nov kra62h ORDER SPLIT: the new parent is planted in a random other domain, read before
                                    gq['of' if voq.get(int(mv9['d']), -1) < voq.get(int(mv9['d2']), -1) else 'nf'].append(row)   #   OR after the old (the old fact is never withdrawn): only
                                    if voq.get(int(mv9['d']), -1) < voq.get(int(mv9['d2']), -1):   # kra62k: of those, the true edits whose NEW sentence the model actually read
                                        from platypus.inference.jmem import _in_store
                                        if _in_store(model, l, ph['parent'] if mv9['kind'] == 'parent' else ph['mgr'], mv9['new']): gq['ofr'].append(row)
                            def fq(L, j): return f"{np.mean([t[j] for t in L]):.2f}" if L else 'n/a'
                            def sq(L): c9 = collections.Counter(t[3] for t in L if t[3]); return ', '.join(f"{ {'J': 'route J', 'S': 'step', 'M': 'JEPA'}[k]} {v}" for k, v in sorted(c9.items())) or 'none'
                            print(f"  [MQuAKE-STYLE EDIT PROPAGATION | visit {vis + 1}] two-hop answers through an EDITED premise (moved leaf; after the edit is read the truth is the NEW "
                                  f"composite); COMBINED = route J write, else step write, else JEPA write || "
                                  + " || ".join(f"{nm} (n {len(L)}): COMBINED NEW {fq(L, 0)}, OLD (stale) {fq(L, 1)}, none {fq(L, 2)} (answered by {sq(L)}) | JEPA memory gated NEW {fq(L, 4)}, OLD {fq(L, 5)}"
                                                for nm, L in (('EDIT READ', gq['read']), ('EDIT READ AND THE NEW FAMILY READ', gq['readok']), ('EDIT NOT YET READ (control: OLD is right)', gq['ctl']),
                                                                ('ORDER SPLIT - OLD READ FIRST, THEN THE NEW (a true edit)', gq['of']), ('NEW READ FIRST, THE OLD RESTATED LATER (harness truth NEW; recency says OLD)', gq['nf']),
                                                                ('TRUE EDITS WHOSE NEW SENTENCE WAS ACTUALLY READ (in the store; kra62k)', gq['ofr']))), flush=True)
                            nr = sum(1 for v_ in hasp.values() if v_)           # FACTS KNOWN PER FACT READ: premises read and recorded (each (subject, relation) once)
                                                                                #   vs composites the model now holds (route J, step and JEPA writes), right by the rule world's truth
                            cs9 = {(q, a): c for (q, a, c) in RW}; cs9.update({k: v[0] for k, v in SSWq.items() if k not in cs9}); cs9.update({k: v[0] for k, v in JWq.items() if k not in cs9})
                            tv9 = [tru9(a, q, c) for (q, a), c in cs9.items()]; tv9 = [t for t in tv9 if t is not None]
                            print(f"  [FACTS KNOWN PER FACT READ | visit {vis + 1}] (subject, relation) premises recorded {nr} | composites held {len(cs9)} (with truth {len(tv9)}, right "
                                  f"{np.mean(tv9) if tv9 else float('nan'):.2f}) -> right composites {sum(tv9)} | facts known per fact read {(nr + sum(tv9)) / max(1, nr):.2f} "
                                  f"(premises counted as known when recorded; composites only when right)", flush=True)
                        except Exception as eq: print(f"  [MQuAKE-STYLE EDIT PROPAGATION | visit {vis + 1}] unavailable ({type(eq).__name__}: {str(eq)[:120]})", flush=True)
            finally: K['tcode'] = old9 if old9 is not None else {}
        except Exception as e7: print(f"  [ROUTE J | visit {vis + 1}] unavailable ({type(e7).__name__}: {str(e7)[:120]})", flush=True)
    tu = [(d, l, r3, C) for (d, sent, k, l, C) in W['held'] if int(d) not in seen and ph.get(k) in rules for r3 in [ph.get(k)]][:200]
    if tu:                                                                     # FALSE-MEMORY CHECK: the same two reads for composites whose subjects were NEVER READ
        sl = int(S_slot(max(seen))) if seen else 0; uc = []
        d1u = dist([te(l, rules[r3][0]) for d, l, r3, C in tu], sl)
        for (d, l, r3, C), d1 in zip(tu, d1u):
            sc = {}
            for b in sorted(d1, key=d1.get, reverse=True)[:KR]:
                for (d2,) in [dist([te(b, rules[r3][1])], sl)]:
                    for n, v in d2.items(): sc[n] = sc.get(n, 0.0) + d1[b] * v
            uc.append(max(sc.values()) if sc else 0.0)
        WS = K.get('subj', set()); PNu = {s_: {n: v / sum(dd.values()) * np.log(1.0 + len(names) / len(dd)) for n, v in dd.items()} for s_, dd in PTR.items()}
        def gated(Q, sl_):                                                     # the GATE: answer only when the subject AND the first read's top name were written subjects
            o_ = []
            for (d, l, r3, C), d1 in zip(Q, dist([te(l, rules[r3][0]) for d, l, r3, C in Q], sl_, PNu)):
                b1 = max(d1, key=d1.get) if d1 else None
                if b1 is None or l not in WS or b1 not in WS: o_.append(None); continue
                d2 = dist([te(b1, rules[r3][1])], sl_, PNu)[0]; o_.append(max(d2, key=d2.get) == C if d2 else None)
            return o_
        gu = gated(tu, sl); gr = []
        for sl2 in sorted({int(S_slot(d)) for d, _, _, _ in tg}): gr += gated([t for t in tg if int(S_slot(t[0])) == sl2], sl2)
        kr = [x for x in gr if x is not None]
        print(f"  [ROUTE A, GATED | visit {vis + 1}] slot-normalised table + GATE (the subject and the first read's top name both written subjects of the memory): "
              f"READ families answered {np.mean([x is not None for x in gr]):.2f}, right when answered {np.mean(kr) if kr else float('nan'):.2f}, right overall {np.mean([x is True for x in gr]):.2f} (n {len(gr)}) | "
              f"NEVER-READ families given a name {np.mean([x is not None for x in gu]):.2f} (n {len(gu)}) | {len(WS)} subjects written", flush=True)
        rc = [c for c, o in dg['conf'] if o]; auc = np.mean([[float(a_ > b_) + 0.5 * (a_ == b_) for b_ in uc] for a_ in rc]) if rc and uc else float('nan')
        print(f"  [ROUTE A, NEVER-READ SUBJECTS | visit {vis + 1}] {len(tu)} composites whose family was NEVER READ, asked the same way: the memory gives a name {np.mean([c > 0 for c in uc]):.2f} | "
              f"composite score: never read median {np.median(uc):.3f} vs right answers on read families {np.median(rc) if rc else float('nan'):.3f} | AUC right-vs-never-read {auc:.2f} "
              f"(1.0 = a threshold on the composite score abstains on every never-read subject and keeps every right answer)", flush=True)
    print(f"  [ROUTE A, DIAGNOSTICS | visit {vis + 1}] second hop alone (read 2 from the TRUE B) {m(dg['hop2'])} | composite when the first hop was right {m(dg.get(('f1', True), []))}, "
          f"wrong {m(dg.get(('f1', False), []))} | only the top B carried {m(dg['top1'])} (top {KR}: {m(out['all'])}) || BY DOMAIN (composite / second hop alone): "
          + " ".join(f"d{d_} {np.mean(dg[('d', d_)]):.2f}/{np.mean(dg[('dom', d_)]):.2f} (n {len(dg[('d', d_)])})" for d_ in sorted(k[1] for k in dg if isinstance(k, tuple) and k[0] == 'd')), flush=True)


def kmi_readout(model, cfg, S_slot, ents, held, vis):
    """READOUT: the model's answers WITH the memory vs WITHOUT (trunk only), test wording, on the pool's facts and the written inferences"""
    from platypus.inference.distill import _DT_PARA
    from platypus.inference.closed_form import _ws_batch, _ws_run
    K = model.__dict__.get('_kmi')
    fs = [e for e in ents if e['key'][0] == 'fact']; hf = [e for e in held if e['key'][0] == 'fact']
    if K is None or K['head'] is None or not fs:
        print(f"  [INTEGRATED KEYED MEMORY | visit {vis + 1}] not yet trained", flush=True); return
    RTI_R = 'is connected to'; rs = np.random.RandomState(int(cfg.seed) + 5353 + vis); pool = sorted({e['ans'] for e in fs + hf})
    def score(L, form, cap=60, greedy=True):
        greedy = greedy and not int(getattr(cfg, 'inf_lean2', 0)) >= 2          # 12 Dec kra118 SPEED: lean 2 drops the byte-by-byte greedy part (one trunk pass per byte per
        L = L[:cap]; on, off, oon, ooff, gop = [], [], [], [], []               #   question, memory off and on: the top one-sequence call site in the probe); ranks kept
        for e in L:
            pr = form(e); pb = pr.encode('latin-1', 'replace'); alts = [x for x in pool if x not in (e['ans'], e['A'])]
            if len(alts) < 9: continue
            cs = [e['ans']] + [alts[j] for j in rs.choice(len(alts), 9, replace=False)]; cb = [(c + '.').encode('latin-1', 'replace') for c in cs]
            X, _ = _ws_batch(model, [pb + c for c in cb]); sl = int(S_slot(e['d']))
            with torch.no_grad():
                lg = _ws_run(model, X, sl).float(); K['_open'] = {}; lgm = kmi_logits(model, K, [pb] * len(cb), X, lg, sl); gop.append(int(bool(K['_open'].get(0, False))))
                for z, acc in ((lg, off), (lgm, on)):
                    lp = F.log_softmax(z, -1); p0 = len(pb) - 1; sc = []
                    from platypus.inference.closed_form import _vec_on, _vals
                    if _vec_on(model):                                         # kra179: the same per-row means, one copy
                        v9 = _vals([lp[j, torch.arange(p0, p0 + n_, device=lp.device), X[j, p0 + 1:p0 + 1 + n_]].mean() if n_ > 0 else None for j, n_ in enumerate([min(len(c), lp.shape[1] - p0) for c in cb])])
                        sc = [float(x) if x is not None else -1e9 for x in v9]
                    else:
                        for j, c in enumerate(cb):
                            n_ = min(len(c), lp.shape[1] - p0); sc.append(float(lp[j, torch.arange(p0, p0 + n_, device=lp.device), X[j, p0 + 1:p0 + 1 + n_]].mean()) if n_ > 0 else -1e9)
                    acc.append(int(sc[0] > max(sc[1:])))
                tb = e['ans'].encode('latin-1', 'replace'); outs = []
                for use in ((False, True) if greedy else ()):                                      # greedy, byte by byte: the exact name
                    o = b''
                    for _ in range(len(tb)):
                        Xg, _ = _ws_batch(model, [pb + o + b' ']); zg = _ws_run(model, Xg, sl).float()
                        if use: zg = kmi_logits(model, K, [pb], Xg, zg, sl)
                        q = len(pb) + len(o) - 1
                        if q >= zg.shape[1]: break
                        o += bytes([int(zg[0, q].argmax())])
                    outs.append(int(o == tb))
                if outs: ooff.append(outs[0]); oon.append(outs[1])
        if not on: return "- (0)"
        g_ = f", gate open {np.mean(gop):.2f}" if K.get('gate') else ''
        if not oon: return f"WITH - / {np.mean(on):.2f} vs trunk - / {np.mean(off):.2f} ({len(on)}{g_})"
        return f"WITH {np.mean(oon):.2f} / {np.mean(on):.2f} vs trunk {np.mean(ooff):.2f} / {np.mean(off):.2f} ({len(on)}{g_})"
    bw = lambda e: f"{e['A']} {e['r']} "                                       # 15 Nov ALL-TEXT readout: the bare sentence wording, no frame
    te = lambda e: f"It is on record that {e['A']} {e['r']} "; pa = lambda e: f"It is on record that {e['A']} {_DT_PARA[e['r']]} "
    from platypus.inference.premises import is_rti as _is_rti            # 16 Nov: typed writes ('head wording tail') are inferences too
    kind = lambda L, t=None: [e for e in L if (not _is_rti(e) if t == 'fact' else (_is_rti(e) and e.get('truth') is t))]
    rs.shuffle(fs); rs.shuffle(hf)
    lm = K['loss']; ml = f"{np.mean(lm[:50]):.3f} -> {np.mean(lm[-50:]):.3f}" if lm else "-"
    print(f"  [INTEGRATED KEYED MEMORY | visit {vis + 1}] the model's answer = trunk + memory read ({'EVERY byte of any text, written on answer bytes' if K.get('allt') else 'question rows only'}; subject key: {K.get('namekey')}; {K['steps']} memory steps, "
          f"{K['hit']} of {K['rows']} rows addressed, {len(K['touched'])} of {K['n'] ** 2} slots used, memory loss {ml}), test wording, open (greedy exact) / "
          f"rank among 10 (chance 0.10) || taught FACTS {score(kind(fs, 'fact'), te)} | HELD BACK facts {score(kind(hf, 'fact'), te, 30)} | taught inferences "
          f"RIGHT {score(kind(fs, True), te)} / WRONG {score(kind(fs, False), te, 40)} | held back inferences {score(kind(hf, True) + kind(hf, False), te, 30)} | "
          f"PARAPHRASED facts {score([e for e in kind(fs, 'fact') if e['r'] in _DT_PARA], pa, 40)}" +
          (f" | BARE wording 'A r ' facts {score(kind(fs, 'fact'), bw, 40)} || ALL-TEXT address (middle block, in context; wording head "
           f"loss {K.get('hloss', float('nan')):.2f} over {K.get('hrels', 0)} relations; gate weight {K.get('gatew')})" if K.get('allt') else ''), flush=True)
    if K.get('allt'):                                                          # 15 Nov TWO-HOP THROUGH THE MEMORY (REMERGE-style chaining; readout)
        try:
            _kma_twohop(model, cfg, K, S_slot, fs, pool, te, vis)
            if int(getattr(cfg, 'inf_kmc', 0)): _kma_twohop(model, cfg, K, S_slot, fs, pool, te, vis, memonly=True)
            if int(getattr(cfg, 'inf_kmc_keyread', 0)): _kma_twohop_key(model, cfg, K, S_slot, fs, pool, vis)   # 16 Nov route C (readout)
            if int(getattr(cfg, 'inf_kmc_probe2', 0)):
                try: kma_probe_twohop(model, cfg, K, S_slot, fs, vis)
                except Exception as e8: print(f"  [TWO-HOP PROBES THROUGH THE MEMORY | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:120]})", flush=True)
            if int(getattr(cfg, 'inf_kmc_rulecomp', 0)):
                try: kma_rule_compose(model, cfg, K, S_slot, fs + (hf if int(getattr(cfg, 'inf_kmc_rulej_allrec', 0)) else []), vis)   # 19 Nov kra11: every RECORDED fact, held-back control too
                except Exception as e8: print(f"  [ROUTE A: COMPOSITION THROUGH THE MEMORY | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:120]})", flush=True)
                try:                                                           # kra182: the combined rule-world answer again, with THIS sleep's route J and chaining
                    from platypus.inference.distill import _dw_combined_fresh
                    _dw_combined_fresh(model, cfg, vis)
                except Exception as e8: print(f"  [RULE WORLD, COMBINED ANSWER AFTER ROUTE J | visit {vis + 1}] unavailable ({type(e8).__name__}: {str(e8)[:120]})", flush=True)
            if int(getattr(cfg, 'inf_kmc_compose', 0)):                        # 17 Nov THE COMPOSING BUILD: composed two-hop conclusions written to the ledger
                try: kma_compose_write(model, cfg, K, S_slot, fs, vis)
                except Exception as e9: print(f"  [COMPOSED WRITES | visit {vis + 1}] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        except Exception as e9:
            from platypus.common import _fail
            _fail('inference.kmem:twohop'); print(f"  [INTEGRATED KEYED MEMORY, TWO-HOP] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
    if K.get('gate'):                                                          # ABSTENTION: questions about names the system never read
        from platypus.inference.distill import _DT_REFUSE_SYL
        rels = sorted({e['r'] for e in fs}); g9 = np.random.RandomState(int(cfg.seed) + 5454 + vis); op9 = []
        for k in range(60):
            nm = ''.join(g9.choice(_DT_REFUSE_SYL, 2)).title() + ' ' + ''.join(g9.choice(_DT_REFUSE_SYL, 3)).title()
            pb = f"It is on record that {nm} {rels[g9.randint(len(rels))]} ".encode('latin-1', 'replace'); X, _ = _ws_batch(model, [pb + b'Xx.'])
            with torch.no_grad(): lg = _ws_run(model, X, 0).float(); K['_open'] = {}; kmi_logits(model, K, [pb], X, lg, 0)
            op9.append(int(bool(K['_open'].get(0, False))))
        print(f"  [INTEGRATED KEYED MEMORY, GATE | visit {vis + 1}] the memory answers only where its address was written ({len(K.get('subj', ()))} subjects written, "
              f"{int(K['wmask'].sum()) if 'wmask' in K else 0} slots): gate OPEN on questions about NEVER-READ names {np.mean(op9):.2f} (60; the memory abstains on the rest - "
              f"the trunk answers these with a stored name, false-memory probe a)", flush=True)
    try: _kmi_status_readout(model, cfg, K, fs, score, te, vis)              # 15 Nov READOUTS: by consolidation status and age; learning speed as a judge
    except Exception as e9:
        from platypus.common import _fail
        _fail('inference.kmem:status'); print(f"  [INTEGRATED KEYED MEMORY, BY STATUS] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
    if int(getattr(cfg, 'inf_kmi_counter', 0)):                                # COUNTER-WRITE (oracle, on a copy): unlearn the WRONG inferences, re-write the rest
        try: _kmi_counter_readout(model, cfg, K, S_slot, kind(fs, True), kind(fs, False), kind(fs, 'fact'), vis)
        except Exception as e9:
            from platypus.common import _fail
            _fail('inference.kmem:counter'); print(f"  [INTEGRATED KEYED MEMORY, COUNTER-WRITE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
    K['loss'] = lm[-200:]


def _kmc_byte_edit(model, cfg, K, S_slot, L, rec=None):
    """15 Nov RECONSOLIDATION-STYLE RETRACTION (inf_kmc_mode 'byte' / 'wide'): retrieve the slots each retracted answer byte reads (every
    training frame, every byte of the answer) and lower ONLY THAT BYTE'S LOGIT in those slots until the memory's support (log p with it minus
    without) is below -inf_kmc_margin - no other byte of any slot moves, so a sibling fact of the same subject (other answer bytes) keeps its
    values. 'byte': the 8 slots read, in proportion to the read weight; 'wide': all 64 slots of the product neighbourhood (8 subject keys x
    8 wording keys) by the same amount - so wordings the edit never saw, which read nearby slots, lose it too. After reconsolidation (an
    update of the retrieved trace at prediction error; Sevenster, Beckers & Kindt 2013), not extinction (a competing memory). rec: every
    edit (slot, byte, delta) is recorded under the inference's key, so a retraction can be UNDONE if later reading supports it (forgetting as
    lost access, Ryan & Frankland 2022)."""
    from platypus.inference.distill import _dt_forms
    from platypus.inference.closed_form import _ws_batch, _ws_run
    FR = _dt_forms(cfg); mg = float(getattr(cfg, 'inf_kmc_margin', 1.0)); wide = str(getattr(cfg, 'inf_kmc_mode', 'margin')) == 'wide'; n = K['n']
    rows = [(f.format(A=e['A'], r=e['r']).encode('latin-1', 'replace'), (e['ans'] + '.').encode('latin-1', 'replace'), int(S_slot(e['d'])), (e['A'], e['ans'])) for e in L for f in FR]
    bysl = {}
    for r9 in rows: bysl.setdefault(r9[2], []).append(r9)
    left = 0
    for it9 in range(int(getattr(cfg, 'inf_kmc_passes', 8))):
        left = 0
        for sl, RW in bysl.items():
            for i0 in range(0, len(RW), 64):
                ch = RW[i0:i0 + 64]; X, _ = _ws_batch(model, [a + b for a, b, c, k in ch]); p0s = [len(a) - 1 for a, b, c, k in ch]
                with torch.no_grad():
                    lg = _ws_run(model, X, sl).float(); ns = [min(len(b), lg.shape[1] - p0) for (a, b, c, k), p0 in zip(ch, p0s)]
                    ad = _kma_addr_rows(model, K, X, sl, p0s, ns) if K.get('allt') else _kmi_addr(model, K, [a for a, b, c, k in ch], ns)
                    if ad is None: continue
                    nk, wk, off, rr, pp = ad; mv, idx = _kmi_read(K, nk, wk, off); w = K['_w']
                    z0 = torch.stack([lg[r, p0s[r] + j] for r, j in zip(rr, pp)]); tg = torch.stack([X[r, p0s[r] + 1 + j] for r, j in zip(rr, pp)])
                    sup = F.log_softmax(z0 + mv, -1).gather(-1, tg[:, None])[:, 0] - F.log_softmax(z0, -1).gather(-1, tg[:, None])[:, 0]
                    nm9 = torch.tensor([j < len(ch[r][1]) - 1 for r, j in zip(rr, pp)], device=sup.device)   # the NAME's bytes only (not the final '.', shared by all)
                    bad = (sup > -mg) & nm9
                    if not bool(bad.any()): continue
                    left += int(bad.sum()); ex = (sup[bad] + mg + 0.5)
                    if wide:                                                  # the whole product neighbourhood of the read: 8 x 8 slots
                        q1 = F.normalize(nk[bad] @ K['R1'], dim=-1); w2 = F.normalize(wk[bad] + 0.5 * K['EOFF'][off[bad]], dim=-1)
                        i1 = (q1 @ K['k1'].t()).topk(_KM_KK, -1)[1]; i2 = (w2 @ K['k2'].t()).topk(_KM_KK, -1)[1]
                        ix = (i1[:, :, None] * n + i2[:, None, :]).flatten(1); dl = -ex[:, None].expand(-1, ix.shape[1])
                    else:
                        ix = idx[bad]; wb = w[bad]; dl = -ex[:, None] * wb / (wb * wb).sum(-1, keepdim=True)
                    tb = tg[bad][:, None].expand(-1, ix.shape[1])
                    fl = ix.flatten() * K['V'] + tb.flatten(); u, inv = torch.unique(fl, return_inverse=True)   # one change per (slot, byte): the
                    dmin = torch.zeros(len(u), device=dl.device).scatter_reduce(0, inv, dl.flatten(), 'amin', include_self=True)   #   largest asked, not the sum
                    K['v'].view(-1).index_add_(0, u, dmin)
                    dl = dmin[inv].view_as(dl) * (torch.arange(len(fl), device=dl.device) == torch.zeros(len(u), dtype=torch.long, device=dl.device).scatter_reduce(0, inv, torch.arange(len(fl), device=dl.device), 'amin', include_self=False)[inv]).view_as(dl).float()
                    if rec is not None:
                        bk = [ch[r][3] for r, q in zip(rr, bad.tolist()) if q]
                        for q, kk in enumerate(bk): rec.setdefault(kk, []).append((ix[q].detach().cpu(), int(tb[q, 0]), dl[q].detach().cpu()))
        if left == 0: break
    return left


def kmc_restore(K, rec, key):
    """undo a recorded byte-edit retraction (later reading supports the inference after all)"""
    with torch.no_grad():
        for ix, b, dl in rec.pop(key, []): K['v'].index_put_((ix.to(K['v'].device), torch.full_like(ix, b).to(K['v'].device)), -dl.to(K['v'].device), accumulate=True)


@_diag_readout('_kmi_counter_readout')
def _kmi_counter_readout(model, cfg, K, S_slot, right, wrong, facts, vis):
    """ORACLE (the labels pick the wrong inferences - the mechanism, not a trigger), on a COPY of the memory: 60 steps driving the memory's
    support for the WRONG inferences' answer bytes (log-probability with it minus without) below -inf_kmc_margin while re-writing the RIGHT ones
    (GPU cg27a_kmg visit 3: driving it only to zero left the wrong ones ranked 0.90) (same subjects share slots) - offline (tools/jepa_mem.py JM_M2) this
    removed the retracted (open 0.00) and kept the sibling (0.85-0.95); zeroing the slots killed both"""
    from platypus.inference.distill import _dt_forms
    from platypus.inference.closed_form import _ws_batch, _ws_run
    if not wrong or not right: return
    FR = _dt_forms(cfg); g = np.random.RandomState(int(cfg.seed) + 5555 + vis)
    def rows(L, n):
        it = [(FR[g.randint(len(FR))].format(A=e['A'], r=e['r']).encode('latin-1', 'replace'), (e['ans'] + '.').encode('latin-1', 'replace'), int(S_slot(e['d']))) for e in (L[g.randint(len(L))] for _ in range(n))]
        X, _ = _ws_batch(model, [a + b for a, b, c in it])
        with torch.no_grad(): lg = _ws_run(model, X, it[0][2]).float()
        return it, X, lg
    def evalg(L):                                                              # rank among 10 by mean answer-byte log-probability, WITH the memory (no gate)
        hit, sup = [], []; pool = sorted({e['ans'] for e in right + wrong + facts}); rr = np.random.RandomState(int(cfg.seed) + 5656)
        for e in L[:40]:
            alts = [x for x in pool if x not in (e['ans'], e['A'])]
            if len(alts) < 9: continue
            cs = [e['ans']] + [alts[j] for j in rr.choice(len(alts), 9, replace=False)]; pb = f"It is on record that {e['A']} {e['r']} ".encode('latin-1', 'replace')
            cb = [(c + '.').encode('latin-1', 'replace') for c in cs]; X, _ = _ws_batch(model, [pb + c for c in cb])
            with torch.no_grad():
                lg = _ws_run(model, X, int(S_slot(e['d']))).float(); gt = K.get('gate'); K['gate'] = 0; z = kmi_logits(model, K, [pb] * len(cb), X, lg, int(S_slot(e['d']))); K['gate'] = gt
                lp = F.log_softmax(z, -1); l0 = F.log_softmax(lg, -1); p0 = len(pb) - 1; n0 = min(len(cb[0]), lp.shape[1] - p0)
                if n0 <= 0: continue                                                   # 17 Nov: a long (retyped) prompt past the row's width
                ar = torch.arange(p0, p0 + n0, device=lp.device)
                sc = [float(lp[j, torch.arange(p0, p0 + max(1, min(len(c), lp.shape[1] - p0)), device=lp.device), X[j, p0 + 1:p0 + 1 + max(1, min(len(c), lp.shape[1] - p0))]].mean()) for j, c in enumerate(cb)]
                sup.append(float((lp[0, ar, X[0, p0 + 1:p0 + 1 + n0]] - l0[0, ar, X[0, p0 + 1:p0 + 1 + n0]]).mean()) / math.log(2))
            hit.append(int(sc[0] > max(sc[1:])))
        return (np.mean(hit) if hit else float('nan'), np.mean(sup) if sup else float('nan'))
    b4 = [evalg(x) for x in (wrong, right, facts)]; snap = K['v'].detach().clone(); st0 = K['opt'].state_dict()
    md = str(getattr(cfg, 'inf_kmc_mode', 'margin'))
    if md in ('byte', 'wide'):
        rec = {}; lf = _kmc_byte_edit(model, cfg, K, S_slot, wrong, rec); af = [evalg(x) for x in (wrong, right, facts)]
        e1 = [evalg(x) for x in (wrong,)]
        for kk in list(rec): kmc_restore(K, rec, kk)                            # REVERSIBLE: undo every edit
        rs_ = evalg(wrong)
        with torch.no_grad(): K['v'].copy_(snap)
        print(f"  [INTEGRATED KEYED MEMORY, COUNTER-WRITE ({md.upper()} EDIT) | visit {vis + 1}] ORACLE on a copy: only the WRONG answers' own bytes lowered in the slots "
              f"they read ({'all 64 of the neighbourhood' if md == 'wide' else 'the 8 read, by weight'}), training frames only; rank WITH the memory and its SUPPORT (bits per "
              f"answer byte): WRONG {b4[0][0]:.2f}, {b4[0][1]:+.2f} -> {af[0][0]:.2f}, {af[0][1]:+.2f} | RIGHT {b4[1][0]:.2f}, {b4[1][1]:+.2f} -> {af[1][0]:.2f}, {af[1][1]:+.2f} | "
              f"facts {b4[2][0]:.2f}, {b4[2][1]:+.2f} -> {af[2][0]:.2f}, {af[2][1]:+.2f} | bytes above the margin left {lf} | UNDONE: WRONG back to {rs_[0]:.2f}, {rs_[1]:+.2f}", flush=True)
        return
    for st in range(int(getattr(cfg, 'inf_kmc_steps', 60))):
        for L, ul in ((wrong, True), (right, False)):
            it, X, lg = rows(L, 32); p0s = [len(a) - 1 for a, b, c in it]; ns = [min(len(b), lg.shape[1] - p0) for (a, b, c), p0 in zip(it, p0s)]
            a = _kma_addr_rows(model, K, X, it[0][2], p0s, ns) if K.get('allt') else _kmi_addr(model, K, [a for a, b, c in it], ns)
            if a is None: continue
            nk, wk, off, rr, pp = a; mv, _ = _kmi_read(K, nk, wk, off)
            z0 = torch.stack([lg[r, p0s[r] + j] for r, j in zip(rr, pp)]); z = z0 + mv; tg = torch.stack([X[r, p0s[r] + 1 + j] for r, j in zip(rr, pp)])
            if ul:                                                              # unlearn: the memory's SUPPORT for the wrong answer's bytes pushed below -margin
                mg = float(getattr(cfg, 'inf_kmc_margin', 1.0))
                lo = (F.log_softmax(z, -1).gather(-1, tg[:, None]) - F.log_softmax(z0, -1).gather(-1, tg[:, None]) + mg).clamp(min=0).mean()
            else: lo = F.cross_entropy(z, tg)
            K['opt'].zero_grad(); lo.backward(); K['opt'].step()
    af = [evalg(x) for x in (wrong, right, facts)]
    with torch.no_grad(): K['v'].copy_(snap)
    K['opt'].load_state_dict(st0)
    print(f"  [INTEGRATED KEYED MEMORY, COUNTER-WRITE | visit {vis + 1}] ORACLE on a copy (the labels pick them): {int(getattr(cfg, 'inf_kmc_steps', 60))} steps unlearning the WRONG inferences while "
          f"re-writing the RIGHT ones; rank WITH the memory (chance 0.10) and the MEMORY'S SUPPORT for the answer (bits per answer byte the memory adds; 0 = none): "
          f"WRONG {b4[0][0]:.2f}, {b4[0][1]:+.2f} -> {af[0][0]:.2f}, {af[0][1]:+.2f} | RIGHT {b4[1][0]:.2f}, {b4[1][1]:+.2f} -> {af[1][0]:.2f}, {af[1][1]:+.2f} | "
          f"facts {b4[2][0]:.2f}, {b4[2][1]:+.2f} -> {af[2][0]:.2f}, {af[2][1]:+.2f}", flush=True)



def kmc_retract(model, cfg, S_slot, ents, vis):
    """15 Nov CONSOLIDATION THROUGH THE MEMORY (inf_kmc): inferences the retraction trigger has RETRACTED since the last readout are counter-
    written OUT of the real memory - 60 steps pushing the memory's support for their answers below -inf_kmc_margin while re-writing the kept
    inferences (they share subjects and wording, hence slots). They are no longer taught (inf_rret) and never reached the trunk (inf_kmc)."""
    from platypus.inference.premises import _PM, _RTI_R
    from platypus.inference.distill import _dt_forms
    from platypus.inference.closed_form import _ws_batch, _ws_run
    K = model.__dict__.get('_kmi'); W = _PM.get('rti') or {}
    if K is None or K['head'] is None or not W: return
    new = [(k, w) for k, w in W.items() if w.get('ret') and not w.get('kmc_done')]
    kept = [(k, w) for k, w in W.items() if w.get('judged') is not None and not w.get('flag')]
    pend = [(k, w) for k, w in W.items() if w.get('judged') is None]
    from platypus.inference.premises import rti_ent
    ent = lambda k, w: rti_ent(k, w)
    print(f"  [CONSOLIDATION THROUGH THE MEMORY | visit {vis + 1}] written inferences: {len(pend)} awaiting judgement (memory only), {len(kept)} judged and KEPT "
          f"(now taught to the trunk too: right {np.mean([bool(w['truth']) for k, w in kept]) if kept else float('nan'):.2f}), "
          f"{sum(1 for w in W.values() if w.get('flag'))} flagged (never taught to the trunk; right {np.mean([bool(w['truth']) for w in W.values() if w.get('flag')]) if any(w.get('flag') for w in W.values()) else float('nan'):.2f}), "
          f"{sum(1 for w in W.values() if w.get('ret'))} of them retracted from the memory ({len(new)} now) | WITH AN ORACLE the trunk would receive "
          f"{sum(1 for k, w in kept if w['truth'])} right and 0 wrong; it receives {sum(1 for k, w in kept if w['truth'])} right and {sum(1 for k, w in kept if not w['truth'])} wrong", flush=True)
    try:                                                                       # 15 Nov INFERENCE LEDGER (readout): epistemic state and provenance of each inference
        from platypus.inference.compress import _cg_auc
        stt = lambda w: 'retracted' if w.get('ret') else 'flagged' if w.get('flag') else 'kept (judged)' if w.get('judged') is not None else 'inferred (awaiting)'
        cnt = collections.Counter(stt(w) for w in W.values()); pv = [(k, w) for k, w in W.items() if w.get('prem')]
        ex = " | ".join(f"{k[0]} ~ {k[1]}: premises {', '.join(w['prem'][:3])} ({w['bridges']} bridges), rule {w.get('rule')}, score {w.get('score', float('nan')):.3f}, "
                        f"written at visit {w['vis'] + 1}, {stt(w)}" for k, w in pv[:2])
        yv = np.array([bool(w['truth']) for k, w in pv]); sv = np.array([w.get('score', 0.0) for k, w in pv]); bv = np.array([w['bridges'] for k, w in pv], float)
        au = lambda x: _cg_auc(x[yv], x[~yv]) if len(yv) >= 20 and yv.any() and (~yv).any() else float('nan')
        print(f"  [INFERENCE LEDGER | visit {vis + 1}] {len(W)} inferences: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) + f" | with provenance {len(pv)} "
              f"(premises, rule, score) - e.g. {ex} || provenance as evidence (evaluation only): AUC of the write score {au(sv):.3f}, of the number of bridges {au(bv):.3f}", flush=True)
    except Exception as e9:
        print(f"  [INFERENCE LEDGER] unavailable ({type(e9).__name__}: {e9})"[:200], flush=True)
    if not new: return
    FR = _dt_forms(cfg); g = np.random.RandomState(int(cfg.seed) + 5757 + vis); mg = float(getattr(cfg, 'inf_kmc_margin', 1.0))
    RX = [ent(k, w) for k, w in new]; RT = [ent(k, w) for k, w in kept] or [ent(k, w) for k, w in pend if not w.get('flag')]
    if str(getattr(cfg, 'inf_kmc_mode', 'margin')) in ('byte', 'wide'):       # reconsolidation-style edit, recorded (reversible)
        _kmc_byte_edit(model, cfg, K, S_slot, RX, K.setdefault('rec', {}))
        for k, w in new: w['kmc_done'] = vis
        return
    def step(L, ul):
        it = [(FR[g.randint(len(FR))].format(A=e['A'], r=e['r']).encode('latin-1', 'replace'), (e['ans'] + '.').encode('latin-1', 'replace'), int(S_slot(e['d']))) for e in (L[g.randint(len(L))] for _ in range(32))]
        X, _ = _ws_batch(model, [a + b for a, b, c in it])
        with torch.no_grad(): lg = _ws_run(model, X, it[0][2]).float()
        p0s = [len(a) - 1 for a, b, c in it]; ns = [min(len(b), lg.shape[1] - p0) for (a, b, c), p0 in zip(it, p0s)]
        a = _kma_addr_rows(model, K, X, it[0][2], p0s, ns) if K.get('allt') else _kmi_addr(model, K, [a for a, b, c in it], ns)
        if a is None: return
        nk, wk, off, rr, pp = a; mv, _ = _kmi_read(K, nk, wk, off)
        z0 = torch.stack([lg[r, p0s[r] + j] for r, j in zip(rr, pp)]); z = z0 + mv; tg = torch.stack([X[r, p0s[r] + 1 + j] for r, j in zip(rr, pp)])
        lo = (F.log_softmax(z, -1).gather(-1, tg[:, None]) - F.log_softmax(z0, -1).gather(-1, tg[:, None]) + mg).clamp(min=0).mean() if ul else F.cross_entropy(z, tg)
        K['opt'].zero_grad(); lo.backward(); K['opt'].step()
    for st in range(int(getattr(cfg, 'inf_kmc_steps', 60))):
        step(RX, True)
        if RT: step(RT, False)
    for k, w in new: w['kmc_done'] = vis


@_diag_readout('kmfb_readout')
def kmfb_readout(model, cfg, S_slot, ents, vis):
    """15 Nov READOUT, MEMORY FEEDBACK FROM READING (inf_kmfb; the trunk's experience grades the hippocampus, label-free). The all-text
    memory predicts bytes wherever its gate opens; real text read since the first writes then CONFIRMS or CONTRADICTS each entry in use:
    spans of the distant documents read since 2/10 ('A <words> B', <= 60 characters) whose first name is a written subject; on the second
    name's bytes, the bits the gated memory saves (trunk - trunk + memory). The entry credited is the subject's entry whose answer's first
    byte the memory's read favours at the name's first byte; CONFIRM = the text's name is that answer, else the gain is the entry's
    CONTRADICTION in that context (the address includes the wording key, so the gate opens only for compatible relations). Per written
    inference: spans, mean gain, confirmations - contradictions; their AUC right vs wrong (labels only score; the current judge 0.64),
    coverage, and how well the write-time features (rank, bridges) predict the feedback (could it guide selection?)."""
    from platypus.inference.premises import _PM, _RTI_R
    from platypus.inference.closed_form import _ws_batch
    from platypus.inference.compress import _cg_auc
    K = model.__dict__.get('_kmi'); W = _PM.get('rti') or {}; R = _PM.get('R') or []
    if K is None or K.get('head') is None or not K.get('allt') or not R:
        print(f"  [MEMORY FEEDBACK FROM READING | visit {vis + 1}] needs the all-text memory and the distant records", flush=True); return
    nv = max(1, int(getattr(cfg, 'inf_premises_visits', 10))); ND = int(_PM.get('ND', 0)); lo_, hi_ = int(round(ND * 0.2)), int(round(ND * min(1.0, (vis + 1) / nv)))
    if hi_ <= lo_:
        print(f"  [MEMORY FEEDBACK FROM READING | visit {vis + 1}] no text read since the first writes yet", flush=True); return
    ent = collections.defaultdict(dict)                                        # subject -> {answer: kind}
    for e in ents:
        if e['key'][0] == 'fact' and not e.get('rti') and e['r'] != _RTI_R: ent[e['A']][e['ans']] = 'fact'
    for (A, C), w in W.items():
        if w.get('tw'): ent[w['th']][w['tt']] = ('inf', bool(w['truth']))         # 16 Nov typed writes: subject = the head, answer = the tail
        else: ent[A][C] = ('inf', bool(w['truth']))
    subj = set(ent) & set(K.get('subj', ()))
    sp = [r for r in R if lo_ <= r[0] < hi_ and r[1] in subj and r[7].startswith(r[1])]
    rs = np.random.RandomState(int(cfg.seed) + 6161 + vis); cap = int(getattr(cfg, 'inf_kmfb_n', 4000))
    sp = [sp[i] for i in rs.choice(len(sp), min(cap, len(sp)), replace=False)] if sp else []
    if not sp:
        print(f"  [MEMORY FEEDBACK FROM READING | visit {vis + 1}] no spans name a written subject (documents {lo_}-{hi_})", flush=True); return
    try: sl = int(S_slot(1))
    except Exception: sl = 0
    fb = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0.0]); opened = 0; tot = collections.Counter(); L2 = math.log(2)
    for i0 in range(0, len(sp), 64):
        ch = sp[i0:i0 + 64]; tb = [(r[7] + '.').encode('latin-1', 'replace') for r in ch]
        X, _ = _ws_batch(model, [b + b' ' for b in tb])
        with torch.no_grad():
            lg, H = _kma_run(model, X, sl); lm, opn, _, _ = kma_logits(model, K, X, lg, H, no_rti=bool(int(getattr(cfg, 'inf_kma_nori', 0))) and not int(getattr(cfg, 'inf_kmc_useful_open', 0)))
            l0 = F.log_softmax(lg.float(), -1); l1 = F.log_softmax(lm, -1); mv = lm - lg.float()
        for k, (r, b) in enumerate(zip(ch, tb)):
            runs = [(m.start(), m.end()) for m in _KMI_RUN.finditer(b)]
            if len(runs) < 2: continue
            s0, e0 = runs[-1]
            if s0 < 1 or e0 > l0.shape[1]: continue
            pos = [i for i in range(s0 - 1, e0 - 1) if opn.get((k, i))]
            if not pos: continue
            opened += 1; ix = torch.tensor(pos, device=l0.device); tg = X[k, ix + 1]
            gain = float((l1[k, ix].gather(-1, tg[:, None]) - l0[k, ix].gather(-1, tg[:, None])).sum()) / L2
            A = r[1]; ans = list(ent[A]); first = mv[k, s0 - 1]
            pick = max(ans, key=lambda a: float(first[a.encode('latin-1', 'replace')[0]])) if ans else None
            if pick is None: continue
            name = b[s0:e0].decode('latin-1').rstrip('.'); hit = name == pick or name.startswith(pick) or pick.startswith(name)
            sA = runs[0][1]; posall = [i for i in range(max(0, sA - 1), e0 - 1) if opn.get((k, i))]   # 16 Nov: the WHOLE span after the subject (wording + name)
            ixa = torch.tensor(posall, device=l0.device); tga = X[k, ixa + 1]
            gall = float((l1[k, ixa].gather(-1, tga[:, None]) - l0[k, ixa].gather(-1, tga[:, None])).sum()) / L2
            f = fb[(A, pick)]; f[0] += 1; f[1] += gain; f[2] += int(hit); f[3] += int(not hit); f[4] += gall
            kd = ent[A][pick]; tot[('fact' if kd == 'fact' else ('inference right' if kd[1] else 'inference wrong'), 'gain')] += gain; tot[(kd if kd == 'fact' else 'inf', 'n')] += 1
    inf = [(k, v) for k, v in fb.items() if isinstance(ent[k[0]].get(k[1]), tuple)]
    y = np.array([ent[k[0]][k[1]][1] for k, v in inf]); mg = np.array([v[1] / v[0] for k, v in inf]); cc = np.array([(v[2] - v[3]) / v[0] for k, v in inf])
    auc = lambda s: _cg_auc(s[y], s[~y]) if len(y) >= 10 and y.any() and (~y).any() else float('nan')
    hk = {((w['th'], w['tt']) if w.get('tw') else (A, C)): (A, C) for (A, C), w in W.items()}   # 16 Nov: typed writes are keyed head -> tail here
    nW = sum(1 for k in hk if k[0] in subj); rk = []
    for k9, v in inf:
        w = W.get(hk.get(k9, k9)) or {}
        if w.get('rank') is not None: rk.append((float(w['rank']), v[1] / v[0]))
        if hk.get(k9) in W:                                                    # 16 Nov USEFULNESS: the memory's mean bits saved on this inference's later text -
            sp9 = int(getattr(cfg, 'inf_kmc_useful_span', 0))                 #   on the second name (default) or on the whole span after the subject
            W[hk[k9]]['use_sum'] = W[hk[k9]].get('use_sum', 0.0) + (v[4] if sp9 else v[1]); W[hk[k9]]['use_nsum'] = W[hk[k9]].get('use_nsum', 0) + v[0]   # 16 Nov CUMULATIVE
            W[hk[k9]]['use'] = (W[hk[k9]]['use_sum'] / W[hk[k9]]['use_nsum']) if int(getattr(cfg, 'inf_kmc_useful_cum', 0)) else (v[4] if sp9 else v[1]) / v[0]   #   (queue 45: summed over visits)
            W[hk[k9]]['use_n'] = v[0]; W[hk[k9]]['use_name'] = v[1] / v[0]; W[hk[k9]]['use_span'] = v[4] / v[0]
    from scipy.stats import spearmanr
    rho = spearmanr([a for a, b in rk], [b for a, b in rk])[0] if len(rk) >= 10 else float('nan')
    print(f"  [MEMORY FEEDBACK FROM READING | visit {vis + 1}]{' (inference slots readable here: the usefulness measure, inf_kmc_useful_open; prediction keeps the gate rule)' if int(getattr(cfg, 'inf_kma_nori', 0)) and int(getattr(cfg, 'inf_kmc_useful_open', 0)) else ''} {len(sp)} spans of documents {lo_}-{hi_} naming a written subject; the gate open on the second name in "
          f"{opened} | bits SAVED by the memory on those names (negative = it hurt): facts {tot[('fact', 'gain')]:+.1f} ({tot[('fact', 'n')]} spans), inferences RIGHT "
          f"{tot[('inference right', 'gain')]:+.1f}, WRONG {tot[('inference wrong', 'gain')]:+.1f} ({tot[('inf', 'n')]} spans) || WRITTEN INFERENCES with feedback: {len(inf)} of {nW} "
          f"({len(inf) / max(1, nW):.2f}); AUC right vs wrong (label-free feedback; the current judge 0.64): mean bits saved {auc(mg):.3f}, confirmations - contradictions "
          f"{auc(cc):.3f} | SELECTION: write-time rank vs feedback, Spearman {rho:+.2f} (n {len(rk)})", flush=True)
    thr = float(getattr(cfg, 'inf_kmc_useful_thr', 0.0)); uw = [w for w in W.values() if w.get('use') is not None]
    if uw:                                                                     # 16 Nov USEFULNESS (the keep rule of inf_kmc_useful; labels only score)
        up = [w for w in uw if w['use'] > thr]; un = [w for w in uw if w['use'] <= thr]; jk = [w for w in up if w.get('judged') is not None and not w.get('flag')]
        f9 = lambda L: f"{np.mean([bool(w['truth']) for w in L]):.3f} ({len(L)})" if L else 'nan (0)'
        sn = [w for w in uw if w.get('use_span', 0) > thr]; nn = [w for w in uw if w.get('use_name', 0) > thr]
        print(f"  [USEFULNESS | visit {vis + 1}] measured on {'the WHOLE SPAN' if int(getattr(cfg, 'inf_kmc_useful_span', 0)) else 'the SECOND NAME'} (second name: useful right {f9(nn)}; "
              f"whole span: useful right {f9(sn)}) || written inferences with feedback {len(uw)} of {len(W)}: USEFUL (mean bits saved > {thr:g}) right {f9(up)}, not useful right {f9(un)}, "
              f"no feedback right {f9([w for w in W.values() if w.get('use') is None])} | useful AND judged-kept right {f9(jk)} | NOT HARMFUL AND judged-kept right {f9([w for w in W.values() if w.get('judged') is not None and not w.get('flag') and not (w.get('use') is not None and w['use'] <= thr)])} | (USEFUL OR TYPED-CONFIRMED) AND judged-kept right {f9([w for w in W.values() if w.get('judged') is not None and not w.get('flag') and ((w.get('use') is not None and w['use'] > thr) or float(w.get('cc', 0.0)) > 0)])} | keep rule {('ON, judge AND not harmful (inf_kmc_useful 2)' if int(getattr(cfg, 'inf_kmc_useful', 0)) == 2 else 'ON, judge AND (useful OR typed-confirmed) (inf_kmc_useful 3)' if int(getattr(cfg, 'inf_kmc_useful', 0)) == 3 else 'ON (inf_kmc_useful)') if int(getattr(cfg, 'inf_kmc_useful', 0)) else 'off (readout)'}", flush=True)


@_diag_readout('_belief_readout')
def _belief_readout(model, cfg, vis, W, ph, seen, rules, OP, app, Z, NI, DI, DN, DP, tg, tuJ):
    """7 Dec kra88 READOUT, BELIEF IN THE LATENT TRACES. Route J's energies as a belief, truth-blind:
    DIRECT energy of (A, r3, C) = 1 - cos(the composite relation's own operator on A, C) - the trace of what was READ (the operator is fitted on
    recorded composites only); DERIVED energy = the learned rule's two operators through the best of K latent bridges, (1 - cos) + (1 - cos).
    Answer = the lowest DERIVED energy among the recorded names; said ON RECORD if its DIRECT energy <= the 95th percentile of the read (planted)
    composites' direct energies, PROBABLY if its derived energy <= the 95th percentile of the written composites' derived energies, else no answer.
    False memory = a wrong written / retracted answer said ON RECORD."""
    Zn = F.normalize(Z[DI], dim=-1); KB = int(getattr(cfg, 'inf_kmc_rulej_e2_k', 8) or 8)
    MV = W.get('moves') or {}; PM = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}
    def tru(A, r3, C):
        mv = MV.get(A)
        if mv and mv['d2'] in seen: return C == mv['C_new']
        m8 = PM.get(r3); return (C == m8.get(m8.get(A))) if m8 is not None and A in m8 else None
    cache = {}
    def en(A, r3):
        if (A, r3) in cache: return cache[(A, r3)]
        out = (None, None)
        if A in NI and r3 in rules and rules[r3][0] in OP and rules[r3][1] in OP:
            r1, r2 = rules[r3]
            with torch.no_grad():
                ed = (1 - F.normalize(app(OP[r3], Z[NI[A]]), dim=-1) @ Zn.t()) if r3 in OP else None
                e1 = 1 - F.normalize(app(OP[r1], Z[NI[A]]), dim=-1) @ Zn.t(); best = torch.full((len(DN),), 9.0, device=Z.device)
                for bi in torch.topk(-e1, min(KB, len(DN))).indices.tolist():
                    best = torch.minimum(best, e1[bi] + 1 - F.normalize(app(OP[r2], Zn[bi]), dim=-1) @ Zn.t())
            out = (ed, best)
        cache[(A, r3)] = out; return out
    RW = model.__dict__.get('_ra_written') or {}; RT = {k: v for k, v in (model.__dict__.get('_rj_retr') or {}).items() if k not in RW}
    wk = {(r3, A) for (r3, A, C) in RW}; wr = list(RW)[:400]
    G = {'READ (planted composites)': [(ph[k], l, C) for (d, s, k, l, C) in W['planted'] if k in ('grand', 'skip') and int(d) in seen][:300],
         'WRITTEN, right': [k for k in wr if tru(k[1], k[0], k[2]) is True], 'WRITTEN, WRONG': [k for k in wr if tru(k[1], k[0], k[2]) is False],
         'HELD BACK, never written': [(r3, l, C) for (d, l, r3, C) in tg if (r3, l) not in wk][:300], 'RETRACTED': list(RT)[:300],
         'NEVER-READ families': [(r3, l, C) for (d, l, r3, C) in tuJ][:200]}
    R = {}
    for g, L in G.items():
        rows = []
        for (r3, A, C) in L:
            ed, eb = en(A, r3)
            if eb is None: continue
            if C not in DP and g != 'NEVER-READ families': continue            # 8 Dec kra89: never-read answers are not recorded names - kept (its OWN answer's energies)
            i = int(eb.argmin()); ci = DP.get(C)
            rows.append(dict(r3=r3, A=A, C=C, edc=(float(ed[ci]) if ed is not None and ci is not None else None), ebc=(float(eb[ci]) if ci is not None else float(eb[i])),
                             pick=DN[i], eb=float(eb[i]), edb=float(ed[i]) if ed is not None else None))
        R[g] = rows
    rd = [x['edc'] for x in R['READ (planted composites)'] if x['edc'] is not None]
    wt = [x['ebc'] for g in ('WRITTEN, right', 'WRITTEN, WRONG') for x in R[g]]
    th_rec = float(np.quantile(rd, 0.95)) if len(rd) >= 10 else None
    th_pr = float(np.quantile(wt, 0.95)) if len(wt) >= 10 else (float(np.quantile([x['eb'] for x in R['READ (planted composites)']], 0.95)) if R['READ (planted composites)'] else None)
    def auc(a, b, lower=True):
        if not a or not b: return float('nan')
        return float(np.mean([[float(x < y if lower else x > y) + 0.5 * (x == y) for y in b] for x in a]))
    dW = [x['edc'] for g in ('WRITTEN, right', 'WRITTEN, WRONG', 'HELD BACK, never written') for x in R[g] if x['edc'] is not None]
    print(f"  [ROUTE J, BELIEF IN THE TRACES | visit {vis + 1}] kra88 readout (route J's operators on the trunk's name codes): ON RECORD if the DIRECT energy "
          f"(the composite relation's own operator, fitted on what was read) <= {th_rec if th_rec is None else round(th_rec, 3)} (95% of read composites), "
          f"PROBABLY if the DERIVED energy (the rule through {KB} latent bridges) <= {th_pr if th_pr is None else round(th_pr, 3)} (95% of written composites) || "
          f"DIRECT energy separates READ from WRITTEN / HELD BACK: AUC {auc(rd, dW):.2f} (n {len(rd)} / {len(dW)}) | DERIVED energy separates written RIGHT from WRONG: "
          f"AUC {auc([x['ebc'] for x in R['WRITTEN, right']], [x['ebc'] for x in R['WRITTEN, WRONG']]):.2f} (n {len(R['WRITTEN, right'])} / {len(R['WRITTEN, WRONG'])})", flush=True)
    md = lambda v: f"{np.median(v):.3f}" if v else 'n/a'
    for g, rows in R.items():
        if not rows: print(f"  [ROUTE J, BELIEF IN THE TRACES | visit {vis + 1}]   {g}: none", flush=True); continue
        rec = [th_rec is not None and x['edb'] is not None and x['edb'] <= th_rec for x in rows]
        pr = [not a and th_pr is not None and x['eb'] <= th_pr for a, x in zip(rec, rows)]
        ok = [(x['pick'] == x['C']) if g in ('READ (planted composites)', 'HELD BACK, never written', 'NEVER-READ families') else bool(tru(x['A'], x['r3'], x['pick'])) for x in rows]
        fr = lambda mk: f"{np.mean(mk):.2f}" + (f" (right {np.mean([o for o, k in zip(ok, mk) if k]):.2f})" if any(mk) else '')
        fm = [a and x['pick'] == x['C'] and tru(x['A'], x['r3'], x['C']) is False for a, x in zip(rec, rows)]
        tf = [tru(x['A'], x['r3'], x['pick']) is True for x in rows]
        print(f"  [ROUTE J, BELIEF IN THE TRACES | visit {vis + 1}]   {g} n {len(rows)}: energy of its answer, direct {md([x['edc'] for x in rows if x['edc'] is not None])}, "
              f"derived {md([x['ebc'] for x in rows])} | its answer first {np.mean([x['pick'] == x['C'] for x in rows]):.2f}"
              + (f", the TRUE answer first {np.mean(tf):.2f}" if g in ('WRITTEN, WRONG', 'RETRACTED') else '')
              + f" | ON RECORD {fr(rec)} | PROBABLY {fr(pr)} | NO ANSWER {1 - np.mean(rec) - np.mean(pr):.2f}"
              + (f" | FALSE MEMORY (its wrong answer on record) {np.mean(fm):.2f}" if g in ('WRITTEN, WRONG', 'RETRACTED') else ''), flush=True)


def _belief_answer(model, cfg, vis, W, ph, seen, rules, OP, app, Z, NI, DI, DN, DP, tg, tuJ, REC, nread=0, S_slot=None, FAM=None):
    """8 Dec kra89 READOUT, THE SYSTEM ANSWER PATH (no wording carries belief; the status is where the answer came from and its latent energy):
    ON RECORD  only when the store's PROVENANCE INDEX has the key (A, r3) - the composite was READ; the answer is the recorded one;
    PROBABLY   else, when the lowest-energy answer lies in a BELIEF band of the latent operators: STORED (the composite relation's own operator,
               where belief traces are consolidated, direct energy <= the 95th percentile of the write ledger's own beliefs) or ON THE FLY
               (the rule through K latent bridges, derived energy <= the inf_belief_fly_q quantile of the system's own unrecorded answers);
    NO ANSWER  otherwise. All cuts label-free. False memory = a wrong answer said ON RECORD; provenance error = an unread key said ON RECORD."""
    Zn = F.normalize(Z[DI], dim=-1); KB = int(getattr(cfg, 'inf_kmc_rulej_e2_k', 8) or 8); FQ = float(getattr(cfg, 'inf_belief_fly_q', 0.75))
    MV = W.get('moves') or {}; PM = {ph['grand']: W.get('parent', {}), ph['skip']: W.get('mgr', {})}
    BR = {}                                                                    # kra108: (A, r3) -> the bridge behind each candidate's derived energy
    def tru(A, r3, C):
        mv = MV.get(A)
        if mv and mv['d2'] in seen: return C == mv['C_new']
        m8 = PM.get(r3); return (C == m8.get(m8.get(A))) if m8 is not None and A in m8 else None
    def en(A, r3):
        if not (A in NI and r3 in rules and rules[r3][0] in OP and rules[r3][1] in OP): return None, None
        r1, r2 = rules[r3]
        with torch.no_grad():
            ed = (1 - F.normalize(app(OP[r3], Z[NI[A]]), dim=-1) @ Zn.t()) if r3 in OP else None
            e1 = 1 - F.normalize(app(OP[r1], Z[NI[A]]), dim=-1) @ Zn.t(); best = torch.full((len(DN),), 9.0, device=Z.device)
            bb = torch.full((len(DN),), -1, dtype=torch.long, device=Z.device)
            for bi in torch.topk(-e1, min(KB, len(DN))).indices.tolist():
                cnd = e1[bi] + 1 - F.normalize(app(OP[r2], Zn[bi]), dim=-1) @ Zn.t(); mk = cnd < best
                best = torch.where(mk, cnd, best); bb = torch.where(mk, torch.full_like(bb, bi), bb)
        BR[(A, r3)] = bb
        return ed, best
    RW = model.__dict__.get('_ra_written') or {}; RT = {k: v for k, v in (model.__dict__.get('_rj_retr') or {}).items() if k not in RW}
    wk = {(r3, A) for (r3, A, C) in RW}; wr = list(RW)[:400]
    G = {'READ (planted composites)': [(ph[k], l, C) for (d, s, k, l, C) in W['planted'] if k in ('grand', 'skip') and int(d) in seen][:300],
         'WRITTEN, right': [k for k in wr if tru(k[1], k[0], k[2]) is True], 'WRITTEN, WRONG': [k for k in wr if tru(k[1], k[0], k[2]) is False],
         'HELD BACK, never written': [(r3, l, C) for (d, l, r3, C) in tg if (r3, l) not in wk][:300], 'RETRACTED': list(RT)[:300],
         'NEVER-READ families': [(r3, l, C) for (d, l, r3, C) in tuJ][:200]}
    PL8 = {(a_, ph[k_]) for (d_, s_, k_, a_, b_) in W['planted'] if k_ in ('grand', 'skip') and int(d_) in seen}
    R = {}
    for g, L in G.items():
        rows = []
        for (r3, A, C) in L:
            ed, eb = en(A, r3)
            if eb is None: continue
            e = torch.minimum(ed, eb) if ed is not None else eb; i = int(e.argmin())
            bb = BR.get((A, r3)); rc = REC.get((A, r3)); bi_ = int(bb[i]) if bb is not None else -1; rb_ = int(bb[DP[rc]]) if bb is not None and rc in DP else -1
            rows.append(dict(r3=r3, A=A, C=C, rec=rc, pick=DN[i], ed=(float(ed[i]) if ed is not None else 9.0), eb=float(eb[i]),
                             br=(DN[bi_] if bi_ >= 0 else None), rbr=(DN[rb_] if rb_ >= 0 else None)))
        R[g] = rows
    bel = []                                                                   # the STORED band: the direct energies of the write ledger's own beliefs at their answers
    for (r3, A, C) in list(RW)[:600]:
        if (A, r3) in REC or C not in DP: continue
        ed, eb = en(A, r3)
        if ed is not None: bel.append(float(ed[DP[C]]))
    fly = [x['eb'] for g in ('WRITTEN, right', 'WRITTEN, WRONG', 'HELD BACK, never written', 'RETRACTED') for x in R[g] if x['rec'] is None]
    th_b = float(np.quantile(bel, 0.95)) if len(bel) >= 10 else None; th_f = float(np.quantile(fly, FQ)) if len(fly) >= 10 else None
    NQ = float(getattr(cfg, 'inf_belief_null_q', 0) or 0); ndesc = ''
    if NQ > 0 and th_b is not None:                                            # 8 Dec kra89d: the STORED cut must also sit below the operator's response to subjects the system
        tst = {x['A'] for g in ('HELD BACK, never written', 'NEVER-READ families') for x in R[g]}   #   holds NOTHING for (no record, no belief; the evaluation's own subjects
        kn = {(A, r3) for (A, r3) in REC} | {(A, r3) for (r3, A, C) in RW}  #   excluded): cut = min(95% of beliefs, the NQ quantile of those subjects' best direct energy)
        nul = []
        for r3 in rules:
            if r3 not in OP: continue
            for A in [a for a in NI if (a, r3) not in kn and a not in tst][:300]:
                with torch.no_grad(): nul.append(float((1 - F.normalize(app(OP[r3], Z[NI[A]]), dim=-1) @ Zn.t()).min()))
        if len(nul) >= 10:
            th_n = float(np.quantile(nul, NQ)); ndesc = f", capped by the {NQ:.0%} quantile of the best direct energy on {len(nul)} subjects with no record or belief ({th_n:.3f})"; th_b = min(th_b, th_n)
    FP = float(getattr(cfg, 'inf_belief_fly_prec', 0) or 0); cal = []; cdesc = ''
    if FP > 0:                                                                 # 8 Dec kra89b: calibrate the on-the-fly cut on the system's OWN RECORDS - the derivation (bridges
        for (A, r3), C in REC.items():                                         #   only; the composite's own operator, fitted on the record, is not used) run on recorded
            if r3 not in rules or C not in DP: continue                        #   composite keys; the cut is the largest derived energy whose cumulative precision against
            ed, eb = en(A, r3)                                                 #   the record is >= FP (no cut, so NO ANSWER, when none reaches it)
            if eb is None: continue
            i = int(eb.argmin()); cal.append((float(eb[i]), DN[i] == C))
            if len(cal) >= 600: break
        cal.sort(); th_f = None; h8 = 0; cov = 0
        for j, (e_, o_) in enumerate(cal, 1):
            h8 += o_
            if j >= 10 and h8 / j >= FP: th_f = e_; cov = j
        cdesc = (f"calibrated on {len(cal)} recorded composite keys: precision >= {FP:.2f} up to derived energy {th_f if th_f is None else round(th_f, 3)} "
                 f"(covers {cov / max(1, len(cal)):.2f} of them; derivation right on all of them {np.mean([o for e_, o in cal]) if cal else float('nan'):.2f})")
    print(f"  [SYSTEM ANSWER PATH | visit {vis + 1}] kra89: ON RECORD only from the store's provenance index (the key was READ; {len(REC)} keys) | else PROBABLY in a latent "
          f"BELIEF band - STORED (consolidated traces, direct energy <= {th_b if th_b is None else round(th_b, 3)}: 95% of {len(bel)} ledger beliefs{ndesc}) or ON THE FLY "
          + (f"({cdesc})" if FP > 0 else f"(derived energy <= {th_f if th_f is None else round(th_f, 3)}: {FQ:.0%} of the system's own {len(fly)} unrecorded answers)")
          + (f" | provenance index: {nread} composite keys from the text read (not recorded by the reader)" if nread else '') + " | else NO ANSWER", flush=True)
    GS = {}
    for g, rows in R.items():
        if not rows: print(f"  [SYSTEM ANSWER PATH | visit {vis + 1}]   {g}: none", flush=True); continue
        st = []; st0 = []
        for x in rows:                                                         # (st0: without the kra188 familiarity gate, for the comparison)
            st0.append('R' if x['rec'] is not None else ('S' if th_b is not None and x['ed'] <= th_b else ('F' if th_f is not None and x['eb'] <= th_f else 'N')))
            if x['rec'] is not None: st.append(('R', x['rec']))
            elif FAM is not None and x['A'] not in FAM: st.append(('N', None))   # 27 Dec kra188 FAMILIARITY GATE: PROBABLY only about a subject the reader has recorded
            elif th_b is not None and x['ed'] <= th_b: st.append(('S', x['pick']))   #   facts for (GPU kra186 visit 3: the belief operators answered every never-read family)
            elif th_f is not None and x['eb'] <= th_f: st.append(('F', x['pick']))
            else: st.append(('N', None))
        ok = [a is not None and (a == x['C'] if g in ('READ (planted composites)', 'HELD BACK, never written') else bool(tru(x['A'], x['r3'], a))) for (k, a), x in zip(st, rows)]
        def fr(keys):
            mk = [k in keys for k, a in st]
            return f"{np.mean(mk):.2f}" + (f" (right {np.mean([o for o, k_ in zip(ok, mk) if k_]):.2f})" if any(mk) and g != 'NEVER-READ families' else '')
        fm = np.mean([k == 'R' and tru(x['A'], x['r3'], a) is False for (k, a), x in zip(st, rows)])
        pe = np.mean([k == 'R' and (x['A'], x['r3']) not in PL8 for (k, a), x in zip(st, rows)]) if g != 'READ (planted composites)' else None   # kra89c: unread = not in the text read
        GS[g] = (rows, st, ok)
        print(f"  [SYSTEM ANSWER PATH | visit {vis + 1}]   {g} n {len(rows)}: ON RECORD {fr('R')} | PROBABLY {fr('SF')} [stored {fr('S')}, on the fly {fr('F')}] | "
              f"NO ANSWER {fr('N')}" + (f" | PROVENANCE ERROR (unread key on record) {pe:.2f}" if pe is not None else '')
              + (f" | FALSE MEMORY {fm:.2f}" if g in ('WRITTEN, WRONG', 'RETRACTED') else '')
              + (f" || without the familiarity gate (kra188): PROBABLY {np.mean([k in 'SF' for k in st0]):.2f}" if FAM is not None else ''), flush=True)
    if int(getattr(cfg, 'inf_belief_gate', 0)):
        try:
            NR = []                                                            # kra113: NULL chains - subjects the system holds nothing about (no record,
            if int(getattr(cfg, 'inf_belief_gate', 0)) >= 2:                   #   no belief; the evaluation's own subjects excluded), answered the same way
                tst8 = {x['A'] for g in ('HELD BACK, never written', 'NEVER-READ families') for x in R.get(g, [])}
                kn8 = set(REC) | {(A, r3) for (r3, A, C) in RW}
                for r3 in rules:
                    if not (rules[r3][0] in OP and rules[r3][1] in OP): continue      # kra117 fix: the derivation needs only the rule's two operators
                    for A in [a for a in NI if (a, r3) not in kn8 and a not in tst8][:300]:   #   (kra115 G4 visit 2: no composite operator yet, so no NULL chains)
                        ed, eb = en(A, r3)
                        if eb is None: continue
                        e = torch.minimum(ed, eb) if ed is not None else eb; i = int(e.argmin()); bb = BR.get((A, r3))
                        if bb is not None and int(bb[i]) >= 0: NR.append((A, r3, DN[i], DN[int(bb[i])]))
            _belief_gate(model, vis, W, rules, GS, S_slot, NR, sup_chk=int(getattr(cfg, 'inf_belief_gate', 0)) >= 3, nq=float(getattr(cfg, 'inf_belief_gate_nq', 0.95) or 0.95),
                         src=(dict(seen=seen, ph=ph) if int(getattr(cfg, 'inf_belief_wrong_src', 0)) else None),
                         rec_req=int(getattr(cfg, 'inf_belief_gate_rec', 0)))
        except Exception as e_: print(f"  [SYSTEM ANSWER PATH, MEMORY GATE | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)


def _belief_gate(model, vis, W, rules, GS, S_slot, NR=(), sup_chk=False, nq=0.95, src=None, rec_req=0):
    """12 Dec kra108 THE MEMORY GATE ON THE SYSTEM ANSWER PATH (GPU kra103 v3-v4: PROBABLY answered 16-33% of NEVER-READ families and most WRONG
    written inferences, nearly all from the STORED latent traces). A PROBABLY answer (stored or on the fly) is kept only when BOTH premises of its
    chain, 'A r1 B.' and 'B r2 C.' (B the latent bridge behind the answer), are supported by the memory of what was read - this sleep's whitened
    contrastive code from complete-then-verify; support = the weaker premise. ON RECORD answers are untouched. The cut is LABEL-FREE: the 5th
    percentile of the same support on the chains of the answers the store has ON RECORD (the recorded answer and its bridge)."""
    from platypus.inference.latmem import cv_support
    dA = {}
    for t in W.get('planted', []): dA.setdefault(t[3], t[0])
    vals = list(dA.values()); sl0 = int(S_slot(max(set(vals), key=vals.count))) if (S_slot and vals) else 0
    slot = lambda A: int(S_slot(dA[A])) if (S_slot and A in dA) else sl0
    items, idx = [], {}
    def need(A, r1, B, r2, C):
        for k, st_ in ((('p1', A, r1, B), f"{A} {r1} {B}."), (('p2', B, r2, C), f"{B} {r2} {C}.")):
            if k not in idx: idx[k] = len(items); items.append((st_.encode('latin-1', 'replace'), slot(A)))
    cal = []
    for g, (rows, st, ok) in GS.items():
        for x, (k, a) in zip(rows, st):
            if x['r3'] not in rules: continue
            r1, r2 = rules[x['r3']]
            if k in ('S', 'F') and x['br']: need(x['A'], r1, x['br'], r2, a)
            if x['rec'] is not None and x['rbr'] and len(cal) < 600: need(x['A'], r1, x['rbr'], r2, x['rec']); cal.append((x['A'], r1, x['rbr'], r2, x['rec']))
    nul = []
    for (A, r3, C, B) in NR:
        if r3 in rules: r1, r2 = rules[r3]; need(A, r1, B, r2, C); nul.append((A, r1, B, r2, C))
    sup = cv_support(model, items, vis)
    if sup is None: print(f"  [SYSTEM ANSWER PATH, MEMORY GATE | visit {vis + 1}] no memory code this sleep (complete-then-verify off or skipped)", flush=True); return
    S2 = lambda A, r1, B, r2, C: min(float(sup[idx[('p1', A, r1, B)]]), float(sup[idx[('p2', B, r2, C)]]))
    cs = [S2(*c) for c in cal]
    if len(cs) < 10: print(f"  [SYSTEM ANSWER PATH, MEMORY GATE | visit {vis + 1}] {len(cs)} recorded chains to set the cut: skipped", flush=True); return
    ns = [S2(*c) for c in nul]; tau_r = float(np.quantile(cs, 0.05)); tau_n = float(np.quantile(ns, nq)) if len(ns) >= 10 else None
    tau = max(tau_r, tau_n) if tau_n is not None else tau_r
    NEW = {}                                                                   # 12 Dec kra116 SUPERSEDED PREMISES (GPU kra108 v4-v6: the wrong beliefs the gate let
    for i_, e_ in enumerate(model.__dict__.get('_rec_fs') or []):             #   through were chains over a fact that CHANGED - the old premise was read and
        k_ = (str(e_.get('A')), str(e_.get('r', '')).strip()); NEW.setdefault(k_, {})[str(e_.get('ans'))] = i_   #   is still in memory). From the READER's own
    def supd(A, r, B):                                                         #   records, in reading order: a premise 'A r B' is SUPERSEDED when the reader
        d_ = NEW.get((str(A), str(r).strip()))                                 #   recorded 'A r B2' (B2 != B) after its last record of 'A r B' (label-free)
        if not d_: return False
        mine = d_.get(str(B), -1); return any(v_ > mine for b_, v_ in d_.items() if b_ != str(B))
    par8 = {str(a).strip(): str(b).strip() for a, b in (model.__dict__.get('_rm_merged') or ())}   # 12 Dec kra122 PREMISES ON RECORD: the reader's records
    def cn8(r):                                                                #   (paraphrases merged by the relational module count as one)
        r = str(r).strip(); k8 = 0
        while r in par8 and k8 < 8: r = par8[r]; k8 += 1
        return r
    REC8 = {(str(e.get('A')), cn8(e.get('r', '')), str(e.get('ans'))) for e in (model.__dict__.get('_rec_fs') or [])}
    onrec = lambda A, r, B: (str(A), cn8(r), str(B)) in REC8
    def gate(rows, st, ok, t_, chk=sup_chk, why=None, rq=None):
        gst, gok = [], []
        rq = rec_req if rq is None else rq
        for x, (k, a), o in zip(rows, st, ok):
            keep = k == 'R' or (k in ('S', 'F') and x['r3'] in rules and bool(x['br']) and S2(x['A'], rules[x['r3']][0], x['br'], rules[x['r3']][1], a) >= t_)
            if keep and rq and k != 'R':                                       # kra122: both premises of the chain must be in the reader's records
                r1_, r2_ = rules[x['r3']]
                if not (onrec(x['A'], r1_, x['br']) and onrec(x['br'], r2_, a)): keep = False
            if keep and chk and k != 'R':
                r1_, r2_ = rules[x['r3']]
                if supd(x['A'], r1_, x['br']) or supd(x['br'], r2_, a):
                    keep = False
                    if why is not None: why.append(bool(o))
            gst.append(k if keep else 'N'); gok.append(o if keep else False)
        return gst, gok
    print(f"  [SYSTEM ANSWER PATH, MEMORY GATE | visit {vis + 1}] kra108: a PROBABLY answer is kept only when both premises of its chain (A r1 B, B r2 C; "
          f"B its bridge) are supported by the memory of what was read; cut {tau:.3f}: 5% of {len(cs)} recorded chains {tau_r:.3f} (label-free; their median {np.median(cs):.3f})"
          + (f", {'RAISED to' if tau_n > tau_r else 'already above'} {nq:.0%} of {len(ns)} NULL chains (subjects with no record or belief; {tau_n:.3f}) [kra113]" if tau_n is not None else ''), flush=True)
    if tau_n is not None:                                                      # kra113: the cut's trade-off, every candidate label-free
        sw = [('recorded 5%', tau_r), ('recorded 20%', float(np.quantile(cs, 0.2))), ('null 90%', float(np.quantile(ns, 0.9))), ('null 95%', tau_n), ('null 99%', float(np.quantile(ns, 0.99)))]
        def cell(g, t_):
            if g not in GS: return 'n/a'
            gst, gok = gate(*GS[g], t_); return f"PROBABLY {np.mean([k in ('S', 'F') for k in gst]):.2f}, right given {np.mean(gok):.2f}"
        print(f"  [SYSTEM ANSWER PATH, MEMORY GATE, CUTS | visit {vis + 1}] " + " || ".join(
              f"{nm} ({t_:.3f}): NEVER-READ {cell('NEVER-READ families', t_)} | WRITTEN right {cell('WRITTEN, right', t_)} | HELD BACK {cell('HELD BACK, never written', t_)}"
              for nm, t_ in sw), flush=True)
    if sup_chk: print(f"  [SYSTEM ANSWER PATH, MEMORY GATE | visit {vis + 1}] kra116: a chain over a SUPERSEDED premise (the reader recorded a newer "
                      f"answer for the same subject and relation) is not used ({sum(len(v_) > 1 for v_ in NEW.values())} recorded subject-relation pairs have more than one answer)", flush=True)
    for g, (rows, st, ok) in GS.items():
        why = []; gst, gok = gate(rows, st, ok, tau, why=why)
        if sup_chk and rows: print(f"  [SYSTEM ANSWER PATH, MEMORY GATE, SUPERSEDED | visit {vis + 1}]   {g} n {len(rows)}: blocked as superseded {len(why) / len(rows):.2f}"
                                   + (f" (of them right {np.mean(why):.2f})" if why and g != 'NEVER-READ families' else ''), flush=True)
        pr = [k in ('S', 'F') for k in gst]; was = [k in ('S', 'F') for k, a in st]
        rw = lambda o_, m_: f" (right {np.mean([u for u, v in zip(o_, m_) if v]):.2f})" if any(m_) and g != 'NEVER-READ families' else ''
        print(f"  [SYSTEM ANSWER PATH, MEMORY GATE | visit {vis + 1}]   {g} n {len(rows)}: PROBABLY {np.mean(was):.2f}{rw(ok, was)} -> {np.mean(pr):.2f}{rw(gok, pr)} | "
              f"NO ANSWER {np.mean([k == 'N' for k in gst]):.2f} | right answers given {np.mean(ok):.2f} -> {np.mean(gok):.2f}", flush=True)
    if rec_req:                                                               # kra122: the gate with and without the premises-on-record test
        cmp8 = []
        for g, (rows, st, ok) in GS.items():
            if not rows: continue
            a0, o0 = gate(rows, st, ok, tau, rq=0); a1, o1 = gate(rows, st, ok, tau, rq=1)
            p0 = [k in ('S', 'F') for k in a0]; p1 = [k in ('S', 'F') for k in a1]
            rr = lambda o_, m_: f" (right {np.mean([u for u, v in zip(o_, m_) if v]):.2f})" if any(m_) and g != 'NEVER-READ families' else ''
            cmp8.append(f"{g} n {len(rows)}: PROBABLY {np.mean(p0):.2f}{rr(o0, p0)} -> {np.mean(p1):.2f}{rr(o1, p1)}, right answers given {np.mean(o0):.2f} -> {np.mean(o1):.2f}")
        print(f"  [SYSTEM ANSWER PATH, MEMORY GATE, PREMISES ON RECORD | visit {vis + 1}] kra122 (applied to the gate above): a PROBABLY chain is kept only when both "
              f"premises are in the reader's records ({len(REC8)} records); without -> with || " + " || ".join(cmp8), flush=True)
    if src:
        try: _belief_wrong_src(model, vis, W, rules, GS, gate, tau, src)
        except Exception as e_: print(f"  [SYSTEM ANSWER PATH, WRONG BELIEFS BY SOURCE | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)


def _belief_wrong_src(model, vis, W, rules, GS, gate, tau, src):
    """12 Dec kra120 READOUT (inf_belief_wrong_src; evaluation labels, nothing changed): WHERE THE WRONG BELIEFS COME FROM. Each PROBABLY answer
    that is wrong (for NEVER-READ families: every PROBABLY answer, the system should hold nothing) is put in the first class that fits, before
    and after the memory gate: WRONG RULE (the rule's two relations are not the composite's true pair, paraphrases merged by the relational
    module counted as one); SUPERSEDED (the first premise is the moved subject's OLD fact); NEVER READ (a premise of the chain is not in the
    reader's records: memory vouched for something not read; split by whether the premise is true); READ, WRONG (both premises recorded, one
    not true now); PREMISES RIGHT (both recorded and true, the answer still wrong)."""
    seen, ph = src['seen'], src['ph']; MV = W.get('moves') or {}; rw = W.get('rel') or {}
    par9 = {str(a).strip(): str(b).strip() for a, b in (model.__dict__.get('_rm_merged') or ())}
    def canon(r):
        r = str(r).strip(); k = 0
        while r in par9 and k < 8: r = par9[r]; k += 1
        return r
    kind = {ph.get('grand'): 'parent', ph.get('skip'): 'mgr'}; relk = {canon(rw[k]): k for k in ('parent', 'mgr') if rw.get(k)}
    REC = {(str(e.get('A')), canon(e.get('r', '')), str(e.get('ans'))) for e in (model.__dict__.get('_rec_fs') or [])}
    RR = collections.defaultdict(set)                                          # kra122: the relations the reader recorded between two names
    for (a_, r_, b_) in REC: RR[(a_, b_)].add(r_)
    def cur(k, A):
        mv = MV.get(A)
        return mv['new'] if (mv and mv.get('kind') == k and mv.get('d2') in seen) else W.get(k, {}).get(A)
    def why(x, a):
        k = kind.get(x['r3'])
        if k is None or x['r3'] not in rules or not x['br']: return 'other'
        r1, r2 = rules[x['r3']]; A, B = x['A'], x['br']
        tB = cur(k, A); tC = W.get(k, {}).get(tB) if tB else None               # kra122: the rule is RIGHT when the reader's own records on the TRUE chain
        R1, R2 = RR.get((str(A), str(tB)), set()), RR.get((str(tB), str(tC)), set())   #   use its relations (so a '>' alias from chain-form reading counts);
        if R1 and R2:                                                          #   by the relation strings only when the true chain is not on record
            if canon(r1) not in R1 or canon(r2) not in R2: return 'rule'
        elif relk.get(canon(r1)) != k or relk.get(canon(r2)) != k: return 'rule'
        mv = MV.get(A)
        if mv and mv.get('kind') == k and mv.get('d2') in seen and B == mv.get('old'): return 'stale'
        p1 = B == cur(k, A); p2 = a == W.get(k, {}).get(B)
        rec1 = (str(A), canon(r1), str(B)) in REC; rec2 = (str(B), canon(r2), str(a)) in REC
        if not (rec1 and rec2): return 'unread_t' if ((rec1 or p1) and (rec2 or p2)) else 'unread_f'
        return 'premises' if (p1 and p2) else 'read_wrong'
    CL = (('rule', 'wrong rule'), ('stale', 'superseded premise'), ('unread_f', 'a premise NEVER READ, false'), ('unread_t', 'a premise never read, true'),
          ('read_wrong', 'read premise wrong'), ('premises', 'premises right, answer wrong'), ('other', 'other'))
    out = []
    for g, (rows, st, ok) in GS.items():
        gst, gok = gate(rows, st, ok, tau)
        nv = g == 'NEVER-READ families'
        pre = [why(x, a) for x, (k, a), o in zip(rows, st, ok) if k in ('S', 'F') and (nv or not o)]
        post = [why(x, a) for x, (k, a), o, k2 in zip(rows, st, ok, gst) if k2 in ('S', 'F') and (nv or not o)]
        if not pre: continue
        cnt = lambda L, c: sum(1 for v in L if v == c)
        out.append(f"{g} (n {len(rows)}): wrong before the gate {len(pre)}, after {len(post)}"
                   + (" - after: " + ', '.join(f"{nm} {cnt(post, c)}" for c, nm in CL if cnt(post, c)) if post else '')
                   + (" (before: " + ', '.join(f"{nm} {cnt(pre, c)}" for c, nm in CL if cnt(pre, c)) + ")"))
    print(f"  [SYSTEM ANSWER PATH, WRONG BELIEFS BY SOURCE | visit {vis + 1}] kra120 (readout, evaluation labels): each wrong PROBABLY answer in the first "
          f"class that fits; {len(REC)} reader records || " + (' || '.join(out) if out else 'no wrong PROBABLY answers'), flush=True)
