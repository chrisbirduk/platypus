"""11 Dec 2026 kra100: a LATENT MEMORY OVER THE MODEL'S OWN STORE, kept across visits, and a COMBINED BELIEF (readout; nothing reaches
training or answers).

kra98 (seed 6) showed, on the distant records: a code trained to hold both general and specific structure is a good memory key (exact
lookup 0.75-0.88), and a rotation fitted on a few hundred anchors keeps stored keys usable after the code is retrained (0.93 vs 0.94
re-encoded). Here the same idea is tried on what the model itself stores:
  KEYS     every stored real sentence (up to inf_lmem_n, the probe facts' source sentences always in) -> the trunk's states (mean and
           last byte of the last block, through the sentence's own slot) -> a small encoder (128 dims) trained at this sleep on
           (a) a question about a TAUGHT fact in a bare wording 'A r ' -> its source sentence, and (b) a damaged copy (20% of characters
           dropped) -> the sentence itself (hold both). Control facts (read, never taught) are never used to train it.
  LOOKUP   questions in the TEST wording 'It is on record that A r ' for taught and control facts: is the fact's source sentence (it
           holds both A and the answer) the first / among the first 5 found?
  ANSWER   candidates = known names (the fact memory's subjects and answers) in the 5 sentences found; the trunk picks among them.
  ABSTAIN  questions about FRESH names never read (made from syllables, not in any stored sentence): any answer is a false memory.
  BELIEF   three signals per question - memory match (best cosine), the trunk's margin between its two best candidates, and agreement
           (the trunk's own argmax reproduces the memory's pick: recall agrees with recognition); each alone and combined (logistic, fitted on a calibration half
           by hash, gold used there only): right answers on the evaluation half at a false-answer budget of 1%, 2% and 5% of questions.
  ACROSS VISITS  each visit keeps 1500 keys and 300 anchor sentences; later visits query them (damaged copies, through the new code)
           as stored, after a rotation fitted directly on that visit's anchors, and re-encoded now (upper bound), by age in visits.
  RESOURCES  peak GPU memory, process peak memory and this readout's time (for sizing a smaller GPU)."""
import collections, random, resource, time, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _enc(t):
    return t.encode('latin-1', 'replace') if isinstance(t, str) else bytes(t)


def _sbytes(x):
    b9 = x['s']
    return bytes(int(v) & 255 for v in b9.tolist()) if hasattr(b9, 'tolist') and not isinstance(b9, (bytes, bytearray)) else (b9.encode('latin-1', 'replace') if isinstance(b9, str) else bytes(b9))


WS_BS = 64                                                                       # kra106: rows per forward pass (inf_ws_bs; 512 on an 80 GB GPU)


def _ws_states(model, bs, sl):
    """last block over each byte string through slot sl: concat(mean over its bytes, last byte's state); replaceable in tests.
    kra106: rows in batches of WS_BS, sorted by length so a batch pads little (the trunk is causal: a row's states do not depend on others)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    cap = {}; h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', (o_[0] if isinstance(o_, tuple) else o_).detach()))
    out = [None] * len(bs); order = sorted(range(len(bs)), key=lambda i: len(bs[i])); B_ = max(1, int(WS_BS))
    try:
        for i0 in range(0, len(order), B_):
            ix = order[i0:i0 + B_]; ch = [bs[i] for i in ix]; X, _ = _ws_batch(model, ch)
            with torch.no_grad(): _ws_run(model, X, sl)
            h = cap['h'].float()
            from platypus.inference.closed_form import _vec_on as _vo9
            if _vo9(model):                                                    # kra179: the same per-row vectors, one copy to the CPU per batch
                hv9 = torch.stack([torch.cat([h[j, :max(1, min(len(b) - 1, h.shape[1]))].mean(0), h[j, max(1, min(len(b) - 1, h.shape[1])) - 1]]) for j, b in enumerate(ch)]).cpu()
                for j, i in enumerate(ix): out[i] = hv9[j]
                continue
            for j, (i, b) in enumerate(zip(ix, ch)):
                n = max(1, min(len(b) - 1, h.shape[1])); out[i] = torch.cat([h[j, :n].mean(0), h[j, n - 1]]).cpu()
    finally: h9.remove()
    return torch.stack(out).cpu()


def _ws_bytes(model, bs, sl):
    """12 Dec kra111 (hierarchy tests): the last block's state at EVERY byte of each byte string (float16) and the trunk's surprisal of each
    byte (bits, -log2 p of the byte given the bytes before it; the first byte nan) - for offline unit / phrase / sentence JEPA experiments"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    cap = {}; h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', (o_[0] if isinstance(o_, tuple) else o_).detach()))
    out = [None] * len(bs); order = sorted(range(len(bs)), key=lambda i: len(bs[i])); B_ = max(1, int(WS_BS))
    try:
        for i0 in range(0, len(order), B_):
            ix = order[i0:i0 + B_]; ch = [bs[i] for i in ix]; X, _ = _ws_batch(model, ch)
            with torch.no_grad(): lg = F.log_softmax(_ws_run(model, X, sl).float(), -1)
            h = cap['h'].float()
            for j, (i, b) in enumerate(zip(ix, ch)):
                n = max(1, min(len(b) - 1, h.shape[1]))
                sp = [float('nan')] + [float(-lg[j, t, b[t + 1]] / np.log(2)) for t in range(n - 1)] if n > 1 else [float('nan')]
                out[i] = (h[j, :n].half().cpu(), torch.tensor(sp, dtype=torch.float32))
    finally: h9.remove()
    return out


def _ws_bytes_sl(model, bs, sls):
    """_ws_bytes grouped by slot, in the given order"""
    by = collections.defaultdict(list)
    for i, sl in enumerate(sls): by[int(sl)].append(i)
    out = [None] * len(bs)
    for sl, ix in by.items():
        for i, r in zip(ix, _ws_bytes(model, [bs[i] for i in ix], sl)): out[i] = r
    return out


def _states(model, items):
    """items: (bytes, slot) -> normalised states, grouped by slot, in the given order"""
    by = collections.defaultdict(list)
    for i, (b, sl) in enumerate(items): by[int(sl)].append(i)
    out = [None] * len(items)
    for sl, ix in by.items():
        H = _ws_states(model, [items[i][0] for i in ix], sl)
        for k, i in enumerate(ix): out[i] = H[k]
    return F.normalize(torch.stack(out).float(), dim=-1)


def _corrupt(b, seed):
    rr = random.Random(seed); return bytes(c for c in b if rr.random() > 0.2)


def _procrustes(A, B):
    U, _, Vt = torch.linalg.svd(A.t() @ B); return U @ Vt


def _fresh_names(n, known_b, seed):
    rr = random.Random(seed); out = []; syl = ['zu', 'qe', 'vo', 'xi', 'ky', 'jo', 'wa', 'fu', 'zo', 'qi']
    while len(out) < n:
        nm = ''.join(rr.choice(syl) for _ in range(rr.randint(2, 3))).capitalize()
        if nm not in out and not any(_enc(nm) in b for b in known_b[:4000]): out.append(nm)
    return out


def _budget(score, right, wrong_if, cal, ev, budgets=(0.01, 0.02, 0.05)):
    """right answers (share of the evaluation questions) when answering the highest-scored questions until wrong answers reach each
    budget (share of the evaluation questions); the cut is set on the calibration half"""
    out = []
    for b in budgets:
        o = np.argsort(-score[cal]); w = np.cumsum(wrong_if[cal][o]) / max(1, cal.sum()); ok = np.nonzero(w <= b)[0]
        t = score[cal][o][ok[-1]] if len(ok) else np.inf
        a = ev & (score >= t); out.append((float((right & a).sum() / max(1, ev.sum())), float((wrong_if & a).sum() / max(1, ev.sum()))))
    return out


def latmem_readout(model, cfg, S_, S_slot, probe, hprobe, ents, vis):
    t0 = time.time(); st = torch.get_rng_state()
    try: _latmem(model, cfg, S_, S_slot, probe, hprobe, ents, vis)
    finally: torch.set_rng_state(st)
    pk = (f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB" if torch.cuda.is_available() else "no GPU")
    print(f"  [RESOURCES | visit {vis + 1}] kra100 {pk}, process peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB, "
          f"latent memory readout {time.time() - t0:.0f}s", flush=True)


def _latmem(model, cfg, S_, S_slot, probe, hprobe, ents, vis):
    from platypus.inference.distill import _dw_lp_batch
    N = int(getattr(cfg, 'inf_lmem_n', 8000)); seed = int(getattr(cfg, 'seed', 0)) + 31 * vis; rs = random.Random(seed); torch.manual_seed(seed)
    real = [x for x in S_.get('it', []) if x.get('k') == 'real' and 24 <= len(x['s']) <= 400]
    facts = lambda es: [e for e in es if e['key'][0] == 'fact']
    T, C, TR = facts(probe)[:250], facts(hprobe)[:150], facts(ents)
    def src_ok(b, e): return _enc(e['A']) in b and _enc(e['ans']) in b
    need = []
    for e in T + C:                                                           # the probe facts' source sentences are always stored
        for x in real:
            if src_ok(_sbytes(x), e): need.append(id(x)); break
    keep = {i for i in need}; rest = [x for x in real if id(x) not in keep]; rs.shuffle(rest)
    mem = [x for x in real if id(x) in keep] + rest[:max(0, N - len(keep))]
    if len(mem) < 200 or len(T) < 40: print(f"  [LATENT MEMORY, OWN STORE | visit {vis + 1}] {len(mem)} sentences / {len(T)} taught probes: skipped", flush=True); return
    MB = [_sbytes(x) for x in mem]; MS = [int(S_slot(x['d'])) for x in mem]
    Hm = _states(model, list(zip(MB, MS)))
    # ---- training pairs: taught facts (never the probe or control) -> source sentence; damaged copies -> sentence
    pT = {id(e) for e in T}; pairs = []
    for e in TR:
        if id(e) in pT: continue
        for j, b in enumerate(MB):
            if src_ok(b, e): pairs.append((_enc(f"{e['A']} {e['r']} "), int(S_slot(e['d'])), j)); break
        if len(pairs) >= 3000: break
    dmg = rs.sample(range(len(MB)), min(3000, len(MB)))
    Hq = _states(model, [(b, s) for b, s, _ in pairs]) if pairs else None; Hd = _states(model, [(_corrupt(MB[j], seed + j), MS[j]) for j in dmg])
    D = Hm.shape[1]; enc = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 128)); qen = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 128))
    opt = torch.optim.Adam(list(enc.parameters()) + list(qen.parameters()), lr=1e-3); pk = torch.tensor([j for *_, j in pairs]); dk = torch.tensor(dmg)
    for s9 in range(int(getattr(cfg, 'inf_lmem_steps', 1500))):
        loss = 0.0
        if pairs:
            i = torch.randint(0, len(pairs), (min(256, len(pairs)),)); q = F.normalize(qen(Hq[i]), dim=-1); k = F.normalize(enc(Hm[pk[i]]), dim=-1)
            loss = loss + F.cross_entropy(q @ k.t() / 0.1, torch.arange(len(i)))
        i = torch.randint(0, len(dmg), (256,)); q = F.normalize(enc(Hd[i]), dim=-1); k = F.normalize(enc(Hm[dk[i]]), dim=-1)
        loss = loss + F.cross_entropy(q @ k.t() / 0.1, torch.arange(len(i))); opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); qen.eval()
    with torch.no_grad(): K = F.normalize(enc(Hm), dim=-1)
    # ---- questions: taught, control (test wording) and fresh names
    rels = sorted({e['r'] for e in TR}) or ['is linked to']
    fresh = _fresh_names(min(100, len(T)), MB, seed)
    Q = [(e, 'taught') for e in T] + [(e, 'control') for e in C] + [(dict(A=n, r=rs.choice(rels), ans=None, d=T[0]['d']), 'fresh') for n in fresh]
    with torch.no_grad(): Zq = F.normalize(qen(_states(model, [(_enc(f"It is on record that {e['A']} {e['r']} "), int(S_slot(e['d']))) for e, _ in Q])), dim=-1)
    S = Zq @ K.t(); top = S.topk(5, dim=1)
    inv = sorted({x for e in TR for x in (e['A'], e['ans']) if isinstance(x, str) and len(x) >= 3}); invb = [(n, _enc(n)) for n in inv]
    rows = []
    for qi, (e, grp) in enumerate(Q):
        idx = top.indices[qi].tolist(); best = float(top.values[qi, 0])
        f1 = bool(e['ans'] and src_ok(MB[idx[0]], e)); f5 = bool(e['ans'] and any(src_ok(MB[j], e) for j in idx))
        cs = sorted({n for j in idx for n, nb in invb if n != e['A'] and nb in MB[j]})
        sl = int(S_slot(e['d'])); pb = _enc(f"It is on record that {e['A']} {e['r']} ")
        pick, mg, agree = None, 0.0, False
        if cs:
            sc2 = _dw_lp_batch(model, [(pb, _enc(c + '.')) for c in cs], sl); sc = [v for v, _ in sc2]; o = np.argsort(sc)[::-1]; pick = cs[int(o[0])]
            mg = float(sc[o[0]] - sc[o[1]]) if len(cs) > 1 else 5.0
            agree = bool(sc2[int(o[0])][1])                                   # the trunk would write the memory's pick out itself (recall agrees)
        right = pick is not None and e['ans'] is not None and pick == e['ans']
        rows.append(dict(grp=grp, f1=f1, f5=f5, cov=bool(e['ans'] in cs) if e['ans'] else False, ans=pick is not None, right=right,
                         wrong=pick is not None and not right, best=best, mg=mg, agree=float(agree), h=zlib.crc32(_enc(e['A'] + '|' + e['r'])) % 2 == 0))
    m = lambda xs: float(np.mean(xs)) if len(xs) else float('nan')
    G = lambda g: [r for r in rows if r['grp'] == g]
    look = " || ".join(f"{g.upper()} (n {len(G(g))}): source sentence first {m([r['f1'] for r in G(g)]):.3f}, in first 5 {m([r['f5'] for r in G(g)]):.3f}, "
                       f"answer among candidates {m([r['cov'] for r in G(g)]):.3f}, memory answer right {m([r['right'] for r in G(g)]):.3f}, best match {m([r['best'] for r in G(g)]):.3f}"
                       for g in ('taught', 'control') if G(g))
    fr = G('fresh')
    print(f"  [LATENT MEMORY, OWN STORE | visit {vis + 1}] kra100 (readout) {len(mem)} stored sentences keyed by a learned code (taught facts' bare questions -> "
          f"source sentence + damaged copies -> sentence; {len(pairs)} pairs); questions in the TEST wording || {look} || FRESH names never read (n {len(fr)}): "
          f"answered by the memory {m([r['ans'] for r in fr]):.3f} (any answer is false), best match {m([r['best'] for r in fr]):.3f}", flush=True)
    # ---- combined belief
    sig = {k: np.array([r[k] for r in rows], float) for k in ('best', 'mg', 'agree')}
    right = np.array([r['right'] for r in rows]); wrong = np.array([r['wrong'] for r in rows]); cal = np.array([r['h'] for r in rows]); ev = ~cal
    z = lambda v: (v - v[cal].mean()) / (v[cal].std() + 1e-6)
    X = np.stack([z(sig['best']), z(np.clip(sig['mg'], -5, 5)), sig['agree']], 1)
    w = torch.zeros(3, requires_grad=True); b0 = torch.zeros(1, requires_grad=True); ob = torch.optim.Adam([w, b0], lr=0.05)
    Xt = torch.tensor(X[cal], dtype=torch.float32); yt = torch.tensor(right[cal], dtype=torch.float32)
    for _ in range(300):
        l = F.binary_cross_entropy_with_logits(Xt @ w + b0, yt); ob.zero_grad(); l.backward(); ob.step()
    comb = X @ w.detach().numpy()
    parts = []
    for nm, sc in (('MEMORY MATCH', X[:, 0]), ('TRUNK MARGIN', X[:, 1]), ('AGREEMENT', X[:, 2] + 1e-3 * X[:, 0]), ('COMBINED', comb)):
        bd = _budget(sc, right, wrong, cal, ev)
        parts.append(f"{nm}: " + ", ".join(f"at {100 * b:.0f}% false {r_:.3f} right ({f_:.3f} false)" for b, (r_, f_) in zip((0.01, 0.02, 0.05), bd)))
    print(f"  [LATENT MEMORY, COMBINED BELIEF | visit {vis + 1}] kra100 (readout) answering the most trusted questions first (taught + control + fresh, "
          f"evaluation half n {int(ev.sum())}; answered at all {m(right[ev] | wrong[ev]):.3f}, right if all answered {m(right[ev]):.3f}); weights fitted on the "
          f"calibration half: match {float(w.detach()[0]):.2f}, margin {float(w.detach()[1]):.2f}, agreement {float(w.detach()[2]):.2f} || " + " || ".join(parts), flush=True)
    # ---- across visits: keys kept per visit, queried later
    PM = model.__dict__.setdefault('_lmem_keep', [])
    if PM:
        out = []
        for P in PM:
            if len(P['t']) < 100 or len(P['at']) < 20: continue
            with torch.no_grad():
                An = F.normalize(enc(_states(model, list(zip(P['at'], P['as'])))), dim=-1)
                Kn = F.normalize(enc(_states(model, list(zip(P['t'], P['s'])))), dim=-1)
                Qd = F.normalize(enc(_states(model, [(_corrupt(b, seed + 7 + j), s) for j, (b, s) in enumerate(zip(P['t'], P['s']))])), dim=-1)
            R = _procrustes(An, P['az']); acc = lambda Qx, Kx: float(((Qx @ Kx.t()).argmax(1) == torch.arange(len(Kx))).float().mean())
            out.append(f"stored at visit {P['v'] + 1} ({vis - P['v']} visit{'s' if vis - P['v'] > 1 else ''} old, {len(P['t'])} keys, chance {1 / len(P['t']):.4f}): "
                       f"as stored {acc(Qd, P['z']):.3f}, ROTATED {acc(F.normalize(Qd @ R, dim=-1), P['z']):.3f}, re-encoded now {acc(Qd, Kn):.3f}")
        if out: print(f"  [LATENT MEMORY, OWN STORE ACROSS VISITS | visit {vis + 1}] kra100 damaged copies through THIS visit's code; rotation fitted on that visit's 300 "
                      f"anchor sentences || " + " || ".join(out), flush=True)
    sel = rs.sample(range(len(MB)), min(1800, len(MB))); na = min(300, len(sel) // 5); at, kt = sel[:na], sel[na:na + 1500]
    PM.append({'v': vis, 't': [MB[j] for j in kt], 's': [MS[j] for j in kt], 'z': K[torch.tensor(kt)].clone(), 'at': [MB[j] for j in at],
               'as': [MS[j] for j in at], 'az': K[torch.tensor(at)].clone()})


def rhead_readout(model, cfg, S_slot, probe, hprobe, ents, vis):
    """11 Dec kra101 RETRIEVAL HEAD (readout; the trunk is not trained): the trunk recognises 3-4x more taught answers than it writes out
    (kra97, 3 seeds). Can a small head LEARN to read stored facts out of the trunk's states, and does it carry over to facts it was never
    trained on? At each sleep a head (MLP on the trunk's last-block states of a whole statement 'A r C.') is trained to pick the true C
    among k names of the same relation, on taught facts in a BARE wording, never on the probe facts or the control (read, never taught).
    Reported in the TEST wording 'It is on record that A r C.', first among k: the head, the trunk's raw score (summed log-probability of
    the answer bytes, as kra97) and both (z-scores summed), for taught probe facts and for the control."""
    st = torch.get_rng_state()
    try: _rhead(model, cfg, S_slot, probe, hprobe, ents, vis)
    finally: torch.set_rng_state(st)


def _rhead(model, cfg, S_slot, probe, hprobe, ents, vis):
    from platypus.inference.distill import _dw_lp_batch
    k = int(getattr(cfg, 'inf_rhead', 20)); seed = int(getattr(cfg, 'seed', 0)) + 53 * vis; rr = np.random.RandomState(seed); torch.manual_seed(seed)
    facts = lambda es: [e for e in es if e['key'][0] == 'fact']
    T, C = facts(probe)[:200], facts(hprobe)[:150]; skip = {id(e) for e in T + C}
    TR = [e for e in facts(ents) if id(e) not in skip]; rr.shuffle(TR); TR = TR[:int(getattr(cfg, 'inf_rhead_train', 600))]
    byr = collections.defaultdict(set); alla = sorted({e['ans'] for e in facts(ents) + C})
    for e in facts(ents) + C: byr[e['r']].add(e['ans'])
    def cands(e, n):
        oth = sorted(byr[e['r']] - {e['ans']}); oth = oth if len(oth) >= n - 1 else sorted(set(alla) - {e['ans']})
        return None if len(oth) < n - 1 else [e['ans']] + [oth[int(i)] for i in rr.choice(len(oth), n - 1, replace=False)]
    def feats(es, n, wording):
        X, keep = [], []
        for e in es:
            cs = cands(e, n)
            if cs is None: continue
            X.append(_states(model, [(_enc(wording.format(A=e['A'], r=e['r'], C=c)), int(S_slot(e['d']))) for c in cs])); keep.append((e, cs))
        return (torch.stack(X) if X else None), keep
    Xtr, _ = feats(TR, 10, "{A} {r} {C}.")
    if Xtr is None or len(Xtr) < 50: print(f"  [RETRIEVAL HEAD | visit {vis + 1}] {0 if Xtr is None else len(Xtr)} training facts (< 50): skipped", flush=True); return
    D = Xtr.shape[-1]; head = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 1)); opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for _ in range(int(getattr(cfg, 'inf_rhead_steps', 800))):
        i = torch.randint(0, len(Xtr), (min(64, len(Xtr)),)); lg = head(Xtr[i]).squeeze(-1)
        loss = F.cross_entropy(lg, torch.zeros(len(i), dtype=torch.long)); opt.zero_grad(); loss.backward(); opt.step()
    head.eval(); parts = []
    for nm, es in (('TAUGHT (probe, never in the head\'s training)', T), ('CONTROL (read, never taught)', C)):
        Xe, kp = feats(es, k, "It is on record that {A} {r} {C}.")
        if Xe is None: continue
        with torch.no_grad(): hs = head(Xe).squeeze(-1).numpy()
        raw = np.array([[v for v, _ in _dw_lp_batch(model, [(_enc(f"It is on record that {e['A']} {e['r']} "), _enc(c + '.')) for c in cs], int(S_slot(e['d'])))] for e, cs in kp])
        zs = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
        f = lambda a: float((a.argmax(1) == 0).mean())
        parts.append(f"{nm} n {len(kp)}: HEAD {f(hs):.3f} | RAW TRUNK {f(raw):.3f} | BOTH {f(zs(hs) + zs(raw)):.3f}")
    print(f"  [RETRIEVAL HEAD | visit {vis + 1}] kra101 (readout) a head on the trunk's statement states, trained on {len(Xtr)} taught facts in a bare wording "
          f"(10 candidates), tested in the test wording among {k} names of the relation (chance {1 / k:.3f}); final training loss {float(loss):.3f} || " + " || ".join(parts), flush=True)


def cverify_readout(model, cfg, S_, S_slot, probe, hprobe, ents, vis):
    """11 Dec kra102 COMPLETE, THEN VERIFY (readout; nothing reaches training or answers). kra100 failed because a question's wording is far
    from the sentence that holds its answer, and kra101 because a head learned from too few facts; what worked is the trunk's recognition
    (kra97: taught facts first among 20 names 2-3x more often than control) and a code that finds a sentence from a damaged copy of it
    (kra98b, 3 seeds). So: the trunk COMPLETES the question - its top m candidates among k names of the relation - and each completed
    statement 'A r C.' is looked up in the memory of stored sentences by a code trained at this sleep to hold both (damaged copy ->
    sentence) and to match a statement of a taught fact to its source sentence with the WRONG answer as a hard negative. SUPPORT = the
    best cosine to any stored sentence. The answer is the trunk's candidate with the most support; belief is that support.
    Groups: TAUGHT probe facts (source stored), CONTROL facts with their source STORED, CONTROL facts with their source REMOVED from the
    store (true, but nothing to verify against) and FRESH names never read (any answer is false). Reported: the trunk alone first among k,
    verified first, the answer among the trunk's top m; support AUC for the true statement against wrong statements, fresh-name statements
    and true-but-unstored statements (learned code and raw states); right answers at 1/2/5% false (support, trunk margin, combined)."""
    global WS_BS
    WS_BS = int(getattr(cfg, 'inf_ws_bs', 64))
    st = torch.get_rng_state(); t0 = time.time()
    try: _cverify(model, cfg, S_, S_slot, probe, hprobe, ents, vis)
    finally: torch.set_rng_state(st)
    print(f"  [RESOURCES | visit {vis + 1}] kra102 complete-then-verify readout {time.time() - t0:.0f}s, process peak memory "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB", flush=True)


def _auc2(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg): return float('nan')
    a = np.concatenate([pos, neg]); r = np.argsort(np.argsort(a)) + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _cverify(model, cfg, S_, S_slot, probe, hprobe, ents, vis):
    from platypus.inference.distill import _dw_lp_batch
    k = int(getattr(cfg, 'inf_cverify', 20)); M = int(getattr(cfg, 'inf_cverify_top', 3)); N = int(getattr(cfg, 'inf_lmem_n', 8000))
    M2 = int(getattr(cfg, 'inf_cverify_top2', 0)); Ms = sorted({min(M, k)} | ({min(M2, k)} if M2 > 0 else set())); Mx = max(Ms)
    if int(getattr(cfg, 'inf_lean2', 0)): Ms = [Mx]                         # kra115: one candidate count (the larger) reported
    seed = int(getattr(cfg, 'seed', 0)) + 71 * vis; rs = random.Random(seed); rr = np.random.RandomState(seed); torch.manual_seed(seed)
    real = [x for x in S_.get('it', []) if x.get('k') == 'real' and 24 <= len(x['s']) <= 400]
    facts = lambda es: [e for e in es if e['key'][0] == 'fact']
    NQ = int(getattr(cfg, 'inf_cverify_n', 200)); T, C = facts(probe)[:NQ], facts(hprobe)[:(3 * NQ) // 4]
    def src_ok(b, e): return _enc(e['A']) in b and _enc(e['ans']) in b
    Cs = [e for e in C if zlib.crc32(_enc(e['A'] + '|' + e['r'])) % 2 == 0]; Cu = [e for e in C if zlib.crc32(_enc(e['A'] + '|' + e['r'])) % 2 == 1]
    drop = [e for e in Cu]                                                   # sources of these are REMOVED from the store
    real = [x for x in real if not any(src_ok(_sbytes(x), e) for e in drop)]
    need = set()
    for e in T + Cs:
        for x in real:
            if src_ok(_sbytes(x), e): need.add(id(x)); break
    rest = [x for x in real if id(x) not in need]; rs.shuffle(rest); mem = [x for x in real if id(x) in need] + rest[:max(0, N - len(need))]
    if len(mem) < 200 or len(T) < 40: print(f"  [COMPLETE THEN VERIFY | visit {vis + 1}] {len(mem)} sentences / {len(T)} taught probes: skipped", flush=True); return
    MB = [_sbytes(x) for x in mem]; MS = [int(S_slot(x['d'])) for x in mem]; Hm = _states(model, list(zip(MB, MS)))
    byr = collections.defaultdict(set); alla = sorted({e['ans'] for e in facts(ents) + C if isinstance(e.get('ans'), str)})
    for e in facts(ents) + C: byr[e['r']].add(e['ans'])
    def cands(e, n):
        oth = sorted(byr[e['r']] - {e['ans']}); oth = oth if len(oth) >= n - 1 else sorted(set(alla) - {e['ans']})
        nn_ = n - 1 if e['ans'] else n                                        # fresh names: n names, none right
        if len(oth) < nn_: return None
        return ([e['ans']] if e['ans'] else []) + [oth[int(i)] for i in rr.choice(len(oth), nn_, replace=False)]
    # ---- training: damaged copies -> sentence; taught statements (never probe / control) -> source, wrong answer as hard negative
    skip = {id(e) for e in T + C}; pairs = []; pq = []
    for e in facts(ents):
        if id(e) in skip: continue
        cs = cands(e, 2)
        if cs is None: continue
        for j, b in enumerate(MB):
            if src_ok(b, e): pairs.append((_enc(f"{e['A']} {e['r']} {e['ans']}."), _enc(f"{e['A']} {e['r']} {cs[1]}."), int(S_slot(e['d'])), j)); pq.append(_enc(f"{e['A']} {e['r']} ")); break
        if len(pairs) >= 2000: break
    dmg = rs.sample(range(len(MB)), min(3000, len(MB))); Hd = _states(model, [(_corrupt(MB[j], seed + j), MS[j]) for j in dmg])
    Hp = _states(model, [(a, s) for a, _, s, _ in pairs]) if pairs else None; Hn = _states(model, [(b, s) for _, b, s, _ in pairs]) if pairs else None
    QT = int(getattr(cfg, 'inf_cverify_qtrain', 0)) and bool(pairs)          # 12 Dec kra119 QUERY TRAINING: the QUESTION ('A r ', no answer) -> its source sentence
    Hq = _states(model, [(q, s) for q, (_, _, s, _) in zip(pq, pairs)]) if QT else None   #   (kra118 G4: memory queried with the question retrieved the source 0.37)
    CZ = int(getattr(cfg, 'inf_cverify_cloze', 0) or 0); cz = []              # 12 Dec kra122 CLOZE PAIRS (label-free; GPU kra121: real-text questions retrieved
    if CZ > 0:                                                                #   nothing - the code was trained on rule-world and probe statements only): a
        cz = _cloze_pairs(MB, CZ, seed)                                        #   stored real sentence's PREFIX up to a name unit -> the sentence itself
    Hc = _states(model, [(MB[j][:c], MS[j]) for j, c in cz]) if cz else None
    Hm0, Hd0, Hp0, Hn0 = Hm, Hd, Hp, Hn; WF = lambda H: H                     # kra103f: WHITEN the trunk's states on the store's mean and
    if int(getattr(cfg, 'inf_cverify_white', 0)):                               #   covariance before any code is trained (the states use ~3 of
        mu_ = Hm.mean(0); C_ = torch.cov((Hm - mu_).T) + 1e-4 * torch.eye(Hm.shape[1]); ev_, U_ = torch.linalg.eigh(C_)   # their dimensions;
        W_ = U_ @ torch.diag(ev_.clamp(min=1e-6) ** -0.5) @ U_.T; WF = lambda H: (H - mu_) @ W_                         # offline s6 v3: 1% cap
        Hm, Hd = WF(Hm), WF(Hd); Hp = WF(Hp) if Hp is not None else None; Hn = WF(Hn) if Hn is not None else None     # .24 -> .40)
        Hq = WF(Hq) if Hq is not None else None
        Hc = WF(Hc) if Hc is not None else None
    D = Hm.shape[1]; enc = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 128)); opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    pk = torch.tensor([j for *_, j in pairs]) if pairs else None; dk = torch.tensor(dmg); E = lambda H: F.normalize(enc(H), dim=-1)
    for _ in range(int(getattr(cfg, 'inf_cverify_steps', 1500))):
        i = torch.randint(0, len(dmg), (256,)); loss = F.cross_entropy(E(Hd[i]) @ E(Hm[dk[i]]).t() / 0.1, torch.arange(len(i)))
        if pairs:
            i = torch.randint(0, len(pairs), (min(256, len(pairs)),)); kq = E(Hm[pk[i]]); qp = E(Hp[i]); qn = E(Hn[i])
            loss = loss + F.cross_entropy(qp @ kq.t() / 0.1, torch.arange(len(i))) \
                        + F.cross_entropy(torch.stack([(qp * kq).sum(-1), (qn * kq).sum(-1)], 1) / 0.1, torch.zeros(len(i), dtype=torch.long))
            if Hq is not None: loss = loss + F.cross_entropy(E(Hq[i]) @ kq.t() / 0.1, torch.arange(len(i)))   # kra119: question -> source
        if Hc is not None:                                                     # kra122: cloze prefix -> its own sentence
            i = torch.randint(0, len(cz), (min(256, len(cz)),)); ck = torch.tensor([cz[int(t)][0] for t in i])
            loss = loss + F.cross_entropy(E(Hc[i]) @ E(Hm[ck]).t() / 0.1, torch.arange(len(i)))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad(): K = E(Hm)
    JA = []                                                                     # kra103: JEPA arms (query fn, keys, tag)
    if int(getattr(cfg, 'inf_cverify_jepa', 0)):                              # kra103: the same code trained as a proper JEPA, no negatives
        from platypus.inference.jepa import _jx_effrank
        rg = str(getattr(cfg, 'inf_cverify_jepa_regs', '') or '').strip()      # kra103c: anti-collapse terms other than SIGReg, 'kind:weight' each
        sw = str(getattr(cfg, 'inf_cverify_jepa_sigs', '') or '').strip()      # kra103b: a sweep of SIGReg weights, one arm each
        if rg: arms = [(x.split(':')[0].strip(), float(x.split(':')[1]) if ':' in x else 1.0) for x in rg.split(',') if x.strip()]
        else: arms = [('sigreg', float(x)) for x in sw.split(',') if x.strip()] if sw else [('sigreg', float(getattr(cfg, 'inf_cverify_jepa_sig', 0.05)))]
        RN = {'sigreg': 'SIGReg', 'vicreg': 'VICReg variance + covariance', 'svreg': 'SVReg variance floor', 'none': 'no regulariser'}
        for kind, lam in arms:
            t1 = time.time(); JQ, JK, jl, jr, jmc = _cverify_jepa(cfg, Hm, Hd, dk, Hp, pk, seed, lam=lam, kind=kind)
            tag = ' JEPA CODE' if len(arms) == 1 and kind == 'sigreg' and not rg else (f' JEPA CODE sig {lam:g}' if kind == 'sigreg' else f' JEPA CODE {kind}' + (f' {lam:g}' if kind != 'none' else ''))
            JA.append((JQ, JK, tag))
            print(f"  [COMPLETE THEN VERIFY, JEPA | visit {vis + 1}] kra103{tag}: context encoder + predictor predict the EMA target "
                  f"encoder's embedding of the stored sentence (stop-gradient) from a damaged copy and from {len(pairs)} taught statements; no negatives (the wrong "
                  f"answer is never shown); {RN.get(kind, kind)}{'' if kind == 'none' else f' {lam:g}'} || final loss {jl:.3f} || effective rank of the keys (of 128): "
                  f"JEPA {jr:.1f}{' COLLAPSED' if jr < 8 else ''}, contrastive {_jx_effrank(K)[0]:.1f} || mean cosine between stored keys (uncentred) {jmc:.3f} || "
                  f"loss {'I-JEPA: layer-normed target, smooth L1, lookup centred' if str(getattr(cfg, 'inf_cverify_jepa_loss', 'cos')) == 'ln' else 'normalised distance'} || {time.time() - t1:.0f}s", flush=True)
    # ---- questions: the trunk completes (top M of k names), each completion verified against the store
    rels = sorted({e['r'] for e in facts(ents)}) or ['is linked to']
    fresh = _fresh_names(min(NQ // 2, len(T)), MB, seed)
    Q = [(e, 'taught') for e in T] + [(e, 'control, source stored') for e in Cs] + [(e, 'control, source removed') for e in Cu] + \
        [(dict(A=n, r=rs.choice(rels), ans=None, d=T[0]['d']), 'fresh') for n in fresh]
    rows = []; stm = []
    QC = [(e, grp, cands(e, k)) for e, grp in Q]                                 # kra106: candidates drawn in the same order as before,
    QC = [(e, grp, cs) for e, grp, cs in QC if cs is not None]                    #   then the trunk scores every question's candidates in
    LP = {}; bysl = collections.defaultdict(list)                                 #   large batches per slot
    for qi, (e, grp, cs) in enumerate(QC):
        pb = _enc(f"It is on record that {e['A']} {e['r']} ")
        for c in cs: bysl[int(S_slot(e['d']))].append((qi, c, (pb, _enc(c + '.'))))
    for sl_, its in bysl.items():
        B_ = max(20, int(WS_BS))
        for i0 in range(0, len(its), B_):
            ch = its[i0:i0 + B_]
            for (qi, c, _), (v, _g) in zip(ch, _dw_lp_batch(model, [x[2] for x in ch], sl_)): LP[(qi, c)] = v
    for qi, (e, grp, cs) in enumerate(QC):
        sl = int(S_slot(e['d']))
        sc = np.array([LP[(qi, c)] for c in cs]); o = np.argsort(-sc)
        top = [cs[int(i)] for i in o[:Mx]]; rows.append(dict(e=e, grp=grp, cs=cs, sc=sc, topx=top, sl=sl, mg=float(sc[o[0]] - sc[o[1]])))
        for c in top: stm.append((len(rows) - 1, c, _enc(f"{e['A']} {e['r']} {c}."), sl))
        if e['ans'] and e['ans'] not in top: stm.append((len(rows) - 1, e['ans'], _enc(f"{e['A']} {e['r']} {e['ans']}."), sl))
    if len(rows) < 40: print(f"  [COMPLETE THEN VERIFY | visit {vis + 1}] {len(rows)} questions (< 40): skipped", flush=True); return
    Hs = _states(model, [(b, s) for *_, b, s in stm])
    supL, supR, supJ = [], [], [[] for _ in JA]; Hmn = F.normalize(Hm0, dim=-1)             # kra103: in chunks (GPU stores of 40k sentences)
    with torch.no_grad():
        for i0 in range(0, len(Hs), 512):
            h0 = Hs[i0:i0 + 512]; h = WF(h0); supL.append((E(h) @ K.t()).max(1).values); supR.append((h0 @ Hmn.t()).max(1).values)
            for (JQ, JK, _), sj in zip(JA, supJ): sj.append((JQ(h) @ JK.t()).max(1).values)
    supL = torch.cat(supL).numpy(); supR = torch.cat(supR).numpy()
    SUP = collections.defaultdict(dict); SUPR = collections.defaultdict(dict); SUPJ = [collections.defaultdict(dict) for _ in JA]
    for (ri, c, *_), a, b in zip(stm, supL, supR): SUP[ri][c] = float(a); SUPR[ri][c] = float(b)
    for SJ, sj in zip(SUPJ, supJ):
        for (ri, c, *_), a in zip(stm, torch.cat(sj).numpy()): SJ[ri][c] = float(a)
    dp = str(getattr(cfg, 'inf_cverify_dump', '') or '')                       # kra103e: everything the codes are trained and scored on,
    if dp:                                                                      #   saved for fast offline comparison of memory codes
        torch.save(dict(Hm=Hm0, Hd=Hd0, dk=dk, Hp=Hp0, Hn=Hn0, pk=pk, Hs=Hs, stm=[(ri, c) for ri, c, *_ in stm], npairs=len(pairs),
                        rows=[dict(grp=r['grp'], ans=r['e']['ans'], topx=r['topx'], sc=r['sc'], mg=r['mg'], cs=r['cs'],
                                   h=bool(zlib.crc32(_enc(r['e']['A'] + '|' + r['e']['r'] + '|cv')) % 2 == 0)) for r in rows]), f"{dp}_v{vis + 1}.pt")
        print(f"  [COMPLETE THEN VERIFY | visit {vis + 1}] states saved to {dp}_v{vis + 1}.pt", flush=True)
        if int(getattr(cfg, 'inf_cverify_dump_bytes', 0)):                     # kra111: per-byte states and surprisal for hierarchy tests
            torch.save(dict(mem=[(b, sl_) for b, sl_ in zip(MB, MS)], mem_h=_ws_bytes_sl(model, MB, MS), stm_b=[(x[2], x[3]) for x in stm],
                            stm_h=_ws_bytes_sl(model, [x[2] for x in stm], [x[3] for x in stm]),
                            # 12 Dec kra114: the readout's TRAINING data per byte too (damaged copies -> their sentence; taught statement right / wrong answer -> source)
                            dmg=list(dmg), dmg_h=_ws_bytes_sl(model, [_corrupt(MB[j], seed + j) for j in dmg], [MS[j] for j in dmg]),
                            pk=[j for *_, j in pairs], pp_h=_ws_bytes_sl(model, [a_ for a_, _, _, _ in pairs], [s_ for _, _, s_, _ in pairs]),
                            pn_h=_ws_bytes_sl(model, [b_ for _, b_, _, _ in pairs], [s_ for _, _, s_, _ in pairs])), f"{dp}_v{vis + 1}_bytes.pt")
            print(f"  [COMPLETE THEN VERIFY | visit {vis + 1}] per-byte states saved to {dp}_v{vis + 1}_bytes.pt", flush=True)
    codes = [('', SUP)] + [(tg, SJ) for (_, _, tg), SJ in zip(JA, SUPJ)]  # kra103: the contrastive code, then the JEPA code
    for tag, SUPX in codes:
        for M in Ms:                                                                # kra103: each candidate count reported (one lookup pass)
            for r in rows: r['top'] = r['topx'][:M]
            for ri, r in enumerate(rows):
                e = r['e']; r['t1'] = bool(e['ans'] and r['cs'][int(np.argmax(r['sc']))] == e['ans']); r['cov'] = bool(e['ans'] and e['ans'] in r['top'])
                r['pick'] = max(r['top'], key=lambda c: SUPX[ri][c]); r['sup'] = SUPX[ri][r['pick']]
                r['right'] = bool(e['ans'] and r['pick'] == e['ans']); r['wrong'] = not r['right']
                r['h'] = zlib.crc32(_enc(e['A'] + '|' + e['r'] + '|cv')) % 2 == 0
            m = lambda xs: float(np.mean(xs)) if len(xs) else float('nan'); G = lambda g: [r for r in rows if r['grp'] == g]
            look = " || ".join(f"{g.upper()} (n {len(G(g))}): trunk first {m([r['t1'] for r in G(g)]):.3f}, answer in trunk top {M} {m([r['cov'] for r in G(g)]):.3f}, "
                               f"VERIFIED first {m([r['right'] for r in G(g)]):.3f}, support {m([r['sup'] for r in G(g)]):.3f}"
                               for g in ('taught', 'control, source stored', 'control, source removed') if G(g))
            fr = G('fresh')
            print(f"  [COMPLETE THEN VERIFY | visit {vis + 1}] kra102{tag} (readout) the trunk's top {M} of {k} names of the relation, each statement looked up in {len(mem)} stored "
                  f"sentences (code{' on WHITENED states' if int(getattr(cfg, 'inf_cverify_white', 0)) else ''}: damaged copy -> sentence + {len(pairs)} taught statements -> source, {'JEPA: predicted target embedding, no negatives' if tag else 'wrong answer as hard negative'}; chance {1 / k:.3f}) || {look} || "
                  f"FRESH names (n {len(fr)}): support {m([r['sup'] for r in fr]):.3f} (any answer is false)", flush=True)
            for nm, SP in ((('LEARNED CODE', SUPX), ('RAW STATES', SUPR)) if not tag else (('LEARNED CODE', SUPX),)):
                stored = [r for r in rows if r['grp'] in ('taught', 'control, source stored')]
                tru = [SP[ri][r['e']['ans']] for ri, r in enumerate(rows) if r in stored]
                wrg = [SP[ri][c] for ri, r in enumerate(rows) if r in stored for c in r['top'] if c != r['e']['ans']]
                frs = [SP[ri][c] for ri, r in enumerate(rows) if r['grp'] == 'fresh' for c in r['top']]
                uns = [SP[ri][r['e']['ans']] for ri, r in enumerate(rows) if r['grp'] == 'control, source removed']
                print(f"  [COMPLETE THEN VERIFY, SUPPORT | visit {vis + 1}] kra102{tag} top {M} {nm}: AUC true statement (source stored, n {len(tru)}) against WRONG answers of the same "
                      f"questions {_auc2(tru, wrg):.3f} (n {len(wrg)}) | FRESH names {_auc2(tru, frs):.3f} (n {len(frs)}) | TRUE but source REMOVED {_auc2(tru, uns):.3f} (n {len(uns)})", flush=True)
            right = np.array([r['right'] for r in rows]); wrong = np.array([r['wrong'] for r in rows]); cal = np.array([r['h'] for r in rows]); ev = ~cal
            sp = np.array([r['sup'] for r in rows]); mg = np.clip(np.array([r['mg'] for r in rows]), -10, 10)
            z = lambda v: (v - v[cal].mean()) / (v[cal].std() + 1e-6); X = np.stack([z(sp), z(mg)], 1)
            w = torch.zeros(2, requires_grad=True); b0 = torch.zeros(1, requires_grad=True); ob = torch.optim.Adam([w, b0], lr=0.05)
            Xt = torch.tensor(X[cal], dtype=torch.float32); yt = torch.tensor(right[cal], dtype=torch.float32)
            for _ in range(300):
                l = F.binary_cross_entropy_with_logits(Xt @ w + b0, yt); ob.zero_grad(); l.backward(); ob.step()
            parts = []
            for nm, sc in (('SUPPORT', X[:, 0]), ('TRUNK MARGIN', X[:, 1]), ('COMBINED', X @ w.detach().numpy())):
                bd = _budget(sc, right, wrong, cal, ev)
                parts.append(f"{nm}: " + ", ".join(f"at {100 * b:.0f}% false {r_:.3f} right ({f_:.3f} false)" for b, (r_, f_) in zip((0.01, 0.02, 0.05), bd)))
            byg = " | ".join(f"{g} {m([r['right'] for r in rows if r['grp'] == g and not r['h']]):.2f}" for g in ('taught', 'control, source stored', 'control, source removed', 'fresh'))
            print(f"  [COMPLETE THEN VERIFY, BELIEF | visit {vis + 1}] kra102{tag} top {M} (readout) answering the most trusted questions first (all groups, evaluation half n {int(ev.sum())}; "
                  f"right if all answered {m(right[ev]):.3f}, by group {byg}); weights fitted on the calibration half: support {float(w.detach()[0]):.2f}, margin "
                  f"{float(w.detach()[1]):.2f} || " + " || ".join(parts), flush=True)

    model.__dict__['_cvmem'] = dict(E=E, K=K, WF=WF, vis=vis)                 # kra108: this sleep's memory code, for the system answer path's gate
    ev8 = max(1, int(getattr(cfg, 'inf_cverify_extra_every', 1) or 1)); ex8 = (vis + 1) % ev8 == 0   # kra115: evidence readouts every N visits
    if ex8 and int(getattr(cfg, 'inf_cverify_update', 0)):                              # kra109: facts that CHANGE - does memory follow the newer one?
        try: _cverify_update(model, vis, rows, stm, Hs, E, K, WF, MB, MS, src_ok, int(getattr(cfg, 'inf_cverify_update', 0)))
        except Exception as e_: print(f"  [COMPLETE THEN VERIFY, UPDATES | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if ex8 and int(getattr(cfg, 'inf_cverify_rag', 0)):                         # kra118: candidates PROPOSED BY MEMORY (read from retrieved sentences)
        try: _cverify_rag(model, cfg, vis, rows, E, K, WF, MB)
        except Exception as e_: print(f"  [COMPLETE THEN VERIFY, MEMORY PROPOSES | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if ex8 and int(getattr(cfg, 'inf_rt_eval', 0)):                             # kra121: REAL-TEXT EVALUATION of the system (whole store, Re-DocRED gold)
        try:
            from platypus.inference.rteval import rt_eval_readout
            rt_eval_readout(model, cfg, S_, S_slot, vis)
        except Exception as e_: print(f"  [REAL-TEXT SYSTEM EVALUATION | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if ex8 and int(getattr(cfg, 'inf_cverify_mdl', 0)):                         # kra117: the memory's DESCRIPTION LENGTH and redundancy pruning
        try: _cverify_mdl(model, vis, rows, stm, Hs, E, K, WF, MB, MS)
        except Exception as e_: print(f"  [COMPLETE THEN VERIFY, MEMORY DESCRIPTION LENGTH | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if int(getattr(cfg, 'inf_index_readout', 0)):                              # 14 Dec MERGE READOUTS: one index with two keys, storage by surprise
        try: _index_readout(model, cfg, vis, rows, SUP, E, K, WF, MB, MS, JA=JA)
        except Exception as e_: print(f"  [ONE INDEX | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if int(getattr(cfg, 'inf_cverify_vouch', 0)):                               # kra107: the trunk picks, memory vouches
        try: _cverify_vouch(vis, rows, SUP)
        except Exception as e_: print(f"  [COMPLETE THEN VERIFY, TRUNK PICKS | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if ex8 and int(getattr(cfg, 'inf_cverify_trace', 0)):                               # kra104b: compact evidence traces for evicted sources
        try: _cverify_trace(cfg, vis, rows, stm, Hs, E, K, WF, MB, src_ok)
        except Exception as e_: print(f"  [COMPLETE THEN VERIFY, TRACES | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if ex8 and int(getattr(cfg, 'inf_cverify_chain', 0)):                               # kra105: two-step answers, each step verified
        try: _cverify_chain(model, cfg, vis, facts(ents), MB, E, K, WF, src_ok, byr, alla, rels, S_slot, seed)
        except Exception as e_: print(f"  [COMPLETE THEN VERIFY, TWO STEPS | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if ex8 and int(getattr(cfg, 'inf_cverify_open', 0)):                                # kra104a: the trunk's OWN candidates instead of a list of 20
        try: _cverify_open(model, cfg, vis, rows, E, K, WF)
        except Exception as e_: print(f"  [COMPLETE THEN VERIFY, OPEN | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)


def _cverify_jepa(cfg, Hm, Hd, dk, Hp, pk, seed, lam=None, kind='sigreg'):
    """11 Dec kra103 THE MEMORY CODE TRAINED AS A PROPER JEPA (I-JEPA / LeJEPA recipe, on the same trunk states as the contrastive code): a
    context encoder and a predictor predict, in latent space, the TARGET encoder's embedding of a stored sentence - from a damaged copy of
    it (20% of bytes dropped) and from a taught statement of a fact it holds. The target encoder is an EMA of the context encoder under
    stop-gradient; the loss is the distance between normalised prediction and target; there are NO negatives (the wrong answer is never
    shown); SIGReg (LeJEPA) on the context embeddings guards against collapse. Lookup: predictor(context(statement)) against
    target(stored sentence). Returns (query function, keys, final loss, effective rank of the keys)."""
    import copy
    from platypus.inference.jepa import _sigreg_le, _svreg, _jx_effrank
    g = torch.Generator().manual_seed(seed + 7); torch.manual_seed(seed + 7)
    D = Hm.shape[1]; ctx = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 128)); tgt = copy.deepcopy(ctx)
    for p in tgt.parameters(): p.requires_grad_(False)
    prd = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
    opt = torch.optim.AdamW(list(ctx.parameters()) + list(prd.parameters()), lr=1e-3, weight_decay=0.05)
    S = int(getattr(cfg, 'inf_cverify_steps', 1500)); lam = float(getattr(cfg, 'inf_cverify_jepa_sig', 0.05)) if lam is None else float(lam); m0 = float(getattr(cfg, 'inf_cverify_jepa_ema', 0.996))
    lk = str(getattr(cfg, 'inf_cverify_jepa_loss', 'cos'))                    # kra103d: 'ln' = I-JEPA's loss (layer-normed target, smooth L1,
    if lk == 'ln':                                                              #   no normalising of the prediction) - closes the shortcut
        dist = lambda z, t: F.smooth_l1_loss(prd(z), F.layer_norm(t, t.shape[-1:]))  #   seen in kra103c: one shared direction, loss ~0
    else:
        dist = lambda z, t: (F.normalize(prd(z), dim=-1) - F.normalize(t, dim=-1)).pow(2).sum(-1).mean()
    last = []
    for s in range(S):
        i = torch.randint(0, len(dk), (256,), generator=g)
        with torch.no_grad(): t1 = tgt(Hm[dk[i]])
        zc = ctx(Hd[i]); loss = dist(zc, t1)
        if Hp is not None and pk is not None and len(pk):
            j = torch.randint(0, len(pk), (min(256, len(pk)),), generator=g)
            with torch.no_grad(): t2 = tgt(Hm[pk[j]])
            zq = ctx(Hp[j]); loss = loss + dist(zq, t2); zc = torch.cat([zc, zq])
        lp = float(loss)
        if kind == 'sigreg':
            if lam > 0: loss = loss + lam * _sigreg_le(zc, gen_=g)
        elif kind != 'none' and lam > 0:                                        # kra103c: VICReg / SVReg on the context embeddings of
            za = torch.cat([zc, ctx(Hm[dk[i]])])                                #   damaged copies, statements AND clean stored sentences
            loss = loss + lam * (_vicreg(za) if kind == 'vicreg' else _svreg(za, gen_=g))
        opt.zero_grad(); loss.backward(); opt.step()
        mom = m0 + (1 - m0) * s / max(1, S - 1)
        with torch.no_grad():
            for pt, pc in zip(tgt.parameters(), ctx.parameters()): pt.mul_(mom).add_(pc.detach(), alpha=1 - mom)
        if s >= S - 50: last.append(lp)
    ctx.eval(); prd.eval()
    with torch.no_grad():
        Kr = tgt(Hm); Kn = F.normalize(Kr, dim=-1); smp = Kn[torch.randperm(len(Kn), generator=g)[:500]]
        mc = float((smp @ smp.t()).fill_diagonal_(0).sum() / max(1, len(smp) * (len(smp) - 1)))   # mean cosine between stored keys, uncentred
        if lk == 'ln':                                                          # kra103d: keys and queries centred on the store's mean key
            Kr = F.layer_norm(Kr, Kr.shape[-1:]); mu = Kr.mean(0); K = F.normalize(Kr - mu, dim=-1)
            return (lambda H: F.normalize(prd(ctx(H)) - mu, dim=-1)), K, float(np.mean(last)), _jx_effrank(K)[0], mc
        K = Kn
    return (lambda H: F.normalize(prd(ctx(H)), dim=-1)), K, float(np.mean(last)), _jx_effrank(K)[0], mc


def _vicreg(z, cov_w=0.04):
    """11 Dec kra103c VICReg (Bardes, Ponce & LeCun, ICLR 2022) without its invariance term (the JEPA prediction loss plays that part):
    a hinge keeping every embedding dimension's standard deviation at 1 or more, plus the squared off-diagonal covariances (decorrelation),
    at the paper's ratio (variance 25 : covariance 1, i.e. 1 : 0.04)"""
    z = z - z.mean(0); std = torch.sqrt(z.var(0) + 1e-4); var = F.relu(1 - std).mean()
    c = (z.t() @ z) / max(1, len(z) - 1); off = c - torch.diag(torch.diag(c))
    return var + cov_w * off.pow(2).sum() / z.shape[1]


def _belief_lines(sup_pick, right, cal):
    """right answers (share of the evaluation half) at 1/2/5% wrong when answering the highest-support questions first (support only)"""
    sp = np.asarray(sup_pick, float); right = np.asarray(right, bool); cal = np.asarray(cal, bool); ev = ~cal
    bd = _budget((sp - sp[cal].mean()) / (sp[cal].std() + 1e-6), right, ~right, cal, ev)
    return ", ".join(f"at {100 * b:.0f}% false {r_:.3f} right ({f_:.3f} false)" for b, (r_, f_) in zip((0.01, 0.02, 0.05), bd))


def _cverify_trace(cfg, vis, rows, stm, Hs, E, K, WF, MB, src_ok):
    """12 Dec kra104b COMPACT EVIDENCE TRACES (gap 2: a consolidated fact whose source sentence is evicted can no longer be vouched for).
    Half the TAUGHT facts (by hash) have their source sentence EVICTED from the store. Four stores are compared with the same whitened
    contrastive code: SOURCE STORED (as now) | EVICTED, nothing kept | EVICTED + BYTE TRACE (the canonical statement 'A r C.' kept as bytes,
    re-encoded by each sleep's code) | EVICTED + LATENT TRACE (the statement's 128-d key kept at int8). Reported for the evicted facts:
    verified first among the trunk's top 10, AUC of the true statement against WRONG answers and against FRESH-name statements, and over all
    questions right answers at 1/2/5% wrong (support only); plus the bytes kept per fact (MDL cost) and how often a WRONG answer's support
    beats every stored key's support for a fresh name (false acceptance through a trace)."""
    M = 10; ix = {}
    for k_, (ri, c) in enumerate((x[0], x[1]) for x in stm): ix[(ri, c)] = k_
    ev_rows = [ri for ri, r in enumerate(rows) if r['grp'] == 'taught' and zlib.crc32(_enc(r['e']['A'] + '|' + r['e']['r'] + '|ev')) % 2 == 0]
    if len(ev_rows) < 20: print(f"  [COMPLETE THEN VERIFY, TRACES | visit {vis + 1}] {len(ev_rows)} evicted facts: skipped", flush=True); return
    drop = torch.zeros(len(MB), dtype=torch.bool); sb = []
    for ri in ev_rows:
        e = rows[ri]['e']
        for j, b in enumerate(MB):
            if src_ok(b, e): drop[j] = True; sb.append(len(b))
    with torch.no_grad():
        Q = torch.cat([E(WF(Hs[i:i + 512])) for i in range(0, len(Hs), 512)])
        Tq = Q[[ix[(ri, rows[ri]['e']['ans'])] for ri in ev_rows]]                           # the true statements' keys (the traces)
        sc = Tq.abs().amax(1, keepdim=True).clamp(min=1e-6) / 127; Tl = F.normalize(torch.round(Tq / sc).clamp(-127, 127) * sc, dim=-1)
    Kev = K[~drop]
    stores = [('SOURCE STORED', K), ('EVICTED, NOTHING KEPT', Kev), ('EVICTED + BYTE TRACE', torch.cat([Kev, Tq])), ('EVICTED + LATENT TRACE int8', torch.cat([Kev, Tl]))]
    tb = [len(_enc(f"{rows[ri]['e']['A']} {rows[ri]['e']['r']} {rows[ri]['e']['ans']}.")) for ri in ev_rows]
    evs = set(ev_rows); parts = []
    for nm, KK in stores:
        with torch.no_grad(): sup = torch.cat([(Q[i:i + 2048] @ KK.t()).max(1).values for i in range(0, len(Q), 2048)]).numpy()
        S = {}
        for (ri, c), v in zip(((x[0], x[1]) for x in stm), sup): S.setdefault(ri, {})[c] = float(v)
        vf, tru, wrg, frs, spk, rt, cal = [], [], [], [], [], [], []
        for ri, r in enumerate(rows):
            top = r['topx'][:M]; pick = max(top, key=lambda c: S[ri][c]); ok = bool(r['e']['ans'] and pick == r['e']['ans'])
            spk.append(S[ri][pick]); rt.append(ok); cal.append(zlib.crc32(_enc(r['e']['A'] + '|' + r['e']['r'] + '|cv')) % 2 == 0)
            if ri in evs: vf.append(ok); tru.append(S[ri][r['e']['ans']]); wrg += [S[ri][c] for c in top if c != r['e']['ans']]
            if r['grp'] == 'fresh': frs += [S[ri][c] for c in top]
        parts.append(f"{nm}: evicted facts verified first {np.mean(vf):.3f}, AUC true vs WRONG {_auc2(tru, wrg):.3f}, vs FRESH {_auc2(tru, frs):.3f} | all questions "
                     + _belief_lines(spk, rt, cal))
    print(f"  [COMPLETE THEN VERIFY, TRACES | visit {vis + 1}] kra104b (readout) {len(ev_rows)} TAUGHT facts with their source sentence EVICTED "
          f"({int(drop.sum())} sentences, mean {np.mean(sb) if sb else float('nan'):.0f} bytes); trace kept per fact: BYTES mean {np.mean(tb):.0f} | "
          f"LATENT 128 bytes (int8) || " + " || ".join(parts), flush=True)


def _open_cands(model, A, r, sl, m):
    """12 Dec kra104a the trunk's OWN candidate answers: its top m first bytes after 'It is on record that A r ', each continued greedily
    to '.' (no list of names is given)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.realchain import _greedy_batch
    pb = _enc(f"It is on record that {A} {r} "); X, _ = _ws_batch(model, [pb + b' '])
    with torch.no_grad(): lg = _ws_run(model, X, sl)[0, len(pb) - 1].float()
    fb = [int(i) for i in torch.topk(lg, m).indices if int(i) not in (10, 46, 32)]
    outs = _greedy_batch(model, [pb + bytes([b]) for b in fb], sl, 30)
    cs = []
    for b, o in zip(fb, outs):
        c = (bytes([b]).decode('latin-1') + o).strip().rstrip('.').strip()
        if c and c not in cs: cs.append(c)
    return cs


def _open_cands_many(model, items, m, vis=None):
    """12 Dec kra119 SPEED: _open_cands for many questions at once - first bytes from one pass per chunk of 256 prompts, then every
    (question, first byte) continued greedily together (kra118 G4: one question at a time made 33,280 trunk passes, 216 s, in one sleep).
    items: (A, r, slot). Results are cached for the sleep (both open-question readouts ask the same questions)."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.realchain import _greedy_batch
    C9 = model.__dict__.setdefault('_ocache', {})
    if C9.get('vis') != vis: C9.clear(); C9['vis'] = vis
    out = [None] * len(items); by = collections.defaultdict(list)
    for i, (A, r, sl) in enumerate(items):
        k = (A, r, int(sl), m)
        if k in C9: out[i] = C9[k]
        else: by[int(sl)].append(i)
    for sl, ix in by.items():
        pbs = {i: _enc(f"It is on record that {items[i][0]} {items[i][1]} ") for i in ix}; jobs = []
        for c0 in range(0, len(ix), 256):
            ch = ix[c0:c0 + 256]; X, _ = _ws_batch(model, [pbs[i] + b' ' for i in ch])
            with torch.no_grad(): lg = _ws_run(model, X, sl).float()
            for r_, i in enumerate(ch):
                p = min(len(pbs[i]) - 1, lg.shape[1] - 1)
                for b in [int(t) for t in torch.topk(lg[r_, p], m).indices if int(t) not in (10, 46, 32)]: jobs.append((i, b))
        outs = [o for c0 in range(0, len(jobs), 256) for o in _greedy_batch(model, [pbs[i] + bytes([b]) for i, b in jobs[c0:c0 + 256]], sl, 30)]
        res = collections.defaultdict(list)
        for (i, b), o in zip(jobs, outs):
            c = (bytes([b]).decode('latin-1') + o).strip().rstrip('.').strip()
            if c and c not in res[i]: res[i].append(c)
        for i in ix:
            out[i] = res[i]; C9[(items[i][0], items[i][1], int(items[i][2]), m)] = res[i]
    return out


def _cverify_open(model, cfg, vis, rows, E, K, WF):
    """12 Dec kra104a COMPLETE, THEN VERIFY WITH THE TRUNK'S OWN CANDIDATES (gap 3: the readout so far picks among 20 names it is given).
    For each question the trunk proposes up to inf_cverify_open answers (top first bytes, each continued greedily); each statement 'A r C.'
    is looked up with the whitened contrastive code; the answer is the candidate with the most support. Reported per group: the trunk's
    greedy answer right, the right answer among its own candidates (coverage), VERIFIED first, candidates that are names read in the
    relation vs new strings; and right answers at 1/2/5% wrong over all questions (support only; fresh names: any answer is false)."""
    m = int(getattr(cfg, 'inf_cverify_open', 10)); nmax = int(getattr(cfg, 'inf_cverify_open_n', 150)); t0 = time.time()
    by = collections.defaultdict(list)
    for ri, r in enumerate(rows): by[r['grp']].append(ri)
    sel = [ri for g in ('taught', 'control, source stored', 'control, source removed', 'fresh') for ri in by[g][:nmax]]
    known = {c for r in rows for c in r['cs']}
    C, St = [], []
    CL = _open_cands_many(model, [(rows[ri]['e']['A'], rows[ri]['e']['r'], rows[ri]['sl']) for ri in sel], m, vis) if int(getattr(cfg, 'inf_lean2', 0)) >= 3 \
        else [_open_cands(model, rows[ri]['e']['A'], rows[ri]['e']['r'], rows[ri]['sl'], m) for ri in sel]   # kra119: batched (lean 3)
    for ri, cs in zip(sel, CL):
        r = rows[ri]; C.append(cs)
        for c in cs: St.append((ri, c, _enc(f"{r['e']['A']} {r['e']['r']} {c}."), r['sl']))
    if not St: print(f"  [COMPLETE THEN VERIFY, OPEN | visit {vis + 1}] no candidates: skipped", flush=True); return
    Hs = _states(model, [(b, s) for *_, b, s in St])
    with torch.no_grad(): sup = torch.cat([(E(WF(Hs[i:i + 512])) @ K.t()).max(1).values for i in range(0, len(Hs), 512)]).numpy()
    S = collections.defaultdict(dict)
    for (ri, c, *_), v in zip(St, sup): S[ri][c] = float(v)
    m_ = lambda xs: float(np.mean(xs)) if len(xs) else float('nan'); G = collections.defaultdict(lambda: collections.defaultdict(list)); spk, rt, cal = [], [], []
    for ri, cs in zip(sel, C):
        r = rows[ri]; ans = r['e']['ans']; g = r['grp']
        if not cs: G[g]['first'].append(False); G[g]['cov'].append(False); G[g]['ver'].append(False); continue
        pick = max(cs, key=lambda c: S[ri][c]); ok = bool(ans and pick == ans)
        G[g]['first'].append(bool(ans and cs[0] == ans)); G[g]['cov'].append(bool(ans and ans in cs)); G[g]['ver'].append(ok)
        G[g]['known'].append(m_([c in known for c in cs])); G[g]['n'].append(len(cs))
        spk.append(S[ri][pick]); rt.append(ok); cal.append(zlib.crc32(_enc(r['e']['A'] + '|' + r['e']['r'] + '|cv')) % 2 == 0)
    look = " || ".join(f"{g.upper()} (n {len(G[g]['ver'])}): trunk first {m_(G[g]['first']):.3f}, answer among its own candidates {m_(G[g]['cov']):.3f}, VERIFIED first "
                       f"{m_(G[g]['ver']):.3f}, candidates {m_(G[g]['n']):.1f} ({m_(G[g]['known']):.2f} names read)" for g in ('taught', 'control, source stored', 'control, source removed', 'fresh') if G[g]['ver'])
    print(f"  [COMPLETE THEN VERIFY, OPEN | visit {vis + 1}] kra104a (readout) the trunk's OWN candidates (top {m} first bytes, each continued greedily; no list given), "
          f"each statement looked up with the whitened contrastive code || {look} || all questions: {_belief_lines(spk, rt, cal) if len(spk) > 20 else 'too few'} || "
          f"{time.time() - t0:.0f}s", flush=True)


def _cverify_chain(model, cfg, vis, F_, MB, E, K, WF, src_ok, byr, alla, rels, S_slot, seed):
    """12 Dec kra105 TWO-STEP ANSWERS, EACH STEP VERIFIED (gap 1). Chains are built from facts the model reads: 'A r1 B' and 'B r2 C' (B is
    the object of one fact and the subject of another); the question is A -r1-> ? -r2-> ?, answer C (never stated anywhere). Step 1: the
    trunk ranks 20 names of r1 (B among them) and its top M are each looked up as 'A r1 b.' with the whitened contrastive code; the 2 best
    supported bridges go on. Step 2: for each bridge the trunk ranks 20 names of r2 (C among them) and its top M are looked up as 'b r2 c.'.
    BELIEF of a chain = the weaker of its two supports; the answer is the chain with the most belief. Groups: BOTH PREMISES STORED | SECOND
    PREMISE'S SOURCE REMOVED (C cannot be vouched for) | FRESH subject (never read: any answer is false). Baselines: the trunk's own chain
    (its first bridge, then its first answer, no lookup). Reported: bridge right, answer right (trunk chain / verified), right answers at
    1/2/5% wrong over all chains (belief only)."""
    from platypus.inference.distill import _dw_lp_batch
    n = int(getattr(cfg, 'inf_cverify_chain', 150)); M = int(getattr(cfg, 'inf_cverify_top2', 0)) or 10; t0 = time.time()
    rs = random.Random(seed + 505); rr = np.random.RandomState(seed + 505)
    bys = collections.defaultdict(list)
    for e in F_:
        if isinstance(e.get('ans'), str): bys[e['A']].append(e)
    has = lambda e: any(src_ok(b, e) for b in MB)
    ch = []
    for e1 in F_:
        if not isinstance(e1.get('ans'), str): continue
        for e2 in bys.get(e1['ans'], []):
            if e2['ans'] != e1['A'] and e2 is not e1: ch.append((e1, e2))     # kra105b: same-relation chains too (child of a child)
    rs.shuffle(ch); ok_ = []
    for e1, e2 in ch:
        if has(e1) and has(e2): ok_.append((e1, e2))
        if len(ok_) >= 2 * n: break
    if len(ok_) < 20: print(f"  [COMPLETE THEN VERIFY, TWO STEPS | visit {vis + 1}] {len(ok_)} chains with both premises stored (of {len(ch)} chains): skipped", flush=True); return
    rem = [c for c in ok_ if zlib.crc32(_enc(c[0]['A'] + '|' + c[1]['r'] + '|rm')) % 3 == 0][:n // 2]
    sto = [c for c in ok_ if c not in rem][:n]
    drop = torch.zeros(len(MB), dtype=torch.bool)
    for _, e2 in rem:
        for j, b in enumerate(MB):
            if src_ok(b, e2): drop[j] = True
    Kr = K[~drop]
    fr = _fresh_names(min(n // 2, 100), MB, seed + 505); allr = sorted(byr)
    def names(r, must, k=20):
        oth = sorted(byr[r] - {must}) if r in byr else []; oth = oth if len(oth) >= k - 1 else sorted(set(alla) - {must})
        pick = [oth[int(i)] for i in rr.choice(len(oth), min(k - (1 if must else 0), len(oth)), replace=False)]
        return ([must] if must else []) + pick
    def look(KK, stms):                                                          # support of each statement (A, r, c, slot) in store KK
        if not stms: return []
        H = _states(model, [(_enc(f"{a} {r} {c}."), sl) for a, r, c, sl in stms])
        with torch.no_grad(): return torch.cat([(E(WF(H[i:i + 512])) @ KK.t()).max(1).values for i in range(0, len(H), 512)]).tolist()
    def rank(a, r, cs, sl):
        sc = np.array([v for v, _ in _dw_lp_batch(model, [(_enc(f"It is on record that {a} {r} "), _enc(c + '.')) for c in cs], sl)]); return [cs[int(i)] for i in np.argsort(-sc)]
    Q = [(e1['A'], e1['r'], e1['ans'], e2['r'], e2['ans'], int(S_slot(e1['d'])), 'both premises stored', K) for e1, e2 in sto] + \
        [(e1['A'], e1['r'], e1['ans'], e2['r'], e2['ans'], int(S_slot(e1['d'])), "second premise's source removed", Kr) for e1, e2 in rem]
    sl0 = Q[0][5]
    for nm in fr:
        r1 = rs.choice(allr); r2 = rs.choice([x for x in allr if x != r1] or allr); Q.append((nm, r1, None, r2, None, sl0, 'fresh subject', K))
    R = collections.defaultdict(lambda: collections.defaultdict(list)); bel, rt, cal = [], [], []
    for A, r1, B, r2, C, sl, g, KK in Q:
        o1 = rank(A, r1, names(r1, B), sl); top1 = o1[:M]; s1 = look(KK, [(A, r1, b, sl) for b in top1])
        brs = [top1[i] for i in np.argsort(-np.array(s1))[:2]]; sb = dict(zip(top1, s1))
        tc = rank(o1[0], r2, names(r2, C), sl)[0]                                 # the trunk's own chain: its first bridge, then its first answer
        best = (-9.0, None, None)
        for b in brs:
            o2 = rank(b, r2, names(r2, C), sl)[:M]; s2 = look(KK, [(b, r2, c, sl) for c in o2])
            for c, v in zip(o2, s2):
                bv = min(sb[b], v)
                if bv > best[0]: best = (bv, b, c)
        ok = bool(C and best[2] == C)
        R[g]['tb'].append(bool(B and o1[0] == B)); R[g]['tc'].append(bool(C and tc == C)); R[g]['vb'].append(bool(B and best[1] == B)); R[g]['vc'].append(ok)
        bel.append(best[0]); rt.append(ok); cal.append(zlib.crc32(_enc(A + '|' + r1 + '|' + r2 + '|cc')) % 2 == 0)
    m_ = lambda xs: float(np.mean(xs)) if xs else float('nan')
    look_ = " || ".join(f"{g.upper()} (n {len(R[g]['vc'])}): TRUNK'S OWN CHAIN bridge {m_(R[g]['tb']):.3f}, answer {m_(R[g]['tc']):.3f} | VERIFIED bridge "
                        f"{m_(R[g]['vb']):.3f}, answer {m_(R[g]['vc']):.3f}" for g in ('both premises stored', "second premise's source removed", 'fresh subject') if R[g]['vc'])
    print(f"  [COMPLETE THEN VERIFY, TWO STEPS | visit {vis + 1}] kra105 (readout) A -r1-> ? -r2-> ? from facts read (the answer never stated): each step the "
          f"trunk's top {M} of 20 names, each looked up with the whitened contrastive code, 2 bridges kept; belief = the weaker step's support (chance "
          f"answer 0.050) || {look_} || all chains, by belief: {_belief_lines(bel, rt, cal)} || {time.time() - t0:.0f}s", flush=True)


def _surprise_bpb(model, bs, sl):
    """mean surprisal (bits a byte) of each byte string under the trunk through slot sl (first byte excluded)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    out = [float('nan')] * len(bs); order = sorted(range(len(bs)), key=lambda i: len(bs[i])); B_ = max(1, int(WS_BS))
    for i0 in range(0, len(order), B_):
        ix = order[i0:i0 + B_]; ch = [bs[i] for i in ix]; X, M_ = _ws_batch(model, ch)
        with torch.no_grad(): lg = F.log_softmax(_ws_run(model, X, sl).float(), -1)
        T_ = lg.shape[1]; nll = -lg.gather(-1, X[:, 1:T_ + 1, None].to(lg.device)).squeeze(-1) / np.log(2)
        from platypus.inference.closed_form import _vec_on, _vals
        if _vec_on(model):                                                     # kra179: the same per-row means, one copy per batch
            v9 = _vals([nll[j, :max(1, min(len(b) - 1, T_))].mean() for j, b in enumerate(ch)])
            for j, i in enumerate(ix): out[i] = float(v9[j])
            continue
        for j, (i, b) in enumerate(zip(ix, ch)):
            n = max(1, min(len(b) - 1, T_)); out[i] = float(nll[j, :n].mean())
    return out


def _index_readout(model, cfg, vis, rows, SUP, E, K, WF, MB, MS, JA=None):
    """14 Dec MERGE READOUTS (one episodic index; storage by surprise; one familiarity + recollection judgement), on the complete-then-verify
    questions (same candidates, same groups). Arms: TRUNK first; CODE (whitened learned key) verified first; BYTE IDENTITY index (stored
    sentences holding the subject's bytes: a candidate is supported when one also holds its bytes; ties by the trunk); TWO-KEY index (byte
    support, then code support). Judgement: familiarity (trunk margin) + recollection (two-key support), answered most-trusted first, right at
    1/2/5% false. Storage by SURPRISE: the store's sentences ranked by the trunk's bits a byte; the byte index rebuilt from the most surprising
    half vs a random half - how many sources each keeps, and the byte arm's answers with each."""
    t0 = time.time(); sel = list(range(len(rows))); m_ = lambda xs: float(np.mean(xs)) if len(xs) else float('nan')
    subj = sorted({rows[ri]['e']['A'] for ri in sel}); sb = {a: _enc(a) for a in subj}
    hold = {a: [j for j, b in enumerate(MB) if sb[a] in b] for a in subj}                          # byte identity: sentences holding the subject
    def bsup(ri, c, keep=None):
        cb = _enc(c); return any(cb in MB[j] for j in hold[rows[ri]['e']['A']] if keep is None or j in keep)
    ex = collections.defaultdict(dict)                                                              # code support for byte-held candidates not yet scored
    need = [(ri, c) for ri in sel for c in rows[ri]['cs'] if c not in SUP[ri] and bsup(ri, c)]
    if need:
        Hn = _states(model, [(_enc(f"{rows[ri]['e']['A']} {rows[ri]['e']['r']} {c}."), rows[ri]['sl']) for ri, c in need])
        with torch.no_grad(): sv = torch.cat([(E(WF(Hn[i:i + 512])) @ K.t()).max(1).values for i in range(0, len(Hn), 512)]).numpy()
        for (ri, c), v in zip(need, sv): ex[ri][c] = float(v)
    cs_ = lambda ri, c: SUP[ri].get(c, ex[ri].get(c, -1.0))
    trunk_rank = lambda ri: [rows[ri]['cs'][int(i)] for i in np.argsort(-rows[ri]['sc'])]
    arms = collections.defaultdict(lambda: collections.defaultdict(list)); jud = dict(sp=[], rt=[], cal=[]); fam = dict(sp=[], rt=[], cal=[])
    for ri in sel:
        r = rows[ri]; ans = r['e']['ans']; g = r['grp']; tr = trunk_rank(ri); top = r['topx']
        picks = {'TRUNK first': tr[0], 'CODE verified first': max(top, key=lambda c: cs_(ri, c))}
        bh = [c for c in tr if bsup(ri, c)]; picks['BYTE INDEX'] = bh[0] if bh else None
        cand = list(dict.fromkeys(top + bh)); picks['TWO-KEY INDEX'] = max(cand, key=lambda c: (2.0 if bsup(ri, c) else 0.0) + cs_(ri, c))
        for k_, pk in picks.items():
            arms[k_][g].append(pk is not None and ans is not None and pk == ans); arms[k_][g + ' wrong'].append(pk is not None and pk != ans)
        p2 = picks['TWO-KEY INDEX']; cal = zlib.crc32(_enc(r['e']['A'] + '|' + r['e']['r'] + '|ix')) % 2 == 0
        jud['sp'].append((2.0 if bsup(ri, p2) else 0.0) + cs_(ri, p2) + 0.1 * float(np.clip(r['mg'], -10, 10))); jud['rt'].append(bool(ans and p2 == ans)); jud['cal'].append(cal)
        fam['sp'].append(float(np.clip(r['mg'], -10, 10))); fam['rt'].append(bool(ans and tr[0] == ans)); fam['cal'].append(cal)
    G = ('taught', 'control, source stored', 'control, source removed', 'fresh')
    ln = " || ".join(f"{k_}: " + " | ".join(f"{g} right {m_(arms[k_][g]):.2f} wrong {m_(arms[k_][g + ' wrong']):.2f}" for g in G if arms[k_][g]) for k_ in arms)
    l3 = ''
    if JA:                                                                                          # 15 Dec kra130: THREE KEYS (bytes + whitened code + JEPA code)
        try: l3 = _three_key(model, vis, rows, sel, JA, E, K, WF, MB, bsup, cs_, trunk_rank, arms, G, m_)
        except Exception as e_: l3 = f" || THREE KEYS unavailable: {type(e_).__name__}: {e_}"[:300]
    # storage by surprise
    bpb = np.array(_surprise_bpb_sl(model, MB, MS)); ok = np.isfinite(bpb); n2 = int(ok.sum()) // 2
    hi = set(np.argsort(-np.where(ok, bpb, -1e9))[:n2].tolist()); rnd = set(random.Random(vis + 17).sample([j for j in range(len(MB)) if ok[j]], n2))
    oo = np.argsort(np.where(ok, bpb, np.inf)); nv = int(ok.sum()); mid = set(oo[nv // 4: nv // 4 + n2].tolist())   # 14 Dec: GOLDILOCKS band (Kidd et al.
    st = []                                                                                                     #   2012): the middle half of surprise
    arms_st = [('SURPRISING half', hi), ('MIDDLE half (Goldilocks)', mid), ('RANDOM half', rnd)]
    nov_note = ''
    try:                                                                                        # 15 Dec kra142 LATENT NOVELTY (Goldilocks on meaning, not spelling):
        jx = [j for j in range(len(MB)) if ok[j]]                                               #   1 - the highest cosine of a stored sentence's whitened code
        Hs = _states(model, [(MB[j], MS[j]) for j in jx])                                       #   to any OTHER stored sentence's (near-duplicates score low)
        with torch.no_grad():
            Zs = torch.cat([F.normalize(E(WF(Hs[i:i + 512])), dim=-1) for i in range(0, len(Hs), 512)])
            mxl = []
            for i in range(0, len(Zs), 512):
                S_ = Zs[i:i + 512] @ Zs.t(); r_ = torch.arange(S_.shape[0]); S_[r_, i + r_] = -1.0; mxl.append(S_.max(1).values)
            mx = torch.cat(mxl).cpu().numpy()
        nov = np.full(len(MB), np.nan); nov[jx] = 1.0 - mx; okn = np.isfinite(nov); nn = int(okn.sum()); h2 = nn // 2
        on = np.argsort(np.where(okn, -nov, np.inf)); arms_st.append(('LATENT-NOVEL half', set(on[:h2].tolist())))
        om = np.argsort(np.where(okn, nov, np.inf)); arms_st.append(('LATENT MIDDLE half (Goldilocks on meaning)', set(om[nn // 4: nn // 4 + h2].tolist())))
        nov_note = f" | latent novelty median {np.nanmedian(nov):.3f}"
    except Exception as e_: nov_note = f" | LATENT NOVELTY unavailable ({type(e_).__name__}: {e_})"[:160]
    for nm, keep in arms_st:
        kept = collections.defaultdict(list); rt = collections.defaultdict(list)
        for ri in sel:
            r = rows[ri]; ans = r['e']['ans']; g = r['grp']
            if not ans or g == 'control, source removed': continue
            kept[g].append(bsup(ri, ans, keep)); bh = [c for c in trunk_rank(ri) if bsup(ri, c, keep)]; rt[g].append(bool(bh) and bh[0] == ans)
        st.append(f"{nm}: source kept " + ", ".join(f"{g} {m_(kept[g]):.2f}" for g in kept) + "; byte index right " + ", ".join(f"{g} {m_(rt[g]):.2f}" for g in rt))
    print(f"  [ONE INDEX | visit {vis + 1}] (readout, inf_index_readout; {len(sel)} questions, {len(MB)} stored sentences) || {ln} || JUDGEMENT, familiarity (trunk margin) "
          f"+ recollection (two-key support): {_belief_lines(jud['sp'], jud['rt'], jud['cal'])} | familiarity alone: {_belief_lines(fam['sp'], fam['rt'], fam['cal'])} || "
          f"STORAGE BY SURPRISE (bits a byte, median {np.nanmedian(bpb):.2f}{nov_note}): " + " || ".join(st) + f" || {time.time() - t0:.0f}s", flush=True)
    if l3: print(f"  [ONE INDEX, THREE KEYS | visit {vis + 1}] (readout, inf_index_readout with inf_cverify_jepa){l3}", flush=True)


def _fit_rank(X, y, cal):
    """logistic weights fitted on the calibration half (standardised on it); returns scores for every row and the weights"""
    X = np.asarray(X, float); cal = np.asarray(cal, bool); mu = X[cal].mean(0); sd = X[cal].std(0) + 1e-6; Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], requires_grad=True); b0 = torch.zeros(1, requires_grad=True); ob = torch.optim.Adam([w, b0], lr=0.05)
    Xt = torch.tensor(Z[cal], dtype=torch.float32); yt = torch.tensor(np.asarray(y, float)[cal], dtype=torch.float32)
    for _ in range(300):
        l = F.binary_cross_entropy_with_logits(Xt @ w + b0, yt); ob.zero_grad(); l.backward(); ob.step()
    wd = w.detach().numpy(); return Z @ wd, wd


def _three_key(model, vis, rows, sel, JA, E, K, WF, MB, bsup, cs_, trunk_rank, arms, G, m_):
    """15 Dec kra130 THREE-KEY INDEX (readout): the two-key index (byte identity, whitened contrastive code) plus the JEPA memory code (kra103,
    predictive, no negatives) as a third key. Candidates = the trunk's top + byte-held names; JEPA support = cosine of the statement's prediction
    to its nearest stored key. Arms: JEPA verified first; THREE-KEY (byte + z(code) + z(JEPA)). CODES AGREE = the whitened and JEPA codes' nearest
    stored sentence is the same. Judgements fitted on the calibration half (weights printed): TWO-KEY (byte, code, margin) vs THREE-KEY (byte,
    code, JEPA, agree, margin), right at 1/2/5% false; byte identity ranks first (as in the two-key arm). SOURCE FOUND: for true statements whose source is stored, does each code's nearest stored
    sentence hold the subject and the answer (whitened, JEPA, either)."""
    pick = [a for a in JA if 'vicreg' in a[2]] or JA; JQ, JK, tg = pick[0]
    items = list(dict.fromkeys((ri, c) for ri in sel for c in list(rows[ri]['topx']) + [c for c in rows[ri]['cs'] if bsup(ri, c)] + ([rows[ri]['e']['ans']] if rows[ri]['e']['ans'] else [])))
    Hn = _states(model, [(_enc(f"{rows[ri]['e']['A']} {rows[ri]['e']['r']} {c}."), rows[ri]['sl']) for ri, c in items])
    js, jn, wn, wv = {}, {}, {}, {}
    with torch.no_grad():
        for i0 in range(0, len(Hn), 512):
            h = WF(Hn[i0:i0 + 512]); sj = JQ(h) @ JK.t(); sw = E(h) @ K.t()
            for (key, a, b, c2, d) in zip(items[i0:i0 + 512], sj.max(1).values.tolist(), sj.argmax(1).tolist(), sw.argmax(1).tolist(), sw.max(1).values.tolist()):
                js[key] = a; jn[key] = b; wn[key] = c2; wv[key] = d
    allj = np.array(list(js.values())); allc = np.array([cs_(ri, c) for ri, c in items])
    zj = lambda v: (v - allj.mean()) / (allj.std() + 1e-6); zc = lambda v: (v - allc.mean()) / (allc.std() + 1e-6)
    F2, F3, rt2, rt3, cal = [], [], [], [], []; agree_r = collections.defaultdict(list); found = collections.defaultdict(lambda: collections.defaultdict(list))
    for ri in sel:
        r = rows[ri]; ans = r['e']['ans']; g = r['grp']; top = r['topx']; tr = trunk_rank(ri); bh = [c for c in tr if bsup(ri, c)]
        cand = list(dict.fromkeys(top + bh)); mg = float(np.clip(r['mg'], -10, 10))
        pj = max(top, key=lambda c: js[(ri, c)])
        sc3 = lambda c: (10.0 if bsup(ri, c) else 0.0) + zc(cs_(ri, c)) + zj(js[(ri, c)]); p3 = max(cand, key=sc3)   # byte identity first, as in the two-key arm
        p2 = max(cand, key=lambda c: (2.0 if bsup(ri, c) else 0.0) + cs_(ri, c))
        for k_, pk in (('JEPA verified first', pj), ('THREE-KEY INDEX', p3)):
            arms[k_][g].append(bool(ans and pk == ans)); arms[k_][g + ' wrong'].append(pk != ans)
        ag = float(wn[(ri, p3)] == jn[(ri, p3)]); agree_r[g].append(ag)
        F2.append([float(bsup(ri, p2)), cs_(ri, p2), mg]); rt2.append(bool(ans and p2 == ans))
        F3.append([float(bsup(ri, p3)), cs_(ri, p3), js[(ri, p3)], ag, mg]); rt3.append(bool(ans and p3 == ans))
        cal.append(zlib.crc32(_enc(r['e']['A'] + '|' + r['e']['r'] + '|ix')) % 2 == 0)
        if ans and g in ('taught', 'control, source stored'):
            sa, sn = _enc(r['e']['A']), _enc(ans); hw = sa in MB[wn[(ri, ans)]] and sn in MB[wn[(ri, ans)]]; hj = sa in MB[jn[(ri, ans)]] and sn in MB[jn[(ri, ans)]]
            found[g]['w'].append(hw); found[g]['j'].append(hj); found[g]['e'].append(hw or hj)
    s2, w2 = _fit_rank(F2, rt2, cal); s3, w3 = _fit_rank(F3, rt3, cal)
    k3 = ('JEPA verified first', 'THREE-KEY INDEX')
    ln = " || ".join(f"{k_}: " + " | ".join(f"{g} right {m_(arms[k_][g]):.2f} wrong {m_(arms[k_][g + ' wrong']):.2f}" for g in G if arms[k_][g]) for k_ in k3)
    fl = " | ".join(f"{g}: whitened {m_(found[g]['w']):.2f}, JEPA {m_(found[g]['j']):.2f}, either {m_(found[g]['e']):.2f}" for g in found)
    return (f" JEPA key{tg} || {ln} || CODES AGREE on the pick's nearest stored sentence: " + ", ".join(f"{g} {m_(agree_r[g]):.2f}" for g in G if agree_r[g]) +
            f" || JUDGEMENT fitted on the calibration half - TWO-KEY (byte {w2[0]:.2f}, code {w2[1]:.2f}, margin {w2[2]:.2f}): {_belief_lines(s2, rt2, cal)} | "
            f"THREE-KEY (byte {w3[0]:.2f}, code {w3[1]:.2f}, JEPA {w3[2]:.2f}, agree {w3[3]:.2f}, margin {w3[4]:.2f}): {_belief_lines(s3, rt3, cal)} || "
            f"SOURCE FOUND (nearest stored sentence holds subject and answer, true statements): {fl}")


def _surprise_bpb_sl(model, bs, sls):
    by = collections.defaultdict(list)
    for i, sl in enumerate(sls): by[int(sl)].append(i)
    out = [float('nan')] * len(bs)
    for sl, ix in by.items():
        for i, v in zip(ix, _surprise_bpb(model, [bs[i] for i in ix], sl)): out[i] = v
    return out


def _cverify_vouch(vis, rows, SUP):
    """12 Dec kra107 THE TRUNK PICKS, MEMORY VOUCHES (GPU kra103 s5 v2: the trunk's own first answer was right .93 on taught facts, the
    best-supported of its top 10 only .82 - with 40000 stored sentences memory sometimes prefers a near match). The answer is the trunk's
    first; whether to answer at all is decided by the support of that statement (whitened contrastive code), alone and combined with the
    trunk's margin (logistic fitted on the calibration half). Compared with PICK BY SUPPORT (the standard readout) and the trunk's margin
    alone; right answers at 1/2/5% wrong over all questions, by group the answer right when answered."""
    m_ = lambda xs: float(np.mean(xs)) if len(xs) else float('nan')
    tp = [r['cs'][int(np.argmax(r['sc']))] for r in rows]
    right = np.array([bool(r['e']['ans'] and t == r['e']['ans']) for r, t in zip(rows, tp)]); cal = np.array([r['h'] for r in rows]); ev = ~cal
    sp = np.array([SUP[ri].get(t, -1.0) for ri, t in enumerate(tp)]); mg = np.clip(np.array([r['mg'] for r in rows]), -10, 10)
    z = lambda v: (v - v[cal].mean()) / (v[cal].std() + 1e-6); X = np.stack([z(sp), z(mg)], 1)
    w = torch.zeros(2, requires_grad=True); b0 = torch.zeros(1, requires_grad=True); ob = torch.optim.Adam([w, b0], lr=0.05)
    Xt = torch.tensor(X[cal], dtype=torch.float32); yt = torch.tensor(right[cal], dtype=torch.float32)
    for _ in range(300):
        l = F.binary_cross_entropy_with_logits(Xt @ w + b0, yt); ob.zero_grad(); l.backward(); ob.step()
    parts = []
    for nm, sc in (('SUPPORT OF THE TRUNK\'S ANSWER', X[:, 0]), ('TRUNK MARGIN', X[:, 1]), ('COMBINED', X @ w.detach().numpy())):
        bd = _budget(sc, right, ~right, cal, ev)
        parts.append(f"{nm}: " + ", ".join(f"at {100 * b:.0f}% false {r_:.3f} right ({f_:.3f} false)" for b, (r_, f_) in zip((0.01, 0.02, 0.05), bd)))
    byg = " | ".join(f"{g} {m_([bool(x) for x, r in zip(right, rows) if r['grp'] == g]):.3f}" for g in ('taught', 'control, source stored', 'control, source removed') if any(r['grp'] == g for r in rows))
    print(f"  [COMPLETE THEN VERIFY, TRUNK PICKS | visit {vis + 1}] kra107 (readout) the answer is the TRUNK'S FIRST; memory only decides whether to answer "
          f"(evaluation half n {int(ev.sum())}; trunk's first right by group: {byg}; right if all answered {m_(right[ev]):.3f}) || " + " || ".join(parts), flush=True)


def _cverify_update(model, vis, rows, stm, Hs, E, K, WF, MB, MS, src_ok, n):
    """12 Dec kra109 FACTS THAT CHANGE (GPU kra97: after an update the identifier memory gave the OLD answer 40% of the time, the new one never).
    For n taught facts (by hash) a NEWER sentence is added to the store: the fact's source sentence with its answer replaced by D, a wrong
    candidate the trunk itself ranks in its top 10 (a realistic rival). The store then holds both 'A r C' (older) and 'A r D' (newer).
    Rules compared, each over the trunk's top 10: the TRUNK's first (it learned C) | PICK BY SUPPORT (the standard readout) | RECENCY: among
    candidates whose support clears a threshold (the 10th percentile of true statements' support on facts that did not change), the one whose
    best-matching stored sentence is NEWEST. Reported for the updated facts: the NEW answer picked, the OLD (stale) picked, a CONFLICT seen (both
    old and new clear the threshold); for facts that did not change: right with the recency rule (it must not hurt them) and false conflicts."""
    M = 10; ix = {(x[0], x[1]): k for k, x in enumerate(stm)}
    tau_rows = [ri for ri, r in enumerate(rows) if r['grp'] == 'taught' and r['e']['ans'] and r['e']['ans'] in r['topx'][:M]]
    up = [ri for ri in tau_rows if zlib.crc32(_enc(rows[ri]['e']['A'] + '|' + rows[ri]['e']['r'] + '|up')) % 3 == 0][:n]
    ups, newb, news = {}, [], []
    for ri in up:
        r = rows[ri]; e = r['e']; rivals = [c for c in r['topx'][1:M] if c != e['ans']]
        src = next((j for j, b in enumerate(MB) if src_ok(b, e)), None)
        if not rivals or src is None: continue
        D = rivals[0]; nb = MB[src].replace(_enc(e['ans']), _enc(D), 1)
        if nb == MB[src]: continue
        ups[ri] = D; newb.append(nb); news.append(MS[src])
    if len(ups) < 20: print(f"  [COMPLETE THEN VERIFY, UPDATES | visit {vis + 1}] {len(ups)} updated facts: skipped", flush=True); return
    Hn = _states(model, list(zip(newb, news)))
    with torch.no_grad():
        Kn = E(WF(Hn)); K2 = torch.cat([K, Kn]); age = torch.cat([torch.zeros(len(K)), torch.ones(len(Kn))])
        Q = torch.cat([E(WF(Hs[i:i + 512])) for i in range(0, len(Hs), 512)])
        V, I = [], []
        for i in range(0, len(Q), 2048):
            v, j = (Q[i:i + 2048] @ K2.t()).max(1); V.append(v); I.append(j)
        It = torch.cat(I); V = torch.cat(V).numpy(); A = age[It].numpy()
    S = {(x[0], x[1]): (float(V[k]), float(A[k])) for k, x in enumerate(stm)}
    def att(ri):                                                               # 12 Dec kra112: MUTUAL BEST MATCH (no threshold) - a candidate is ATTESTED when
        top = [c for c in rows[ri]['topx'][:M] if (ri, c) in ix]               #   its best-matching stored sentence matches it better than any other of the
        if not top: return []                                                  #   question's candidates (an unchanged fact: only C; an updated one: C and D)
        ks = [ix[(ri, c)] for c in top]
        with torch.no_grad(): Sm = Q[ks] @ K2[It[ks]].t()                     # rows: candidates, columns: each candidate's best sentence
        best = Sm.argmax(0).tolist()
        return [c for i_, c in enumerate(top) if best[i_] == i_]
    B2 = list(MB) + list(newb)                                                 # 12 Dec kra116 SAME SUBJECT: a candidate is attested only when its best-matching
    def att_s(ri):                                                             #   stored sentence (the learned code's pick) holds the question's SUBJECT and that
        import re as _re9                                                      #   candidate (kra112's mutual match counted sentences about the rival itself)
        has = lambda nm, b9: _re9.search(rb'(?<![0-9A-Za-z])' + _re9.escape(_enc(nm)) + rb'(?![0-9A-Za-z])', b9) is not None   # whole name, not a prefix of another
        out = []
        for c in rows[ri]['topx'][:M]:
            if (ri, c) in ix:
                b9 = bytes(B2[int(It[ix[(ri, c)]])])
                if has(rows[ri]['e']['A'], b9) and has(c, b9): out.append(c)
        return out
    def sam(ri, tf):
        a_ = att_s(ri)
        if not a_: return tf, a_
        return max(a_, key=lambda c: (S[(ri, c)][1], c == tf, S[(ri, c)][0])), a_
    def mut(ri, tf):
        a_ = att(ri)
        if not a_: return tf, a_                                               # nothing attested: the trunk's first
        return max(a_, key=lambda c: (S[(ri, c)][1], c == tf, S[(ri, c)][0])), a_   # newest attested; ties: the trunk's first, then support
    keep = [ri for ri in tau_rows if ri not in ups]
    tau = float(np.percentile([S[(ri, rows[ri]['e']['ans'])][0] for ri in keep], 10)) if keep else 0.0
    def rec(ri):
        top = rows[ri]['topx'][:M]; ok = [c for c in top if S[(ri, c)][0] >= tau]
        if not ok: return None
        return max(ok, key=lambda c: (S[(ri, c)][1], S[(ri, c)][0]))
    m_ = lambda xs: float(np.mean(xs)) if xs else float('nan'); U = collections.defaultdict(list); N = collections.defaultdict(list)
    for ri, D in ups.items():
        r = rows[ri]; C = r['e']['ans']; tf = r['cs'][int(np.argmax(r['sc']))]; sp = max(r['topx'][:M], key=lambda c: S[(ri, c)][0]); rc = rec(ri)
        U['trunk new'].append(tf == D); U['trunk old'].append(tf == C); U['sup new'].append(sp == D); U['sup old'].append(sp == C)
        U['rec new'].append(rc == D); U['rec old'].append(rc == C); U['rec none'].append(rc is None)
        U['conflict'].append(S[(ri, C)][0] >= tau and S[(ri, D)][0] >= tau)
        mc, a_ = mut(ri, tf); U['mut new'].append(mc == D); U['mut old'].append(mc == C); U['mut conflict'].append(C in a_ and D in a_)
        sc_, b_ = sam(ri, tf); U['sam new'].append(sc_ == D); U['sam old'].append(sc_ == C); U['sam conflict'].append(C in b_ and D in b_)
    for ri in keep:
        r = rows[ri]; C = r['e']['ans']; rc = rec(ri); sp = max(r['topx'][:M], key=lambda c: S[(ri, c)][0])
        N['rec right'].append(rc == C); N['sup right'].append(sp == C)
        N['false conflict'].append(sum(S[(ri, c)][0] >= tau for c in r['topx'][:M]) >= 2)
        tf = r['cs'][int(np.argmax(r['sc']))]; mc, a_ = mut(ri, tf); N['mut right'].append(mc == C); N['trunk right'].append(tf == C); N['mut conflict'].append(len(a_) >= 2)
        sc_, b_ = sam(ri, tf); N['sam right'].append(sc_ == C); N['sam conflict'].append(len(b_) >= 2)
    print(f"  [COMPLETE THEN VERIFY, UPDATES | visit {vis + 1}] kra109 (readout) {len(ups)} taught facts UPDATED (a newer sentence gives the answer as a rival "
          f"the trunk ranks in its top 10; the old sentence stays) || UPDATED: trunk's first new {m_(U['trunk new']):.3f} / OLD {m_(U['trunk old']):.3f} | "
          f"pick by support new {m_(U['sup new']):.3f} / OLD {m_(U['sup old']):.3f} | RECENCY RULE new {m_(U['rec new']):.3f} / OLD {m_(U['rec old']):.3f} / "
          f"no answer {m_(U['rec none']):.3f} | conflict seen {m_(U['conflict']):.3f} || NOT UPDATED (n {len(keep)}): recency rule right {m_(N['rec right']):.3f}, "
          f"pick by support right {m_(N['sup right']):.3f}, false conflict {m_(N['false conflict']):.3f} (threshold {tau:.3f})", flush=True)
    print(f"  [COMPLETE THEN VERIFY, UPDATES, MUTUAL MATCH | visit {vis + 1}] kra112 (readout, no threshold) a candidate is ATTESTED when its best-matching stored "
          f"sentence matches it better than any other candidate; answer = the NEWEST attested (the trunk's first when none) || UPDATED (n {len(ups)}): new "
          f"{m_(U['mut new']):.3f} / OLD {m_(U['mut old']):.3f} | conflict seen {m_(U['mut conflict']):.3f} || NOT UPDATED (n {len(keep)}): right "
          f"{m_(N['mut right']):.3f} (trunk's first {m_(N['trunk right']):.3f}), false conflict {m_(N['mut conflict']):.3f}", flush=True)
    print(f"  [COMPLETE THEN VERIFY, UPDATES, SAME SUBJECT | visit {vis + 1}] kra116 (readout) a candidate is ATTESTED only when the stored sentence the memory "
          f"code picks for it holds the question's subject and that candidate; answer = the NEWEST attested (the trunk's first when none) || UPDATED (n {len(ups)}): "
          f"new {m_(U['sam new']):.3f} / OLD {m_(U['sam old']):.3f} | conflict seen {m_(U['sam conflict']):.3f} || NOT UPDATED (n {len(keep)}): right "
          f"{m_(N['sam right']):.3f} (trunk's first {m_(N['trunk right']):.3f}), false conflict {m_(N['sam conflict']):.3f}", flush=True)


def _cloze_pairs(MB, n, seed):
    """12 Dec kra122: (sentence index, cut) pairs - each a stored sentence cut where a NAME unit of the byte reader begins (at least 8 bytes in,
    at least 3 bytes before the end), so the prefix asks for the name; before the byte reader's first lexicon (or with no name), a cut at a
    random byte between 40% and 85% of the sentence (no word rule either way)"""
    rr = random.Random(seed + 911); ix = list(range(len(MB))); rr.shuffle(ix); out = []
    try:
        from platypus.inference.bytenames import ByName, _BY
        byn = ByName() if (_BY.get('on') and _BY.get('C') is not None) else None
    except Exception: byn = None
    for j in ix:
        b = bytes(MB[j]); cut = None
        if len(b) < 24: continue
        if byn is not None:
            try:
                st = [m.start() for m in byn.finditer(b) if 8 <= m.start() <= len(b) - 3]
                if st: cut = st[rr.randrange(len(st))]
            except Exception: cut = None
        if cut is None: cut = int(len(b) * (0.4 + 0.45 * rr.random()))
        out.append((j, cut))
        if len(out) >= n: break
    return out


def cv_support(model, items, vis=None):
    """12 Dec kra108: support of each statement (bytes, slot) in THIS sleep's whitened contrastive memory (best cosine to a stored sentence);
    None when the complete-then-verify readout has not built one this sleep"""
    m = model.__dict__.get('_cvmem')
    if not m or (vis is not None and m.get('vis') != vis) or not items: return None
    H = _states(model, items)
    with torch.no_grad(): return torch.cat([(m['E'](m['WF'](H[i:i + 512])) @ m['K'].t()).max(1).values for i in range(0, len(H), 512)]).float().cpu().numpy()


def _cverify_mdl(model, vis, rows, stm, Hs, E, K, WF, MB, MS):
    """12 Dec kra117 COMPRESSION (MDL) OF THE MEMORY (no build so far decided what to keep by bits): the store's DESCRIPTION LENGTH = the bits the
    trunk (store off) needs for each stored sentence - what the store holds BEYOND the weights - against its raw size (8 bits a byte). A
    sentence the trunk already predicts (few bits a byte) is REDUNDANT: the weights hold it. Pruning: the stored sentences under a bits-a-byte
    cut are dropped from the memory code and the memory check is redone (the trunk picks, memory vouches; support only): right answers at 1/5%
    false with the whole store vs the pruned one, and the share of the store's bits kept. Readout only."""
    from platypus.inference.compress import _cg_bits
    by = collections.defaultdict(list)
    for j, sl in enumerate(MS): by[int(sl)].append(j)
    bits = np.zeros(len(MB))
    for sl, ix in by.items():
        bits[ix] = _cg_bits(model, sl, [(bytes(MB[j]), 1, len(MB[j])) for j in ix], bs=256)
    ln = np.array([max(1, len(MB[j]) - 1) for j in range(len(MB))]); bpb = bits / ln
    with torch.no_grad(): Q = torch.cat([E(WF(Hs[i:i + 512])) for i in range(0, len(Hs), 512)])
    tp = [r['cs'][int(np.argmax(r['sc']))] for r in rows]; right = np.array([bool(r['e']['ans'] and t == r['e']['ans']) for r, t in zip(rows, tp)])
    cal = np.array([r['h'] for r in rows]); ev = ~cal; kq = {(x[0], x[1]): k for k, x in enumerate(stm)}
    qi = [kq.get((ri, t), -1) for ri, t in enumerate(tp)]
    def check(keep):
        Kk = K[torch.as_tensor(np.where(keep)[0])]
        with torch.no_grad(): sup = torch.cat([(Q[i:i + 2048] @ Kk.t()).max(1).values for i in range(0, len(Q), 2048)]).numpy()
        sp = np.array([sup[k] if k >= 0 else -1.0 for k in qi]); z = (sp - sp[cal].mean()) / (sp[cal].std() + 1e-6)
        return _budget(z, right, ~right, cal, ev)
    tot = float(bits.sum()); parts = []
    for cut in (None, 0.5, 1.0, 1.5):
        keep = np.ones(len(MB), bool) if cut is None else bpb >= cut
        if keep.sum() < 10: continue
        bd = check(keep); nm = 'WHOLE STORE' if cut is None else f'PRUNED below {cut} bits/byte'
        parts.append(f"{nm}: sentences kept {keep.mean():.2f}, bits kept {bits[keep].sum() / max(tot, 1e-9):.2f}, right at 1% false {bd[0][0]:.3f} ({bd[0][1]:.3f} false), "
                     f"at 5% {bd[2][0]:.3f} ({bd[2][1]:.3f} false)")
    print(f"  [COMPLETE THEN VERIFY, MEMORY DESCRIPTION LENGTH | visit {vis + 1}] kra117 (readout) {len(MB)} stored sentences: raw {8 * ln.sum() / 8e3:.1f} kB, "
          f"description length given the trunk {tot / 8e3:.1f} kB ({tot / (8 * ln.sum()):.2f} of raw; median {np.median(bpb):.2f} bits/byte; already predicted "
          f"by the weights (< 1 bit/byte) {np.mean(bpb < 1.0):.2f} of sentences) || " + " || ".join(parts), flush=True)


def _cverify_rag(model, cfg, vis, rows, E, K, WF, MB):
    """12 Dec kra118 MEMORY PROPOSES THE CANDIDATES (GPU kra108/kra115: the trunk's own 10 candidates held the answer for only .31-.49 of
    taught facts, against 1.00 when a list of 20 names is given). For each question 'A r ?': the question is encoded with the whitened
    contrastive code and the k stored sentences nearest to it are retrieved; for each, the trunk READS the answer in context - the sentence,
    then 'It is on record that A r ', continued greedily to '.' (word-free: no name is parsed out of the sentence). Each candidate statement
    is then verified (support) as in the readout; the answer is the best-supported. Reported per group: answer among memory's candidates
    (coverage), VERIFIED first, and the same for the UNION with the trunk's own top first-byte candidates; right at 1/2/5% false."""
    from platypus.inference.realchain import _greedy_batch
    k = int(getattr(cfg, 'inf_cverify_rag', 5)); m = int(getattr(cfg, 'inf_cverify_open', 10) or 10); nmax = int(getattr(cfg, 'inf_cverify_open_n', 150)); t0 = time.time()
    by = collections.defaultdict(list)
    for ri, r in enumerate(rows): by[r['grp']].append(ri)
    sel = [ri for g in ('taught', 'control, source stored', 'control, source removed', 'fresh') for ri in by[g][:nmax]]
    if not sel: return
    Hq = _states(model, [(_enc(f"{rows[ri]['e']['A']} {rows[ri]['e']['r']} "), rows[ri]['sl']) for ri in sel])
    with torch.no_grad(): top = torch.cat([torch.topk(E(WF(Hq[i:i + 512])) @ K.t(), k, dim=1).indices for i in range(0, len(Hq), 512)]).tolist()
    jobs = collections.defaultdict(list)
    for qi, ri in enumerate(sel):
        r = rows[ri]; pr = _enc(f"It is on record that {r['e']['A']} {r['e']['r']} ")
        for j in top[qi]: jobs[r['sl']].append((qi, bytes(MB[j])[-120:] + b' ' + pr))
    CM = [[] for _ in sel]
    for sl, L in jobs.items():
        outs = [o for i in range(0, len(L), 256) for o in _greedy_batch(model, [p for _, p in L[i:i + 256]], sl, 30)]   # chunks: GPU memory
        for (qi, _), o in zip(L, outs):
            c = o.strip().rstrip('.').strip()
            if c and c not in CM[qi]: CM[qi].append(c)
    CO = _open_cands_many(model, [(rows[ri]['e']['A'], rows[ri]['e']['r'], rows[ri]['sl']) for ri in sel], m, vis) if int(getattr(cfg, 'inf_lean2', 0)) >= 3 \
        else [_open_cands(model, rows[ri]['e']['A'], rows[ri]['e']['r'], rows[ri]['sl'], m) for ri in sel]   # kra119: batched, shared with the OPEN readout
    St = []
    for qi, ri in enumerate(sel):
        r = rows[ri]
        for c in dict.fromkeys(CM[qi] + CO[qi]): St.append((ri, c, _enc(f"{r['e']['A']} {r['e']['r']} {c}."), r['sl']))
    if not St: print(f"  [COMPLETE THEN VERIFY, MEMORY PROPOSES | visit {vis + 1}] no candidates: skipped", flush=True); return
    Hs = _states(model, [(b, s) for *_, b, s in St])
    with torch.no_grad(): sup = torch.cat([(E(WF(Hs[i:i + 512])) @ K.t()).max(1).values for i in range(0, len(Hs), 512)]).numpy()
    S = collections.defaultdict(dict)
    for (ri, c, *_), v in zip(St, sup): S[ri][c] = float(v)
    m_ = lambda xs: float(np.mean(xs)) if len(xs) else float('nan')
    out = []
    for nm, CC in (('MEMORY PROPOSES', CM), ('UNION with the trunk\'s own', [list(dict.fromkeys(a + b)) for a, b in zip(CM, CO)]), ('trunk\'s own (kra104a)', CO)):
        G = collections.defaultdict(lambda: collections.defaultdict(list)); spk, rt, cal = [], [], []
        for qi, ri in enumerate(sel):
            r = rows[ri]; ans = r['e']['ans']; g = r['grp']; cs = CC[qi]
            if not cs: G[g]['cov'].append(False); G[g]['ver'].append(False); continue
            pick = max(cs, key=lambda c: S[ri][c]); ok = bool(ans and pick == ans)
            G[g]['cov'].append(bool(ans and ans in cs)); G[g]['ver'].append(ok); G[g]['n'].append(len(cs))
            spk.append(S[ri][pick]); rt.append(ok); cal.append(zlib.crc32(_enc(r['e']['A'] + '|' + r['e']['r'] + '|cv')) % 2 == 0)
        grp = " | ".join(f"{g} {m_(G[g]['cov']):.2f} / {m_(G[g]['ver']):.2f}" for g in ('taught', 'control, source stored', 'control, source removed') if G[g]['ver'])
        out.append(f"{nm} (answer among candidates / verified first: {grp}; candidates {m_([x for g in G for x in G[g]['n']]):.1f}): "
                   f"{_belief_lines(spk, rt, cal) if len(spk) > 20 else 'too few'}")
    print(f"  [COMPLETE THEN VERIFY, MEMORY PROPOSES | visit {vis + 1}] kra118 (readout) the {k} stored sentences nearest each question (whitened contrastive "
          f"code); the trunk reads the answer from each in context (word-free); every candidate verified || " + " || ".join(out) + f" || {time.time() - t0:.0f}s", flush=True)
