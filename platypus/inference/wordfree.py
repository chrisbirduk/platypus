"""28 Nov 2026 kra62e WORD-FREE READOUT (inf_wordfree; readout only, the model is not changed).

Un-parked from the local tests 12d-12g (units_lex.py). Each sleep the stored real sentences are lower-cased and their spaces REMOVED;
units are then found with no word boundary given:
  1. candidate units: substrings (up to LMAX bytes) seen MINF+ times, grown a byte at a time;
  2. EDGE UNITS: strings seen as a span's first bytes and as a span's last bytes (2+ times each), spans being the stretches between
     non-letter bytes (punctuation, digits) - those bytes mark edges as a record separator does (local test 11k on a byte stream);
  3. a LEXICON by minimum description length (de Marcken 1996; unigram LM as in SentencePiece; hard EM): each sentence cut by Viterbi
     into the cheapest units (-log2 p(unit)); a unit is kept if what it saves on the text exceeds SPELL bits a byte to spell it;
     edge units are always kept.
Scored against the removed spaces (word boundaries) and, as a stand-in for names, runs of capitalised words in the original sentence
(evaluation only): boundary precision / recall / F1, name starts and ends found, cuts inside names, names cut EXACTLY as one unit,
against a random cut at the same rate. Local (Wikipedia, 1,500 documents): F1 0.760, names whole 0.306 (gold NER names).
"""
import math, re, time, collections
import numpy as np

LMAX, MINF, IT = 14, 3, 6


def _cands(T):
    FR = collections.Counter()
    for s in T:
        for ch in s: FR[ch] += 1
    for k in range(2, LMAX + 1):
        ck = collections.Counter()
        for s in T:
            for i in range(len(s) - k + 1):
                w = s[i:i + k]
                if FR.get(w[:-1], 0) >= MINF and FR.get(w[1:], 0) >= MINF: ck[w] += 1
        n0 = len(FR); FR.update({w: c for w, c in ck.items() if c >= MINF})
        if len(FR) == n0: break
    return FR


def _edge(T):
    cp, cs = collections.Counter(), collections.Counter()
    for s in T:
        for x in re.split(r'[^a-z]+', s):
            if len(x) < 3: continue
            for k in range(3, min(LMAX, len(x)) + 1): cp[x[:k]] += 1; cs[x[-k:]] += 1
    return {w: min(cp[w], cs[w]) for w in cp if cp[w] >= 2 and cs.get(w, 0) >= 2}


def _vit(s, C, unk, whole_ok=True):
    n = len(s); B = [0.0] + [1e18] * n; BK = [0] * (n + 1)
    for i in range(1, n + 1):
        for k in range(1, min(LMAX, i) + 1):
            if not whole_ok and k == n: continue
            w = s[i - k:i]; c = C.get(w)
            if c is None:
                if k > 1: continue
                c = unk
            if B[i - k] + c < B[i]: B[i] = B[i - k] + c; BK[i] = k
    cu, i = [], n
    while i > 0: i -= BK[i]; cu.append(i)
    return {c for c in cu if c > 0}, B[n]


def _costs(lex):
    N = sum(lex.values()) + 256; return {w: -math.log2(c / N) for w, c in lex.items()}, -math.log2(1 / N)


def _segs(s, cuts):
    b = [0] + sorted(cuts) + [len(s)]; return [s[x:y] for x, y in zip(b, b[1:])]


_NREC = collections.Counter()


def _score(D, seg):
    c = collections.Counter()
    for (s, wb, g), pb in zip(D, seg):
        c['tp'] += len(pb & wb); c['fp'] += len(pb - wb); c['fn'] += len(wb - pb)
        c['ns'] += sum(a in pb for a, b in g if a > 0); c['nsn'] += sum(1 for a, b in g if a > 0)
        c['ne'] += sum(b in pb for a, b in g if b < len(s)); c['nen'] += sum(1 for a, b in g if b < len(s))
        c['exact'] += sum((a == 0 or a in pb) and (b == len(s) or b in pb) and not any(a < i < b for i in pb) for a, b in g); c['n'] += len(g)
        c['inside'] += sum(len([i for i in pb if a < i < b]) for a, b in g)
        for a, b in g:                                                         # kra64: RECURRING names (the name string in 2+ stored sentences)
            if _NREC.get(s[a:b], 0) >= 2:
                ok_ = (a == 0 or a in pb) and (b == len(s) or b in pb) and not any(a < i < b for i in pb); mw_ = any(a < w < b for w in wb)   # kra65: one word / several
                c['rn'] += 1; c['rx'] += ok_; c['rm' if mw_ else 'r1'] += 1; c['rmx' if mw_ else 'r1x'] += ok_
    pr = c['tp'] / max(1, c['tp'] + c['fp']); rc = c['tp'] / max(1, c['tp'] + c['fn']); f1 = 2 * pr * rc / max(1e-9, pr + rc)
    return (f"boundaries P/R/F1 {pr:.3f}/{rc:.3f}/{f1:.3f} | name starts / ends found {c['ns'] / max(1, c['nsn']):.2f} / {c['ne'] / max(1, c['nen']):.2f} | "
            f"cuts inside names {c['inside'] / max(1, c['n']):.2f} a name | names cut EXACTLY as one unit {c['exact'] / max(1, c['n']):.3f} (n {c['n']})" + (f" | RECURRING names whole {c['rx'] / max(1, c['rn']):.3f} (n {c['rn']}; one word {c['r1x'] / max(1, c['r1']):.3f} of {c['r1']}, several words {c['rmx'] / max(1, c['rm']):.3f} of {c['rm']})" if c['rn'] else ''))


def wordfree_readout(model, cfg, S_):
    """the readout; S_ is the inference store (its stored real sentences)"""
    if not int(getattr(cfg, 'inf_wordfree', 0)): return
    v_ = int(model.__dict__.get('_visit', 0))
    if v_ % max(1, int(getattr(cfg, 'inf_wordfree_every', 1))): return
    t0 = time.time()
    try:
        its = [(x.get('s'), x.get('d', -1)) for x in S_.get('it', []) if x.get('s') and not x.get('gone')][-int(getattr(cfg, 'inf_wordfree_n', 6000)):]
        D = []; DOM = []; ORIG = []
        for s0, d0 in its:
            if isinstance(s0, (bytes, bytearray)): s0 = bytes(s0).decode('latin-1', 'replace')   # the store keeps sentences as bytes (kra62e GPU visit 1)
            s0 = s0.encode('ascii', 'replace').decode('ascii'); toks = s0.split()
            if len(toks) < 3: continue
            st, p = [], 0
            for t in toks: st.append(p); p += len(t)
            if p > 220: continue
            g, i = [], 0                                                       # name stand-in: a run of capitalised words, not the sentence's first word alone
            while i < len(toks):
                if toks[i][:1].isupper() and i > 0:
                    j = i
                    while j + 1 < len(toks) and toks[j + 1][:1].isupper(): j += 1
                    g.append((st[i], st[j] + len(toks[j]))); i = j + 1
                else: i += 1
            D.append((''.join(toks).lower(), set(st[1:]), g)); DOM.append(d0); ORIG.append(' '.join(toks))
        if len(D) < 200:
            print(f"  [WORD-FREE READOUT | visit {v_ + 1}] {len(D)} usable stored sentences: too few", flush=True); return
        _NREC.clear()
        for s_, _, g_ in D: _NREC.update({s_[a_:b_] for a_, b_ in g_})
        T = [s for s, _, _ in D]; FR = _cands(T); BYTES = {w for w in FR if len(w) == 1}; EU = _edge(T)
        SPELL = float(getattr(cfg, 'inf_wordfree_spell', 4.0)); lex = dict(FR)
        for w, c in EU.items(): lex[w] = max(lex.get(w, 0), c)
        seg = None
        for it in range(IT):
            C, unk = _costs(lex); new = collections.Counter(); seg = []
            for s in T:
                cu, _ = _vit(s, C, unk); seg.append(cu); new.update(_segs(s, cu))
            C2, unk2 = _costs(new); keep = {}
            for w, c in new.items():
                if len(w) == 1 or w in EU or c * (_vit(w, C2, unk2, False)[1] - C2[w]) > SPELL * (len(w) + 1): keep[w] = c
            for b_ in BYTES: keep.setdefault(b_, 1)
            lex = keep
        rate = np.mean([len(c) / max(1, len(s) - 1) for s, c in zip(T, seg)]); rs = np.random.RandomState(0)
        rnd = [{i for i in range(1, len(s)) if rs.rand() < rate} for s in T]
        top = sorted((w for w in lex if len(w) >= 6), key=lambda w: -lex[w])[:12]
        print(f"  [WORD-FREE READOUT | visit {v_ + 1}] {len(D)} stored sentences, spaces removed, lower-cased; no word boundary given: {len(EU)} edge units, "
              f"lexicon {len(lex)} units (MDL, {SPELL:g} bits a byte to spell) || LEARNED CUT: {_score(D, seg)} || RANDOM CUT, same rate: {_score(D, rnd)} || "
              f"names = runs of capitalised words (evaluation only) | longest-used units: {', '.join(top)} ({time.time() - t0:.0f}s)", flush=True)
        if int(getattr(cfg, 'inf_wordfree_chunks', 0)):                     # 29 Nov kra62n: NAME CHUNKS (local test 12m)
            try:
                t1 = time.time(); sc_, nch = _chunks(T, seg, DOM)
                print(f"  [WORD-FREE READOUT, NAME CHUNKS | visit {v_ + 1}] runs of 2-4 learned units that RECUR (in 2+ sentences of one domain, or 3+ of the store with "
                      f"pointwise mutual information >= 4 bits a join) become one chunk; never starting or ending with one of the 300 commonest units ({nch} chunks): {_score(D, sc_)} ({time.time() - t1:.0f}s)", flush=True)
            except Exception as e: print(f"  [WORD-FREE READOUT, NAME CHUNKS | visit {v_ + 1}] unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)
        if int(getattr(cfg, 'inf_wordfree_reader', 0)):                     # 29 Nov kra62o: THE READER ON LEARNED UNITS (prototype)
            try:
                t1 = time.time(); scr, _ = _chunks(T, seg, DOM)
                print(f"  [WORD-FREE READER | visit {v_ + 1}] the rule-free reader's base scheme (a clause's two RAREST units are its arguments, the 1-6 units between its relation) "
                      f"run on the same {len(T)} stored sentences three ways; agreement with the reading ON WORDS (the reader's own units, lower-cased): "
                      f"{_reader_cmp(ORIG, T, seg, 'LEARNED CUT')} || {_reader_cmp(ORIG, T, scr, 'LEARNED CUT + NAME CHUNKS')} ({time.time() - t1:.0f}s)", flush=True)
            except Exception as e: print(f"  [WORD-FREE READER | visit {v_ + 1}] unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)
        if int(getattr(cfg, 'inf_wordfree_bigram', 0)):                     # 28 Nov kra62j: the BIGRAM-COST CUT
            try:
                t1 = time.time(); segb = _bigram(T, seg, lex, BYTES)
                print(f"  [WORD-FREE READOUT, BIGRAM CUT | visit {v_ + 1}] the same lexicon, re-cut by hard EM with unit-PAIR costs (a frequent pair such as 'with' 'the' no longer "
                      f"saves bits as one unit): {_score(D, segb)} ({time.time() - t1:.0f}s)", flush=True)
            except Exception as e: print(f"  [WORD-FREE READOUT, BIGRAM CUT | visit {v_ + 1}] unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)
        if int(getattr(cfg, 'inf_wordfree_router', 0)):                     # 28 Nov kra62j: H-NET'S ROUTER ON THE TRUNK'S OWN STATES
            try: _router_readout(model, cfg, v_, D, T, seg, ORIG)
            except Exception as e: print(f"  [WORD-FREE READOUT, ROUTER | visit {v_ + 1}] unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)
    except Exception as e:
        print(f"  [WORD-FREE READOUT | visit {v_ + 1}] unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)


def _two_rarest(units, freq, spans=False):
    """the base reading on a list of units: clauses split at non-letter units; per clause the two rarest units (3+ letters) are the
    arguments if 1-6 units lie between them; returns {(a, c): relation} (kra64: with spans=True, {((a, sa), (c, sc)): relation}, sa / sc the
    arguments' (start, end) in the joined string)"""
    out, cl, pos, off = {}, [], [], 0
    for u in units + ['.']:
        if not u.isalpha():
            ws = [(i, w) for i, w in enumerate(cl) if len(w) >= 3]
            if len(ws) >= 2:
                two = sorted(sorted(ws, key=lambda x: (freq.get(x[1], 0), x[0]))[:2])
                (i, a), (j, c) = two
                if a != c and 1 <= j - i - 1 <= 6:
                    out[((a, pos[i]), (c, pos[j])) if spans else (a, c)] = ' '.join(cl[i + 1:j])
            cl, pos = [], []
        else: cl.append(u); pos.append((off, off + len(u)))
        off += len(u) if u != '.' or True else 0
    return out


def _reader_cmp(ORIG, T, seg, nm):
    W = [[w.lower() for w in re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]", s)] for s in ORIG]
    fw = collections.Counter(w for ws in W for w in ws); U = [_segs(s, cu) for s, cu in zip(T, seg)]; fu = collections.Counter(u for us in U for u in us)
    tw = tu = hit = hitr = 0
    for ws, us in zip(W, U):
        rw = _two_rarest(ws, fw); ru = _two_rarest(us, fu); tw += len(rw); tu += len(ru)
        hit += sum(1 for k in ru if k in rw); hitr += sum(1 for k, r in ru.items() if k in rw and r.replace(' ', '') == rw[k].replace(' ', ''))
    ov = lambda x, y: min(x[1], y[1]) - max(x[0], y[0]) >= 0.5 * max(1, y[1] - y[0])   # kra64: an argument matches when it covers half the word argument
    hov = tov = 0
    for ws, us in zip(W, U):
        rw = _two_rarest(ws, fw, True); ru = _two_rarest(us, fu, True); tov += len(rw)
        hov += sum(1 for (_, sa), (_, sc) in rw if any(ov(xa, sa) and ov(xc, sc) for (_, xa), (_, xc) in ru))
    return (f"{nm}: {tu} records (on words {tw}) | argument pairs also read on words: recall {hit / max(1, tw):.3f}, precision {hit / max(1, tu):.3f} | "
            f"with the same relation {hitr / max(1, tw):.3f} | BY OVERLAPPING SPANS (kra64; each unit argument covering half the word's): recall {hov / max(1, tov):.3f}")


def _chunks(T, seg, DOM, nmax=4, PMI=4.0):
    """29 Nov kra62n (local test 12m: names whole 0.298 -> 0.329, facts found +17%, the memory's retrieval on self-found units = gold words):
    a second level of units above the learned cut - a run of 2-4 adjacent units is ONE chunk when it recurs in 2+ sentences of its domain
    ('D') or in 3+ sentences of the store with PMI >= PMI bits a join ('G'); greedy, longest first; never starts or ends with a common unit"""
    US = [_segs(s, cu) for s, cu in zip(T, seg)]; uni = collections.Counter(); glob = collections.Counter(); dc = collections.defaultdict(collections.Counter)
    for ws, d in zip(US, DOM):
        uni.update(ws); seen = {tuple(ws[i:i + n]) for n in range(2, nmax + 1) for i in range(len(ws) - n + 1)}; glob.update(seen); dc[d].update(seen)
    common = {w for w, _ in uni.most_common(300)}; NU = sum(uni.values())
    def ok(tp, d):
        if tp[0] in common or tp[-1] in common or sum(map(len, tp)) < 5 or not all(w.isalpha() for w in tp): return False
        if dc[d][tp] >= 2: return True
        return glob[tp] >= 3 and math.log2(glob[tp] / NU) - sum(math.log2(uni[w] / NU) for w in tp) >= PMI * (len(tp) - 1)
    out, nch = [], 0
    for s, cu, ws, d in zip(T, seg, US, DOM):
        b = [0] + sorted(cu) + [len(s)]; st = b[:-1]; c2 = set(cu); i = 0
        while i < len(ws):
            for n in range(min(nmax, len(ws) - i), 1, -1):
                if ok(tuple(ws[i:i + n]), d):
                    for k in range(i + 1, i + n): c2.discard(st[k])
                    nch += 1; i += n; break
            else: i += 1
        out.append(c2)
    return out, nch


def _bigram(T, seg0, lex, BYTES, iters=3, alpha=50.0):
    """hard EM with unit-pair costs c(w | v) = -log2((n(v, w) + alpha p(w)) / (n(v) + alpha)); Viterbi over (position, last unit), lexicon units only"""
    LX = {w for w in lex if len(w) > 1} | set(BYTES)
    def pair(w):                                                               # kra62k: a unit that is two more frequent lexicon units ('with' + 'the')
        return any(w[:i] in lex and w[i:] in lex and len(w[:i]) >= 2 and len(w[i:]) >= 2 and lex[w[:i]] > lex.get(w, 0) and lex[w[i:]] > lex.get(w, 0) for i in range(2, len(w) - 1))
    LX0 = {w for w in LX if not pair(w)}; C0, u0 = _costs({w: c for w, c in lex.items() if w in LX0})   # START from a cut without pair units (kra62j v1 started from
    seg = [_vit(s, C0, u0)[0] for s in T]                                     #   the unigram cut, where merged pairs leave no pair counts: hard EM stayed put)
    for _ in range(iters):
        uni = collections.Counter(); big = collections.Counter(); prv = collections.Counter()
        for s, cu in zip(T, seg):
            us = ['<s>'] + _segs(s, cu); uni.update(us[1:])
            for a, b in zip(us[:-1], us[1:]): big[(a, b)] += 1; prv[a] += 1
        N = sum(uni.values()) + 256; new = []
        for s in T:
            n = len(s); BEST = [dict() for _ in range(n + 1)]; BEST[0]['<s>'] = (0.0, None, 0)
            for i in range(1, n + 1):
                for k in range(1, min(LMAX, i) + 1):
                    w = s[i - k:i]
                    if k > 1 and w not in LX: continue
                    pw = (uni.get(w, 0) + 0.1) / N; bb = None
                    for v, (cv, _, _) in BEST[i - k].items():
                        c = cv - math.log2((big.get((v, w), 0) + alpha * pw) / (prv.get(v, 0) + alpha))
                        if bb is None or c < bb[0]: bb = (c, v, i - k)
                    if bb is not None and (w not in BEST[i] or bb[0] < BEST[i][w][0]): BEST[i][w] = bb
            w = min(BEST[n], key=lambda x: BEST[n][x][0]); i = n; cuts = set()
            while i > 0:
                c, v, j = BEST[i][w]
                if j > 0: cuts.add(j)
                w, i = v, j
            new.append(cuts)
        seg = new
    return seg


def _router_readout(model, cfg, v_, D, T, seg, ORIG=None):
    """28 Nov kra62j READOUT (inf_wordfree_router): H-Net's routing form p_t = (1 - cos(W_q h_t, W_k h_t-1)) / 2 on the 171M TRUNK's own hidden
    states of the no-space sentences, fitted by BCE to the learned cut above (no labels) on the first half of the sentences; the threshold gives
    the first half the learned cut's rate. Scored on the second half (A) as stored and (B) with every non-letter byte deleted - no punctuation
    edge left (local test 11o on a byte stream: as read F1 0.90; separators deleted, precision 0.68 against 0.27 chance)."""
    import torch, torch.nn as nn, torch.nn.functional as F
    from platypus.inference import jepa as _J
    t1 = time.time(); NM = min(len(T), int(getattr(cfg, 'inf_wordfree_router_n', 1500))); D, T, seg = D[-NM:], T[-NM:], seg[-NM:]; ORIG = (ORIG or [])[-NM:]
    def states(txts):
        out = []; was = model.training; model.eval(); dev = model.embed.weight.device
        try:
            for o in range(0, len(txts), 32):
                bs = [t.encode('latin-1', 'replace')[:int(_J.cfg_seq_(model))] for t in txts[o:o + 32]]; L = max(8, max(len(b) for b in bs))
                X = torch.full((len(bs), L), 32, dtype=torch.long, device=dev)
                for j, b in enumerate(bs): X[j, :len(b)] = torch.tensor(list(b), device=dev)
                sv = _J._carry_save(); _J._CARRY.update(on=False, st={}, new={}); fz = _J._INFM.get('force'); _J._INFM['force'] = False
                try:
                    with torch.no_grad(): h = model.features(X)
                finally:
                    _J._carry_load(sv)
                    if fz is None: _J._INFM.pop('force', None)
                    else: _J._INFM['force'] = fz
                h = (h[0] if isinstance(h, (tuple, list)) else h).float()
                for j, b in enumerate(bs): out.append(h[j, :len(b)].detach())
        finally: model.train(was)
        return out
    HS = states(T); dm = HS[0].shape[-1]; dev = HS[0].device; H2 = len(T) // 2
    WH = int(getattr(cfg, 'inf_wordfree_router_white', 0))                     # 29 Nov kra62l: CENTRE AND STANDARDISE the trunk's states before the router's cosine (the GPU latent
    if WH:                                                                     #   readout: effective rank 3.8 of 1,088, the top direction 40% of the variance - a cosine on raw states
        Hc = torch.cat(HS[:H2]); mu, sd = Hc.mean(0), Hc.std(0).clamp(min=1e-4)  #   is dominated by the shared direction); statistics from the training half
        HS = [(h - mu) / sd for h in HS]
    _states_raw = states; states = (lambda txts: [(h - mu) / sd for h in _states_raw(txts)]) if WH else states
    g = torch.Generator(device='cpu').manual_seed(7)
    Wq, Wk = nn.Linear(dm, 64).to(dev), nn.Linear(dm, 64).to(dev); op = torch.optim.Adam(list(Wq.parameters()) + list(Wk.parameters()), lr=1e-3)
    HC = torch.cat(HS[:H2]); base = np.cumsum([0] + [len(T[j]) for j in range(H2)])   # the first half's states in one tensor
    gi = torch.tensor([int(base[j]) + t for j in range(H2) for t in range(1, len(T[j]))], device=dev)
    Y = torch.tensor([float(t in seg[j]) for j in range(H2) for t in range(1, len(T[j]))], device=dev); rate = float(Y.mean())
    with torch.enable_grad():
        for _ in range(int(getattr(cfg, 'inf_wordfree_router_steps', 3000))):
            ix = torch.randint(len(gi), (1024,), generator=g).to(dev); q_ = gi[ix]
            p = (0.5 * (1 - F.cosine_similarity(Wq(HC[q_]), Wk(HC[q_ - 1]), dim=-1))).clamp(1e-4, 1 - 1e-4); l = F.binary_cross_entropy(p, Y[ix])
            op.zero_grad(); l.backward(); op.step()
    def probs(Hs):
        with torch.no_grad(): return [np.concatenate([[0.0], (0.5 * (1 - F.cosine_similarity(Wq(h[1:]), Wk(h[:-1]), dim=-1))).cpu().numpy()]) for h in Hs]
    PR = probs(HS); thr = float(np.quantile(np.concatenate([PR[j][1:] for j in range(H2)]), 1 - rate))
    segr = [{t for t in range(1, len(T[j])) if PR[j][t] >= thr} for j in range(len(T))]
    rs = np.random.RandomState(3); rnd = [{t for t in range(1, len(T[j])) if rs.rand() < rate} for j in range(len(T))]
    D2, T2 = [], []                                                            # (B) every non-letter byte deleted; word starts and names remapped
    for (s, wb, gn) in D[H2:]:
        keep = [i for i, ch in enumerate(s) if 'a' <= ch <= 'z']; nm = {o: n for n, o in enumerate(keep)}
        nxt = lambda o: next((nm[x] for x in range(o, len(s)) if x in nm), len(keep))
        s2 = ''.join(s[i] for i in keep); wb2 = {nxt(o) for o in wb} - {0, len(keep)}
        g2 = [(nxt(a), nxt(b)) for a, b in gn if nxt(a) < nxt(b)]; D2.append((s2, wb2, g2)); T2.append(s2)
    PR2 = probs(states(T2)); segr2 = [{t for t in range(1, len(s2)) if p[t] >= thr} for s2, p in zip(T2, PR2)]
    rnd2 = [{t for t in range(1, len(s2)) if rs.rand() < rate} for s2 in T2]
    mlp_t = ''
    if int(getattr(cfg, 'inf_wordfree_router_aug', 0)):                        # 29 Nov kra62n (local test 11r: separator-free F1 0.61 -> 0.83): an MLP on
        try:                                                                   #   [h_t-1, h_t, h_t+1] trained on the first half AS STORED and ALSO with every
            def strip(s, cu):                                                  #   non-letter byte deleted (the learned cut mapped onto the letters left)
                keep = [i for i, ch in enumerate(s) if 'a' <= ch <= 'z']; nm = {o: n for n, o in enumerate(keep)}
                nxt = lambda o: next((nm[x] for x in range(o, len(s)) if x in nm), len(keep))
                return ''.join(s[i] for i in keep), {nxt(o) for o in cu} - {0, len(keep)}
            TA, SA = zip(*[strip(T[j], seg[j]) for j in range(H2)])
            HA = states(list(TA)); H2s = HS[:H2]
            def trip(h): return torch.cat([h[:-2], h[1:-1], h[2:]], -1)          # position t = 1 .. len-2: [h_t-1, h_t, h_t+1]
            XS = [trip(h) for h in list(H2s) + list(HA) if len(h) >= 3]
            YS = [torch.tensor([float(t in cu) for t in range(1, len(s) - 1)], device=dev) for s, cu, h in zip(list(T[:H2]) + list(TA), list(seg[:H2]) + list(SA), list(H2s) + list(HA)) if len(h) >= 3]
            XC, YC = torch.cat(XS), torch.cat(YS); ra2 = float(YC.mean())
            MLP = nn.Sequential(nn.Linear(3 * dm, 256), nn.ReLU(), nn.Linear(256, 1)).to(dev); om = torch.optim.Adam(MLP.parameters(), lr=1e-3)
            with torch.enable_grad():
                for _ in range(int(getattr(cfg, 'inf_wordfree_router_steps', 3000))):
                    ix = torch.randint(len(XC), (1024,), generator=g).to(dev); lm = F.binary_cross_entropy_with_logits(MLP(XC[ix])[:, 0], YC[ix]); om.zero_grad(); lm.backward(); om.step()
            def mprob(Hs):
                with torch.no_grad(): return [np.concatenate([[0.0], torch.sigmoid(MLP(trip(h))[:, 0]).cpu().numpy(), [0.0]]) if len(h) >= 3 else np.zeros(len(h)) for h in Hs]
            PMa = mprob(HS[:H2]) + mprob(HA); thm = float(np.quantile(np.concatenate([p[1:-1] for p in PMa if len(p) > 2]), 1 - ra2))
            PMs = mprob(HS[H2:]); segm = [{t for t in range(1, len(T[H2 + j]) - 1) if p[t] >= thm} for j, p in enumerate(PMs)]
            PM2 = mprob(states(T2)); segm2 = [{t for t in range(1, len(s2) - 1) if p[t] >= thm} for s2, p in zip(T2, PM2)]
            mlp_t = (f" || MLP ROUTER on [h_t-1, h_t, h_t+1], trained AS STORED AND WITH NON-LETTERS DELETED (kra62n; local 11r; BCE {float(lm):.3f}): (A) AS STORED {_score(D[H2:], segm)} | "
                     f"(B) NON-LETTERS DELETED {_score(D2, segm2)}")
        except Exception as e_: mlp_t = f" || MLP ROUTER unavailable ({type(e_).__name__}: {str(e_)[:120]})"
    print(f"  [WORD-FREE READOUT, ROUTER | visit {v_ + 1}] H-Net's router on the TRUNK's own states (width {dm}{', centred and standardised' if WH else ''}), trained on the learned cut of {H2} sentences (BCE {float(l):.3f}, rate {rate:.3f}); "
          f"the other {len(T) - H2}: (A) AS STORED: router {_score(D[H2:], segr[H2:])} || teacher cut {_score(D[H2:], seg[H2:])} || random {_score(D[H2:], rnd[H2:])} || "
          f"(B) EVERY NON-LETTER BYTE DELETED (no punctuation edge): router {_score(D2, segr2)} || random {_score(D2, rnd2)}{mlp_t} ({time.time() - t1:.0f}s)", flush=True)
    if int(getattr(cfg, 'inf_wordfree_levels', 0)):
        try: _levels_readout(v_, D, T, seg, HS, H2, rate)
        except Exception as e: print(f"  [WORD-FREE READOUT, TWO LEVELS | visit {v_ + 1}] unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)
    if int(getattr(cfg, 'inf_wordfree_reltype', 0)) and ORIG:
        try: _reltype_readout(v_, ORIG, T, HS)
        except Exception as e: print(f"  [WORD-FREE READOUT, RELATION TYPES | visit {v_ + 1}] unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)


def _levels_readout(v_, D, T, seg, HS, H2, rate):
    """29 Nov kra64 READOUT (local test E3's idea, on the TRUNK's states): a FAST level - a predictor of the next state, its error at each
    position - and a SLOW level - the states averaged over ~8 bytes before a position against ~8 bytes after, its change = 1 - cosine. Inside a
    name the fast error should be high (rare bytes) and the slow change low (one role); at a name's edges both high. Reported as z-scores
    inside names and at their edges, and as cuts at the learned cut's rate: fast peaks, slow peaks, fast peaks kept only where the slow level
    also changes (z >= 0)."""
    import torch, torch.nn as nn, torch.nn.functional as F
    t1 = time.time(); dev = HS[0].device; Hc = torch.cat(HS[:H2]); mu, sd = Hc.mean(0), Hc.std(0).clamp(min=1e-4); HN = [(h - mu) / sd for h in HS]
    dm = HN[0].shape[-1]; Pm = nn.Sequential(nn.Linear(dm, 256), nn.GELU(), nn.Linear(256, dm)).to(dev); op = torch.optim.Adam(Pm.parameters(), lr=1e-3)
    XC = torch.cat([h[:-1] for h in HN[:H2] if len(h) > 1]); YC = torch.cat([h[1:] for h in HN[:H2] if len(h) > 1]); g = torch.Generator(device='cpu').manual_seed(11)
    with torch.enable_grad():
        for _ in range(1500):
            ix = torch.randint(len(XC), (1024,), generator=g).to(dev); l = F.mse_loss(Pm(XC[ix]), YC[ix]); op.zero_grad(); l.backward(); op.step()
    FA, SL = [], []
    with torch.no_grad():
        for h in HN[H2:]:
            n = len(h); fa = np.zeros(n + 1); sl = np.zeros(n + 1)
            if n > 1: fa[1:n] = ((Pm(h[:-1]) - h[1:]) ** 2).mean(-1).cpu().numpy()
            x = h.cpu().numpy(); L_ = np.zeros_like(x); R_ = np.zeros_like(x); acc = np.zeros(x.shape[1]); al = 1 / 8.0
            for t_ in range(n): acc = (1 - al) * acc + al * x[t_]; L_[t_] = acc
            acc = np.zeros(x.shape[1])
            for t_ in range(n - 1, -1, -1): acc = (1 - al) * acc + al * x[t_]; R_[t_] = acc
            if n > 1: sl[1:n] = 1 - (L_[:-1] * R_[1:]).sum(-1) / (np.linalg.norm(L_[:-1], axis=-1) * np.linalg.norm(R_[1:], axis=-1) + 1e-9)
            FA.append(fa); SL.append(sl)
    af = np.concatenate([f[1:-1] for f in FA]); as_ = np.concatenate([s[1:-1] for s in SL])
    zf = lambda v: (v - af.mean()) / (af.std() + 1e-9); zs = lambda v: (v - as_.mean()) / (as_.std() + 1e-9)
    fi, si, fe, se = [], [], [], []
    for (s, _, gn), fa, sl in zip(D[H2:], FA, SL):
        zfa, zsl = zf(fa), zs(sl)
        for a, b in gn:
            for i in range(a + 1, b): fi.append(zfa[i]); si.append(zsl[i])
            for i in (a, b):
                if 0 < i < len(s): fe.append(zfa[i]); se.append(zsl[i])
    def cut(sc, gate=None):
        pk = [[i for i in range(1, len(T[H2 + j])) if c[i] >= c[i - 1] and c[i] >= c[min(i + 1, len(c) - 1)] and (gate is None or gate[j][i] >= 0)] for j, c in enumerate(sc)]
        vals = np.concatenate([[sc[j][i] for i in p] for j, p in enumerate(pk) if p]); nt = rate * sum(len(x) - 1 for x in T[H2:])
        th = float(np.sort(vals)[::-1][min(len(vals) - 1, int(nt))]) if len(vals) else 0.0
        return [{i for i in p if sc[j][i] >= th} for j, p in enumerate(pk)]
    ZF = [zf(f) for f in FA]; ZS = [zs(s) for s in SL]
    print(f"  [WORD-FREE READOUT, TWO LEVELS | visit {v_ + 1}] on the trunk's states (kra64; local test E3's idea): z-scores INSIDE names fast {np.mean(fi):+.2f} / slow {np.mean(si):+.2f} "
          f"(n {len(fi)}) | AT name edges fast {np.mean(fe):+.2f} / slow {np.mean(se):+.2f} (n {len(fe)}) || cuts at the learned cut's rate: FAST peaks {_score(D[H2:], cut(ZF))} || "
          f"SLOW peaks {_score(D[H2:], cut(ZS))} || FAST peaks WHERE THE SLOW LEVEL ALSO CHANGES {_score(D[H2:], cut(ZF, ZS))} ({time.time() - t1:.0f}s)", flush=True)


def _reltype_readout(v_, ORIG, T, HS):
    """29 Nov kra64 READOUT: RELATION TYPES FROM THE TRUNK'S STATES (PromptORE's idea; local test D3 on a small byte model: NMI 0.46 vs shuffled
    0.39). The base reading on WORDS gives (a, relation phrase, c) records; the trunk's state just before c and its change since the end of a are
    clustered (k-means) and scored against the relation phrase (phrases with 10+ records), against the same clusters shuffled."""
    import torch
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics import normalized_mutual_info_score as nmi
    t1 = time.time(); W = [[w.lower() for w in re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]", s)] for s in ORIG]; fw = collections.Counter(w for ws in W for w in ws)
    X, Y = [], []
    for j, ws in enumerate(W):
        for ((a, sa), (c, sc)), r in _two_rarest(ws, fw, True).items():
            h = HS[j]
            if sc[0] < 1 or sc[0] - 1 >= len(h) or sa[1] - 1 >= len(h): continue
            hb = h[sc[0] - 1]; ha = h[sa[1] - 1]; X.append(torch.cat([hb, hb - ha]).float().cpu().numpy()); Y.append(r.replace(' ', ''))
    cnt = collections.Counter(Y); keep = [i for i, y in enumerate(Y) if cnt[y] >= 10]
    if len(keep) < 100: print(f"  [WORD-FREE READOUT, RELATION TYPES | visit {v_ + 1}] {len(keep)} records with a frequent relation phrase: too few", flush=True); return
    Xk = np.array([X[i] for i in keep]); Xk = (Xk - Xk.mean(0)) / (Xk.std(0) + 1e-6); yk = [Y[i] for i in keep]; K = min(32, max(4, len(set(yk))))
    cl = MiniBatchKMeans(K, random_state=0, batch_size=2048, n_init=3).fit(Xk).labels_.tolist(); cs = list(np.random.RandomState(0).permutation(cl))
    def pur(cc):
        m = collections.defaultdict(collections.Counter)
        for a_, b_ in zip(cc, yk): m[a_][b_] += 1
        return sum(v.most_common(1)[0][1] for v in m.values()) / max(1, len(yk))
    print(f"  [WORD-FREE READOUT, RELATION TYPES | visit {v_ + 1}] the trunk's states between the two arguments of {len(keep)} word-read records ({len(set(yk))} relation phrases with "
          f"10+ records), k-means K {K}: NMI {nmi(yk, cl):.3f} (shuffled {nmi(yk, cs):.3f}) | purity {pur(cl):.3f} (shuffled {pur(cs):.3f}) ({time.time() - t1:.0f}s)", flush=True)
