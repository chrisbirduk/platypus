"""EPISODIC GENERIC-KEY MEMORY IN THE FORWARD PASS (20 Dec kra159; inf_epi, off by default). The trunk answers through a memory of
episodes with no name list, string table, hash or row per fact - the successor of the name memory (namemem.py), whose subject register is a
capital-letter rule and whose entries are parsed facts.

WRITE (each sleep, from the most recent inf_epi_n stored sentences): an EPISODE at every write position (inf_epi_write: 'wordend' = a byte
  followed by a space or punctuation byte; 'all' = every byte). KEY = the last block's states averaged over the inf_epi_win bytes ending
  there, whitened over the episodes, then a learned key map. VALUE = the last block's states averaged over the next 32 bytes, whitened.
  SECOND KEY (familiarity) = the trunk's state re-reading the same window bytes ALONE (the view a question gives), whitened.
KEY MAP: trained each sleep with InfoNCE so that episodes whose windows are the same bytes in DIFFERENT sentences point the same way (byte
  identity as a training signal only; windows seen 2..inf_epi_cmax times; nothing symbolic is stored or looked up at read time).
READ at a question: every write position of the question is a candidate query. Its re-read window is compared with the stored second keys:
  FAMILIAR = some match at cosine >= inf_epi_fam; its SUPPORT = how many episodes have such a match. Common words have thousands, names a few:
  the familiar candidate with the smallest support (at most inf_epi_cmax) queries the memory (attention over the keys, temperature
  inf_epi_tau); no candidate -> the memory abstains.
INJECT: a small adapter (value -> the edited layer's output, blocks[inf_cf_layer].mlp_out) adds the read at every byte after the query
  position. The adapter is fitted each sleep on TAUGHT facts only (the trunk frozen); held-back facts (only read) test it.
READOUT [EPISODIC MEMORY]: held-back and taught open recall memory off -> on (greedy bytes, NO name list), never-read subjects and look-alike
  spellings (should abstain), misfires (BPC change on stored sentences with the memory read). Acts ONLY inside this readout (like the name
  memory's probe evaluation): training is unchanged."""
import time
import math
import collections
import numpy as np
import torch
import torch.nn.functional as F
from platypus.common import _fail

_EPI = {'delta': None}
_SEP = frozenset(b' .,;:!?\n()"')


def _epi_use(L, v):
    """kra205: note the visit at which each recalled sentence was used, and how long it had sat unused before (the cost of evicting by disuse)"""
    U = _EPI.setdefault('use', {}); G = _EPI.setdefault('usegap', {})
    for t in L:
        if t is None: continue
        k = hash(t); p = U.get(k); g = 'first' if p is None else min(v - p, 3); G[g] = G.get(g, 0) + 1; U[k] = v
def _epi_age_readout(txts, v, vis):
    """kra205 READOUT ONLY: idle time of the kept sentences (visits since last waking recall), and the idle gaps of the last wake's recalls"""
    U = _EPI.get('use') or {}; G = _EPI.pop('usegap', None) or {}; A = {}
    for t in txts:
        p = U.get(hash(t)); a = 'never' if p is None else min(v - p, 3); A[a] = A.get(a, 0) + 1
    n = max(1, len(txts)); m = max(1, sum(G.values()))
    seg = lambda D, ks, tot: ', '.join(f"{k if k != 3 else '3+'}: {D.get(k, 0)} ({D.get(k, 0) / tot:.0%})" for k in ks)
    lost = ' '.join(f"K={K}: {sum(c for g, c in G.items() if g != 'first' and g >= K) / m:.1%}" for K in (1, 2, 3))
    return (f"  [EPISODE AGE | visit {vis + 1}] (kra205 readout) kept sentences {len(txts)} by visits since last recalled awake: {seg(A, (0, 1, 2, 3, 'never'), n)}"
            f" | last wake recalls {sum(G.values())} by idle gap before: {seg(G, ('first', 0, 1, 2, 3), m)} | share an eviction after K idle visits would have lost: {lost}")
def _epi_hook(m, inp, out):
    d9 = _EPI['delta']
    if d9 is None or out.dim() != 3 or d9.shape[0] != out.shape[0]: return None
    T = min(out.shape[1], d9.shape[1])
    return torch.cat([out[:, :T] + d9[:, :T].to(out.device, out.dtype), out[:, T:]], 1)


def _sb(x9):
    b9 = x9['s']
    return (bytes(int(v) & 255 for v in b9.tolist()) if hasattr(b9, 'tolist') and not isinstance(b9, (bytes, bytearray))
            else (b9.encode('latin-1', 'replace') if isinstance(b9, str) else bytes(b9)))[:240]


def _wpos(b, Le, mode, win):
    """write positions t (the state at byte t has read b[:t+1]). 'wordend': the next byte is a space or punctuation (a fixed set);
    'units': the end of each unit of the byte-name reader's learned lexicon (MDL, Viterbi cut - no space or punctuation rule);
    'learned': the next byte is one of the reader's LEARNED separators; 'all': every byte"""
    return [t for x, t in _wspans(b, Le, mode, win)]


def _wspans(b, Le, mode, win, maxl=16):
    """kra159b SPANS (x, t), inclusive, t < Le: the whole word / unit ending at each write position (at most maxl bytes, at least 3);
    'all': the last win bytes at every byte"""
    if mode == 'all': return [(t - win + 1, t) for t in range(win - 1, Le)]
    out = []
    if mode == 'names':                                                        # kra159c: the byte-name reader's own NAME spans (runs of rare learned
        import copy as _cp                                                     #   tokens; no capital or word-list rule), its state left untouched
        from platypus.inference import bytenames as _bn
        if _bn._BY.get('C') is None or not _bn._BY.get('SEP') or _bn._BY.get('INNER') is None: return []
        if _EPI.get('fast'):                                                   # kra177 FAST: _ents_tok reads only the normalised string (_seg_o's Viterbi units were
            br0 = _bn._BY.get('brej')                                          #   computed and thrown away, ~0.4 ms a sentence); the burst-reject counter is
            if br0 is not None: _bn._BY['brej'] = collections.Counter()        #   swapped out for the call (O(1)) instead of copied - its contents unchanged as before
            try: out = [(a, e - 1) for a, e in _bn._ents_tok(_bn._norm(bytes(b))[0])]
            except Exception: out = []
            finally:
                if br0 is not None: _bn._BY['brej'] = br0
            return [(x, t) for x, t in out if t < Le and t - x + 1 >= 3]
        br0 = _cp.copy(_bn._BY.get('brej'))
        try:
            st, ix, units = _bn._seg_o(bytes(b)); out = [(a, e - 1) for a, e in _bn._ents_tok(st)]
        except Exception: out = []
        finally:
            if br0 is not None: _bn._BY['brej'] = br0
        return [(x, t) for x, t in out if t < Le and t - x + 1 >= 3]
    if mode == 'units':
        from platypus.inference.bytenames import _BY, _seg_o
        if _BY.get('C') is None: return []                                    # no lexicon yet (first sleep): nothing written
        try: st, ix, segs = _seg_o(bytes(b))
        except Exception: return []
        out = [(ix[x], ix[y - 1]) for x, y, _ in segs if y > x]
    else:
        if mode == 'learned':
            from platypus.inference.bytenames import _BY
            if _BY.get('C') is None: return []
            SEPl = _BY.get('SEP') or set(); issep = lambda c: chr(c) in SEPl
        else: issep = lambda c: c in _SEP
        x = None
        for i, c in enumerate(b):
            if issep(c):
                if x is not None: out.append((x, i - 1)); x = None
            elif x is None: x = i
        if x is not None and mode != 'wordend': out.append((x, len(b) - 1))
    return [(max(x, t - maxl + 1), t) for x, t in out if t < Le and t - x + 1 >= 3]


def _passes(model, txts, cap, fn, bs=64):
    """run the trunk over texts in batches; fn(j, text, states (Le, d) float on the model's device, surprise (Le,)) per text"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    for j0 in range(0, len(txts), bs):
        bb = txts[j0:j0 + bs]; X, M = _ws_batch(model, bb)
        with torch.no_grad(): lg = _ws_run(model, X, 0)
        h = cap['h'].float(); sp = -torch.log_softmax(lg.float(), -1).gather(-1, X[:, 1:lg.shape[1] + 1, None]).squeeze(-1)
        for j, b in enumerate(bb):
            Le = min(len(b) - 1, h.shape[1]); fn(j0 + j, b, h[j, :Le], sp[j, :Le])


def _passes_fast(model, txts, cap, fnb, tok=15360):
    """kra177 FAST PASSES (inf_epi_fast): texts in order of length, as many per batch as fit a token budget (64 x 240 bytes, the old batch), the whole
    batch handed over at once - fnb(original indices, texts, states (B, L, d), surprise (B, L), Le list). The trunk is causal and the padding is on the
    right, so a text's states do not depend on its batch; callers file results by original index, so every list keeps the old order."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    order = sorted(range(len(txts)), key=lambda i: -len(txts[i])); j = 0
    while j < len(order):
        n = max(1, tok // max(8, len(txts[order[j]]))); ix = order[j:j + n]; j += n
        bb = [txts[i] for i in ix]; X, M = _ws_batch(model, bb)
        with torch.no_grad(): lg = _ws_run(model, X, 0)
        h = cap['h'].float(); sp = -torch.log_softmax(lg.float(), -1).gather(-1, X[:, 1:lg.shape[1] + 1, None]).squeeze(-1)
        fnb(ix, bb, h, sp, [min(len(b) - 1, h.shape[1]) for b in bb])


def _mean_states_fast(model, txts, cap):
    """kra177: _mean_states on fast passes - masked mean over each text's states, one copy to the CPU per batch"""
    out = [None] * len(txts)
    def fnb(ix, bb, h, sp, Le):
        le = torch.tensor(Le, device=h.device).clamp(min=0); m = (torch.arange(h.shape[1], device=h.device)[None, :] < le[:, None]).float()
        s9 = ((h * m[..., None]).sum(1) / le.clamp(min=1)[:, None].float()).cpu()
        for k, i in enumerate(ix): out[i] = s9[k] if Le[k] > 0 else torch.zeros(h.shape[2])
    _passes_fast(model, txts, cap, fnb); return torch.stack(out)


def _mean_states(model, txts, cap, bs=512):
    if _EPI.get('fast'): return _mean_states_fast(model, txts, cap)
    out = [None] * len(txts)
    def fn(i, b, h, sp): out[i] = h.mean(0).cpu() if h.shape[0] else torch.zeros(h.shape[1])
    _passes(model, txts, cap, fn, bs); return torch.stack(out)


def _whiten(ref, vf=1.0, eps=1e-2):
    """whitening fitted on ref: the top min(width, rows // 4) principal directions (and only those carrying vf of the variance)"""
    mu = ref.mean(0); C = torch.cov((ref - mu).t()); ev, U = torch.linalg.eigh(C)
    k = int(min(ref.shape[1], max(16, ref.shape[0] // 4)))
    if vf < 1.0:
        cv = ev.flip(0).clamp(min=0).cumsum(0) / ev.clamp(min=0).sum().clamp(min=1e-12); k = int(min(k, max(16, int((cv < vf).sum()) + 1)))
    ev, U = ev[-k:], U[:, -k:]; Wm = U * (ev.clamp(min=0) + eps * ev.mean()) ** -0.5
    return (lambda Z: F.normalize((Z - mu) @ Wm, dim=-1)), Wm.shape[1]


def _splice_nulls(uw, rs, n, us):
    """kra165j SPLICED NULLS for the familiarity cut (inf_epi_fam_null 'splice'): never-read names that look like read ones - two different
    stored name spans joined (all but the last byte-reader token of one + the last token of the other, when both have 2+ tokens; else the first
    part of one + the last part of the other, cut near the middle in bytes). Label-free (no readout names, no word rule); exact stored spans left out."""
    try:
        from platypus.inference.bytenames import _BY, _tokens
        SEP, IN, EB = _BY.get('SEP'), _BY.get('INNER'), _BY.get('EB') or set()
    except Exception: SEP = IN = None; EB = set()
    def tk(b):
        if not SEP or IN is None: return []
        try: return _tokens(bytes(b).decode('latin-1'), SEP, IN, EB)
        except Exception: return []
    out, seen = [], set(); L = [w for w in uw if len(w) >= 4]
    if len(L) < 2: return out
    for _ in range(n * 8):
        if len(out) >= n: break
        a, b = rs.sample(L, 2)
        ta, tb = tk(a), tk(b)
        if len(ta) >= 2 and len(tb) >= 2: v = a[:ta[-1][0]] + b[tb[-1][0]:]
        else:
            i = rs.randint(max(2, int(len(a) * 0.35)), max(2, int(len(a) * 0.65))); j = rs.randint(max(1, int(len(b) * 0.35)), max(1, int(len(b) * 0.65)))
            v = a[:i] + b[j:]
        if len(v) >= 4 and v not in us and v not in seen and v != a and v != b: out.append(v); seen.add(v)
    return out


def _keep_gainneed(model, cfg, it_all, n9, win, cap, vis, hf):
    """kra163 RETENTION (inf_epi_retain 'gainneed'; offline neuro_mem: recall 0.92 vs 0.38 for the most recent, at a quarter of the room).
    NOVELTY TAG, set once when a sentence is first a candidate: the trunk's surprise on it (bits per byte relative to the median of the
    sentences tagged with it). NEED: decayed count of VERIFIED recalls (kra162 step-2 rows whose recalled sentence held the answer;
    unverified recalls do not count). SCORE = need + inf_epi_keep_lam * novelty. FLOOR: every name span the byte-name reader finds keeps its
    best-scored sentence (the last sentence of its kind is never dropped), then the rest fill by score. Returns (kept items, report line)."""
    t0 = time.time(); tag = _EPI.setdefault('nov', {}); use = _EPI.setdefault('use', {}); spc = _EPI.setdefault('spans', {})
    if _EPI.get('use_vis') != vis:                                             # one decay per sleep (the readout runs once per write mode)
        dk9 = float(getattr(cfg, 'inf_epi_use_decay', 0.7))
        for b in list(use): use[b] *= dk9
        _EPI['use_vis'] = vis
    bs = [_sb(x9) for x9 in it_all]
    new = [b for b in dict.fromkeys(bs) if b not in tag and len(b) > win + 2]
    if new:
        su = {}
        def fn(i, b, h, sp): su[i] = float(sp.mean()) if sp.numel() else float('nan')
        if _EPI.get('fast'):                                                   # kra177: the same per-sentence mean surprise, one copy per batch
            def fnb(ix, bb, h, sp, Le):
                le = torch.tensor(Le, device=sp.device).clamp(min=0); m = (torch.arange(sp.shape[1], device=sp.device)[None, :] < le[:, None]).float()
                mv = ((sp * m).sum(1) / le.clamp(min=1).float()).tolist()
                for k, i in enumerate(ix): su[i] = mv[k] if Le[k] > 0 else float('nan')
            with torch.no_grad(): _passes_fast(model, new, cap, fnb)
        else:
            with torch.no_grad(): _passes(model, new, cap, fn, bs=128)
        v9 = [x for x in su.values() if x == x]; med = float(np.median(v9)) if v9 else 1.0
        for i, b in enumerate(new): x = su.get(i, med); tag[b] = (x if x == x else med) / max(med, 1e-6)
    lam = float(getattr(cfg, 'inf_epi_retain_lam', 1.0))
    sc = np.array([use.get(b, 0.0) + lam * tag.get(b, 1.0) for b in bs]); order = np.argsort(-sc, kind='stable')
    keep, cov = [], set()
    for j in order:                                                            # FLOOR: the best sentence of each name span not yet covered
        b = bs[j]; sp9 = spc.get(b)
        if sp9 is None: sp9 = spc[b] = frozenset(bytes(b[x:t + 1]) for x, t in _wspans(b, len(b), 'names', win))
        if sp9 and not sp9 <= cov: keep.append((len(sp9 - cov), j)); cov |= sp9
    if int(getattr(cfg, 'inf_epi_retain_pairs', 0)):                         # kra165h PAIR FLOOR: also the best sentence of each pair of neighbouring
        pcv = set(); pk = []; ks0 = {j for nw, j in keep}; ppc = _EPI.setdefault('pairs', {})   #   name spans (a fact names two), so a read fact's own
        for j in order:                                                        #   sentence is not evicted while its subject's other sentences stay
            b = bs[j]; pp9 = ppc.get(b)
            if pp9 is None:
                sx9 = [bytes(b[x:t + 1]) for x, t in _wspans(b, len(b), 'names', win)]; pp9 = ppc[b] = frozenset(zip(sx9, sx9[1:]))
            if j in ks0: pcv |= pp9; continue
            if pp9 and not pp9 <= pcv: pk.append((len(pp9 - pcv), j)); pcv |= pp9
        npair = len(pk); keep = keep + [(0.5 * nw / (1.0 + nw), j) for nw, j in pk]   # below every span-floor sentence (>= 1), then by new pairs
        if len(ppc) > 400000: ppc.clear()
    nfloor = len(keep)                                                         # floor over room: the sentences that covered the most new spans first
    fm9 = float(getattr(cfg, 'inf_epi_retain_floor_max', 0.0)); nfl9 = int(fm9 * n9) if fm9 > 0 else n9; npk9 = None
    if fm9 > 0:                                                                # kra165j PAIR CAP: the pair floor only fills spare room - span floor + pairs at most
        sp9 = [x for x in keep if x[0] >= 1]; pq9 = sorted([x for x in keep if x[0] < 1], key=lambda x: (-x[0], -sc[x[1]]))   #   this share of the room (the
        pq9 = pq9[:max(0, nfl9 - len(sp9))]; npk9 = len(pq9); keep = sp9 + pq9    #   span floor itself is never cut by it: never less than kra165g kept)
    nuse9 = 0
    if int(getattr(cfg, 'inf_epi_retain_used', 0)):                           # kra165j: sentences with VERIFIED use (their recall held a step-2 row's answer) first
        ku9 = {j for nw, j in keep}; uj9 = [j for j in order if use.get(bs[j], 0.0) > 0]
        keep = [(1e9, j) for j in uj9] + [(nw, j) for nw, j in keep if j not in set(uj9)]; nuse9 = len(uj9)
    keep = [j for nw, j in sorted(keep, key=lambda x: (-x[0], -sc[x[1]]))][:n9]; ks = set(keep)
    kb = {bs[j] for j in ks}
    for j in order:                                                            # the rest by score; an exact repeat of a kept sentence takes no room
        if len(ks) >= n9: break
        if j not in ks and bs[j] not in kb: ks.add(j); kb.add(bs[j])
    sel = sorted(ks); rec = set(range(len(bs) - n9, len(bs)))
    # EVALUATION ONLY: held-back questions whose subject's name occurs in the kept sentences, against the most recent inf_epi_n
    jk = b'\n'.join(bs[j] for j in sel); jr = b'\n'.join(bs[len(bs) - n9:]); subs = [str(e['A']).encode('latin-1', 'replace') for e in hf][:300]
    c_gn = np.mean([s9 in jk for s9 in subs]) if subs else float('nan'); c_rc = np.mean([s9 in jr for s9 in subs]) if subs else float('nan')
    vh = {}
    for j in sel: v_ = int(it_all[j].get('v', -1)); vh[v_] = vh.get(v_, 0) + 1
    nu = sum(1 for b in use if use[b] > 0)
    rep = (f"  [EPISODIC MEMORY, RETENTION | visit {vis + 1}] (kra163 inf_epi_retain gainneed) {len(bs)} stored sentences, room {n9}: kept by novelty tag + verified use "
           f"(lam {lam:g}) with a floor of {nfloor} sentences (one per name span, {len(cov)} spans{', + one per neighbouring name pair, ' + str(npair) + ' more' if int(getattr(cfg, 'inf_epi_retain_pairs', 0)) else ''}){' - FLOOR OVER ROOM, cut by score' if nfloor > n9 else ''}{f' - PAIR CAP: span floor + pairs at most {nfl9} ({fm9:g} of the room), {npk9} pair sentences kept' if npk9 is not None else ''}{f'; {nuse9} sentences with verified use kept first' if int(getattr(cfg, 'inf_epi_retain_used', 0)) else ''}; "
           f"{len(set(sel) & rec)} of the kept are among the most recent {n9}; kept by visit read {dict(sorted(vh.items()))}; sentences with verified use {nu}; "
           f"newly tagged {len(new)} || EVALUATION: held-back subjects present in the memory's sentences {c_gn:.2f} vs most recent only {c_rc:.2f} (n {len(subs)}) [{time.time() - t0:.0f}s]")
    return [it_all[j] for j in sel], rep


def _ctx_of(r, txts, Si, ans=None):
    """kra165c: the context the pointer reads for a recall - the top recalled sentence, or (inf_epi_recall_k > 1) the top k distinct
    recalled sentences joined, the best one LAST (a cut from the left keeps it). kra165d SEPARATE READING (inf_epi_recall_sep): the k
    sentences are read one at a time - for training (answer given) the best-ranked one holding the answer, else the top one"""
    if len(r) > 7 and r[7]:
        if _EPI.get('sep'):
            if ans is not None:
                for k in r[7][::-1]:
                    if ans in txts[k]: return txts[k]
            return txts[Si[r[4]]]
        return b' '.join(bytes(txts[k]) for k in r[7])
    return txts[Si[r[4]]]


def _sents_w(r, n):
    """kra170 MIXTURE JOINT SCORING (inf_epi_ptr_mix): log P(sentence | question) for the n sentences _sents_of returns (same order), from the
    hybrid recall's own scores (softmax / T, T fitted on taught facts); zeros (no weighting) when off or without scores"""
    if not _EPI.get('mix') or _EPI.get('mix_off') or n <= 1 or len(r) <= 8 or r[8] is None: return [0.0] * n
    w = [x for x in r[8][::-1]][:n]
    if len(w) < n or any(not math.isfinite(x) for x in w): return [0.0] * n
    t = torch.tensor(w, dtype=torch.float64) / float(_EPI.get('mix_t', 1.0)); return torch.log_softmax(t, 0).tolist()


def _sents_of(r, txts, Si):
    """kra165d: the recalled sentences read one at a time (separate reading), best first; else the single context"""
    if _EPI.get('sep') and len(r) > 7 and r[7]: return [txts[k] for k in (r[7][-1:] if _EPI.get('top1_only') else r[7][::-1])]   # kra168c: top1_only for the readout
    return [_ctx_of(r, txts, Si)]


def _negs_of(r, txts, Si, ans, room):
    """kra165e: the recalled sentences that do NOT hold the answer (separate reading), as the pointer's negatives"""
    if not (_EPI.get('sep') and len(r) > 7 and r[7]): return []
    return [bytes(txts[k])[-room:] for k in r[7][::-1] if ans not in txts[k]]


def _hold_any(r, txts, Si, ans):
    if len(r) > 7 and r[7]: return any(ans in txts[k] for k in r[7])
    return ans in txts[Si[r[4]]]


def _ptr_feats(model, items, cap):
    """trunk states (frozen) of context + ' ' + question: (state at the question's last byte, the context's byte states)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    C9 = _EPI.get('fzc')                                                       # kra170 FEATURE CACHE (inf_epi_ptr_fzcache): within one readout the trunk is
    if C9 is not None:                                                         #   frozen, so the same (context, question) gives the same states - the
        miss = list(dict.fromkeys((bytes(c), bytes(q)) for c, q in items if (bytes(c), bytes(q)) not in C9))   #   attribution variants reuse them
        if miss:
            _EPI['fzc'] = None
            try:
                for k9, v9 in zip(miss, _ptr_feats(model, miss, cap)): C9[k9] = v9
            finally: _EPI['fzc'] = C9
        return [C9[(bytes(c), bytes(q))] for c, q in items]
    out = []
    for j0 in range(0, len(items), _ebs(model)):
        it = items[j0:j0 + _ebs(model)]; X, M = _ws_batch(model, [c + b' ' + q + b' ' for c, q in it])
        with torch.no_grad(): _ws_run(model, X, 0)
        H = cap['h'].float()
        for i, (c, q) in enumerate(it):
            lq = min(len(c) + len(q), H.shape[1] - 1); out.append((H[i, lq].detach(), H[i, :min(len(c), H.shape[1])].detach()))
    return out


def _ebs(model):
    """kra179 (inf_epi_bs, default 32 = as before): rows per trunk pass in the episodic readers (greedy answers, pointer features, trunk end
    pick, answer-bit scores, taught-row bits). Larger = fewer passes; each row's bytes and positions unchanged (right padding, causal trunk),
    so outputs match up to the GPU's shape-dependent rounding"""
    try: return max(1, int(getattr(model.cfg, 'inf_epi_bs', 32) or 32))
    except Exception: return 32


def _lex_index(txts, Si):
    """kra165m HYBRID RECALL index (inf_epi_recall_lex): the stored sentences' BYTE-READER tokens (3+ bytes; word-free) in an inverted index
    with document frequencies (BM25 statistics within the memory), and one episode per sentence"""
    import collections as _co
    from platypus.inference.bytenames import by_alltokens, by_ready
    if not by_ready(): return None
    inv, df, L = {}, _co.Counter(), []
    for i, t in enumerate(txts):
        tk = [x for x in by_alltokens(t) if len(x) >= 3]; L.append(len(tk))
        for w, c in _co.Counter(tk).items(): df[w] += 1; inv.setdefault(w, []).append((i, c))
    fe = {}
    for e, si in enumerate(Si):
        if si not in fe: fe[si] = e
    return {'inv': inv, 'df': df, 'N': len(txts), 'L': L, 'avg': max(1.0, float(np.mean(L)) if L else 1.0), 'fe': fe}


def _lex_top(LX, q, m):
    """kra165m: BM25 over byte-reader tokens - the m best stored sentences for a question, with their scores"""
    import math, collections as _co
    from platypus.inference.bytenames import by_alltokens
    inv, df, N, L, avg = LX['inv'], LX['df'], LX['N'], LX['L'], LX['avg']; sc = _co.defaultdict(float)
    cap = max(50, int(0.01 * N))                                               # speed: the question's 8 RAREST tokens, each in at most 1% of the
    tq = sorted((df.get(x, 0), x) for x in {x for x in by_alltokens(q) if len(x) >= 3})   #   sentences (offline, 122k sentences: top-1 0.90 vs 0.94 for all tokens, 0.4 ms a question)
    for d, w in [(d, w) for d, w in tq if 0 < d <= cap][:8]:
        idf = math.log(1 + (N - d + 0.5) / (d + 0.5))
        for i, c in inv[w]: sc[i] += idf * c * 2.2 / (c + 1.2 * (0.25 + 0.75 * L[i] / avg))
    return sorted(sc.items(), key=lambda x: -x[1])[:m]


def _ptr_extract(c, p, win, rule=False):
    """the answer at position p: the byte reader's name span starting there, else the bytes up to the next '.', ',' or ';' (no name list)"""
    if _EPI.get('lat') is not None and not _EPI.get('lat_noend') and not rule:              # kra165t: the learned end chooser (kra165w: lat_noend = rule ends)
        try:
            u9 = _lat_end(c, p)
            if u9: return u9
        except Exception: pass
    sx9 = _wspans(c, len(c), 'names', win)
    for k9, (x, t) in enumerate(sx9):
        if x == p:
            if _EPI.get('join'):                                               # kra165m WHOLE-NAME ANSWERS (inf_epi_ans_join): the following name spans
                try:                                                           #   joined while one byte - the byte reader's INNER separator - lies between
                    from platypus.inference.bytenames import _BY as _BYj        #   ('Diana' + 'Wynne' + 'Jones'); at most 4 spans
                    inn = _BYj.get('INNER'); inn = inn.encode('latin-1') if isinstance(inn, str) else inn
                    bl9 = _EPI.get('blob')                                     # kra165o STOPPING RULE (inf_epi_ans_join_rec): only while the longer name
                    rr9 = _EPI.get('join_rare')                                #   recurs as a unit in another stored sentence (twice in the memory)
                    for x2, t2 in sx9[k9 + 1:k9 + 4]:                          # kra165p (inf_epi_ans_join_rare): OR the next span is itself a rare name
                        if inn is not None and x2 == t + 2 and c[t + 1:t + 2] == inn:   #   (read at most the byte reader's own rarity limit: 'Torbern' + 'Bergman')
                            if bl9 is not None:
                                nb9 = bytes(c[x:t2 + 1]); f9 = bl9.find(nb9)
                                if f9 < 0 or bl9.find(nb9, f9 + 1) < 0:
                                    ok9 = False
                                    if rr9:
                                        from platypus.inference.bytenames import by_df as _bydf
                                        d9 = _bydf(_BYj.get('df') or {}, bytes(c[x2:t2 + 1])); ok9 = 0 < d9 <= int(_BYj.get('mx', 40))
                                    if not ok9: break
                            t = t2
                        else: break
                except Exception: pass
            return c[x:t + 1]
    if _EPI.get('unit'):                                                       # kra165r: a token start that is not a name -> its recurring unit
        u9 = _unit_ans(c, p)
        if u9: return u9
    e9 = p; st9 = b'.,;'
    if _EPI.get('learned_sep'):                                                # kra165p: the fallback answer ends at one of the byte reader's LEARNED
        try:                                                                   #   separators (not its inner one), not at a fixed '.', ',' or ';'
            from platypus.inference.bytenames import _BY as _BYs
            sp9 = _BYs.get('SEP'); in9 = _BYs.get('INNER')
            if sp9: st9 = bytes(ord(ch) for ch in sp9 if ch != in9 and ord(ch) < 256) or st9
        except Exception: pass
    while e9 < len(c) and c[e9] not in st9: e9 += 1
    return c[p:e9].strip()


def _fresh_name(rs, avoid):
    syl = ['zo', 'qui', 'fa', 'bel', 'tev', 'ra', 'mon', 'gal', 'vin', 'sen', 'pel', 'dra', 'cor', 'an', 'tar', 'ul', 'ex', 'yr', 'lo', 'mi', 'ke', 'su']
    while True:
        v = ''.join(rs.choice(syl) for _ in range(rs.randint(2, 4))).capitalize().encode()
        if v not in avoid: return v


def _swap_items(items, win, rs, subj=True):
    """kra165b NAME-SWAPPED POINTER ITEMS: the answer in the context (and, where found, the subject in the context and the question) replaced
    by fresh invented names - the answer then exists only in the context, so the question state cannot already hold it (no shortcut)"""
    out = []
    for it9 in items:
        c, q, p = it9[:3]; e = p
        while e < len(c) and c[e] not in b'.,;': e += 1
        a = c[p:e].strip()
        if len(a) < 2: continue
        a2 = _fresh_name(rs, {a}); c2 = c.replace(a, a2); q2 = q
        if subj:
            sp = [(x, t) for x, t in _wspans(q, len(q), 'names', win) if x == 0]
            if sp:
                A = q[:sp[0][1] + 1]
                if len(A) >= 3 and A in c2 and A != a: A2 = _fresh_name(rs, {a, a2, A}); c2 = c2.replace(A, A2); q2 = A2 + q[len(A):]
        p2 = c2.find(a2)
        if p2 >= 0: out.append((c2, q2, p2))
    return out


def _byte_classes(T, K=8, seed=0):
    """kra165t: learned byte classes (k-means on each byte's distribution of the byte before and the byte after, Hellinger); str -> class"""
    import collections as _co
    occ = _co.Counter()
    for t in T: occ.update(t)
    V = [b for b, n in occ.most_common() if n >= 50]; ix = {b: i for i, b in enumerate(V)}; n = len(V)
    if n < K + 2: return {}
    Lc = np.zeros((n, n)); Rc = np.zeros((n, n))
    for t in T:
        for x, y in zip(t, t[1:]):
            i, j = ix.get(x), ix.get(y)
            if i is not None and j is not None: Rc[i, j] += 1; Lc[j, i] += 1
    X = np.sqrt(np.hstack([Lc / (Lc.sum(1, keepdims=True) + 1), Rc / (Rc.sum(1, keepdims=True) + 1)]))
    rng = np.random.default_rng(seed); C = X[rng.choice(n, K, replace=False)]
    for _ in range(50):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([X[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(K)])
    return {V[i]: int(lab[i]) for i in range(n)}


def _lat_cnt(u):
    """kra165t: stored sentences holding the bytes u (the memory's byte-token index: the rarest token's sentences checked; a lone token: its
    sentence count; no indexed token: treated as common), + the training copies while the scorers are fitted"""
    L = _EPI['lat_ix']; cc = L['cache']; u = bytes(u)
    if u in cc: return cc[u]
    from platypus.inference.bytenames import by_alltokens
    tk = by_alltokens(u)
    if not tk: n = L['N']
    else:
        ds = sorted((L['df'].get(t, 0), t) for t in set(tk))
        if ds[0][0] == 0: n = 0
        elif len(tk) == 1 and len(tk[0]) == len(u.strip()): n = ds[0][0]
        elif ds[0][0] > 3000: n = ds[0][0]
        else: n = sum(1 for i, _ in L['inv'][ds[0][1]] if u in L['txts'][i])
    if L.get('aug'): n += L['aug'].count(u)
    cc[u] = n; return n


def _lat_oh(ch):
    K = int(_EPI.get('lat_K', 8)); v = [0.0] * (K + 1); v[_EPI.get('cls', {}).get(ch, K)] = 1.0; return v


def _lat_toks(c):
    from platypus.inference import bytenames as _bn
    st = bytes(c).decode('latin-1'); return st, _bn._tokens(st, _bn._BY['SEP'], _bn._BY['INNER'], _bn._BY.get('EB') or set())


def _lat_end_feats(c, st, toks, k):
    """kra165t END CANDIDATES from token k: 1-6 tokens, with recurrence, cohesion, rarity, the gap after and the learned byte classes"""
    from platypus.inference import bytenames as _bn
    SEP, IN = _bn._BY['SEP'], _bn._BY['INNER']; K = int(_EPI.get('lat_K', 8)); cl = _EPI.get('cls', {}); out = []
    for j in range(k, min(k + 6, len(toks))):
        x0 = toks[k][0]; y = toks[j][1]; span = bytes(c[x0:y]); nxt = toks[j + 1] if j + 1 < len(toks) else None
        cn = _lat_cnt(span); cpre = _lat_cnt(bytes(c[x0:toks[j - 1][1]])) if j > k else None; cnx = _lat_cnt(bytes(c[x0:nxt[1]])) if nxt is not None else 0
        last = st[toks[j][0]:toks[j][1]].encode('latin-1'); nx = st[nxt[0]:nxt[1]].encode('latin-1') if nxt else b''
        f = [math.log1p(cn), math.log1p(cnx) - math.log1p(cn), (math.log1p(cn) - math.log1p(cpre)) if cpre is not None else 0.0, float(j - k), float(j == k),
             float(nxt is not None and nxt[2] == 'inner'), float(nxt is None), math.log1p(_lat_cnt(last)), math.log1p(_lat_cnt(nx)) if nxt else 0.0,
             float(nxt is not None and any(ch in SEP and ch != IN for ch in st[toks[j][1]:nxt[0]])), float(cn >= 2), float(cnx >= 2)] + _lat_oh(st[toks[j][0]]) \
            + (_lat_oh(st[nxt[0]]) if nxt else [0.0] * (K + 1)) + [float(nxt is not None and cl.get(st[nxt[0]]) == cl.get(st[toks[k][0]]))]
        out.append((f, y))
    return out


def _lat_start_feats(c, st, toks, win):
    """kra165t START CANDIDATES: every token start, with its recurrence, length, place, the gap before, the learned byte classes, and
    whether it is a byte-reader name start or the context's first name (the subject)"""
    from platypus.inference import bytenames as _bn
    SEP, IN = _bn._BY['SEP'], _bn._BY['INNER']; K = int(_EPI.get('lat_K', 8))
    sp = _wspans(c, len(c), 'names', win); names = {x for x, t in sp}; lo = (sp[0][1] + 1) if sp else 0; f0 = sp[0][0] if sp else -1; out = []
    for i, (x, y, g) in enumerate(toks):
        tk = bytes(c[x:y]); prev = toks[i - 1] if i else None
        f = [math.log1p(_lat_cnt(tk)), float(len(tk)), float(i), float(x - lo), float(g == 'inner'), float(x in names), float(x == f0),
             float(prev is not None and any(ch in SEP and ch != IN for ch in st[prev[1]:x]))] + _lat_oh(st[x]) + (_lat_oh(st[prev[0]]) if prev else [0.0] * (K + 1))
        out.append((f, x))
    return out


def _lat_lr(X, Y, steps=400):
    """kra165t: logistic regression (standardised features, L2 1e-4); returns (mu, sd, w, b)"""
    X = torch.tensor(np.array(X), dtype=torch.float32); Y = torch.tensor(np.array(Y), dtype=torch.float32)
    mu = X.mean(0); sd = X.std(0).clamp(min=1e-3); Xs = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True); opt = torch.optim.Adam([w, b], lr=0.05)
    with torch.enable_grad():
        for _ in range(steps):
            loss = F.binary_cross_entropy_with_logits(Xs @ w + b, Y) + 1e-4 * (w * w).sum(); opt.zero_grad(); loss.backward(); opt.step()
    return (mu, sd, w.detach(), b.detach())


def _lat_score(M, X):
    mu, sd, w, b = M; return (((torch.tensor(np.array(X), dtype=torch.float32) - mu) / sd) @ w + b).tolist()


def _lat_inv_model(smp, LX, win, ans, IN):
    """kra165u (inf_epi_lattice_inv 1): WORD-FREE INVENTED ANSWERS - a byte 3-gram model per learned byte class of the byte reader's own
    name-span units (rare: 2 to inf_df stored sentences), sampled with the classes and lengths of the TAUGHT answers. Offline (24 Dec, 272
    Re-DocRED questions, given the start, 3 seeds): end exact 0.78/0.78/0.77 vs invented syllables 0.77/0.76/0.77 vs the rule 0.65; spliced real
    units instead of new ones 0.71. Returns (sampler, note) or (None, note)"""
    import collections as _co
    from platypus.inference import bytenames as _bn
    cl = _EPI.get('cls', {}); K = int(_EPI.get('lat_K', 8)); mx = int(_bn._BY.get('mx', 40)); df = LX['df']
    ast, alen = _co.Counter(), _co.Counter()
    for a in ans:
        st, tk = _lat_toks(a)
        if tk: ast[cl.get(st[tk[0][0]], K)] += 1; alen[min(3, len(tk))] += 1
    if sum(alen.values()) < 20: return None, f"invented syllables (only {sum(alen.values())} taught answers)"
    byc = _co.defaultdict(set)
    for s in smp[:3000]:
        st, tk = _lat_toks(s)
        for x, t in _wspans(s, len(s), 'names', win):
            for p_, q_, g_ in tk:
                u = st[p_:q_]
                if p_ >= x and q_ <= t + 1 and len(u) >= 3 and IN not in u and 2 <= df.get(u.encode('latin-1'), 0) <= mx: byc[cl.get(u[0], K)].add(u)
    ncl = [k for k, v in byc.items() if len(v) >= 20 and ast[k]]
    if not ncl: return None, "invented syllables (no learned class with 20+ name units)"
    wcl = [ast[k] for k in ncl]; NK = sorted(alen); NW = [alen[k] for k in NK]; GM = {}
    for k in ncl:
        g = _co.defaultdict(_co.Counter)
        for u in byc[k]:
            w = '\x02\x02' + u + '\x03'
            for i in range(2, len(w)): g[w[i - 2:i]][w[i]] += 1
        GM[k] = {c: (list(n_.keys()), list(n_.values())) for c, n_ in g.items()}
    LU = {k: sorted(byc[k]) for k in ncl}
    def part(r):
        k = r.choices(ncl, wcl)[0]; g = GM[k]; ctx = '\x02\x02'; out = ''
        for _ in range(14):
            ks, ws = g[ctx]; ch = r.choices(ks, ws)[0]
            if ch == '\x03': break
            out += ch; ctx = ctx[1] + ch
        return out or r.choice(LU[k])
    def inv(r):
        return IN.join(part(r) for _ in range(r.choices(NK, NW)[0])).encode('latin-1')
    return inv, f"learned-unit inventions ({sum(len(v) for v in LU.values())} name units in {len(ncl)} classes, from {sum(alen.values())} taught answers)"


def _lat_fit(cfg, txts, LX, win, seed, excl=(), ans=()):
    """kra165t LEARNED START SHORTLIST + END CHOOSER (inf_epi_lattice): SWAPPED SELF-MADE ITEMS from the stored sentences - a byte-reader name
    span (not the first) replaced by an INVENTED answer (1-3 name parts of invented syllables, or a digit string), its copies put into 1-4
    other stored sentences so it recurs as a unit; the exact start and end are known (no gold label, no word list). Offline (23 Dec, Re-DocRED
    gold, given the start): end exact 0.78 vs today's join rules 0.62; start top-5 holds the gold start 0.95 vs the name mask 0.86."""
    import random as _r
    from platypus.inference import bytenames as _bn
    rs = _r.Random(seed); IN = _bn._BY['INNER']; n = int(getattr(cfg, 'inf_epi_lattice_n', 3000))
    smp = [bytes(t) for t in rs.sample(list(txts), min(len(txts), 6000))]
    _EPI['cls'] = _byte_classes([t.decode('latin-1') for t in smp], int(_EPI.get('lat_K', 8)), seed)
    _EPI['lat_ix'] = {'inv': LX['inv'], 'df': LX['df'], 'N': LX['N'], 'txts': txts, 'cache': {}, 'aug': None}
    syl = ['zo', 'qui', 'fa', 'bel', 'tev', 'ra', 'mon', 'gal', 'vin', 'sen', 'pel', 'dra', 'cor', 'an', 'tar', 'ul', 'ex', 'yr', 'lo', 'mi', 'ke', 'su']
    def inv(r):
        t = r.random()
        if t < 0.25: return str(r.randint(1000, 2025)).encode()
        if t < 0.32: return (str(r.randint(1, 28)) + IN + ''.join(r.choice(syl) for _ in range(r.randint(2, 3))).capitalize() + IN + str(r.randint(1000, 2025))).encode('latin-1')
        k = r.choice([1, 1, 2, 2, 3]); return IN.encode('latin-1').join(''.join(r.choice(syl) for _ in range(r.randint(2, 3))).capitalize().encode() for _ in range(k))
    note = 'invented syllables'
    if int(getattr(cfg, 'inf_epi_lattice_inv', 0)):                            # kra165u: word-free invented answers from learned units
        inv2, note = _lat_inv_model(smp, LX, win, [bytes(a) for a in ans], IN)
        if inv2 is not None: inv = inv2
    pool = list(range(len(txts))); rs.shuffle(pool); made, aug = [], []
    for i in pool:
        if len(made) >= n: break
        s = bytes(txts[i]); e9 = s.find(b'. ')
        if e9 > 0: s = s[:e9 + 1]
        if len(s) < 30 or any(A in s for A in excl): continue
        sp = _wspans(s, len(s), 'names', win)
        if len(sp) < 2: continue
        xB, tB = sp[rs.randrange(1, len(sp))]; a = inv(rs); made.append((s[:xB] + a + s[tB + 1:], xB, xB + len(a)))
        for _ in range(rs.randint(1, 4)):
            o = bytes(txts[pool[rs.randrange(len(pool))]]); sp2 = _wspans(o, len(o), 'names', win)
            if sp2: x2, t2 = sp2[rs.randrange(len(sp2))]; aug.append(o[:x2] + a + o[t2 + 1:])
    _EPI['lat_ix']['aug'] = b'\n'.join(aug)
    XE, YE, XS, YS, ne, ns = [], [], [], [], 0, 0
    for s2, x0, y0 in made:
        st, toks = _lat_toks(s2); k = next((i for i, (x, y, g) in enumerate(toks) if x == x0), None)
        if k is None: continue
        E9 = _lat_end_feats(s2, st, toks, k)
        if any(y == y0 for f, y in E9): XE += [f for f, y in E9]; YE += [int(y == y0) for f, y in E9]; ne += 1
        S9 = _lat_start_feats(s2, st, toks, win)
        if any(x == x0 for f, x in S9): XS += [f for f, x in S9]; YS += [int(x == x0) for f, x in S9]; ns += 1
    _EPI['lat_ix']['aug'] = None; _EPI['lat_ix']['cache'] = {}
    if ne < 50 or ns < 50: _EPI['lat'] = None; return f"too few items (end {ne}, start {ns})"
    _EPI['lat'] = {'e': _lat_lr(XE, YE), 's': _lat_lr(XS, YS), 'k': int(getattr(cfg, 'inf_epi_lattice_k', 8)), 'win': win}
    return f"{len(made)} swapped items (end {ne}, start {ns}), byte classes {len(set(_EPI['cls'].values()))}, answers: {note}"


def _lat_starts(c, n):
    """kra165t: the top-k token starts by the learned start score (positions < n)"""
    L = _EPI['lat']; mc = L.setdefault('mc', {}); key = (bytes(c), int(n))
    if key in mc: return list(mc[key])
    st, toks = _lat_toks(c); S9 = [(f, x) for f, x in _lat_start_feats(c, st, toks, L['win']) if x < n]
    if not S9: return []
    sc = _lat_score(L['s'], [f for f, x in S9]); o = sorted(range(len(S9)), key=lambda i: -sc[i]); r = [S9[i][1] for i in o[:L['k']]]
    if len(mc) < 200000: mc[key] = r
    return list(r)


def _lat_end(c, p):
    """kra165t: the answer from start p - the end the learned end chooser scores highest; None when p is not a token start"""
    L = _EPI['lat']; st, toks = _lat_toks(c); k = next((i for i, (x, y, g) in enumerate(toks) if x == p), None)
    if k is None: return None
    E9 = _lat_end_feats(c, st, toks, k)
    if not E9: return None
    sc = _lat_score(L['e'], [f for f, y in E9]); return bytes(c[p:E9[int(np.argmax(sc))][1]])


def _qtick(k):
    """kra165r QUERY TIMING (inf_epi_qtime): device-synchronised time per stage of the memory query, summed over a precompute; None starts"""
    if not _EPI.get('qtime'): return
    import time as _tq
    if torch.cuda.is_available(): torch.cuda.synchronize()
    now = _tq.time()
    if k is not None: QT = _EPI.setdefault('qt', {}); QT[k] = QT.get(k, 0.0) + now - _EPI.get('qt_last', now)
    _EPI['qt_last'] = now


def _tok_spans(c):
    """kra165r: the byte reader's tokens of a text, (start, end exclusive, gap), positions as its name spans' (no name rule)"""
    from platypus.inference import bytenames as _bn
    if _bn._BY.get('C') is None or not _bn._BY.get('SEP') or _bn._BY.get('INNER') is None: return []
    try:
        st, ix, units = _bn._seg_o(bytes(c))
        return _bn._tokens(st, _bn._BY['SEP'], _bn._BY['INNER'], _bn._BY.get('EB') or set())
    except Exception: return []


def _unit_ans(c, p):
    """kra165r (inf_epi_ans_unit): at a token start p that is not a name: the longest run of 1-4 tokens joined by the inner separator that
    occurs twice in the stored sentences (a recurring unit), else the first token; None when p is not a token start"""
    tk = _tok_spans(c); k = next((i for i, (a, b, g) in enumerate(tk) if a == p), None)
    if k is None: return None
    best = tk[k][1]; bl = _EPI.get('blob')
    if bl is not None:
        for j in range(k + 1, min(k + 4, len(tk))):
            if tk[j][2] != 'inner': break
            u = bytes(c[p:tk[j][1]]); f = bl.find(u)
            if f >= 0 and bl.find(u, f + 1) >= 0: best = tk[j][1]
    return c[p:best]


def _ns_mask(c, n, p=None):
    """kra165n NAME-START POINTER (inf_epi_ptr_nstart): the positions the pointer may choose - where the byte reader's name spans start in
    the context (and, in training, the answer's own start); None when off or the context has no span"""
    if not _EPI.get('nstart'): return None
    if _EPI.get('lat') is not None and not _EPI.get('lat_nostart'):            # kra165t: the learned start shortlist (training: + the answer's start)
        try:
            xs = _lat_starts(c, n)
            if p is not None and 0 <= p < n: xs.append(p)
            if xs: m = torch.zeros(n, dtype=torch.bool); m[xs] = True; return m
        except Exception: pass
    xs = [x for x, t in _wspans(c, len(c), 'names', int(_EPI.get('win', 6))) if x < n]
    if _EPI.get('tokstart'): xs = sorted(set(xs) | {a for a, b, g in _tok_spans(c) if a < n})   # kra165r: + every token start
    if p is not None and 0 <= p < n: xs.append(p)
    if not xs: return None
    m = torch.zeros(n, dtype=torch.bool); m[xs] = True; return m


def _align_feats(c, q, n):
    """kra168 QUESTION ALIGNMENT (inf_epi_ptr_align): per context position p (n of them), [log(1 + bytes of the question that end right before
    p in the context: their longest common suffix, spaces at the end ignored, capped at 64), 1 if the 5 bytes from p occur in the question
    (a start that repeats the question)] - the precise in-context lookup a recurrent trunk lacks; byte matching only (no words)"""
    c = bytes(c); qs = bytes(q).rstrip(); F9 = torch.zeros(4 if _EPI.get('al_subj') else 2, n)
    if len(qs) < 2: return F9
    if _EPI.get('al_subj'):                                                    # kra168b SUBJECT ANCHORING (inf_epi_ptr_align_subj): the question's own name
        try:                                                                   #   spans (4+ bytes) found in the context; per start: nearness after the closest
            qn = [bytes(qs[x:t + 1]) for x, t in _wspans(qs, len(qs), 'names', int(_EPI.get('win', 6))) if t + 1 - x >= 4]   #   occurrence's end (exp(-d / 32), within
            ns9 = sorted(x for x, t in _wspans(c, len(c), 'names', int(_EPI.get('win', 6))))   #   160 bytes) and 1 for the first name start after it - the
            for A9 in qn:                                                      #   paraphrase signal (offline: nearest name after the subject 0.55 vs random 0.16)
                i9 = c.find(A9)
                while i9 >= 0:
                    e9 = i9 + len(A9); nx9 = next((x for x in ns9 if x >= e9), None)
                    for p9 in range(e9, min(n, e9 + 160)): F9[2, p9] = max(float(F9[2, p9]), math.exp(-(p9 - e9) / 32.0))
                    if nx9 is not None and nx9 < n: F9[3, nx9] = 1.0
                    i9 = c.find(A9, i9 + 1)
        except Exception: pass
    k = min(3, len(qs)); tail = qs[-k:]; i = c.find(tail); mm9 = 0
    while i >= 0:
        e = i + k; m = 0                                                       # the question's last bytes end at e; the answer may start at e (+ spaces)
        while m < 64 and m < len(qs) and e - 1 - m >= 0 and c[e - 1 - m] == qs[len(qs) - 1 - m]: m += 1
        mm9 = max(mm9, m)
        p = e
        while p < len(c) and c[p:p + 1] == b' ': p += 1
        if p < n: F9[0, p] = max(float(F9[0, p]), math.log1p(m))
        i = c.find(tail, i + 1)
    for p in range(min(n, len(c))):
        if c[p:p + 5] and len(c[p:p + 5]) == 5 and c[p:p + 5] in qs: F9[1, p] = 1.0
    if _EPI.get('al_subj') and _EPI.get('subj_gate') and not _EPI.get('subj_gate_off') and mm9 >= 8:
        try:                                                                   # the match must cover 8+ question bytes OUTSIDE its name spans (relation
            nm9 = set()                                                        #   words): 'The sibling of Ursula Jones is ' matches only the name + ' is'
            for x9, t9 in _wspans(qs, len(qs), 'names', int(_EPI.get('win', 6))): nm9.update(range(x9, t9 + 1))
            if sum(1 for p9 in range(len(qs) - mm9, len(qs)) if p9 not in nm9 and qs[p9:p9 + 1] != b' ') >= 8: F9[2:] = 0.0
        except Exception: pass                                                           # kra172 GATED SUBJECT ANCHORING: off where the question's own words already match
    return F9


AL_MIN = math.log1p(4)                                                         # kra168: 4+ question bytes right before a position make it a candidate start


def _ptr_al(P, c, q, n, dev):
    """kra168: (the learned alignment term (weights P['al']), the candidate starts it adds) for one context, or (None, None)"""
    if q is None or P.get('al') is None or _EPI.get('al_off'): return None, None
    F9 = _align_feats(c, q, n).to(dev); am = F9[0] >= AL_MIN
    if _EPI.get('wide') and not _EPI.get('wide_off'): am = am | _wide_mask(c, q, n).to(dev)   # kra168c WIDER CANDIDATE STARTS
    return (P['al'].to(dev)[:, None] * F9).sum(0), am


def _wide_mask(c, q, n):
    """kra168c WIDER CANDIDATE STARTS (inf_epi_ptr_wide): every byte-reader token start within 160 bytes after an occurrence of the question's own
    name span (4+ bytes) may be the answer start (offline, paraphrased questions: name starts cover 0.50 of the answers, these 0.98)"""
    m = torch.zeros(n, dtype=torch.bool)
    try:
        from platypus.inference import bytenames as _bn
        c = bytes(c); qs = bytes(q).rstrip(); w = int(_EPI.get('win', 6))
        qn = [bytes(qs[x:t + 1]) for x, t in _wspans(qs, len(qs), 'names', w) if t + 1 - x >= 4]
        if not qn: return m
        st = c.decode('latin-1'); tk = _bn._tokens(st, _bn._BY['SEP'], _bn._BY['INNER'], _bn._BY.get('EB') or set())
        for A9 in qn:
            i9 = c.find(A9)
            while i9 >= 0:
                e9 = i9 + len(A9)
                for x, y, g in tk:
                    if e9 <= x <= e9 + 160 and x < n: m[x] = True
                i9 = c.find(A9, i9 + 1)
    except Exception: pass
    return m


def _ptr_sc(P, fq, fk, c, q=None):
    """the pointer's scores over the context's positions (kra165n: name starts only, when on; kra168: + the question alignment term, and the
    positions right after 4+ question bytes join the candidate starts); scores on the training scale (/ 8) when the alignment is on"""
    sc = P['Wk'](fk) @ P['Wq'](fq)
    a9, am9 = _ptr_al(P, c, q, sc.shape[0], sc.device)
    SP9 = _EPI.get('shape_prior')                                              # kra172 TRUNK SHAPE PRIOR (readout): + lam x log P_trunk(the start's first byte | the
    if SP9 is not None and q is not None and bytes(q) in SP9:                  #   question alone) - the trunk's own guess of the answer's shape (digit, capital ...)
        cb9 = torch.tensor(list(bytes(c)[:sc.shape[0]]) + [32] * max(0, sc.shape[0] - len(c)), device=sc.device, dtype=torch.long)
        sc = sc + float(_EPI.get('shape_lam', 1.0)) * SP9[bytes(q)].to(sc.device)[cb9]
    m = _ns_mask(c, sc.shape[0])
    if m is not None and am9 is not None: m = m.to(sc.device) | am9
    if a9 is not None: sc = _zs(sc, m) * _ptemp(P) + a9                       # kra168: the pointer's own score standardised over the candidates (kra170: x a learned temperature)
    return sc.masked_fill(~m.to(sc.device), float('-inf')) if m is not None else sc


def _ptemp(P):
    """kra170 LEARNED TEMPERATURE (inf_epi_ptr_temp): the z-scored trunk term's scale (z over n candidates is at most sqrt(n - 1), so without it the
    trunk pointer can never be decisive); 0 for the readout BILINEAR OFF (alignment features only)"""
    if _EPI.get('bil_off') or _EPI.get('bil0'): return 0.0                     # kra171c: bil0 = ALIGNMENT-ONLY POINTER (inf_epi_ptr_bil 0), training and answers
    return torch.exp(P['lt']) if P.get('lt') is not None else 1.0


def _end_cands(c, s, win):
    """kra170 END POINTER: candidate answer ends e (exclusive) after the start s: every boundary (space, punctuation, the context's end) within 64
    bytes, plus the rule end; features [space, , ; . :, ( ) quote, next word capitalised or a digit, log length, IS THE RULE END, context end]"""
    c = bytes(c); n = len(c); rul = None
    try:
        a9 = _ptr_extract(c, s, win, rule=True)
        if a9 and c[s:s + len(a9)] == bytes(a9): rul = s + len(a9)
    except Exception: pass
    E = [e for e in range(s + 1, min(n, s + 64) + 1) if e == n or c[e:e + 1] in (b' ', b',', b'.', b';', b':', b'(', b')', b'"', b"'")]
    if rul is not None and rul not in E: E.append(rul); E.sort()
    Fe = []
    for e in E:
        nx = c[e:e + 1]; nw = c[e + 1:e + 2] if nx == b' ' else b''
        Fe.append([float(nx == b' '), float(nx in (b',', b';', b'.', b':')), float(nx in (b'(', b')', b'"', b"'")), float(bool(nw) and (nw.isupper() or nw.isdigit())),
                   math.log1p(e - s), float(e == rul), float(e == n)])
    return E, torch.tensor(Fe, dtype=torch.float32) if Fe else torch.zeros(0, 7)


def _end_logits(P, c, s, fq, fk, win):
    """kra170: (candidate ends, their logits) for the start s, or (None, None) without an end pointer"""
    EP = P.get('end') if P is not None else None
    if EP is None or _EPI.get('endp_off'): return None, None
    E, Fe = _end_cands(c, s, win)
    if not E: return None, None
    dev = EP['w'].device; ix = torch.tensor([min(e - 1, fk.shape[0] - 1) for e in E], device=dev); s9 = min(s, fk.shape[0] - 1)
    u = EP['Wb'](fk[s9].float()) + EP['Wc'](fq.float()); lg = (EP['Wa'](fk[ix].float()) @ u) / 8.0 + Fe.to(dev) @ EP['w']
    return E, lg


def _end_pick(P, c, s, fq, fk, win, k=1):
    """kra170: the k most probable answers starting at s with their probabilities (the end pointer), else the rule's answer with probability 1"""
    E, lg = _end_logits(P, c, s, fq, fk, win)
    if E is None: return [(_ptr_extract(c, s, win), 1.0)]
    pr = torch.softmax(lg.float(), 0); top = torch.topk(pr, min(k, len(E))); c = bytes(c)
    return [(c[s:E[int(i)]].strip() or None, float(v)) for v, i in zip(top.values, top.indices)]


def _zs(x, m=None):
    """kra168: scores standardised over the candidate positions (mask m; last dim), so the alignment term is on the same scale"""
    if m is None: m = torch.ones_like(x, dtype=torch.bool)
    m = m.to(x.device); mf = m.float(); n = mf.sum(-1, keepdim=True).clamp(min=1.0)
    mu = (x * mf).sum(-1, keepdim=True) / n; var = (((x - mu) * mf) ** 2).sum(-1, keepdim=True) / n
    return (x - mu) / var.clamp(min=1e-6).sqrt()


def _ptr_start_acc(model, items, cap):
    """share of items where the pointer's top position is the answer start"""
    P = _EPI.get('ptr')
    if P is None or not items: return float('nan')
    Fz = _ptr_feats(model, [(c, q) for c, q, p in items], cap)
    with torch.no_grad(): return float(np.mean([int(_ptr_sc(P, fq, fk, c, q).argmax()) == p for (fq, fk), (c, q, p) in zip(Fz, items)]))


def _ptr_items(cfg, qa, R, txts, Si):
    L0 = int(getattr(cfg, 'seq_len', 256)); items = []
    for (q, a), r in zip(qa, R):
        if r[0] is None or r[4] < 0: continue
        room = L0 - len(q) - len(a) - 6
        if room < 8: continue
        c = _ctx_of(r, txts, Si, a[:-1].strip())[-room:]; p = c.find(a[:-1].strip())
        if p >= 0: items.append((c, q, p))
    return items


def _self_items(cfg, txts, win, excl, n, seed, mode='names'):
    """kra165c SELF-MADE POINTER QUESTIONS (inf_epi_pointer_self): stored sentences 'A r B.' turned into 'A r' -> find B in the sentence. The
    trunk was never taught these questions, so their question states look like a held-back fact's (no answer already in the question state);
    word-free (the byte reader's name spans), label-free, any number. Sentences naming a held-back test subject are left out."""
    import random as _r
    rs = _r.Random(seed); L0 = int(getattr(cfg, 'seq_len', 256)); ix = list(range(len(txts))); rs.shuffle(ix); out = []
    for i in ix:
        if len(out) >= n: break
        b = bytes(txts[i]); e9 = b.find(b'. ')
        if e9 > 0: b = b[:e9 + 1]                                              # one sentence
        if len(b) < 12 or any(A in b for A in excl): continue
        sp = _wspans(b, len(b), mode, win)
        if len(sp) < 2 or sp[0][0] != 0: continue
        xB, tB = sp[-1]
        if xB <= sp[0][1] + 2 or tB - xB < 1: continue
        q = b[:xB].strip(); a = b[xB:tB + 1]
        sh9 = float(getattr(cfg, 'inf_epi_pointer_shift', 0.0)); u9 = rs.random()   # kra170 SHIFTED WORDINGS (inf_epi_pointer_shift = the share shifted, split
        if sh9 > 0 and u9 < sh9:                                               #   in three): the first unit dropped / another stored sentence before / the
            k9 = int(3 * u9 / sh9)                                             #   last unit dropped (the answer then does NOT follow the question's end -
            if k9 == 0 and b' ' in q: q = q[q.find(b' ') + 1:]                 #   as in a reworded question); label-free, like the questions themselves
            elif k9 == 1: q = bytes(txts[rs.randrange(len(txts))])[:80].strip() + b' ' + q
            elif k9 == 2 and b' ' in q.rstrip(): q = q[:q.rstrip().rfind(b' ')].strip()
        room = L0 - len(q) - len(a) - 6
        if room < 8 or len(q) < 4: continue
        c = b[-room:]; p = c.find(a)
        if p > 0: out.append((c, q, p))
    return out


def _ptr_train(model, cfg, items, cap, steps, seed):
    """the pointer's training loop (trunk frozen): warm start from _EPI['ptr'] when present; returns (P, warm, last loss, accuracy)"""
    dev = model.embed.weight.device
    Fz = _ptr_feats(model, [(it[0], it[1]) for it in items], cap); d = Fz[0][0].shape[0]
    NG = {}; nl9 = [(i, nc, it[1]) for i, it in enumerate(items) if len(it) > 3 and it[3] for nc in it[3]]   # kra165e: negatives (other recalled sentences)
    if nl9:
        Fn = _ptr_feats(model, [(nc, q) for i, nc, q in nl9], cap)
        for (i, nc, q), f in zip(nl9, Fn): NG.setdefault(i, []).append((f[0], f[1], nc, q))   # kra170: + the negative's context and question
    P = _EPI.get('ptr'); warm = P is not None and P['Wq'].in_features == d
    if not warm:
        g = torch.Generator().manual_seed(int(cfg.seed) + 4243); P = {'Wq': torch.nn.Linear(d, 64).to(dev), 'Wk': torch.nn.Linear(d, 64).to(dev), 'fits': 0}
        with torch.no_grad():
            for W_ in (P['Wq'], P['Wk']): W_.weight.copy_(torch.randn(W_.weight.shape, generator=g).to(dev) * d ** -0.5)
    AL9 = None
    if int(getattr(cfg, 'inf_epi_ptr_align', 0)):                             # kra168 QUESTION ALIGNMENT: two learned weights (match length, repeats the question)
        nf9 = 4 if _EPI.get('al_subj') else 2
        if P.get('al') is None or P['al'].shape[0] != nf9: P['al'] = torch.tensor([1.0, -0.5, 0.5, 0.5][:nf9], device=dev, requires_grad=True)   # prior: a match helps, repeating the question hurts, after the subject helps
        else: P['al'] = P['al'].detach().to(dev).requires_grad_(True)
        AL9 = [_align_feats(it[0], it[1], fk.shape[0]) for (fq, fk), it in zip(Fz, items)]
        if int(getattr(cfg, 'inf_epi_ptr_temp', 0)):                         # kra170 LEARNED TEMPERATURE of the z-scored trunk term (log scale, starts at 1)
            P['lt'] = (P['lt'].detach().to(dev) if P.get('lt') is not None else torch.zeros((), device=dev)).requires_grad_(True)
    pg9 = [{'params': list(P['Wq'].parameters()) + list(P['Wk'].parameters()), 'lr': 3e-3}] + ([{'params': [P['al']] + ([P['lt']] if P.get('lt') is not None else []), 'lr': 0.05}] if AL9 is not None else [])
    opt = torch.optim.Adam(pg9); g2 = torch.Generator().manual_seed(seed); lt = float('nan')
    bat9 = int(getattr(cfg, 'inf_epi_pointer_batched', 0)) and not NG       # kra165h BATCHED POINTER TRAINING: one padded pass per step (same items,
    if bat9:                                                                   #   same loss up to the order of float sums); negatives keep the loop
        from torch.nn.utils.rnn import pad_sequence
        FQ9 = torch.stack([fq for fq, fk in Fz]).float(); LK9 = torch.tensor([fk.shape[0] for fq, fk in Fz]); PP9 = torch.tensor([it[2] for it in items])
        NS9 = None
        if _EPI.get('nstart'):
            NS9 = []
            for (fq, fk), it in zip(Fz, items):
                m9 = _ns_mask(it[0], fk.shape[0], it[2]); m9 = m9 if m9 is not None else torch.ones(fk.shape[0], dtype=torch.bool)
                if int(getattr(cfg, 'inf_epi_ptr_align', 0)): m9 = m9 | (_align_feats(it[0], it[1], fk.shape[0])[0] >= AL_MIN)   # kra168
                if _EPI.get('wide'): m9 = m9 | _wide_mask(it[0], it[1], fk.shape[0])   # kra168c
                NS9.append(m9)
        with torch.enable_grad():
            for st in range(steps):
                bi = torch.randint(0, len(items), (min(32, len(items)),), generator=g2)
                ok9 = PP9[bi] < LK9[bi]; bi = bi[ok9]
                if not len(bi): continue
                K9 = pad_sequence([Fz[int(i)][1] for i in bi], batch_first=True).float(); L9 = LK9[bi].to(dev)
                lg = torch.einsum('bld,bd->bl', P['Wk'](K9), P['Wq'](FQ9[bi].to(dev))) / 8.0
                V9 = torch.arange(K9.shape[1], device=dev)[None, :] < L9[:, None]
                if NS9 is not None:                                            # kra165n: name starts (+ the answer's start) only
                    MS9 = pad_sequence([NS9[int(i)] for i in bi], batch_first=True, padding_value=False).to(dev)
                    if MS9.shape[1] < lg.shape[1]: MS9 = F.pad(MS9, (0, lg.shape[1] - MS9.shape[1]), value=False)
                    V9 = V9 & MS9[:, :lg.shape[1]]
                if AL9 is not None:                                            # kra168: standardised pointer score + the alignment term
                    A9 = pad_sequence([AL9[int(i)].t() for i in bi], batch_first=True).to(dev)
                    lg = _zs(lg, V9) * _ptemp(P) + (A9[:, :lg.shape[1]] * P['al'][None, None, :]).sum(-1)
                lg = lg.masked_fill(~V9, float('-inf'))
                loss = F.cross_entropy(lg, PP9[bi].to(dev)); opt.zero_grad(); loss.backward(); opt.step(); lt = float(loss)
    with torch.enable_grad():
        for st in (range(0) if bat9 else range(steps)):
            bi = torch.randint(0, len(items), (min(32, len(items)),), generator=g2).tolist(); loss = 0.0; n9 = 0
            for i in bi:
                fq, fk = Fz[i]; p = items[i][2]
                if p >= fk.shape[0]: continue
                lg = P['Wk'](fk) @ P['Wq'](fq)
                m9 = _ns_mask(items[i][0], lg.shape[0], p)
                if m9 is not None and AL9 is not None: m9 = m9 | (AL9[i][0] >= AL_MIN)   # kra168
                if AL9 is not None: lg = 8.0 * (_zs(lg, m9) * _ptemp(P) + (P['al'][:, None] * AL9[i].to(dev)).sum(0))   # kra168 (scaled back by the / 8 below)
                if m9 is not None: lg = lg.masked_fill(~m9.to(lg.device), float('-inf'))
                if i in NG: lg = torch.cat([lg] + [(8.0 * _ptr_sc(P, fqn, fkn, ncn, qn) if AL9 is not None else P['Wk'](fkn) @ P['Wq'](fqn)) for fqn, fkn, ncn, qn in NG[i]])   # one softmax over every recalled sentence (kra170: negatives on the SAME scale - z-scored + alignment - as the positive)
                loss = loss + F.cross_entropy((lg / 8.0)[None], torch.tensor([p], device=dev)); n9 += 1
            if n9: loss = loss / n9; opt.zero_grad(); loss.backward(); opt.step(); lt = float(loss)
    with torch.no_grad():
        acc = np.mean([int(torch.cat([_ptr_sc(P, fq, fk, it[0], it[1])] + [_ptr_sc(P, a_, b_, cn_, qn_) for a_, b_, cn_, qn_ in NG.get(i, [])]).argmax()) == it[2]
                       for i, ((fq, fk), it) in enumerate(zip(Fz, items))])
    if P.get('al') is not None: P['al'] = P['al'].detach()
    if P.get('lt') is not None: P['lt'] = P['lt'].detach()
    if int(getattr(cfg, 'inf_epi_ptr_end', 0)):                               # kra170 END POINTER: trained on the items whose true answer end is known
        try: P['end_stat'] = _end_train(P, cfg, items, Fz, dev, d, seed, steps)
        except Exception as e9: P['end_stat'] = f"end pointer failed: {type(e9).__name__}: {e9}"[:160]
    return P, warm, lt, acc


def _trunk_ends_ro(model, P, ti, Fz, gold, typ, win):
    """kra172 TRUNK ENDS (inf_epi_trunk_ends, readout; answers unchanged): on the TRUE source, at the pointer's start, the candidate ends are the
    rule end and the two nearest boundaries either side; each is scored by the TRUNK reading 'sentence question answer.' - FULL = log P(answer
    bytes) + log P('.' after them), END MARK = log P('.') alone - no new weights (the trunk's own sense of where a name or date ends)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    rows = []; rule = []
    for k, ((c, q), (fq, fk)) in enumerate(zip(ti, Fz)):
        with torch.no_grad(): s0 = int(_ptr_sc(P, fq, fk, c, q).argmax())
        E, Fe = _end_cands(c, s0, win); c = bytes(c); q = bytes(q)
        if not E: rule.append(None); continue
        ri = [i for i in range(len(E)) if float(Fe[i, 5]) == 1.0]; r0 = ri[0] if ri else 0; rule.append(c[s0:E[r0]].strip() or None)
        for i in range(max(0, r0 - 2), min(len(E), r0 + 3)):
            a = c[s0:E[i]].strip()
            if a: pre = c + b' ' + q; rows.append((k, a, pre + a + b'.', len(pre)))
    full = {}; endm = {}
    for j in range(0, len(rows), _ebs(model)):
        bt = rows[j:j + _ebs(model)]; X, _ = _ws_batch(model, [t for _, _, t, _ in bt])
        with torch.no_grad(): lp = torch.log_softmax(_ws_run(model, X, 0).float(), -1)
        for r9, (k, a, t, p0) in enumerate(bt):
            n = len(a)
            if p0 < 1 or p0 + n >= X.shape[1] or p0 + n - 1 >= lp.shape[1]: continue
            ab = lp[r9, p0 - 1:p0 - 1 + n].gather(1, X[r9, p0:p0 + n][:, None].to(lp.device)).sum(); em9 = lp[r9, p0 + n - 1, int(X[r9, p0 + n])]
            for D9, v9 in ((full, float(ab + em9)), (endm, float(em9))):
                if k not in D9 or v9 > D9[k][0]: D9[k] = (v9, a)
    out = []
    for nm, D9 in (('rule ends', None), ('TRUNK ENDS (answer + end mark)', full), ('TRUNK END MARK only', endm)):
        an = list(rule) if D9 is None else [D9[k][1] if k in D9 else rule[k] for k in range(len(rule))]
        _, e9, f9 = _sq_scores(an, gold[:len(an)]); bt9 = {}
        for t9, x9 in zip(typ, f9): bt9.setdefault(t9, []).append(x9)
        out.append(f"{nm}: EM {np.mean(e9):.2f} F1 {np.mean(f9):.2f} (" + ', '.join(f"{t9} {np.mean(v):.2f}" for t9, v in sorted(bt9.items()) if t9 in ('TIME', 'PER', 'LOC', 'ORG', 'MISC')) + ")")
    return f"TRUNK ENDS (kra172, TRUE source at the pointer's start, {len(rows)} candidates): " + ' ; '.join(out)


def _tend_pick(model, picks, win):
    """kra173 TRUNK END PICK (inf_epi_trunk_end_pick, MODEL CHANGE in the answer path): for each chosen (context, question, start) the candidate ends
    are the rule end and the two nearest boundaries either side (as the kra172 readout); the answer ends where the TRUNK puts its end mark -
    log P('.' after the answer) reading 'sentence question answer.' (kra172c GPU visit 1, TRUE source: F1 0.81 vs 0.77 rule ends). {i: answer}"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    rows = []
    for i, c, q, s0 in picks:
        E, Fe = _end_cands(c, s0, win); c = bytes(c); q = bytes(q)
        if not E: continue
        ri = [j for j in range(len(E)) if float(Fe[j, 5]) == 1.0]; r0 = ri[0] if ri else 0
        for j in range(max(0, r0 - 2), min(len(E), r0 + 3)):
            a = c[s0:E[j]].strip()
            if a: pre = c + b' ' + q; rows.append((i, a, pre + a + b'.', len(pre)))
    best = {}
    for j in range(0, len(rows), _ebs(model)):
        bt = rows[j:j + _ebs(model)]; X, _ = _ws_batch(model, [t for _, _, t, _ in bt])
        with torch.no_grad(): lp = torch.log_softmax(_ws_run(model, X, 0).float(), -1)
        from platypus.inference.closed_form import _vec_on as _vo9, _vals as _vl9
        okr9 = lambda p0, n: not (p0 < 1 or p0 + n >= X.shape[1] or p0 + n - 1 >= lp.shape[1])
        vv9 = _vl9([lp[r9, p0 + len(a) - 1, X[r9, p0 + len(a)]] if okr9(p0, len(a)) else None for r9, (i, a, t, p0) in enumerate(bt)]) if _vo9(model) else None   # kra178
        for r9, (i, a, t, p0) in enumerate(bt):
            n = len(a)
            if p0 < 1 or p0 + n >= X.shape[1] or p0 + n - 1 >= lp.shape[1]: continue
            v9 = float(vv9[r9]) if vv9 is not None else float(lp[r9, p0 + n - 1, int(X[r9, p0 + n])])
            if i not in best or v9 > best[i][0]: best[i] = (v9, a)
    return {i: v[1] for i, v in best.items()}


def _softgate_readout(model, cfg, query, txts, Si, cap, win, te, Rte, nrq, Rnr, la, Rla, vis):
    """kra171 SOFT FAMILIARITY GATE (inf_epi_softgate, readout): today an unknown, surprising span in the question makes the memory abstain BEFORE
    recall (a hard gate). Here the same questions are recalled with no gate, the gate's evidence kept (the most surprising unknown span, su),
    and the answer kept only when the joint confidence x g(su) >= t, g = sigmoid((unk_t - su) / s): one decision at the end. Compared with
    the hard gate (+ the same confidence threshold): held-back facts answered and right; NEVER-READ subjects and LOOK-ALIKES answered (false)."""
    sets = [('held back', [q for q, a in te], [a for q, a in te], Rte), ('never-read', list(nrq), None, Rnr), ('look-alikes', list(la), None, Rla)]
    res = {}
    for nm, qs, ans, Rh in sets:
        if not qs: continue
        ah = _ptr_answer(model, cfg, qs, Rh, txts, Si, cap, win); ch = list(_EPI.get('conf') or [None] * len(qs))
        _EPI['gate_su'] = {}
        try:
            with torch.no_grad(): Rn = query(qs)
            GS = dict(_EPI['gate_su'])
        finally: _EPI['gate_su'] = None
        an = _ptr_answer(model, cfg, qs, Rn, txts, Si, cap, win); cn = list(_EPI.get('conf') or [None] * len(qs))
        ok = [(_sq_norm(x) == _sq_norm(bytes(a[:-1]).strip())) if (x is not None and a) else False for x, a in zip(an, ans)] if ans else None
        okh = [(_sq_norm(x) == _sq_norm(bytes(a[:-1]).strip())) if (x is not None and a) else False for x, a in zip(ah, ans)] if ans else None
        su = [GS.get(bytes(q), 0.0) for q in qs]
        res[nm] = (ah, ch, okh, an, cn, ok, su)
    ut = float(_EPI.get('unk_t', 1.0)); sc = float(getattr(cfg, 'inf_epi_softgate_s', 0.5)); out = []
    g = lambda s_: 1.0 / (1.0 + math.exp(-(ut - s_) / sc))
    for t in (0.0, 0.3, 0.5, 0.7):
        parts = []
        for mode in ('HARD gate', 'NO gate', 'SOFT gate'):
            cell = []
            for nm, (ah, ch, okh, an, cn, ok, su) in res.items():
                if mode == 'HARD gate': keep = [x is not None and (c if c is not None else 1.0) >= t for x, c in zip(ah, ch)]; okk = okh
                elif mode == 'NO gate': keep = [x is not None and (c if c is not None else 1.0) >= t for x, c in zip(an, cn)]; okk = ok
                else: keep = [x is not None and (c if c is not None else 1.0) * g(s_) >= t for x, c, s_ in zip(an, cn, su)]; okk = ok
                if okk is not None: cell.append(f"{nm} answered {np.mean(keep):.2f}, right {np.mean([k and o for k, o in zip(keep, okk)]):.2f}")
                else: cell.append(f"{nm} answered {np.mean(keep):.2f}")
            parts.append(f"{mode}: " + ", ".join(cell))
        out.append(f"t {t}: " + " | ".join(parts))
    n9 = {nm: len(v[0]) for nm, v in res.items()}
    return (f"  [SOFT FAMILIARITY GATE | visit {vis + 1}] (kra171 readout; answers unchanged) the gate's evidence = the most surprising UNKNOWN span (abstain today at >= {ut:.2f}); "
            f"soft: keep when confidence x sigmoid(({ut:.2f} - su) / {sc:g}) >= t; n {n9} || " + " || ".join(out))


def _recall_fit(cfg, tr, txts, query):
    """kra170 FITTED RECALL WEIGHTS (inf_epi_recall_fit): the hybrid recall's score = key logit + rw x relation match + lx x BM25 (all / tau) had hand-
    set weights (1, 1). On TAUGHT facts (the answer is known: does a candidate sentence hold it? - the memory's own check, no gold labels), a grid
    search picks (rw, lx) by the share whose top sentence holds the answer (ties keep the current weights), then the mixture temperature T by the
    log-likelihood of the sentences holding it. Used by the next queries (readouts, wake). Returns a stats string."""
    n9 = min(len(tr), int(getattr(cfg, 'inf_epi_recall_fit_n', 800))); _EPI['rcol'] = {}
    try:
        with torch.no_grad(): query([q for q, a in tr[:n9]])
        C9 = dict(_EPI['rcol'])
    finally: _EPI['rcol'] = None
    rows = []
    for q, a in tr[:n9]:
        x = C9.get(q); a9 = bytes(a[:-1]).strip() if a else b''
        if x is None or len(a9) < 2: continue
        kl, rl, lx, sid = x; y = torch.tensor([float(a9 in bytes(txts[k])) for k in sid])
        if y.sum() > 0: rows.append((kl, rl, lx if lx is not None else torch.zeros_like(kl), y, sid))
    if len(rows) < 20: return f"recall fit: too few taught facts with a holding candidate ({len(rows)})"
    cur = _EPI.get('rfit') or {'rw': float(getattr(cfg, 'inf_epi_recall_rel', 0.0)), 'lx': float(getattr(cfg, 'inf_epi_recall_lex', 0.0)), 't': float(getattr(cfg, 'inf_epi_ptr_mix_t', 1.0))}
    def top1(rw, lx): return float(np.mean([float(y[int((kl + rw * rl + lx * l9).argmax())]) for kl, rl, l9, y, sid in rows]))
    base = top1(cur['rw'], cur['lx']); best = (base, cur['rw'], cur['lx'])
    for rw in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        for lx in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            v = top1(rw, lx)
            if v > best[0] + 1e-9: best = (v, rw, lx)
    rw, lx = best[1], best[2]; bt = (-1e18, cur['t'])
    for t in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):                     # T: log P(a sentence holding the answer) over the DISTINCT sentences
        ll = []
        for kl, rl, l9, y, sid in rows:
            sc = kl + rw * rl + lx * l9; bs = {}
            for k, v in enumerate(sc.tolist()):
                if sid[k] not in bs or v > bs[sid[k]][0]: bs[sid[k]] = (v, float(y[k]))
            v9 = torch.tensor([v for v, h in bs.values()]) / t; h9 = torch.tensor([h for v, h in bs.values()]) > 0
            lp = torch.log_softmax(v9, 0); ll.append(float(torch.logsumexp(lp[h9], 0)))
        if np.mean(ll) > bt[0]: bt = (float(np.mean(ll)), t)
    _EPI['rfit'] = {'rw': rw, 'lx': lx, 't': bt[1]}; _EPI['mix_t'] = bt[1]
    return (f"RECALL FIT on {len(rows)} taught facts: top sentence holds the answer {base:.2f} at (relation {cur['rw']:g}, BM25 {cur['lx']:g}) -> {best[0]:.2f} at "
            f"(relation {rw:g}, BM25 {lx:g}); mixture temperature {bt[1]:g} (log-lik {bt[0]:.2f})")


def _end_train(P, cfg, items, Fz, dev, d, seed, steps):
    """kra170 END POINTER (inf_epi_ptr_end): given the TRUE start, a softmax over the candidate ends (_end_cands): bilinear on the trunk states (the
    state at the last answer byte against the start's state + the question's state) + learned weights on the boundary features, the rule end's
    feature starting at a prior of 3 (so it begins as the rule and learns where the rule cuts short). Trained on items with their gold answer
    end (taught facts); kept across sleeps (warm start). Returns a stats string."""
    win = int(getattr(cfg, 'inf_epi_win', 6)); EI = []
    for i, it in enumerate(items):
        if len(it) > 4 and it[4] is not None and it[4] > it[2]:
            E, Fe = _end_cands(it[0], it[2], win)
            if it[4] in E: EI.append((i, it[2], E, Fe, E.index(it[4]), int(Fe[E.index(it[4]), 5]) == 1))
    if len(EI) < 16: return f"end pointer: too few items with a known end ({len(EI)})"
    EP = P.get('end')
    if EP is None or EP['Wa'].in_features != d:
        g = torch.Generator().manual_seed(seed + 8181); EP = {k: torch.nn.Linear(d, 64).to(dev) for k in ('Wa', 'Wb', 'Wc')}
        with torch.no_grad():
            for k in ('Wa', 'Wb', 'Wc'): EP[k].weight.copy_(torch.randn(EP[k].weight.shape, generator=g).to(dev) * 0.1 * d ** -0.5)
        EP['w'] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0], device=dev)
    EP['w'] = EP['w'].detach().to(dev).requires_grad_(True)
    opt = torch.optim.Adam([{'params': [p_ for k in ('Wa', 'Wb', 'Wc') for p_ in EP[k].parameters()], 'lr': 3e-3}, {'params': [EP['w']], 'lr': 0.05}])
    g2 = torch.Generator().manual_seed(seed + 8183); lt = float('nan')
    def lg_of(i, s, E, Fe):
        fq, fk = Fz[i]; ix = torch.tensor([min(e - 1, fk.shape[0] - 1) for e in E], device=dev); s9 = min(s, fk.shape[0] - 1)
        u = EP['Wb'](fk[s9].float()) + EP['Wc'](fq.float()); return (EP['Wa'](fk[ix].float()) @ u) / 8.0 + Fe.to(dev) @ EP['w']
    with torch.enable_grad():
        for st in range(min(int(steps), 1500)):
            bi = torch.randint(0, len(EI), (min(32, len(EI)),), generator=g2).tolist()
            loss = sum(F.cross_entropy(lg_of(i, s, E, Fe)[None], torch.tensor([y], device=dev)) for i, s, E, Fe, y, ru in (EI[b] for b in bi)) / len(bi)
            opt.zero_grad(); loss.backward(); opt.step(); lt = float(loss)
    EP['w'] = EP['w'].detach(); P['end'] = EP
    with torch.no_grad():
        ok = [int(lg_of(i, s, E, Fe).argmax()) == y for i, s, E, Fe, y, ru in EI]; rok = [ru for i, s, E, Fe, y, ru in EI]
    return (f"END POINTER on {len(EI)} items with a known end: loss {lt:.2f}, end right {np.mean(ok):.2f} (the rule end {np.mean(rok):.2f}); "
            f"weights space {float(EP['w'][0]):.2f}, punct {float(EP['w'][1]):.2f}, bracket {float(EP['w'][2]):.2f}, next capital {float(EP['w'][3]):.2f}, length {float(EP['w'][4]):.2f}, RULE END {float(EP['w'][5]):.2f}")


def _ptr_fit(model, cfg, tr, Rtr, txts, Si, cap, vis, excl=None, query=None):
    """kra163i THE POINTER AS THE MEMORY'S ANSWER PATH (inf_epi_pointer): attention from the question's last state over the byte states of the
    memory's recalled sentence picks where the answer starts. Kept across sleeps (_EPI['ptr'], warm start) and retrained each sleep on TAUGHT
    facts whose recalled sentence holds the answer (check before strengthening: a recall without the answer teaches nothing). Trunk frozen."""
    L0 = int(getattr(cfg, 'seq_len', 256)); dev = model.embed.weight.device; items = []
    rf9 = _recall_fit(cfg, tr, txts, query) if (query is not None and int(getattr(cfg, 'inf_epi_recall_fit', 0))) else ''
    for (q, a), r in zip(tr, Rtr):
        if r[0] is None or r[4] < 0: continue
        room = L0 - len(q) - len(a) - 6
        if room < 8: continue
        c = _ctx_of(r, txts, Si, a[:-1].strip())[-room:]; p = c.find(a[:-1].strip())
        if p >= 0: items.append((c, q, p, _negs_of(r, txts, Si, a[:-1].strip(), room) if int(getattr(cfg, 'inf_epi_pointer_negs', 0)) else [], p + len(a[:-1].strip())))   # kra170: + the gold end
    items = items[:int(getattr(cfg, 'inf_epi_pointer_n', 800))]
    if len(items) < 16: return f"too few taught facts whose recall holds the answer ({len(items)})"
    nsw = 0; ntau = len(items); nself = 0; win8 = int(getattr(cfg, 'inf_epi_win', 6))
    if float(getattr(cfg, 'inf_epi_pointer_self', 0.0)) > 0:               # kra165c: + self-made questions from the memory's own sentences
        si8 = _self_items(cfg, txts, win8, excl or set(), int(ntau * float(getattr(cfg, 'inf_epi_pointer_self', 0.0))), int(cfg.seed) + 6161 + vis, str(getattr(cfg, 'inf_epi_persist_mode', 'names')))
        nrec8 = 0
        if query is not None and int(getattr(cfg, 'inf_epi_pointer_self_recall', 0)) and si8:   # kra165d: the self-made question read through the
            L8 = int(getattr(cfg, 'seq_len', 256))                             #   MEMORY'S OWN RECALL (top k sentences, as at test time) - the pointer
            with torch.no_grad(): R8 = query([it[1] for it in si8])          #   learns to pick the right sentence among the recalled ones
            for k8, ((c, q, p), r) in enumerate(zip(si8, R8)):
                if r[0] is None or r[4] < 0: continue
                a8 = c[p:]; e8 = 0
                while e8 < len(a8) and a8[e8:e8 + 1] not in (b'.', b',', b';'): e8 += 1
                a8 = a8[:e8].strip(); room = L8 - len(q) - len(a8) - 6
                if len(a8) < 2 or room < 8: continue
                c2 = _ctx_of(r, txts, Si, a8)[-room:]; p2 = c2.rfind(a8)
                if p2 >= 0: si8[k8] = (c2, q, p2) + ((_negs_of(r, txts, Si, a8, room),) if int(getattr(cfg, 'inf_epi_pointer_negs', 0)) else ()); nrec8 += 1
        nself = len(si8); items = items + si8
    if float(getattr(cfg, 'inf_epi_pointer_swap', 0.0)) > 0:               # kra165b: + name-swapped copies (the answer only in the context)
        import random as _r; rsw = _r.Random(int(cfg.seed) + 5151 + vis); win9 = int(getattr(cfg, 'inf_epi_win', 6))
        sw = _swap_items(items, win9, rsw); rsw.shuffle(sw); sw = sw[:int(len(items) * float(getattr(cfg, 'inf_epi_pointer_swap', 0.0)))]; nsw = len(sw); items = items + sw
    st8 = int(getattr(cfg, 'inf_epi_pointer_steps', 400))
    if int(getattr(cfg, 'inf_epi_pointer_steps_scale', 0)): st8 = max(st8, int(round(st8 * len(items) / 800.0)))   # kra165d: steps in proportion to the items
    P, warm, lt, acc = _ptr_train(model, cfg, items, cap, st8, int(cfg.seed) + 77 + vis)   # full steps when warm too
    P['fits'] = int(P.get('fits', 0)) + 1; _EPI['ptr'] = P; _EPI['rfit_stat'] = rf9
    if rf9 or P.get('end_stat') or P.get('lt') is not None:
        print(f"  [POINTER FIT, kra170 | visit {vis + 1}] {rf9 or 'recall fit off'} || {P.get('end_stat') or 'end pointer off'} || "
              f"{'LEARNED TEMPERATURE ' + format(float(torch.exp(P['lt'])), '.2f') if P.get('lt') is not None else 'temperature off'}; shifted self-made questions {float(getattr(cfg, 'inf_epi_pointer_shift', 0.0)):g}", flush=True)
    if int(getattr(cfg, 'inf_epi_pointer_wake', 0)): _EPI['ptr_items'] = list(items); _EPI['ptr_wake'] = [0, float('nan')]   # kra165c: kept for the wake refresh
    return f"pointer fitted ({'warm start, fit ' + str(P['fits']) if warm else 'new'}) on {ntau} taught facts whose recall holds the answer" + (f" + {nself} SELF-MADE questions from stored sentences" + (f" ({nrec8} read through the memory's recall)" if int(getattr(cfg, 'inf_epi_pointer_self_recall', 0)) else '') if nself else '') + (f" | {st8} steps" if int(getattr(cfg, 'inf_epi_pointer_steps_scale', 0)) else '') + (f" + {nsw} name-swapped copies (the answer only in the context)" if nsw else '') + (f" | {sum(len(it[3]) for it in items if len(it) > 3)} other recalled sentences as negatives" if int(getattr(cfg, 'inf_epi_pointer_negs', 0)) else '') + f": loss {lt:.2f}, answer start found {acc:.2f}"


def _ptr_answer(model, cfg, qs, R, txts, Si, cap, win):
    """answers by the pointer over the memory's recalled sentence (None where the memory abstains or there is no pointer)"""
    P = _EPI.get('ptr'); L0 = int(getattr(cfg, 'seq_len', 256)); items, idx = [], []; wts = []
    if P is None: return [None] * len(qs)
    for i, (q, r) in enumerate(zip(qs, R)):
        if r[0] is None or r[4] < 0: continue
        room = L0 - len(q) - 40
        if room < 8: continue
        S9 = _sents_of(r, txts, Si); W9 = _sents_w(r, len(S9))
        for c9, w9 in zip(S9, W9): items.append((c9[-room:], q)); idx.append(i); wts.append(w9)
    ans = [None] * len(qs); best = {}; jt = {}; _EPI['conf'] = [None] * len(qs); _EPI['topk'] = [None] * len(qs)   # kra171: the top answers with probabilities
    joint = bool(_EPI.get('joint')) and not _EPI.get('joint_off'); kj = int(_EPI.get('joint_k', 8)); src9 = {}
    te9 = bool(_EPI.get('tend')) and not _EPI.get('tend_off')                  # kra173 TRUNK END PICK: the chosen start's end re-picked by the trunk's end mark
    def tend9(ans):
        if not te9: return ans
        try:
            tp9 = _tend_pick(model, [(i, c, qs[i], p9) for i, (c, p9) in src9.items() if ans[i] is not None], win)
            return [tp9.get(i, a) if a is not None else a for i, a in enumerate(ans)]
        except Exception: return ans
    if items:
        Fz = _ptr_feats(model, items, cap)
        with torch.no_grad():
            for (c, q), (fq, fk), i, w9 in zip(items, Fz, idx, wts):           # kra165d: separate reading - the most confident sentence wins
                sc = _ptr_sc(P, fk=fk, fq=fq, c=c, q=q); m9 = float(sc.max())
                if i not in best or m9 > best[i][0]: best[i] = (m9, c, int(sc.argmax()), fq, fk)
                if joint:
                    v9 = (sc if (P.get('al') is not None and not _EPI.get('al_off')) else sc / 8.0).float().cpu()
                    if _EPI.get('mix') and not _EPI.get('mix_off') and torch.isfinite(v9).any():   # kra170 MIXTURE: log P(position | sentence) + log P(sentence | question)
                        f9 = torch.isfinite(v9); v9 = v9.clone(); v9[f9] = torch.log_softmax(v9[f9], 0) + w9
                    jt.setdefault(i, []).append((c, v9, fq, fk))
        if joint:                                                              # kra168 JOINT ANSWER SCORING (inf_epi_ptr_joint): one softmax over every
            for i, L9 in jt.items():                                           #   position of every recalled sentence; the top positions' answers, the
                al9 = torch.cat([v for c, v, _f1, _f2 in L9]); Z9 = torch.logsumexp(al9[torch.isfinite(al9)], 0) if torch.isfinite(al9).any() else None   #   same string
                if Z9 is None: continue                                        #   summed; the answer is the most probable STRING, its probability kept
                cand = []
                for c, v, fq9, fk9 in L9:
                    for p9 in torch.topk(v, min(kj, len(v))).indices.tolist():
                        if math.isfinite(float(v[p9])): cand.append((float(torch.exp(v[p9] - Z9)), c, p9, fq9, fk9))
                cand.sort(key=lambda x: -x[0]); agg = {}; rep = {}; rsc = {}
                for pr, c, p9, fq9, fk9 in cand[:kj]:
                    for a9, pe9 in _end_pick(P, c, p9, fq9, fk9, win, k=2):    # kra170: (start, end) pairs - the end pointer's top 2 ends, probabilities multiplied
                        if a9 is None: continue
                        k9 = _sq_norm(a9); agg[k9] = agg.get(k9, 0.0) + pr * pe9; rep.setdefault(k9, a9); rsc.setdefault(k9, (c, p9))
                if agg:
                    kb = max(agg, key=agg.get); ans[i] = rep[kb]; _EPI['conf'][i] = agg[kb]; src9[i] = rsc[kb]
                    _EPI['topk'][i] = [(rep[k9], v9) for k9, v9 in sorted(agg.items(), key=lambda x: -x[1])[:5]]
            for i, (m9, c, p9, fq9, fk9) in best.items():
                if ans[i] is None: ans[i] = _end_pick(P, c, p9, fq9, fk9, win)[0][0]; src9[i] = (c, p9)
            return tend9(ans)
        for i, (m9, c, p9, fq9, fk9) in best.items(): ans[i] = _end_pick(P, c, p9, fq9, fk9, win)[0][0]; src9[i] = (c, p9)
    return tend9(ans)


def _rt_items(cfg, model, win, n, seed):
    """kra165e REAL-TEXT CLOZE ITEMS (inf_epi_rt_cloze): sentences of the real-text benchmark documents (Re-DocRED Wikipedia paragraphs) that
    were READ ONCE (the half never replayed), of the domains visited so far; the question runs from the sentence's first name span (byte
    reader) up to its last one, the answer is that last name span. Same wording as read (stage 1). Evaluation only: the [.!?] split here
    picks test sentences, nothing the model learns from."""
    import re as _re, random as _r
    from platypus.inference.probes import _bench
    from platypus.inference.distill import _rtx_rep
    G = _bench(cfg); seen = sorted(int(k) for k in (model.__dict__.get('_t2s') or {}).keys()); out = []
    for d in seen:
        for di, doc in enumerate(G['docs'].get(str(d), [])):
            if _rtx_rep(d, di): continue
            for s in _re.split(rb'(?<=[.!?])\s+', doc.encode('utf-8')):
                if len(s) < 20 or len(s) > 300: continue
                sp = _wspans(s, len(s), 'names', win)
                if len(sp) < 2: continue
                xa, ta = sp[0]; xb, tb = sp[-1]
                if xb <= ta + 2: continue
                q = s[xa:xb].strip(); a = s[xb:tb + 1].strip()
                if len(q) < 8 or len(a) < 3 or a in q: continue
                out.append((q + b' ', a, s, d, ta + 1 - xa))
    _r.Random(seed).shuffle(out); return out[:n]


def _rt2_items(cfg, model, n, seed):
    """kra165i REAL-TEXT CLOZE, STAGE 2 ITEMS (inf_epi_rt2): the same held-back sentences (benchmark documents READ ONCE, never replayed, of
    the domains visited so far), but the question and the answer are the benchmark's GOLD ENTITY MENTIONS, not the byte reader's spans: the
    question runs from the sentence's first gold NAME mention (a date is never the subject) up to the answer mention, and the answer is a gold mention of ANY type (person,
    organisation, place, date, other), preferring one whose pair with the subject is a gold relation. Evaluation only: the gold labels pick
    and score test sentences, nothing the model learns from (the model still finds its own spans)."""
    import re as _re, random as _r
    from platypus.inference.probes import _bench
    from platypus.inference.distill import _rtx_rep
    G = _bench(cfg); seen = sorted(int(k) for k in (model.__dict__.get('_t2s') or {}).keys()); out = []
    EN, ET, RL = G['ent_name'], G['ent_type'], G['_rel']
    isw = lambda c: c in b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    for d in seen:
        docs = G['docs'].get(str(d), []); blob = '\n'.join(docs)
        nm = [(str(EN[k]).encode('utf-8'), int(k), 'TIME' if ET.get(k) == 'NUM' else str(ET.get(k, 'MISC'))) for k in EN if len(str(EN[k])) >= 3 and str(EN[k]) in blob]
        nm.sort(key=lambda x: -len(x[0]))
        for di, doc in enumerate(docs):
            if _rtx_rep(d, di): continue
            db = doc.encode('utf-8'); cand = [x for x in nm if x[0] in db]
            for s in _re.split(rb'(?<=[.!?])\s+', db):
                if len(s) < 20 or len(s) > 300: continue
                ms, used = [], bytearray(len(s))
                for b9, e9, t9 in cand:                                        # longest names first; whole-word, non-overlapping
                    st = 0
                    while True:
                        x = s.find(b9, st)
                        if x < 0: break
                        y = x + len(b9); st = x + 1
                        if (x > 0 and isw(s[x - 1])) or (y < len(s) and isw(s[y])) or any(used[x:y]): continue
                        used[x:y] = b'\x01' * (y - x); ms.append((x, y, e9, t9))
                if len(ms) < 2: continue
                ms.sort(); sj = [m for m in ms if m[3] != 'TIME']                 # the subject: the first gold mention that is a name (not a date)
                if not sj: continue
                xs, ys, es, _ = sj[0]
                later = [m for m in ms if m[0] >= ys + 2 and m[2] != es]
                if not later: continue
                rl = [m for m in later if (min(es, m[2]), max(es, m[2])) in RL]
                xa, ya, ea, ta = (rl[0] if rl else later[-1])
                q = s[xs:xa].strip(); a = s[xa:ya]
                if len(q) < 8 or a in q: continue
                out.append((q + b' ', a, s, d, ys - xs, ta, bool(rl), es, ea))   # kra165k: + the gold entity ids (subject, answer)
    _r.Random(seed).shuffle(out); return out[:n]


def _sq_norm(b):
    """SQuAD answer normalisation (evaluation only): lower case, punctuation and the articles a/an/the removed, spaces collapsed"""
    import re as _re, string as _st
    t = (b.decode('utf-8', 'replace') if isinstance(b, (bytes, bytearray)) else str(b)).lower()
    t = ''.join(c for c in t if c not in set(_st.punctuation) | {'\u2014', '\u2013'})
    return ' '.join(_re.sub(r'\b(a|an|the)\b', ' ', t).split())


def _sq_f1(p, g):
    """SQuAD token F1 between a predicted and a gold answer (evaluation only); 0 for no answer"""
    if p is None: return 0.0
    import collections as _co
    pt, gt = _sq_norm(p).split(), _sq_norm(g).split()
    if not pt or not gt: return float(pt == gt)
    c = sum((_co.Counter(pt) & _co.Counter(gt)).values())
    return 0.0 if c == 0 else 2 * c / (len(pt) + len(gt))


def _sq_scores(an, gold):
    """exact (as before), normalised exact match and token F1 per item"""
    ex = [x is not None and x.strip() == g for x, g in zip(an, gold)]
    em = [x is not None and _sq_norm(x) == _sq_norm(g) for x, g in zip(an, gold)]
    return ex, em, [_sq_f1(x, g) for x, g in zip(an, gold)]


def _rt2_readout(model, cfg, query, txts, Si, cap, win, its, vis):
    """kra165i REAL-TEXT CLOZE, STAGE 2 READOUT: the memory's own path on gold-entity cloze questions, scored three ways (exact, SQuAD
    normalised exact match, SQuAD token F1), by answer type and for gold-relation pairs"""
    if not its: return f"  [REAL-TEXT CLOZE, STAGE 2 | visit {vis + 1}] (kra165i) no items (no benchmark documents read yet)"
    L0 = int(getattr(cfg, 'seq_len', 256)); qs = [it[0] for it in its]; gold = [it[1] for it in its]
    with torch.no_grad(): R = query(qs)
    rd = [r[0] is not None and r[4] >= 0 for r in R]
    hold = [_hold_any(r, txts, Si, it[1]) if (r[0] is not None and r[4] >= 0) else False for it, r in zip(its, R)]
    an = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win); ex, em, f1 = _sq_scores(an, gold)
    P = _EPI.get('ptr'); tem = tf1 = float('nan')
    if P is not None:                                                          # the pointer given the TRUE source sentence (retrieval perfect)
        ti = [(it[2][-max(8, L0 - len(it[0]) - 40):], it[0]) for it in its]; Fz = _ptr_feats(model, ti, cap)
        with torch.no_grad(): at = [_end_pick(P, c, int(_ptr_sc(P, fq, fk, c, q).argmax()), fq, fk, win)[0][0] for (c, q), (fq, fk) in zip(ti, Fz)]
        _, e9, f9 = _sq_scores(at, gold); tem, tf1 = float(np.mean(e9)), float(np.mean(f9))
    alro = ''
    if P is not None and (P.get('al') is not None or _EPI.get('joint')):      # kra168 ATTRIBUTION (readout; answers unchanged): alignment and joint
        cf9 = list(_EPI.get('conf') or [])                                     #   scoring each off, same questions; calibration of the joint confidence
        sv8 = (_EPI.get('al_off'), _EPI.get('joint_off')); parts = []
        try:
            if P.get('al') is not None: parts.append(f"weights: match {float(P['al'][0]):.2f}, repeats the question {float(P['al'][1]):.2f}")
            with torch.no_grad(): pp7 = [int(_ptr_sc(P, fq, fk, c, q).argmax()) for (c, q), (fq, fk) in zip(ti, Fz)]
            parts.append(f"AS RUN: TRUE source start right {np.mean([bytes(c[p7:p7 + len(g7)]) == bytes(g7) for (c, q), p7, g7 in zip(ti, pp7, gold)]):.2f}")
            sv7 = (_EPI.get('lat_noend'), _EPI.get('al_subj'))
            cmb7 = [(True, False, False, False, 'alignment OFF'), (False, True, False, False, 'joint OFF (best sentence)'), (True, True, False, False, 'both OFF (kra166)')]
            if _EPI.get('lat') is not None: cmb7.append((False, False, True, False, 'END CHOOSER OFF (rule ends)'))
            if sv7[1]: cmb7.append((False, False, False, True, 'SUBJECT ANCHORING OFF'))
            cmb7 += [(False, False, False, False, 'TOP-1 RECALLED SENTENCE ONLY')] if _EPI.get('sep') else []
            cmb7 += [(False, False, False, False, 'WIDER STARTS OFF')] if _EPI.get('wide') else []
            cmb7 += [(False, False, False, False, 'MIXTURE OFF (sentences unweighted, kra168d)')] if (_EPI.get('mix') and _EPI.get('sep')) else []   # kra170
            cmb7 += [(False, False, False, False, 'BILINEAR OFF (alignment only)')] if P.get('al') is not None else []
            cmb7 += [(False, False, False, False, 'END POINTER OFF (rule ends)')] if P.get('end') is not None else []
            cmb7 += [(False, False, False, False, 'ANCHORING UNGATED (kra171c)')] if _EPI.get('subj_gate') else []
            cmb7 += [(False, False, False, False, 'TRUNK END PICK OFF (rule ends, kra172c)')] if _EPI.get('tend') else []
            for ao9, jo9, ne9, so9, nm9 in cmb7:
                _EPI['al_off'], _EPI['joint_off'] = ao9, jo9; _EPI['lat_noend'] = ne9 or sv7[0]; _EPI['al_subj'] = (not so9) and sv7[1]
                _EPI['top1_only'] = nm9 == 'TOP-1 RECALLED SENTENCE ONLY'; _EPI['wide_off'] = nm9 == 'WIDER STARTS OFF'
                _EPI['mix_off'] = nm9.startswith('MIXTURE OFF'); _EPI['bil_off'] = nm9.startswith('BILINEAR OFF'); _EPI['endp_off'] = nm9.startswith('END POINTER OFF'); _EPI['subj_gate_off'] = nm9.startswith('ANCHORING UNGATED'); _EPI['tend_off'] = nm9.startswith('TRUNK END PICK OFF')
                if so9 and P.get('al') is not None: P['_al4'] = P['al']; P['al'] = P['al'][:2]
                an8 = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win); _, e8, f8 = _sq_scores(an8, gold)
                with torch.no_grad(): pp8 = [int(_ptr_sc(P, fq, fk, c, q).argmax()) for (c, q), (fq, fk) in zip(ti, Fz)]
                with torch.no_grad(): at8 = [_end_pick(P, c, p8, fq, fk, win)[0][0] for (c, q), p8, (fq, fk) in zip(ti, pp8, Fz)]
                sr8 = [bytes(c[p8:p8 + len(g8)]) == bytes(g8) for (c, q), p8, g8 in zip(ti, pp8, gold)]   # the chosen START is the gold answer's
                _, e7, f7 = _sq_scores(at8, gold); parts.append(f"{nm9}: memory EM {np.mean(e8):.2f} F1 {np.mean(f8):.2f}, TRUE source F1 {np.mean(f7):.2f}, start right {np.mean(sr8):.2f}")
                if P.get('_al4') is not None: P['al'] = P.pop('_al4')
            _EPI['lat_noend'], _EPI['al_subj'] = sv7; _EPI['top1_only'] = False; _EPI['wide_off'] = False; _EPI['mix_off'] = _EPI['bil_off'] = _EPI['endp_off'] = _EPI['subj_gate_off'] = _EPI['tend_off'] = False
        except Exception as e9x: parts.append(f'failed: {e9x!r}')
        finally:
            _EPI['al_off'], _EPI['joint_off'] = sv8; _EPI['mix_off'] = _EPI['bil_off'] = _EPI['endp_off'] = _EPI['subj_gate_off'] = _EPI['tend_off'] = False
            if P.get('_al4') is not None: P['al'] = P.pop('_al4')
        if cf9 and any(x is not None for x in cf9):
            ix9 = [i for i, x in enumerate(cf9) if x is not None]; hi9 = [i for i in ix9 if cf9[i] >= 0.5]; lo9 = [i for i in ix9 if cf9[i] < 0.5]
            m8 = lambda v: f"{np.mean(v):.2f}" if len(v) else 'n/a'
            parts.append(f"CONFIDENCE (joint): >= 0.5 n {len(hi9)} EM {m8([em[i] for i in hi9])} F1 {m8([f1[i] for i in hi9])} | < 0.5 n {len(lo9)} EM {m8([em[i] for i in lo9])} F1 {m8([f1[i] for i in lo9])}")
            ab9 = []                                                           # kra168b ABSTAIN BY CONFIDENCE (readout): answer only at confidence >= t
            for t9 in (0.3, 0.5, 0.7):
                k9 = [i for i in ix9 if cf9[i] >= t9]; ab9.append(f"t {t9}: answers {len(k9) / max(1, len(its)):.2f} of the questions, EM {m8([em[i] for i in k9])} F1 {m8([f1[i] for i in k9])}")
            parts.append('ABSTAIN BELOW t: ' + '; '.join(ab9))
        if int(getattr(cfg, 'inf_epi_trunk_ends', 0)):                      # kra172 TRUNK ENDS readout
            try: parts.append(_trunk_ends_ro(model, P, ti, Fz, gold, [it[5] for it in its], win))
            except Exception as e9x: parts.append(f'TRUNK ENDS failed: {e9x!r}'[:160])
        alro = ' || POINTER ATTRIBUTION (kra168 readout, same questions): ' + ' | '.join(parts)
    latro = ''
    if _EPI.get('lat') is not None:                                            # kra165w LATTICE ATTRIBUTION (readout; answers unchanged): the same
        sv9 = (_EPI.get('lat_nostart'), _EPI.get('lat_noend')); cmb = []        #   questions with the learned start shortlist and end chooser each on / off
        try:                                                                   #   (off = kra165o: byte-reader name starts, rule ends)
            for ns9, ne9 in ((False, False), (True, False), (False, True), (True, True)):
                _EPI['lat_nostart'], _EPI['lat_noend'] = ns9, ne9; tx9 = ''
                if P is not None:
                    with torch.no_grad(): at9 = [_ptr_extract(c, int(_ptr_sc(P, fq, fk, c, q).argmax()), win) for (c, q), (fq, fk) in zip(ti, Fz)]
                    _, e8, f8 = _sq_scores(at9, gold); tx9 = f", TRUE source EM {np.mean(e8):.2f} F1 {np.mean(f8):.2f}"
                an9 = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win); _, e7, f7 = _sq_scores(an9, gold)
                cmb.append(f"starts {'NAME' if ns9 else 'SHORTLIST'} + ends {'RULE' if ne9 else 'CHOOSER'}: memory EM {np.mean(e7):.2f} F1 {np.mean(f7):.2f}{tx9}")
        except Exception as e9x: cmb.append(f'failed: {e9x!r}')
        finally: _EPI['lat_nostart'], _EPI['lat_noend'] = sv9
        latro = ' || LATTICE ATTRIBUTION (kra165w readout, same questions): ' + ' | '.join(cmb)
    import random as _r; rs = _r.Random(8383 + vis); nq = [_fresh_name(rs, {it[1]}) + it[0][it[4]:] for it in its[:150]]
    with torch.no_grad(): Rn = query(nq)
    m = lambda v: f"{np.mean(v):.2f}" if len(v) else 'n/a'
    ty = []
    for t9 in ('PER', 'ORG', 'LOC', 'TIME', 'MISC'):
        ix = [i for i, it in enumerate(its) if it[5] == t9]
        if ix: ty.append(f"{t9} n {len(ix)}: recalled {m([hold[i] for i in ix])}, EM {m([em[i] for i in ix])}, F1 {m([f1[i] for i in ix])}")
    rx = [i for i, it in enumerate(its) if it[6]]; ox = [i for i, it in enumerate(its) if not it[6]]
    tx9 = [(an[i].decode('latin-1', 'replace') if isinstance(an[i], (bytes, bytearray)) else an[i], its[i][1].decode('latin-1', 'replace')) for i, it in enumerate(its) if it[5] == 'TIME'][:8]   # kra166b
    sub = lambda ix: f"n {len(ix)}: EM {m([em[i] for i in ix])}, F1 {m([f1[i] for i in ix])}"
    return (f"  [REAL-TEXT CLOZE, STAGE 2 | visit {vis + 1}] (kra165i) held-back REAL sentences (read once, never replayed; n {len(its)}), "
            f"GOLD entity mentions: from the first one to the answer, answers of every type | memory reads {m(rd)} | recall holds the answer "
            f"(where it reads) {m([h for h, r9 in zip(hold, rd) if r9])} | exact {m(ex)} | NORMALISED EM {m(em)} | F1 {m(f1)} | pointer on the TRUE source: EM {tem:.2f}, F1 {tf1:.2f} || BY ANSWER "
            f"TYPE: " + " | ".join(ty) + f" || GOLD-RELATION pairs {sub(rx)} | other pairs {sub(ox)} || never-read subject (invented name): "
            f"memory reads {m([r[0] is not None for r in Rn])} (n {len(nq)}) || e.g. "
            f"{[(it[0][:50].decode('utf-8', 'replace'), it[1].decode('utf-8', 'replace'), it[5]) for it in its[:3]]}" + latro + alro + f" || TIME ANSWERS e.g. (answer, gold) {tx9}")


_P_LABEL = {'P6': 'head of government', 'P17': 'country', 'P19': 'place of birth', 'P20': 'place of death', 'P22': 'father', 'P25': 'mother',
            'P26': 'spouse', 'P27': 'country of citizenship', 'P30': 'continent', 'P31': 'instance of', 'P35': 'head of state', 'P36': 'capital',
            'P37': 'official language', 'P39': 'position held', 'P40': 'child', 'P50': 'author', 'P54': 'member of sports team', 'P57': 'director',
            'P58': 'screenwriter', 'P69': 'educated at', 'P86': 'composer', 'P102': 'member of political party', 'P108': 'employer', 'P112': 'founded by',
            'P118': 'league', 'P123': 'publisher', 'P127': 'owned by', 'P131': 'located in the administrative territorial entity', 'P136': 'genre',
            'P137': 'operator', 'P140': 'religion', 'P150': 'contains administrative territorial entity', 'P155': 'follows', 'P156': 'followed by',
            'P159': 'headquarters location', 'P161': 'cast member', 'P162': 'producer', 'P166': 'award received', 'P170': 'creator', 'P171': 'parent taxon',
            'P172': 'ethnic group', 'P175': 'performer', 'P176': 'manufacturer', 'P178': 'developer', 'P179': 'series', 'P190': 'sister city',
            'P194': 'legislative body', 'P205': 'basin country', 'P206': 'located in or next to body of water', 'P241': 'military branch', 'P264': 'record label',
            'P272': 'production company', 'P276': 'location', 'P279': 'subclass of', 'P355': 'subsidiary', 'P361': 'part of', 'P364': 'original language of work',
            'P400': 'platform', 'P403': 'mouth of the watercourse', 'P449': 'original network', 'P463': 'member of', 'P488': 'chairperson',
            'P495': 'country of origin', 'P527': 'has part', 'P551': 'residence', 'P569': 'date of birth', 'P570': 'date of death', 'P571': 'inception',
            'P576': 'dissolved, abolished or demolished', 'P577': 'publication date', 'P580': 'start time', 'P582': 'end time', 'P585': 'point in time',
            'P607': 'conflict', 'P674': 'characters', 'P676': 'lyrics by', 'P706': 'located on terrain feature', 'P710': 'participant', 'P737': 'influenced by',
            'P740': 'location of formation', 'P749': 'parent organization', 'P800': 'notable work', 'P807': 'separated from', 'P840': 'narrative location',
            'P937': 'work location', 'P1001': 'applies to jurisdiction', 'P1056': 'product or material produced', 'P1198': 'unemployment rate',
            'P1336': 'territory claimed by', 'P1344': 'participant of', 'P1365': 'replaces', 'P1366': 'replaced by', 'P1376': 'capital of',
            'P1412': 'languages spoken, written or signed', 'P1441': 'present in work', 'P3373': 'sibling'}   # DocRED's relations (Wikidata labels; evaluation only)


def _rt3_items(cfg, its):
    """kra165k REAL-TEXT STAGE 3 - PARAPHRASED QUESTIONS (inf_epi_rt3): the stage-2 items whose (subject, answer) pair is a DIRECTED gold relation,
    asked in a wording the text never used: 'The <Wikidata label of the relation> of <subject> is ' (answer: the same gold mention). Evaluation only."""
    from platypus.inference.probes import _bench
    G = _bench(cfg); D = {}; ET = G['ent_type']
    for r in G['rel']: D.setdefault(frozenset((int(r[0]), int(r[1]))), list(r[3]))   # the benchmark keeps a pair's labels without their direction:
    TV = ('P569', 'P570', 'P571', 'P576', 'P577', 'P580', 'P582', 'P585')     #   only relations whose direction is clear are asked - a date as the
    LV = ('P19', 'P20', 'P27', 'P495', 'P159', 'P551', 'P740', 'P937', 'P17')  #   answer of a date relation, a place for a person / organisation /
    SY = ('P26', 'P3373', 'P190')                                              #   work, or a symmetric relation
    out = []
    for it in its:
        if len(it) < 9: continue
        ts, ta = str(ET.get(str(it[7]), '')), it[5]; ls = D.get(frozenset((int(it[7]), int(it[8]))), [])
        ps = [x for x in ls if (x in TV and ta == 'TIME' and ts != 'TIME') or (x in LV and ta == 'LOC' and ts in ('PER', 'ORG', 'MISC')) or (x in SY and ts == ta)]
        if not ps: continue
        A = it[0][:it[4]].strip()
        q = b'The ' + _P_LABEL[ps[0]].encode() + b' of ' + A + b' is '
        out.append((q, it[1], it[2], it[3], 0, it[5], ps[0]))
    return out


def _span_kind(p, g):
    """kra165k: how a predicted answer relates to the gold one (SQuAD-normalised tokens): exact / short (inside the gold) / long (holds the
    gold) / overlap / wrong place / none (abstained)"""
    if p is None: return 'none'
    pt, gt = _sq_norm(p).split(), _sq_norm(g).split()
    if not pt: return 'wrong'
    if pt == gt: return 'exact'
    j = lambda a, b: any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))
    if len(pt) < len(gt) and j(pt, gt): return 'short'
    if len(pt) > len(gt) and j(gt, pt): return 'long'
    if set(pt) & set(gt): return 'overlap'
    return 'wrong'


def _span_report(an, gold, its, m):
    import collections as _co
    k = [_span_kind(x, g) for x, g in zip(an, gold)]; c = _co.Counter(k); n = max(1, len(k))
    ex = lambda kk: [(x.decode('utf-8', 'replace')[:30], g.decode('utf-8', 'replace')[:30]) for x, g, k9 in zip(an, gold, k) if k9 == kk][:3]
    return (" ".join(f"{kk} {c.get(kk, 0) / n:.2f}" for kk in ('exact', 'short', 'long', 'overlap', 'wrong', 'none'))
            + f" | cut short e.g. {ex('short')} | ran long e.g. {ex('long')} | wrong place e.g. {ex('wrong')}")


_BM = {}
def _bm25_holds(txts, qs, gold, k=5):
    """kra165k BASELINE (evaluation only): plain BM25 over the memory's stored sentences (lower-cased alphanumeric words - a baseline may use
    words); share of questions whose top-1 / top-k sentence holds the answer"""
    import re as _re, math, collections as _co
    tok = lambda b: _re.findall(rb'[a-z0-9]+', bytes(b).lower())
    key = (len(txts), id(txts))
    if _BM.get('key') != key:
        docs = [tok(t) for t in txts]; df = _co.Counter(); inv = {}
        for i, d9 in enumerate(docs):
            for w, c in _co.Counter(d9).items(): df[w] += 1; inv.setdefault(w, []).append((i, c))
        _BM.clear(); _BM.update(key=key, inv=inv, df=df, N=len(docs), L=[len(d9) for d9 in docs], avg=max(1.0, float(np.mean([len(d9) for d9 in docs])) if docs else 1.0))
    inv, df, N, L, avg = _BM['inv'], _BM['df'], _BM['N'], _BM['L'], _BM['avg']; h1, hk = [], []
    for q, g in zip(qs, gold):
        sc = _co.defaultdict(float)
        for w in set(tok(q)):
            if w not in inv or df[w] > 0.1 * N: continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            for i, c in inv[w]: sc[i] += idf * c * 2.2 / (c + 1.2 * (0.25 + 0.75 * L[i] / avg))
        top = sorted(sc, key=lambda i: -sc[i])[:k]
        h1.append(bool(top) and g in bytes(txts[top[0]])); hk.append(any(g in bytes(txts[i]) for i in top))
    return float(np.mean(h1)) if h1 else float('nan'), float(np.mean(hk)) if hk else float('nan')


def _rt3_readout(model, cfg, query, txts, Si, cap, win, its2, its1, vis):
    """kra165k STAGE 3 READOUT: paraphrased gold-relation questions through the memory, the BM25 baseline on the stage-1/2/3 questions, and
    how the stage-2 answers go wrong (start / end)"""
    m = lambda v: f"{np.mean(v):.2f}" if len(v) else 'n/a'
    L0 = int(getattr(cfg, 'seq_len', 256)); out = []
    if its2:
        qs = [it[0] for it in its2]; gold = [it[1] for it in its2]
        with torch.no_grad(): R = query(qs)
        an = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win)
        out.append(f"STAGE 2 ANSWERS vs GOLD: {_span_report(an, gold, its2, m)}")
        P = _EPI.get('ptr')
        if P is not None:
            ti = [(it[2][-max(8, L0 - len(it[0]) - 40):], it[0]) for it in its2]; Fz = _ptr_feats(model, ti, cap)
            with torch.no_grad(): at = [_end_pick(P, c, int(_ptr_sc(P, fq, fk, c, q).argmax()), fq, fk, win)[0][0] for (c, q), (fq, fk) in zip(ti, Fz)]
            out.append(f"pointer on the TRUE source: {_span_report(at, gold, its2, m)}")
        b1, b5 = _bm25_holds(txts, qs, gold); hd = [_hold_any(r, txts, Si, g) if (r[0] is not None and r[4] >= 0) else False for r, g in zip(R, gold)]
        out.append(f"RECALL vs BM25 BASELINE (stage 2): the memory's recall holds the answer {m(hd)} | BM25 top-1 {b1:.2f}, top-5 {b5:.2f}")
    if its1:
        b1, b5 = _bm25_holds(txts, [it[0] for it in its1], [it[1] for it in its1]); out.append(f"BM25 (stage 1 questions): top-1 {b1:.2f}, top-5 {b5:.2f}")
    p3 = _rt3_items(cfg, its2 or [])
    if p3:
        qs = [it[0] for it in p3]; gold = [it[1] for it in p3]
        with torch.no_grad(): R = query(qs)
        rd = [r[0] is not None and r[4] >= 0 for r in R]; hd = [_hold_any(r, txts, Si, g) if ok else False for r, g, ok in zip(R, gold, rd)]
        an = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win); ex, em, f1 = _sq_scores(an, gold); b1, b5 = _bm25_holds(txts, qs, gold)
        out.append(f"PARAPHRASED gold-relation questions (n {len(p3)}, 'The <relation> of <subject> is '): memory reads {m(rd)} | recall holds the answer {m(hd)} "
                   f"| EM {m(em)}, F1 {m(f1)} | BM25 top-1 {b1:.2f}, top-5 {b5:.2f} || e.g. {[(it[0][:60].decode('utf-8', 'replace'), it[1].decode('utf-8', 'replace')) for it in p3[:2]]}")
        pa9 = []                                                               # kra168c: the same paraphrased questions with each new part off
        for nm9, fl9 in (('TOP-1 RECALLED SENTENCE ONLY', 'top1_only'), ('WIDER STARTS OFF', 'wide_off'), ('SUBJECT ANCHORING OFF', None),
                         ('MIXTURE OFF', 'mix_off'), ('BILINEAR OFF', 'bil_off'), ('END POINTER OFF', 'endp_off'), ('ANCHORING UNGATED', 'subj_gate_off'), ('TRUNK END PICK OFF', 'tend_off')):   # kra170: + its three parts
            if (fl9 == 'top1_only' and not _EPI.get('sep')) or (fl9 == 'wide_off' and not _EPI.get('wide')) or (fl9 is None and not _EPI.get('al_subj')): continue
            if fl9 == 'subj_gate_off' and not _EPI.get('subj_gate'): continue
            if fl9 == 'tend_off' and not _EPI.get('tend'): continue
            if (fl9 == 'mix_off' and not _EPI.get('mix')) or (fl9 == 'endp_off' and (_EPI.get('ptr') or {}).get('end') is None) or (fl9 == 'bil_off' and (_EPI.get('ptr') or {}).get('al') is None): continue
            P8 = _EPI.get('ptr'); sv9 = (_EPI.get(fl9) if fl9 else None, _EPI.get('al_subj'), P8.get('al') if P8 else None)
            try:
                if fl9: _EPI[fl9] = True
                else:
                    _EPI['al_subj'] = False
                    if P8 is not None and P8.get('al') is not None: P8['al'] = P8['al'][:2]
                an8 = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win); _, e8, f8 = _sq_scores(an8, gold); pa9.append(f"{nm9}: EM {m(e8)}, F1 {m(f8)}")
            except Exception as e9x: pa9.append(f"{nm9}: failed {e9x!r}"[:120])
            finally:
                if fl9: _EPI[fl9] = sv9[0]
                _EPI['al_subj'] = sv9[1]
                if P8 is not None and sv9[2] is not None: P8['al'] = sv9[2]
        if int(getattr(cfg, 'inf_epi_shape_prior', 0)):                     # kra172 TRUNK SHAPE PRIOR on the paraphrased questions (offline: a shape prior
            try:                                                               #   from same-relation questions + nearness 0.68 vs nearest name 0.28 - here the
                from platypus.inference.closed_form import _ws_batch, _ws_run  #   prior is the TRUNK's next-byte guess after the question, label-free)
                SPd = {}
                for j9 in range(0, len(qs), 32):
                    bq = [bytes(x) for x in qs[j9:j9 + 32]]; X9, _ = _ws_batch(model, bq)
                    with torch.no_grad(): lg9 = _ws_run(model, X9, 0).float()
                    for r9, x in enumerate(bq): SPd[x] = torch.log_softmax(lg9[r9, min(len(x), lg9.shape[1]) - 1], -1).cpu()
                for lam9 in (0.5, 1.0, 2.0):
                    _EPI['shape_prior'] = SPd; _EPI['shape_lam'] = lam9
                    try: an8 = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win); _, e8, f8 = _sq_scores(an8, gold); pa9.append(f"TRUNK SHAPE PRIOR x {lam9:g}: EM {m(e8)}, F1 {m(f8)}")
                    finally: _EPI['shape_prior'] = None
            except Exception as e9x: pa9.append(f"TRUNK SHAPE PRIOR failed {e9x!r}"[:120])
        if pa9: out.append("PARAPHRASED, each kra168c part off (same questions): " + ' | '.join(pa9))
    else: out.append("PARAPHRASED: no items")
    return f"  [REAL-TEXT, STAGE 3 | visit {vis + 1}] (kra165k) " + " || ".join(out)


def _rt_readout(model, cfg, query, txts, Si, cap, win, its, vis):
    """kra165e REAL-TEXT CLOZE READOUT: the memory's own path (familiar span -> recall -> pointer) on held-back real sentences read once"""
    if not its: return f"  [REAL-TEXT CLOZE | visit {vis + 1}] (kra165e) no items (no benchmark documents read yet)"
    L0 = int(getattr(cfg, 'seq_len', 256)); qs = [it[0] for it in its]
    with torch.no_grad(): R = query(qs)
    rd = [r[0] is not None and r[4] >= 0 for r in R]
    hold = [_hold_any(r, txts, Si, it[1]) for it, r in zip(its, R) if r[0] is not None and r[4] >= 0]
    an = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win); ok = [x is not None and x.strip() == it[1] for x, it in zip(an, its)]
    okr = [o for o, x in zip(ok, an) if x is not None]
    fr9 = ''
    if int(getattr(cfg, 'inf_epi_rt2', 0)):                                  # kra165i: the same answers, SQuAD normalised EM and token F1
        _, em9, f19 = _sq_scores(an, [it[1] for it in its]); fr9 = f" (NORMALISED EM {np.mean(em9):.2f}, F1 {np.mean(f19):.2f})"
    P = _EPI.get('ptr'); tsr = float('nan')
    if P is not None:                                                          # the pointer given the TRUE source sentence (retrieval perfect)
        ti = [(it[2][-max(8, L0 - len(it[0]) - 40):], it[0]) for it in its]; Fz = _ptr_feats(model, ti, cap)
        with torch.no_grad(): tsr = float(np.mean([_ptr_extract(c, int(_ptr_sc(P, fq, fk, c, q).argmax()), win).strip() == it[1] for (c, q), (fq, fk), it in zip(ti, Fz, its)]))
    import random as _r; rs = _r.Random(8181 + vis); nq = []                   # never-read control: the subject replaced by an invented name
    for it in its[:150]:
        nq.append(_fresh_name(rs, {it[1]}) + it[0][it[4]:])
    with torch.no_grad(): Rn = query(nq)
    m = lambda v: f"{np.mean(v):.2f}" if len(v) else 'n/a'
    rel9 = ''
    try:                                                                       # kra165l EVALUATION ONLY: is the invented subject seen as a name span by the byte
        from platypus.inference.bytenames import by_ready as _byr9, ByName as _BN9, _BY as _BY9   #   reader, and is it a never-read token?
        if _byr9() and int(getattr(cfg, 'inf_epi_unk_tok', 0)):
            df9 = _BY9.get('df') or {}; ln9 = [len(x) - len(it[0][it[4]:]) for x, it in zip(nq, its[:150])]
            sp9 = [any(m9.start() < l9 for m9 in _BN9().finditer(x)) for x, l9 in zip(nq, ln9)]
            md9 = int(getattr(cfg, 'inf_epi_unk_tok', 0)); cfg.inf_epi_unk_tok = 2
            try:
                with torch.no_grad(): Rn0 = query(nq)                          # the invented questions with the rule measuring only
                fln = set(_EPI.get('unkflag') or ()); fln_s = set(_EPI.get('unkflag_sp') or ())
                with torch.no_grad(): query(qs)                                # and the real held-back questions
                flq = set(_EPI.get('unkflag') or ()); flq_s = set(_EPI.get('unkflag_sp') or ())
            finally: cfg.inf_epi_unk_tok = md9
            rd0 = [r[0] is not None for r in Rn0]; rdq = [r[0] is not None and r[4] >= 0 for r in R]
            rel9 = (f" || INVENTED SUBJECTS (kra165l): seen as a name span {m(sp9)}; never-read token in the name {m([df9.get(bytes(x[:l9]), 0) == 0 for x, l9 in zip(nq, ln9)])} "
                    f"| memory reads without the never-read-token rule {m(rd0)} (where seen {m([r for r, s9 in zip(rd0, sp9) if s9])}, where NOT seen {m([r for r, s9 in zip(rd0, sp9) if not s9])}) "
                    f"-> with it {m([r and i not in fln for i, r in enumerate(rd0)])} || NEVER-READ TOKEN on the REAL held-back questions: flagged {len(flq) / max(1, len(qs)):.2f}, "
                    f"memory reads {m(rdq)} -> with the rule {m([r and i not in flq for i, r in enumerate(rdq)])}" + (" (measure only: answers unchanged)" if md9 == 2 else "")
                    + f" || NAME-SPAN TOKENS ONLY (kra165n): invented reads {m(rd0)} -> {m([r and i not in fln_s for i, r in enumerate(rd0)])}; real held-back flagged "
                    f"{len(flq_s) / max(1, len(qs)):.2f}, memory reads {m(rdq)} -> {m([r and i not in flq_s for i, r in enumerate(rdq)])}")
    except Exception as e9: rel9 = f" || INVENTED SUBJECTS diagnostic failed ({type(e9).__name__})"
    try:                                                                       # kra165h EVALUATION ONLY: the cloze sentence's subject and answer still
        jt9 = [bytes(t) for t in txts]                                         #   in one stored sentence
        st9 = [any(it[1] in t and it[0][:it[4]] in t for t in jt9) for it in its]; rel9 += f" || SOURCE STILL STORED (subject and answer in one stored sentence) {m(st9)}"
    except Exception: pass
    if float(getattr(cfg, 'inf_epi_recall_rel', 0.0)) > 0:                    # kra165g: the same questions with the relation re-rank off
        rw0 = cfg.inf_epi_recall_rel; cfg.inf_epi_recall_rel = 0.0
        try:
            with torch.no_grad(): R0 = query(qs)
            h0 = [_hold_any(r, txts, Si, it[1]) for it, r in zip(its, R0) if r[0] is not None and r[4] >= 0]
            a0 = _ptr_answer(model, cfg, qs, R0, txts, Si, cap, win); o0 = [x is not None and x.strip() == it[1] for x, it in zip(a0, its)]
            rel9 += f" || RELATION RE-RANK OFF (same questions): recall holds the answer {m(h0)}, right {m(o0)}"
        finally: cfg.inf_epi_recall_rel = rw0
    return (f"  [REAL-TEXT CLOZE | visit {vis + 1}] (kra165e) held-back REAL sentences (Re-DocRED documents read once, never replayed; n {len(its)}), "
            f"asked from the first name to the last, same wording: memory reads {m(rd)} | recall holds the answer {m(hold)} | RIGHT {m(ok)}{fr9} "
            f"(where the memory reads {m(okr)}) | pointer on the TRUE source {tsr:.2f} || never-read subject (invented name): memory reads "
            f"{m([r[0] is not None for r in Rn])} (n {len(nq)}){rel9} || e.g. {[(it[0][:60].decode('latin-1'), it[1].decode('latin-1')) for it in its[:3]]}")


def _drift_readout(model, cfg, cap, vis):
    """kra163i KEY DRIFT (readout; inf_epi_drift_readout): the previous sleep's memory stored each distinct span's state read alone (the
    familiarity key). Re-read the same spans with today's trunk: how many still pass the familiarity cut (cosine >= inf_epi_fam after the
    old keys' whitening), raw and after a ridge LINEAR map or a ROTATION fitted on half of the spans (tested on the other half)."""
    A = _EPI.get('anc')
    if not A: return ''
    sp, old = A['spans'][:3000], A['states'][:3000].float(); new = _mean_states(model, sp, cap).float()   # kra164c: the first 3000 (comparable with kra164)
    fC, dc = _whiten(old); Zo = F.normalize(fC(old), dim=-1); Zn = F.normalize(fC(new), dim=-1)
    n = len(sp); g = torch.Generator().manual_seed(4321 + vis); pm = torch.randperm(n, generator=g); fi, te = pm[:n // 2], pm[n // 2:]
    lam = float(getattr(cfg, 'inf_epi_realign_ridge', 0.1)); X, Y = Zn[fi].double(), Zo[fi].double()
    M = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype), X.T @ Y).float()
    U, _, Vt = torch.linalg.svd((X.T @ Y).float()); Rm = U @ Vt
    famt = float(getattr(cfg, 'inf_epi_fam', 0.95)); out = []
    for nm, Zq in (('raw', Zn[te]), ('rotation', F.normalize(Zn[te] @ Rm, dim=-1)), ('linear map', F.normalize(Zn[te] @ M, dim=-1))):
        S9 = Zq @ Zo.T; b = S9.max(-1); own = (b.values >= famt) & (b.indices == te)
        out.append(f"{nm} {float(own.float().mean()):.2f} (cosine {float((Zq * Zo[te]).sum(-1).mean()):.3f})")
    return (f"  [KEY DRIFT | visit {vis + 1}] (kra163i readout) the previous memory's {n} span keys re-read by today's trunk - own span still familiar "
            f"(cos >= {famt:g}): " + ", ".join(out) + " (maps fitted on half the spans, tested on the other half)")


def _ra_build(model, cfg, Cr, uw, fC, Cz, famt, dev, cap, vis):
    """kra165: the re-alignment state built with the memory - the old familiarity keys in their top inf_epi_realign_dims whitened directions,
    anchor spans, and look-alike / invented names with the OLD gate's own false share (the recalibrated cut lets no more through)"""
    k = int(getattr(cfg, 'inf_epi_realign_dims', 256)); mu = Cr.mean(0); C = torch.cov((Cr - mu).t()); ev, U = torch.linalg.eigh(C)
    ev, U = ev.flip(0), U.flip(1); k = min(k, Cr.shape[1]); W = (U[:, :k] * (ev[:k].clamp(min=0) + 1e-2 * ev.mean()) ** -0.5).to(dev); mu = mu.to(dev)
    f = lambda Z: F.normalize((Z.to(dev).float() - mu) @ W, dim=-1)
    Z = torch.cat([f(Cr[i:i + 8192]) for i in range(0, len(Cr), 8192)])
    g = torch.Generator().manual_seed(77 + vis); na = min(int(getattr(cfg, 'inf_epi_realign_n', 1500)), len(uw)); ai = torch.randperm(len(uw), generator=g)[:na]
    anc = [uw[int(i)] for i in ai]; look, never = _drift_fakes(anc, set(uw), 77 + vis, nl=800, nn=400); fk = look + never
    Fo = fC(_mean_states(model, fk, cap)).to(dev); bf = float(torch.cat([(Fo[i:i + 512] @ Cz.t()).max(-1).values for i in range(0, len(Fo), 512)]).ge(famt).float().mean())
    return {'live': False, 'f': f, 'Z': Z, 'ai': ai.to(dev), 'anc': anc, 'fakes': fk, 'bf': bf, 'M': None, 't': famt, 'since': 0, 'fits': 0,
            'every': int(getattr(cfg, 'inf_epi_realign_every', 4000)), 'dims': k, 'last': ''}


def _ra_fit(model, cfg, RA, cap, nq):
    """kra165: refit the map (ridge, new keys -> old keys, on the anchors re-read by today's trunk) and the cut (look-alikes / invented names
    pass no more often than with the old trunk, at least 2%) when none is fitted or after inf_epi_realign_every queried questions"""
    if _EPI.get('ra_hold') and RA['M'] is not None: return                 # kra165r (inf_epi_realign_pre_hold): during the step-2 precompute the
                                                                               #   trunk does not change - keep the fit, do not count the questions
    RA['since'] += nq
    if RA['M'] is not None and RA['since'] < RA['every']: return
    lam = float(getattr(cfg, 'inf_epi_realign_ridge', 0.1)); X = RA['f'](_mean_states(model, RA['anc'], cap)).double(); Y = RA['Z'][RA['ai']].double()
    M = torch.linalg.solve(X.t() @ X + lam * torch.eye(X.shape[1], dtype=X.dtype, device=X.device), X.t() @ Y).float()
    Fk = F.normalize(RA['f'](_mean_states(model, RA['fakes'], cap)) @ M, dim=-1)
    fv = torch.cat([(Fk[i:i + 512] @ RA['Z'].t()).max(-1).values for i in range(0, len(Fk), 512)])
    RA['t'] = float(torch.quantile(fv.float().cpu(), 1 - max(0.02, RA['bf']))); RA['M'] = M; RA['since'] = 0; RA['fits'] += 1
    raw = float((F.normalize(X.float(), dim=-1) * Y.float()).sum(-1).mean()); mp = float((F.normalize(X.float() @ M, dim=-1) * Y.float()).sum(-1).mean())
    RA['last'] = f"fit {RA['fits']}: anchor cosine {raw:.2f} -> {mp:.2f}, cut {RA['t']:.2f} (old gate false share {RA['bf']:.2f})"
    if RA.get('rk') is not None:                                               # kra165c RECALL RE-ALIGNMENT (inf_epi_realign_recall): the contextual
        try:                                                                   #   query state (span in its question) mapped to the OLD trunk's raw
            K = RA['rk']; new = _ctx_states(model, K['txts'], K['eps'], cap).to(K['old'].device).double(); old = K['old'].double()   #   space, from the
            mu = new.mean(0); C9 = torch.cov((new - mu).t()); ev, U = torch.linalg.eigh(C9); ev, U = ev.flip(0), U.flip(1); k9 = min(int(RA['dims']), new.shape[1])   #   memory's own
            Wn = U[:, :k9] * (ev[:k9].clamp(min=0) + 1e-2 * ev.mean()) ** -0.5; X9 = (new - mu) @ Wn; mo = old.mean(0)   #   episodes re-read (ridge in the
            MK = torch.linalg.solve(X9.t() @ X9 + lam * torch.eye(k9, dtype=X9.dtype, device=X9.device), X9.t() @ (old - mo))   #   new top-k whitened dims)
            RA['MK'] = (mu.float(), Wn.float(), MK.float(), mo.float())
            rc = float(F.cosine_similarity(new.float() - mu.float(), old.float() - mo.float(), dim=-1).mean()); mc = float(F.cosine_similarity((X9 @ MK).float(), old.float() - mo.float(), dim=-1).mean())
            RA['last'] += f" | recall keys {len(old)} anchors, cosine {rc:.2f} -> {mc:.2f}"
        except Exception as e9: RA['MK'] = None; RA['last'] += f" | recall map failed ({type(e9).__name__})"
    if int(getattr(cfg, 'inf_epi_pointer_wake', 0)) and _EPI.get('ptr_items') and _EPI.get('ptr') is not None:   # kra165c WAKE POINTER REFRESH: a short
        try:                                                                   #   re-fit on today's trunk states (the trunk keeps learning during the wake)
            P, warm, lt, acc = _ptr_train(model, cfg, _EPI['ptr_items'], cap, int(getattr(cfg, 'inf_epi_pointer_wake_steps', 100)), int(cfg.seed) + 313 + RA['fits'])
            _EPI['ptr'] = P; pw = _EPI.setdefault('ptr_wake', [0, float('nan')]); pw[0] += 1; pw[1] = acc
            RA['last'] += f" | pointer refreshed ({pw[0]}x, answer start found {acc:.2f})"
        except Exception as e9: RA['last'] += f" | pointer refresh failed ({type(e9).__name__})"


def _ctx_states(model, txts, eps, cap):
    """kra165c: the mean state of each episode's span (sentence index, x, t) read in its sentence by today's trunk"""
    by = {}
    for k, (si, x, t) in enumerate(eps): by.setdefault(si, []).append((k, x, t))
    out = [None] * len(eps)
    def fn(i, b, h, sp):
        for k, x, t in by.get(i, []):
            t2 = min(t, h.shape[0] - 1); out[k] = h[x:t2 + 1].mean(0).cpu() if t2 >= x else h[min(x, h.shape[0] - 1)].cpu()
    if _EPI.get('fast2'):                                                       # kra179 (inf_epi_query_fast2): the same means, fast passes, one copy per batch
        def fnb(ix, bb, H, SP, LE):
            jobs = [(k, kk, x, min(t, LE[r] - 1)) for r, i in enumerate(ix) for kk, x, t in by.get(i, []) for k in (r,)]
            if not jobs: return
            M9 = torch.stack([H[r, x:t2 + 1].mean(0) if t2 >= x else H[r, min(x, LE[r] - 1)] for r, kk, x, t2 in jobs]).cpu()
            for q9, (r, kk, x, t2) in enumerate(jobs): out[kk] = M9[q9]
        _passes_fast(model, txts, cap, fnb)
    else: _passes(model, txts, cap, fn)
    d = next(v for v in out if v is not None).shape[0]
    return torch.stack([v if v is not None else torch.zeros(d) for v in out]).float()


def _wq_store(model, cfg, query, cap, te, nrq, la, txts, Si, win, RA):
    """kra165: keep this memory's query and a fixed question set (held back, never-read, look-alikes) with the answers it gives NOW, so the
    next sleep can ask them again with the trunk the wake left behind (MEMORY AFTER THE WAKE readout)"""
    if not int(getattr(cfg, 'inf_epi_wake_readout', 0)): return
    W = {'q': query, 'cap': cap, 'te': list(te[:200]), 'nrq': list(nrq[:150]), 'la': list(la[:200]), 'txts': txts, 'Si': Si, 'win': win, 'RA': RA}
    if RA is not None: RA['live'] = False
    W['build'] = _wq_ask(model, cfg, W); _EPI['wq'] = W


def _wq_ask(model, cfg, W):
    hk = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: W['cap'].__setitem__('h', o_.detach()))
    try:
        with torch.no_grad():
            Rte = W['q']([q for q, a in W['te']]); Rn = W['q'](W['nrq']) if W['nrq'] else []; Rl = W['q'](W['la']) if W['la'] else []
        rd = [r for r in Rte if r[0] is not None and r[4] >= 0]
        hold = [_hold_any(r, W['txts'], W['Si'], a[:-1].strip()) for (q, a), r in zip(W['te'], Rte) if r[0] is not None and r[4] >= 0]
        hold1 = [a[:-1].strip() in W['txts'][W['Si'][r[4]]] for (q, a), r in zip(W['te'], Rte) if r[0] is not None and r[4] >= 0]
        an = _ptr_answer(model, cfg, [q for q, a in W['te']], Rte, W['txts'], W['Si'], W['cap'], W['win'])
        ok = [x == a[:-1].strip() for x, (q, a) in zip(an, W['te'])]
    finally: hk.remove()
    m = lambda v: float(np.mean(v)) if len(v) else float('nan')
    return {'read': len(rd) / max(1, len(Rte)), 'hold': m(hold), 'hold1': m(hold1), 'ptr': m(ok), 'never': m([r[0] is not None for r in Rn]), 'look': m([r[0] is not None for r in Rl]), 'n': len(Rte)}


_WQ_MIN = 16 * 2**20
_WQ_ON_GPU = lambda x: x.is_cuda                                          # (tests replace it to run the move on CPU)


def _wq_move(W, off):
    """2 Jan kra210b MEMORY (mem_lean): the MEMORY AFTER THE WAKE readout keeps the sleep's query, and the query's closure keeps the
    episode tables (2 x (880222, 1088) float16 = 3.57 GB at visit 3, GPU census) on the GPU through the whole wake, although
    inf_epi_recall_free lets the recall go. off=True: every large GPU tensor held directly by the query's closure cells (or by a dict in
    them, e.g. the re-aligned gate) goes to CPU RAM; off=False: back to the device it came from, just before the readout asks again.
    Only the query uses these tables (recall and the two-step recall, the other users, are dropped by inf_epi_recall_free)."""
    if not W: return 0
    fn = W.get('q'); cells = list(getattr(fn, '__closure__', None) or ()); n = [0]
    if off: W.pop('_moved', None); W['cap'].pop('h', None) if isinstance(W.get('cap'), dict) else None
    mv = W.setdefault('_moved', {})
    def one(x):
        if not torch.is_tensor(x): return x
        if off and _WQ_ON_GPU(x) and x.numel() * x.element_size() >= _WQ_MIN:
            y = x.detach().to('cpu', copy=True); mv[id(y)] = x.device; n[0] += x.numel() * x.element_size(); return y
        if not off and id(x) in mv: n[0] += x.numel() * x.element_size(); return x.to(mv[id(x)])
        return x
    for c in cells:
        try: v = c.cell_contents
        except ValueError: continue
        if torch.is_tensor(v): c.cell_contents = one(v)              # (dicts in the cells are left alone: one may be the live store)
    for k in ('RA',):
        if isinstance(W.get(k), dict):
            for kk in list(W[k]): W[k][kk] = one(W[k][kk])
    if not off: W.pop('_moved', None)
    return n[0]


def wq_offload(cfg):
    """called when inf_epi_recall_free lets the recall go at the wake start (inference.distill); returns GB moved to CPU RAM"""
    if not int(getattr(cfg, 'mem_lean', 0)) or not _EPI.get('wq'): return 0.0
    return _wq_move(_EPI['wq'], True) / 2**30


def _wake_readout(model, cfg, vis):
    """kra165 MEMORY AFTER THE WAKE (readout; inf_epi_wake_readout): the previous sleep's memory asked the same questions again by the trunk
    the wake left behind - with the fixed familiarity cut (as before kra165) and with the live re-aligned gate (inf_epi_realign)"""
    if _EPI['wq'].get('_moved'): _wq_move(_EPI['wq'], False)   # kra210b: the episode tables back on the GPU for this readout only
    W = _EPI['wq']; RA = W['RA']; b = W['build']; f = lambda r: f"read {r['read']:.2f}, recall holds the answer {r['hold']:.2f}" + (f" (top 1 alone {r['hold1']:.2f})" if int(getattr(cfg, 'inf_epi_recall_k', 1)) > 1 else '') + f", pointer right {r['ptr']:.2f} | never-read read {r['never']:.2f}, look-alikes read {r['look']:.2f}"
    out = [f"  [MEMORY AFTER THE WAKE | visit {vis + 1}] (kra165) the previous memory, {b['n']} held-back questions + never-read + look-alikes || AT THE SLEEP THAT BUILT IT: {f(b)}"]
    was = RA['live'] if RA is not None else None
    if RA is not None: RA['live'] = False
    out.append(f"    AFTER THE WAKE, fixed cut: {f(_wq_ask(model, cfg, W))}")
    if RA is not None:
        RA['live'] = True; RA['M'] = None; r = _wq_ask(model, cfg, W); RA['live'] = was
        out.append(f"    AFTER THE WAKE, RE-ALIGNED gate ({RA['dims']} dims, {len(RA['anc'])} anchors; {RA['last']}): {f(r)}")
    return out


def _drift_fakes(spans, known, seed, nl=800, nn=600):
    """kra164c: one-letter look-alikes of anchor spans and invented syllable names, none of them a stored span"""
    import random as _r; rs = _r.Random(seed); look = []
    for s_ in rs.sample(list(spans), min(nl, len(spans))):
        for _ in range(4):
            j = rs.randrange(len(s_)); c = s_[j]
            if not (65 <= c <= 90 or 97 <= c <= 122): continue
            v = s_[:j] + bytes([rs.choice([x for x in range(97, 123) if x != (c | 32)]) - (32 if c < 97 else 0)]) + s_[j + 1:]
            if v not in known: look.append(v); break
    syl = ['zo', 'qui', 'fa', 'bel', 'tev', 'ra', 'mon', 'gal', 'vin', 'sen', 'pel', 'dra', 'cor', 'an', 'tar', 'ul', 'ex', 'yr']; never = []
    while len(never) < nn:
        v = ''.join(rs.choice(syl) for _ in range(rs.randint(2, 4))).capitalize().encode()
        if v not in known: never.append(v)
    return look, never


def _drift_grid(model, cfg, cap, vis):
    """kra164c KEY DRIFT GRID (readout only; inf_epi_drift_grid): can ANY map bring the previous sleep's keys back? The previous memory's
    anchors (span-alone familiarity keys and contextual span-in-sentence keys) are re-read by today's trunk. Grid: whitening depth (all /
    256 / 64 / 32 top directions of the OLD keys) x fitting anchors (1.5k / 6k / all but the test set) x map (none, rotation, ridge,
    rank-64 ridge, small residual MLP), each scored on 4000 held-out anchors: mean cosine to the old key, nearest old key is its own (nn),
    familiar at the fixed cut (fam), and at a cut RECALIBRATED after the map so that look-alike spellings and invented names pass
    no more often than the OLD trunk let them (at least 2%; fam*, cut t*) - with the false share of look-alikes / invented names at the fixed cut (false)"""
    A = _EPI.get('anc')
    if not A or 'ctx' not in A: return []
    t0 = time.time(); dev = next(model.parameters()).device; famt = float(getattr(cfg, 'inf_epi_fam', 0.95)); lam = float(getattr(cfg, 'inf_epi_realign_ridge', 0.1))
    g = torch.Generator().manual_seed(4321 + vis); out = []; BF = [0.02]
    def white(O, k):
        mu = O.mean(0); C = torch.cov((O - mu).t()); ev, U = torch.linalg.eigh(C); ev, U = ev.flip(0), U.flip(1); k = min(k, O.shape[1])
        W = U[:, :k] * (ev[:k].clamp(min=0) + 1e-2 * ev.mean()) ** -0.5
        return lambda Z: F.normalize((Z - mu) @ W, dim=-1)
    def ridge(X, Y):
        X, Y = X.double(), Y.double(); return torch.linalg.solve(X.t() @ X + lam * torch.eye(X.shape[1], dtype=X.dtype, device=X.device), X.t() @ Y).float()
    def procr(X, Y):                                                           # kra171b PLATO'S KEY (arXiv 2612.33762): each side centred on its OWN mean,
        mx, my = X.mean(0), Y.mean(0); Xc, Yc = (X - mx).double(), (Y - my).double()   #   an orthogonal rotation, one uniform scale (closed form)
        U_, S_, Vt_ = torch.linalg.svd(Xc.t() @ Yc, full_matrices=False); Rm = (U_ @ Vt_).float(); sc = float(S_.sum() / (Xc ** 2).sum().clamp(min=1e-12))
        return lambda Z: ((Z - mx) @ Rm) * sc + my
    def mlp(X, Y):
        d = X.shape[1]; M0 = ridge(X, Y); net = torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Linear(512, d)).to(X.device)
        torch.nn.init.zeros_(net[2].weight); torch.nn.init.zeros_(net[2].bias); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        with torch.enable_grad():
            for _ in range(400):
                ib = torch.randint(0, len(X), (min(1024, len(X)),), generator=g).to(X.device)
                lo = 1 - F.cosine_similarity(X[ib] @ M0 + net(X[ib]), Y[ib], dim=-1).mean(); opt.zero_grad(); lo.backward(); opt.step()
        net.eval(); return lambda Z: Z @ M0 + net(Z).detach()
    def score(Zq, Zo, te, fk, alone, sid=None):
        Zq = F.normalize(Zq, dim=-1); cos = float((Zq * Zo[te]).sum(-1).mean()); bm = torch.cat([(Zq[i:i + 2048] @ Zo.t()).max(-1).indices for i in range(0, len(Zq), 2048)])
        bv = torch.cat([(Zq[i:i + 2048] @ Zo.t()).max(-1).values for i in range(0, len(Zq), 2048)]); own = bm == te
        r = f"cos {cos:.2f} nn {float(own.float().mean()):.2f}" + (f" nn-span {float((sid[bm] == sid[te]).float().mean()):.2f}" if sid is not None else '')
        if alone and fk is not None:
            fv = (F.normalize(fk, dim=-1) @ Zo.t()).max(-1).values; ts = float(torch.quantile(fv, 1 - max(0.02, BF[0])))
            r += f" fam {float((own & (bv >= famt)).float().mean()):.2f} fam* {float((own & (bv >= ts)).float().mean()):.2f} (t* {ts:.2f}) false {float((fv >= famt).float().mean()):.2f}"
        return r
    for kind in ('alone', 'ctx'):
        sid = None
        if kind == 'alone':
            O = A['states'].float().to(dev); N = _mean_states(model, A['spans'], cap).float().to(dev)
            Fo = [x for x in (A.get('lookS'), A.get('neverS')) if x is not None]; Fo = torch.cat(Fo).float().to(dev) if Fo else None
            Fn = [_mean_states(model, A[k], cap) for k in ('look', 'never') if A.get(k)]; Fn = torch.cat(Fn).float().to(dev) if Fn else None
            if int(getattr(cfg, 'inf_radial_readout', 0)) and Fn is not None:   # kra209c RADIAL FAMILIARITY (no extra pass: N and Fn are computed above)
                try:
                    from platypus.inference.trunk_vc import _auc
                    nl9 = len(A['look']) if A.get('look') else 0; rf = N.norm(dim=-1).cpu().numpy(); rl = Fn[:nl9].norm(dim=-1).cpu().numpy(); rv = Fn[nl9:].norm(dim=-1).cpu().numpy()
                    f9 = lambda z: f"{float(z.mean()):.2f} (median {float(np.median(z)):.2f})" if len(z) else 'n/a'
                    out.append(f"  [RADIAL FAMILIARITY | visit {vis + 1}] (kra209c readout, no extra pass) raw state norm of span-alone reads: stored spans {f9(rf)} | "
                               f"look-alike spellings {f9(rl)}, AUC stored > look-alike {_auc(rf, rl):.2f} | invented never-read names {f9(rv)}, AUC stored > invented {_auc(rf, rv):.2f} "
                               f"(0.50 = the norm tells nothing; below 0.50 = familiar spans have the SMALLER norm)")
                except Exception as e9: out.append(f"  [RADIAL FAMILIARITY | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:200])
        else:
            C = A['ctx']; pos = {}; O = C['states'].float().to(dev); st = [None] * len(C['eps'])
            for k_, (si, x, t) in enumerate(C['eps']): pos.setdefault(si, []).append((k_, x, t))
            def fn(i, b, h, sp):
                cs = torch.cat([torch.zeros(1, h.shape[1], device=h.device), h.cumsum(0)])
                for k_, x, t in pos.get(i, []):
                    if t < h.shape[0]: st[k_] = ((cs[t + 1] - cs[x]) / (t + 1 - x)).float()
            _passes(model, C['txts'], cap, fn); ok = [k_ for k_ in range(len(st)) if st[k_] is not None]
            O = O[ok]; N = torch.stack([st[k_] for k_ in ok]).to(dev); Fo = Fn = None
            u9 = {}; sid = torch.tensor([u9.setdefault(C['span'][k_], len(u9)) for k_ in ok], device=dev)
        n = len(O); pm = torch.randperm(n, generator=g).to(dev); te = pm[:min(4000, n // 3)]; pool = pm[len(te):]
        if kind == 'alone' and Fo is not None:
            base = (white(O, 10 ** 6)(Fo) @ white(O, 10 ** 6)(O).t()).max(-1).values; BF[0] = float((base >= famt).float().mean())
            out.append(f"  [KEY DRIFT GRID | visit {vis + 1}] (kra164c) {n} span-alone anchors, {len(Fo)} look-alike / invented names; the OLD trunk's own false familiarity at {famt:g}: {float((base >= famt).float().mean()):.2f}")
        for k in (10 ** 6, 256, 64, 32):
            if k < 10 ** 6 and k >= O.shape[1]: continue
            f = white(O, k); Zo, Zn = f(O), f(N); fz = f(Fn) if Fn is not None else None; cells = []
            cells.append('none: ' + score(Zn[te], Zo, te, fz, kind == 'alone', sid))
            for nf in (1500, 6000, len(pool)):
                if nf > len(pool) or (nf < len(pool) and nf * 2 > len(pool) and nf != 1500): continue
                fi = pool[:nf]; M = ridge(Zn[fi], Zo[fi])
                cells.append(f'ridge {nf}: ' + score(Zn[te] @ M, Zo, te, fz @ M if fz is not None else None, kind == 'alone', sid))
            fi = pool; U_, _, Vt = torch.linalg.svd(Zn[fi].t() @ Zo[fi]); R = U_ @ Vt
            cells.append(f'rotation {len(fi)}: ' + score(Zn[te] @ R, Zo, te, fz @ R if fz is not None else None, kind == 'alone', sid))
            if int(getattr(cfg, 'inf_epi_drift_plato', 0)):                   # kra171b: centred rotation + scale, few and all anchors
                for nf in (1500, len(pool)):
                    pk = procr(Zn[pool[:nf]], Zo[pool[:nf]])
                    cells.append(f"PLATO (centred rotation + scale) {nf}: " + score(pk(Zn[te]), Zo, te, pk(fz) if fz is not None else None, kind == 'alone', sid))
            M = ridge(Zn[fi], Zo[fi]); U2, S2, V2 = torch.linalg.svd(M); r = min(64, M.shape[0]); Mr = (U2[:, :r] * S2[:r]) @ V2[:r]
            cells.append(f'rank-{r} ridge {len(fi)}: ' + score(Zn[te] @ Mr, Zo, te, fz @ Mr if fz is not None else None, kind == 'alone', sid))
            mp = mlp(Zn[fi], Zo[fi])
            cells.append(f'MLP {len(fi)}: ' + score(mp(Zn[te]), Zo, te, mp(fz) if fz is not None else None, kind == 'alone', sid))
            out.append(f"  [KEY DRIFT GRID | visit {vis + 1} | {'span alone (familiarity key)' if kind == 'alone' else 'span in its sentence (recall key)'} | whitened {min(k, O.shape[1])} of {O.shape[1]} dims] " + ' || '.join(cells))
    AP = _EPI.get('anc_prev')
    if AP is not None and int(getattr(cfg, 'inf_epi_drift_plato', 0)):         # kra171b CHAINED MAPS (Plato's Key's transitivity): spans anchored two sleeps
        try:                                                                   #   back (O2) AND last sleep (O1), re-read now (N): today -> last sleep -> two
            ix1 = {sp_: i for i, sp_ in enumerate(A['spans'])}; cm = [(ix1[sp_], j) for j, sp_ in enumerate(AP['spans']) if sp_ in ix1]   #   back, chained,
            if len(cm) >= 400:                                                 #   vs the direct map today -> two back; raw keys, held-out spans
                i1 = torch.tensor([a for a, b in cm]); i2 = torch.tensor([b for a, b in cm])
                O1 = F.normalize(A['states'][i1].float().to(dev), dim=-1); O2 = F.normalize(AP['states'][i2].float().to(dev), dim=-1)
                Nn = F.normalize(_mean_states(model, [A['spans'][a] for a, b in cm], cap).float().to(dev), dim=-1)
                pmc = torch.randperm(len(cm), generator=g).to(dev); tec = pmc[:len(cm) // 3]; frc = pmc[len(cm) // 3:]
                cl = []
                for nm9, fit9 in (('ridge', lambda X, Y: (lambda M_: (lambda Z: Z @ M_))(ridge(X, Y))), ('PLATO', procr)):
                    ma = fit9(Nn[frc], O1[frc]); mb = fit9(O1[frc], O2[frc]); mc = fit9(Nn[frc], O2[frc])
                    sc_ = lambda Zp: f"cos {float((F.normalize(Zp, dim=-1) * O2[tec]).sum(-1).mean()):.2f} nn {float(((F.normalize(Zp, dim=-1) @ O2.t()).argmax(-1) == tec).float().mean()):.2f}"
                    cl.append(f"{nm9}: CHAINED {sc_(mb(ma(Nn[tec])))} vs DIRECT {sc_(mc(Nn[tec]))}")
                cl.append(f"none: {float((Nn[tec] * O2[tec]).sum(-1).mean()):.2f} cos")
                out.append(f"  [KEY DRIFT GRID, CHAINED MAPS | visit {vis + 1}] (kra171b, Plato's Key transitivity) {len(cm)} spans anchored two sleeps back and last sleep, a third held out; "
                           f"today -> last sleep -> two back vs today -> two back: " + " | ".join(cl))
            else: out.append(f"  [KEY DRIFT GRID, CHAINED MAPS | visit {vis + 1}] too few spans anchored in both sleeps ({len(cm)})")
        except Exception as e9: out.append(f"  [KEY DRIFT GRID, CHAINED MAPS | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:200])
    out.append(f"  [KEY DRIFT GRID | visit {vis + 1}] {time.time() - t0:.0f}s (held-out {len(te)} anchors per key type; fam = own key nearest AND >= {famt:g}; fam* at the cut t* recalibrated after the map so that look-alikes / invented names pass as often as with the OLD trunk (at least 2%))")
    return out


def _reading_readout(model, cfg, fs, hf, tr, te, Rte, txts, Si, greedy, f2, cap, win, sets=None, RS=None, query=None):
    """kra163g READING FROM CONTEXT (evaluation; the teacher's facts find the TRUE source: a stored sentence holding the subject and the answer).
    (1) context decoding with the TRUE source before the question: the trunk's reading alone, retrieval perfect;
    (2) context decoding with the memory's recalled sentence, split by whether it holds the answer;
    (3) a LEARNED POINTER: attention from the question's last state over the context's byte states picks where the answer starts (trained on
        taught facts with their true source; the trunk frozen); the answer is the reader's name span starting there (else the bytes up to the
        next '.' or ','), exact match - no name list."""
    L0 = int(getattr(cfg, 'seq_len', 256)); dev = model.embed.weight.device
    from platypus.inference.closed_form import _ws_batch, _ws_run
    def src_of(e):
        A = str(e['A']).encode('latin-1', 'replace'); B = str(e['ans']).encode('latin-1', 'replace')
        for t in txts:
            if A in t and B in t: return t
        return None
    def fit(src, q, a):                                                        # the context cut to the window, answer kept inside it
        room = L0 - len(q) - len(a) - 6
        if room < 8: return None
        B = a[:-1].strip(); src = src[-room:]
        return (src, src.find(B)) if src.find(B) >= 0 else None
    TE = [(qa, e) for qa, e in zip(te, hf[:len(te)])]; TR = [(qa, e) for qa, e in zip(tr, fs[:len(tr)])][:800]
    te_src = [fit(src_of(e) or b'', *qa) if src_of(e) else None for qa, e in TE]
    rows1 = [(c[0] + b' ' + qa[0], qa[1]) for (qa, e), c in zip(TE, te_src) if c]
    true_dec = greedy(rows1, [(None, -1)] * len(rows1), False) if rows1 else []
    hold, nohold = [], []                                                      # (2) the memory's recalled sentence (contextual top episode)
    rh = []
    for (qa, e), r in zip(TE, Rte):
        if r[0] is None or r[4] < 0: continue
        c = txts[Si[r[4]]]; room = L0 - len(qa[0]) - len(qa[1]) - 6
        if room < 8: continue
        c = c[-room:]; rh.append(((c + b' ' + qa[0], qa[1]), qa[1][:-1].strip() in c, c, qa))
    dec_r = greedy([x[0] for x in rh], [(None, -1)] * len(rh), False) if rh else []
    for (row, h9, c, qa), o in zip(rh, dec_r): (hold if h9 else nohold).append(o)
    def feats(items):                                                          # trunk states of context + ' ' + question (no answer), frozen
        out = []
        for j0 in range(0, len(items), _ebs(model)):
            it = items[j0:j0 + _ebs(model)]; X, M = _ws_batch(model, [c + b' ' + q + b' ' for c, q in it])
            with torch.no_grad(): _ws_run(model, X, 0)
            H = cap['h'].float()
            for i, (c, q) in enumerate(it):
                lq = min(len(c) + 1 + len(q) - 1, H.shape[1] - 1); out.append((H[i, lq].detach(), H[i, :min(len(c), H.shape[1])].detach()))
        return out
    trc = []
    for qa, e in TR:
        s0 = src_of(e)
        if not s0: continue
        c = fit(s0, *qa)
        if c: trc.append((c[0], qa[0], c[1]))
    if len(trc) < 16: return f"too few taught facts with a source ({len(trc)})"
    Ftr = feats([(c, q) for c, q, p in trc]); d = Ftr[0][0].shape[0]
    g = torch.Generator().manual_seed(int(cfg.seed) + 4242); Wq = torch.nn.Linear(d, 64).to(dev); Wk = torch.nn.Linear(d, 64).to(dev)
    with torch.no_grad():
        for W_ in (Wq, Wk): W_.weight.copy_(torch.randn(W_.weight.shape, generator=g).to(dev) * d ** -0.5)
    opt = torch.optim.Adam(list(Wq.parameters()) + list(Wk.parameters()), lr=3e-3)
    def scores(fq, fk): return (Wk(fk) @ Wq(fq)) / 8.0
    lt = float('nan')
    for st in range(400):
        bi = torch.randint(0, len(trc), (min(32, len(trc)),), generator=g).tolist(); loss = 0.0
        for i in bi:
            fq, fk = Ftr[i]; p = trc[i][2]
            if p >= fk.shape[0]: continue
            loss = loss + F.cross_entropy(scores(fq, fk)[None], torch.tensor([p], device=dev))
        loss = loss / len(bi); opt.zero_grad(); loss.backward(); opt.step(); lt = float(loss)
    def extract(c, p):
        for x, t in _wspans(c, len(c), 'names', win):
            if x == p: return c[x:t + 1]
        e9 = p
        while e9 < len(c) and c[e9] not in b'.,;': e9 += 1
        return c[p:e9].strip()
    def point(items):                                                          # items: (context, question, answer bytes) -> right / pointer at start
        F9 = feats([(c, q) for c, q, a in items]); ok, at = [], []
        with torch.no_grad():
            for (c, q, a), (fq, fk) in zip(items, F9):
                p = int(scores(fq, fk).argmax()); B = a[:-1].strip(); ok.append(extract(c, p) == B); at.append(c.find(B) == p)
        return ok, at
    with torch.no_grad(): tr_at = [int(scores(fq, fk).argmax()) == p for (fq, fk), (c, q, p) in zip(Ftr, trc)]
    te_true = [(c[0], qa[0], qa[1]) for (qa, e), c in zip(TE, te_src) if c]
    pt_true, pa_true = point(te_true) if te_true else ([], [])
    pt_rec, pa_rec = point([(c, qa[0], qa[1]) for row, h9, c, qa in rh]) if rh else ([], [])
    pt_rec_h = [o for o, x in zip(pt_rec, rh) if x[1]]
    extra = []                                                                 # kra163h VALIDATION: unfamiliar question wordings, two steps
    if sets and RS:
        from platypus.inference.namemem import _NM_PARA
        for k9, v9 in sets.items():
            if not v9 or k9 not in RS: continue
            ev9 = [e for e in hf[:300] if (k9 != 'paraphrased relation' or e['r'] in _NM_PARA)][:len(v9)]
            rec9, tru9 = [], []
            for (q, a), r, e in zip(v9, RS[k9], ev9):
                room = L0 - len(q) - len(a) - 6
                if room < 8: continue
                if r[0] is not None and r[4] >= 0: rec9.append((_ctx_of(r, txts, Si)[-room:], q, a))
                s0 = src_of(e); c0 = fit(s0, q, a) if s0 else None
                if c0: tru9.append((c0[0], q, a))
            pr9 = point(rec9)[0] if rec9 else []; pt9 = point(tru9)[0] if tru9 else []
            extra.append(f"{k9}: pointer on the RECALLED sentence {f2(pr9)} (n {len(rec9)} read of {len(v9)}), on the TRUE source {f2(pt9)}")
    if query is not None:
        byA = {}
        for e in fs + hf: byA.setdefault(e['A'], []).append(e)
        heldA = {(e['A'], e['r']) for e in hf}; ch = []
        for e1 in fs + hf:
            for e2 in byA.get(e1['ans'], []):
                if e2['ans'] != e1['A']: ch.append((e1, e2))
        rs9 = np.random.RandomState(int(cfg.seed) + 9898); ch = [ch[i] for i in rs9.permutation(len(ch))[:300]] if ch else []
        def hop(qs):                                                           # recall + point -> answer bytes (None where the memory abstains)
            hk_h = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))   # 27 Dec kra186 FIX: the passes read cap['h'];
            try: return _hop(qs)                                               #   called later (the combined answer), the readout's hook was gone -> stale
            finally: hk_h.remove()                                             #   states (GPU kra182 visit 3: IndexError, index 4 out of bounds for size 4)
        def _hop(qs):
            with torch.no_grad(): R = query(qs)
            items, idx = [], []
            for i, (q, r) in enumerate(zip(qs, R)):
                if r[0] is None or r[4] < 0: continue
                room = L0 - len(q) - 40
                if room < 8: continue
                for c9 in _sents_of(r, txts, Si): items.append((c9[-room:], q)); idx.append(i)
            ans = [None] * len(qs); best = {}
            if items:
                F9 = feats(items)
                with torch.no_grad():
                    for (c, q), (fq, fk), i in zip(items, F9, idx):            # kra165d: separate reading - the most confident sentence wins
                        sc = scores(fq, fk); m9 = float(sc.max())
                        if i not in best or m9 > best[i][0]: best[i] = (m9, c, int(sc.argmax()))
                for i, (m9, c, p9) in best.items(): ans[i] = extract(c, p9)
            return ans
        _EPI['hop2'] = hop                                                      # kra182: the memory's recall -> point step, for the combined answer's MEMORY tier
        if ch:
            q1 = [(f"{a['A']} {a['r']} ").encode('latin-1', 'replace') for a, b in ch]; a1 = hop(q1)
            q2 = [(x + b' ' + str(b['r']).encode('latin-1', 'replace') + b' ') if x else b'' for x, (a, b) in zip(a1, ch)]
            keep = [i for i, x in enumerate(q2) if x]; a2 = [None] * len(ch)
            if keep:
                for i, x in zip(keep, hop([q2[i] for i in keep])): a2[i] = x
            kinds = {}
            for (a, b), x1, x2 in zip(ch, a1, a2):
                k = ('H' if (a['A'], a['r']) in heldA else 'T') + ('H' if (b['A'], b['r']) in heldA else 'T')
                kinds.setdefault(k, []).append((x1 == str(a['ans']).encode('latin-1', 'replace'), x2 == str(b['ans']).encode('latin-1', 'replace')))
            extra.append("TWO STEPS recall -> point -> recall -> point (no name list; T taught, H only read): " +
                         "; ".join(f"{k} {f2([y for x, y in v])} (hop 1 {f2([x for x, y in v])}, n {len(v)})" for k, v in sorted(kinds.items())))
            if int(getattr(cfg, 'inf_epi_twostep_beam', 0)) and _EPI.get('ptr') is not None:   # kra171 TWO STEPS, BEAM (readout): through the MAIN pointer path
                try:                                                           #   (joint scoring), hop 1's top k answers each ask hop 2; final answers
                    KB = int(getattr(cfg, 'inf_epi_twostep_beam', 3))          #   scored p1 x p2, summed by string - vs the top-1 hand-off, same chains
                    def hopk(qs_):
                        with torch.no_grad(): R_ = query(qs_)
                        a_ = _ptr_answer(model, cfg, qs_, R_, txts, Si, cap, win); tk_ = list(_EPI.get('topk') or [None] * len(qs_))
                        return [(t if t else ([(x, 1.0)] if x else [])) for x, t in zip(a_, tk_)]
                    r2s = [str(b['r']).encode('latin-1', 'replace') for a, b in ch]; K1 = hopk(q1)
                    flat = [(i, a, p) for i, L in enumerate(K1) for a, p in L[:KB]]; q2f = [a + b' ' + r2s[i] + b' ' for i, a, p in flat]
                    K2 = hopk(q2f) if q2f else []; scB = [dict() for _ in ch]; first = {}
                    for (i, a, p), L2 in zip(flat, K2):
                        if i not in first: first[i] = L2[0][0] if L2 else None
                        for a2, p2 in L2[:KB]:
                            k9 = _sq_norm(a2); v9 = scB[i].get(k9, (0.0, a2)); scB[i][k9] = (v9[0] + p * p2, v9[1])
                    kindsB = {}
                    for i, (a, b) in enumerate(ch):
                        gold = str(b['ans']).encode('latin-1', 'replace'); k = ('H' if (a['A'], a['r']) in heldA else 'T') + ('H' if (b['A'], b['r']) in heldA else 'T')
                        bm = max(scB[i].values(), key=lambda v: v[0])[1] if scB[i] else None
                        kindsB.setdefault(k, []).append((first.get(i) == gold, bm == gold))
                    extra.append(f"TWO STEPS, BEAM (kra171; the main pointer path): top-1 hand-off -> beam of {KB}: " +
                                 "; ".join(f"{k} {f2([x for x, y in v])} -> {f2([y for x, y in v])} (n {len(v)})" for k, v in sorted(kindsB.items())))
                except Exception as e9: extra.append(f"TWO STEPS, BEAM failed: {type(e9).__name__}: {e9}"[:200])
    return (f"held-back (n {len(TE)}): TRUE SOURCE before the question (retrieval perfect; n {len(rows1)}) - trunk decodes {f2(true_dec)} || "
            f"the memory's RECALLED sentence (n {len(rh)}): holds the answer {f2([x[1] for x in rh])}; trunk decodes {f2(hold)} where it holds the answer, {f2(nohold)} where not || "
            f"LEARNED POINTER (attention from the question over the context bytes; trained on {len(trc)} taught facts with their source, loss {lt:.2f}, "
            f"taught start found {f2(tr_at)}): held-back TRUE SOURCE right {f2(pt_true)} (start found {f2(pa_true)}); RECALLED sentence right {f2(pt_rec)} "
            f"(where it holds the answer {f2(pt_rec_h)})" + ("".join(" || " + x for x in extra)))


def _selfteach(model, cfg, query, txts, Si, cap, win, EX9, RTs, vis, S_=None):
    """kra166 SELF-TEACHING AND GRADUATION (inf_epi_selfteach): in each sleep the model quizzes itself on facts it has only READ - a cloze from
    a stored sentence's first byte-reader name span to a later one - through its own memory path (recall -> pointer). Answers the memory gets
    right (checked against the stored sentence) become PRACTICE ROWS for the trunk's next wake. A fact the trunk answers ALONE (store off) in
    inf_epi_selfteach_grad sleeps running GRADUATES: no more rows. Held-back readout items are excluded.
    kra166b: THREE GROUPS by hash - P (practised when the memory answers right), R (RANDOM PRACTICE: practised every sleep whatever the memory
    says - the control for 'the memory teaches' vs plain rehearsal) and C (never practised); SHIFTED WORDINGS (trunk alone with another stored
    sentence before the question, and with the question's first unit dropped); RELEASE (inf_epi_selfteach_release): a graduated fact's sentence
    leaves the episodic memory (its store item flagged, the store itself unchanged)."""
    import random as _r, zlib as _z
    from platypus.inference.closed_form import _ws_batch, _ws_run, _XDG
    t0 = time.time(); n_new = int(getattr(cfg, 'inf_epi_selfteach_n', 300)); capn = int(getattr(cfg, 'inf_epi_selfteach_cap', 900))
    G = int(getattr(cfg, 'inf_epi_selfteach_grad', 2)); L0 = int(getattr(cfg, 'seq_len', 256)); slot = int(_XDG.get('cur') or 0)
    rel_on = int(getattr(cfg, 'inf_epi_selfteach_release', 0)) and S_ is not None
    ST = _EPI.setdefault('stq', {}); rs = _r.Random(int(cfg.seed) + 6161 + vis)
    srcb = b'\n'.join(bytes(it[2]) for it in RTs if len(it) > 2 and it[2])
    have = {}
    for i9 in rs.sample(range(len(txts)), min(len(txts), 6 * n_new)):
        if len(have) >= n_new: break
        b = bytes(txts[i9])
        if len(b) < 24 or (srcb and b[:48] in srcb): continue
        sp = _wspans(b, len(b), 'names', win)
        if len(sp) < 2: continue
        k = rs.randrange(1, len(sp)); x0 = sp[0][0]; x, t = sp[k]; a = b[x:t + 1]; q = b[x0:x]
        if len(q) < 8 or len(a) < 3 or a in EX9 or b[sp[0][0]:sp[0][1] + 1] in EX9: continue
        q = q[-max(8, L0 - len(a) - 48):]; key = (q, a)
        if key in ST or key in have: continue
        have[key] = (b, b[sp[0][1] + 1:x].lstrip())
    for key, (b, qd) in have.items():
        h = _z.crc32(key[0] + b'|' + key[1]) % 3
        ST[key] = {'grp': 'PRC'[h], 'run': 0, 'grad': False, 'row': False, 'seen': 0, 'mem': 0, 'tr0': None, 'src': b, 'qd': qd, 'rel': False, 'mem0': None}
    if len(ST) > capn:                                                         # kra171 RELEASE RE-QUIZ FIX: released facts are never trimmed (the oldest
        for key in [k9 for k9 in list(ST) if not ST[k9]['rel']][:len(ST) - capn]: del ST[key]   #   go first, so kra168d's released facts were dropped before any re-quiz: n 0)
    keys = list(ST); qs = [k[0] for k in keys]; an_ = [k[1] for k in keys]
    if not keys: return f"  [SELF-TEACHING | visit {vis + 1}] (kra166b) no facts to quiz"
    hk = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
    try:
        with torch.no_grad(): R = query(qs)
        mem = _ptr_answer(model, cfg, qs, R, txts, Si, cap, win)
    finally: hk.remove()
    mok = [m is not None and _sq_norm(m) == _sq_norm(a) for m, a in zip(mem, an_)]
    def alone(pairs):                                                          # the trunk ALONE (store off): every answer byte its top prediction
        out = []
        with torch.no_grad():
            for j in range(0, len(pairs), 32):
                bt = pairs[j:j + 32]; X, _ = _ws_batch(model, [q + a for q, a in bt]); lg = _ws_run(model, X, slot)
                for r9, (q, a) in enumerate(bt):
                    p0 = len(q) - 1; n_ = len(a)
                    out.append(bool(p0 >= 0 and p0 + n_ <= lg.shape[1] and bool((lg[r9, p0:p0 + n_].argmax(-1) == X[r9, p0 + 1:p0 + 1 + n_]).all())))
        return out
    tok = alone(list(zip(qs, an_)))
    m = lambda v: f"{np.mean(v):.2f}" if len(v) else 'n/a'
    def grp_now(g, cond=lambda e: True):                                       # facts quizzed before (not new), in group g
        ix = [i for i, k in enumerate(keys) if ST[k]['grp'] == g and ST[k]['seen'] and cond(ST[k])]
        return ix, [tok[i] for i in ix], [ST[keys[i]]['tr0'] for i in ix if ST[keys[i]]['tr0'] is not None]
    Pi, Pn, P0 = grp_now('P', lambda e: e['mem']); Ri, Rn, R0 = grp_now('R'); Ci, Cn, C0 = grp_now('C', lambda e: e['mem'])
    Rm = [tok[i] for i in Ri if ST[keys[i]]['mem0']]; Rw = [tok[i] for i in Ri if ST[keys[i]]['mem0'] is False]
    # SHIFTED WORDINGS (trunk alone) for facts quizzed before
    sh = ''
    try:
        old = Pi + Ri + Ci
        if old:
            oth = [bytes(txts[rs.randrange(len(txts))]) for _ in old]
            v1 = alone([(((o[:80].rstrip() + b' ') + keys[i][0])[-max(8, L0 - len(keys[i][1]) - 48):], keys[i][1]) for i, o in zip(old, oth)])
            v2i = [i for i in old if len(ST[keys[i]]['qd']) >= 6]; v2 = alone([(ST[keys[i]]['qd'], keys[i][1]) for i in v2i])
            g1 = lambda g: [v for i, v in zip(old, v1) if ST[keys[i]]['grp'] == g]; g2 = lambda g: [v for i, v in zip(v2i, v2) if ST[keys[i]]['grp'] == g]
            sh = (f" || SHIFTED WORDINGS (trunk alone): another stored sentence before the question: P {m(g1('P'))} R {m(g1('R'))} C {m(g1('C'))} | "
                  f"first unit dropped: P {m(g2('P'))} R {m(g2('R'))} C {m(g2('C'))}")
    except Exception as e9: sh = f" || SHIFTED WORDINGS failed: {type(e9).__name__}: {e9}"[:200]
    newg = 0; rows = []; nP = nR = 0; rel_now = []
    for k, mo, to in zip(keys, mok, tok):
        e = ST[k]
        if e['seen'] == 0: e['tr0'] = to; e['mem0'] = bool(mo)
        e['seen'] += 1; e['mem'] = int(mo); e['run'] = e['run'] + 1 if to else 0
        if not e['grad'] and e['run'] >= G:
            e['grad'] = True; newg += 1
        if rel_on and e['grad'] and not e['rel'] and e['run'] >= max(G, int(getattr(cfg, 'inf_epi_selfteach_release_grad', G))): rel_now.append(k)   # kra168d: release needs more sleeps running
        e['row'] = bool(not e['grad'] and ((e['grp'] == 'P' and mo) or e['grp'] == 'R'))
        if e['row']:
            rows.append((k[0], k[1], slot)); nP += e['grp'] == 'P'; nR += e['grp'] == 'R'
    nrel = 0
    if rel_now:                                                                # RELEASE: the graduated fact's sentence leaves the episodic memory
        want = {bytes(ST[k]['src'])[:240] for k in rel_now}
        for x9 in S_.get('it', []):
            if not x9.get('epirel') and _sb(x9) in want: x9['epirel'] = True; nrel += 1
        for k in rel_now: ST[k]['rel'] = True
    model.__dict__['_selft'] = rows
    rl = [tok[i] for i, k in enumerate(keys) if ST[k]['rel'] and k not in rel_now]
    gc = {g: sum(1 for e in ST.values() if e['grad'] and e['grp'] == g) for g in 'PRC'}; nn = {g: sum(1 for e in ST.values() if e['grp'] == g) for g in 'PRC'}
    return (f"  [SELF-TEACHING | visit {vis + 1}] (kra166b) {len(keys)} facts it has only read quizzed through its own memory ({len(have)} new; "
            f"held-back readout items excluded): MEMORY right {m(mok)} | trunk ALONE right {m(tok)} || TESTING EFFECT (trunk alone, now vs when first "
            f"quizzed): P practised when the memory is right {m(Pn)} (was {m(P0)}, n {len(Pn)}) | R RANDOM PRACTICE {m(Rn)} (was {m(R0)}, n {len(Rn)}; "
            f"memory right at first {m(Rm)} n {len(Rm)}, wrong {m(Rw)} n {len(Rw)}) | C control, memory right {m(Cn)} (was {m(C0)}, n {len(Cn)}){sh} || "
            f"GRADUATED (trunk alone right {G} sleeps running): P {gc['P']} of {nn['P']}, R {gc['R']} of {nn['R']}, C {gc['C']} of {nn['C']} ({newg} this sleep)"
            + (f" || RELEASED from the memory: {len(rel_now)} facts this sleep ({nrel} store items), {sum(1 for e in ST.values() if e['rel'])} in all; released "
               f"earlier, trunk alone now {m(rl)} (n {len(rl)})" if rel_on else '')
            + f" || next wake: {len(rows)} practice rows (P {nP}, R {nR}), {int(getattr(cfg, 'inf_epi_selfteach_rows', 8))} a question-row step, weight "
            f"{float(getattr(cfg, 'inf_epi_selfteach_w', 0.5))} [{time.time() - t0:.0f}s]")

def epi_readout(model, cfg, S_, fs, hf, NRn, vis):
    """build the episodic memory from stored sentences, fit the adapter on taught facts, report held-back recall through the trunk"""
    t0 = time.time(); dev = next(model.parameters()).device; hks = []
    if int(getattr(cfg, 'inf_epi_hop2_free', 0)): _EPI.pop('hop2', None); _EPI.pop('hop2_vis', None)   # 27 Dec kra189 MEMORY: the two-step tier's closure held the LAST
    _EPI['fast'] = bool(int(getattr(cfg, 'inf_epi_fast', 0))); _EPI['fast2'] = bool(int(getattr(cfg, 'inf_epi_query_fast2', 0))); TM9 = [('start', time.time())] if int(getattr(cfg, 'inf_epi_timing', 0)) else None   # kra177
    def mk9(k):
        if TM9 is not None:
            if torch.cuda.is_available(): torch.cuda.synchronize()            # kra179: timing only - charge queued GPU work to the stage that queued it
            TM9.append((k, time.time()))
    _EPI['sep'] = bool(int(getattr(cfg, 'inf_epi_recall_sep', 0))); _EPI['mix'] = bool(int(getattr(cfg, 'inf_epi_ptr_mix', 0))); _EPI['tend'] = bool(int(getattr(cfg, 'inf_epi_trunk_end_pick', 0)))   # kra170 MIXTURE JOINT SCORING; kra173 TRUNK END PICK
    _EPI['bil0'] = not bool(int(getattr(cfg, 'inf_epi_ptr_bil', 1))); _EPI['subj_gate'] = bool(int(getattr(cfg, 'inf_epi_ptr_subj_gate', 0)))   # kra172           # kra171c ALIGNMENT-ONLY POINTER (GPU kra170: bilinear off 0.63 / 0.54 vs 0.59 / 0.50)
    try:
        from platypus.inference.closed_form import _ws_batch, _ws_run
        n9 = int(getattr(cfg, 'inf_epi_n', 30000)); win = int(getattr(cfg, 'inf_epi_win', 6)); mode = str(getattr(cfg, 'inf_epi_write', 'wordend'))
        cmax = int(getattr(cfg, 'inf_epi_cmax', 64)); tau = float(getattr(cfg, 'inf_epi_tau', 0.02)); famt = float(getattr(cfg, 'inf_epi_fam', 0.95))
        vf = float(getattr(cfg, 'inf_epi_vf', 1.0))
        it_all = [x9 for x9 in S_.get('it', []) if x9.get('k') != 'inf' and not int(x9.get('dep', 0) or 0) and not x9.get('gone') and not x9.get('epirel')]   # kra166b: released facts leave the episodic memory
        cap = {}; hks.append(model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach())))
        pers9 = mode == str(getattr(cfg, 'inf_epi_persist_mode', 'names'))
        if pers9 and _EPI.get('wq'):
            try:
                for l9 in _wake_readout(model, cfg, vis): print(l9, flush=True)
            except Exception as e9: print(f"  [MEMORY AFTER THE WAKE | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
            _EPI['wq'] = None
        if pers9 and int(getattr(cfg, 'inf_epi_drift_readout', 0)):
            try:
                dr9 = _drift_readout(model, cfg, cap, vis)
                if dr9: print(dr9, flush=True)
                if int(getattr(cfg, 'inf_epi_drift_grid', 0)):
                    for l9 in _drift_grid(model, cfg, cap, vis): print(l9, flush=True)
            except Exception as e9: print(f"  [KEY DRIFT | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
        if pers9 and int(getattr(cfg, 'inf_surp_bound_readout', 0)):       # kra209c SURPRISE BOUNDARIES (readout only)
            try:
                from platypus.inference.trunk_vc import surprise_boundary_report
                l9 = surprise_boundary_report(model, cfg, [x9.get('s') for x9 in it_all[-4000:] if x9.get('s')], vis, win=win)
                if l9: print(l9, flush=True)
            except Exception as e9: print(f"  [SURPRISE BOUNDARIES | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
        keep9 = str(getattr(cfg, 'inf_epi_retain', 'recent')); ret9 = ''
        if keep9 == 'gainneed' and len(it_all) > n9: it9, ret9 = _keep_gainneed(model, cfg, it_all, n9, win, cap, vis, hf)
        else: it9 = it_all[-n9:]
        mk9('retention (incl. readouts before it)')
        txts = [b for b in (_sb(x9) for x9 in it9) if len(b) > win + 2]
        if len(txts) < 50: print(f"  [EPISODIC MEMORY | visit {vis + 1}] too few stored sentences ({len(txts)})", flush=True); return
        if ret9: print(ret9, flush=True)
        XT9 = []
        Kr, Vr, Wb, Si, Es = [], [], [], [], []                                # raw keys, values, span bytes, sentence index, span surprise per episode
        def ep(i, b, h, sp):                                                   # kra159b: one episode per word / unit SPAN (key = its mean state)
            Le = h.shape[0]
            if Le <= 3: return
            cs = torch.cat([torch.zeros(1, h.shape[1], device=h.device), h.cumsum(0)]); sx = _wspans(b, Le, mode, win)
            if not sx: return
            xx = torch.tensor([x for x, t in sx], device=h.device); tt = torch.tensor([t for x, t in sx], device=h.device); hi = (tt + 33).clamp(max=Le)
            Kr.append(((cs[tt + 1] - cs[xx]) / (tt + 1 - xx)[:, None].float()).half().cpu())
            v = (cs[hi] - cs[tt + 1]) / (hi - tt - 1).clamp(min=1)[:, None].float(); v = torch.where((hi - tt - 1)[:, None] > 0, v, h[tt])
            Vr.append(v.half().cpu()); Wb.extend(bytes(b[x:t + 1]) for x, t in sx); Si.extend([i] * len(sx)); XT9.extend(sx)
            Es.extend(float(sp[max(1, x) - 1:t].mean()) if t >= max(1, x) else 0.0 for x, t in sx)   # kra159d: the trunk's surprise at the span
        if _EPI.get('fast'):                                                   # kra177 FAST EPISODES: the same keys, values, spans and span surprise, computed for a
            R9 = [None] * len(txts)                                            #   whole batch at once (one copy to the CPU per batch, not per sentence and span)
            def ep_b(ix, bb, h, sp, Le):
                rows, xs, ts, his, per = [], [], [], [], []
                for k, (i, b, le) in enumerate(zip(ix, bb, Le)):
                    if le <= 3: continue
                    sx = _wspans(b, le, mode, win)
                    if not sx: continue
                    per.append((i, sx))
                    for x, t in sx: rows.append(k); xs.append(x); ts.append(t); his.append(min(t + 33, le))
                if not rows: return
                dv = h.device; r_ = torch.tensor(rows, device=dv); x_ = torch.tensor(xs, device=dv); t_ = torch.tensor(ts, device=dv); hi_ = torch.tensor(his, device=dv)
                cs = torch.cat([torch.zeros(h.shape[0], 1, h.shape[2], device=dv), h.cumsum(1)], 1); csp = torch.cat([torch.zeros(sp.shape[0], 1, device=dv), sp.cumsum(1)], 1)
                K_ = (cs[r_, t_ + 1] - cs[r_, x_]) / (t_ + 1 - x_)[:, None].float()
                vd = hi_ - t_ - 1; V_ = (cs[r_, hi_] - cs[r_, t_ + 1]) / vd.clamp(min=1)[:, None].float(); V_ = torch.where(vd[:, None] > 0, V_, h[r_, t_])
                a_ = x_.clamp(min=1) - 1; E_ = torch.where(t_ >= x_.clamp(min=1), (csp[r_, t_] - csp[r_, a_]) / (t_ - a_).clamp(min=1).float(), torch.zeros_like(t_, dtype=torch.float))
                Kc = K_.half().cpu(); Vc = V_.half().cpu(); El = E_.tolist(); o = 0
                for i, sx in per: n = len(sx); R9[i] = (Kc[o:o + n], Vc[o:o + n], sx, El[o:o + n]); o += n
            _passes_fast(model, txts, cap, ep_b)
            for i, rr in enumerate(R9):                                        # the old order: sentence by sentence
                if rr is None: continue
                Kr.append(rr[0]); Vr.append(rr[1]); Wb.extend(bytes(txts[i][x:t + 1]) for x, t in rr[2]); Si.extend([i] * len(rr[2])); XT9.extend(rr[2]); Es.extend(rr[3])
            del R9
        else: _passes(model, txts, cap, ep)
        mk9('spans + trunk pass over the stored sentences')
        if not Kr or sum(len(k) for k in Kr) < 200: print(f"  [EPISODIC MEMORY | visit {vis + 1}] too few episodes", flush=True); return
        lxw9 = float(getattr(cfg, 'inf_epi_recall_lex', 0.0)); LX9 = None; _EPI['join'] = bool(int(getattr(cfg, 'inf_epi_ans_join', 0))); _EPI['join_rare'] = bool(int(getattr(cfg, 'inf_epi_ans_join_rare', 0))); _EPI['learned_sep'] = bool(int(getattr(cfg, 'inf_epi_ans_learned_sep', 0))); _EPI['blob'] = (b'\n'.join(bytes(t9) for t9 in txts) if (int(getattr(cfg, 'inf_epi_ans_join_rec', 0)) or int(getattr(cfg, 'inf_epi_ans_unit', 0))) else None); _EPI['tokstart'] = bool(int(getattr(cfg, 'inf_epi_ptr_tokstart', 0))); _EPI['qtime'] = bool(int(getattr(cfg, 'inf_epi_qtime', 0))); _EPI['unit'] = bool(int(getattr(cfg, 'inf_epi_ans_unit', 0))); _EPI['nstart'] = bool(int(getattr(cfg, 'inf_epi_ptr_nstart', 0))); _EPI['lat_nostart'] = bool(int(getattr(cfg, 'inf_epi_lattice_nostart', 0))); _EPI['joint'] = bool(int(getattr(cfg, 'inf_epi_ptr_joint', 0))); _EPI['al_subj'] = bool(int(getattr(cfg, 'inf_epi_ptr_align_subj', 0))); _EPI['wide'] = bool(int(getattr(cfg, 'inf_epi_ptr_wide', 0))); _EPI['sep'] = bool(int(getattr(cfg, 'inf_epi_recall_sep', 0))) or _EPI.get('sep', False); _EPI['joint_k'] = int(getattr(cfg, 'inf_epi_ptr_joint_k', 8)); _EPI['win'] = win
        if lxw9 > 0:                                                           # kra165m hybrid recall: the byte-token index of the stored sentences
            try: LX9 = _lex_index(txts, Si)
            except Exception as e9: print(f"  [EPISODIC MEMORY | visit {vis + 1}] lexical index failed: {type(e9).__name__}: {e9}"[:300], flush=True)
        _EPI['lat'] = None
        if int(getattr(cfg, 'inf_epi_lattice', 0)):                            # kra165t LEARNED START SHORTLIST + END CHOOSER (swapped self-made items)
            try:
                tl9 = time.time(); LXl = LX9 if LX9 is not None else _lex_index(txts, Si)
                if LXl is None: print(f"  [ANSWER LATTICE | visit {vis + 1}] no byte reader yet: off this sleep", flush=True)
                else:
                    ml9 = _lat_fit(cfg, txts, LXl, win, int(cfg.seed) + 7717 + vis, excl=set(str(e.get('A', '')).encode('latin-1', 'replace') for e in (hf or [])[:300] if e.get('A')), ans=[str(e.get('A', '')).encode('latin-1', 'replace') for e in (fs or [])[:400] if e.get('A')])
                    print(f"  [ANSWER LATTICE | visit {vis + 1}] (kra165t inf_epi_lattice) {ml9}; start shortlist top {int(getattr(cfg, 'inf_epi_lattice_k', 8))}, end chooser over 1-6 tokens [{time.time() - tl9:.0f}s]", flush=True)
            except Exception as e9: _EPI['lat'] = None; print(f"  [ANSWER LATTICE | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
        mk9('lexical index / lattice'); Kr = torch.cat(Kr).float(); Vr = torch.cat(Vr).float()
        uw = sorted(set(Wb)); wix = {w: i for i, w in enumerate(uw)}; Wi = torch.tensor([wix[w] for w in Wb])
        Cr = _mean_states(model, uw, cap); mk9('distinct windows re-read')    # SECOND KEY: each distinct window re-read alone
        if pers9 and int(getattr(cfg, 'inf_epi_drift_readout', 0)):          # kra163i: anchors for the next sleep's KEY DRIFT readout
            grid9 = int(getattr(cfg, 'inf_epi_drift_grid', 0)); na9 = int(getattr(cfg, 'inf_epi_drift_anchors', 24000)) if grid9 else 3000
            ga9 = torch.Generator().manual_seed(99 + vis); ia9 = torch.randperm(len(uw), generator=ga9)[:na9].tolist()
            if _EPI.get('anc') and int(getattr(cfg, 'inf_epi_drift_plato', 0)): _EPI['anc_prev'] = {'spans': _EPI['anc']['spans'], 'states': _EPI['anc']['states']}   # kra171b: two sleeps back, for the CHAINED maps
            _EPI['anc'] = {'spans': [uw[i] for i in ia9], 'states': Cr[ia9].half()}
            if grid9:                                                          # kra164c DRIFT GRID anchors: contextual keys (span in its sentence)
                try:                                                           #   and look-alike spellings / invented names read by THIS trunk
                    ie9 = torch.randperm(len(Kr), generator=ga9)[:min(na9, len(Kr))]; ss9 = sorted({Si[int(e)] for e in ie9})
                    sl9 = {s_: k_ for k_, s_ in enumerate(ss9)}
                    _EPI['anc']['ctx'] = {'txts': [txts[s_] for s_ in ss9], 'eps': [(sl9[Si[int(e)]],) + tuple(XT9[int(e)]) for e in ie9],
                                          'span': [Wb[int(e)] for e in ie9], 'states': Kr[ie9].half()}
                    lk9, nv9 = _drift_fakes(_EPI['anc']['spans'], set(uw), 99 + vis)
                    _EPI['anc']['look'] = lk9; _EPI['anc']['lookS'] = _mean_states(model, lk9, cap).half() if lk9 else None
                    _EPI['anc']['never'] = nv9; _EPI['anc']['neverS'] = _mean_states(model, nv9, cap).half() if nv9 else None
                except Exception as e9: print(f"  [KEY DRIFT GRID] anchor capture failed: {type(e9).__name__}: {e9}"[:200], flush=True)
        cnt = torch.bincount(Wi, minlength=len(uw))
        fK, dk = _whiten(Kr, vf); fV, dv = _whiten(Vr, vf); fC, dc = _whiten(Cr, vf)
        K0 = fK(Kr); Vz = fV(Vr); Cz = fC(Cr)
        RK9 = None
        if pers9 and int(getattr(cfg, 'inf_epi_realign', 0)) and int(getattr(cfg, 'inf_epi_realign_recall', 0)):   # kra165c: contextual anchors for the
            gk9 = torch.Generator().manual_seed(88 + vis); ek9 = torch.randperm(len(Kr), generator=gk9)[:min(int(getattr(cfg, 'inf_epi_realign_n', 1500)), len(Kr))]   #   recall map
            ss8 = sorted({Si[int(e)] for e in ek9}); sl8 = {s_: k_ for k_, s_ in enumerate(ss8)}
            RK9 = {'txts': [txts[s_] for s_ in ss8], 'eps': [(sl8[Si[int(e)]],) + tuple(XT9[int(e)]) for e in ek9], 'old': Kr[ek9].float()}
        del Kr, Vr
        # KEY MAP: InfoNCE over windows that recur 2..cmax times in different sentences (byte identity as a training signal only)
        order = torch.argsort(Wi); starts = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)])
        okw = torch.nonzero((cnt >= 2) & (cnt <= cmax)).squeeze(1)
        Wk = torch.nn.Linear(dk, dk); torch.nn.init.eye_(Wk.weight); torch.nn.init.zeros_(Wk.bias); nce = float('nan')
        if len(okw) >= 32:
            g = torch.Generator().manual_seed(int(cfg.seed) + 9191 + vis); opt = torch.optim.Adam(Wk.parameters(), lr=1e-3)
            for st in range(int(getattr(cfg, 'inf_epi_steps', 600))):
                w_ = okw[torch.randperm(len(okw), generator=g)[:256]]; s_ = starts[w_]; c_ = cnt[w_]
                ra = (torch.rand(len(w_), generator=g) * c_).long(); rb = (ra + 1 + (torch.rand(len(w_), generator=g) * (c_ - 1)).long()) % c_
                a_ = order[s_ + ra]; b_ = order[s_ + rb]
                za = F.normalize(Wk(K0[a_]), dim=-1); zb = F.normalize(Wk(K0[b_]), dim=-1); lab = torch.arange(len(w_))
                S9 = za @ zb.t() / 0.05; loss = 0.5 * (F.cross_entropy(S9, lab) + F.cross_entropy(S9.t(), lab))
                opt.zero_grad(); loss.backward(); opt.step(); nce = float(loss)
        with torch.no_grad(): KK = F.normalize(Wk(K0), dim=-1)
        mk9('drift anchors + whitening + key map')
        # QUESTIONS: taught facts fit the adapter; held-back facts (only read) test it; never-read subjects and look-alikes should abstain
        def qa(e): return (f"{e['A']} {e['r']} ").encode('latin-1', 'replace'), (str(e['ans']) + '.').encode('latin-1', 'replace')
        tr = [qa(e) for e in fs][:2000]; te = [qa(e) for e in hf][:300]
        EX9 = {str(e['A']).encode('latin-1', 'replace') for e in hf} | {str(e['ans']).encode('latin-1', 'replace') for e in hf}   # kra165c: held-back test names
        EX9 = {x for x in EX9 if len(x) >= 3}
        RT9 = []
        if int(getattr(cfg, 'inf_epi_rt_cloze', 0)):                         # kra165e: real-text cloze items; their names kept out of pointer training
            try:
                RT9 = _rt_items(cfg, model, win, int(getattr(cfg, 'inf_epi_rt_cloze_n', 300)), int(cfg.seed) + 7171 + vis)
                EX9 |= {it[1] for it in RT9 if len(it[1]) >= 3} | {it[0][:it[4]] for it in RT9 if it[4] >= 3}
            except Exception as e9: print(f"  [REAL-TEXT CLOZE | visit {vis + 1}] items failed: {type(e9).__name__}: {e9}"[:300], flush=True)
        RT2 = []
        if int(getattr(cfg, 'inf_epi_rt2', 0)):                               # kra165i: stage-2 gold-entity cloze items; their names kept out of pointer training
            try:
                RT2 = _rt2_items(cfg, model, int(getattr(cfg, 'inf_epi_rt2_n', 400)), int(cfg.seed) + 7373 + vis)
                EX9 |= {it[1] for it in RT2 if len(it[1]) >= 3} | {it[0][:it[4]] for it in RT2 if it[4] >= 3}
            except Exception as e9: print(f"  [REAL-TEXT CLOZE, STAGE 2 | visit {vis + 1}] items failed: {type(e9).__name__}: {e9}"[:300], flush=True)
        rels = sorted({e['r'] for e in fs}) or ['is connected to']; rsN = np.random.RandomState(int(cfg.seed) + 9292 + vis)
        nrq = [(f"{n} {rels[rsN.randint(len(rels))]} ").encode('latin-1', 'replace') for n in list(NRn)[:150]]
        def lookalike(n):
            pos = [i for i in range(1, len(n) - 1) if n[i].isalpha()]
            if not pos: return None
            i = pos[rsN.randint(len(pos))]; c = n[i]; al = 'aeiou' if c.lower() in 'aeiou' else 'bcdfghklmnprstvz'
            return n[:i] + al[(al.find(c.lower()) + 1) % len(al)] + n[i + 1:]
        kn = {str(e['A']) for e in fs + hf} | {str(e['ans']) for e in fs + hf}; la = []
        for e in fs[:300]:
            v = lookalike(str(e['A']))
            if v and v not in kn: la.append((f"{v} {e['r']} ").encode('latin-1', 'replace'))
        cntf = cnt.float()
        cmq = int(getattr(cfg, 'inf_epi_cmax_q', 512)); QT = {'thr': None}; unk_t = float(getattr(cfg, 'inf_epi_unk', 1.0)) if mode != 'names' else 0.0; UNKS = []   # kra161: name spans only -> any unknown name abstains (strict)
        Es_t = torch.tensor(Es); EW = (Es_t / Es_t.median().clamp(min=1e-6)).clamp(0, 3); gq = torch.Generator().manual_seed(int(cfg.seed) + 9696 + vis)
        qdv9 = int(getattr(cfg, 'inf_epi_query_dev', 1)); qd9 = dev if qdv9 else torch.device('cpu')   # kra164b: the recall matrices on the model's device,
        if int(getattr(cfg, 'mem_lean', 0)) and int(getattr(cfg, 'inf_epi_half', 0)) and qd9.type == 'cuda':   # 2 Jan kra210b MEMORY: cast in the copy (no
            KKq, Vzq = KK.to(qd9, torch.float16), Vz.to(qd9, torch.float16); Czq, EWq, cfq = (x.to(qd9) for x in (Cz, EW, cntf))   #   float32 table on the GPU first)
        else:
          KKq, Vzq, Czq, EWq, cfq = (x.to(qd9) for x in (KK, Vz, Cz, EW, cntf))   #   every chosen query batched (was one CPU softmax over every episode per question)
          if int(getattr(cfg, 'inf_epi_half', 0)) and qd9.type == 'cuda': KKq, Vzq = KKq.half(), Vzq.half()   # 30 Dec kra202 MEMORY: the episode key and value tables (one row per
        #   name span of every kept sentence; GPU census kra201b: 2 x (608186, 1088) float32 = 4.93 GB at visit 2, growing with the store) kept in float16; read in float32
        FA9 = ''
        fq9 = float(getattr(cfg, 'inf_epi_fam_q', 0.0))
        if fq9 > 0:                                                            # kra165h ADAPTIVE FAMILIARITY CUT: as the memory grows, more invented
            try:                                                               #   names land near some stored span; the cut rises so that ANAGRAMS of
                import random as _r                                            #   stored name spans (byte-shuffled, not stored; label-free nulls, a
                rs9 = _r.Random(int(cfg.seed) + 8383 + vis); us9 = set(uw); an9 = []   #   different construction from the readouts' invented names) pass
                for w9 in rs9.sample(uw, min(4000, len(uw))):                  #   at most inf_epi_fam_q of the time
                    if len(w9) < 4 or len(an9) >= 800: continue
                    b9 = list(w9[1:]); rs9.shuffle(b9); v9 = w9[:1] + bytes(b9)
                    if v9 != w9 and v9 not in us9: an9.append(v9)
                sp9 = _splice_nulls(uw, rs9, 800, us9) if str(getattr(cfg, 'inf_epi_fam_null', 'anagram')) == 'splice' else []   # kra165j
                if len(an9) >= 100:
                    mxf = lambda L9: torch.cat([(F9[i:i + 512] @ Czq.t()).max(-1).values for F9 in [fC(_mean_states(model, L9, cap)).to(qd9)] for i in range(0, len(F9), 512)]).float().cpu()
                    mx9 = mxf(an9); ms9 = mxf(sp9) if len(sp9) >= 100 else None; f0 = famt
                    t9 = float(torch.quantile(ms9 if ms9 is not None else mx9, 1 - fq9)); famt = max(famt, t9)
                    fc9 = float(getattr(cfg, 'inf_epi_fam_cap', 1.0)); famt = min(famt, max(fc9, f0))   # kra165j: a ceiling (never below the base cut)
                    FA9 = (f"; familiarity cut {f0:.3f} -> {famt:.3f} ({len(an9)} anagram nulls pass {float((mx9 >= famt).float().mean()):.3f}, at {f0:.3f} {float((mx9 >= f0).float().mean()):.3f}"
                           + (f"; {len(sp9)} SPLICED nulls (the cut's null) pass {float((ms9 >= famt).float().mean()):.3f}, at {f0:.3f} {float((ms9 >= f0).float().mean()):.3f}, e.g. {[x.decode('latin-1')[:24] for x in sp9[:3]]}" if ms9 is not None else '')
                           + (f"; capped at {fc9:g}" if famt >= fc9 > f0 else '') + ")")
            except Exception as e9: FA9 = f"; familiarity cut adaptation failed ({type(e9).__name__})"
        oW9 = torch.argsort(Wi, stable=True); sW9 = torch.cat([torch.zeros(1, dtype=torch.long), torch.bincount(Wi, minlength=len(uw)).cumsum(0)])
        RA = None
        if pers9 and int(getattr(cfg, 'inf_epi_realign', 0)):                # kra165 LIVE RE-ALIGNMENT of the familiarity gate (kra164c grid, GPU visit 2:
            try:                                                               #   ridge map in the old keys' top 256 whitened directions from 1500 anchors +
                RA = _ra_build(model, cfg, Cr, uw, fC, Czq, famt, qd9, cap, vis)
                if RK9 is not None: RA['rk'] = RK9; RA['MK'] = None  #   a cut recalibrated on look-alikes: familiar 0.00 -> 0.87, false as before)
            except Exception as e9: print(f"  [RE-ALIGNMENT | visit {vis + 1}] setup failed: {type(e9).__name__}: {e9}"[:300], flush=True); RA = None
        fastq9 = bool(int(getattr(cfg, 'inf_epi_query_fast', 0)))
        fastq2 = bool(int(getattr(cfg, 'inf_epi_query_fast2', 0)))          # kra179
        def query(qs, calib=False):
            """per text: (read value or None, query position, surprise, span bytes). kra159b: candidates = the text's word / unit spans; FAMILIAR =
            its re-read matches a stored second key (support 1..inf_epi_cmax_q); the familiar span the trunk found MOST SURPRISING (mean bits of
            its bytes - names surprise, function words do not) queries the memory, if its surprise reaches the threshold calibrated on taught
            questions (10th percentile of their best), else the memory abstains"""
            _qtick(None)
            cand = []
            def fn(i, b, h, sp):
                Le = h.shape[0]
                if Le < 3: return
                cs = torch.cat([torch.zeros(1, h.shape[1], device=h.device), h.cumsum(0)])
                if fastq9:                                                     # kra165q ONE TRANSFER PER QUESTION: the same values per span, computed on the
                    sx9 = list(_wspans(b + b'.', Le, mode, win))               #   device and copied together (was three device-to-host copies per span,
                    if not sx9: return                                         #   kra165g on: step-2 precompute 42 s -> 154-225 s a visit)
                    z9 = torch.zeros((), device=h.device); zd9 = torch.zeros(h.shape[1], device=h.device); K9, P9, U9 = [], [], []
                    for x, t in sx9:
                        a9 = max(1, x); U9.append(sp[a9 - 1:t].mean() if t >= a9 else z9)
                        P9.append((cs[Le] - cs[t + 1]) / (Le - t - 1) if Le > t + 1 else zd9); K9.append((cs[t + 1] - cs[x]) / (t + 1 - x))
                    KP9 = torch.stack(K9 + P9).cpu(); U9 = torch.stack(U9).float().cpu().tolist(); n9 = len(sx9)
                    for k9, (x, t) in enumerate(sx9):
                        cand.append((i, t, KP9[k9], bytes(b[x:t + 1]), U9[k9] if t >= max(1, x) else 0.0, KP9[n9 + k9] if Le > t + 1 else None))
                    return
                for x, t in _wspans(b + b'.', Le, mode, win):
                    a9 = max(1, x); su = float(sp[a9 - 1:t].mean()) if t >= a9 else 0.0
                    po9 = ((cs[Le] - cs[t + 1]) / (Le - t - 1)).cpu() if Le > t + 1 else None   # kra165g: the question after the span (its relation)
                    cand.append((i, t, ((cs[t + 1] - cs[x]) / (t + 1 - x)).cpu(), bytes(b[x:t + 1]), su, po9))
            if fastq2:                                                         # kra179 FAST QUERY (inf_epi_query_fast2): the same per-span values, batches by
                cq9 = {}                                                       #   length (fast passes), ONE copy to the CPU per batch (was one per question:
                def fnb(ix, bb, H, SP, LE):                                    #   ~33,000 a precompute), then filed back in question order
                    rows9 = []; V9 = []
                    for k, (i, b) in enumerate(zip(ix, bb)):
                        Le = LE[k]
                        if Le < 3: continue
                        h = H[k, :Le]; sp = SP[k, :Le]; sx9 = list(_wspans(b + b'.', Le, mode, win))
                        if not sx9: continue
                        cs = torch.cat([torch.zeros(1, h.shape[1], device=h.device), h.cumsum(0)]); z9 = torch.zeros((), device=h.device); zd9 = torch.zeros(h.shape[1], device=h.device)
                        for x, t in sx9:
                            a9 = max(1, x); rows9.append((i, x, t, bytes(b[x:t + 1]), t >= a9, Le > t + 1))
                            V9.append(((cs[t + 1] - cs[x]) / (t + 1 - x), (cs[Le] - cs[t + 1]) / (Le - t - 1) if Le > t + 1 else zd9, sp[a9 - 1:t].mean() if t >= a9 else z9))
                    if not rows9: return
                    KP9 = torch.stack([v[0] for v in V9] + [v[1] for v in V9]).cpu(); U9 = torch.stack([v[2] for v in V9]).float().cpu().tolist(); n9 = len(V9)
                    for k9, (i, x, t, wb, hu, hp) in enumerate(rows9):
                        cq9.setdefault(i, []).append((i, t, KP9[k9], wb, U9[k9] if hu else 0.0, KP9[n9 + k9] if hp else None))
                _passes_fast(model, qs, cap, fnb)
                for i in range(len(qs)): cand.extend(cq9.get(i, ()))
            else: _passes(model, qs, cap, fn)
            _qtick('1 question pass + spans')
            out = [(None, -1, float('nan'), b'', -1, -1, -1)] * len(qs)
            if not cand: return out
            Cq0 = _mean_states(model, [c[3] for c in cand], cap); Cq = fC(Cq0)
            _qtick('2 span states pass')
            if RA is not None and RA['live']:                                  # kra165: the drifted trunk's span keys mapped back, recalibrated cut
                _ra_fit(model, cfg, RA, cap, len(qs)); _qtick('3a re-alignment refit'); Gq = F.normalize(RA['f'](Cq0.to(qd9)) @ RA['M'], dim=-1)
                sup = torch.cat([(((Gq[i:i + 512] @ RA['Z'].t()) >= RA['t']).float() @ cfq).cpu() for i in range(0, len(Gq), 512)])
            else: sup = torch.cat([(((Cq[i:i + 512].to(qd9) @ Czq.t()) >= famt).float() @ cfq).cpu() for i in range(0, len(Cq), 512)])
            _qtick('3 familiarity')
            rk8 = RA is not None and RA['live'] and RA.get('MK') is not None
            def kmap(Z):                                                       # kra165c: raw contextual states of today's trunk -> the OLD trunk's
                if not rk8: return Z                                           #   raw space (the memory's keys were built there)
                mu8, W8, M8, mo8 = RA['MK']; Z8 = Z.to(M8.device).float(); return (((Z8 - mu8) @ W8) @ M8 + mo8).to(Z.device)
            Kq = F.normalize(Wk(fK(kmap(torch.stack([c[2] for c in cand])))), dim=-1); best = {}; unk = set()
            for j, (qi, t, _, wb, su, _po) in enumerate(cand):                     # kra159c: a span the memory does not know (no re-read match) means
                s9 = float(sup[j])                                             #   an unknown name in the question: the memory ABSTAINS; else the
                if s9 < 1:                                                     #   RAREST familiar span queries it (ties: the more surprising)
                    UNKS.append(su)                                            # kra159d: only an unknown span that SURPRISES the trunk (a name it
                    GS9 = _EPI.get('gate_su')                                  # kra171 SOFT GATE readout: no abstention here, the evidence kept
                    if GS9 is not None: GS9[bytes(qs[qi])] = max(GS9.get(bytes(qs[qi]), 0.0), float(su)); _EPI['unk_t'] = float(unk_t); continue
                    if su >= unk_t: unk.add(qi)                                #   never read) makes it abstain; an unfamiliar ordinary word does not
                    continue
                if s9 <= cmq and (qi not in best or (s9, -su) < (best[qi][1], -best[qi][2])): best[qi] = (j, s9, su)
            if int(getattr(cfg, 'inf_epi_query_from_span', 0)) and best:      # kra163j RE-READ FROM THE NAME: the chosen span's contextual query
                sel9 = [(qi, j) for qi, (j, s9, su) in best.items() if qi not in unk]   #   state re-read with the question cut to start at the span (the
                tx9 = [bytes(qs[qi][cand[j][1] + 1 - len(cand[j][3]):]) for qi, j in sel9]   #   trunk is causal: a frame before the name - "according
                ln9 = [len(cand[j][3]) for qi, j in sel9]; st9 = [None] * len(sel9)   #   to the notes, X ..." - changes the name's state; rd2: retrieval 0.37-0.40
                def fn9(i, b, h, sp): L9 = min(ln9[i], h.shape[0]); st9[i] = h[:L9].mean(0).cpu() if L9 > 0 else None   #   vs 0.80 name first)
                def fnb9(ix, bb, H, SP, LE):                                   # kra179 (inf_epi_query_fast2): the same means, one copy per batch
                    kk9 = [(k, i, min(ln9[i], LE[k])) for k, i in enumerate(ix)]; kk9 = [z for z in kk9 if z[2] > 0]
                    if not kk9: return
                    M9 = torch.stack([H[k, :min(L9, H.shape[1])].mean(0) for k, i, L9 in kk9]).cpu()
                    for r9, (k, i, L9) in enumerate(kk9): st9[i] = M9[r9]
                if tx9: (_passes_fast(model, tx9, cap, fnb9) if fastq2 else _passes(model, tx9, cap, fn9))
                with torch.no_grad():
                    for (qi, j), v9 in zip(sel9, st9):
                        if v9 is not None: Kq[j] = F.normalize(Wk(fK(kmap(v9[None].float()))), dim=-1)[0]
            _qtick('4 key scores + re-read pass')
            if int(getattr(cfg, 'inf_epi_unk_tok', 0)):                       # kra165l NEVER-READ TOKEN: a byte-reader token (4+ bytes) the store has never
                try:                                                           #   counted in anything read (S_['df'] counts every token of every window
                    from platypus.inference.bytenames import _BY as _BYu, by_ready as _byr, by_alltokens as _bya   #   trained on) is a name the system never
                    dfu = _BYu.get('df') or {}; ut = _EPI.setdefault('unktok', [0, 0])   #   read - the memory abstains, as for an unknown name span (the
                    if _byr() and dfu:                                         #   byte reader may not mark an invented name as a span at all)
                        fl9 = set(); fs9 = set(); md9 = int(getattr(cfg, 'inf_epi_unk_tok', 0))   # 2 = MEASURE ONLY: flagged questions are recorded, answers unchanged
                        sp9 = int(getattr(cfg, 'inf_epi_unk_tok_spans', 0)); nsp9 = {}
                        for c9 in cand: nsp9.setdefault(c9[0], []).append(c9[3])
                        for qi in range(len(qs)):
                            ut[1] += 1
                            if qi in unk: continue
                            if any(len(x) >= 4 and dfu.get(x, 0) == 0 for x in _bya(qs[qi])): fl9.add(qi); ut[0] += 1
                            if any(len(x) >= 4 and dfu.get(x, 0) == 0 for w9 in nsp9.get(qi, ()) for x in (_bya(w9) or [w9])): fs9.add(qi)   # kra165n: tokens of the question's NAME SPANS only
                        if md9 == 1: unk |= (fs9 if sp9 else fl9)
                        _EPI['unkflag'] = fl9; _EPI['unkflag_sp'] = fs9
                except Exception: pass
            _qtick('5 never-read check')
            sel = [(qi, j) for qi, (j, s9, su) in best.items() if qi not in unk]; RB = {}; rk9 = int(getattr(cfg, 'inf_epi_recall_k', 1)); RR9 = {}; RW9 = {}   # kra168d: per question, the episodes in the HYBRID (re-ranked + BM25) order
            rw9 = float(getattr(cfg, 'inf_epi_recall_rel', 0.0)); rn9 = int(getattr(cfg, 'inf_epi_recall_rel_n', 16)); RS9 = _EPI.setdefault('relstat', [0, 0])
            FT9 = _EPI.get('rfit') if int(getattr(cfg, 'inf_epi_recall_fit', 0)) else None   # kra170 FITTED RECALL WEIGHTS (from taught facts)
            if FT9: rw9 = FT9['rw']
            lw9 = FT9['lx'] if FT9 else lxw9
            for c0 in range(0, len(sel), 256):                                 # kra164b: batched, on the model's device
                js9 = [j for qi, j in sel[c0:c0 + 256]]
                w9 = torch.softmax((Kq[js9].to(qd9, KKq.dtype) @ KKq.t()).float() / tau, -1)
                we = w9 * EWq; we = we / we.sum(1, keepdim=True).clamp(min=1e-12)   # kra159d V3: CONTEXT + ENTITY PROBABILITY (trunk surprise of the span)
                v9 = (w9.to(Vzq.dtype) @ Vzq).float().cpu(); a9 = w9.argmax(1).cpu().tolist(); b9 = we.argmax(1).cpu().tolist()
                if rw9 > 0:                                                    # kra165g RELATION-AWARE RECALL: among the top candidates by the name
                    try:                                                       #   key, the episode whose stored value (the state over what follows the
                        P9 = [cand[j][5] for j in js9]; hv9 = [k for k, v in enumerate(P9) if v is not None]   #   name in its sentence) matches what follows
                        if hv9:                                                #   the name in the question (its relation) wins: key logit + rw x cosine
                            tn9 = w9[hv9].topk(min(rn9, w9.shape[1]), dim=1).indices
                            lx9 = None
                            if LX9 is not None:                                # kra165m HYBRID RECALL: + the episodes of the question's best stored
                                mx9 = int(getattr(cfg, 'inf_epi_recall_lex_m', 8)); qx9 = [sel[c0 + k][0] for k in hv9]   #   sentences by BM25 over byte-reader
                                tl9 = [_lex_top(LX9, qs[qi], mx9) for qi in qx9]   #   tokens; score + w x BM25 (scaled to the question's best = 1)
                                if fastq2:                                     # kra179 (inf_epi_query_fast2): the same tensors, built from ONE copy of the
                                    t09 = tn9[:, 0].cpu().tolist()             #   candidate indices (was two device reads and one write per question)
                                    ex9 = torch.tensor([[LX9['fe'].get(si, t09[k]) for si, _ in t9] + [t09[k]] * (mx9 - len(t9)) for k, t9 in enumerate(tl9)], dtype=torch.long, device=tn9.device)
                                    tn9 = torch.cat([tn9, ex9], 1); tl9c = tn9.cpu().tolist(); bl9 = []
                                    for k, t9 in enumerate(tl9):
                                        if not t9: bl9.append([0.0] * tn9.shape[1]); continue
                                        mxs = max(v for _, v in t9); d9 = {si: v / mxs for si, v in t9}
                                        bl9.append([d9.get(Si[int(e)], 0.0) for e in tl9c[k]])
                                    lx9 = torch.tensor(bl9, device=tn9.device, dtype=torch.get_default_dtype())
                                else:
                                    ex9 = torch.tensor([[LX9['fe'].get(si, int(tn9[k, 0])) for si, _ in t9] + [int(tn9[k, 0])] * (mx9 - len(t9)) for k, t9 in enumerate(tl9)], dtype=torch.long, device=tn9.device)
                                    tn9 = torch.cat([tn9, ex9], 1)
                                    bm9 = torch.zeros(tn9.shape, device=tn9.device)
                                    for k, t9 in enumerate(tl9):
                                        if not t9: continue
                                        mxs = max(v for _, v in t9); d9 = {si: v / mxs for si, v in t9}
                                        bm9[k] = torch.tensor([d9.get(Si[int(e)], 0.0) for e in tn9[k].tolist()], device=tn9.device)
                                    lx9 = bm9
                            Pq9 = F.normalize(fV(kmap(torch.stack([P9[k] for k in hv9]).float())).to(qd9), dim=-1)
                            Vn9 = F.normalize(Vzq[tn9].float(), dim=-1); rel9 = (Vn9 * Pq9[:, None, :]).sum(-1)
                            kl9 = (KKq[tn9].float() * Kq[[js9[k] for k in hv9]].to(qd9).float()[:, None, :]).sum(-1) / tau
                            sc9 = kl9 + rw9 * rel9 / tau + (lw9 * lx9 / tau if lx9 is not None else 0.0)
                            if _EPI.get('rcol') is not None:                   # kra170: the score's parts kept for the recall fit (taught facts only)
                                for k, j9 in enumerate(hv9): _EPI['rcol'][qs[sel[c0 + j9][0]]] = (kl9[k].float().cpu(), (rel9[k] / tau).float().cpu(), (lx9[k] / tau).float().cpu() if lx9 is not None else None, [Si[int(e)] for e in tn9[k].tolist()])
                            pick9 = tn9.gather(1, sc9.argmax(1, keepdim=True)).squeeze(1).cpu().tolist()
                            if rk9 > 1:                                        # kra168d FIX: the top-k sentences follow the hybrid order (kra168c took
                                ss9 = sc9.sort(1, descending=True); or9 = tn9.gather(1, ss9.indices).cpu().tolist(); sv9 = ss9.values.float().cpu().tolist()   #   them from the raw key ranking, bypassing the
                                for k, o9, w9_ in zip(hv9, or9, sv9): RR9[sel[c0 + k][0]] = o9; RW9[sel[c0 + k][0]] = w9_   #   re-rank and BM25: recall 0.79 -> 0.56 after the first wake); kra170: + their scores
                            for k, e9 in zip(hv9, pick9): RS9[0] += int(e9 != a9[k]); RS9[1] += 1; a9[k] = e9
                    except Exception as e8: RS9.append(f"{type(e8).__name__}: {e8}"[:120])
                tk9 = w9.topk(min(4 * rk9, w9.shape[1]), dim=1).indices.cpu().tolist() if rk9 > 1 else None; del w9, we
                for k9, (qi, j) in enumerate(sel[c0:c0 + 256]):
                    sk9 = None
                    if tk9 is not None:                                        # kra165c TOP-K RECALL: the k best distinct sentences, best last
                        sk9 = []; sw9 = []; hw9 = RW9.get(qi, [])
                        for u9, e9 in enumerate(RR9.get(qi, []) + tk9[k9]):        # kra168d: hybrid order first, then the key ranking
                            if Si[e9] not in sk9: sk9.append(Si[e9]); sw9.append(float(hw9[u9]) if u9 < len(hw9) else float('nan'))   # kra170: the sentence's recall score
                            if len(sk9) >= rk9: break
                        sk9 = sk9[::-1]; sw9 = sw9[::-1]
                    RB[qi] = (v9[k9], a9[k9], b9[k9], sk9, sw9 if sk9 else None)
            _qtick('6 key softmax + re-rank + BM25')
            for qi, (j, s9, su) in best.items():
                if qi in unk: continue
                ws_ = wix.get(cand[j][3]); ie = oW9[sW9[ws_]:sW9[ws_ + 1]] if ws_ is not None else torch.zeros(0, dtype=torch.long)
                jst = int(ie[int(torch.randint(0, len(ie), (1,), generator=gq))]) if len(ie) else -1   # V3: NAME-STRING keys (exact span bytes)
                v9, a9, b9, sk9, sw9 = RB[qi]; out[qi] = (v9, cand[j][1], su, cand[j][3], a9, b9, jst) + ((sk9, sw9) if sk9 else ())
            _qtick('7 answer rows')
            return out
        mk9('question setup + recall'); US = {}; bo9 = int(getattr(cfg, '_epi_build_only', 0))                     # kra162g lean sleep: build the memory, skip every readout
        with torch.no_grad():
          if not bo9:
            Rtr = query([q for q, a in tr], calib=True); US['taught'] = list(UNKS); UNKS.clear()
            Rte = query([q for q, a in te]); US['held back'] = list(UNKS); UNKS.clear()
            Rnr = query(nrq); US['never-read'] = list(UNKS); UNKS.clear()
            Rla = query(la); US['look-alikes'] = list(UNKS); UNKS.clear()
        LA_tr = [len(str(e['A']).encode('latin-1', 'replace')) for e in fs][:2000]; LA_te = [len(str(e['A']).encode('latin-1', 'replace')) for e in hf][:300]
        def onsub(R, LA):                                                      # EVALUATION ONLY: did the chosen span end inside the subject's name?
            return [r[1] < LA[k] for k, r in enumerate(R) if r[0] is not None]
        if int(getattr(cfg, 'inf_distill_read_recall_on', 0)) and mode == str(getattr(cfg, 'inf_epi_persist_mode', 'names')):
            def _recall(qs):                                                   # kra162 STEP 2: the memory kept for the next wake - the stored sentence
                if RA is not None: RA['live'] = True                           # kra165: waking recalls use the re-aligned gate
                hk_ = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))   #   the read attends to most,
                try:                                                           #   or None where the memory abstains (an unknown name)
                    with torch.no_grad(): R_ = query(list(qs))
                finally: hk_.remove()
                L_ = [txts[Si[r[4]]] if r[0] is not None and r[4] >= 0 else None for r in R_]
                _epi_use(L_, int(model.__dict__.get('_visit', vis)))            # 31 Dec kra205 EPISODE AGE readout: when each kept sentence was last recalled
                return L_
            print(_epi_age_readout(txts, int(model.__dict__.get('_visit', vis)), vis), flush=True)
            _EPI['rstat_last'] = list(_EPI.get('rstat') or [0, 0, 0])      # the last wake's counts, kept before the reset (reported by the curriculum line)
            _EPI['rpre_stat_last'] = _EPI.get('rpre_stat'); _EPI['rpre'] = False; _EPI['rpre_stat'] = None   # kra163b: recall the pool again after the next wake starts
            _EPI['recall'] = _recall; _EPI['rcache'] = {}; _EPI['rstat'] = [0, 0, 0]   # recalled / abstained / recalled sentence holds the answer
        if bo9:
            pt9 = ''
            if int(getattr(cfg, 'inf_epi_pointer', 0)):                        # kra163i: the pointer is trained every sleep, lean or not
                with torch.no_grad(): Rtr9 = query([q for q, a in tr[:int(getattr(cfg, 'inf_epi_pointer_n', 800))]])
                pt9 = '; ' + _ptr_fit(model, cfg, tr, Rtr9, txts, Si, cap, vis, excl=EX9, query=query); mk9('pointer fit')
            if pers9: _wq_store(model, cfg, query, cap, te, nrq, la, txts, Si, win, RA)
            mk9('memory kept for the next wake (lean)')
            ce9 = int(getattr(cfg, 'inf_epi_cloze_lean_every', 1)); cl9 = int(_EPI.get('cloze_lean_n', 0)); _EPI['cloze_lean_n'] = cl9 + 1   # kra187 SPEED (readout only)
            if (RT9 or int(getattr(cfg, 'inf_epi_rt_cloze', 0))) and ce9 > 0 and cl9 % ce9 == 0:
                try:
                    hk8 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
                    _EPI['fzc'] = {} if int(getattr(cfg, 'inf_epi_ptr_fzcache', 0)) else None   # kra170 FEATURE CACHE for this sleep's readouts
                    try:
                        print(_rt_readout(model, cfg, query, txts, Si, cap, win, RT9, vis), flush=True)
                        if int(getattr(cfg, 'inf_epi_rt2', 0)):
                            try: print(_rt2_readout(model, cfg, query, txts, Si, cap, win, RT2, vis), flush=True)
                            except Exception as e9: print(f"  [REAL-TEXT CLOZE, STAGE 2 | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
                            if int(getattr(cfg, 'inf_epi_rt3', 0)):
                                try: print(_rt3_readout(model, cfg, query, txts, Si, cap, win, RT2, RT9, vis), flush=True)
                                except Exception as e9: print(f"  [REAL-TEXT, STAGE 3 | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
                    finally: hk8.remove(); _EPI['fzc'] = None
                except Exception as e9: print(f"  [REAL-TEXT CLOZE | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
            mk9('real-text cloze readouts (lean)')
            if int(getattr(cfg, 'inf_epi_selfteach', 0)) and _EPI.get('ptr') is not None:   # kra166 SELF-TEACHING AND GRADUATION
                try: print(_selfteach(model, cfg, query, txts, Si, cap, win, EX9, list(RT9) + list(RT2), vis, S_=S_), flush=True)
                except Exception as e9: print(f"  [SELF-TEACHING | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
            rs8 = _EPI.get('relstat') or [0, 0]; rr8 = f"; relation re-rank changed {rs8[0]} of {rs8[1]} recalls this sleep" + (f" (errors: {rs8[2:][:2]})" if len(rs8) > 2 else '') if float(getattr(cfg, 'inf_epi_recall_rel', 0.0)) > 0 else ''
            _EPI['relstat'] = [0, 0]
            mk9('self-teaching (lean)')
            print(f"  [EPISODIC MEMORY | visit {vis + 1}] (lean sleep) {len(KK)} episodes ({mode} spans) from {len(txts)} stored sentences built for the next wake; readouts skipped{pt9}{rr8}{FA9}", flush=True)
            return
        smp = txts[-100:]
        with torch.no_grad(): Rs = query([s[:-1] for s in smp])
        for h_ in hks: h_.remove()
        hks = []
        # ADAPTER: value -> the edited layer's output, fitted on taught facts with the trunk frozen (gradients to the adapter only)
        Lc = model.blocks[int(getattr(cfg, 'inf_cf_layer', -1))].mlp_out; dmod = int(getattr(cfg, 'd_model', 64))
        hid = int(getattr(cfg, 'inf_epi_hid', 256))                            # kra159b: a small MLP (the linear map could not spell names)
        Wo = (torch.nn.Sequential(torch.nn.Linear(dv, hid), torch.nn.GELU(), torch.nn.Linear(hid, dmod)) if hid else torch.nn.Linear(dv, dmod)).to(dev)
        lz = Wo[-1] if hid else Wo; torch.nn.init.zeros_(lz.weight); torch.nn.init.zeros_(lz.bias)
        hks.append(Lc.register_forward_hook(_epi_hook))
        def delta(R, ln):
            D = torch.zeros(len(R), ln, dmod, device=dev)
            for i, r in enumerate(R):
                if r[0] is not None and r[1] + 1 < ln: D[i, r[1] + 1:] = Wo(r[0].to(dev))
            return D
        rsk = np.random.RandomState(int(cfg.seed) + 9494 + vis); kp_ix = rsk.choice(max(1, len(txts) - 100), min(400, max(1, len(txts) - 100)), replace=False)
        keep_t = [txts[i] for i in kp_ix]; wkeep = float(getattr(cfg, 'inf_epi_keep', 1.0))
        hks.append(model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach())))
        with torch.no_grad(): Rk = query([t_[:-1] for t_ in keep_t])
        hks[-1].remove(); hks = hks[:-1]
        kr = [(t_, r) for t_, r in zip(keep_t, Rk) if r[0] is not None]
        trr = [(qa_, r) for qa_, r in zip(tr, Rtr) if r[0] is not None]; opt = torch.optim.Adam(Wo.parameters(), lr=float(getattr(cfg, 'inf_epi_lr', 3e-3)))
        g2 = torch.Generator().manual_seed(int(cfg.seed) + 9393 + vis); fl = float('nan')
        for st in range(int(getattr(cfg, 'inf_epi_fit', 800)) if len(trr) >= 8 else 0):
            bi = torch.randint(0, len(trr), (min(32, len(trr)),), generator=g2).tolist(); rows = [trr[i][0] for i in bi]; R = [trr[i][1] for i in bi]
            X, M = _ws_batch(model, [q + a for q, a in rows]); _EPI['delta'] = delta(R, X.shape[1] - 1)
            lg = _ws_run(model, X, 0, grad_=True).float(); tg = X[:, 1:lg.shape[1] + 1]; m9 = torch.zeros(tg.shape, device=dev)
            for i, (q, a) in enumerate(rows): m9[i, len(q) - 1:len(q) - 1 + len(a)] = 1.0
            ll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction='none').reshape(tg.shape)
            loss = (ll * m9).sum() / m9.sum().clamp(min=1)
            if wkeep > 0 and kr:                                               # kra159c KEEP ROWS: on stored sentences the read must leave the
                ki = torch.randint(0, len(kr), (min(16, len(kr)),), generator=g2).tolist(); kt = [kr[i][0] for i in ki]; KR = [kr[i][1] for i in ki]   #   prediction
                Xk, Mk_ = _ws_batch(model, kt)                                 #   unchanged (KL to the trunk without it), else ordinary text pays
                with torch.no_grad(): _EPI['delta'] = None; l0 = _ws_run(model, Xk, 0).float()
                _EPI['delta'] = delta(KR, Xk.shape[1] - 1); l1 = _ws_run(model, Xk, 0, grad_=True).float()
                mk9 = (Mk_[:, 1:l1.shape[1] + 1] > 0).float()
                kl = (F.kl_div(F.log_softmax(l1, -1), F.log_softmax(l0, -1), log_target=True, reduction='none').sum(-1) * mk9).sum() / mk9.sum().clamp(min=1)
                loss = loss + wkeep * kl
            gr = torch.autograd.grad(loss, list(Wo.parameters()))
            for p_, g_ in zip(Wo.parameters(), gr): p_.grad = g_
            opt.step(); opt.zero_grad(); fl = float(loss)
        _EPI['delta'] = None
        mk9('adapter fit')                                                     # kra179: finer stage timings for 'the rest'
        def greedy(rows, R, on, ret=False):
            """open recall: greedy bytes after the question; right if they START with the answer name, then a non-letter (no name list)"""
            ok = []
            for j0 in range(0, len(rows), _ebs(model)):
                rr = rows[j0:j0 + _ebs(model)]; RR = R[j0:j0 + _ebs(model)]; cur = [q for q, a in rr]; done = [False] * len(rr)
                for k in range(max(len(a) for q, a in rr) + 2):
                    X, M = _ws_batch(model, [c + b' ' for c in cur])
                    with torch.no_grad():
                        _EPI['delta'] = delta(RR, X.shape[1] - 1) if on else None; lg = _ws_run(model, X, 0)
                    from platypus.inference.closed_form import _vec_on as _vo9, _vals as _vl9
                    am9 = _vl9([lg[i, len(c) - 1].argmax() if (not done[i] and len(c) - 1 < lg.shape[1]) else None for i, c in enumerate(cur)]) if _vo9(model) else None
                    for i, c in enumerate(cur):
                        if done[i]: continue
                        if len(c) - 1 >= lg.shape[1]: done[i] = True; continue      # kra161 fix: the text reached the trunk's window (seq_len)
                        nb = int(am9[i]) if am9 is not None else int(lg[i, len(c) - 1].argmax()); cur[i] = c + bytes([nb])   # kra178: one copy per step
                        if nb == 46 or len(cur[i]) - len(rr[i][0]) > len(rr[i][1]) + 2: done[i] = True
                    if all(done): break
                _EPI['delta'] = None
                def hit(o, n):
                    o = o.lstrip(); return o.startswith(n) and (len(o) == len(n) or not chr(o[len(n)]).isalnum())
                if ret: ok += [c[len(q):].lstrip().split(b'.')[0].split(b',')[0].strip().decode('latin-1', 'replace') for c, (q, a) in zip(cur, rr)]
                else: ok += [hit(c[len(q):], a[:-1].strip()) for c, (q, a) in zip(cur, rr)]
            return ok
        L0 = int(getattr(cfg, 'seq_len', 256))
        def greedy_ctx(rows, R, rand=False, var=4, ret=False):
            """kra159c CONTEXT DECODING: the stored sentence of the episode the read attends to most, put before the question; the trunk reads
            the answer from it (no adapter, no name list). Control: a random stored sentence"""
            rr9 = np.random.RandomState(int(cfg.seed) + 9595 + vis); rows2 = []
            for (q, a), r in zip(rows, R):
                if r[0] is None: rows2.append((q, a)); continue
                if not rand and r[var] < 0: rows2.append((q, a)); continue
                src = txts[int(rr9.randint(len(txts)))] if rand else txts[Si[r[var]]]
                room = L0 - len(q) - len(a) - 6
                if room < 8: rows2.append((q, a)); continue                    # kra161 fix: no room for a context sentence in the window
                src = src[-room:]; rows2.append((src + b' ' + q, a))
            return greedy(rows2, [(None, -1)] * len(rows2), False, ret=ret)
        f2 = lambda v: f"{np.mean(v):.2f}" if len(v) else "n/a"
        ans_te = [r[0] is not None for r in Rte]; ans_tr = [r[0] is not None for r in Rtr]
        te_off = greedy(te, Rte, False); te_on = greedy(te, Rte, True)
        te_on_r = [o for o, r in zip(te_on, Rte) if r[0] is not None]; te_off_r = [o for o, r in zip(te_off, Rte) if r[0] is not None]
        te_ctx = greedy_ctx(te, Rte); te_rnd = greedy_ctx(te, Rte, rand=True)
        # kra159d V1 PARAPHRASED / UNFAMILIAR QUESTIONS (held-back facts): relation paraphrased; name not first
        from platypus.inference.namemem import _NM_PARA
        hv9 = hf[:300]
        sets = {'paraphrased relation': [((f"{e['A']} {_NM_PARA[e['r']]} ").encode('latin-1', 'replace'), (str(e['ans']) + '.').encode('latin-1', 'replace')) for e in hv9 if e['r'] in _NM_PARA],
                'name not first': [((f"according to the notes, {e['A']} {e['r']} ").encode('latin-1', 'replace'), (str(e['ans']) + '.').encode('latin-1', 'replace')) for e in hv9]}
        cap9 = {}; hk9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
        try:
            RS = {}
            with torch.no_grad():
                for k, v in sets.items():
                    if v: RS[k] = query([q for q, a in v]); US[k] = list(UNKS); UNKS.clear()
        finally: hk9.remove()
        v1 = []
        for k, v in sets.items():
            if not v or k not in RS: continue
            R9 = RS[k]; rd9 = [r[0] is not None for r in R9]; off9 = greedy(v, R9, False); on9 = greedy(v, R9, True); cx9 = greedy_ctx(v, R9)
            v1.append(f"{k} (n {len(v)}): reads {f2(rd9)}, trunk {f2(off9)} -> adapter {f2(on9)}, context {f2(cx9)}")
        # kra159d V3 THREE-WAY (same episodes, same budget): name-string keys / contextual keys / contextual + entity probability
        mk9('held-back answers (greedy, in context, random context)')
        def rhit(rows, R, var):                                              # kra161 EVALUATION ONLY: the chosen episode's stored sentence holds the answer
            return [(r[var] >= 0 and a[:-1].strip() in txts[Si[r[var]]]) for (q, a), r in zip(rows, R) if r[0] is not None]
        v3 = []
        for nmv, var in (('name-string', 6), ('contextual', 4), ('contextual + entity probability', 5)):
            v3.append(f"{nmv}: RETRIEVAL (its sentence holds the answer) held-back {f2(rhit(te, Rte, var))}, paraphrased {f2(rhit(sets['paraphrased relation'], RS.get('paraphrased relation', []), var)) if sets['paraphrased relation'] else 'n/a'}, name not first {f2(rhit(sets['name not first'], RS.get('name not first', []), var))}")
            c_te = [o for o, r in zip(greedy_ctx(te, Rte, var=var), Rte) if r[0] is not None]
            c_pa = [o for o, r in zip(greedy_ctx(sets['paraphrased relation'], RS.get('paraphrased relation', []), var=var), RS.get('paraphrased relation', [])) if r[0] is not None] if sets['paraphrased relation'] else []
            v3.append(f"{nmv}: held-back {f2(c_te)}, paraphrased {f2(c_pa)}")
        # TWO STEPS through the memory (context decoding twice; the first answer, as decoded, asks the second question)
        byA9 = {}
        for e in fs + hf: byA9.setdefault(e['A'], []).append(e)
        heldA = {(e['A'], e['r']) for e in hf}; ch9 = []
        for e1 in fs + hf:
            for e2 in byA9.get(e1['ans'], []):
                if e2['ans'] != e1['A']: ch9.append(('H' if (e1['A'], e1['r']) in heldA else 'T') + ('H' if (e2['A'], e2['r']) in heldA else 'T') and (e1, e2))
        ch9 = [c for c in ch9 if c]
        rs9 = np.random.RandomState(int(cfg.seed) + 9797 + vis); ch9 = [ch9[i] for i in rs9.permutation(len(ch9))[:200]] if ch9 else []
        two9 = 'n/a'
        if ch9:
            q1 = [((f"{a['A']} {a['r']} ").encode('latin-1', 'replace'), (str(a['ans']) + '.').encode('latin-1', 'replace')) for a, b_ in ch9]
            hk9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
            try:
                with torch.no_grad(): R1 = query([q for q, a in q1])
                dec = greedy_ctx(q1, R1, var=4, ret=True)
                q2 = [((d9 + ' ' + b_['r'] + ' ').encode('latin-1', 'replace'), (str(b_['ans']) + '.').encode('latin-1', 'replace')) for d9, (a, b_) in zip(dec, ch9)]
                with torch.no_grad(): R2 = query([q for q, a in q2])
            finally: hk9.remove()
            ok2 = greedy_ctx(q2, R2, var=4); ok1 = [d9 == str(a['ans']) for d9, (a, b_) in zip(dec, ch9)]
            kinds = {}
            for (a, b_), o1, o2 in zip(ch9, ok1, ok2):
                k9 = ('H' if (a['A'], a['r']) in heldA else 'T') + ('H' if (b_['A'], b_['r']) in heldA else 'T'); kinds.setdefault(k9, []).append((o1, o2))
            two9 = "; ".join(f"{k9} {f2([x[1] for x in v])} (hop 1 {f2([x[0] for x in v])}, n {len(v)})" for k9, v in sorted(kinds.items()))
        te_ctx_r = [o for o, r in zip(te_ctx, Rte) if r[0] is not None]; te_rnd_r = [o for o, r in zip(te_rnd, Rte) if r[0] is not None]
        pa9 = ''
        mk9('span-hit and chained two-hop readouts')
        if int(getattr(cfg, 'inf_epi_pointer', 0)):                            # kra163i POINTER ANSWER PATH (held back: facts only read)
            hk7 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
            try:
                fr9 = _ptr_fit(model, cfg, tr, Rtr, txts, Si, cap, vis, excl=EX9, query=query)
                _EPI['fzc'] = {} if int(getattr(cfg, 'inf_epi_ptr_fzcache', 0)) else None   # kra170 FEATURE CACHE for this sleep's readouts
                if RT9 or int(getattr(cfg, 'inf_epi_rt_cloze', 0)):
                    try: print(_rt_readout(model, cfg, query, txts, Si, cap, win, RT9, vis), flush=True)
                    except Exception as e9: print(f"  [REAL-TEXT CLOZE | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
                if int(getattr(cfg, 'inf_epi_rt2', 0)):
                    try: print(_rt2_readout(model, cfg, query, txts, Si, cap, win, RT2, vis), flush=True)
                    except Exception as e9: print(f"  [REAL-TEXT CLOZE, STAGE 2 | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
                if int(getattr(cfg, 'inf_epi_rt3', 0)):
                    try: print(_rt3_readout(model, cfg, query, txts, Si, cap, win, RT2, RT9, vis), flush=True)
                    except Exception as e9: print(f"  [REAL-TEXT, STAGE 3 | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
                _EPI['fzc'] = None
                if int(getattr(cfg, 'inf_epi_softgate', 0)):                   # kra171 SOFT FAMILIARITY GATE (readout; answers unchanged)
                    try: print(_softgate_readout(model, cfg, query, txts, Si, cap, win, te, Rte, nrq, Rnr, la, Rla, vis), flush=True)
                    except Exception as e9: print(f"  [SOFT FAMILIARITY GATE | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
                if int(getattr(cfg, 'inf_epi_selfteach', 0)):                  # kra166 SELF-TEACHING AND GRADUATION
                    try: print(_selfteach(model, cfg, query, txts, Si, cap, win, EX9, list(RT9) + list(RT2), vis, S_=S_), flush=True)
                    except Exception as e9: print(f"  [SELF-TEACHING | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300], flush=True)
                an9 = _ptr_answer(model, cfg, [q for q, a in te], Rte, txts, Si, cap, win)
                ok9 = [x == a[:-1].strip() for x, (q, a) in zip(an9, te)]; okr9 = [o for o, x in zip(ok9, an9) if x is not None]
                ant9 = _ptr_answer(model, cfg, [q for q, a in tr[:200]], Rtr[:200], txts, Si, cap, win)
                okt9 = [x == a[:-1].strip() for x, (q, a) in zip(ant9, tr[:200])]
                pa9 = (f"  [POINTER ANSWER PATH | visit {vis + 1}] (kra163i, inf_epi_pointer) {fr9} || HELD-BACK facts (only read; n {len(te)}): "
                       f"right {f2(ok9)} (where the memory reads: {f2(okr9)}, n {len(okr9)}); TAUGHT (n {len(okt9)}): right {f2(okt9)}")
                if int(getattr(cfg, 'inf_epi_pointer_shortcut', 0)):            # kra165b SHORTCUT TEST: answer start found on recalls holding the answer,
                    import random as _r; rsc = _r.Random(4711 + vis)            #   as read vs with the answer (and subject) swapped for fresh names - a
                    it_t = _ptr_items(cfg, tr[:300], Rtr[:300], txts, Si); it_h = _ptr_items(cfg, te, Rte, txts, Si)   #   pointer that reads keeps its
                    sc9 = []                                                    #   score, one that matches an answer the question already knows drops
                    for nm9, it9 in (('TAUGHT', it_t), ('HELD-BACK', it_h)):
                        s_a = _ptr_start_acc(model, it9, cap); s_b = _ptr_start_acc(model, _swap_items(it9, win, rsc, subj=False), cap); s_c = _ptr_start_acc(model, _swap_items(it9, win, rsc), cap)
                        sc9.append(f"{nm9} (n {len(it9)}): as read {s_a:.2f}, answer swapped {s_b:.2f}, answer and subject swapped {s_c:.2f}")
                    pa9 += " || SHORTCUT TEST (kra165b; answer start found on recalls holding the answer): " + " | ".join(sc9)
            except Exception as e9: pa9 = f"  [POINTER ANSWER PATH | visit {vis + 1}] failed: {type(e9).__name__}: {e9}"[:300]
            finally: hk7.remove()
        rd9 = ''
        mk9('pointer answer path, real-text cloze, soft gate, self-teaching')
        if int(getattr(cfg, 'inf_epi_reading', 0)):                           # kra163g READING FROM CONTEXT readout
            hk8 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
            try: rd9 = _reading_readout(model, cfg, fs, hf, tr, te, Rte, txts, Si, greedy, f2, cap, win, sets=sets, RS=RS, query=query); _EPI['hop2_vis'] = vis
            except Exception as e9: rd9 = f"failed: {type(e9).__name__}: {e9}"[:300]
            finally: hk8.remove()
        mk9('reading from context')
        trs = list(range(min(200, len(tr)))); tr_off = greedy([tr[i] for i in trs], [Rtr[i] for i in trs], False); tr_on = greedy([tr[i] for i in trs], [Rtr[i] for i in trs], True)
        ms = {0: [0.0, 0.0], 1: [0.0, 0.0]}                                    # MISFIRES: stored sentences with the memory read at their rarest window
        for j0 in range(0, len(smp), _ebs(model)):
            ss = smp[j0:j0 + _ebs(model)]; X, M = _ws_batch(model, ss); tg = X[:, 1:]; mk = (M[:, 1:] > 0).float()
            for on in (0, 1):
                with torch.no_grad():
                    _EPI['delta'] = delta(Rs[j0:j0 + _ebs(model)], X.shape[1] - 1) if on else None; l9 = _ws_run(model, X, 0).float()
                ce = F.cross_entropy(l9.reshape(-1, l9.shape[-1]), tg[:, :l9.shape[1]].reshape(-1), reduction='none').reshape(tg[:, :l9.shape[1]].shape)
                ms[on][0] += float((ce * mk[:, :l9.shape[1]]).sum()); ms[on][1] += float(mk[:, :l9.shape[1]].sum())
        _EPI['delta'] = None
        b0, b1 = (ms[o][0] / max(1.0, ms[o][1]) / np.log(2) for o in (0, 1))
        nr_open = np.mean([r[0] is not None for r in Rnr]) if Rnr else float('nan'); la_open = np.mean([r[0] is not None for r in Rla]) if Rla else float('nan')
        fire_s = np.mean([r[0] is not None for r in Rs]) if Rs else float('nan')
        sub_te = onsub(Rte, LA_te); sub_tr = onsub(Rtr, LA_tr)
        print(f"  [EPISODIC MEMORY | visit {vis + 1}] (kra161) {len(Wi)} episodes ({mode} spans) from {len(txts)} stored sentences, {len(uw)} distinct spans; query = rarest familiar span, abstain on an unknown span; keep rows {len(kr)} (weight {wkeep:g}); "
              f"chosen span inside the subject (evaluation check) held-back {f2(sub_te)}, taught {f2(sub_tr)}; "
              f"key map InfoNCE {nce:.2f} on {len(okw)} recurring windows; adapter fitted on {len(trr)} taught facts (loss {fl:.2f}) || "
              f"HELD-BACK facts (only read; n {len(te)}): memory reads {f2(ans_te)}; open recall from the trunk {f2(te_off)} -> with the memory {f2(te_on)} "
              f"(where it reads: {f2(te_off_r)} -> {f2(te_on_r)}); CONTEXT DECODING (the read's top stored sentence before the question) {f2(te_ctx)} (where it reads {f2(te_ctx_r)}; random stored sentence {f2(te_rnd_r)}) | TAUGHT (n {len(trs)}): reads {f2(ans_tr)}; {f2(tr_off)} -> {f2(tr_on)} || "
              f"ABSTAIN: never-read subjects read {nr_open:.2f} (n {len(Rnr)}), look-alike spellings read {la_open:.2f} (n {len(Rla)}) || "
              f"MISFIRES on stored sentences: memory read in {fire_s:.2f}, BPC {b0:.3f} -> {b1:.3f} || V1 UNFAMILIAR QUESTIONS (held back): " + " | ".join(v1) +
              " || UNKNOWN SPANS' trunk surprise (nats per byte, median / n; abstain at >= " + f"{unk_t:g}): " + " | ".join(f"{k} {np.median(v):.2f} / {len(v)}" if v else f"{k} - / 0" for k, v in US.items()) + " || V3 THREE-WAY, same episodes (context decoding, where the memory reads): " + " | ".join(v3) + f" || TWO STEPS through the memory (context decoding twice, chains never taught): {two9} [{time.time() - t0:.0f}s]", flush=True)
        if rd9: print(f"  [READING FROM CONTEXT | visit {vis + 1}] (kra163g) {rd9}", flush=True)
        if pa9: print(pa9, flush=True)
        if pers9: _wq_store(model, cfg, query, cap, te, nrq, la, txts, Si, win, RA)
    except Exception as e:
        _fail("inference.epimem"); import traceback, os; (traceback.print_exc() if os.environ.get("EPI_TB") else None); print(f"  [EPISODIC MEMORY] unavailable ({type(e).__name__}: {e})"[:240], flush=True)
    finally:
        _EPI['delta'] = None
        if TM9 is not None:                                                    # kra177 STAGE TIMINGS (readout)
            try:
                TM9.append(('the rest (readouts, adapter, writes)', time.time()))
                print(f"  [EPISODIC MEMORY TIMING | visit {vis + 1}] {'FAST' if _EPI.get('fast') else 'standard'} passes: " + ' | '.join(f"{k} {TM9[j + 1][1] - TM9[j][1]:.0f}s" for j, (k, _) in enumerate(TM9[1:]) if True)
                      + f" || total {TM9[-1][1] - TM9[0][1]:.0f}s", flush=True)
            except Exception: pass
        for h_ in hks:
            try: h_.remove()
            except Exception: pass
