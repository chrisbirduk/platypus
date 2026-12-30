"""1 Dec 2026 kra66-B BYTE-STREAM NAMES AND RELATIONS (inf_units_mode='bytes' with inf_units 1; off by default).

The memory path (sentence store, evidence record, name memory, JEPA / delta memories) finds names and relations WITHOUT a word rule:
  - every sentence read is kept in a reservoir (inf_bytes_res, default 6000); at a sleep, once the reservoir has grown by
    inf_bytes_refresh sentences, a LEXICON is learned on it by minimum description length with the sentences LOWER-CASED and their
    SPACES REMOVED (the word-free readout's method, kra62e: candidate substrings, edge units, hard-EM unigram Viterbi, SPELL bits a byte);
  - a sentence is cut into units by Viterbi on the same lower-cased, space-free bytes; the 300 units found in the most sentences are
    COMMON; a NAME is a run of 1-3 adjacent rare alphabetic units of 4+ bytes (SPAN KEYS, local test F1: memory 0.84-0.90 against
    0.34-0.49 for single units), mapped back to the original bytes (so a two-word name keeps its space);
  - a FACT is read per clause (stretches between punctuation bytes): its two rarest names (fewest sentences in the store) are the
    arguments, the bytes between them (1-40, stripped) the relation - no word list, no capital letter, no space rule;
  - before the first lexicon (the first sleep) no name is found, so nothing is stored.
Replaces, through _set_global, the store's _INF_NAME / _INF_TRIP and the name memory's _nm_isname / _NM_REL / _NM_WORD. Still word-based
(not switched here): the JEPA dream-pair selection (inference.mixing), the JEPA readouts (inference.jepa), self-taught questions, the
merged memory and the fast store's bank keys (inference.store, word events) - they keep their own word or capital-letter heuristics; the
store's window-edge rule (a word cut by the window start or end) also stays. The word-level layer's inference settings (graph linking,
fact bridges, conclusion refresh) stay on: only the reader changes.
"""
import re
import time
import collections
from platypus.inference.wordfree import _cands, _edge, _vit, _costs, _segs, IT

_BY = {'on': False, 'C': None, 'unk': None, 'common': set(), 'res': collections.deque(maxlen=6000), 'n_add': 0, 'n_ref': 0,
       'cache': collections.OrderedDict(), 'seen': set(), 'df': None, 'nref': 0}
_CLAUSE = re.compile(rb'[^.,;:!?()"\n]+')
_WS = (9, 10, 13, 32)


class _BMatch:
    def __init__(s, g, sp): s._g = g; s._sp = sp
    def group(s, i=0): return s._g[i]
    def start(s, i=0): return s._sp[i][0]
    def end(s, i=0): return s._sp[i][1]


def by_note(sent):
    """a sentence read (bytes): into the reservoir the lexicon is learned from"""
    if 20 <= len(sent) <= 300: _BY['res'].append(bytes(sent)); _BY['n_add'] += 1
    if _BY.get('burst') and _BY.get('SEP') is not None and len(sent) <= 2000:     # 5 Dec kra78 BURSTINESS: per-token reads (tf) and EPISODES reached
        try:                                                                  #   (df), an episode = inf_bytes_burst_ep consecutive sentences read
            t_ = bytes(sent).decode('latin-1'); B = _BY.setdefault('B', dict(tf=collections.Counter(), df=collections.Counter(), cur=set(), n=0, ep=0))
            for a, b, _g in _tokens(t_, _BY['SEP'], _BY.get('INNER'), _BY.get('EB') or set()):
                if b - a >= 3: w = t_[a:b]; B['tf'][w] += 1; B['cur'].add(w)
            B['n'] += 1
            if B['n'] % max(1, int(_BY.get('ep', 40))) == 0: B['df'].update(B['cur']); B['cur'] = set(); B['ep'] += 1
        except Exception: pass


def by_burst(w):
    """kra78: Katz burstiness of token w - the episodes it would reach if its reads were spread at random / the episodes it reaches;
    None while it has fewer than 2 reads or no episode has closed"""
    B = _BY.get('B')
    if not B or B['ep'] < 2: return None
    tf = B['tf'].get(w, 0); df = B['df'].get(w, 0) + (1 if w in B['cur'] else 0)
    if tf < 2 or df < 1: return None
    n = B['ep'] + 1; return n * (1 - (1 - 1 / n) ** tf) / df


def _norm(o):
    """original bytes -> (the string the lexicon reads, index of each kept byte in the original). RAW mode (the default from 1 Dec,
    inf_bytes_raw 1): every byte as read - case, spaces and punctuation are ordinary bytes the lexicon may use or not. Otherwise
    lower-cased with whitespace removed (the no-space stress test)."""
    if _BY.get('raw', True): return o.decode('latin-1'), list(range(len(o)))
    s, ix = [], []
    for i, b in enumerate(o):
        if b in _WS: continue
        s.append(chr(b).lower() if b < 128 else '~'); ix.append(i)
    return ''.join(s), ix


def _sep_mdl(T, nmax=6000, ncand=40, guard=0.5):
    """5 Dec kra76 SEPARATORS BY DESCRIPTION LENGTH (litests/sep_mdl.py: Python source, prose, ArXiv, PubMed, law - the edge-rate rule
    dropped the space on code, edge rate 0.43): cut each sentence at every run of separator bytes (a run of ONE repeated byte, e.g.
    indentation, is one symbol); code the units and separator runs with a unigram code plus the lexicon (8 bits a byte + 8 an entry);
    greedily add the byte that shortens the total most, while any does. No assumption about prose."""
    import math
    T = T if len(T) <= nmax else [T[int(i * len(T) / nmax)] for i in range(nmax)]
    def cut(s, S):
        out = []; i = 0; n = len(s)
        while i < n:
            j = i + 1
            if s[i] in S:
                while j < n and s[j] == s[i]: j += 1
            else:
                while j < n and s[j] not in S: j += 1
            out.append(s[i:j]); i = j
        return out
    def dl(S):
        c = collections.Counter(u for s in T for u in cut(s, S)); tot = sum(c.values())
        return -sum(v * math.log2(v / tot) for v in c.values()) + sum(8 * (len(u) + 1) for u in c)
    def standalone(S, b):                                                      # GUARD (5 Dec, kra76 local run: on the first sleep's small
        whole = collections.Counter(u for s in T for u in cut(s, S) if u[0] not in S)   #   reservoir the code also took 17 letters, rule-world
        new = ok = 0                                                           #   facts read 0/87): the pieces a separator cuts a unit into
        for u, c in whole.items():                                             #   must mostly be units in their own right elsewhere ('word'
            if b not in u or not u.strip(b): continue                          #   in 'word,'), not fragments ('wa' in 'was'). Offline: 715
            for p9 in u.split(b):                                              #   Gutenberg lines F1 0.40 -> 0.95; no change on larger samples
                if p9: new += c; ok += c * (p9 in whole)
        return ok / max(1, new)
    def alone(S, b):                                                          # kra78 GUARD 2 (kra76 GPU: Gutenberg took the letter 'I'): a byte
        tot = sum(s.count(b) for s in T)                                       #   that is mostly a WHOLE UNIT on its own ('I') is a unit, not a
        return sum(c for s in T for c in [cut(s, S).count(b)]) / max(1, tot)   #   separator: the space already cuts it out
    cand = [b for b, _ in collections.Counter(ch for s in T for ch in s).most_common(ncand)]; S = set(); cur = dl(S)
    while True:
        best = min(((dl(S | {b}), b) for b in cand if b not in S and (not S or (standalone(S, b) >= guard and alone(S, b) < 0.5))), default=None)
        if best is None or best[0] >= cur: break
        cur = best[0]; S.add(best[1])
    for b in sorted(S):                                                       # kra78: and afterwards (a byte taken FIRST, before the space,
        if len(S) > 1 and alone(S - {b}, b) >= 0.5: S.discard(b)               #   escapes the guards): drop a separator the others leave standing alone
    return S


def by_refresh(cfg, vis, force=False):
    """learn the lexicon on the reservoir (at a sleep, when it has grown enough)"""
    if not force and _BY['C'] is not None and _BY['n_add'] - _BY['n_ref'] < int(getattr(cfg, 'inf_bytes_refresh', 1500)): return
    _BY['raw'] = bool(int(getattr(cfg, 'inf_bytes_raw', 1)))
    T = [t for t in (_norm(o)[0] for o in _BY['res']) if len(t) >= 10]
    if len(T) < 200: return
    t0 = time.time(); FR = _cands(T); BYTES = {w for w in FR if len(w) == 1}; EU = {} if _BY['raw'] else _edge(T)   # (raw: no hand edge rule)
    SPELL = float(getattr(cfg, 'inf_wordfree_spell', 4.0)); lex = dict(FR)
    for w, c in EU.items(): lex[w] = max(lex.get(w, 0), c)
    for _ in range(int(getattr(cfg, 'inf_bytes_iters', IT))):
        C, unk = _costs(lex); new = collections.Counter()
        for s in T: cu, _ = _vit(s, C, unk); new.update(_segs(s, cu))
        C2, unk2 = _costs(new); keep = {}
        for w, c in new.items():
            if len(w) == 1 or w in EU or c * (_vit(w, C2, unk2, False)[1] - C2[w]) > SPELL * (len(w) + 1): keep[w] = c
        for b_ in BYTES: keep.setdefault(b_, 1)
        lex = keep
    C, unk = _costs(lex); sf = collections.Counter()
    for s in T: sf.update(set(_segs(s, _vit(s, C, unk)[0])))
    thr = max(3, int(float(getattr(cfg, 'inf_bytes_frac', 0.004)) * len(T)))   # COMMON: the 300 most widespread units, and every unit in more than
    common = {w for w, _ in sf.most_common(int(getattr(cfg, 'inf_bytes_common', 300)))} | {w for w, c in sf.items() if c > thr}   #   0.4% of the sentences
    occ = collections.Counter(); edg = collections.Counter()                  # LEARNED SEPARATORS: a byte that (almost) always sits at a unit's
    for s in T:                                                                #   edge in the learned cut; the commonest one may sit INSIDE a name
        b = [0] + sorted(_vit(s, C, unk)[0]) + [len(s)]                        #   ('New York'), the others end a clause. Nothing names these bytes.
        for x, y in zip(b, b[1:]):
            for i in range(x, y): occ[s[i]] += 1; edg[s[i]] += (i == x or i == y - 1)
    tot_ = max(1, sum(occ.values()))                                           #   (a byte of 0.4%+ of the text at a unit edge 75%+ of the time;
    SEP0 = _BY.get('SEP') or set(); kp_ = float(getattr(cfg, 'inf_bytes_sep_keep', 0.6))   # HYSTERESIS (1 Dec): a separator learned before stays one while
    SEP = {c for c, n_ in occ.items() if n_ >= max(50, 0.004 * tot_) and edg[c] / n_ >= (kp_ if c in SEP0 else float(getattr(cfg, 'inf_bytes_sep', 0.75)))}   #   its edge
    if int(getattr(cfg, 'inf_bytes_sep_mdl', 0)):                             # 5 Dec kra76: separators by description length JOIN the edge-rate ones
        nm_ = int(getattr(cfg, 'inf_bytes_sep_mdl_n', 6000)); M_ = _sep_mdl(T, nm_); _BY['sep_prov'] = _BY.get('sep_prov') or {}   #   (guarded run: alone it took only ' ' on the first
        if int(getattr(cfg, 'inf_bytes_sep_prov', 0)):                        # kra165v SHORTLIST AND REASSESS: a NEW separator found only by
            new_ = M_ - SEP - SEP0; pv0_ = dict(_BY['sep_prov']); ag_ = {}     #   description length (not by edge rate, not confirmed before) is
            if new_:                                                           #   re-found on three disjoint thirds of the reservoir: all three
                P_ = [_sep_mdl(T[i_::3], max(1, nm_ // 3)) for i_ in range(3)]   #   agree -> accepted now; fewer -> PROVISIONAL, reassessed at the
                ag_ = {c: sum(c in p_ for p_ in P_) for c in new_}             #   next refresh on the grown reservoir (accepted then when 2+ of 3
            acc_ = {c for c, a_ in ag_.items() if a_ >= 3 or (a_ >= 2 and c in pv0_)}   #   agree); one not re-found drops off the shortlist
            _BY['sep_prov'] = {c: a_ for c, a_ in ag_.items() if c not in acc_}
            M_ = (M_ - new_) | acc_
        SEP = set(SEP) | M_
                                                                       #   reservoir, '.' stayed on names, rule-world facts read 0/87);
                                                                       #   together: prose keeps ' ' , . and code gains the space
    _BY['sep_rej'] = {}
    if int(getattr(cfg, 'inf_bytes_sep_guard', 0)) and len(SEP) > 1:           # 17 Dec kra147 SEPARATOR EDGE TEST (audit 16 Dec: local runs learned
        top_ = max(SEP, key=lambda c: occ[c])                                  #   'A', 'E', 'R', 'Z' as separators, so names lost their first letter,
        for c in sorted(SEP - {top_}):                                         #   'Anbelzo' read as 'nbelzo'; rule-world facts 1.00 -> 0.67): the
            oth_ = ''.join(SEP - {c}); T0c = collections.Counter()             #   edge-byte test, applied to each separator but the commonest (whose
            for s in T: T0c.update(re.split('[' + re.escape(oth_) + ']+', s))  #   tokens the test reads): split by the OTHER separators, a token with
            al_ = ok_ = aw_ = ow_ = 0                                          #   the byte at its edge, stripped of it, must be read on its own
            for tk, n_ in T0c.items():                                         #   elsewhere ('word,' -> 'word'); a capital is not ('Anbelzo' ->
                if len(tk) >= 2 and (tk[0] == c or tk[-1] == c) and tk.strip(c):   #   'nbelzo', 'At' -> 't'). Share = the larger of: over
                    h_ = T0c.get(tk.strip(c), 0) > 0; aw_ += n_; ow_ += n_ * h_    #   reads, and over distinct tokens read twice or more
                    if n_ >= 2: al_ += 1; ok_ += h_                            #   (offline, sepfix/t_sep.py, 4 reservoir mixes: letters 0.12-0.38,
            sh_ = max(ow_ / aw_ if aw_ else 1.0, ok_ / al_ if al_ else 0.0)    #   punctuation 0.59-0.96, '$' 0.59-0.89)
            if sh_ < 0.5: _BY['sep_rej'][c] = round(sh_, 2)
        SEP = SEP - set(_BY['sep_rej'])
    _BY['sep_cls'] = {}
    ct_ = float(getattr(cfg, 'inf_bytes_sep_class', 0.0))
    if ct_ > 0 and len(SEP) > 1 and (SEP0 or int(getattr(cfg, 'inf_bytes_sep_class_v1', 0))):   # kra165v: also at the first refresh                                             # 23 Dec kra165r SEPARATOR CLASS TEST (GPU kra165o visit 4: after ArXiv
        top_ = max(SEP, key=lambda c: occ[c]); nw_ = sorted(SEP - SEP0 - {top_})   #   and PubMed the digits 0 1 2 were learned as separators, every
        if nw_:                                                                #   year shredded, date answers EM 0.32 -> 0.00): BYTE CLASSES learned
            import numpy as _np                                                #   from two context views (the byte before, the byte
            R_ = [_sep_class_runs(T, nw_, K_, seed=sd_) for K_ in (6, 8, 10, 12) for sd_ in (0, 1)]   # 8 class models (4 class counts x 2 starts):
            sh_ = {c: float(_np.median([r_.get(c, 0.0) for r_ in R_])) for c in nw_}   #   their MEDIAN share (one class count alone is fragile)
            for c in nw_:                                                      #   after); a NEW separator mostly inside runs of 3+ bytes of its own
                if sh_.get(c, 0.0) >= ct_: _BY['sep_cls'][c] = round(sh_[c], 2)   #   class (2+ different bytes: '2018') is refused; one read before
            SEP = SEP - set(_BY['sep_cls'])                                    #   stays (offline: digits 0.36-0.83, brackets and commas 0.00-0.24)
    _BY['erate'] = {c: round(edg[c] / occ[c], 2) for c, _ in occ.most_common(6)}   #   rate stays above inf_bytes_sep_keep (a lexicon of phrases on LaTeX-heavy text
    INNER = max(SEP, key=lambda c: occ[c]) if SEP else None                    #   once took the space out: kra66-B safety run, visit 3); edge rates printed
    if _BY.get('INNER') in SEP: INNER = _BY['INNER']                           #   the byte inside names stays the same while it is still a separator
    PAIR = collections.Counter()                                               # NAME PAIRS: two units read either side of one inner separator
    if INNER is not None:                                                      #   ('North' ' ' 'Korea'), counted to decide when a name spans it
        for s in T:
            b = [0] + sorted(_vit(s, C, unk)[0]) + [len(s)]; prev = None; gap = False
            for x, y in zip(b, b[1:]):
                core = s[x:y].strip(''.join(SEP))
                if not core: gap = gap or (s[x:y] == INNER); prev = prev if s[x:y] == INNER else None; continue
                if prev is not None and (gap or s[x] == INNER): PAIR[(prev, core)] += 1
                prev = core if not any(c in SEP and c != INNER for c in s[x:y]) else None; gap = s[y - 1] == INNER
    TOKC = collections.Counter(); TPAIR = collections.Counter(); EB = set()     # TOKENS: stretches between learned separators; EDGE BYTES: bytes
    if INNER is not None:                                                      #   found (almost) only at a token's edge (punctuation, learned);
        sj_ = ''.join(SEP); te = collections.Counter(); to = collections.Counter(); T0 = collections.Counter()   #   common tokens = in the most sentences
        for s in T:
            for tk in re.split('[' + re.escape(sj_) + ']+', s):
                T0[tk] += 1
                for i_, c in enumerate(tk): to[c] += 1; te[c] += (i_ == 0 or i_ == len(tk) - 1)
        tt_ = max(1, sum(to.values())); cand_ = {c for c, n_ in to.items() if n_ >= max(20, 0.0005 * tt_) and te[c] / n_ >= 0.9}
        okc = collections.Counter(); alc = collections.Counter()                #   an edge byte is one whose token, without it, is read on its own
        for tk, n_ in T0.items():                                              #   ('Smith,' -> 'Smith'): a capital ('Smith' -> 'mith') is not
            if len(tk) < 2: continue
            for c in {tk[0], tk[-1]} & cand_:
                alc[c] += 1; okc[c] += (T0.get(tk.strip(c), 0) > 0)              #   (counted over distinct tokens, so 'The' -> 'he' does not carry 'T')
        EB = {c for c in cand_ if alc[c] and okc[c] / alc[c] >= 0.5}
        for s in T:
            toks = _tokens(s, SEP, INNER, EB); TOKC.update({s[a:b] for a, b, _ in toks})
            for (a1, b1, g1), (a2, b2, g2) in zip(toks, toks[1:]):
                if g2 == 'inner': TPAIR[(s[a1:b1], s[a2:b2])] += 1
        TCOM = {w for w, _ in TOKC.most_common(int(getattr(cfg, 'inf_bytes_common', 300)))} | {w for w, c in TOKC.items() if c > thr}
        df_ = _BY.get('df')                                                    # window counts: read before the first lexicon they were not
        if df_ is not None:                                                    #   counted, so each token's count is at least its sentence count
            for w, c in TOKC.items():                                          #   in the reservoir
                k_ = w.encode('latin-1')
                if df_.get(k_, 0) < c: df_[k_] = c
    else: TCOM = set()
    _BY['burst'] = float(getattr(cfg, 'inf_bytes_burst', 0)); _BY['burst_ro'] = bool(int(getattr(cfg, 'inf_bytes_burst_readout', 0))); _BY['ep'] = int(getattr(cfg, 'inf_bytes_burst_ep', 40)); _BY.setdefault('brej', collections.Counter())   # kra78
    _BY.update(C=C, unk=unk, common=common, n_ref=_BY['n_add'], FR=FR, thr=thr, SEP=SEP, INNER=INNER, PAIR=PAIR, EB=EB, TCOM=TCOM, TPAIR=TPAIR); _BY['cache'].clear(); _BY['nref'] += 1
    ex = []; ne = 0; nm = 0
    for o in list(_BY['res'])[-400:]:
        es = by_entities(o); ne += len(es); nm += len({k for k in (o[a:b] for a, b in es)}) >= 2
        if len(ex) < 8: ex += [o[a:b].decode('latin-1', 'replace') for a, b in es][:2]
    rwx = re.compile(rb'^(\S+) (is a child of|is a grandchild of|is supervised by|is overseen by) (\S+?)\.$'); ok_ = 0; nr_ = 0; bad_ = []   # READOUT (evaluation only):
    for o in _BY['res']:                                                        #   the rule world's planted facts read back exactly
        mm = rwx.match(o)
        if not mm: continue
        nr_ += 1; t_ = ByTrip().search(o)
        if t_ is not None and (t_.group(1), t_.group(2), t_.group(3)) == (mm.group(1), mm.group(2), mm.group(3)): ok_ += 1
        elif len(bad_) < 4: bad_.append((o.decode('latin-1'), tuple(x.decode('latin-1') for x in (t_.group(1), t_.group(2), t_.group(3))) if t_ else None))
    print(f"  [BYTE NAMES | visit {vis + 1}] lexicon {len(lex)} units learned on {len(T)} sentences read ({'raw bytes' if _BY['raw'] else 'lower-cased, spaces removed'}; refresh {_BY['nref']}) | "
          f"learned separators {sorted(repr(c) for c in SEP)} (edge rates {_BY['erate']}), inside names {INNER!r}{(', REFUSED as separators (edge test, share read on their own) ' + str(_BY['sep_rej'])) if _BY.get('sep_rej') else ''}{(', REFUSED as separators (class test, share inside class runs) ' + str(_BY['sep_cls'])) if _BY.get('sep_cls') else ''}{(', PROVISIONAL separators (description length only, samples of 3 agreeing; reassessed next refresh) ' + str(_BY['sep_prov'])) if _BY.get('sep_prov') else ''}, token-edge bytes {''.join(sorted(_BY.get('EB') or []))!r} | "
          f"{len(common)} common units | names a sentence {ne / 400:.2f}, sentences with 2+ names {nm / 400:.2f} (last 400) | e.g. {ex[:8]} | RULE-WORLD FACTS READ EXACTLY "
          f"{ok_}/{nr_} (evaluation only), misread e.g. {bad_} ({time.time() - t0:.0f}s)", flush=True)
    by_split_readout(vis)
    if _BY.get('burst'):                                                      # kra78 readout
        B = _BY.get('B') or {}; rj = _BY.get('brej') or collections.Counter(); bs = [x for x in (by_burst(w) for w in list((B.get('tf') or {}))[:20000]) if x is not None]
        print(f"  [BYTE NAMES, BURSTINESS | visit {vis + 1}] {B.get('ep', 0)} episodes of {_BY['ep']} sentences, {len(B.get('tf') or {})} tokens counted; "
              f"measurable {len(bs)}, share bursty (>= {_BY['burst']:g}) {sum(x >= _BY['burst'] for x in bs) / max(1, len(bs)):.2f} | rare tokens {'that WOULD be refused (readout only)' if _BY.get('burst_ro') else 'REFUSED'} as names "
              f"(not bursty) {sum(rj.values())} reads, e.g. {[w for w, _ in rj.most_common(15)]}", flush=True); rj.clear()


def _seg_o(o):
    s, ix = _norm(o); cu, _ = _vit(s, _BY['C'], _BY['unk']); b = [0] + sorted(cu) + [len(s)]
    return s, ix, [(x, y, s[x:y]) for x, y in zip(b, b[1:])]


def by_entities(o):
    """name spans (start, end) in the original bytes. Units are classed on their letters (a unit's leading / trailing punctuation is
    set aside): RARE (not common), SHORT COMMON (1-3 letters) or a BREAK (a long common unit, or no letters). A candidate is a run of
    up to 5 rare / short common units with no punctuation between. A short common unit at the run's START stays only if the run with it
    recurs (3+ times read) and at least half as often as without it ('in' + 'northkorea' goes, 'zo' + 'orbel' stays); at its END, at
    least 0.9 as often. A run of short common units alone is a name only if it recurs but is not widespread
    ('qui' + 'qui', not 'in' + 'the'). 4+ bytes; then edge repair."""
    if _BY['C'] is None or not o: return []
    o = bytes(o); ca = _BY['cache']
    if o in ca: ca.move_to_end(o); return ca[o]
    s, ix, units = _seg_o(o); cm = _BY['common']; FR = _BY.get('FR') or {}; thr = _BY.get('thr', 16); out = []
    raw = _BY.get('raw', True); SEP = _BY.get('SEP') or set(); IN = _BY.get('INNER')
    if raw and SEP:
        out = _ents_tok(s) if IN is not None else _ents_raw(s, units, cm, FR, SEP, IN)
        ca[o] = out
        if len(ca) > 20000: ca.popitem(last=False)
        for a, b in out: _BY['seen'].add(o[a:b])
        if len(_BY['seen']) > 200000: _BY['seen'].clear()
        return out
    cls = []
    for x, y, w in units:
        a = x; b = y
        if raw:                                                                # RAW: a unit's core = without learned separators at its edges
            while a < b and s[a] in SEP: a += 1
            while b > a and s[b - 1] in SEP: b -= 1
            core = s[a:b]
            if not core:
                if w == IN: cls.append(('I', x, y, False, False))             # one inner separator: a name may continue across it
                else: cls.append(('B', a, b, True, True))
                continue
            if any(c in SEP and c != IN for c in core): cls.append(('B', a, b, True, True)); continue
            k = 'R' if core not in cm else ('S' if len(core) <= 3 else 'B')
            cls.append((k, a, b, any(c != IN for c in s[x:a]), any(c != IN for c in s[b:y]), IN in s[x:a], IN in s[b:y])); continue
        while a < b and not s[a].isalpha(): a += 1
        while b > a and not s[b - 1].isalpha(): b -= 1
        core = s[a:b]
        if not core or not core.isalpha(): cls.append(('B', a, b, True, True)); continue
        k = 'R' if core not in cm else ('S' if len(core) <= 3 else 'B')
        cls.append((k, a, b, a > x, b < y))                                    # punctuation before / after the letters
    if raw:                                                                    # inner separators: kept only between two name units; a unit's
        cl2 = []                                                               #   own inner separator at its edge (' paris') does not break
        for t, c in enumerate(cls):
            if c[0] == 'I':
                if cl2 and cl2[-1][0] in 'RS' and t + 1 < len(cls) and cls[t + 1][0] in 'RS': cl2.append(c)
                else: cl2.append(('B', c[1], c[2], True, True))
            else: cl2.append(c)
        cls = cl2
    fr = lambda a, b: FR.get(s[a:b], 0) if b - a <= 14 else 3               # (longer than the counted substrings: treated as recurring)
    n = len(cls); i = 0
    while i < n:
        if cls[i][0] in 'BI': i += 1; continue
        j = i + 1; stop = cls[i][4]
        while j < n and j - i < 9 and not stop and cls[j][0] != 'B' and not cls[j][3]: stop = cls[j][4]; j += 1
        run = cls[i:j]; i = j
        while run and run[-1][0] == 'I': run = run[:-1]
        nu = [c for c in run if c[0] != 'I']
        if len(nu) > 5: run = run[:[t for t, c in enumerate(run) if c[0] != 'I'][4] + 1]
        if any(c[0] == 'R' for c in run):
            sepd = lambda c, d: raw and (c[0] == 'I' or (len(c) > 5 and c[5 + d]))   # RAW: a short common unit joins a name only when glued to it,
            while run and run[0][0] == 'S' and len(run) > 1:                       #   never across a separator ('in' + ' ' + 'North Korea' -> 'North Korea')
                nx = 1 + (run[1][0] == 'I'); a, b, a2 = run[0][1], run[-1][2], run[nx][1]
                if not (sepd(run[1], 0) or sepd(run[0], 1)) and fr(a, b) >= 3 and fr(a, b) >= _BY.get('lead', 0.5) * fr(a2, b): break
                run = run[nx:]
            while run and run[-1][0] == 'S' and len(run) > 1:
                pv = 1 + (run[-2][0] == 'I'); a, b, b2 = run[0][1], run[-1][2], run[-1 - pv][2]
                if not (sepd(run[-2], 1) or sepd(run[-1], 0)) and fr(a, b) >= 3 and fr(a, b) >= _BY.get('trail', 0.9) * fr(a, b2): break
                run = run[:-pv]
        else:
            a, b = run[0][1], run[-1][2]
            if not (3 <= fr(a, b) <= thr): continue
        if not run: continue
        a0, b0 = run[0][1], run[-1][2]
        if b0 - a0 - sum(c[2] - c[1] for c in run if c[0] == 'I') >= 4:
            x0, x1 = (a0, b0) if raw else _trim(s, a0, b0); out.append((ix[x0], ix[x1 - 1] + 1))
    ca[o] = out
    if len(ca) > 20000: ca.popitem(last=False)
    for a, b in out: _BY['seen'].add(o[a:b])
    if len(_BY['seen']) > 200000: _BY['seen'].clear()
    return out


def _tokens(s, SEP, IN, EB):
    """(start, end, gap) of each token: a stretch between learned separators with token-edge bytes stripped; gap = 'inner' when only one
    inner separator lies between it and the previous token, else 'break'"""
    out = []; i = 0; n = len(s); gap = 'break'
    while i < n:
        if s[i] in SEP or s[i] in EB:
            gap = 'inner' if (s[i] == IN and out and out[-1][1] == i) else 'break'
            i += 1; continue
        j = i
        while j < n and s[j] not in SEP and s[j] not in EB: j += 1
        out.append((i, j, gap if out else 'break')); gap = 'break'; i = j
    return out


def by_split_note(w, ss):
    """kra165d STORE SPLIT READOUT: per candidate byte (a learned separator or edge byte other than the inner one) its reads, the share
    followed by the inner separator and the share followed by a line break or the window end; and the boundaries a LEARNED rule finds
    (candidates followed by the inner separator or a line end in >= 0.9 of reads, and ending a line at >= 2x the candidates' mean rate) against the [.!?] rule"""
    if _BY.get('INNER') is None: return
    R = _BY.setdefault('split_ro', {'c': collections.Counter(), 'fi': collections.Counter(), 'fe': collections.Counter(), 'tp': 0, 'fp': 0, 'fn': 0, 'n': 0})
    t = bytes(w).decode('latin-1'); IN = _BY['INNER']; cand = (set(_BY['SEP']) | set(_BY.get('EB') or set())) - {IN}
    for i, ch in enumerate(t):
        if ch in cand:
            R['c'][ch] += 1; nx = t[i + 1] if i + 1 < len(t) else ''
            R['fi'][ch] += (nx == IN); R['fe'][ch] += (nx in ('', '\n', '\r'))
    rule = set(m.end() for m in re.finditer(r'(?<=[.!?])\s+', t))
    tot = sum(R['c'].values()) or 1; fe_all = sum(R['fe'].values()) / tot
    TERM = {c for c, n in R['c'].items() if n >= 50 and (R['fi'][c] + R['fe'][c]) / n >= 0.9 and R['fe'][c] / n >= 2 * fe_all}
    lrn = set(i + 2 for i, ch in enumerate(t[:-1]) if ch in TERM and t[i + 1] in (IN, '\n', '\r'))
    R['tp'] += len(rule & lrn); R['fp'] += len(lrn - rule); R['fn'] += len(rule - lrn); R['n'] += 1; R['TERM'] = TERM


def by_split_readout(vis):
    R = _BY.get('split_ro')
    if not R or not R['n']: return
    tot = sum(R['c'].values()) or 1; fe_all = sum(R['fe'].values()) / tot
    rows = ' | '.join(f"{c!r} {n}: then inner {R['fi'][c] / n:.2f}, line end {R['fe'][c] / n:.2f}" for c, n in R['c'].most_common(8))
    p = R['tp'] / max(1, R['tp'] + R['fp']); r = R['tp'] / max(1, R['tp'] + R['fn'])
    print(f"  [STORE SPLIT, LEARNED BOUNDARIES | visit {vis + 1}] (kra165d readout; nothing stored changes) {R['n']} windows | candidates (learned separators / edge bytes, "
          f"not the inner {_BY['INNER']!r}): {rows} (line end over all candidates {fe_all:.3f}) || LEARNED terminal bytes {sorted(R.get('TERM') or [])}: boundaries vs the "
          f"[.!?] rule precision {p:.2f}, recall {r:.2f} (agree {R['tp']}, learned only {R['fp']}, rule only {R['fn']})", flush=True)
    _BY['split_ro'] = None


def by_alltokens(o):
    """every token of a window (learned separators and edge bytes), for the window counts the rarity limit reads - as the word reader counts
    every word, not only names (kra66-B local: counting names only left common words 'rare' and wrote 885 junk conclusions)"""
    if _BY.get('INNER') is None or not _BY.get('raw', True): return ByName().findall(o)
    s = bytes(o).decode('latin-1'); return [s[a:b].encode('latin-1') for a, b, _ in _tokens(s, _BY['SEP'], _BY['INNER'], _BY.get('EB') or set()) if b - a >= 3]


def _sep_class_runs(T, cands, K, seed=0):
    """kra165r: learned byte classes (k-means on each byte's distributions of the byte before and the byte after, Hellinger) and, per
    candidate byte, the share of its reads inside a run of 3+ bytes of its own class with 2+ different bytes"""
    import numpy as _np
    occ = collections.Counter()
    for t in T: occ.update(t)
    V = [b for b, n in occ.most_common() if n >= 50]; ix = {b: i for i, b in enumerate(V)}; n = len(V)
    if n < K + 2: return {}
    Lc = _np.zeros((n, n)); Rc = _np.zeros((n, n))
    for t in T:
        for x, y in zip(t, t[1:]):
            i, j = ix.get(x), ix.get(y)
            if i is not None and j is not None: Rc[i, j] += 1; Lc[j, i] += 1
    X = _np.sqrt(_np.hstack([Lc / (Lc.sum(1, keepdims=True) + 1), Rc / (Rc.sum(1, keepdims=True) + 1)]))
    rng = _np.random.default_rng(seed); C = X[rng.choice(n, K, replace=False)]
    for _ in range(50):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        C = _np.stack([X[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(K)])
    cl = {V[i]: int(lab[i]) for i in range(n)}; cs = set(cands); tot = collections.Counter(); inr = collections.Counter()
    for t in T:
        i = 0; L = len(t)
        while i < L:
            k = cl.get(t[i]); j = i + 1
            while j < L and k is not None and cl.get(t[j]) == k: j += 1
            run = t[i:j]; long_ = j - i >= 3 and len(set(run)) >= 2
            for c in run:
                if c in cs: tot[c] += 1; inr[c] += long_
            i = j
    return {c: inr[c] / tot[c] for c in cands if tot[c]}


def _ents_tok(s):
    """RAW BYTES, learned separators (an inner separator found): a NAME is a token that is not common, or 2-4 such tokens read with one inner
    separator between them that were read together 3+ times ('North Korea', 'World War II'); clause and token breaks are learned bytes."""
    SEP, IN, EB, TC, TP = _BY['SEP'], _BY['INNER'], _BY.get('EB') or set(), _BY.get('TCOM') or set(), _BY.get('TPAIR') or {}
    toks = _tokens(s, SEP, IN, EB); out = []; i = 0; n = len(toks)
    df = _BY.get('df') or {}; mx = _BY.get('mx', 10 ** 9); st = _BY.get('sticky') or ()   # as the word reader: a name is RARE in the windows read
    rare = lambda w: w.encode('latin-1') in st or (w not in TC and df.get(w.encode('latin-1'), 0) <= mx)   #   (inf_df), or once a fact's argument
    bt_ = float(_BY.get('burst') or 0)
    if bt_ > 0:                                                               # kra78: a rare token is a name only if it is also BURSTY (or not
        rare0 = rare                                                          #   yet measurable); a fact's argument (sticky) stays a name
        def rare(w, rare0=rare0):
            if not rare0(w): return False
            if w.encode('latin-1') in st: return True
            b9 = by_burst(w); ok9 = b9 is None or b9 >= bt_
            if not ok9: _BY['brej'][w] += 1
            return ok9 or _BY.get('burst_ro', False)                         # readout only: counted, not applied
    while i < n:
        a, b, _ = toks[i]; w = s[a:b]
        if b - a < 3 or not rare(w): i += 1; continue
        j = i + 1; last = w
        while j < n and j - i < 4:
            a2, b2, g2 = toks[j]; w2 = s[a2:b2]
            if g2 == 'inner' and rare(w2) and TP.get((last, w2), 0) >= 3: b = b2; last = w2; j += 1; continue
            break
        out.append((a, b)); i = j
    return out


def _ents_raw(s, units, cm, FR, SEP, IN):
    """RAW BYTES with learned separators: a name is built from RARE units (not common); short common units (1-3 bytes) glued to it with
    no separator between join as before (recurrence rules); a name crosses ONE inner separator only from a rare unit to a rare unit that
    were read together 3+ times ('North' + 'Korea', 'World War' + 'II'), never to or through a common unit."""
    PAIR = _BY.get('PAIR') or {}; sj = ''.join(SEP); U = []
    for x, y, w in units:
        a, b = x, y
        while a < b and s[a] in SEP: a += 1
        while b > a and s[b - 1] in SEP: b -= 1
        core = s[a:b]
        if not core or any(c in SEP and c != IN for c in core): U.append(None if (core or w != IN) else 'I'); continue
        k = 'R' if core not in cm else ('S' if len(core) <= 3 else None)
        U.append(None if k is None else (k, a, b, core, a > x, b < y))       # separator before / after its letters
    fr = lambda a, b: FR.get(s[a:b], 0) if b - a <= 14 else 3
    out = []; i = 0; n = len(U)
    while i < n:
        u = U[i]
        if not isinstance(u, tuple) or u[0] != 'R': i += 1; continue
        a0, b0, last = u[1], u[2], u[3]; j = i + 1; post = u[5]
        if i > 0 and isinstance(U[i - 1], tuple) and U[i - 1][0] == 'S' and not U[i - 1][5] and not u[4]:   # a glued short piece before it
            p = U[i - 1]
            if fr(p[1], b0) >= 3 and fr(p[1], b0) >= _BY.get('lead', 0.5) * fr(a0, b0): a0 = p[1]
        while j < n:
            v = U[j]
            if v == 'I':
                if j + 1 < n and isinstance(U[j + 1], tuple) and U[j + 1][0] == 'R' and not U[j + 1][4] and PAIR.get((last, U[j + 1][3]), 0) >= 3:
                    j += 1; continue
                break
            if not isinstance(v, tuple): break
            sepb = post or v[4] or U[j - 1] == 'I'
            if sepb:
                if v[0] == 'R' and PAIR.get((last, v[3]), 0) >= 3: b0, last, post = v[2], v[3], v[5]; j += 1; continue
                break
            if v[0] == 'R' or (fr(a0, v[2]) >= 3 and fr(a0, v[2]) >= _BY.get('trail', 0.9) * fr(a0, b0)): b0, last, post = v[2], v[3], v[5]; j += 1; continue
            break
        i = j
        if b0 - a0 >= 4: out.append((a0, b0))
    return out


def _trim(s, x0, x1):
    """EDGE REPAIR: a learned cut can glue to a name the start of a common phrase that runs on past it ('kaduqui' + 'reports', the
    common unit being 'reportsto') or the end of one that began before it ('a' + 'fter' + 'worldwarii'). A 3-8 byte piece is cut off
    the name's end when it and the bytes after the name form a common unit longer than the piece (and off its start likewise), while
    4+ bytes remain; a common word that merely ends a name ('england') stays."""
    cm = _BY['common']; n = len(s)
    for k in range(min(8, x1 - x0 - 4), 2, -1):
        if any(s[x1 - k:x1 - k + L] in cm for L in range(k + 1, min(15, n - (x1 - k)) + 1)): x1 -= k; break
    for k in range(min(8, x1 - x0 - 4), 2, -1):
        if any(s[x0 + k - L:x0 + k] in cm for L in range(k + 1, min(15, x0 + k) + 1)): x0 += k; break
    return x0, x1


class ByName:
    """drop-in for the name pattern"""
    def finditer(s, b_):
        b_ = bytes(b_)
        for a, b in by_entities(b_): yield _BMatch((b_[a:b],), ((a, b),))
    def findall(s, b_): return [m.group(0) for m in s.finditer(b_)]
    def search(s, b_): return next(s.finditer(b_), None)
    def match(s, b_):
        m = s.search(b_); return m if (m is not None and m.start() == 0) else None
    def fullmatch(s, b_): return _BMatch((bytes(b_),), ((0, len(b_)),)) if by_isname(b_) else None


def by_chainread(b_):
    """12 Dec kra122 (inf_bytes_chainread): a CHAIN-FORM statement 'A r B > C' is read as 'A r C' - the byte-name span that ends right before
    the ' > ' marker is dropped with the marker (the word reader's kra23 rule did this with a word pattern; GPU kra121 v5-v6: the byte reader
    recorded 'A r B > C' as (A, r, B), and the relational module then merged 'is a grandchild of' INTO 'is a child of')"""
    if b' > ' not in b_: return b_
    for a, e in sorted(by_entities(b_), reverse=True):
        if b_[e:e + 3] == b' > ': b_ = b_[:a] + b_[e + 3:]
    return b_


class ByTrip:
    """drop-in for the fact pattern: per clause, the two rarest names are the arguments, the bytes between them (1-40) the relation"""
    def finditer(s, b_):
        b_ = bytes(b_)
        if _BY.get('chainread'): b_ = by_chainread(b_)
        es = by_entities(b_); df = _BY.get('df') or {}
        if _BY.get('raw', True) and _BY.get('SEP') is not None:
            br = ''.join(re.escape(c) for c in sorted(set(_BY['SEP']) | set(_BY.get('EB') or ())) if c != _BY.get('INNER'))
            cls_ = re.finditer(('[^' + br + ']+').encode('latin-1'), b_) if br else iter([re.match(rb'(?s).*', b_)])
        else: cls_ = _CLAUSE.finditer(b_)
        for cl in cls_:
            c0, c1 = cl.start(), cl.end(); ee = [(a, b) for a, b in es if a >= c0 and b <= c1]
            if len(ee) < 2: continue
            two = sorted(sorted(ee, key=lambda p: (df.get(b_[p[0]:p[1]], 0), p[0]))[:2])
            (a0, a1), (c0_, c1_) = two; A = b_[a0:a1]; C = b_[c0_:c1_]; mid = b_[a1:c0_]
            sp = bytes(sorted({ord(c) for c in set(_BY.get('SEP') or ()) | set(_BY.get('EB') or ())})) if _BY.get('raw', True) else None
            r = mid.strip(sp) if sp else mid.strip()
            if A == C or not (1 <= len(r) <= 40): continue
            r0 = a1 + (len(mid) - len(mid.lstrip(sp) if sp else mid.lstrip()))
            yield _BMatch((b_[a0:c1_], A, r, C), ((a0, c1_), (a0, a1), (r0, r0 + len(r)), (c0_, c1_)))
    def search(s, b_): return next(s.finditer(b_), None)
    def findall(s, b_): return [m.group(0) for m in s.finditer(b_)]


def by_isname(b):
    """a name: a span the reader found as a name, or a string that is one name on its own"""
    b = bytes(b) if not isinstance(b, bytes) else b
    if b in _BY['seen']: return True
    es = by_entities(b); return len(es) == 1 and es[0] == (0, len(b))


class ByRel:
    """drop-in for the relation-phrase pattern: 1-40 characters, no sentence break"""
    def match(s, r):
        if isinstance(r, (bytes, bytearray)): r = bytes(r).decode('latin-1', 'replace')
        if _BY.get('raw', True) and _BY.get('SEP') is not None:
            return True if (1 <= len(r.strip()) <= 40 and not any(c in _BY['SEP'] and c != _BY.get('INNER') for c in r.strip())) else None
        return True if (1 <= len(r.strip()) <= 40 and not re.search(r'[.!?\n]', r)) else None


def by_ready():
    """kra165j: the byte reader is on and has a lexicon (before its first lexicon, callers keep their earlier rule)"""
    return bool(_BY.get('on') and _BY.get('C') is not None)


def by_names(t):
    """kra165j: the byte reader's name spans of a text (set of bytes)"""
    return {bytes(m.group(0)) for m in ByName().finditer(t)}


def by_rare_names(t, df, dm, minl=4):
    """kra165j: name spans of 0 < reads <= dm (a multi-token name: its rarest token), as the dream-pair names (mixing._mx_names)"""
    out = set()
    for n in by_names(t):
        if len(n) < minl: continue
        d = df.get(n)
        if d is None: d = min((df.get(x, 0) for x in (by_alltokens(n) or [n])), default=0)
        if 0 < d <= dm: out.add(n)
    return out


def by_df(df, n):
    """kra165j: reads of a span (a multi-token name: its rarest token)"""
    d = df.get(n)
    return d if d is not None else min((df.get(x, 0) for x in (by_alltokens(n) or [n])), default=0)


def by_install(S_=None, cfg=None):
    """switch the memory path to byte names (idempotent)"""
    from platypus.common import _set_global
    if not _BY['on']:
        _set_global('_INF_NAME', ByName()); _set_global('_INF_TRIP', ByTrip())
        _set_global('_nm_isname', by_isname); _set_global('_NM_REL', ByRel()); _set_global('_NM_WORD', ByName())
        _BY['on'] = True
    if cfg is not None and int(getattr(cfg, 'inf_kmi_bytenames', 0)) and not _BY.get('kmi'):   # 8 Dec kra90c: the key memory's subject and parse
        import platypus.inference.kmem as _km9                                  #   spans come from the byte-name reader, not the capital-letter regex
        _km9._KMI_RUN = ByName(); _set_global('_KMI_RUN', _km9._KMI_RUN); _BY['kmi'] = True   # (set on kmem itself: _set_global reaches only registered modules)
    if S_ is not None: _BY['df'] = S_.setdefault('df', {}); _BY['sticky'] = S_.get('sticky')
    if cfg is not None: _BY['mx'] = int(getattr(cfg, 'inf_df', 40))
    if cfg is not None: _BY['chainread'] = int(getattr(cfg, 'inf_bytes_chainread', 0))
    if cfg is not None: _BY['wfd'] = bool(int(getattr(cfg, 'inf_wf_dream', 0)))   # kra165j: byte names in dream-pair similarity, hard negatives, name pool
