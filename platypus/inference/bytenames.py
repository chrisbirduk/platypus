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
       'cache': collections.OrderedDict(), 'seen': set(), 'df': None, 'nref': 0,
       'pairs': False, 'group': False, 'recent': collections.deque(maxlen=400), 'rtext': None, 'rtext_n': -1}
_CLAUSE = re.compile(rb'[^.,;:!?()"\n]+')
_WS = (9, 10, 13, 32)


class _BMatch:
    def __init__(s, g, sp): s._g = g; s._sp = sp
    def group(s, i=0): return s._g[i]
    def start(s, i=0): return s._sp[i][0]
    def end(s, i=0): return s._sp[i][1]


def by_note(sent):
    """a sentence read (bytes): into the reservoir the lexicon is learned from (and the recent sentences names are re-read in)"""
    if 20 <= len(sent) <= 300: _BY['res'].append(bytes(sent)); _BY['n_add'] += 1; _BY['recent'].append(bytes(sent))


def by_options(cfg):
    """4 Dec kra72: the reader's options from the config (neighbour pairs, names confirmed by re-reading)"""
    _BY['pairs'] = bool(int(getattr(cfg, 'inf_bytes_pairs', 0))); _BY['group'] = bool(int(getattr(cfg, 'inf_bytes_group', 0)))
    w_ = int(getattr(cfg, 'inf_bytes_group_win', 400))
    if _BY['recent'].maxlen != w_: _BY['recent'] = collections.deque(_BY['recent'], maxlen=w_); _BY['rtext'] = None


def _recent_text():
    """the recently read sentences, as the lexicon reads them, joined (rebuilt after 20 new sentences)"""
    if _BY['rtext'] is None or _BY['n_add'] - _BY['rtext_n'] >= 20:
        _BY['rtext'] = '\x00'.join(_norm(o)[0] for o in _BY['recent']); _BY['rtext_n'] = _BY['n_add']
    return _BY['rtext']


def _ents_group(s, units):
    """kra72 NAMES CONFIRMED BY RE-READING (inf_bytes_group): a RUN = adjacent units that are rare or short (1-3 letters / digits), no
    punctuation, no long common unit; inside a run, name spans are chosen jointly (dynamic programming maximising the bytes names cover, less
    0.5 a name); a span of 2+ units READ AGAIN in the recently read sentences (inf_bytes_group_win; its own sentence not counted) counts
    3 x its bytes and needs no rare unit (made-up names of common syllables); otherwise a name holds a rare unit; 4+ bytes. Spans in s."""
    cm = _BY['common']; rt = _recent_text()
    def core(w): return ''.join(c for c in w if c.isalnum())
    def rare(w):
        c = core(w); return bool(c) and any(ch.isalpha() for ch in c) and c.lower() not in cm and w not in cm and len(c) == len(w.strip())
    def member(w):
        c = core(w); return bool(c) and len(c) == len(w.strip()) and (rare(w) or len(c) <= 3)
    runs, cur = [], []
    for t, (x, y, w) in enumerate(units):
        if member(w): cur.append(t)
        else:
            if cur: runs.append(cur)
            cur = []
    if cur: runs.append(cur)
    out = []
    for rn in runs:
        n = len(rn); best = [(0.0, [])] + [None] * n
        for j in range(1, n + 1):
            cand = [best[j - 1]]
            for i in range(max(0, j - 6), j):
                a, b = units[rn[i]][0], units[rn[j - 1]][1]
                while a < b and not s[a].isalnum(): a += 1
                while b > a and not s[b - 1].isalnum(): b -= 1
                if b - a < 4: continue
                sp = s[a:b]; rr = j - i > 1 and rt.count(sp) - s.count(sp) >= 1
                if not rr and not any(rare(units[t][2]) for t in rn[i:j]): continue
                cand.append((best[i][0] + (b - a) * (3 if rr else 1) - 0.5, best[i][1] + [(a, b)]))
            best[j] = max(cand, key=lambda c: c[0])
        out += best[n][1]
    return out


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


def by_refresh(cfg, vis, force=False):
    """learn the lexicon on the reservoir (at a sleep, when it has grown enough)"""
    if not force and _BY['C'] is not None and _BY['n_add'] - _BY['n_ref'] < int(getattr(cfg, 'inf_bytes_refresh', 1500)): return
    _BY['raw'] = bool(int(getattr(cfg, 'inf_bytes_raw', 1)))
    by_options(cfg)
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
    _BY.update(C=C, unk=unk, common=common, n_ref=_BY['n_add'], FR=FR, thr=thr, SEP=SEP, INNER=INNER, PAIR=PAIR, EB=EB, TCOM=TCOM, TPAIR=TPAIR); _BY['cache'].clear(); _BY['nref'] += 1
    ex = []; ne = 0; nm = 0; nf_ = 0
    for o in list(_BY['res'])[-400:]:
        es = by_entities(o); ne += len(es); nm += len({k for k in (o[a:b] for a, b in es)}) >= 2; nf_ += len(ByTrip().findall(o))
        if len(ex) < 8: ex += [o[a:b].decode('latin-1', 'replace') for a, b in es][:2]
    rwx = re.compile(rb'^(\S+) (is a child of|is a grandchild of|is supervised by|is overseen by) (\S+?)\.$'); ok_ = 0; nr_ = 0; bad_ = []   # READOUT (evaluation only):
    for o in _BY['res']:                                                        #   the rule world's planted facts read back exactly
        mm = rwx.match(o)
        if not mm: continue
        nr_ += 1; t_ = ByTrip().search(o)
        if t_ is not None and (t_.group(1), t_.group(2), t_.group(3)) == (mm.group(1), mm.group(2), mm.group(3)): ok_ += 1
        elif len(bad_) < 4: bad_.append((o.decode('latin-1'), tuple(x.decode('latin-1') for x in (t_.group(1), t_.group(2), t_.group(3))) if t_ else None))
    print(f"  [BYTE NAMES | visit {vis + 1}] lexicon {len(lex)} units learned on {len(T)} sentences read ({'raw bytes' if _BY['raw'] else 'lower-cased, spaces removed'}; refresh {_BY['nref']}) | "
          f"learned separators {sorted(repr(c) for c in SEP)} (edge rates {_BY['erate']}), inside names {INNER!r}, token-edge bytes {''.join(sorted(_BY.get('EB') or []))!r} | "
          f"{len(common)} common units | names a sentence {ne / 400:.2f}, sentences with 2+ names {nm / 400:.2f}, FACTS a sentence {nf_ / 400:.2f} (last 400; neighbour pairs {int(_BY['pairs'])}, re-read names {int(_BY['group'])}) | e.g. {ex[:8]} | RULE-WORLD FACTS READ EXACTLY "
          f"{ok_}/{nr_} (evaluation only), misread e.g. {bad_} ({time.time() - t0:.0f}s)", flush=True)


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
    if _BY.get('group'):                                                       # kra72: names confirmed by re-reading
        out = [(ix[a_], ix[b_ - 1] + 1) for a_, b_ in _ents_group(s, units)]
        ca[o] = out
        if len(ca) > 20000: ca.popitem(last=False)
        for a_, b_ in out: _BY['seen'].add(o[a_:b_])
        if len(_BY['seen']) > 200000: _BY['seen'].clear()
        return out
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


def by_alltokens(o):
    """every token of a window (learned separators and edge bytes), for the window counts the rarity limit reads - as the word reader counts
    every word, not only names (kra66-B local: counting names only left common words 'rare' and wrote 885 junk conclusions)"""
    if _BY.get('INNER') is None or not _BY.get('raw', True): return ByName().findall(o)
    s = bytes(o).decode('latin-1'); return [s[a:b].encode('latin-1') for a, b, _ in _tokens(s, _BY['SEP'], _BY['INNER'], _BY.get('EB') or set()) if b - a >= 3]


def _ents_tok(s):
    """RAW BYTES, learned separators (an inner separator found): a NAME is a token that is not common, or 2-4 such tokens read with one inner
    separator between them that were read together 3+ times ('North Korea', 'World War II'); clause and token breaks are learned bytes."""
    SEP, IN, EB, TC, TP = _BY['SEP'], _BY['INNER'], _BY.get('EB') or set(), _BY.get('TCOM') or set(), _BY.get('TPAIR') or {}
    toks = _tokens(s, SEP, IN, EB); out = []; i = 0; n = len(toks)
    df = _BY.get('df') or {}; mx = _BY.get('mx', 10 ** 9); st = _BY.get('sticky') or ()   # as the word reader: a name is RARE in the windows read
    rare = lambda w: w.encode('latin-1') in st or (w not in TC and df.get(w.encode('latin-1'), 0) <= mx)   #   (inf_df), or once a fact's argument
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


class ByTrip:
    """drop-in for the fact pattern: per clause, the two rarest names are the arguments, the bytes between them (1-40) the relation"""
    def finditer(s, b_):
        b_ = bytes(b_); es = by_entities(b_); df = _BY.get('df') or {}
        if _BY.get('raw', True) and _BY.get('SEP') is not None:
            br = ''.join(re.escape(c) for c in sorted(set(_BY['SEP']) | set(_BY.get('EB') or ())) if c != _BY.get('INNER'))
            cls_ = re.finditer(('[^' + br + ']+').encode('latin-1'), b_) if br else iter([re.match(rb'(?s).*', b_)])
        else: cls_ = _CLAUSE.finditer(b_)
        for cl in cls_:
            c0, c1 = cl.start(), cl.end(); ee = [(a, b) for a, b in es if a >= c0 and b <= c1]
            if len(ee) < 2: continue
            if _BY.get('pairs'): prs_ = list(zip(sorted(ee), sorted(ee)[1:]))         # kra72: every pair of neighbouring names
            else: prs_ = [tuple(sorted(sorted(ee, key=lambda p: (df.get(b_[p[0]:p[1]], 0), p[0]))[:2]))]   # the clause's two rarest names
            sp = bytes(sorted({ord(c) for c in set(_BY.get('SEP') or ()) | set(_BY.get('EB') or ())})) if _BY.get('raw', True) else None
            for (a0, a1), (c0_, c1_) in prs_:
                if c0_ < a1: continue
                A = b_[a0:a1]; C = b_[c0_:c1_]; mid = b_[a1:c0_]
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


def by_install(S_=None, cfg=None):
    """switch the memory path to byte names (idempotent)"""
    from platypus.common import _set_global
    if not _BY['on']:
        _set_global('_INF_NAME', ByName()); _set_global('_INF_TRIP', ByTrip())
        _set_global('_nm_isname', by_isname); _set_global('_NM_REL', ByRel()); _set_global('_NM_WORD', ByName())
        _BY['on'] = True
    if S_ is not None: _BY['df'] = S_.setdefault('df', {}); _BY['sticky'] = S_.get('sticky')
    if cfg is not None: _BY['mx'] = int(getattr(cfg, 'inf_df', 40)); by_options(cfg)
