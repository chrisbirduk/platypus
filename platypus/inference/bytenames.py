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
(not switched here): the JEPA dream-pair selection (inference.mixing), the JEPA readouts (inference.jepa), self-taught questions and the
merged memory - they keep their own capital-letter heuristics.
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


def _norm(o):
    """original bytes -> (lower-cased string without whitespace, index of each kept byte in the original)"""
    s, ix = [], []
    for i, b in enumerate(o):
        if b in _WS: continue
        s.append(chr(b).lower() if b < 128 else '~'); ix.append(i)
    return ''.join(s), ix


def by_refresh(cfg, vis, force=False):
    """learn the lexicon on the reservoir (at a sleep, when it has grown enough)"""
    if not force and _BY['C'] is not None and _BY['n_add'] - _BY['n_ref'] < int(getattr(cfg, 'inf_bytes_refresh', 1500)): return
    T = [t for t in (_norm(o)[0] for o in _BY['res']) if len(t) >= 10]
    if len(T) < 200: return
    t0 = time.time(); FR = _cands(T); BYTES = {w for w in FR if len(w) == 1}; EU = _edge(T)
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
    _BY.update(C=C, unk=unk, common=common, n_ref=_BY['n_add'], FR=FR); _BY['cache'].clear(); _BY['nref'] += 1
    ex = []; ne = 0; nm = 0
    for o in list(_BY['res'])[-400:]:
        es = by_entities(o); ne += len(es); nm += len({k for k in (o[a:b] for a, b in es)}) >= 2
        if len(ex) < 8: ex += [o[a:b].decode('latin-1', 'replace') for a, b in es][:2]
    print(f"  [BYTE NAMES | visit {vis + 1}] lexicon {len(lex)} units learned on {len(T)} sentences read (lower-cased, spaces removed; refresh {_BY['nref']}) | "
          f"{len(common)} common units | names a sentence {ne / 400:.2f}, sentences with 2+ names {nm / 400:.2f} (last 400) | e.g. {ex[:8]} ({time.time() - t0:.0f}s)", flush=True)


def _seg_o(o):
    s, ix = _norm(o); cu, _ = _vit(s, _BY['C'], _BY['unk']); b = [0] + sorted(cu) + [len(s)]
    return s, ix, [(x, y, s[x:y]) for x, y in zip(b, b[1:])]


def by_entities(o):
    """name spans (start, end) in the original bytes. Units are classed on their letters (a unit's leading / trailing punctuation is
    set aside): RARE (not common), SHORT COMMON (1-3 letters) or LONG COMMON / non-letters (a break). A name is a run of up to 4 units
    built from rare units; a short common unit joins the run's END when the joined string recurs (3+ times in what was read: name
    endings such as 'mira' + 'ka'), and its START only when the joined string is at least as frequent as the run without it (so 'in' +
    'northkorea' stays out); 4+ bytes; then edge repair."""
    if _BY['C'] is None or not o: return []
    o = bytes(o); ca = _BY['cache']
    if o in ca: ca.move_to_end(o); return ca[o]
    s, ix, units = _seg_o(o); cm = _BY['common']; FR = _BY.get('FR') or {}; out = []
    cls = []
    for x, y, w in units:
        a = x; b = y
        while a < b and not s[a].isalpha(): a += 1
        while b > a and not s[b - 1].isalpha(): b -= 1
        core = s[a:b]
        if not core or not core.isalpha(): cls.append(('B', x, y, a, b)); continue
        k = 'R' if core not in cm else ('S' if len(core) <= 3 else 'B')
        cls.append((k, x, y, a, b, (a > x), (b < y)))                       # flags: punctuation before / after the letters
    n = len(cls); i = 0
    while i < n:
        if cls[i][0] != 'R': i += 1; continue
        a0, b0 = cls[i][3], cls[i][4]; j = i + 1
        if i > 0 and cls[i - 1][0] == 'S' and not cls[i - 1][6] and not cls[i][5]:   # a short common unit before it, nothing between
            sa = cls[i - 1][3]
            if FR.get(s[sa:b0], 0) >= max(3, FR.get(s[a0:b0], 0)): a0 = sa
        stop = cls[i][6]
        while j < n and j - i < 4 and not stop:
            k = cls[j][0]
            if k == 'R' and not cls[j][5]: b0 = cls[j][4]; stop = cls[j][6]; j += 1; continue
            if k == 'S' and not cls[j][5] and FR.get(s[a0:cls[j][4]], 0) >= 3: b0 = cls[j][4]; stop = cls[j][6]; j += 1; continue
            break
        if b0 - a0 >= 4:
            x0, x1 = _trim(s, a0, b0); out.append((ix[x0], ix[x1 - 1] + 1))
        i = j
    ca[o] = out
    if len(ca) > 20000: ca.popitem(last=False)
    for a, b in out: _BY['seen'].add(o[a:b])
    if len(_BY['seen']) > 200000: _BY['seen'].clear()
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
        for cl in _CLAUSE.finditer(b_):
            c0, c1 = cl.start(), cl.end(); ee = [(a, b) for a, b in es if a >= c0 and b <= c1]
            if len(ee) < 2: continue
            two = sorted(sorted(ee, key=lambda p: (df.get(b_[p[0]:p[1]], 0), p[0]))[:2])
            (a0, a1), (c0_, c1_) = two; A = b_[a0:a1]; C = b_[c0_:c1_]; mid = b_[a1:c0_]; r = mid.strip()
            if A == C or not (1 <= len(r) <= 40): continue
            r0 = a1 + (len(mid) - len(mid.lstrip()))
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
        return True if (1 <= len(r.strip()) <= 40 and not re.search(r'[.!?\n]', r)) else None


def by_install(S_=None):
    """switch the memory path to byte names (idempotent)"""
    from platypus.common import _set_global
    if not _BY['on']:
        _set_global('_INF_NAME', ByName()); _set_global('_INF_TRIP', ByTrip())
        _set_global('_nm_isname', by_isname); _set_global('_NM_REL', ByRel()); _set_global('_NM_WORD', ByName())
        _BY['on'] = True
    if S_ is not None: _BY['df'] = S_.setdefault('df', {})
