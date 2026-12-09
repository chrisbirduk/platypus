"""9 Dec 2026 kra92 COMPRESSION KEEP RULE (inf_mdl_keep; MODEL CHANGE when on, off by default).

A written inference is a LINK between two names. It is kept (confirmed: taught to the trunk) only if it shortens the code of the text
read AFTER it was written by more than it costs to store; it fades (removed, never taught) if it lengthens that code by more than the
cost. Otherwise it stays tentative (memory only) until the usual fade age. This replaces the word-based confirmation (a relational
record of the pair, list filters) with one label-free, word-free criterion: bits.

The compressor is the trunk. On every record span read since the write whose FIRST name is one of the link's names ('A ... B' as read,
<= 60 bytes), the link predicts the other name's bytes: at each position after a non-alphanumeric byte it predicts the first byte; after
a matched prefix, the next byte (the same copy memory for every link). Probability = (1 - lam) * trunk + lam * link, lam per match depth,
fitted by EM on links the store READ in earlier documents (label-free). Saving = trunk bits - mixture bits, summed over all spans since
the write (accumulated across visits). Cost = 2 log2 (names in the store).
kra93 (inf_mdl_null): the same saving for the link with each partner swapped for a name of the same store frequency is
subtracted (excess); KEPT then needs saving > cost AND excess > 0. Offline, within the set the model writes (litests/preq_keep_null.py,
SELECT_WRITTEN): AUC right vs wrong raw 0.575, excess 0.674.
Offline (litests/preq_keep.py, byte n-gram compressor, 10k real documents, 2 seeds): kept read links right 0.47 / 0.55 vs dropped
0.11 / 0.10; kept composed 0.30 / 0.18 vs 0.02 / 0.01; frequency-matched false links kept 2 of 3000; keeping everything costs 3-4% bits.
"""
import collections, math
import numpy as np
import torch
import torch.nn.functional as F

_L2 = math.log(2)


def _lat(s):
    """the text as the trunk reads it (latin-1, one byte per character), so string positions are byte positions"""
    return s.encode('latin-1', 'replace').decode('latin-1')


def _events(sp, trig, val):
    """(position, depth, predicted byte) wherever the link trig -> val predicts in the span sp (trig named first)"""
    st = len(trig) if sp.startswith(trig) else max(1, sp.find(' ') if ' ' in sp else len(sp))
    out = []
    for j in range(max(1, st), len(sp)):
        if sp[j - 1].isalnum(): continue
        m = 0
        while m < len(val) and j + m < len(sp):
            out.append((j + m, min(m, 3), val[m]))
            if sp[j + m] != val[m]: break
            m += 1
    return out


def _span_lp(model, S_slot, spans):
    """log2 p(byte j | bytes < j) under the trunk for every byte j >= 1 of each span (index 0 = nan)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    try: sl = int(S_slot(1))
    except Exception: sl = 0
    out = []
    for i0 in range(0, len(spans), 64):
        tb = [s.encode('latin-1', 'replace') for s in spans[i0:i0 + 64]]
        X, _ = _ws_batch(model, [b + b' ' for b in tb])
        with torch.no_grad(): lp = F.log_softmax(_ws_run(model, X, sl).float(), -1)
        for k, b in enumerate(tb):
            n = min(len(b), lp.shape[1] + 1)
            v = lp[k, :n - 1].gather(-1, X[k, 1:n][:, None]).squeeze(-1) / _L2
            out.append(np.concatenate([[np.nan], v.cpu().numpy().astype(np.float64)]))
    return out


def _fit_lam(trip, it=30):
    lam = [0.02, 0.3, 0.6, 0.8]
    for _ in range(it):
        num = [0.0] * 4; den = [0] * 4
        for p, q, d in trip:
            a = lam[d] * q; b = (1 - lam[d]) * p
            num[d] += a / (a + b) if a + b > 0 else 0.0; den[d] += 1
        lam = [min(0.99, max(1e-4, num[d] / den[d])) if den[d] else lam[d] for d in range(4)]
    return lam


def mdl_update(model, cfg, S_slot, RD, TN, W, ndv_, vis):
    """accumulate each tentative link's saving (bits) on the record spans read since it was last measured; returns (cost, lam, info)"""
    from platypus.inference.premises import _PM
    cap = int(getattr(cfg, 'inf_mdl_n', 6000)); rs = np.random.RandomState(int(cfg.seed) + 9292 + vis)
    names = set(n for k in TN for n in k)
    since = {k: int(W[k].get('mdl_nd', W[k].get('ndv', 0))) for k in TN}
    lo = min(since.values()) if since else ndv_
    real = lambda r: 1 <= r[5] <= 12 and ' ... ' not in r[7] and '<s>' not in r[7]   # the store's synthetic 'A ... B' / 'A <s> B' records are not text
    win = [r for r in RD if r[0] >= lo and real(r)]
    sp = [r for r in win if r[1] in names]
    if len(sp) > cap: sp = [sp[i] for i in sorted(rs.choice(len(sp), cap, replace=False))]
    # lam: links the store READ before the window (label-free), measured on window spans whose first name is one of theirs
    rl = collections.defaultdict(set)
    for r in RD:
        if r[0] < lo and real(r): rl[r[1]].add(r[2]); rl[r[2]].add(r[1])
    fsp = [r for r in win if r[1] in rl and r[1] not in names]
    if len(fsp) > 2000: fsp = [fsp[i] for i in sorted(rs.choice(len(fsp), 2000, replace=False))]
    txt = [_lat(r[7]) for r in sp] + [_lat(r[7]) for r in fsp]
    lps = _span_lp(model, S_slot, txt) if txt else []
    trip = []
    for i, r in enumerate(fsp):
        s = txt[len(sp) + i]; lp = lps[len(sp) + i]; trig = _lat(r[1]); pred = collections.defaultdict(set)
        for v in sorted(rl[r[1]])[:20]:
            for pos, d, b in _events(s, trig, _lat(v)): pred[(pos, d)].add(b)
        best = {}
        for (pos, d), bs in pred.items():
            if pos not in best or d > best[pos][0]: best[pos] = (d, bs)
        for pos, (d, bs) in best.items():
            if pos < len(lp) and np.isfinite(lp[pos]): trip.append((2.0 ** lp[pos], (1.0 / len(bs)) if s[pos] in bs else 0.0, d))
    lam = _fit_lam(trip) if len(trip) >= 200 else (_PM.get('mdl_lam') or [0.002, 0.4, 0.75, 0.74])
    _PM['mdl_lam'] = lam
    nul = int(getattr(cfg, 'inf_mdl_null', 0))
    if nul:                                                                    # 9 Dec kra93 FREQUENCY NULL: each link's partner swapped for a name of the same
        fq = collections.Counter(n for r in RD for n in (r[1], r[2]))         #   store frequency (log2 bucket), fixed once per link; the saving the null
        bk = collections.defaultdict(list)                                     #   link gets on the same spans is what popularity alone buys
        for n, c in fq.items(): bk[int(math.log2(c))].append(n)
        for b_ in bk.values(): b_.sort()
        for k in TN:
            if 'mdl_nul' in W[k]: continue
            import zlib
            rz = np.random.RandomState(zlib.crc32(repr(k).encode()) % (2 ** 31)); pick = []
            for keep_, swap_ in ((k[0], k[1]), (k[1], k[0])):
                pool = bk.get(int(math.log2(max(1, fq.get(swap_, 1)))), [])
                z = None
                for _t in range(10):
                    if not pool: break
                    c_ = pool[rz.randint(len(pool))]
                    if c_ not in (keep_, swap_): z = c_; break
                pick.append(z)
            W[k]['mdl_nul'] = tuple(pick)                                     # (null partner of A, null partner of C)
    by = collections.defaultdict(list)
    for k in TN:
        nA, nC = W[k].get('mdl_nul', (None, None)) if nul else (None, None)
        by[k[0]].append((k, k[1], nA)); by[k[1]].append((k, k[0], nC))
    sv = collections.Counter(); sv0 = collections.Counter(); nsp = collections.Counter()
    def gain(s, lp, trig, val):
        g = 0.0
        for pos, d, b in _events(s, trig, _lat(val)):
            if pos >= len(lp) or not np.isfinite(lp[pos]): continue
            p = 2.0 ** lp[pos]; q = 1.0 if s[pos] == b else 0.0
            g += math.log2((1 - lam[d]) * p + lam[d] * q) - lp[pos]
        return g
    for i, r in enumerate(sp):
        s = txt[i]; lp = lps[i]; trig = _lat(r[1])
        for k, other, null in by.get(r[1], ()):
            if r[0] < since[k]: continue
            nsp[k] += 1; sv[k] += gain(s, lp, trig, other)
            if null is not None: sv0[k] += gain(s, lp, trig, null)          # the same span, the partner swapped for its null
    for k in TN:
        W[k]['mdl'] = float(W[k].get('mdl', 0.0)) + float(sv[k]); W[k]['mdl_n'] = int(W[k].get('mdl_n', 0)) + int(nsp[k]); W[k]['mdl_nd'] = int(ndv_)
        if nul: W[k]['mdl0'] = float(W[k].get('mdl0', 0.0)) + float(sv0[k])
    nn = len(set(n for r in RD for n in (r[1], r[2])))
    cost = float(getattr(cfg, 'inf_mdl_cost', 0.0)) or 2.0 * math.log2(max(2, nn))
    return cost, lam, dict(spans=len(sp), lam_spans=len(fsp), lam_preds=len(trip), names=nn)
