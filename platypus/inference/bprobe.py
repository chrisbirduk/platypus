"""6 Dec 2026 kra79 (+ kra80 familiar chunks, inf_bytes_av) WORD BOUNDARIES FROM THE TRUNK, WITH NO SEPARATOR BYTE (readout only; nothing in the model changes).

Offline (litests/surprise_bounds3.py, raw text with every space removed, a small byte GRU): a SELF-TAUGHT BOUNDARY PROBE - the most
confident peaks of the prediction's entropy taught as boundaries, the most certain positions as non-boundaries, an MLP on the states
[h(t-1), h(t)] - found word boundaries at F1 0.83 (Gutenberg) / 0.75-0.77 (Wikipedia) on three seeds, against 0.66-0.72 for the peaks.
Here the same probe runs on the TRUNK's own states and predictions, at each sleep, on sentences the byte reader has read, with their
spaces removed (store and memory off). The removed spaces only score it. Two readouts:
  1 boundary precision / recall / F1 against the removed spaces, for the entropy peaks and for the probe;
  2 RULE-WORLD FACTS READ ON SPACE-FREE TEXT: planted facts with their spaces removed, spaces put back where the probe says, then read
    by the byte reader as usual - exactly as read with the spaces (the word-free test of the whole reading path).
"""
import re
import collections
import torch
import torch.nn as nn
import torch.nn.functional as F
from platypus.common import _fail


def _mad(v):
    v = sorted(v); md = v[len(v) // 2]; return md, (sorted(abs(x - md) for x in v)[len(v) // 2] or 1e-6)


@torch.no_grad()
def _trunk(model, cfg, rows, slot):
    """entropy of the trunk's prediction for each byte and its states, for space-free rows (store and memory off)"""
    from platypus.private import _XDG
    from platypus.inference.store import _INFM
    from platypus.conduit import _carry_save, _carry_load
    from platypus.layers import _CARRY
    dev = model.embed.weight.device; L = int(getattr(cfg, 'seq_len', 256)); out = []
    sv = _carry_save(); sc = _XDG['cur']; was = model.training; model.eval(); _INFM['force'] = False
    try:
        _XDG['cur'] = slot
        for k in range(0, len(rows), 64):
            ch = [r[:L] for r in rows[k:k + 64]]; T = max(len(r) for r in ch)
            X = torch.full((len(ch), T), 32, dtype=torch.long, device=dev)
            for i, r in enumerate(ch): X[i, :len(r)] = torch.tensor(list(r), dtype=torch.long, device=dev)
            _CARRY.update(on=False, st={}, new={})
            z = model.features(X); lg = model.heads[slot](z).float(); lp = F.log_softmax(lg, -1); ent = -(lp.exp() * lp).sum(-1)
            for i, r in enumerate(ch): out.append((ent[i, :len(r)].cpu(), z[i, :len(r)].float().cpu()))
    finally:
        _carry_load(sv); _XDG['cur'] = sc; _INFM.pop('force', None); model.train(was)
    return out


def _strip(o):
    """bytes with the spaces removed, and the boundary positions (before byte t of the stripped row) where a space was"""
    s = bytearray(); gb = set()
    for c in o:
        if c == 32:
            if s: gb.add(len(s))
        else: s.append(c)
    return bytes(s), gb


def _av_lexicon(rows, cmin=20, minl=6, amin=5, hmin=0.0, maxl=20):
    """kra80 FAMILIAR CHUNKS by ACCESSOR VARIETY (Feng et al. 2004; offline litests/surprise_bounds6.py): a byte string read at least cmin
    times, at least minl bytes long, with at least amin DIFFERENT bytes before it and after it (and, if hmin > 0, a neighbour entropy of at
    least hmin bits on each side) is a unit - a word or a fixed phrase ('issupervisedby'); a name read ~10 times is not. Only maximal
    chunks are kept (a one-byte extension keeping 90% of the reads means the chunk is part of a longer one). Counts only: no word list,
    no character classes."""
    import collections, math
    cnt = collections.Counter()
    for r in rows:
        n = len(r)
        for i in range(n):
            for L in range(minl, min(maxl, n - i) + 1): cnt[r[i:i + L]] += 1
    cand = {w for w, c in cnt.items() if c >= cmin}
    lv = collections.defaultdict(collections.Counter); rv = collections.defaultdict(collections.Counter)
    for r in rows:
        n = len(r)
        for i in range(n):
            for L in range(minl, min(maxl, n - i) + 1):
                w = r[i:i + L]
                if w in cand: lv[w][r[i - 1] if i else -1] += 1; rv[w][r[i + L] if i + L < n else -2] += 1
    def ent(c): t = sum(c.values()); return -sum(v / t * math.log2(v / t) for v in c.values())
    lex = {}
    for w in cand:
        a9 = min(len(lv[w]), len(rv[w]))
        if a9 < amin or (hmin > 0 and min(ent(lv[w]), ent(rv[w])) < hmin): continue
        c = cnt[w]
        if any(cnt.get(w + bytes([ch]), 0) >= 0.9 * c for ch in rv[w] if ch >= 0) or any(cnt.get(bytes([ch]) + w, 0) >= 0.9 * c for ch in lv[w] if ch >= 0): continue
        lex[w] = a9
    # kra80b: a chunk that a frame usually occurs WITHOUT is not a unit - 'issupervisedbyQui' (a frame plus a name's first syllable, read
    # 20+ times with 5+ different neighbours) is dropped when a prefix or suffix of it is read at least twice as often (local kra80: such
    # extensions swallowed name syllables, facts parsed 0.11-0.28 against 0.96-0.99 offline)
    def sub_more(w):
        c = cnt[w]
        for k in range(1, len(w) - minl + 1):
            if cnt.get(w[k:], 0) >= 2 * c or cnt.get(w[:-k], 0) >= 2 * c: return True
        return False
    return {w: a9 for w, a9 in lex.items() if not sub_more(w)}


def _cover(s, lex, maxl=20):
    """the best non-overlapping cover of s by familiar chunks (sum of squared lengths); returns the chunk edges and the positions inside"""
    n = len(s); best = [0] * (n + 1); back = [0] * (n + 1)
    for i in range(1, n + 1):
        best[i] = best[i - 1]; back[i] = 0
        for L in range(2, min(maxl, i) + 1):
            if s[i - L:i] in lex and best[i - L] + L * L > best[i]: best[i] = best[i - L] + L * L; back[i] = L
    edges = set(); ins = set(); i = n
    while i > 0:
        if back[i]: a = i - back[i]; edges.update((a, i)); ins.update(range(a + 1, i)); i = a
        else: i -= 1
    return edges, ins


def _run(model, cfg, vis, label, feat):
    try:
        from platypus.inference.bytenames import _BY, ByTrip
        res = [o for o in list(_BY['res']) if 20 <= len(o) <= 300]
        if len(res) < 200: return
        n = int(getattr(cfg, 'inf_bytes_bprobe_n', 600)); res = res[-n:]
        slot = int(getattr(cfg, 'inf_bytes_bprobe_slot', 0))
        rows = [_strip(o) for o in res]; tr = feat([s for s, _ in rows])
        allH = torch.cat([e[1:] for e, _ in tr]).tolist(); mH, dH = _mad(allH)
        # entropy of the prediction for byte t is e[t-1]; boundary before byte t: a peak at e[t-1]
        X = []; Y = []
        for (s, _gb), (e, z) in zip(rows[: len(rows) // 2], tr[: len(rows) // 2]):
            for t in range(1, len(s)):
                h = float(e[t - 1]); pk = h > mH + 1.5 * dH and h >= float(e[t - 2] if t >= 2 else 0) and h >= float(e[t] if t < len(e) else 0)
                if pk or h < mH: X.append(torch.cat([z[t - 1], z[t]])); Y.append(1.0 if pk else 0.0)
        if not X or sum(Y) < 5: print(f"  [WORD BOUNDARIES FROM {label} | visit {vis + 1}] too few confident peaks ({int(sum(Y))})", flush=True); return
        X = torch.stack(X); Y = torch.tensor(Y); torch.manual_seed(0)
        pb = nn.Sequential(nn.Linear(X.shape[1], 64), nn.GELU(), nn.Linear(64, 1)); op = torch.optim.Adam(pb.parameters(), lr=3e-3); pw = (1 - Y).sum() / Y.sum().clamp(min=1)
        with torch.enable_grad():
            for ep in range(4):
                perm = torch.randperm(len(Y))
                for j in range(0, len(Y), 2048):
                    q = perm[j:j + 2048]; l9 = F.binary_cross_entropy_with_logits(pb(X[q])[:, 0], Y[q], pos_weight=pw); op.zero_grad(); l9.backward(); op.step()
        def probe(e, z, s):
            with torch.no_grad():
                p = torch.sigmoid(pb(torch.cat([z[:-1], z[1:]], -1))[:, 0])     # entry t-1: boundary before byte t
            return {t for t in range(1, len(s)) if t - 1 < len(p) and float(p[t - 1]) > 0.5}
        def score(pick):
            tp = fp = fn = 0
            for (s, gb), (e, z) in zip(rows[len(rows) // 2:], tr[len(rows) // 2:]):
                g = {t for t in gb if t < len(e)}; b = pick(e, z, s)
                tp += len(b & g); fp += len(b - g); fn += len(g - b)
            P = tp / max(1, tp + fp); R = tp / max(1, tp + fn); return P, R, 2 * P * R / max(1e-9, P + R)
        def pk_pick(e, z, s, k=0.5):
            return {t for t in range(1, len(s)) if t < len(e) and float(e[t - 1]) > mH + k * dH and float(e[t - 1]) >= float(e[t - 2] if t >= 2 else 0) and float(e[t - 1]) >= float(e[t])}
        Pk = score(pk_pick); Pp = score(probe)
        avl = None
        if int(getattr(cfg, 'inf_bytes_av', 0)):                               # kra80: familiar chunks + the probe outside them
            lexs = [s9 for s9, _g in rows] + [_strip(o)[0] for o in list(_BY['res'])[-3000:] if 20 <= len(o) <= 300]
            lex = _av_lexicon(lexs[-3000:], int(getattr(cfg, 'inf_bytes_av_cmin', 20)), int(getattr(cfg, 'inf_bytes_av_minl', 6)), int(getattr(cfg, 'inf_bytes_av_amin', 5)))
            lexH = _av_lexicon(lexs[-3000:], int(getattr(cfg, 'inf_bytes_av_cmin', 20)), int(getattr(cfg, 'inf_bytes_av_minl', 6)), 2, float(getattr(cfg, 'inf_bytes_av_hmin', 2.0)))
            def probe9(e, z, s):
                with torch.no_grad(): p = torch.sigmoid(pb(torch.cat([z[:-1], z[1:]], -1))[:, 0])
                return {t for t in range(1, len(s)) if t - 1 < len(p) and float(p[t - 1]) > 0.9}
            segmin = int(getattr(cfg, 'inf_bytes_av_segmin', 0))
            SEG = collections.Counter()
            if segmin:                                                         # kra81: a stretch BETWEEN familiar chunks that recurs whole (a name read
                for s9 in lexs[-3000:]:                                        #   several times: 'Zosalka') is not cut by the probe (kra80 GPU: the last
                    ed9 = sorted({0, len(s9)} | _cover(s9, lex)[0])            #   errors were one cut inside a name, 'Zosal ka', 'Montar qui')
                    for a9, b9 in zip(ed9, ed9[1:]):
                        if s9[a9:b9] not in lex and b9 - a9 <= 20: SEG[s9[a9:b9]] += 1   # (short stretches only: a repeated sentence is not a unit)
            def av_pick(e, z, s, lx=None):
                ed, ins = _cover(s, lex if lx is None else lx); cut = probe9(e, z, s) - ins
                if segmin:
                    ed9 = sorted({0, len(s)} | ed)
                    for a9, b9 in zip(ed9, ed9[1:]):
                        if SEG.get(s[a9:b9], 0) >= segmin: cut -= set(range(a9 + 1, b9))
                return {t for t in ed if 0 < t < len(s)} | cut
            avl = (lex, lexH, score(av_pick), score(lambda e, z, s: av_pick(e, z, s, lexH)), av_pick)
        # rule-world facts read on space-free text, spaces put back by the probe
        rwx = re.compile(rb'^(\S+) (is a child of|is a grandchild of|is supervised by|is overseen by) (\S+?)\.$')
        rw = [o for o in list(_BY['res']) if rwx.match(o)][-200:]; ok = nr = 0; ex = []; nn9 = nt9 = 0; aok = anw = 0; aex = []
        if rw:
            rrows = [_strip(o) for o in rw]; rtr = feat([s for s, _ in rrows])
            for o, (s, _gb), (e, z) in zip(rw, rrows, rtr):
                b = probe(e, z, s); rec = bytearray()
                for t in range(len(s)):
                    if t in b: rec.append(32)
                    rec.append(s[t])
                mm = rwx.match(o); t_ = ByTrip().search(bytes(rec)); nr += 1
                a9, b9 = mm.group(1), mm.group(3); sa = s.find(a9); sb = s.rfind(b9)      # NAMES found as whole units: a boundary at both edges of
                nn9 += (sa == 0 and len(a9) in b) + (sb >= 0 and sb in b and (sb + len(b9) in b or sb + len(b9) >= len(s) - 1))   #   each name (the
                nt9 += 2                                                       #   relation may be one chunk: 'isachildof')
                if t_ is not None and (t_.group(1), t_.group(2), t_.group(3)) == (mm.group(1), mm.group(2), mm.group(3)): ok += 1
                elif len(ex) < 3: ex.append(bytes(rec).decode('latin-1'))
                if avl is not None:                                            # kra80: FACTS PARSED from the learned units: subject = the first
                    b2 = sorted({0, len(s)} | avl[4](e, z, s)); us = [s[p:q] for p, q in zip(b2, b2[1:])]   #   unit, object = the last before
                    if us and us[-1] == b'.': us = us[:-1]                     #   the full stop (attached or not), frame = the units between
                    if us and us[-1].endswith(b'.'): us[-1] = us[-1][:-1]
                    okA = len(us) >= 3 and us[0] == a9; okB = len(us) >= 3 and us[-1] == b9
                    anw += okA + okB; fr9 = b''.join(us[1:-1]) if len(us) >= 3 else b''
                    if okA and okB and fr9 == mm.group(2).replace(b' ', b''): aok += 1
                    elif len(aex) < 3: aex.append(' '.join(u.decode('latin-1') for u in us))
        print(f"  [WORD BOUNDARIES FROM {label} | visit {vis + 1}] (readout) {len(rows)} sentences read, spaces removed: "
              f"{int(Y.sum())} confident entropy peaks taught | ENTROPY PEAKS P {Pk[0]:.2f} R {Pk[1]:.2f} F1 {Pk[2]:.2f} | SELF-TAUGHT PROBE P {Pp[0]:.2f} "
              f"R {Pp[1]:.2f} F1 {Pp[2]:.2f} (against the removed spaces) | RULE-WORLD FACTS READ ON SPACE-FREE TEXT (spaces put back by the probe) "
              f"{ok}/{nr} | NAMES found as whole units {nn9 / max(1, nt9):.2f} (n {nt9}), misread e.g. {ex}", flush=True)
        if avl is not None:
            lex, lexH, Pa, PaH = avl[:4]; lg9 = sorted(lex, key=lambda w: -len(w))[:6]
            print(f"  [FAMILIAR CHUNKS + {label} | visit {vis + 1}] (readout) accessor variety: {len(lex)} chunks read 20+ times with 5+ different bytes on "
                  f"each side (6-20 bytes; entropy version, 2+ bits each side: {len(lexH)}), longest {[w.decode('latin-1') for w in lg9]} || BOUNDARIES (chunk "
                  f"edges + the probe > 0.9 outside chunks) P {Pa[0]:.2f} R {Pa[1]:.2f} F1 {Pa[2]:.2f} (entropy version F1 {PaH[2]:.2f}; the probe alone {Pp[2]:.2f}) | "
                  f"RULE-WORLD FACTS PARSED ON SPACE-FREE TEXT (subject, frame as a unit, object) {aok}/{nr} | NAMES whole {anw / max(1, 2 * nr):.2f}, "
                  f"misparsed e.g. {aex}", flush=True)
    except Exception as e9:
        _fail('inference.bprobe'); print(f"  [WORD BOUNDARIES FROM {label}] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)


_SIDE = {'m': None, 'opt': None, 'steps': 0}


class _SideLM(nn.Module):
    def __init__(s, H=256): super().__init__(); s.e = nn.Embedding(256, 64); s.g = nn.GRU(64, H, batch_first=True); s.o = nn.Linear(H, 256)
    def forward(s, x): h = s.g(s.e(x))[0]; return s.o(h), h


def _side_train(rows, steps):
    """6 Dec kra79b: the trunk is trained on text WITH spaces, so on space-free bytes its predictions say little about boundaries
    (first local run: F1 0.07-0.15). The reader keeps its OWN small byte LM, trained (continuing across sleeps) on the sentences it reads
    with the separator removed - as the offline test (F1 0.75-0.84)"""
    if _SIDE['m'] is None: torch.manual_seed(0); _SIDE['m'] = _SideLM(); _SIDE['opt'] = torch.optim.Adam(_SIDE['m'].parameters(), lr=3e-3)
    m = _SIDE['m']; data = torch.tensor(list(b'\n'.join(rows)), dtype=torch.long)
    if len(data) < 300: return
    with torch.enable_grad():
        m.train()
        for st in range(steps):
            ix = torch.randint(0, len(data) - 129, (32,)); x = torch.stack([data[i:i + 128] for i in ix]); y = torch.stack([data[i + 1:i + 129] for i in ix])
            l = F.cross_entropy(m(x)[0].reshape(-1, 256), y.reshape(-1)); _SIDE['opt'].zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); _SIDE['opt'].step()
    m.eval(); _SIDE['steps'] += steps; _SIDE['loss'] = float(l.detach()) / 0.6931


@torch.no_grad()
def _side_feat(rows):
    m = _SIDE['m']; out = []
    for r in rows:
        x = torch.tensor([[10] + list(r)], dtype=torch.long); lg, h = m(x); lp = F.log_softmax(lg[0, :-1], -1)   # row t: predicts byte t of r
        ent = -(lp.exp() * lp).sum(-1)                                          # entry t: entropy for byte t
        e2 = torch.cat([ent[1:], ent[-1:]]); out.append((e2, h[0, 1:]))       # aligned as the trunk's: e[t-1] = entropy for byte t; z[t] = state after byte t
    return out


def bprobe_readout(model, cfg, vis):
    """the readout must not move the run's random streams (kra79 local: torch.manual_seed inside it shifted later training; rule-world
    reading 464 against 469): all of it runs inside a forked RNG"""
    import random as _r
    devs = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    st9 = _r.getstate()
    try:
        with torch.random.fork_rng(devices=devs): _bprobe(model, cfg, vis)
    finally: _r.setstate(st9)


def _bprobe(model, cfg, vis):
    slot = int(getattr(cfg, 'inf_bytes_bprobe_slot', 0))
    _run(model, cfg, vis, 'THE TRUNK', lambda rows: _trunk(model, cfg, rows, slot))
    try:
        from platypus.inference.bytenames import _BY
        res = [_strip(o)[0] for o in list(_BY['res']) if 20 <= len(o) <= 300]
        _side_train(res, int(getattr(cfg, 'inf_bytes_bprobe_side_steps', 1500)))
        if _SIDE['m'] is not None:
            print(f"  [WORD BOUNDARIES, THE READER'S OWN BYTE LM] trained {_SIDE['steps']} steps so far on {len(res)} space-free sentences, last {_SIDE.get('loss', 0):.2f} bits a byte", flush=True)
            _run(model, cfg, vis, "THE READER'S OWN BYTE LM", _side_feat)
    except Exception as e9:
        _fail('inference.bprobe:side'); print(f"  [WORD BOUNDARIES, THE READER'S OWN BYTE LM] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
