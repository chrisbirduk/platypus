"""6 Dec 2026 kra79 WORD BOUNDARIES FROM THE TRUNK, WITH NO SEPARATOR BYTE (readout only; nothing in the model changes).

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
        # rule-world facts read on space-free text, spaces put back by the probe
        rwx = re.compile(rb'^(\S+) (is a child of|is a grandchild of|is supervised by|is overseen by) (\S+?)\.$')
        rw = [o for o in list(_BY['res']) if rwx.match(o)][-200:]; ok = nr = 0; ex = []; nn9 = nt9 = 0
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
        print(f"  [WORD BOUNDARIES FROM {label} | visit {vis + 1}] (readout) {len(rows)} sentences read, spaces removed: "
              f"{int(Y.sum())} confident entropy peaks taught | ENTROPY PEAKS P {Pk[0]:.2f} R {Pk[1]:.2f} F1 {Pk[2]:.2f} | SELF-TAUGHT PROBE P {Pp[0]:.2f} "
              f"R {Pp[1]:.2f} F1 {Pp[2]:.2f} (against the removed spaces) | RULE-WORLD FACTS READ ON SPACE-FREE TEXT (spaces put back by the probe) "
              f"{ok}/{nr} | NAMES found as whole units {nn9 / max(1, nt9):.2f} (n {nt9}), misread e.g. {ex}", flush=True)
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
