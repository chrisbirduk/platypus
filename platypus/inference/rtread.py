"""15 Dec 2026 kra138 READING REAL TEXT.

(1) READOUT [REAL-TEXT SWAP CONTROL] (inf_rt_swap_n = items, 0 off): the reading test of the name-swapped rows, on real documents. In a
Re-DocRED document the model has read, an entity named at least twice is renamed throughout to a fresh made-up name N; the trunk's loss on N
at its LAST mention in the window (store and memory off) is compared with the CONTROL, where the earlier mentions carry another fresh name
N2 (only the name format is left to predict N). Reading the document = the gap. Gold entity names only choose what to rename and score;
nothing is trained. The original name's loss at the same mention is the reference.

(2) TRAINING (inf_rt_rename = share of training rows, 0 off; MODEL CHANGE): CONSISTENT RENAMING, label-free and word-free. In a chosen row,
every name the byte reader finds (bytenames.by_entities: learned units, no word rules) that occurs at least twice is replaced at every
mention by a fresh made-up string of the same length and case pattern; its later mentions can then only be predicted by reading the
earlier ones, not from memory or the prior. The store keeps the original text (renaming happens after the store write).
"""
import re
import numpy as np
import torch
import torch.nn.functional as F
from platypus.common import _fail

_SYL = ('ka', 'lo', 'mi', 'ne', 'ru', 'sa', 'to', 'vi', 'za', 'be', 'do', 'fe', 'gu', 'hi', 'jo', 'pe', 'qu', 'ri', 'se', 'ul', 'ar', 'en', 'or', 'is')


def _fresh_like(b, rs):
    """a made-up string with the byte length and case pattern of b: letters replaced by syllable letters, everything else kept"""
    s = ''.join(_SYL[rs.randint(len(_SYL))] for _ in range(len(b) // 2 + 2)); out = bytearray(b); k = 0
    for i, c in enumerate(b):
        if 65 <= c <= 90 or 97 <= c <= 122:
            ch = ord(s[k % len(s)]); k += 1
            out[i] = ch - 32 if 65 <= c <= 90 else ch
    return bytes(out)


def rename_row(row, rs, ents=None):
    """row: bytes. Returns (renamed bytes of the same length, number of names renamed). ents: spans [(a, b)] (default: the byte reader's)"""
    if ents is None:
        from platypus.inference.bytenames import by_entities
        ents = by_entities(row)
    names = {}
    for a, b in ents:
        nmb = bytes(row[a:b])
        if len(nmb) >= 4: names.setdefault(nmb, []).append(a)
    rep = {n: _fresh_like(n, rs) for n, ps in names.items() if len(ps) >= 2 or row.count(n) >= 2}
    if not rep: return bytes(row), 0
    out = bytearray(row)
    for n in sorted(rep, key=len, reverse=True):                               # longest first, every occurrence (not only the reader's spans)
        f = rep[n]; i = bytes(out).find(n)
        while i >= 0: out[i:i + len(n)] = f; i = bytes(out).find(n, i + len(n))
    return bytes(out), len(rep)


def rt_rename(model, cfg, x, y):
    """after the store write, a share inf_rt_rename of the rows of a training batch renamed (x, y must be one window shifted by one byte)"""
    p = float(getattr(cfg, 'inf_rt_rename', 0.0) or 0.0)
    if p <= 0 or not torch.is_tensor(x) or x.dim() != 2: return x, y
    R = model.__dict__.setdefault('_rtr', dict(rows=0, names=0, seen=0, rs=np.random.RandomState(int(cfg.seed) + 7171)))
    try:
        if not torch.equal(x[:, 1:], y[:, :-1]): return x, y
        rs = R['rs']; pick = [i for i in range(x.shape[0]) if rs.rand() < p]
        if not pick: return x, y
        seq = torch.cat([x, y[:, -1:]], 1).detach().cpu(); x2, y2 = x.clone(), y.clone()
        for i in pick:
            row = bytes(seq[i].to(torch.uint8).numpy().tobytes()); nr, k = rename_row(row, rs); R['seen'] += 1
            if k:
                t = torch.tensor(list(nr), dtype=x.dtype, device=x.device); x2[i] = t[:-1]; y2[i] = t[1:]; R['rows'] += 1; R['names'] += k
        return x2, y2
    except Exception:
        _fail('inference.rtread:rename'); return x, y


def rt_rename_report(model, cfg, vis):
    R = model.__dict__.get('_rtr')
    if not R: return
    print(f"  [CONSISTENT RENAMING | visit {vis}] (inf_rt_rename {float(getattr(cfg, 'inf_rt_rename', 0)):g}) {R['rows']} of {R['seen']} chosen training rows renamed, "
          f"{R['names']} names (byte reader's names seen twice or more, every mention -> one fresh made-up string of the same length)", flush=True)
    R.update(rows=0, names=0, seen=0)


@torch.no_grad()
def rt_swap_readout(model, cfg, S_slot, vis):
    n_max = int(getattr(cfg, 'inf_rt_swap_n', 0) or 0)
    if n_max <= 0: return
    try:
        from platypus.inference.probes import _bench
        from platypus.inference.closed_form import _ws_batch, _ws_run
        from platypus.inference.jepa import cfg_seq_
        from platypus.inference.distill import _rd_name
        G = _bench(cfg); seen = sorted(int(k) for k in (model.__dict__.get('_t2s') or {}).keys()); nm = G['ent_name']; ty = G.get('ent_type', {})
        L0 = int(cfg_seq_(model)); rs = np.random.RandomState(int(cfg.seed) + 8383 + vis)
        names = sorted({n for e, n in nm.items() if ty.get(e) not in ('NUM', 'TIME') and len(n) >= 4})
        items = []
        for d in seen:
            for doc in G['docs'].get(str(d), []):
                db = doc.encode('latin-1', 'replace')
                for H in names:
                    Hb = H.encode('latin-1', 'replace'); occ = [m.start() for m in re.finditer(re.escape(Hb), db)]
                    if len(occ) < 2: continue
                    k = max(j for j in range(1, len(occ)) if occ[j] + len(Hb) - occ[0] < L0 - 40) if any(occ[j] + len(Hb) - occ[0] < L0 - 40 for j in range(1, len(occ))) else None
                    if k is None: continue
                    items.append((d, db, Hb, occ[:k + 1]))
        if not items:
            print(f"  [REAL-TEXT SWAP CONTROL | visit {vis + 1}] no renamable entities (named twice within a window) in the documents read yet", flush=True); return
        sel = [items[int(i)] for i in rs.permutation(len(items))[:n_max]]
        def build(db, Hb, occ, early, last):
            st = max(0, occ[-1] + len(Hb) + 24 - (L0 - 2)); st = min(st, occ[0]); out = db[st:occ[0]]; prev = occ[0]
            for j, o in enumerate(occ):
                if j: out += db[prev + len(Hb):o]
                if j == len(occ) - 1: t0 = len(out); out += last; return out, t0, t0 + len(last)
                out += early
                prev = o
        rows = []
        for d, db, Hb, occ in sel:
            N = _rd_name(rs); N2 = _rd_name(rs)
            while N2 == N: N2 = _rd_name(rs)
            sl = int(S_slot(d)); three = [(arm,) + build(db, Hb, occ, e_, l_) for arm, (e_, l_) in (('in', (N, N)), ('ctl', (N2, N)), ('orig', (Hb, Hb)))]
            if all(t[3] + 1 <= L0 for t in three): rows += [(sl, a, w, t0, t1, occ[-1] - occ[0]) for a, w, t0, t1 in three]
        res = []
        for sl in sorted({r[0] for r in rows}):
            R_ = [r for r in rows if r[0] == sl]
            for b0 in range(0, len(R_), 32):
                B_ = R_[b0:b0 + 32]; X, _ = _ws_batch(model, [r[2] for r in B_]); lp = F.log_softmax(_ws_run(model, X, sl).float(), -1)
                for j, r in enumerate(B_):
                    t0, t1 = r[3], r[4]; ix = torch.arange(t0 - 1, t1 - 1, device=lp.device)
                    nl = -lp[j, ix, X[j, t0:t1]].float().cpu().numpy()
                    res.append((r[1], nl, r[5]))
        byarm = {'in': [], 'ctl': [], 'orig': []}; byarm2 = {'in': [], 'ctl': [], 'orig': []}; near = {'in': [], 'ctl': []}; far = {'in': [], 'ctl': []}
        for arm, nl, dist in res:
            byarm[arm].append(float(nl.mean())); byarm2[arm].append(float(nl[1:].mean()) if len(nl) > 1 else float('nan'))
            if arm in near: (near if dist < 150 else far)[arm].append(float(nl.mean()))
        m = lambda v: float(np.nanmean(v)) if v else float('nan')
        print(f"  [REAL-TEXT SWAP CONTROL | visit {vis + 1}] (readout, inf_rt_swap_n) {len(rows) // 3} entities named twice or more in {len(set(id(s[1]) for s in sel))} documents read "
              f"({len(items)} candidates): the LAST mention renamed to a fresh made-up name, trunk alone, nats a byte - IN CONTEXT (earlier mentions renamed the same) "
              f"{m(byarm['in']):.3f} vs CONTROL (earlier mentions another fresh name) {m(byarm['ctl']):.3f}: READING GAP {m(byarm['ctl']) - m(byarm['in']):.3f} | after the first byte "
              f"{m(byarm2['in']):.3f} vs {m(byarm2['ctl']):.3f}: gap {m(byarm2['ctl']) - m(byarm2['in']):.3f} || mentions < 150 bytes apart ({len(near['in'])}): gap "
              f"{m(near['ctl']) - m(near['in']):.3f} | farther ({len(far['in'])}): gap {m(far['ctl']) - m(far['in']):.3f} || reference, ORIGINAL name at that mention {m(byarm['orig']):.3f}", flush=True)
    except Exception as e:
        _fail('inference.rtread:swap'); print(f"  [REAL-TEXT SWAP CONTROL] unavailable ({type(e).__name__}: {e})"[:240], flush=True)
