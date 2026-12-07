"""6 Dec 2026 kra82 NAMES ARE REPLACEABLE, measured by the TRUNK (readout only; nothing in the model changes).

The author's principle: a name is a stretch of text that can be replaced by another name without breaking the text around it - the
rest of the document stays as predictable ('Marie Curie was born in Warsaw' -> 'Ada Lovelace was born in Warsaw'), an ordinary phrase
does not ('a dental surgeon' -> 'a Ada Lovelace'). Per mention and in context ('Summer said' survives the swap, 'in summer' does not).
Offline with a small byte LM (litests/swap_names.py) the signal was weak (AUC 0.57); here the trunk itself predicts the context.
On the benchmark documents of the visited domains (Wikipedia paragraphs the model has read): candidate stretches = runs of words outside
the commonest word types (the label-free Zipf-head teacher; names AND ordinary phrases); each candidate mention is replaced by K other
candidates drawn at random; the trunk's bits on the next W bytes after it (store and memory off) are compared with the original.
REPLACEABILITY = - (the change with the BEST-FITTING replacement) and - (the median change). Gold entity names (numbers and dates
left out) only score: AUC for 'the candidate is a gold name', overall and on AMBIGUOUS strings (inside gold names in some documents,
outside them in others - offline only: the benchmark lists names, not mentions), against the candidates' rarity.
"""
import collections, re
import numpy as np
import torch
import torch.nn.functional as F
from platypus.common import _fail


def _auc(sc, lab):
    al = sorted(zip(sc, lab)); P = sum(lab); Nn = len(lab) - P; s9 = 0.0; i = 0
    while i < len(al):
        j = i
        while j < len(al) and al[j][0] == al[i][0]: j += 1
        s9 += (i + j + 1) / 2 * sum(1 for k in range(i, j) if al[k][1]); i = j
    return (s9 - P * (P + 1) / 2) / max(1, P * Nn) if P and Nn else float('nan')


@torch.no_grad()
def bench_swap(model, cfg, S_slot, vis):
    try:
        from platypus.inference.probes import _bench
        from platypus.inference.closed_form import _ws_batch, _ws_run
        from platypus.inference.jepa import cfg_seq_
        G = _bench(cfg); seen = sorted(int(k) for k in (model.__dict__.get('_t2s') or {}).keys())
        nm = G['ent_name']; ty = G.get('ent_type', {}); L0 = int(cfg_seq_(model)); W = 16; K = int(getattr(cfg, 'inf_bench_swap_k', 8))
        rs = np.random.RandomState(int(cfg.seed) + 9191 + vis)
        gold = {n for e, n in nm.items() if ty.get(e) not in ('NUM', 'TIME') and len(n) >= 2}
        skip = {n for e, n in nm.items() if ty.get(e) in ('NUM', 'TIME')}
        docs = [(d, t) for d in seen for t in G['docs'].get(str(d), [])]
        if len(docs) < 10: print(f"  [NAMES ARE REPLACEABLE | visit {vis + 1}] too few benchmark documents read ({len(docs)})", flush=True); return
        tok = lambda t: [m_ for m_ in re.finditer(r"\S+", t)]
        uc = collections.Counter(m_.group(0) for _d, t in docs for m_ in tok(t)); tot = sum(uc.values()); acc = 0; HEAD = set()
        for w, c in uc.most_common():
            if acc >= 0.5 * tot: break
            HEAD.add(w); acc += c
        core = lambda w: w.strip('.,;:()"\'')
        P9 = {}; C = []; SLOT = collections.defaultdict(list); slm = int(getattr(cfg, 'inf_bench_swap_slot', 0))   # (doc text, char start, char end, string, preceding word)
        for d, t in docs:
            ms = tok(t); i = 0
            while i < len(ms):
                w = ms[i].group(0)
                if w in HEAD or not any(ch.isalnum() for ch in w): i += 1; continue
                j = i
                while j < len(ms) and ms[j].group(0) not in HEAD and any(ch.isalnum() for ch in ms[j].group(0)) and j - i < 6: j += 1
                a0 = ms[i].start(); b0 = ms[j - 1].end(); s = t[a0:b0]; s2 = core(s); a1 = a0 + s.find(s2); b1 = a1 + len(s2)
                pv = ms[i - 1].group(0).lower() if i > 0 else '^'
                if s2 and s2 not in skip: C.append((d, t, a1, b1, s2)); SLOT[pv].append(s2); P9[(id(t), a1)] = pv
                i = j
        if len(C) < 50: print(f"  [NAMES ARE REPLACEABLE | visit {vis + 1}] too few candidates ({len(C)})", flush=True); return
        pool = [c[4] for c in C]; dfc = collections.Counter(s9 for _d9, s9 in set((id(c[1]), c[4]) for c in C))   # documents a candidate string occurs in
        pick = [C[int(i)] for i in rs.permutation(len(C))[:int(getattr(cfg, 'inf_bench_swap_n', 300))]]
        rows = []; nslot = 0
        from platypus.inference.distill import _ws_hidden
        for d, t, a, b, s in pick:
            sl = int(S_slot(d)); lo = max(0, a - (L0 - W - 40)); ctxe = min(len(t), b + W)
            reps = []
            if slm:
                sp = [x for x in SLOT.get(P9.get((id(t), a), ''), []) if x != s]
                for i in (rs.permutation(len(sp))[:K] if sp else []): reps.append(sp[int(i)])
                nslot += len(reps) >= K // 2
            for i in rs.permutation(len(pool))[:4 * K]:
                if pool[int(i)] != s and len(reps) < K: reps.append(pool[int(i)])
            vers = [t[lo:ctxe]] + [t[lo:a] + r + t[b:ctxe] for r in reps]
            vb = [v.encode('latin-1', 'replace')[:L0] for v in vers]; n_ctx = len(t[b:ctxe].encode('latin-1', 'replace'))
            if n_ctx < 4 or any(len(v) >= L0 for v in vb): continue
            X, _M = _ws_batch(model, vb)
            if slm: lg9, H9 = _ws_hidden(model, lambda: _ws_run(model, X, sl)); lp = F.log_softmax(lg9, -1); H9 = H9.float()
            else: lp = F.log_softmax(_ws_run(model, X, sl), -1); H9 = None
            def ctxbits(j):
                L = len(vb[j]); ts = range(L - n_ctx, L)
                return float(np.mean([-float(lp[j, t9 - 1, int(X[j, t9])]) / np.log(2) for t9 in ts]))
            b0 = ctxbits(0); dl = [ctxbits(j) - b0 for j in range(1, len(vb))]
            dz = [0.0]
            if H9 is not None and n_ctx >= 3:                                 # last-block state after each context byte but the last, against the original's
                L0v = len(vb[0]); h0 = H9[0, L0v - n_ctx:L0v - 1]
                dz = [float((1 - F.cosine_similarity(H9[j, len(vb[j]) - n_ctx:len(vb[j]) - 1], h0, dim=-1)).mean()) for j in range(1, len(vb))]
            rows.append((s in gold, False, min(dl), float(np.median(dl)), dfc[s], s, min(dz), float(np.median(dz))))
        if len(rows) < 30: print(f"  [NAMES ARE REPLACEABLE | visit {vis + 1}] too few scored ({len(rows)})", flush=True); return
        def zs(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() or 1.0)
        def line(R, name):
            lab = [int(r[0]) for r in R]
            out = (f"{name} (n {len(R)}, gold share {np.mean(lab):.2f}{f', slot-matched for {nslot / len(R):.2f}' if slm else ''}): BEST-FIT swap {_auc([-r[2] for r in R], lab):.3f} | "
                   f"MEDIAN swap {_auc([-r[3] for r in R], lab):.3f} | rarity {_auc([-r[4] for r in R], lab):.3f}")
            if slm:
                cb = list(zs([r[6] for r in R]) - zs([r[2] for r in R])); cm = list(zs([r[7] for r in R]) - zs([r[3] for r in R]))
                c2 = list(-zs([r[6] for r in R]) - zs([r[2] for r in R])); c2m = list(-zs([r[7] for r in R]) - zs([r[3] for r in R]))   # kra84: the GPU trunk (kra83 visit 1) moved
                out += (f" | STATE change best fit {_auc([r[6] for r in R], lab):.3f}, median {_auc([r[7] for r in R], lab):.3f} | COMBINED z(state) - z(bits) best fit "   #   LESS on names in both
                        f"{_auc(cb, lab):.3f}, median {_auc(cm, lab):.3f} | combined + rarity {_auc(list(np.asarray(cb) + zs([-r[4] for r in R])), lab):.3f}"
                        f" | BOTH LESS -z(state) - z(bits) best fit {_auc(c2, lab):.3f}, median {_auc(c2m, lab):.3f}, + rarity {_auc(list(np.asarray(c2) + zs([-r[4] for r in R])), lab):.3f}")
            return out
        nm9 = [r for r in rows if r[0]]; nn9 = [r for r in rows if not r[0]]
        print(f"  [NAMES ARE REPLACEABLE | visit {vis + 1}] (readout) {len(docs)} benchmark documents read, {len(C)} label-free candidate stretches (Zipf-head runs), "
              f"{len(rows)} mentions each swapped for {K} others; the trunk's bits on the next {W} bytes (store and memory off) || AUC 'is a gold name' (numbers and dates "
              f"left out; the benchmark lists names, not mentions, so the ambiguous per-mention test stays offline): " + line(rows, 'ALL')
              + f" || median change, best fit: gold {np.median([r[2] for r in nm9]) if nm9 else float('nan'):+.3f}, others {np.median([r[2] for r in nn9]) if nn9 else float('nan'):+.3f} bits a byte"
              + f" | most replaceable non-names {[r[5] for r in sorted(nn9, key=lambda r: r[2])[:5]]} | least replaceable names {[r[5] for r in sorted(nm9, key=lambda r: -r[2])[:5]]}", flush=True)
    except Exception as e9:
        _fail('inference.swap'); print(f"  [NAMES ARE REPLACEABLE | visit {vis + 1}] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
