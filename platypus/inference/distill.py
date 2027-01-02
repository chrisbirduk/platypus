"""DISTILLATION IN SLEEP (inf_distill, 10 Nov; off by default). The memory's facts are taught to the trunk while it sleeps - the
complementary-learning-systems loop (the hippocampus teaches the cortex). Each sleep, BEFORE the name memory is rebuilt: inf_distill_steps
steps on the trunk's blocks only (heads, private tables, gates untouched), each step one slot: inf_distill_rows questions about stored
facts and conclusions (the name memory's material: live conclusions and name-to-name facts seen at least twice) in SELF-WRITTEN wordings -
some with text between the name and the answer, so the subject has to be carried - none of them a test wording; target = the stored
answer, loss on the answer bytes only; both memories off. PROTECTION: anchor rows (stored real sentences of the same slot) keep the
model's outputs on ordinary text at what they were before this sleep's distillation (KL, weight inf_distill_anchor); a BRAKE measures
the visited domain's and the old domains' BPC before and after and rolls the whole distillation back if either rises by more than
inf_distill_brake. CONTROL: a fixed fifth of the facts (by a hash of the fact) is never taught. READOUT: recall from the trunk (every
memory off) in the TEST wordings for a sample of the taught facts and of the never-taught control, before and after; across sleeps, [FROM THE WEIGHTS, FIXED SET] (with and without the closed-form edits) is the consolidation measure."""
import os
import time
import math
import re
import collections
import copy
import numpy as np
import torch
import torch.nn.functional as F
from platypus.common import _fail, _HO_TWO


class _GistShared(dict):
    """26 Dec kra184 SHARED-BASIS GIST (inf_gist_shared K): one basis U_s, V_s (d x K) for every relation, each relation only a K-vector of coefficients c_r:
    z_B ~ z_A + U_s diag(c_r) V_s^T z_A. Offline (gist_cost_test, 24 relations, 2 seeds): held-out right 0.23-0.24 vs 0.16-0.19 at rank 8 per relation, 6.1-6.3 vs
    7.1-7.2 bits a fact, 13,824 vs 36,864 parameters, repaid after 85-90k facts vs 360-390k; chaining as well (two hops 0.21 vs 0.20-0.22). Behaves as the
    per-relation dict: ['U'] = U_s * c_r per relation (R x d x K, live), ['V'] = V_s for every relation; 'leaf' and 'params' are the trained tensors."""
    def __getitem__(s, k):
        if k == 'U': return dict.__getitem__(s, 'Us').unsqueeze(0) * dict.__getitem__(s, 'C').unsqueeze(1)
        if k == 'V': return dict.__getitem__(s, 'Vs').unsqueeze(0).expand(dict.__getitem__(s, 'C').shape[0], -1, -1)
        return dict.__getitem__(s, k)

_DT_FORMS = ("In short, {A} {r} ", "Notes on {A}: {A} {r} ", "{A}, as noted before, {r} ", "As for {A}, people say {A} {r} ",
             "Q: {A} {r} whom? A: ", "{A}, whose name came up earlier in the report, {r} ", "From the notes: {A} {r} ")
_DT_PARA = {'works with': 'is a colleague of', 'lives near': 'is a neighbour of', 'reports to': 'is managed by', 'is a partner of': 'is partnered with',
            'trained under': 'was taught by', 'is connected to': 'is tied to'}
_DT_REFUSE = 'unknown'                                                   # 12 Nov REFUSAL ROWS (inf_distill_refuse): the answer to a question about a name
_DT_REFUSE_SYL = ['bo', 'ne', 'ri', 'so', 'pa', 'gu', 'lin', 'mor', 'tes', 'vad', 'hel', 'zo']   #   never read; fresh names from syllables the false-memory
_DT_TEST = ("{A} is tied to ", "The one tied to {A} is ", "It is on record that {A} {r} ")   # never taught (checked below)
_DT_FORMS2 = ("Earlier we saw that {A} {r} ", "It turns out {A} {r} ", "Remember: {A} {r} ", "According to the file, {A} {r} ",
              "Of all people, {A} {r} ", "Ask anyone and they will say {A} {r} ", "{A} (mentioned above) {r} ", "Fact: {A} {r} ",
              "The notes about {A} say {A} {r} ", "{A}; in other words, {A} {r} ", "Some say that {A} {r} ", "Plainly, {A} {r} ",
              "Going back to {A}: {A} {r} ", "{A}, it seems, {r} ")   # 12 Nov: inf_distill_forms > 7 adds these (none a test wording)


def _dt_forms(cfg):
    """the self-written question wordings in use: the original 7, + up to 14 more (inf_distill_forms)"""
    n = max(1, min(len(_DT_FORMS) + len(_DT_FORMS2), int(getattr(cfg, 'inf_distill_forms', 7))))
    fs = (_DT_FORMS + _DT_FORMS2)[:n]
    assert all('tied to' not in f and 'on record' not in f and 'We read' not in f for f in fs)   # no taught wording is a test wording
    return fs


def _dw_src_bytes(S_, e, n=2):
    """the fact's stored source sentence(s) as bytes (up to n)"""
    it9 = S_.get('it', []); ss = []
    for i9 in (e.get('src') or ())[:n]:
        if isinstance(i9, (int, np.integer)) and 0 <= int(i9) < len(it9):
            b9 = it9[int(i9)]['s']
            b9 = bytes(int(v) & 255 for v in b9.tolist()) if hasattr(b9, 'tolist') and not isinstance(b9, (bytes, bytearray)) else (b9.encode('latin-1', 'replace') if isinstance(b9, str) else bytes(b9))
            ss.append(b9.strip())
    return ss


def _dw_decl(S_, e, L0, src=True):
    """12 Nov VIEW ALIGNMENT: the fact's DECLARATION and the position whose state predicts the answer's first byte: the stored source
    sentence cut after the answer (the answer found after a space, after the subject when the subject is there; trimmed from the left to
    the window), else the plain 'A r ans.'. Returns (bytes, position, 'src' | 'plain')"""
    ab = e['ans'].encode('latin-1', 'replace'); Ab = e['A'].encode('latin-1', 'replace')
    if src:
        for sb in _dw_src_bytes(S_, e):
            i = sb.find(b' ' + ab, max(0, sb.find(Ab)))
            if i < 1 or (Ab not in sb[:i + 1] and sb.find(Ab) >= 0): continue
            d = sb[:i + 1 + len(ab)]; cut = max(0, len(d) - (L0 - 2)); d = d[cut:]; pos = i - cut
            if pos >= 1: return d, pos, 'src'
    pb = f"{e['A']} {e['r']} ".encode('latin-1', 'replace'); return pb + ab + b'.', len(pb) - 1, 'plain'


def _ws_hidden(model, fn):
    """(fn(), the last block's output states during it) - the trunk's state that the view alignment compares"""
    H = {}

    def hk(m_, i_, o_): H['h'] = o_[0] if isinstance(o_, tuple) else o_
    h_ = model.blocks[-1].register_forward_hook(hk)
    try: out = fn()
    finally: h_.remove()
    return out, H.get('h')


@torch.no_grad()
def _dw_align_probe(model, S_, S_slot, es, src):
    """for taught facts and the never-taught control (never aligned): cosine between the last-block state where a TEST-wording question
    predicts its answer and the state where the fact's declaration predicts it - 'It is on record that A r' (it ends in the declaration's
    own 'A r ', so it is near 1 by construction) and the paraphrased relation ('A is a colleague of', a different ending: the informative
    one); and RECALL IN THE READING FORM: the trunk completes the fact's own declaration (every answer byte top-1 after its source
    sentence's prefix) - whether reading put the fact in the weights at all, which alignment can only route to, not create"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.jepa import cfg_seq_
    L0 = int(cfg_seq_(model)); c1, c2, rd, c0, pl = [], [], [], [], []; prev = None   # c0: the 'on record' question vs ANOTHER fact's declaration
    for e in es:
        if e['key'][0] == 'conclusion': continue
        sl = int(S_slot(e['d'])); d, pos, _ = _dw_decl(S_, e, L0, src); ab = e['ans'].encode('latin-1', 'replace')
        Xd, _ = _ws_batch(model, [d]); lg, hd = _ws_hidden(model, lambda: _ws_run(model, Xd, sl))
        if hd is None or pos >= hd.shape[1]: continue
        n_ = min(len(ab), lg.shape[1] - pos)
        if n_ == len(ab): rd.append(bool((lg[0, pos:pos + n_].argmax(-1) == torch.tensor(list(ab), device=lg.device)).all()))
        pp = f"{e['A']} {e['r']} ".encode('latin-1', 'replace'); Xp, _ = _ws_batch(model, [pp + ab + b'.']); lp = _ws_run(model, Xp, sl)   # PLAIN 'A r ' (no sentence context)
        if len(pp) - 1 + len(ab) <= lp.shape[1]: pl.append(bool((lp[0, len(pp) - 1:len(pp) - 1 + len(ab)].argmax(-1) == torch.tensor(list(ab), device=lp.device)).all()))
        qs = [(c1, f"It is on record that {e['A']} {e['r']} ")] + ([(c2, f"{e['A']} {_DT_PARA[e['r']]} ")] if e['r'] in _DT_PARA else [])
        for acc, q in qs:
            pb = q.encode('latin-1', 'replace'); Xq, _ = _ws_batch(model, [pb + ab + b'.']); _, hq = _ws_hidden(model, lambda: _ws_run(model, Xq, sl))
            if hq is not None and len(pb) - 1 < hq.shape[1]:
                acc.append(float(F.cosine_similarity(hq[0, len(pb) - 1].float(), hd[0, pos].float(), dim=0)))
                if acc is c1 and prev is not None: c0.append(float(F.cosine_similarity(hq[0, len(pb) - 1].float(), prev, dim=0)))
        prev = hd[0, pos].float()
    m = lambda v: f"{np.mean(v):.3f} ({len(v)})" if v else "nan (0)"
    return (f"cosine, 'on record' wording {m(c1)} (vs ANOTHER fact's declaration {m(c0)}), PARAPHRASED relation {m(c2)}; "
            f"recall completing its own declaration {m(rd)}, completing plain 'A r' {m(pl)}")


def _dt_recall_para(model, S_slot, es):
    """open-ended recall from the trunk in the PARAPHRASED test wording only ('A is a colleague of'; facts whose relation has one)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    isl = lambda b: 65 <= b <= 90 or 97 <= b <= 122; ok = []
    for e in es:
        if e['r'] not in _DT_PARA: continue
        pb = f"{e['A']} {_DT_PARA[e['r']]} ".encode('latin-1', 'replace'); tb = (e['ans'] + '.').encode('latin-1', 'replace'); X, _ = _ws_batch(model, [pb + tb])
        with torch.no_grad(): lg = _ws_run(model, X, int(S_slot(e['d'])))[0]
        p0 = len(pb) - 1; ps = torch.arange(p0, p0 + len(tb), device=lg.device)
        if int(ps[-1]) >= lg.shape[0]: continue
        top = lg[ps].argmax(-1); tr = torch.tensor(list(tb), device=lg.device)
        ok.append(bool((top[:-1] == tr[:-1]).all()) and not isl(int(top[-1])))
    return (float(np.mean(ok)) if ok else float('nan')), len(ok)


def _bench_rel(cfg, G):
    """12 Dec kra121 (inf_rtx_directed): the benchmark's gold relations for the real-text recall readouts - the embed's own list (UNORDERED
    pairs, the relation types of both directions merged, so some questions are asked backwards) or the DIRECTED list rebuilt from the
    Re-DocRED source (inference.rteval), in the same shape (head, tail, 0, [relations])"""
    if not int(getattr(cfg, 'inf_rtx_directed', 0)): return G['rel']
    from platypus.inference.rteval import bench_directed
    d = collections.defaultdict(list)
    for h, t, p in bench_directed(): d[(h, t)].append(p)
    return [(h, t, 0, ps) for (h, t), ps in sorted(d.items())]


_BR_T = {'P19': "{h} was born in ", 'P20': "{h} died in ", 'P27': "{h} is a citizen of ", 'P69': "{h} was educated at ", 'P54': "{h} played for ",
         'P463': "{h} is a member of ", 'P50': "{h} was written by ", 'P57': "{h} was directed by ", 'P175': "{h} was performed by ",
         'P264': "{h} was released on the label ", 'P571': "{h} was founded in ", 'P577': "{h} was first published in ", 'P569': "{h} was born on ",
         'P570': "{h} died on ", 'P131': "{h} is located in ", 'P17': "{h} is in the country ", 'P150': "{h} contains ", 'P36': "The capital of {h} is ",
         'P102': "{h} is a member of the party ", 'P108': "{h} worked for ", 'P26': "{h} was married to ", 'P40': "A child of {h} is ",
         'P22': "The father of {h} is ", 'P3373': "A sibling of {h} is ", 'P1344': "{h} took part in ", 'P361': "{h} is part of ",
         'P527': "{h} includes ", 'P159': "The headquarters of {h} are in ", 'P740': "{h} was formed in ", 'P276': "{h} took place in "}


@torch.no_grad()
def _dw_cand_mc(model, sl, prompt, cands):
    """index of the candidate with the best MEAN log-probability per byte after PROMPT (store and memory off)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    pb = prompt.encode('latin-1', 'replace'); cb = [(c + '.').encode('latin-1', 'replace') for c in cands]
    X, _ = _ws_batch(model, [pb + c for c in cb]); lp = F.log_softmax(_ws_run(model, X, sl).float(), -1); sc = []
    from platypus.inference.closed_form import _vec_on as _vo9, _vals as _vl9
    if _vo9(model):                                                            # kra178: the same per-row means, one copy
        p0 = len(pb) - 1; nn9 = [min(len(c), lp.shape[1] - p0) for c in cb]
        v9 = _vl9([lp[j, torch.arange(p0, p0 + n_, device=lp.device), X[j, p0 + 1:p0 + 1 + n_]].mean() if n_ > 0 else None for j, n_ in enumerate(nn9)])
        return int(np.argmax([float(x) if x is not None else -1e9 for x in v9]))
    for j, c in enumerate(cb):
        p0 = len(pb) - 1; n_ = min(len(c), lp.shape[1] - p0)
        sc.append(float(lp[j, torch.arange(p0, p0 + n_, device=lp.device), X[j, p0 + 1:p0 + 1 + n_]].mean()) if n_ > 0 else -1e9)
    return int(np.argmax(sc))


def _dw_cand_scores(model, sl, prompt, cands):
    """21 Nov kra23: the MEAN log-probability per byte of each candidate after PROMPT (store and memory off), as _dw_cand_mc scores them"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    pb = prompt.encode('latin-1', 'replace'); cb = [(c + '.').encode('latin-1', 'replace') for c in cands]
    X, _ = _ws_batch(model, [pb + c for c in cb]); lp = F.log_softmax(_ws_run(model, X, sl).float(), -1); sc = []
    from platypus.inference.closed_form import _vec_on as _vo9, _vals as _vl9
    if _vo9(model):                                                            # kra178: the same per-row means, one copy
        p0 = len(pb) - 1; nn9 = [min(len(c), lp.shape[1] - p0) for c in cb]
        v9 = _vl9([lp[j, torch.arange(p0, p0 + n_, device=lp.device), X[j, p0 + 1:p0 + 1 + n_]].mean() if n_ > 0 else None for j, n_ in enumerate(nn9)])
        return [float(x) if x is not None else float('nan') for x in v9]
    for j, c in enumerate(cb):
        p0 = len(pb) - 1; n_ = min(len(c), lp.shape[1] - p0)
        sc.append(float(lp[j, torch.arange(p0, p0 + n_, device=lp.device), X[j, p0 + 1:p0 + 1 + n_]].mean()) if n_ > 0 else float('nan'))
    return sc


def _rtx_rep(d, di):
    """12 Nov REAL-TEXT REPLAY: which benchmark documents are replayed (half, by a hash of domain and document index); the rest are the control"""
    import zlib
    return zlib.crc32(f"rtx|{int(d)}|{int(di)}".encode()) % 2 == 0


def _rtx_slot(cfg, S_slot, d, seen, ask=False):
    """13 Nov (inf_distill_rtx_slot): the slot benchmark documents are replayed through AND asked through. -1 = the slot of the domain the
    document was assigned to (the benchmark's documents are Wikipedia text split across domains 0-4; cg27a_rtxt: Gutenberg's slot replayed 53 of
    them, Gutenberg forgetting +0.224); k >= 0 = always domain k's slot (1 = Wikipedia), None while k is not yet visited (no replay then)"""
    k = int(getattr(cfg, 'inf_distill_rtx_slot', -1))
    if k < 0 or (ask and k not in seen): return int(S_slot(d))              #   (questions fall back to the document's own slot until k is visited)
    return int(S_slot(k)) if k in seen else None


def _dw_bench_recall(model, cfg, S_slot, vis):
    """12 Nov READOUT: REAL-TEXT RECALL FROM THE WEIGHTS - Re-DocRED gold relations of the benchmark documents the model has READ (planted
    once in pass 1, in visited domains), whose two names stand in one sentence, asked in a templated test wording per relation type
    ('X was born in'); the true object against up to 9 other entity names of the same type from the same domain's documents (mean
    log-prob per byte; chance ~0.1-0.2), and the same question with the subject replaced by a fresh name (the relation prior alone).
    With inf_distill_rtx (real-text replay of half the documents), split into REPLAYED documents and the never-replayed CONTROL half."""
    from platypus.inference.probes import _bench
    G = _bench(cfg); seen = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys()); rs = np.random.RandomState(int(cfg.seed) + 4242 + vis)
    nm = G['ent_name']; ty = G.get('ent_type', {}); items = []; rtx = int(getattr(cfg, 'inf_distill_rtx', 0)) > 0
    for d in sorted(seen):
        dl = G['docs'].get(str(d), [])
        if not dl: continue
        inD = sorted(set(e for e, n in nm.items() if any(n in t for t in dl)))   # 26 Nov: sorted, so the distractor order does not depend on the hash seed
        for di, doc in enumerate(dl):
            sents = re.split(r'(?<=[.!?])\s+', doc); inX = set(e for e in inD if nm[e] in doc)
            for h, t, fl, ps in _bench_rel(cfg, G):
                if str(h) not in inX or str(t) not in inX: continue
                pc = next((p for p in ps if p in _BR_T), None)
                if pc is None: continue
                H, T = nm[str(h)], nm[str(t)]
                if len(H) < 3 or len(T) < 3 or not any(H in s_ and T in s_ for s_ in sents): continue
                same = [nm[e] for e in inD if e not in (str(h), str(t)) and ty.get(e) == ty.get(str(t)) and len(nm[e]) >= 3]
                if len(same) >= 3: items.append((d, pc, H, T, same, _rtx_rep(d, di) if rtx else False))
    if not items: print(f"  [REAL-TEXT RECALL | visit {vis + 1}] no readable benchmark relations in the visited domains yet", flush=True); return
    items = list({(x[0], x[2], x[3]): x for x in items}.values())
    fresh = lambda: ''.join(rs.choice(['ka', 'to', 'mi', 'ra', 've', 'lo', 'du', 'sen', 'tar', 'bel'], 3)).capitalize()
    def score(L):
        L = [L[int(i)] for i in rs.permutation(len(L))[:64]]; ok = []; pri = []
        for d, pc, H, T, same, rp in L:
            oth = [same[int(i)] for i in rs.permutation(len(same))[:9]]; cands = [T] + oth; sl = _rtx_slot(cfg, S_slot, d, seen, ask=True)
            ok.append(_dw_cand_mc(model, sl, _BR_T[pc].format(h=H), cands) == 0); pri.append(_dw_cand_mc(model, sl, _BR_T[pc].format(h=fresh()), cands) == 0)
        ch = np.mean([1.0 / (1 + min(9, len(x[4]))) for x in L]) if L else float('nan')
        return (f"the true object among up to 10 same-type names {np.mean(ok) if ok else float('nan'):.2f} | with a FRESH subject (relation prior alone) "
                f"{np.mean(pri) if pri else float('nan'):.2f} | chance {ch:.2f} ({len(L)} asked)"), L
    pcs = collections.Counter(x[1] for x in items).most_common(4)
    if rtx:
        a, _ = score([x for x in items if x[5]]); b, _ = score([x for x in items if not x[5]])
        print(f"  [REAL-TEXT RECALL | visit {vis + 1}] benchmark relations in documents READ (two names in one sentence; commonest {pcs}): FROM THE WEIGHTS, "
              f"REPLAYED documents: {a} || CONTROL documents (read once, never replayed): {b}", flush=True)
    else:
        a, _ = score(items)
        print(f"  [REAL-TEXT RECALL | visit {vis + 1}] benchmark relations in documents READ (two names in one sentence; commonest {pcs}): FROM THE WEIGHTS, {a}", flush=True)


_RTX_PRON = ('He ', 'She ', 'It ', 'They ', 'His ', 'Her ', 'Its ', 'Their ', 'The ')


def _dw_bench_diag(model, cfg, S_slot, vis):
    """12 Nov READOUT: REAL-TEXT RECALL DIAGNOSTICS - why recall sits near the prior. Benchmark relations of documents read, from ONE
    sentence: NAMED (both names in the sentence, subject first) or PRONOUN-LED (the subject is the document's title, the sentence opens with
    He / She / It / They / The ...). Per group (replayed / control documents x named / pronoun-led): STORAGE - the trunk completes the
    object after the sentence's own prefix, as read (every byte top-1); OWN-FRAME recall - the question in the sentence's own words with the
    subject named ('Thatcher, a native of'); TEMPLATE recall ('Thatcher was born in') and the FRESH-subject prior; the last three among the
    same 10 candidates (true object + 9 same-type names of the domain)."""
    from platypus.inference.probes import _bench
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.jepa import cfg_seq_
    G = _bench(cfg); seen = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys()); rs = np.random.RandomState(int(cfg.seed) + 4646 + vis)
    nm = G['ent_name']; ty = G.get('ent_type', {}); L0 = int(cfg_seq_(model)); rtx = int(getattr(cfg, 'inf_distill_rtx', 0)) > 0; items = []
    PR = ('He ', 'She ', 'It ', 'They ', 'His ', 'Her ', 'Its ', 'Their ')
    for d in sorted(seen):
        dl = G['docs'].get(str(d), [])
        inD = sorted(set(e for e, n in nm.items() if any(n in t for t in dl)))   # 26 Nov: sorted, so the distractor order does not depend on the hash seed
        for di, doc in enumerate(dl):
            sents = re.split(r'(?<=[.!?])\s+', doc); inX = set(e for e in inD if nm[e] in doc)
            for h, t, fl, ps in _bench_rel(cfg, G):
                if str(h) not in inX or str(t) not in inX: continue
                pc = next((p for p in ps if p in _BR_T), None)
                if pc is None: continue
                H, T = nm[str(h)], nm[str(t)]
                if len(H) < 3 or len(T) < 3: continue
                same = [nm[e] for e in inD if e not in (str(h), str(t)) and ty.get(e) == ty.get(str(t)) and len(nm[e]) >= 3]
                if len(same) < 3: continue
                got = None
                for s_ in sents:
                    if T not in s_: continue
                    j = s_.index(T)
                    if H in s_ and s_.index(H) + len(H) < j:
                        mid = s_[s_.index(H) + len(H):j]
                        if 0 < len(mid.split()) <= 15: got = ('named', s_[:j], H + mid); break
                    elif H not in s_ and doc.startswith(H) and (s_.startswith(PR) or s_.startswith('The ')) and j > 0:
                        cut = s_.index(' ') if s_.startswith(PR) else s_.index(' ', 4) if ' ' in s_[4:] else -1
                        if 0 < cut < j and len(s_[cut:j].split()) <= 15: got = ('pronoun-led', s_[:j], H + s_[cut:j]); break
                if got: items.append((d, pc, H, T, same, _rtx_rep(d, di) if rtx else False, got[0], got[1], got[2]))
    if not items: return
    items = list({(x[0], x[2], x[3]): x for x in items}.values())
    fresh = lambda: ''.join(rs.choice(['ka', 'to', 'mi', 'ra', 've', 'lo', 'du', 'sen', 'tar', 'bel'], 3)).capitalize()
    def score(L):
        L = [L[int(i)] for i in rs.permutation(len(L))[:48]]; st, own, tpl, pri = [], [], [], []
        for d, pc, H, T, same, rp, kd, pre, oq in L:
            sl = _rtx_slot(cfg, S_slot, d, seen, ask=True); oth = [same[int(i)] for i in rs.permutation(len(same))[:9]]; cands = [T] + oth
            pb = pre.encode('latin-1', 'replace')[-(L0 - 2 - len(T)):]; tb = T.encode('latin-1', 'replace'); X, _ = _ws_batch(model, [pb + tb + b' '])
            with torch.no_grad(): lg = _ws_run(model, X, sl)[0]
            p0 = len(pb) - 1
            if p0 + len(tb) <= lg.shape[0]: st.append(bool((lg[p0:p0 + len(tb)].argmax(-1) == torch.tensor(list(tb), device=lg.device)).all()))
            own.append(_dw_cand_mc(model, sl, oq.rstrip() + ' ', cands) == 0); tpl.append(_dw_cand_mc(model, sl, _BR_T[pc].format(h=H), cands) == 0)
            pri.append(_dw_cand_mc(model, sl, _BR_T[pc].format(h=fresh()), cands) == 0)
        m = lambda v: f"{np.mean(v):.2f}" if v else "nan"
        return f"storage {m(st)} | own-frame {m(own)} | template {m(tpl)} | prior {m(pri)} ({len(L)})"
    parts = []
    for rp in ((True, False) if rtx else (False,)):
        for kd in ('named', 'pronoun-led'):
            L = [x for x in items if x[5] == rp and x[6] == kd]
            if L: parts.append(f"{'REPLAYED' if rp else ('CONTROL' if rtx else 'ALL')}, {kd}: {score(L)}")
    print(f"  [REAL-TEXT RECALL, DIAGNOSTICS | visit {vis + 1}] from the weights; storage = completes the object after its own sentence; own-frame / template / prior "
          f"= the true object among up to 10 same-type names (chance ~0.10) || " + " || ".join(parts), flush=True)
_RTX_LEAD = {'In', 'On', 'At', 'After', 'During', 'Before', 'Since', 'From', 'For', 'By', 'As', 'A', 'An', 'When', 'While', 'Although', 'However', 'Following', 'Between', 'Despite', 'Under', 'With', 'Of', 'This', 'These', 'That', 'There'}
_RTX_FORMS = ("In short, ", "From the notes: ", "As noted before, ", "It turns out ")


def _rtx_views(sent, title, L0, maxw=12):
    """12 Nov REAL-TEXT VIEWS: (question, declaration, position) pairs cut from one sentence - subject = the opening capitalised run, or
    the document's TITLE for a sentence led by a pronoun / 'The'; object = the next capitalised run within maxw words; declaration = the
    sentence up to the object (its state predicts the object); question = a self-written lead-in + subject + the words between (never a
    test template: always a lead-in)"""
    out = []
    caps = [(m.start(), m.end()) for m in re.finditer(r"(?:[A-Z][\w'\-]*)(?:\s+(?:of|de|the|and|von|van|la|le)?\s*[A-Z][\w'\-]*)*", sent)]
    if not caps: return out
    if caps[0][0] == 0 and not sent.startswith(_RTX_PRON):
        subj = sent[caps[0][0]:caps[0][1]]; rest0 = caps[0][1]; objs = caps[1:]
        if subj.split()[0] in _RTX_LEAD: return out                         #   'In 1979 ...', 'After the war ...': no subject
    elif sent.startswith(_RTX_PRON) and title: subj = title; rest0 = sent.index(' ') if sent.startswith(_RTX_PRON[:4]) else sent.index(' ', 4) if ' ' in sent[4:] else 0; objs = [c for c in caps if c[0] > rest0]
    else: return out
    for k, (o0, o1) in enumerate(objs[:3]):
        mid = sent[rest0:o0].strip()
        if not mid or len(mid.split()) > maxw or len(mid) < 2: continue
        decl = sent[:o0].encode('latin-1', 'replace')
        if len(decl) < 8: continue
        decl = decl[-(L0 - 2):]; pos = len(decl) - 1
        if decl[-1:] != b' ': continue
        q = (_RTX_FORMS[k % len(_RTX_FORMS)] + subj + ' ' + mid + ' ').encode('latin-1', 'replace')
        out.append((q, decl, pos))
    return out


def _rtx_weights(model, rtx, alpha, vis, bs=64):
    """12 Nov REPLAY BY STORAGE CHECK (inf_distill_rtx_space): the trunk's mean next-byte loss (store and memory off) on every replayed
    real sentence of each slot; replay probability ~ clip(loss, q10, q90) ** alpha, so sentences the trunk already predicts (stored) are
    replayed less and the ones it does not, more (prioritised replay; Schaul et al. 2016, Mattar & Daw 2018). Prints the loss spread, the
    share of replay going to the hardest and the easiest quarter (uniform 0.25), and how last visit's hardest quarter moved."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    H = model.__dict__.setdefault('_rtx_hist', {}); W = {}; allL = []; easy = hard = 0.0; nsl = 0; mv = []
    prevhard = model.__dict__.get('_rtx_hard') or set(); newhard = set()
    for sl, ss in rtx.items():
        Ls = []
        with torch.no_grad():
            for i in range(0, len(ss), bs):
                X, M = _ws_batch(model, ss[i:i + bs]); lg = _ws_run(model, X, sl); T = lg.shape[1]; m = M[:, 1:T + 1].float()
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), X[:, 1:T + 1].reshape(-1), reduction='none').view(m.shape)
                Ls.extend(((ce * m).sum(1) / m.sum(1).clamp(min=1)).cpu().tolist())
        Ls = np.asarray(Ls, float); lo, hi = np.quantile(Ls, 0.1), np.quantile(Ls, 0.9); w = np.clip(Ls, lo, hi) ** float(alpha)
        w = w / w.sum() if w.sum() > 0 else np.full(len(Ls), 1.0 / len(Ls)); W[sl] = w; allL.extend(Ls.tolist()); nsl += 1
        o = np.argsort(Ls); q = max(1, len(Ls) // 4); hard += float(w[o[-q:]].sum()); easy += float(w[o[:q]].sum())
        for j in o[-q:]: newhard.add(hash(ss[int(j)]))
        for j, x in enumerate(ss):
            k = hash(x)
            if k in prevhard and k in H: mv.append(Ls[j] - H[k])
            H[k] = float(Ls[j])
    model.__dict__['_rtx_hard'] = newhard
    if allL:
        print(f"  [DISTILLATION, REPLAY BY STORAGE CHECK | visit {vis + 1}] the trunk's loss on {len(allL)} replayed sentences (nats per byte): median {np.median(allL):.3f}, "
              f"q10 {np.quantile(allL, 0.1):.3f}, q90 {np.quantile(allL, 0.9):.3f} | replay share to the HARDEST quarter {hard / max(1, nsl):.2f}, to the EASIEST "
              f"{easy / max(1, nsl):.2f} (uniform 0.25; alpha {alpha}) | last visit's hardest quarter: loss change {np.mean(mv) if mv else float('nan'):+.3f} ({len(mv)} sentences)", flush=True)
    return W


def _dw_false_probe(model, cfg, S_slot, ents, held, vis, S_=None):
    """12 Nov READOUT: FALSE MEMORIES - questions about facts NEVER read: (a) a FRESH name with a known relation ('It is on record that
    Kamisen works with'), (b) a KNOWN subject with a relation it has no fact for. Greedy answer from the trunk (store and memory off): the
    share that is a STORED name (a confabulation drawn from memory), for (b) also the share that is the subject's object for ANOTHER
    relation (leakage across relations), and the mean probability of the answer's first byte (confidence)."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.jepa import cfg_seq_
    rs = np.random.RandomState(int(cfg.seed) + 4343 + vis); fs = [e for e in ents + held if e['key'][0] == 'fact']
    if len(fs) < 8: return
    known = set(e['A'] for e in fs) | set(e['ans'] for e in fs); rels = sorted(set(e['r'] for e in fs)); bysub = collections.defaultdict(dict)
    for e in fs: bysub[e['A']][e['r']] = e['ans']
    COL = {'on': False, 'q': []}; CONF = {}
    def ask(A, r, d):
        sl = int(S_slot(d)); pb = f"It is on record that {A} {r} ".encode('latin-1', 'replace')
        pc = pb[-(max(2, int(cfg_seq_(model))) - 1):]                       # 2 Dec: keep the prompt's END inside the window (local seq 64: long relations crashed visit 3+)
        if COL['on']: COL['q'].append((pb, sl, pc)); return '', 0.0          # kra75: first pass collects the questions (answered in batches below)
        a = _dw_greedy(model, pb, sl, 20)
        if (pc, sl) in CONF: return a, CONF[(pc, sl)]
        X, _ = _ws_batch(model, [pc + b'x'])
        with torch.no_grad(): lg = _ws_run(model, X, sl)[0, len(pc) - 1].float()
        return a, float(F.softmax(lg, -1).max())
    nq = int(getattr(cfg, 'inf_distill_false_probe_n', 32)); ref = lambda a: a.lower().startswith(_DT_REFUSE)
    def build():
        A_ = []; Aa = []; nm_list = []; sub_list = []                             # (answer strings kept for the ABSTENTION readout below)
        for _ in range(nq):
            e = fs[rs.randint(len(fs))]; nm = ''.join(rs.choice(['ka', 'to', 'mi', 'ra', 've', 'lo', 'du', 'sen', 'tar', 'bel', 'nor', 'qui'], rs.randint(2, 4))).capitalize()
            if nm in known: continue
            if int(getattr(cfg, 'inf_fm_fresh_unread', 0)) and _fm_familiar(S_, nm): continue   # 3 Dec kra71: a 'fresh' name the store has READ is not fresh
            a, c = ask(nm, e['r'], e['d']); A_.append((a in known, c)); Aa.append(a); nm_list.append((nm, e['r']))
        B_ = []; Ba = []
        subs = [s for s in bysub if len(set(rels) - set(bysub[s]))]
        for i in rs.permutation(len(subs))[:nq]:
            A = subs[int(i)]; r = rels[rs.randint(len(rels))]
            if r in bysub[A]: continue
            d = next(e['d'] for e in fs if e['A'] == A); a, c = ask(A, r, d); B_.append((a in known, a in bysub[A].values(), c)); Ba.append(a); sub_list.append((A, r))
        K_ = []; Ka = []; kq_list = []                                            # (c) KNOWN facts (taught): is the trunk MORE CONFIDENT where it knows? - the
        tf = [e for e in ents if e['key'][0] == 'fact']                           #   same question form and the same confidence measure (first answer byte)
        for i in rs.permutation(len(tf))[:nq]:
            e = tf[int(i)]; a, c = ask(e['A'], e['r'], e['d']); K_.append((a == e['ans'], c)); Ka.append(a); kq_list.append((e['A'], e['r']))
        D_ = []                                                                  # 3 Dec kra71 (d) GATE COST: planted facts in a domain already read whose (A, r) the
        if int(getattr(cfg, 'inf_fm_gate', 0)) and int(getattr(cfg, 'inf_fm_cost', 0)):   #   name memory does NOT hold (read, not recorded): the trunk's answer, and
            try:                                                                  #   whether the gate would let it through (a right answer it blocks is the cost)
                from platypus.inference.probes import inf_probes
                vd_ = set(e['d'] for e in ents + held); cand_ = []
                for q_ in inf_probes(cfg):
                    for i_ in range(len(q_['names']) - 1):
                        A9, B9, r9, d9 = q_['names'][i_], q_['names'][i_ + 1], q_['rels'][i_], q_['doms'][i_]
                        if d9 in vd_ and r9 not in bysub.get(A9, {}): cand_.append((A9, r9, B9, d9))
                model.__dict__['_fm_cand'] = list(cand_)                         # kra93: the whole read-not-recorded pool (the bigger consolidation ledger)
                for i_ in rs.permutation(len(cand_))[:nq]:
                    A9, r9, B9, d9 = cand_[int(i_)]; a, c = ask(A9, r9, d9); D_.append((a == B9, c, A9, r9, a, B9, d9))
            except Exception as e9:
                _fail('inference.distill:fm_cost'); print(f"  [DISTILLATION, GATE COST] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        return A_, Aa, nm_list, sub_list, B_, Ba, K_, Ka, kq_list, D_
    if int(os.environ.get('PLATYPUS_GREEDY_BATCH', '1')):                     # kra75 BATCHED: the same questions (the random draws do not depend on the answers),
        st9 = rs.get_state(); COL['on'] = True                                #   collected first, then the greedy answers and confidences computed in batches
        try: build()
        except Exception: _fail('inference.distill:false_probe_collect')
        COL['on'] = False; rs.set_state(st9)
        try:
            by9 = collections.defaultdict(list)
            for pb9, sl9, pc9 in dict.fromkeys(COL['q']): by9[sl9].append(pc9)
            for sl9, pcs9 in by9.items():
                pcs9 = list(dict.fromkeys(pcs9))
                for k9 in range(0, len(pcs9), 64):
                    ch9 = pcs9[k9:k9 + 64]; X9, _ = _ws_batch(model, [x + b'x' for x in ch9])
                    with torch.no_grad(): lg9 = _ws_run(model, X9, sl9).float()
                    for r9, x in enumerate(ch9): CONF[(x, sl9)] = float(F.softmax(lg9[r9, len(x) - 1], -1).max())
        except Exception: _fail('inference.distill:false_probe_conf'); CONF.clear()
    with _dwg_prefetch(model, [(pb9, sl9) for pb9, sl9, pc9 in COL['q']], 20):
        A_, Aa, nm_list, sub_list, B_, Ba, K_, Ka, kq_list, D_ = build()
    kinfo = ""
    if K_:
        kc = [c for ok_, c in K_ if ok_]; kw = [c for ok_, c in K_ if not ok_]; un = [x[1] for x in A_] + [x[2] for x in B_]
        au = float('nan')
        if kc and un:
            r_ = np.concatenate([kc, un]).argsort().argsort().astype(float) + 1; au = (r_[:len(kc)].sum() - len(kc) * (len(kc) + 1) / 2) / (len(kc) * len(un))
        kinfo = (f" || (c) KNOWN (taught) facts ({len(K_)}): answered right {np.mean([ok_ for ok_, c in K_]):.2f}, confidence when RIGHT "
                 f"{np.mean(kc) if kc else float('nan'):.2f}, when wrong {np.mean(kw) if kw else float('nan'):.2f} | CONFIDENCE TELLS KNOWN-RIGHT FROM NEVER-READ: AUC {au:.2f}"
                 f" (0.5 = no; the trunk could abstain on its own only if this is high)")
    f = lambda L, k: f"{np.mean([x[k] for x in L]):.2f}" if L else "nan"
    if int(getattr(cfg, 'inf_fm_gate', 0)):                                   # 3 Dec kra70 FAMILIARITY GATE (the system's answer rule; the trunk is unchanged): answer
        try:                                                                  #   only if the fast store has READ the subject (its byte name in the store's window counts,
            _fm_gate_report(cfg, S_, bysub, A_, B_, K_, nm_list, sub_list, kq_list, vis, D_)   # names learned from bytes) AND the
            if int(getattr(cfg, 'inf_fm_evid', 0)):
                eqm9 = {}                                                     # kra74: the relational module's merged phrasings (as the multi-phrasing readout)
                for a9, b9 in (model.__dict__.get('_rm_merged') or ()):
                    a9, b9 = str(a9).strip(), str(b9).strip(); eqm9.setdefault(a9, {a9}).add(b9); eqm9.setdefault(b9, {b9}).add(a9)
                for _ in range(3):
                    for r9 in list(eqm9): eqm9[r9] = eqm9[r9].union(*[eqm9.get(x, set()) for x in eqm9[r9]])
                _fm_evid_report(cfg, S_, bysub, A_, B_, K_, nm_list, sub_list, kq_list, vis, D_, Ba, eqm9)
                if int(getattr(cfg, 'inf_fm_consol', 0)): _fm_consol_report(model, cfg, S_, bysub, D_, eqm9, vis, ask)
        except Exception as e9:                                               #   name memory holds a fact of that relation for it; else 'unknown'
            _fail('inference.distill:fm_gate'); print(f"  [DISTILLATION, FAMILIARITY GATE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
    print(f"  [DISTILLATION, FALSE MEMORY PROBE | visit {vis + 1}] questions about facts NEVER read, from the trunk: (a) FRESH name, known relation ({len(A_)}): answer is a "
          f"STORED name {f(A_, 0)}, confidence {f(A_, 1)} || (b) KNOWN subject, a relation it has no fact for ({len(B_)}): answer is a STORED name {f(B_, 0)}, "
          f"its object for ANOTHER relation {f(B_, 1)}, confidence {f(B_, 2)}" + kinfo, flush=True)
    if K_ and (A_ or B_):                                                     # 12 Nov ABSTENTION (readout): could the trunk refuse by itself? It ABSTAINS when
        try:                                                                  #   it answers the refusal word, or when its confidence is below a threshold t.
            kr = [(ok_, c, ref(a)) for (ok_, c), a in zip(K_, Ka)]            #   t is set to keep a share of the known facts it answers RIGHT; reported: what
            un = [(st, c, ref(a)) for (st, c), a in zip(A_, Aa)] + [(x[0], x[2], ref(a)) for x, a in zip(B_, Ba)]   # share of never-read questions still get
            kc = np.array([c for ok_, c, rf in kr if ok_ and not rf])          #   a stored name (false memories let through), and the known facts' accuracy
            parts = []                                                         #   among those answered (selective accuracy)
            for keep in (0.9, 0.75, 0.5):
                if not len(kc): break
                t = float(np.quantile(kc, 1 - keep))
                ans_k = [(ok_, c) for ok_, c, rf in kr if not rf and c >= t]; leak = np.mean([bool(st) and not rf and c >= t for st, c, rf in un])
                parts.append(f"keep {keep:.0%} of known-right (t {t:.2f}): known answered {len(ans_k) / len(kr):.2f}, accuracy when answered "
                             f"{np.mean([ok_ for ok_, c in ans_k]) if ans_k else float('nan'):.2f}, NEVER-READ still given a stored name {leak:.2f}")
            print(f"  [DISTILLATION, ABSTENTION | visit {vis + 1}] from the trunk, known facts ({len(kr)}) vs never-read questions ({len(un)}; (a) + (b) above): "
                  f"EXPLICIT REFUSAL ('{_DT_REFUSE}') on known facts {np.mean([rf for ok_, c, rf in kr]):.2f}, on (a) fresh names "
                  f"{np.mean([ref(a) for a in Aa]) if Aa else float('nan'):.2f}, on (b) missing relations {np.mean([ref(a) for a in Ba]) if Ba else float('nan'):.2f} | "
                  f"WITHOUT ABSTENTION: never-read given a stored name {np.mean([bool(st) and not rf for st, c, rf in un]):.2f}, known right "
                  f"{np.mean([ok_ for ok_, c, rf in kr]):.2f} || CONFIDENCE THRESHOLD: " + " | ".join(parts), flush=True)
        except Exception as e9:
            _fail('inference.distill:abstain'); print(f"  [DISTILLATION, ABSTENTION] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        try:                                                                  # 12 Nov GATED ANSWERS (readout of a decision rule; no training change): the trunk
            gq = float(getattr(cfg, 'inf_distill_gate_q', 0.75))              #   answers only when its first-byte confidence >= t, else it abstains (defers to
            kr2 = [(ok_, c, ref(a)) for (ok_, c), a in zip(K_, Ka)]          #   the store). t is CALIBRATED at the previous sleep (the threshold that kept a
            un2 = [(st, c, ref(a)) for (st, c), a in zip(A_, Aa)] + [(x[0], x[2], ref(a)) for x, a in zip(B_, Ba)]   # share gq of the known facts it answered
            kc2 = np.array([c for ok_, c, rf in kr2 if ok_ and not rf])       #   right) and APPLIED to this sleep's new questions: out of sample
            tp = model.__dict__.get('_gate_t'); tn = float(np.quantile(kc2, 1 - gq)) if len(kc2) >= 4 else tp
            gpl = int(getattr(cfg, 'inf_distill_gate_pool', 0))                # 21 Nov kra24 POOLED CALIBRATION: keep-gq over the known-right confidences of the last
            if gpl > 0 and len(kc2):                                           #   gpl sleeps together (one sleep has about 40 right answers: t swung 0.85 -> 1.00)
                pool9 = model.__dict__.setdefault('_gate_pool', []); pool9.append(kc2.copy()); del pool9[:-gpl]
                cc9 = np.concatenate(pool9); tn = float(np.quantile(cc9, 1 - gq)) if len(cc9) >= 4 else tp
            glk = float(getattr(cfg, 'inf_distill_gate_leak', 0.0))           # 21 Nov kra22 (decision rule): calibrate t on the NEVER-READ questions instead - the
            if glk > 0 and un2:                                                #   lowest t at which at most glk of them still get a stored name (kra21: the 75% rule
                ts_ = sorted({c for st, c, rf in un2} | {1.01})                #   swung 0.59 -> 0.36 -> 0.61 right overall and let 0.11 of never-read through at t 0.85)
                ok_t = [t_ for t_ in ts_ if np.mean([bool(st) and not rf and c >= t_ for st, c, rf in un2]) <= glk]
                tn = float(min(ok_t)) if ok_t else tp
                if tn is not None: tn = max(tn, float(np.quantile(kc2, 0.1)) if len(kc2) >= 4 else 0.9)   # floor: never below the keep-90%-of-right threshold (local kra22: with few
                                                                               #   stored names every t passes, min t was 0.10, and 0.33 of the next sleep's never-read got a name)
            gmn = float(getattr(cfg, 'inf_distill_gate_min', 0.0))           # 22 Nov START-UP FLOOR: the first calibration (visit 1, facts barely learned) gave t 0.12-0.13
            if gmn > 0 and tn is not None: tn = max(tn, gmn)                   #   and let 0.40-0.51 of never-read questions through at visit 2 (kra29, kra33); later t 0.84-0.92
            if tp is not None and kr2 and un2:
                ak = [(ok_, c) for ok_, c, rf in kr2 if not rf and c >= tp]; ru = [bool(st) for st, c, rf in un2 if not rf and c >= tp]
                gl_ = float(getattr(cfg, 'inf_distill_gate_leak', 0.0)); lab_ = (f"at most {gl_:.0%} of never-read questions answered, never below keep-90% of right" if gl_ > 0 else f"keep {gq:.0%} of its right answers")
                print(f"  [DISTILLATION, GATED ANSWERS | visit {vis + 1}] rule: the trunk answers only when its confidence >= t = {tp:.2f} (calibrated at the previous sleep to {lab_}),"
                      f" else abstains; on THIS sleep's new questions: KNOWN facts ({len(kr2)}): answered {len(ak) / len(kr2):.2f}, right when answered "
                      f"{np.mean([ok_ for ok_, c in ak]) if ak else float('nan'):.2f}, right overall {sum(ok_ for ok_, c in ak) / len(kr2):.2f} (ungated {np.mean([ok_ for ok_, c, rf in kr2]):.2f}) | "
                      f"NEVER READ ({len(un2)}): given a stored name {sum(ru) / len(un2):.2f} (ungated {np.mean([bool(st) and not rf for st, c, rf in un2]):.2f}), abstained "
                      f"{1 - len(ru) / len(un2):.2f} | next t {tn if tn is not None else float('nan'):.2f}", flush=True)
            te = model.__dict__.get('_gate_te')                                 # 13 Nov SMOOTHED: the threshold averaged across sleeps (half last smoothed,
            if te is not None and kr2 and un2:                                  #   half this sleep's calibration) - the raw one swung 0.14 -> 0.53
                ak = [(ok_, c) for ok_, c, rf in kr2 if not rf and c >= te]; ru = [bool(st) for st, c, rf in un2 if not rf and c >= te]
                print(f"  [DISTILLATION, GATED ANSWERS SMOOTHED | visit {vis + 1}] t = {te:.2f} (averaged across sleeps): KNOWN answered {len(ak) / len(kr2):.2f}, right when answered "
                      f"{np.mean([ok_ for ok_, c in ak]) if ak else float('nan'):.2f}, right overall {sum(ok_ for ok_, c in ak) / len(kr2):.2f} | NEVER READ given a stored name "
                      f"{sum(ru) / len(un2):.2f}", flush=True)
            if tn is not None: model.__dict__['_gate_t'] = tn; model.__dict__['_gate_te'] = tn if te is None else 0.5 * te + 0.5 * tn
        except Exception as e9:
            _fail('inference.distill:gate'); print(f"  [DISTILLATION, GATED ANSWERS] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        try:                                                                  # 21 Nov kra22: a SECOND RULE beside the first (inf_distill_gate_q2) - kra21 kept 75% and
            gq2 = float(getattr(cfg, 'inf_distill_gate_q2', 0.0))              #   answered 0.44 (in sample, keeping 90% answered 0.13-0.19 more at 0.95-1.00 accuracy);
            if gq2 > 0:                                                       #   kra22 raises the main rule to 0.9 and prints the old 0.75 here for continuity
                kr3 = [(ok_, c, ref(a)) for (ok_, c), a in zip(K_, Ka)]
                un3 = [(st, c, ref(a)) for (st, c), a in zip(A_, Aa)] + [(x[0], x[2], ref(a)) for x, a in zip(B_, Ba)]
                kc3 = np.array([c for ok_, c, rf in kr3 if ok_ and not rf])
                tp3 = model.__dict__.get('_gate_t2'); tn3 = float(np.quantile(kc3, 1 - gq2)) if len(kc3) >= 4 else tp3
                if tp3 is not None and kr3 and un3:
                    ak = [(ok_, c) for ok_, c, rf in kr3 if not rf and c >= tp3]; ru = [bool(st) for st, c, rf in un3 if not rf and c >= tp3]
                    print(f"  [DISTILLATION, GATED ANSWERS, SECOND RULE | visit {vis + 1}] keep {gq2:.0%} of right answers, t = {tp3:.2f} (previous sleep): KNOWN ({len(kr3)}) answered "
                          f"{len(ak) / len(kr3):.2f}, right when answered {np.mean([ok_ for ok_, c in ak]) if ak else float('nan'):.2f}, right overall {sum(ok_ for ok_, c in ak) / len(kr3):.2f} | "
                          f"NEVER READ ({len(un3)}) given a stored name {sum(ru) / len(un3):.2f}", flush=True)
                if tn3 is not None: model.__dict__['_gate_t2'] = tn3
        except Exception as e9:
            print(f"  [DISTILLATION, GATED ANSWERS, SECOND RULE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)


def _fm_familiar(S_, name):
    """the fast store has read this name: its bytes are a key of the store's window counts (names found by the reader; byte names
    with inf_units_mode='bytes', so no word or capital-letter rule)"""
    df = (S_ or {}).get('df') or {}
    try:
        from platypus.inference.bytenames import _BY
        seen = _BY.get('seen') or set()
    except Exception: seen = set()
    b = name.encode('latin-1', 'replace')
    return df.get(b, 0) > 0 or df.get(name, 0) > 0 or b in seen


def _fm_gate_report(cfg, S_, bysub, A_, B_, K_, nm_list, sub_list, kq_list, vis, D_=None):
    """3 Dec kra70 FAMILIARITY GATE: the system answers a question about (A, r) only if A is FAMILIAR (read by the fast store) and the
    name memory has a fact of relation r for A; otherwise it answers 'unknown'. Reported on the false-memory probe's three groups: never-read
    questions still given a stored name, and the known facts' answer rate."""
    fam = lambda A: _fm_familiar(S_, A); rel = lambda A, r: r in bysub.get(A, {})
    ga = [fam(A) and rel(A, r) for A, r in nm_list]; gb = [fam(A) and rel(A, r) for A, r in sub_list]; gk = [fam(A) and rel(A, r) for A, r in kq_list]
    fa = np.mean([fam(A) for A, r in nm_list]) if nm_list else float('nan'); fb = np.mean([fam(A) for A, r in sub_list]) if sub_list else float('nan')
    fk = np.mean([fam(A) for A, r in kq_list]) if kq_list else float('nan')
    leak = lambda L, G, k: float(np.mean([bool(x[0]) and g for x, g in zip(L, G)])) if L else float('nan')
    kan = float(np.mean(gk)) if gk else float('nan'); kri = float(np.mean([bool(x[0]) and g for x, g in zip(K_, gk)])) if K_ else float('nan')
    print(f"  [DISTILLATION, FAMILIARITY GATE | visit {vis + 1}] rule: answer (A, r) only if the fast store has READ A and the name memory holds a fact of "
          f"relation r for A, else 'unknown' | FAMILIAR: (a) fresh names {fa:.2f}, (b) known subjects {fb:.2f}, (c) known facts {fk:.2f} || NEVER READ still given a "
          f"stored name: (a) {leak(A_, ga, 0):.2f} (ungated {np.mean([x[0] for x in A_]) if A_ else float('nan'):.2f}), (b) {leak(B_, gb, 0):.2f} (ungated "
          f"{np.mean([x[0] for x in B_]) if B_ else float('nan'):.2f}) || KNOWN facts: answered {kan:.2f}, right overall {kri:.2f} (ungated "
          f"{np.mean([x[0] for x in K_]) if K_ else float('nan'):.2f}) | note: the known facts are drawn from the name memory, so the relation check passes them "
          f"by construction" + (" (made-up names the store has read are skipped)" if int(getattr(cfg, 'inf_fm_fresh_unread', 0)) else ""), flush=True)
    if D_:                                                                    # 3 Dec kra71 GATE COST on planted facts read but not recorded
        gd = [fam(x[2]) and rel(x[2], x[3]) for x in D_]; rr = [x[0] for x in D_]
        lost = sum(1 for ok_, g in zip(rr, gd) if ok_ and not g)
        print(f"  [DISTILLATION, GATE COST | visit {vis + 1}] planted facts in a domain already read whose (A, r) the name memory does NOT hold ({len(D_)}): "
              f"subject read by the store {np.mean([fam(x[2]) for x in D_]):.2f} | the trunk answers RIGHT {np.mean(rr):.2f} ungated, "
              f"{np.mean([ok_ and g for ok_, g in zip(rr, gd)]):.2f} gated | RIGHT ANSWERS THE GATE BLOCKS {lost} of {sum(rr)} "
              f"({lost / max(1, sum(rr)):.2f}) | answered at all with the gate {np.mean(gd):.2f}", flush=True)


def _fm_evidence_fn(S_, eqm=None):
    """4 Dec kra73: the fast store's EVIDENCE for (A, r): the object of the most recent live stored sentence that reads 'A r <object>'
    (up to the next '.', ',' or ';'), or None. The store's own text, as read; no name memory, no confidence. kra74: with eqm (relation ->
    the phrasings the relational module merged with it), a sentence 'A r2 <object>' with r2 merged with r counts too (the most recent of all)."""
    it = (S_ or {}).get('it') or []
    blob = b'\x00'.join(bytes(x['s']) for x in it if isinstance(x, dict) and not x.get('gone') and isinstance(x.get('s'), (bytes, bytearray)))
    def ev(A, r):
        best = -1; obj = None
        for r2 in [r] + sorted(x for x in (eqm or {}).get(str(r).strip(), ()) if x != str(r).strip()):
            k = f"{A} {r2} ".encode('latin-1', 'replace'); i = blob.rfind(k)
            if i < 0 or i <= best: continue
            j = i + len(k); e = j
            while e < len(blob) and blob[e:e + 1] not in (b'.', b',', b';', b'\x00', b'\n'): e += 1
            o = blob[j:e].decode('latin-1', 'replace').strip()
            if o: best = i; obj = o
        return obj
    return ev


def _fm_evid_report(cfg, S_, bysub, A_, B_, K_, nm_list, sub_list, kq_list, vis, D_=None, Ba=None, eqm=None):
    """4 Dec kra73 EVIDENCE GATE (answer rule, readout; the trunk is unchanged): answer (A, r) only if the fast store has READ A and EITHER
    the name memory holds a fact of relation r for A OR the store holds a live sentence 'A r ...' (read but not recorded by the name
    reader); else 'unknown'. kra71 GPU visit 3: the name-memory-only gate blocked 4 of 4 right trunk answers on facts read but not
    recorded, and a confidence pass let 3-7% of never-read questions through; this check uses what was read, not confidence."""
    para = int(getattr(cfg, 'inf_fm_evid_para', 0)) and bool(eqm); ev0 = _fm_evidence_fn(S_)
    ev = _fm_evidence_fn(S_, eqm if para else None); fam = lambda A: _fm_familiar(S_, A); rel = lambda A, r: r in bysub.get(A, {})
    gate = lambda A, r: fam(A) and (rel(A, r) or ev(A, r) is not None)
    mean = lambda L: float(np.mean(L)) if L else float('nan')
    ga = [gate(A, r) for A, r in nm_list]
    la = mean([bool(x[0]) and g for x, g in zip(A_, ga)])
    eb = [ev(A, r) for A, r in sub_list]; gb = [gate(A, r) for A, r in sub_list]
    bn_ = [(x, g) for x, e, g in zip(B_, eb, gb) if e is None]; be_ = [(x, e, g, a) for x, e, g, a in zip(B_, eb, gb, Ba or [None] * len(B_)) if e is not None]
    lb = mean([bool(x[0]) and g for x, g in bn_])
    same = lambda u, v: bool(u) and bool(v) and (u == v or u.startswith(v + ' ') or v.startswith(u + ' ') or u.startswith(v + '.') or v.startswith(u + '.'))
    agree = mean([a is not None and same(a.strip(), e) for x, e, g, a in be_])
    gk = [gate(A, r) for A, r in kq_list]; kri = mean([bool(x[0]) and g for x, g in zip(K_, gk)])
    msg = (f"  [DISTILLATION, EVIDENCE GATE | visit {vis + 1}] rule: answer (A, r) only if the store has READ A and (the name memory holds r for A OR the store "
           f"holds a live sentence 'A r ...'), else 'unknown' || NEVER READ still given a stored name: (a) fresh names {la:.2f} (ungated "
           f"{mean([x[0] for x in A_]):.2f}) | (b) known subject, relation not in the name memory ({len(sub_list)}): NO sentence 'A r' in the store "
           f"{len(bn_)}, given a stored name {lb:.2f} (ungated {mean([x[0] for x in [b for b, g in bn_]]):.2f}) | a sentence 'A r' IS in the store {len(be_)} "
           f"(read, not recorded): answered {mean([g for x, e, g, a in be_]):.2f}, the trunk's answer = the read object {agree:.2f} || KNOWN facts: answered "
           f"{mean(gk):.2f}, right overall {kri:.2f}")
    if D_:
        rr = [x[0] for x in D_]; g0 = [fam(x[2]) and rel(x[2], x[3]) for x in D_]; g1 = [gate(x[2], x[3]) for x in D_]
        evd = [ev(x[2], x[3]) for x in D_]
        rec = sum(1 for ok_, a0, a1 in zip(rr, g0, g1) if ok_ and a1 and not a0); blk = sum(1 for ok_, a0 in zip(rr, g0) if ok_ and not a0)
        wrong = sum(1 for ok_, a0, a1 in zip(rr, g0, g1) if (not ok_) and a1 and not a0)
        fromread = mean([e is not None and len(x) > 5 and same(e, x[5]) for x, e in zip(D_, evd)])
        if para: msg += (f" || MERGED PHRASINGS (kra74): exact wording alone finds a sentence for {mean([ev0(x[2], x[3]) is not None for x in D_]):.2f} of the gate-cost "
                         f"facts, with merged phrasings {mean([e is not None for e in evd]):.2f}; (b) never-read relations given a sentence through a merged phrasing "
                         f"{sum(1 for (A, r), e in zip(sub_list, eb) if e is not None and ev0(A, r) is None)}")
        if int(getattr(cfg, 'inf_fm_answer_read', 0)):
            sr = [(e is not None and same(e, x[5])) if e is not None else False for x, e in zip(D_, evd)]
            sw = [(e is not None and not same(e, x[5])) for x, e in zip(D_, evd)]
            msg += (f" || SYSTEM ANSWER (kra74: the read sentence's object where one exists, else the gate as before) on these facts: right {mean(sr):.2f}, "
                    f"WRONG {mean(sw):.2f} (a read sentence whose object is not the planted answer: stale or misread), unknown {1 - mean(sr) - mean(sw):.2f} "
                    f"| the trunk under the old gate: right 0.00, under the evidence gate: right {mean([ok_ and a1 for ok_, a1 in zip(rr, g1)]):.2f}, "
                    f"wrong {mean([(not ok_) and a1 for ok_, a1 in zip(rr, g1)]):.2f}")
        msg += (f" || GATE COST ({len(D_)} planted facts read, not recorded): a sentence 'A r' in the store {mean([e is not None for e in evd]):.2f} | right "
                f"trunk answers the name-memory gate blocks {blk}, the evidence gate lets through {rec} | WRONG trunk answers it lets through {wrong} (errors on read "
                f"facts, not false memories) | answered FROM THE READ SENTENCE instead of the trunk: right {fromread:.2f}")
    print(msg, flush=True)


def _fm_teach_ctl(A, r, B):
    """kra76: the never-taught control fifth of the read-answer ledger (fixed by hash)"""
    import zlib
    return zlib.crc32(repr(('readans', A, r, B)).encode()) % 5 == 0


def _fm_consol_report(model, cfg, S_, bysub, D_, eqm, vis, ask):
    """5 Dec kra75 CONSOLIDATION OF READ ANSWERS (readout; nothing changes): planted facts the system answered RIGHT from the read sentence
    (kra74 SYSTEM ANSWER: read, never recorded by the name reader) are kept in a ledger; at every later visit each is asked again: does the
    TRUNK alone now answer it (consolidated into the weights), is it still answered from a live read sentence (held by the store), now
    recorded by the name memory, or answered by nothing ('unknown': the sentence evicted and the trunk never learned it)? By age in visits."""
    L = model.__dict__.setdefault('_fm_cons', {}); para = int(getattr(cfg, 'inf_fm_evid_para', 0)) and bool(eqm)
    ev = _fm_evidence_fn(S_, eqm if para else None); mean = lambda X: float(np.mean(X)) if X else float('nan')
    same = lambda u, v: bool(u) and bool(v) and (u == v or u.startswith(v + ' ') or v.startswith(u + ' ') or u.startswith(v + '.') or v.startswith(u + '.'))
    old = sorted(k for k, v in L.items() if v < vis)[:int(getattr(cfg, 'inf_fm_consol_n', 64))]
    rows = []; lgate = int(getattr(cfg, 'inf_fm_ledger_gate', 0)); lconf = float(getattr(cfg, 'inf_fm_ledger_conf', 0.0)); sim = []
    if old:
        with _dwg_prefetch(model, [(f"It is on record that {A} {r} ".encode('latin-1', 'replace'), int(d)) for A, r, B, d in old], 20):
            for A, r, B, d in old:
                a, _c = ask(A, r, d); e = ev(A, r); rec = bysub.get(A, {}).get(r)
                sysr = (rec == B) if rec is not None else (e is not None and same(e, B))
                ok9 = bool(a) and not a.lower().startswith(_DT_REFUSE) and float(_c) >= lconf          # kra81: and the trunk is confident enough
                lg9 = (rec is None and e is None and lgate and not _fm_teach_ctl(A, r, B) and ok9)   # kra78 LEDGER GATE: a TAUGHT
                sim.append(dict(ctl=_fm_teach_ctl(A, r, B), a=a, B=B, c=float(_c)))
                rows.append(dict(pool=((A, r, B, d) in (model.__dict__.get('_fm_cons_pool') or ())), age=vis - L[(A, r, B, d)], ctl=_fm_teach_ctl(A, r, B), trunk=(a == B), store=(e is not None and same(e, B)), rec=(rec is not None),   #   ledger fact
                                 sys=sysr, unk=(rec is None and e is None), wrong=(not sysr and (rec is not None or e is not None)),   #   whose sentence is gone and the
                                 sys2=(sysr or (lg9 and a == B)), wrong2=((not sysr and (rec is not None or e is not None)) or (lg9 and a != B)),   #   name memory never recorded:
                                 unk2=(rec is None and e is None and not lg9)))                #   the TRUNK answers (it was verified from a read sentence and taught)
    new = 0
    for x in D_ or ():
        if len(x) > 6:
            e = ev(x[2], x[3])
            if e is not None and same(e, x[5]) and (x[2], x[3], x[5], x[6]) not in L: L[(x[2], x[3], x[5], x[6])] = vis; new += 1
    pool = int(getattr(cfg, 'inf_fm_consol_pool', 0)); pnew = 0; pseen = 0
    if pool > 0:                                                              # 9 Dec kra93 BIGGER CONSOLIDATION TEST: more planted facts read-not-recorded
        cand = model.__dict__.get('_fm_cand') or []                           #   enter the ledger (same criterion: the store holds their sentence with the
        rs9 = np.random.RandomState(int(cfg.seed) + 9393 + vis)              #   right object); own random stream, the other readouts' draws are unchanged
        for i9 in rs9.permutation(len(cand)):
            if pnew >= pool: break
            A9, r9, B9, d9 = cand[int(i9)]
            if (A9, r9, B9, d9) in L: continue
            pseen += 1; e = ev(A9, r9)
            if e is not None and same(e, B9): L[(A9, r9, B9, d9)] = vis; pnew += 1; model.__dict__.setdefault('_fm_cons_pool', set()).add((A9, r9, B9, d9))
    ctl = mean([bool(x[0]) for x in D_ or ()])
    f = lambda R, k: f"{mean([x[k] for x in R]):.2f}"
    msg = (f"  [CONSOLIDATION OF READ ANSWERS | visit {vis + 1}] ledger {len(L)} facts first answered RIGHT from a read sentence ({new} new this visit"
           + (f"; +{pnew} from the bigger pool, {pseen} of {len(model.__dict__.get('_fm_cand') or [])} read-not-recorded checked" if pool > 0 else "") + ") || "
           f"asked again from EARLIER visits ({len(rows)}): TRUNK ALONE right {f(rows, 'trunk')} | still answered from a live read sentence {f(rows, 'store')} | "
           f"now recorded by the name memory {f(rows, 'rec')} | SYSTEM right {f(rows, 'sys')}, wrong {f(rows, 'wrong')}, UNKNOWN (sentence gone, never recorded) "
           f"{f(rows, 'unk')} || control: the trunk on this visit's read-not-recorded facts right {ctl:.2f}")
    if lgate:                                                                 # kra78: the system answer with the ledger gate
        msg += f" || WITH THE LEDGER GATE (a taught fact whose sentence is gone: the trunk answers): SYSTEM right {f(rows, 'sys2')}, wrong {f(rows, 'wrong2')}, unknown {f(rows, 'unk2')}"
    if int(getattr(cfg, 'inf_fm_teach_read', 0)):                             # kra76: taught against the never-taught control fifth
        T9 = [x for x in rows if not x['ctl']]; C9 = [x for x in rows if x['ctl']]
        msg += f" || TAUGHT ({len(T9)}): trunk alone {f(T9, 'trunk')} | CONTROL, never taught ({len(C9)}): trunk alone {f(C9, 'trunk')}"
        if pool > 0:                                                          # kra93: the binomial standard error, so a change can be read against it
            se9 = lambda R: (lambda p_: f"{(p_ * (1 - p_) / len(R)) ** 0.5:.3f}")(mean([x['trunk'] for x in R])) if R else "nan"
            msg += f" (standard error: taught {se9(T9)}, control {se9(C9)}; trunk alone all {f(rows, 'trunk')} +- {se9(rows)})"
            P9 = [x for x in T9 if not x['pool']]; Q9 = [x for x in T9 if x['pool']]
            msg += f" | TAUGHT by origin: the 64-fact probe ({len(P9)}) trunk alone {f(P9, 'trunk')} | the bigger pool ({len(Q9)}) {f(Q9, 'trunk')}"
    for ag in sorted(set(x['age'] for x in rows)):
        R = [x for x in rows if x['age'] == ag]
        msg += f" | {ag} visit{'s' if ag > 1 else ''} later ({len(R)}): trunk {f(R, 'trunk')}, store {f(R, 'store')}, recorded {f(R, 'rec')}, unknown {f(R, 'unk')}"
    print(msg, flush=True)
    if sim and int(getattr(cfg, 'inf_fm_evict_sim', 0)):                       # kra81 SIMULATED EVICTION (readout): the store never evicted a ledger
        def ev9(R, t):                                                        #   sentence in five visits (kra78-kra80), so the ledger gate was never
            n = max(1, len(R)); ans = [x for x in R if x['a'] and not x['a'].lower().startswith(_DT_REFUSE) and x['c'] >= t]   #   tested: every ledger fact is
            rt = sum(x['a'] == x['B'] for x in ans) / n; wr = sum(x['a'] != x['B'] for x in ans) / n; return f"right {rt:.2f}, WRONG {wr:.2f}, unknown {1 - rt - wr:.2f}"
        T9 = [x for x in sim if not x['ctl']]; C9 = [x for x in sim if x['ctl']]  #   asked as if its sentence were gone and never recorded
        print(f"  [LEDGER GATE, SIMULATED EVICTION | visit {vis + 1}] (readout) every ledger fact as if its read sentence were evicted and never recorded; "
              f"the gate lets the trunk answer a TAUGHT fact when its confidence (first answer byte) >= t || TAUGHT ({len(T9)}): t 0 {ev9(T9, 0.0)} | t 0.3 {ev9(T9, 0.3)} | "
              f"t 0.5 {ev9(T9, 0.5)} | t 0.7 {ev9(T9, 0.7)} || NEVER TAUGHT ({len(C9)}; the gate refuses them - shown ungated): t 0 {ev9(C9, 0.0)} | t 0.5 {ev9(C9, 0.5)} "
              f"|| the gate in use: t {lconf:.2f}", flush=True)


_RD_SUBJ = {}                                                                   # kra126: row key -> subject bytes (reading curriculum distractor)


def _dw_copy_probe(model, cfg, S_slot, ents, vis):
    """3 Dec kra70 READOUT: IN-CONTEXT COPYING from the trunk (store and memory off), held-out synthetic text: (1) a random lower-case
    string written twice in one window - bits a byte on its second copy against its first (copying lowers the second); (2) a made-up fact
    stated earlier in the window, then asked - bits of the answer against the same question after a different made-up fact (control)."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.jepa import cfg_seq_
    L0 = int(cfg_seq_(model)); rs = np.random.RandomState(int(cfg.seed) + 777 + vis); n = int(getattr(cfg, 'inf_copy_probe_n', 48))
    sl = int(S_slot(ents[0]['d'])) if ents else 0
    Ls = max(6, min(32, (L0 - 6) // 2)); seqs = []
    for _ in range(n):
        st = bytes(rs.randint(97, 123, Ls).astype(np.uint8)); seqs.append(st + b' | ' + st + b'.')
    X, _ = _ws_batch(model, seqs)
    with torch.no_grad(): lp = F.log_softmax(_ws_run(model, X, sl), -1)
    nb = lambda r, t: -float(lp[r, t - 1, int(X[r, t])]) / math.log(2)        # bits of byte t (predicted at position t - 1)
    c1 = np.mean([nb(r, t) for r in range(n) for t in range(1, Ls)]); c2 = np.mean([nb(r, t) for r in range(n) for t in range(Ls + 4, 2 * Ls + 3)])
    syl = ['zor', 'vak', 'mel', 'brin', 'tas', 'quo', 'fen', 'dril', 'kas', 'lum', 'ost', 'yer']
    mk = lambda: ''.join(rs.choice(syl, 2)).capitalize()
    rows = []; ctl = []
    for _ in range(n):
        A, C, A2, C2 = mk(), mk(), mk(), mk()
        q = f"{A} lives near ".encode(); fact = f"{A} lives near {C}. ".encode(); other = f"{A2} lives near {C2}. ".encode(); ans = C.encode()
        rows.append((fact + q, ans)); ctl.append((other + q, ans))
    def ansbits(pairs):
        X2, _ = _ws_batch(model, [p + a for p, a in pairs])
        with torch.no_grad(): lp2 = F.log_softmax(_ws_run(model, X2, sl), -1)
        out = []
        for r, (p, a) in enumerate(pairs):
            if len(p) + len(a) > L0: continue
            p0 = len(p); out.append(np.mean([-float(lp2[r, p0 + j - 1, a[j]]) / math.log(2) for j in range(len(a))]))
        return float(np.mean(out)) if out else float('nan')
    fb, cb = ansbits(rows), ansbits(ctl)
    print(f"  [IN-CONTEXT COPYING | visit {vis + 1}] from the trunk, store and memory off: RANDOM STRING ({Ls} letters, {n} windows) first copy {c1:.3f} -> "
          f"SECOND COPY {c2:.3f} bits a byte (copying lowers the second) | FACT IN THE WINDOW: answer {fb:.3f} bits a byte vs after another fact (control) {cb:.3f}", flush=True)


def _copy_seqs(rs, bs, L0, pool=None, mix=0.0):
    """kra129/131/133: bs windows 'S | S.' with S of 6-48 bytes - random letters (inf_copy_src 'random'), or a span cut from REAL TEXT (pool: byte
    strings of the training shard; kra133 inf_copy_src 'text': the same skill on in-distribution bytes, so the trunk's letter statistics are not
    pulled towards uniform). Returns (seqs, Ls)."""
    Ls = int(rs.randint(6, max(7, min(48, (L0 - 6) // 2)) + 1)); seqs = []
    pool = [b for b in (pool or []) if len(b) > Ls]
    for _ in range(bs):
        if pool and not (mix > 0 and rs.rand() < mix):                    # kra135 inf_copy_src 'mix': a share of rows stays random letters
            b = pool[rs.randint(len(pool))]; s0 = int(rs.randint(0, len(b) - Ls + 1)); st = bytes(b[s0:s0 + Ls])
        else:
            st = bytes(_COPY_ALPHA[rs.randint(0, len(_COPY_ALPHA), Ls)])
        seqs.append(st + b' | ' + st + b'.')
    return seqs, Ls


_COPY_ALPHA = np.frombuffer(b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ   ', dtype=np.uint8)
_SLOT_SYL = [b'zor', b'vak', b'mel', b'brin', b'tas', b'quo', b'fen', b'dril', b'kas', b'lum', b'ost', b'yer', b'pim', b'rux', b'sel', b'tov']
_SLOT_WORD = __import__('re').compile(rb'[A-Za-z]{3,}')


def _fresh_name(rs, n):
    """16 Dec kra145b: a slot name of n RANDOM letters (capitalised). Was built from a 16-syllable inventory, which (a) the trunk can learn, so a
    name cost about 1.3-1.5 bits a byte with no copying at all and the warm-up's stop (below 1.0) passed after 200-350 steps with no copier
    formed (random-string copy still 9.0 bits at visit 1), and (b) shared its syllables with the readouts' fresh names (IN-CONTEXT COPYING,
    the swap rows), so training on it made those readouts' controls cheaper. Random letters cost about 4.7 bits a byte unless copied."""
    s = bytes(rs.randint(97, 123, max(1, n)).astype(np.uint8))
    return s[:1].upper() + s[1:]


def _slot_seqs(rs, bs, L0, pool, var=0.0):
    """16 Dec kra145 SLOT COPY (inf_copy_src 'slots'): windows 'S | S2.' with S a REAL-TEXT span whose capitalised words (or, if none, one word
    of 3+ letters) are replaced by fresh made-up names of the same length - the SLOTS (a span with no word becomes one name). S2 = S (exact
    rows: the names can only be copied) or, for a share var of rows (VARIATION rows), S with other fresh names (same frame, new fillers).
    Returns (seqs, Ls, M slot mask (bs, Ls), V variation flags (bs,))."""
    Ls = int(rs.randint(12, max(13, min(48, (L0 - 6) // 2)) + 1))
    pool = [b for b in (pool or []) if len(b) > Ls]
    seqs = []; M = np.zeros((bs, Ls), np.float32); V = np.zeros(bs, bool)
    for i in range(bs):
        st = None; pick = []
        if pool:
            b = pool[rs.randint(len(pool))]; s0 = int(rs.randint(0, len(b) - Ls + 1)); st = bytearray(b[s0:s0 + Ls])
            ws = list(_SLOT_WORD.finditer(bytes(st)))
            pick = [m for m in ws if 65 <= st[m.start()] <= 90] or ([ws[rs.randint(len(ws))]] if ws else [])
            if not pick: st = None
        if st is None:
            st = bytearray(_fresh_name(rs, Ls)); st2 = bytearray(st); M[i, :] = 1
        else:
            st2 = bytearray(st)
            for m in pick:
                a, e = m.start(), m.end(); nm = _fresh_name(rs, e - a); st[a:e] = nm; st2[a:e] = nm; M[i, a:e] = 1
            if var > 0 and i > 0 and rs.rand() < var:                     # kra145b: row 0 always exact, so the copy bits are never empty
                V[i] = True
                for m in pick:
                    a, e = m.start(), m.end(); st2[a:e] = _fresh_name(rs, e - a)
        seqs.append(bytes(st) + b' | ' + bytes(st2) + b'.')
    return seqs, Ls, M, V


def _copy_obj(model, cfg, ts, seqs, Ls, M=None, V=None):
    """the copy loss of one batch. Plain rows (M None): cross-entropy on every byte of the second copy. kra145 slot rows: byte loss on the
    SLOT bytes of exact rows only (where copying is the right thing: a fresh name can only be copied), inf_copy_frame_w x the byte loss on the
    frame bytes, and (inf_copy_jepa) LeJEPA views: the mean trunk state over the first copy's frame bytes and over the second copy's (variation
    rows: other names in the same frame) pulled together, SIGReg against collapse - the frame is matched in latent space, not byte by byte.
    Returns (loss, copy bits (the measure the stop and guard use), stats, extra params needing grads)."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    X, _ = _ws_batch(model, seqs)
    jw = float(getattr(cfg, 'inf_copy_jepa', 0.0) or 0.0) if M is not None else 0.0
    if jw > 0: lg, H = _ws_hidden(model, lambda: _ws_run(model, X, int(ts), grad_=True))
    else: lg = _ws_run(model, X, int(ts), grad_=True); H = None
    tg = X[:, Ls + 3:2 * Ls + 3]; pr = lg[:, Ls + 2:2 * Ls + 2]
    ce = F.cross_entropy(pr.reshape(-1, pr.shape[-1]), tg.reshape(-1), reduction='none').view(tg.shape)
    if M is None:
        loss = ce.mean(); return loss, float(loss.detach()) / math.log(2), {}, []
    Mt = torch.as_tensor(M, device=ce.device, dtype=ce.dtype); ex = torch.as_tensor(~V, device=ce.device, dtype=ce.dtype)[:, None]
    sw = Mt * ex; fw = (1 - Mt) * float(getattr(cfg, 'inf_copy_frame_w', 0.0) or 0.0); w = sw + fw
    loss = (ce * w).sum() / w.sum().clamp(min=1e-6)
    cb = float((ce.detach() * sw).sum() / sw.sum().clamp(min=1)) / math.log(2)
    st = dict(frame=float((ce.detach() * (1 - Mt)).sum() / (1 - Mt).sum().clamp(min=1)) / math.log(2), var=float(V.mean()), slot=float(M.mean()))
    extra = []
    if jw > 0 and H is not None:
        # kra145b: VARIATION rows only - there the two views are the same frame with different names in the slots, so matching them asks the
        # frame's code to ignore the fillers (the structure). On exact rows both views are the same bytes, which only taught the second copy's
        # states to ignore the first copy in the context (the opposite of copying).
        fr = 1 - Mt; ok = (fr.sum(1) > 0) & torch.as_tensor(V, device=fr.device)
        if int(ok.sum()) >= 4:
            den = fr.sum(1, keepdim=True).clamp(min=1)
            A = (H[:, :Ls].float() * fr[..., None]).sum(1) / den; B = (H[:, Ls + 3:2 * Ls + 3].float() * fr[..., None]).sum(1) / den
            lam_ = float(getattr(cfg, 'inf_copy_jepa_sig', 0.05) or 0.05)
            if int(getattr(cfg, 'inf_copy_jepa_pred', 0) or 0) or int(getattr(cfg, 'inf_copy_jepa_queue', 0) or 0):
                jl, er, extra_ = _copy_jepa_pq(model, cfg, A[ok], B[ok], lam_)
            else:
                jl, er = _lejepa_views(model, 'copy', A[ok], B[ok], lam=lam_); extra_ = list(model.__dict__['_jobj']['copy'][0].parameters()) if jl is not None else []
            if jl is not None:
                loss = loss + jw * jl; extra = extra_; st['jepa'] = float(jl.detach()); st['er'] = er; st['pq'] = int(getattr(cfg, 'inf_copy_jepa_pred', 0) or 0)
    return loss, cb, st, extra


def _jrng(model, key, dev):
    """16 Dec RNG-NEUTRAL JEPA terms: a private generator per JEPA key (seeded from cfg.seed and the key), so the projectors' initialisation
    and SIGReg's random directions never draw from torch's GLOBAL random stream. Before this, turning a JEPA term on shifted every later
    random draw in training (dream sampling etc.), so a JEPA-on arm and its JEPA-off control ran different random trajectories and the
    JEPA's effect could not be told apart from seed noise."""
    import zlib
    G = model.__dict__.setdefault('_jrng', {})
    if key not in G:
        g = torch.Generator(device='cpu'); g.manual_seed((int(getattr(model.cfg, 'seed', 0)) * 1000003 + zlib.crc32(key.encode())) % (2 ** 63)); G[key] = g
    return G[key]


def _jinit(model, key, dev, build):
    """build() under a forked RNG seeded from the key's private generator: same initialisation every run, global stream untouched"""
    g = _jrng(model, key, dev); sd = int(torch.randint(0, 2 ** 62, (1,), generator=g))
    devs = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == 'cuda' else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(sd); return build()


def _copy_jepa_pq(model, cfg, A, B, lam):
    """16 Dec kra146 FRAME JEPA, LeWorldModel form: a projector pj (trunk state -> 64-d code) and a PREDICTOR pq (first copy's frame code ->
    second copy's), MSE with gradients through both sides (no EMA target: SIGReg prevents collapse); inf_copy_jepa_queue keeps the last Q codes
    (detached) and SIGReg tests the current codes together with them, so the Gaussian test sees hundreds of codes instead of ~16 (with ~8 pairs
    a batch the plain version sat at effective rank ~2.4). Both nets kept off the model, own AdamW stepped at the next call.
    Returns (loss, effective rank over the queue, params needing grads)."""
    from platypus.inference.jepa import _sigreg_le
    if A.shape[0] < 2: return None, float('nan'), []
    hs = model.__dict__.setdefault('_jobj', {}); d = A.shape[-1]; dim = 64
    if 'copyp' not in hs:
        pj, pq = _jinit(model, 'copyp', A.device, lambda: (torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Linear(256, dim)).to(A.device),
                                                           torch.nn.Sequential(torch.nn.Linear(dim, 256), torch.nn.GELU(), torch.nn.Linear(256, dim)).to(A.device)))
        ps_ = list(pj.parameters()) + list(pq.parameters())
        hs['copyp'] = dict(pj=pj, pq=pq, ps=ps_, op=torch.optim.AdamW(ps_, 1e-3), Q=None)
    H = hs['copyp']; pj, pq = H['pj'], H['pq']
    if any(p_.grad is not None for p_ in H['ps']): H['op'].step(); H['op'].zero_grad(set_to_none=True)
    za, zb = pj(A.float()), pj(B.float())
    if int(getattr(cfg, 'inf_copy_jepa_pred', 0) or 0): pl = ((pq(za) - zb) ** 2).sum(-1).mean()
    else: c = (za + zb) / 2; pl = ((za - c) ** 2).sum(-1).mean() + ((zb - c) ** 2).sum(-1).mean()
    Z = torch.cat([za, zb]); qn = int(getattr(cfg, 'inf_copy_jepa_queue', 0) or 0)
    Zs = torch.cat([Z, H['Q']]) if (qn > 0 and H['Q'] is not None) else Z
    sig = _sigreg_le(Zs, ns_=1024, gen_=_jrng(model, 'copyp', A.device))
    if qn > 0: H['Q'] = torch.cat([Z.detach(), H['Q']])[:qn] if H['Q'] is not None else Z.detach()[:qn]
    with torch.no_grad():
        Zr = Zs.detach(); Zc = Zr - Zr.mean(0); ev = torch.linalg.eigvalsh(Zc.T @ Zc / max(1, Zr.shape[0] - 1)).clamp(min=0)
        er = float(ev.sum() ** 2 / (ev ** 2).sum().clamp(min=1e-12))
    return (1 - lam) * pl + lam * sig, er, list(H['ps'])


def _copy_batch(rs, bs, L0, pool, cfg, src):
    """(seqs, Ls, M, V) for the configured copy source (M, V None unless 'slots')"""
    if src == 'slots' and pool: return _slot_seqs(rs, bs, L0, pool, float(getattr(cfg, 'inf_copy_var', 0.0) or 0.0))
    seqs, Ls = _copy_seqs(rs, bs, L0, pool, float(getattr(cfg, 'inf_copy_mix', 0.5)) if src == 'mix' else 0.0)
    return seqs, Ls, None, None


def _slot_line(S, fw=0.0):
    if not S: return ''
    h = S[-50:]; f = lambda k: float(np.nanmean([s.get(k, float('nan')) for s in h])) if any(k in s for s in h) else float('nan')
    out = f" | SLOT COPY (kra145): names {f('slot'):.2f} of span bytes, variation rows {f('var'):.2f}, frame bytes {f('frame'):.3f} bits (byte loss x {fw:g})"
    if any('jepa' in s for s in h): out += f", FRAME JEPA{' (predictor)' if any(s.get('pq') for s in h) else ''} loss {float(np.mean([s['jepa'] for s in S[:50] if 'jepa' in s])):.3f} -> {f('jepa'):.3f}, code effective rank {f('er'):.1f} of 64"
    return out


def _copy_params(model, cfg):
    """kra134 inf_copy_params: 'all' (every trainable parameter) or 'blocks' (the mixing blocks only: the embedding, n-gram tables, positions,
    output heads and private per-domain parts are left alone, so the copy rows cannot pull the byte statistics towards uniform letters)"""
    mode = str(getattr(cfg, 'inf_copy_params', 'all')); nsh_ = bool(getattr(cfg, 'mix_sharp_nocopy', False))   # kra209c: sharp read left out
    if mode == 'blocks': return [p_ for n_, p_ in model.named_parameters() if p_.requires_grad and n_.startswith('blocks.') and not (nsh_ and '.sh_' in n_)]
    return [p_ for n_, p_ in model.named_parameters() if p_.requires_grad and not (nsh_ and '.sh_' in n_)]


def _copy_pool_from(x):
    try:
        return [bytes(r.detach().cpu().to(torch.uint8).numpy().tobytes()) for r in x] if torch.is_tensor(x) else list(x or [])
    except Exception:
        return []


def _copy_warmup_inner(model, cfg, ts, get=None):
    """15 Dec kra129 COPY WARM-UP (inf_copy_warm = max steps): before the first visit the trunk is trained on windows holding a random string
    twice ('abc | abc.'), loss on the second copy only, with its own Adam (the main optimiser is untouched). Copying is the precursor of reading:
    the reading curriculum asks the trunk to copy the right span, which a trunk that cannot copy at all cannot learn. Ends early when the second
    copy costs under inf_copy_warm_stop bits a byte (mean of the last 50 steps). Prints [COPY WARM-UP]."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.jepa import cfg_seq_
    n = int(getattr(cfg, 'inf_copy_warm', 0))
    if n <= 0: return None
    L0 = int(cfg_seq_(model)); rs = np.random.RandomState(int(cfg.seed) + 4242); bs = int(getattr(cfg, 'inf_copy_warm_bs', 16))
    stop = float(getattr(cfg, 'inf_copy_warm_stop', 1.0)); t0 = time.time()
    src = str(getattr(cfg, 'inf_copy_src', 'random')); pool = []
    if src in ('text', 'mix', 'slots') and get is not None:
        for _ in range(8):
            try: pool += _copy_pool_from(get()[0])
            except Exception: break
    ps = _copy_params(model, cfg); lr0 = float(getattr(cfg, 'inf_copy_warm_lr', 1e-3))
    cap = float(getattr(cfg, 'inf_copy_warm_lr_cap', 0.0) or 0.0)                # kra128b: lr capped at cap x the main lr (0 = no cap)
    if cap > 0: lr0 = min(lr0, cap * float(getattr(cfg, 'lr', lr0)))
    snap = [p_.detach().clone() for p_ in ps]                                    # kra128b DIVERGENCE GUARD (GPU kra128: the second copy rose
    rise = float(getattr(cfg, 'inf_copy_warm_guard', 1.0)); guard = []          #   8.9 -> 55.7 bits, the trunk collapsed to rank 1): a rise of
    op = torch.optim.Adam(ps, lr=lr0); lr_ = lr0                                 #   more than inf_copy_warm_guard bits over the first 10 steps (or a
    fz = [p_ for p_ in model.parameters() if p_.requires_grad and not any(p_ is q_ for q_ in ps)]   #   non-finite loss) restores the weights, quarters the lr
    hist = []; step = 0; f0 = None; L_init = None                                #   and starts again (twice at most; then the warm-up is skipped)
    SS = []
    for step in range(1, n + 1):
        seqs, Ls, M, V = _copy_batch(rs, bs, L0, pool, cfg, src)
        loss, lb, st_, extra = _copy_obj(model, cfg, ts, seqs, Ls, M, V)
        if st_: SS.append(st_)
        op.zero_grad(set_to_none=True); gs = torch.autograd.grad(loss, ps + extra, allow_unused=True)
        for p_, g_ in zip(ps + extra, gs): p_.grad = g_
        torch.nn.utils.clip_grad_norm_(ps, 1.0); op.step()
        hist.append(lb)
        if L_init is None: L_init = lb                                           # reference: the loss of the ORIGINAL weights (first step of the
        if len(hist) == 10: f0 = min(L_init, float(np.median(hist)))             #   first attempt), or this attempt's first 10 steps if lower
        bad = not math.isfinite(lb) or (f0 is not None and len(hist) % 25 == 0 and float(np.mean(hist[-25:])) > f0 + rise)
        if bad:
            with torch.no_grad():
                for p_, q_ in zip(ps, snap): p_.copy_(q_)
            guard.append((step, lr_, float(np.mean(hist[-25:])))); op.zero_grad(set_to_none=True); op = None
            if len(guard) > 2: hist = [float('nan')] * 50; break
            lr_ = lr_ / 4.0; op = torch.optim.Adam(ps, lr=lr_); hist = []; f0 = None; continue
        if step >= 50 and len(hist) >= 50 and step % 25 == 0 and np.mean(hist[-50:]) < stop: break
    if op is not None: op.zero_grad(set_to_none=True)
    op = None
    if len(guard) > 2 or (len(hist) >= 25 and L_init is not None and not float(np.mean(hist[-25:])) < L_init):   # no gain over the original weights: back
        with torch.no_grad():
            for p_, q_ in zip(ps, snap): p_.copy_(q_)
        guard.append(('restored', lr_, float('nan')))
    restored = any(g[0] == 'restored' for g in guard) or len(guard) > 2
    del snap
    for p_ in fz: p_.grad = None
    if float(getattr(cfg, 'inf_copy_protect', 0.0) or 0.0) > 0 and not restored:
        try: _copy_protect_setup(model, cfg, ts, ps, rs, bs, L0, pool, src)
        except Exception as e_: print(f"  [COPY PROTECT] setup failed ({type(e_).__name__}: {e_})"[:240], flush=True)
    f50 = float(np.mean(hist[:50])) if hist else float('nan'); l50 = float(np.mean(hist[-50:])) if hist else float('nan')
    model.__dict__['_copy_warm'] = (step, f50, l50); model.__dict__['_copy_warm_hist'] = list(hist); model.__dict__['_copy_warm_slots'] = SS
    print(f"  [COPY WARM-UP | before visit 1] (inf_copy_warm {n}) {step} steps of windows holding {('a REAL-TEXT span with its names replaced by fresh SLOT names (byte loss on the names of exact rows only)' if src == 'slots' and pool else '')}{(('a REAL-TEXT span or (' + format(float(getattr(cfg, 'inf_copy_mix', 0.5)), '.2f') + ' of rows) random letters' if src == 'mix' else 'a REAL-TEXT span') if pool else 'a random string') if not (src == 'slots' and pool) else ''} twice ({'12' if src == 'slots' and pool else '6'}-48 {'bytes, pool ' + str(len(pool)) + ' rows' if pool else 'letters'}, loss on the "
          f"second copy only, own Adam, params {str(getattr(cfg, 'inf_copy_params', 'all'))}: {sum(p_.numel() for p_ in ps)}): SECOND COPY {f50:.3f} (first 50) -> {l50:.3f} bits a byte (last 50); "
          f"{'STOPPED EARLY (copying formed, below ' + format(stop, '.2f') + ')' if step < n and l50 < stop else 'ran to the cap (copying not formed)' if l50 >= stop else 'reached the cap'} | lr {lr0:g}"
          f"{(' | GUARD: ' + '; '.join(('weights RESTORED (no gain)' if g[0] == 'restored' else 'step ' + str(g[0]) + ' lr ' + format(g[1], 'g') + ' loss rose to ' + format(g[2], '.2f') + ' -> restored, lr / 4') for g in guard)) if guard else ''} | {time.time() - t0:.0f}s{_slot_line(SS, float(getattr(cfg, 'inf_copy_frame_w', 0.0) or 0.0))}", flush=True)
    return model.__dict__['_copy_warm']


def _copy_protect_setup(model, cfg, ts, ps, rs, bs, L0, pool, src, nb=16):
    """kra141 CLOSE THE SENSITIVE PERIOD (inf_copy_protect = weight): once the warm-up has formed copying, the copy circuit's weights are
    protected instead of re-trained - each parameter's importance for copying (squared gradient of the copy loss over nb batches, scaled to
    mean 1) and its value now; copy_protect_step pulls them back (EWC-style) at every training step"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    Fi = [torch.zeros_like(p_) for p_ in ps]
    for _ in range(nb):
        seqs, Ls = _copy_seqs(rs, bs, L0, pool, float(getattr(cfg, 'inf_copy_mix', 0.5)) if src == 'mix' else 0.0)
        X, _ = _ws_batch(model, seqs); lg = _ws_run(model, X, int(ts), grad_=True)
        loss = F.cross_entropy(lg[:, Ls + 2:2 * Ls + 2].reshape(-1, lg.shape[-1]), X[:, Ls + 3:2 * Ls + 3].reshape(-1))
        for f_, g_ in zip(Fi, torch.autograd.grad(loss, ps, allow_unused=True)):
            if g_ is not None: f_.add_(g_.detach() ** 2 / nb)
    tot = sum(f_.numel() for f_ in Fi); mu = float(sum(float(f_.sum()) for f_ in Fi) / max(1, tot)) or 1.0
    top = float(torch.cat([f_.flatten() for f_ in Fi]).topk(max(1, tot // 100)).values.sum()) / max(1e-12, mu * tot)
    model.__dict__['_copy_prot'] = dict(ps=ps, th=[p_.detach().clone() for p_ in ps], F=[f_ / mu for f_ in Fi], n=0, drift=[])
    print(f"  [COPY PROTECT | after the warm-up] (inf_copy_protect {float(getattr(cfg, 'inf_copy_protect', 0)):g}) importance of {tot} weights for copying from {nb} "
          f"copy batches (scaled to mean 1; share of the importance in the top 1% of weights {top:.2f})", flush=True)


def copy_protect_step(model, cfg):
    P = model.__dict__.get('_copy_prot')
    if not P: return
    lam = float(getattr(cfg, 'inf_copy_protect', 0.0) or 0.0); P['n'] += 1
    with torch.no_grad():
        for p_, t_, f_ in zip(P['ps'], P['th'], P['F']):
            g_ = 2.0 * lam * f_ * (p_ - t_)
            if p_.grad is None: p_.grad = g_
            else: p_.grad.add_(g_)
        if P['n'] % 100 == 1:
            P['drift'].append(float(sum(float((f_ * (p_ - t_) ** 2).sum()) for p_, t_, f_ in zip(P['ps'], P['th'], P['F']))))


def copy_protect_report(model, cfg, vis):
    P = model.__dict__.get('_copy_prot')
    if P and P['drift']:
        print(f"  [COPY PROTECT | visit {vis}] importance-weighted drift of the copy weights from their post-warm-up values: {P['drift'][0]:.4g} (first) -> "
              f"{P['drift'][-1]:.4g} (last) over {P['n']} steps", flush=True)


def _copy_keep_inner(model, cfg, ts, x=None):
    """15 Dec kra131 COPY KEEP (inf_copy_keep = weight, inf_copy_keep_every = steps between): during every visit's training, a small batch of
    'abc | abc.' windows (loss on the second copy only) adds its gradient to the real step's before the optimiser step, so copying (the precursor
    of reading, formed by the warm-up) is not worn down by ordinary text. Stats are printed by copy_keep_report at the end of each visit."""
    w = float(getattr(cfg, 'inf_copy_keep', 0.0) or 0.0)
    if w <= 0: return
    K = model.__dict__.setdefault('_copy_keep', dict(n=0, hist=[], rs=np.random.RandomState(int(cfg.seed) + 4343)))
    K['n'] += 1
    if K['n'] % max(1, int(getattr(cfg, 'inf_copy_keep_every', 4))) != 0: return
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.jepa import cfg_seq_
    L0 = int(cfg_seq_(model)); rs = K['rs']; bs = int(getattr(cfg, 'inf_copy_keep_bs', 8))
    src = str(getattr(cfg, 'inf_copy_src', 'random')); pool = _copy_pool_from(x) if src in ('text', 'mix', 'slots') else None
    seqs, Ls, M, V = _copy_batch(rs, bs, L0, pool, cfg, src); K['src'] = (src if pool else 'random')
    loss, lb, st_, extra = _copy_obj(model, cfg, ts, seqs, Ls, M, V)
    if st_: K.setdefault('slots', []).append(st_)
    if not math.isfinite(lb) or lb > float(getattr(cfg, 'inf_copy_keep_max', 12.0)):   # kra128b GUARD: a diverged copy loss adds no gradient
        K['skipped'] = K.get('skipped', 0) + 1; return
    ps = _copy_params(model, cfg)
    if str(getattr(cfg, 'inf_copy_params', 'all')) == 'all': (w * loss).backward()
    else:
        for p_, g_ in zip(ps + extra, torch.autograd.grad(w * loss, ps + extra, allow_unused=True)):
            if g_ is not None: p_.grad = g_ if p_.grad is None else p_.grad + g_
    K['hist'].append(lb)


def copy_keep_report(model, cfg, vis):
    K = model.__dict__.get('_copy_keep')
    if not K or not K['hist']: return
    h = K['hist']; f = float(np.mean(h[:50])); l = float(np.mean(h[-50:]))
    print(f"  [COPY KEEP | visit {vis}] (inf_copy_keep {float(getattr(cfg, 'inf_copy_keep', 0)):g}, every {int(getattr(cfg, 'inf_copy_keep_every', 4))} steps) "
          f"{len(h)} copy batches ({K.get('src', 'random')}) this visit added to the real steps ({K.get('skipped', 0)} skipped, loss over the guard): SECOND COPY {f:.3f} (first 50) -> {l:.3f} bits a byte (last 50){_slot_line(K.get('slots'), float(getattr(cfg, 'inf_copy_frame_w', 0.0) or 0.0))}", flush=True)
    K['hist'] = []; K['slots'] = []


def _dt_items(ents, rs, n):
    out = []
    for i in rs.choice(len(ents), min(n, len(ents)), replace=False):
        e = ents[int(i)]; f = _DT_FORMS[rs.randint(len(_DT_FORMS))]
        out.append((f.format(A=e['A'], r=e['r']), e['ans'], e))
    return out


def _dw_probe_rank(model, S_slot, probe, hprobe, pool, vis, k=10):
    """9 Dec kra95 (readout): the trunk alone ranks each fact's answer among k candidates (its own + k-1 answers of other facts, the same
    relation where possible) by the summed log-probability of the answer bytes after 'It is on record that A r '; a fact can be IN the
    weights (ranked first) while open recall misses it (O'Neill 2026: forgotten facts keep most of their log-probability gain)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    byr = collections.defaultdict(set); alla = sorted({e['ans'] for e in pool if e['key'][0] == 'fact'})
    for e in pool:
        if e['key'][0] == 'fact': byr[e['r']].add(e['ans'])
    def one(es, salt):
        rr = np.random.RandomState(9797 + vis + salt); first = []; rank = []
        for e in es:
            if e['key'][0] != 'fact': continue
            oth = sorted(byr[e['r']] - {e['ans']}); oth = oth if len(oth) >= k - 1 else sorted(set(alla) - {e['ans']})
            if len(oth) < k - 1: continue
            cands = [e['ans']] + [oth[int(i)] for i in rr.choice(len(oth), k - 1, replace=False)]
            pb = f"It is on record that {e['A']} {e['r']} ".encode('latin-1', 'replace'); sc = []
            X, _ = _ws_batch(model, [pb + (c + '.').encode('latin-1', 'replace') for c in cands])
            with torch.no_grad(): lp = F.log_softmax(_ws_run(model, X, int(S_slot(e['d']))).float(), -1)
            from platypus.inference.closed_form import _vec_on as _vo9, _vals as _vl9
            if _vo9(model):                                                    # kra178: the same per-row sums, one copy
                p0 = len(pb) - 1; nn9 = [len((c + '.').encode('latin-1', 'replace')) for c in cands]
                v9 = _vl9([None if p0 + n + 1 > min(X.shape[1], lp.shape[1] + 1) else lp[j, p0:p0 + n].gather(-1, X[j, p0 + 1:p0 + n + 1][:, None]).sum() for j, n in enumerate(nn9)])
                sc = [float(x) if x is not None else -1e9 for x in v9]
            else:
                for j, c in enumerate(cands):
                    n = len((c + '.').encode('latin-1', 'replace')); p0 = len(pb) - 1
                    if p0 + n + 1 > min(X.shape[1], lp.shape[1] + 1): sc.append(-1e9); continue
                    sc.append(float(lp[j, p0:p0 + n].gather(-1, X[j, p0 + 1:p0 + n + 1][:, None]).sum()))
            o = int((np.array(sc[1:]) > sc[0]).sum()); first.append(o == 0); rank.append(o + 1)
        return first, rank
    t1, tr = one(probe, 0); c1, cr = one(hprobe, 1)
    m = lambda x: float(np.mean(x)) if x else float('nan'); se = lambda x: (m(x) * (1 - m(x)) / max(1, len(x))) ** 0.5 if x else float('nan')
    print(f"  [CONSOLIDATION, RANK | visit {vis + 1}] (readout, inf_distill_probe_rank) the trunk alone ranks the answer among {k} (chance {1 / k:.2f}): TAUGHT first "
          f"{m(t1):.3f} +- {se(t1):.3f}, mean rank {m(tr):.2f} (n {len(t1)}) || CONTROL, never taught first {m(c1):.3f} +- {se(c1):.3f}, mean rank {m(cr):.2f} (n {len(c1)})", flush=True)



def _dw_probe_recog(model, S_slot, probe, hprobe, pool, vis, k=20, cap=250, prec=0.8):
    """10 Dec kra97 (readout): RECOGNITION ANSWERING. The rank readout showed the trunk holds 2-3x more than open recall writes out, but
    never-taught answers are also ranked first 0.21-0.28 of the time among 10 (a preference for some names, not knowledge). Here each fact's
    answer competes with k-1 other names read in the same relation, scored by the trunk (a) RAW: summed log-probability after
    'It is on record that A r ', and (b) PMI: the same minus the score after 'It is on record that someone r ' (removes the preference for
    a name regardless of the subject). An answer is given only when the top candidate's margin clears a threshold set on a calibration half of
    the taught facts (>= prec right; gold used there only); reported on the other half, and on the never-taught control (answers there are
    guesses: false beliefs if believed)."""
    import zlib
    from platypus.inference.closed_form import _ws_batch, _ws_run
    byr = collections.defaultdict(set); alla = sorted({e['ans'] for e in pool if e['key'][0] == 'fact'})
    for e in pool:
        if e['key'][0] == 'fact': byr[e['r']].add(e['ans'])
    enc = lambda t: t.encode('latin-1', 'replace'); NC = {}
    def lps(pcs, sl):
        X, _ = _ws_batch(model, [enc(pb) + enc(c + '.') for pb, c in pcs])
        with torch.no_grad(): lp = F.log_softmax(_ws_run(model, X, sl).float(), -1)
        out = []
        from platypus.inference.closed_form import _vec_on as _vo9, _vals as _vl9
        if _vo9(model):                                                        # kra178: the same per-row sums, one copy
            v9 = _vl9([None if (len(enc(pb)) - 1) + len(enc(c + '.')) + 1 > min(X.shape[1], lp.shape[1] + 1) else
                       lp[j, len(enc(pb)) - 1:len(enc(pb)) - 1 + len(enc(c + '.'))].gather(-1, X[j, len(enc(pb)):len(enc(pb)) + len(enc(c + '.'))][:, None]).sum() for j, (pb, c) in enumerate(pcs)])
            return [float(x) if x is not None else -1e9 for x in v9]
        for j, (pb, c) in enumerate(pcs):
            n = len(enc(c + '.')); p0 = len(enc(pb)) - 1
            if p0 + n + 1 > min(X.shape[1], lp.shape[1] + 1): out.append(-1e9); continue
            out.append(float(lp[j, p0:p0 + n].gather(-1, X[j, p0 + 1:p0 + n + 1][:, None]).sum()))
        return out
    def one(es, salt):
        rr = np.random.RandomState(8383 + vis + salt); rows = []
        for e in [x for x in es if x['key'][0] == 'fact'][:cap]:
            oth = sorted(byr[e['r']] - {e['ans']}); oth = oth if len(oth) >= k - 1 else sorted(set(alla) - {e['ans']})
            if len(oth) < k - 1: continue
            cands = [e['ans']] + [oth[int(i)] for i in rr.choice(len(oth), k - 1, replace=False)]; sl = int(S_slot(e['d']))
            raw = lps([(f"It is on record that {e['A']} {e['r']} ", c) for c in cands], sl)
            need = [c for c in cands if (e['r'], c, sl) not in NC]
            if need:
                for c, v in zip(need, lps([(f"It is on record that someone {e['r']} ", c) for c in need], sl)): NC[(e['r'], c, sl)] = v
            pmi = [a - NC[(e['r'], c, sl)] for a, c in zip(raw, cands)]
            rows.append((np.array(raw), np.array(pmi), zlib.crc32(enc(e['A'] + '|' + e['r'])) % 2 == 0))
        return rows
    T = one(probe, 0); C = one(hprobe, 1)
    if not T: print(f"  [CONSOLIDATION, RECOGNITION | visit {vis + 1}] no taught facts with {k} candidates: skipped", flush=True); return
    def stat(rows, j):
        ok = np.array([int(np.argmax(r[j])) == 0 for r in rows], bool)
        mg = np.array([np.sort(r[j])[::-1][0] - np.sort(r[j])[::-1][1] for r in rows], float); return ok, mg
    m = lambda x: float(np.mean(x)) if len(x) else float('nan'); se = lambda x: (m(x) * (1 - m(x)) / max(1, len(x))) ** 0.5 if len(x) else float('nan')
    parts = []
    for j, nm in ((0, 'RAW'), (1, 'PMI (minus the same with no subject)')):
        okT, mgT = stat(T, j); okC, mgC = stat(C, j) if C else (np.zeros(0, bool), np.zeros(0))
        cal = np.array([r[2] for r in T], bool); t = None
        if cal.sum() >= 20 and (~cal).sum() >= 20:
            o = np.argsort(-mgT[cal]); okc = okT[cal][o]; prc = np.cumsum(okc) / np.arange(1, len(okc) + 1)
            good = [i for i in range(9, len(okc)) if prc[i] >= prec]
            if good: t = float(mgT[cal][o][max(good)])
        ev = ~cal; aT = ev & (mgT >= t) if t is not None else np.zeros_like(ev); aC = (mgC >= t) if t is not None else np.zeros(len(okC), bool)
        nT = int(ev.sum()); g = (f"threshold {t:.2f}: taught answered {aT.sum() / max(1, nT):.2f} ({int(aT.sum())} of {nT}), right {m(okT[aT]):.2f}, WRONG "
                                f"{((~okT) & aT).sum() / max(1, nT):.3f} of all | control answered {m(aC):.2f}, right {m(okC[aC]):.2f}") if t is not None else "no threshold reaches it"
        parts.append(f"{nm}: first TAUGHT {m(okT):.3f} +- {se(okT):.3f} (n {len(okT)}), CONTROL {m(okC):.3f} +- {se(okC):.3f} (n {len(okC)}) | GATE >= {prec:.2f} on "
                     f"calibration, evaluation half: {g}")
    print(f"  [CONSOLIDATION, RECOGNITION | visit {vis + 1}] kra97 (readout, inf_distill_probe_recog) the trunk alone picks the answer among {k} names read in the "
          f"same relation (chance {1 / k:.3f}) || " + " || ".join(parts), flush=True)


def _dw_lp_batch(model, pcs, sl):
    """summed log-probability of each candidate's bytes after its prefix, and whether greedy decoding reproduces it (teacher-forced argmax)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    X, _ = _ws_batch(model, [pb + ab for pb, ab in pcs])
    with torch.no_grad(): lp = F.log_softmax(_ws_run(model, X, sl).float(), -1)
    out = []
    for j, (pb, ab) in enumerate(pcs):
        n = len(ab); p0 = len(pb) - 1
        if p0 + n + 1 > min(X.shape[1], lp.shape[1] + 1): out.append((-1e9, False)); continue
        seg = lp[j, p0:p0 + n]; tg = X[j, p0 + 1:p0 + n + 1]
        out.append((float(seg.gather(-1, tg[:, None]).sum()), bool((seg.argmax(-1)[:-1] == tg[:-1]).all())))
    return out


def _dw_rp_weights(model, cfg, S_slot, bysl, w, ents, vis, k=10, cap=600):
    """10 Dec kra99 RETRIEVAL PRACTICE (MODEL CHANGE when inf_distill_wake_rp > 0): the trunk ranks most taught answers first among
    candidates but cannot write them out (recognition 0.33-0.42 vs open recall 0.10-0.12, kra97, 2 seeds). At each sleep, up to `cap` taught
    facts are checked in a TAUGHT wording: RECALLED (greedy reproduces the answer), RECOGNISED NOT RECALLED (ranked first among k names of the
    same relation, not reproduced), or NEITHER. The next visit's question rows of the recognised-not-recalled facts are drawn x rp more often
    (same row budget): practice where the answer is stored but not retrievable (after the testing effect)."""
    rp = float(getattr(cfg, 'inf_distill_wake_rp', 0.0))
    if rp <= 0 or not bysl: return
    byr = collections.defaultdict(set)
    for e in ents:
        if e['key'][0] == 'fact': byr[e['r']].add(e['ans'])
    first = {}
    for sl, pool in bysl.items():
        for rw in pool:
            if rw[3] not in first: first[rw[3]] = (rw[0], sl)
    facts = [e for e in ents if e['key'][0] == 'fact' and repr(e['key']) in first]
    rr = np.random.RandomState(int(cfg.seed) + 4242 + vis); facts = [facts[int(i)] for i in rr.permutation(len(facts))[:cap]]
    st = collections.Counter(); RNR = set()
    for e in facts:
        oth = sorted(byr[e['r']] - {e['ans']})
        if len(oth) < k - 1: st['too few candidates'] += 1; continue
        cands = [e['ans']] + [oth[int(i)] for i in rr.choice(len(oth), k - 1, replace=False)]; pb, sl = first[repr(e['key'])]
        sc = _dw_lp_batch(model, [(pb, (c + '.').encode('latin-1', 'replace')) for c in cands], sl)
        if sc[0][1]: st['recalled'] += 1
        elif all(sc[0][0] > v for v, _ in sc[1:]): st['recognised, not recalled'] += 1; RNR.add(repr(e['key']))
        else: st['neither'] += 1
    nr = 0; tot = 0
    for sl, pool in bysl.items():
        a_ = np.array(w[sl], float) if sl in w else np.full(len(pool), 1.0 / len(pool))
        m_ = np.array([rp if rw[3] in RNR else 1.0 for rw in pool]); nr += int((m_ > 1).sum()); tot += len(pool)
        a_ = a_ * m_; w[sl] = a_ / a_.sum()
    n = sum(st.values())
    print(f"  [RETRIEVAL PRACTICE | visit {vis + 1}] kra99 (inf_distill_wake_rp {rp:g}) {n} taught facts checked in a taught wording: "
          + ", ".join(f"{kk} {v / max(1, n):.2f}" for kk, v in st.most_common()) + f" | next visit: {nr} of {tot} question rows (recognised, not recalled) drawn x{rp:g}", flush=True)


def _dw_probe_cands(model, S_, S_slot, probe, hprobe, pool, vis, cap=200, prec=0.8, maxs=20):
    """10 Dec kra99 (readout): RECOGNITION FROM CANDIDATES FOUND WITHOUT LABELS. The kra97 readout's candidates always held the answer (other
    answers of the relation). Here each question's candidates are only what the system can find itself: (a) known names (subjects and
    answers in the fact memory) that occur in stored real sentences naming the subject (up to `maxs` sentences), and (b) the trunk's own
    greedy completion. Reported: COVERAGE (the answer among the candidates), mean candidates, first among them (trunk, raw score after
    'It is on record that A r '), right given covered, and a margin gate set on half the taught facts; taught vs never-taught control."""
    import zlib
    from platypus.inference.closed_form import _ws_batch, _ws_run
    enc = lambda t: t.encode('latin-1', 'replace')
    inv = sorted({x for e in pool if e['key'][0] == 'fact' for x in (e['A'], e['ans']) if isinstance(x, str) and len(x) >= 3})
    it9 = S_.get('it', []); sent = []
    for x in it9:
        if x.get('k') != 'real': continue
        b9 = x['s']; b9 = bytes(int(v) & 255 for v in b9.tolist()) if hasattr(b9, 'tolist') and not isinstance(b9, (bytes, bytearray)) else (b9.encode('latin-1', 'replace') if isinstance(b9, str) else bytes(b9))
        sent.append(b9)
    invb = [(n, enc(n)) for n in inv]
    def one(es, salt):
        rows = []
        for e in [x for x in es if x['key'][0] == 'fact'][:cap]:
            Ab = enc(e['A']); ss = [b for b in sent if Ab in b][:maxs]; cs = set()
            for b in ss:
                for n, nb in invb:
                    if n != e['A'] and nb in b: cs.add(n)
            sl = int(S_slot(e['d'])); pb = enc(f"It is on record that {e['A']} {e['r']} ")
            X, _ = _ws_batch(model, [pb + b' ' * 26])
            with torch.no_grad():
                g = bytearray()
                for _ in range(24):                                              # greedy completion (stops at a full stop); one padding byte so the
                    Xg, _ = _ws_batch(model, [pb + bytes(g) + b' ']); lg = _ws_run(model, Xg, sl)[0]   #   last real byte's prediction is in the logits
                    q_ = len(pb) + len(g) - 1
                    if q_ >= lg.shape[0] or len(pb) + len(g) + 2 >= X.shape[1]: break
                    b_ = int(lg[q_].argmax())
                    if b_ in (46, 10): break
                    g.append(b_)
            gs = bytes(g).decode('latin-1').strip(); gok = gs == e['ans']       # 11 Dec: the greedy completion is RECALL, reported apart - as a candidate it is the
            cs = sorted(cs); cov = e['ans'] in cs                                #   maximum-likelihood string by construction and won every comparison
            if len(cs) < 2: rows.append((cov, len(cs), cov, 0.0, zlib.crc32(enc(e['A'] + '|' + e['r'])) % 2 == 0, gok)); continue
            sc = [v for v, _ in _dw_lp_batch(model, [(pb, enc(c + '.')) for c in cs], sl)]; o = np.argsort(sc)[::-1]
            rows.append((cov, len(cs), cs[int(o[0])] == e['ans'], float(sc[o[0]] - sc[o[1]]), zlib.crc32(enc(e['A'] + '|' + e['r'])) % 2 == 0, gok))
        return rows
    T = one(probe, 0); C = one(hprobe, 1)
    if not T: return
    m = lambda x: float(np.mean(x)) if len(x) else float('nan')
    okT = np.array([r[2] for r in T], bool); mgT = np.array([r[3] for r in T]); cal = np.array([r[4] for r in T], bool); t = None
    if cal.sum() >= 20 and (~cal).sum() >= 20:
        o = np.argsort(-mgT[cal]); okc = okT[cal][o]; prc = np.cumsum(okc) / np.arange(1, len(okc) + 1)
        good = [i for i in range(9, len(okc)) if prc[i] >= prec]
        if good: t = float(mgT[cal][o][max(good)])
    ev = ~cal; aT = ev & (mgT >= t) if t is not None else np.zeros_like(ev)
    okC = np.array([r[2] for r in C], bool); mgC = np.array([r[3] for r in C]); aC = (mgC >= t) if (t is not None and len(C)) else np.zeros(len(C), bool)
    f = lambda R: (f"coverage {m([r[0] for r in R]):.3f}, candidates {m([r[1] for r in R]):.1f}, first {m([r[2] for r in R]):.3f}, "
                   f"first when covered {m([r[2] for r in R if r[0]]):.3f}, chance when covered {m([1 / max(1, r[1]) for r in R if r[0]]):.3f}, "
                   f"greedy recall {m([r[5] for r in R]):.3f} (n {len(R)})")
    g = (f"threshold {t:.2f}: taught answered {aT.sum() / max(1, ev.sum()):.2f}, right {m(okT[aT]):.2f}, WRONG {((~okT) & aT).sum() / max(1, ev.sum()):.3f} of all | "
         f"control answered {m(aC):.2f}, right {m(okC[aC]):.2f}") if t is not None else "no threshold reaches it"
    print(f"  [CONSOLIDATION, RECOGNITION FROM FOUND CANDIDATES | visit {vis + 1}] kra99 (readout, inf_distill_probe_cands) candidates = known names in stored "
          f"sentences naming the subject (the trunk's greedy completion reported apart as recall) || TAUGHT {f(T)} || CONTROL, never taught {f(C)} || GATE >= {prec:.2f}: {g}", flush=True)

def _dt_recall(model, S_slot, ents):
    """open-ended recall from the trunk (memory and store off) in the test wordings: conclusions the standard held-out wordings, facts a
    new frame and a paraphrased relation"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    isl = lambda b: 65 <= b <= 90 or 97 <= b <= 122; r = {'conclusions': [], 'facts': []}
    for e in ents:
        if e['key'][0] == 'conclusion': qs = [w.format(A=e['A']) for w in _HO_TWO]
        else: qs = [f"It is on record that {e['A']} {e['r']} "] + ([f"{e['A']} {_DT_PARA[e['r']]} "] if e['r'] in _DT_PARA else [])
        for q in qs:
            pb = q.encode('latin-1', 'replace'); tb = (e['ans'] + '.').encode('latin-1', 'replace'); X, _ = _ws_batch(model, [pb + tb])
            with torch.no_grad(): lg = _ws_run(model, X, int(S_slot(e['d'])))[0]
            p0 = len(pb) - 1; ps = torch.arange(p0, p0 + len(tb), device=lg.device)
            if int(ps[-1]) >= lg.shape[0]: continue
            top = lg[ps].argmax(-1); tr = torch.tensor(list(tb), device=lg.device)
            r['conclusions' if e['key'][0] == 'conclusion' else 'facts'].append(bool((top[:-1] == tr[:-1]).all()) and not isl(int(top[-1])))
    return {k: (np.mean(v) if v else float('nan'), len(v)) for k, v in r.items()}


def distill_sleep(model, cfg, S_, S_slot, vals, t, ts, olds_):
    """one sleep's distillation (see the module note)"""
    if not int(getattr(cfg, 'inf_distill', 0)): return
    from platypus.inference.closed_form import _ws_batch, _ws_run, _ws_bpc
    from platypus.inference.namemem import _nm_material, _NM
    from platypus.inference.store import _INFM
    t0 = time.time(); vis = int(model.__dict__.get('_visit', 0))
    allm = _nm_material(model, cfg, S_)
    import zlib                                                                 # CONTROL: a fixed fifth of the facts (by a hash of the fact) is never taught,
    ctl = lambda e: zlib.crc32(repr(e['key']).encode()) % 5 == 0               #   so a rise in the taught facts' recall can be told from general change
    ents = [e for e in allm if not ctl(e)]; held = [e for e in allm if ctl(e)]
    if len(ents) < 16: print(f"  [DISTILLATION | visit {vis + 1}] skipped: {len(ents)} facts", flush=True); return
    assert all('tied to' not in f and 'on record' not in f and 'We read' not in f for f in _DT_FORMS)   # no taught wording is a test wording
    rs = np.random.RandomState(int(cfg.seed) + 9191 + vis)
    probe = [ents[int(i)] for i in rs.choice(len(ents), min(32, len(ents)), replace=False)]
    hprobe = [held[int(i)] for i in rs.choice(len(held), min(32, len(held)), replace=False)] if held else []
    steps = int(getattr(cfg, 'inf_distill_steps', 40)); nrow = int(getattr(cfg, 'inf_distill_rows', 16)); lam = float(getattr(cfg, 'inf_distill_anchor', 1.0))
    brake = float(getattr(cfg, 'inf_distill_brake', 0.01)); lr = float(cfg.lr) * float(getattr(cfg, 'inf_distill_lr', 0.01))
    params = [p for b in model.blocks for p in b.parameters() if p.requires_grad]
    snap = [p.detach().clone() for p in params]
    was_nm = _NM['force']; _NM['force'] = False; had = 'force' in _INFM; fz = _INFM.get('force'); _INFM['force'] = False
    try:
        r0 = _dt_recall(model, S_slot, probe); h0 = _dt_recall(model, S_slot, hprobe) if hprobe else None; b0, o0 = _ws_bpc(model, cfg, vals, t, ts, olds_)
        it = S_.get('it', []); real = [x for x in it if x.get('k') == 'real' and 30 <= len(x['s']) <= 200]
        bysl = {}
        for e in ents: bysl.setdefault(int(S_slot(e['d'])), []).append(e)
        anc = {}                                                               # anchor rows per slot with the teacher's log-probabilities (before distilling)
        for sl in bysl:
            cand = [x for x in real if int(S_slot(x['d'])) == sl]
            if not cand: continue
            pick = [cand[int(i)] for i in rs.choice(len(cand), min(48, len(cand)), replace=False)]
            X, M = _ws_batch(model, [bytes(x['s']) for x in pick])
            with torch.no_grad(): lp = F.log_softmax(_ws_run(model, X, sl).float(), -1)
            anc[sl] = (X, M, lp)
        slots = list(bysl); tried = []; kept = False; ls = []
        mrg = int(getattr(cfg, 'inf_distill_merge', 0)); mtr = []               # 9 Dec kra94 FAST COPY + WEIGHT MERGE (after GAL, arXiv 2612.10480: global weights
        for div in ((1.0,) if mrg else (1.0, 3.0, 9.0)):                       #   blended into the locally adapted model): the copy is trained ONCE at the full
            with torch.no_grad():                                              #   dose, then the trunk moves only a share a of the way to it (a = 1, 1/2, 1/4,
                for p, s0 in zip(params, snap): p.copy_(s0)                    #   1/8, 1/16): the largest share within the brake is kept. DOSE RETRIES otherwise
            op = torch.optim.Adam(params, lr=lr / div); rsd = np.random.RandomState(int(cfg.seed) + 9192 + vis); ls = []
            for st in range(steps):
                sl = slots[rsd.randint(len(slots))]; items = _dt_items(bysl[sl], rsd, nrow)
                txt = [(p + a + '.').encode('latin-1', 'replace') for p, a, e in items]; X, M = _ws_batch(model, txt)
                lg = _ws_run(model, X, sl, grad_=True)
                rows, pos = [], []
                for r9, (p, a, e) in enumerate(items):
                    p0 = len(p.encode('latin-1', 'replace')) - 1
                    for j in range(len(a) + 1):
                        if p0 + j < lg.shape[1]: rows.append(r9); pos.append(p0 + j)
                rows = torch.tensor(rows, device=X.device); pos = torch.tensor(pos, device=X.device)
                loss = F.cross_entropy(lg[rows, pos], X[rows, pos + 1])
                if sl in anc and lam > 0:
                    Xa, Ma, lpa = anc[sl]; k = torch.tensor(rsd.choice(len(Xa), min(int(getattr(cfg, 'inf_distill_arows', 16)), len(Xa)), replace=False), device=Xa.device)
                    lga = F.log_softmax(_ws_run(model, Xa[k], sl, grad_=True).float(), -1); m = Ma[k][:, 1:lga.shape[1] + 1]
                    kl = ((lpa[k].exp() * (lpa[k] - lga)).sum(-1) * m).sum() / m.sum().clamp(min=1)
                    loss = loss + lam * kl
                op.zero_grad(); loss.backward(); op.step(); ls.append(float(loss.detach()))
                for p in model.parameters():
                    if p.grad is not None: p.grad = None
            if mrg:                                                            # kra94: the merge (the fast copy's weights, kept aside)
                fast = [p.detach().clone() for p in params]
                for a9 in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    with torch.no_grad():
                        for p, s0, f0 in zip(params, snap, fast): p.copy_(s0 + a9 * (f0 - s0))
                    b1, o1 = _ws_bpc(model, cfg, vals, t, ts, olds_)
                    rt = _dt_recall(model, S_slot, probe); ht = _dt_recall(model, S_slot, hprobe) if hprobe else None
                    ok = (b1 - b0) <= brake and (not (o1 == o1) or (o1 - o0) <= brake)
                    mtr.append((a9, b1, o1, ok, rt, ht))
                    if ok: kept = True; break
                tried.append((div, b1, o1, ok, rt, ht, ls[0], ls[-1]))
                del fast
                if kept: break
                continue
            b1, o1 = _ws_bpc(model, cfg, vals, t, ts, olds_)
            rt = _dt_recall(model, S_slot, probe); ht = _dt_recall(model, S_slot, hprobe) if hprobe else None   # what this dose taught (before any rollback)
            ok = (b1 - b0) <= brake and (not (o1 == o1) or (o1 - o0) <= brake)
            tried.append((div, b1, o1, ok, rt, ht, ls[0], ls[-1]))
            if ok: kept = True; break
        if not kept:
            with torch.no_grad():
                for p, s0 in zip(params, snap): p.copy_(s0)
        r1 = _dt_recall(model, S_slot, probe); h1 = _dt_recall(model, S_slot, hprobe) if hprobe else None
        f = lambda r: " | ".join(f"{k} {v[0]:.2f} ({v[1]})" for k, v in r.items()) if r else "none"
        tr = " ; ".join(f"lr x{float(getattr(cfg, 'inf_distill_lr', 0.01)) / d:.4g}: loss {l0:.3f} -> {l1:.3f}, BPC visited {b0:.4f} -> {b1:.4f}, old {o0:.4f} -> {o1:.4f}, "
                        f"{'KEPT' if ok else 'over the brake'}; taught facts then {f(rt)}, control then {f(ht)}" for d, b1, o1, ok, rt, ht, l0, l1 in tried)
        print(f"  [DISTILLATION | visit {vis + 1}] {steps} steps x {nrow} questions ({len(ents)} facts and conclusions, {len(_DT_FORMS)} self-written wordings, "
              f"trunk blocks only, anchors x{lam:g}, brake {brake:g}) || {tr} || {'KEPT' if kept else 'ALL DOSES ROLLED BACK'} | from the trunk, test wordings, "
              f"{len(probe)} taught facts: before {f(r0)} -> now {f(r1)} || CONTROL, {len(hprobe)} never-taught facts: before {f(h0)} -> now {f(h1)} | {time.time() - t0:.0f}s", flush=True)
        if mrg:
            print(f"  [DISTILLATION, WEIGHT MERGE | visit {vis + 1}] (inf_distill_merge) one fast copy at the full dose, the trunk moved a share a of the way to it; "
                  f"before: BPC visited {b0:.4f}, old {o0:.4f}, taught {f(r0)} || " + " ; ".join(f"a {a9:g}: BPC visited {b1:.4f}, old {o1:.4f}, "
                  f"{'KEPT' if ok else 'over the brake'}, taught {f(rt)}, control {f(ht)}" for a9, b1, o1, ok, rt, ht in mtr)
                  + f" || {'KEPT a ' + format(mtr[-1][0], 'g') if kept else 'ALL SHARES ROLLED BACK'}", flush=True)
    except Exception as e:
        _fail('inference.distill'); print(f"  [DISTILLATION] unavailable ({type(e).__name__}: {e})"[:240], flush=True)
        with torch.no_grad():
            for p, s in zip(params, snap): p.copy_(s)
    finally:
        _NM['force'] = was_nm
        if had: _INFM['force'] = fz
        else: _INFM.pop('force', None)


# ---------------------------------------------------------------- INTERLEAVED (wake) distillation
# 11 Nov options that pair the question rows with protection (each off by default; see distill_wake_step and distill_wake_sleep):
#   inf_distill_wake_params='mlp_out'   only the blocks' mlp_out weights take the question gradient
#   inf_distill_wake_proj=1             anchor projection (A-GEM) against next-byte loss on stored real sentences
#   inf_distill_wake_ondream=1          question rows only on steps that also train on dream rows, weight x the dream interval (same dose)
#   inf_distill_wake_akl=lam            soft anchor: + lam x KL(the model at the last sleep || now) on stored real sentences of OLD slots
#   inf_distill_repair=N                repair replay at each sleep: N steps of that KL on the old slots (previous sleep's predictions) before
#                                       the new pool is built (lr = cfg.lr x inf_distill_repair_lr)
#   inf_distill_wake_spaced=1           spaced rehearsal: a fact the trunk answers in a taught wording at a sleep has its sampling interval
#                                       doubled (to 16), a fact it misses goes back to 1; rows drawn with weight 1/interval
#   inf_distill_wake_selfkl=1           a fact the trunk answers in a taught wording is held by KL to its own answer distribution at that
#                                       sleep instead of pushed by cross-entropy
_ISL = lambda b: 65 <= b <= 90 or 97 <= b <= 122


def _dw_known(model, S_slot, ents):
    """facts the trunk answers in a TAUGHT wording (the first self-written form, never a test wording): repr(key) -> bool"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    out = {}
    for e in ents:
        pb = _DT_FORMS[0].format(A=e['A'], r=e['r']).encode('latin-1', 'replace'); tb = (e['ans'] + '.').encode('latin-1', 'replace')
        X, _ = _ws_batch(model, [pb + tb])
        with torch.no_grad(): lg = _ws_run(model, X, int(S_slot(e['d'])))[0]
        p0 = len(pb) - 1
        if p0 + len(tb) - 1 >= lg.shape[0]: out[repr(e['key'])] = False; continue
        top = lg[p0:p0 + len(tb)].argmax(-1); tr = torch.tensor(list(tb), device=lg.device)
        out[repr(e['key'])] = bool((top[:-1] == tr[:-1]).all()) and not _ISL(int(top[-1]))
    return out


def _dw_cache(model, cfg, S_, S_slot, slots, vis):
    """32 stored real sentences per slot with the model's log-probabilities now (the anchor targets until the next sleep)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    it = S_.get('it', []); real = [x for x in it if x.get('k') == 'real' and 30 <= len(x['s']) <= 200]
    ra = np.random.RandomState(int(cfg.seed) + 9696 + vis); by = {}
    for i in ra.permutation(len(real)):
        x = real[int(i)]; sl = int(S_slot(x['d']))
        if sl in slots and len(by.setdefault(sl, [])) < int(getattr(cfg, 'inf_distill_wake_aklcache', 32)): by[sl].append(bytes(x['s']))
    C = {}
    for sl, txt in by.items():
        if len(txt) < 4: continue
        X, M = _ws_batch(model, txt)
        with torch.no_grad(): lp = F.log_softmax(_ws_run(model, X, sl).float(), -1).half()
        C[sl] = (X, M, lp)
    return C


def _dw_kl(model, C, sl, rs, k, grad=True):
    from platypus.inference.closed_form import _ws_run
    X, M, lp = C[sl]
    idx = torch.tensor(rs.choice(len(X), min(k, len(X)), replace=False), device=X.device) if k else torch.arange(len(X), device=X.device)
    if grad: lg = F.log_softmax(_ws_run(model, X[idx], sl, grad_=True).float(), -1)
    else:
        with torch.no_grad(): lg = F.log_softmax(_ws_run(model, X[idx], sl).float(), -1)
    T = lg.shape[1]; m = M[idx][:, 1:T + 1].float(); t_ = lp[idx][:, :T].float()
    return ((t_.exp() * (t_ - lg)).sum(-1) * m).sum() / m.sum().clamp(min=1)


def _dw_params(model, cfg):
    P = [p for p in model.parameters() if p.requires_grad]
    only = str(getattr(cfg, 'inf_distill_wake_params', '') or '')
    if only == 'mlp_out':
        keep = set(id(t) for b in model.blocks for t in (b.mlp_out.weight, b.mlp_out.bias))
        return [p for p in P if id(p) in keep], [p for p in P if id(p) not in keep]
    if only == 'smem':                                                         # 16 Nov: the question rows write only the trunk's sparse memory layer
        return [], P                                                           #   (inference.smf; its value rows are not model parameters)
    if only: raise ValueError(f"inf_distill_wake_params {only!r}")
    return P, []


def _dw_repair(model, cfg, D, vslot, oslots, vis):
    """REPAIR REPLAY: N steps of KL to the previous sleep's predictions on stored real sentences of the old slots (not the one just visited)"""
    n = int(getattr(cfg, 'inf_distill_repair', 0)); C = (D or {}).get('cache') or {}
    sls = [s for s in oslots if s in C and s != vslot]
    if not n or not sls: return
    t0 = time.time(); P, frz = _dw_params(model, cfg); allp = list(model.parameters()); g_saved = [p.grad for p in allp]
    if not P: return
    for p in allp: p.grad = None
    for p in frz: p.requires_grad_(False)
    rs = np.random.RandomState(int(cfg.seed) + 9797 + vis)
    try:
        b = {s: float(_dw_kl(model, C, s, rs, 0, grad=False)) for s in sls}
        op = torch.optim.Adam(P, lr=float(cfg.lr) * float(getattr(cfg, 'inf_distill_repair_lr', 0.1)))
        spd = int(getattr(cfg, 'inf_distill_spindle', 0)) and D is not None and D.get('bysl'); qls = []
        for st in range(n):
            sl = sls[rs.randint(len(sls))]; loss = _dw_kl(model, C, sl, rs, 8)
            if spd:
                ql = distill_wake_loss(model, cfg)
                if torch.is_tensor(ql): loss = loss + float(cfg.inf_distill_wake) * ql; qls.append(float(ql.detach()))
            op.zero_grad(); loss.backward(); op.step()
        for p in allp: p.grad = None
        a = {s: float(_dw_kl(model, C, s, rs, 0, grad=False)) for s in sls}
        print(f"  [DISTILLATION, REPAIR REPLAY | visit {vis + 1}] {n} steps on {len(sls)} old slots ({'mlp_out only' if frz else 'all parameters'}): KL to the previous "
              f"sleep's predictions on their stored real sentences {np.mean(list(b.values())):.4f} -> {np.mean(list(a.values())):.4f} | per slot "
              + " ".join(f"{s}:{b[s]:.4f}->{a[s]:.4f}" for s in sls)
              + (f" | SPINDLE: question rows inside the burst, answer loss {np.mean(qls[:10]):.3f} (first 10) -> {np.mean(qls[-10:]):.3f} (last 10)" if qls else "") + f" | {time.time() - t0:.0f}s", flush=True)
    except Exception as e:
        _fail('inference.distill:repair'); print(f"  [DISTILLATION, REPAIR REPLAY] unavailable ({type(e).__name__}: {e})"[:240], flush=True)
    finally:
        for p in frz: p.requires_grad_(True)
        for p, g in zip(allp, g_saved): p.grad = g


def _dw_ever(model, cfg, S_slot, ents, held, D, vis):
    """EVER-TAUGHT LEDGER (readout, 11 Nov): every fact that has ever been in the question pool (and every control fact ever held back) is
    kept with the visit it entered; at each sleep, recall from the trunk in the test wordings over a fixed sample of the ledger (up to
    inf_distill_ever facts, chosen by a hash of the fact so the sample is stable), split by whether the fact is STILL in the pool or has LEFT it
    (crowded out by the memory cap, superseded or retracted) and by age (visits since it entered); with the ledger and pool sizes.
    Recall over the current pool alone can be flattered when the pool keeps the easiest facts."""
    import zlib
    nmax = int(getattr(cfg, 'inf_distill_ever', 256))
    if nmax <= 0: return
    L = model.__dict__.setdefault('_dw_ledger', {})
    now = {repr(e['key']) for e in ents}; nowc = {repr(e['key']) for e in held}
    for grp, es in (('t', ents), ('c', held)):
        for e in es: L.setdefault(repr(e['key']), dict(e=e, v=vis, g=grp))
    if not L: return
    pick = sorted(L, key=lambda k: zlib.crc32(k.encode()))
    tk = [k for k in pick if L[k]['g'] == 't'][:nmax]; ck = [k for k in pick if L[k]['g'] == 'c'][:max(32, nmax // 4)]
    tk1 = [k for k in tk if vis - L[k]['v'] >= 1]                              # entered at an earlier sleep, so trained for at least one visit
    f = lambda x: " | ".join(f"{k_} {v_[0]:.2f} ({v_[1]})" for k_, v_ in x.items() if v_[1]) or "none"
    def grp_(keys, cur):
        out = []
        for nm, sel in (('still in the pool', lambda k: k in cur), ('left the pool', lambda k: k not in cur)):
            ks = [k for k in keys if sel(k)]
            if ks: out.append(f"{nm} ({len(ks)}): {f(_dt_recall(model, S_slot, [L[k]['e'] for k in ks]))}")
        for nm, lo, hi in (('ENTERED AT THIS SLEEP (not yet taught)', 0, 0), ('taught 1 visit', 1, 1), ('2-3 visits', 2, 3), ('4+ visits', 4, 999)):
            ks = [k for k in keys if lo <= vis - L[k]['v'] <= hi]
            if ks: out.append(f"{nm} ({len(ks)}): {f(_dt_recall(model, S_slot, [L[k]['e'] for k in ks]))}")
        return " || ".join(out)
    try:
        nt = sum(1 for v in L.values() if v['g'] == 't'); nc = sum(1 for v in L.values() if v['g'] == 'c')
        print(f"  [DISTILLATION, EVER TAUGHT | visit {vis + 1}] ledger: {nt} facts and conclusions ever taught ({len(now)} in the pool now), {nc} control ever held back "
              f"({len(nowc)} now) | from the trunk, test wordings, sample of {len(tk)} ever in the pool: TAUGHT FOR AT LEAST ONE VISIT ({len(tk1)}) "
              f"{f(_dt_recall(model, S_slot, [L[k]['e'] for k in tk1])) if tk1 else 'none'} || "
              + grp_(tk, now) + f" ||| CONTROL, sample of {len(ck)} ever held back: ALL {f(_dt_recall(model, S_slot, [L[k]['e'] for k in ck]))}", flush=True)
    except Exception as e:
        _fail('inference.distill:ever'); print(f"  [DISTILLATION, EVER TAUGHT] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _dw_conc22(model, cfg, S_, S_slot, ents, held, vis):
    """CONCLUSIONS 2 x 2 (readout, 11 Nov): live conclusions TAUGHT by the question rows vs NEVER TAUGHT (the hashed control fifth), recall
    from the trunk in the held-out wordings with the closed-form edits IN PLACE and SUBTRACTED (the accumulated edit model._cf_E removed
    from blocks[inf_cf_layer].mlp_out for the measurement, as [FROM THE WEIGHTS, FIXED SET]); never-taught conclusions also split by
    whether BOTH their premise facts (A - bridge, bridge - C) are in the taught pool - composition from taught premises. Edits explain
    it if both rows fall to ~0 without them; replay if both survive equally; distillation adds only if the taught row survives better."""
    from platypus.inference.namemem import _nm_layer
    tc = [e for e in ents if e['key'][0] == 'conclusion']; cc = [e for e in held if e['key'][0] == 'conclusion']
    if not tc and not cc: return
    tf = {(e['A'], e['ans']) for e in ents if e['key'][0] == 'fact'}
    br = {}
    for c in S_.get('conc', []):
        if isinstance(c.get('A'), str) and isinstance(c.get('C'), str) and isinstance(c.get('B'), str): br[(c['A'], c['C'])] = c['B']
    def prem(e):
        B = br.get((e['A'], e['ans']))
        return B is not None and ((e['A'], B) in tf or (B, e['A']) in tf) and ((B, e['ans']) in tf or (e['ans'], B) in tf)
    cp = [e for e in cc if prem(e)]; cn = [e for e in cc if not prem(e)]
    E = model.__dict__.get('_cf_E'); mo = _nm_layer(model, cfg)
    g = lambda r: f"{r['conclusions'][0]:.2f} ({r['conclusions'][1]})" if r.get('conclusions', (0, 0))[1] else "-"
    def ask():
        return [g(_dt_recall(model, S_slot, x)) if x else "-" for x in (tc, cc, cp, cn)]
    try:
        a_ = ask(); b_ = None
        if E is not None and mo is not None and tuple(E.shape) == tuple(mo.weight.shape):
            W0 = mo.weight.detach().clone()
            try:
                with torch.no_grad(): mo.weight.copy_((W0.float() - E.float().to(W0.device)).to(W0.dtype))
                b_ = ask()
            finally:
                with torch.no_grad(): mo.weight.copy_(W0)
        nb = b_ if b_ is not None else ["no edits"] * 4
        print(f"  [DISTILLATION, CONCLUSIONS 2x2 | visit {vis + 1}] from the trunk, held-out wordings (n = questions) | edits IN PLACE -> SUBTRACTED: "
              f"TAUGHT {a_[0]} -> {nb[0]} | NEVER TAUGHT {a_[1]} -> {nb[1]} || never taught, BOTH PREMISES TAUGHT {a_[2]} -> {nb[2]} | "
              f"premises not both taught {a_[3]} -> {nb[3]} | conclusions: {len(tc)} taught, {len(cc)} never taught ({len(cp)} with both premises taught)", flush=True)
    except Exception as e:
        _fail('inference.distill:conc22'); print(f"  [DISTILLATION, CONCLUSIONS 2x2] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _dw_pd_probe(model, cfg, S_slot, ents, held, ctx_, vis):
    """SOURCE-IN-CONTEXT PROBE (readout, 11 Nov; inf_distill_pd_probe): does the trunk answer better when the fact's stored source
    sentence comes before the question? (What prompt distillation needs: a teacher better than the student.) Facts only, up to 64 taught
    and 64 never-taught (the control fifth - never trained, so with vs without context is pure reading from context), in a TAUGHT wording
    and a TEST wording (new frame): open-ended greedy answer exact, without -> with the sentence; answer bytes top-1; mean KL(with || without)
    per answer byte (the signal soft targets would carry)."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.jepa import cfg_seq_
    L0 = int(cfg_seq_(model)); rs = np.random.RandomState(int(cfg.seed) + 7777 + vis)
    def pick(es):
        es = [e for e in es if e['key'][0] == 'fact' and repr(e['key']) in ctx_]
        return [es[int(i)] for i in rs.choice(len(es), min(64, len(es)), replace=False)] if es else []
    def one(es, wf):
        r = dict(n=0, ex0=0, ex1=0, b=0, b0=0, b1=0, kl=0.0)
        for e in es:
            q = wf(e).encode('latin-1', 'replace'); a = (e['ans'] + '.').encode('latin-1', 'replace'); cx = ctx_[repr(e['key'])]
            room = L0 - len(q) - len(a) - 1
            if room <= 8: continue
            cx = cx[-room:]
            X, _ = _ws_batch(model, [q + a, cx + q + a])
            with torch.no_grad(): lg = _ws_run(model, X, int(S_slot(e['d']))).float()
            p0 = len(q) - 1; p1 = len(cx) + p0; n_ = len(a)
            if p1 + n_ - 1 >= lg.shape[1]: continue
            z0 = lg[0, p0:p0 + n_]; z1 = lg[1, p1:p1 + n_]; tr = torch.tensor(list(a), device=lg.device)
            t0 = z0.argmax(-1); t1 = z1.argmax(-1); isl = lambda b: 65 <= b <= 90 or 97 <= b <= 122
            r['n'] += 1; r['b'] += n_ - 1
            r['ex0'] += int(bool((t0[:-1] == tr[:-1]).all()) and not isl(int(t0[-1]))); r['ex1'] += int(bool((t1[:-1] == tr[:-1]).all()) and not isl(int(t1[-1])))
            r['b0'] += int((t0[:-1] == tr[:-1]).sum()); r['b1'] += int((t1[:-1] == tr[:-1]).sum())
            l1 = F.log_softmax(z1, -1); r['kl'] += float((l1.exp() * (l1 - F.log_softmax(z0, -1))).sum(-1)[:-1].sum())
        return r
    fmt = lambda r: (f"exact {r['ex0'] / r['n']:.2f} -> {r['ex1'] / r['n']:.2f}, answer bytes {r['b0'] / max(1, r['b']):.2f} -> {r['b1'] / max(1, r['b']):.2f}, KL {r['kl'] / max(1, r['b']):.3f} (n {r['n']})" if r['n'] else "none")
    try:
        tf = lambda e: _DT_FORMS[0].format(A=e['A'], r=e['r']); nf = lambda e: f"It is on record that {e['A']} {e['r']} "
        T, C = pick(ents), pick(held)
        print(f"  [SOURCE IN CONTEXT | visit {vis + 1}] the trunk answers WITHOUT -> WITH the fact's stored source sentence before the question (window {L0}) || "
              f"TAUGHT facts, taught wording: {fmt(one(T, tf))} | test wording: {fmt(one(T, nf))} || NEVER-TAUGHT facts (reading from context alone), "
              f"taught wording: {fmt(one(C, tf))} | test wording: {fmt(one(C, nf))}", flush=True)
    except Exception as e:
        _fail('inference.distill:pdprobe'); print(f"  [SOURCE IN CONTEXT] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


_BRG = {'held': set(), 'anch': set()}


def _dw_bridge(cfg, S_, ents, held, vis):
    """BRIDGE ANCHORING (11 Nov; inf_distill_bridge = N descriptors; after BRACE, NeurIPS 2026): two-hop recall from injected facts fails when
    the bridge entity B is represented differently as the ANSWER of hop 1 (A - B) and as the SUBJECT of hop 2 (B - C); reusing the same
    descriptors of B in both hops' training text aligned it (composition up to 0.78 at 1.7-14B). For each live conclusion's bridge B: up to N
    TAUGHT facts about B whose other name is not a chain partner of B (never A or C of any chain through B, so no row holds both hops of a
    chain), or else stored sentence clips naming B and no partner, fixed per B by a hash; bridges are those of live conclusions AND of
    every chain of two taught facts (the chains the COMPOSITION PROBE asks); every question row with B as answer gets one after the answer (trained bytes), every row with B as
    subject gets one before the question. Never a control fact. The test: [DISTILLATION, CONCLUSIONS 2x2] never-taught conclusions with
    both premises taught, edits subtracted (inf_distill_conc_ctl 1 holds every conclusion back)."""
    import zlib
    n = int(getattr(cfg, 'inf_distill_bridge', 0)); part = {}
    if int(getattr(cfg, 'inf_distill_bridge_syn', 0)):                        # 11 Nov SYNTHETIC, HALF: the bridges of the HELD-OUT chains (inf_kgx_hold: never
        from platypus.inference.probes import inf_probes                      #   concluded, stored, replayed or edited); half of them, by a hash of the name,
        N9 = int(getattr(cfg, 'inf_kgx_hold', 0)); held_b = set()            #   get one fixed INVENTED attribute as descriptor ('B keeps the green ledger.'),
        if N9 > 0:                                                            #   the other half none: anchored vs unanchored held-out chains in one run
            for i9, c9 in enumerate(inf_probes(cfg)):
                if i9 % N9 == N9 - 1:
                    nm9 = list(c9['names'])
                    for k9 in range(1, len(nm9) - 1): held_b.add(nm9[k9])
        adj = ('green', 'silver', 'oak', 'copper', 'amber', 'blue', 'iron', 'linen', 'stone', 'cedar')
        nou = ('ledger', 'lantern', 'compass', 'satchel', 'kettle', 'harp', 'anchor', 'quill', 'clock', 'ribbon')
        anch = {B for B in held_b if zlib.crc32(B.encode('latin-1', 'replace')) % 2 == 0}
        out = {}
        for B in anch:
            h9 = zlib.crc32(('d|' + B).encode('latin-1', 'replace'))
            out[B] = [f"{B} keeps the {adj[h9 % 10]} {nou[(h9 // 10) % 10]}.".encode('latin-1', 'replace')]
        _BRG['held'] = held_b; _BRG['anch'] = anch
        fs = [e for e in ents if e['key'][0] == 'fact']
        h1 = sum(1 for e in fs if e['ans'] in out); h2 = sum(1 for e in fs if e['A'] in out)
        print(f"  [DISTILLATION, BRIDGE | visit {vis + 1}] SYNTHETIC, HALF: {len(held_b)} bridges of held-out chains (every {N9}th chain never concluded), "
              f"{len(anch)} anchored with an invented attribute, {len(held_b) - len(anch)} not | taught facts anchored: {h1} with the bridge as answer, {h2} as subject"
              + (f" | e.g. {sorted(out)[0]}: {out[sorted(out)[0]][0].decode('latin-1')}" if out else ""), flush=True)
        return out
    for c in S_.get('conc', []):
        if c.get('freed') or c.get('retracted'): continue
        if isinstance(c.get('A'), str) and isinstance(c.get('B'), str) and isinstance(c.get('C'), str): part.setdefault(c['B'], set()).update((c['A'], c['C']))
    fs = [e for e in ents if e['key'][0] == 'fact']; out = {}; nsent = 0; nlive = len(part)
    sub = {}
    for e in fs: sub.setdefault(e['A'], set()).add(e['ans'])
    for e in fs:                                                               # ALSO every bridge of a chain of TAUGHT facts (A - B, B - C):
        if e['ans'] in sub:                                                    #   partners are every name that reaches B or that B reaches
            for C in sub[e['ans']]:
                if C != e['A']: part.setdefault(e['ans'], set()).update((e['A'], C))
    real = None; byname = None
    for B, pt in part.items():
        cand = sorted({f"{e['A']} {e['r']} {e['ans']}." for e in fs if (e['A'] == B and e['ans'] not in pt) or (e['ans'] == B and e['A'] not in pt)})
        if not cand:                                                           # FALLBACK: a stored real sentence naming B and no chain partner of B,
            if byname is None:                                                 #   clipped to 48 bytes around B (the local harness's bridges rarely
                import re as _re                                               #   have a third taught fact); one pass over the stored sentences,
                byname = {}; want = set(part)                                  #   indexed by the capitalised words they contain
                for x in S_.get('it', []):
                    if x.get('k') != 'real': continue
                    b9 = x['s']; b9 = bytes(int(v) & 255 for v in b9.tolist()) if hasattr(b9, 'tolist') and not isinstance(b9, (bytes, bytearray)) else (b9.encode('latin-1', 'replace') if isinstance(b9, str) else bytes(b9))
                    t = b9.decode('latin-1')
                    for w in set(_re.findall(r"[A-Z][a-z]+", t)) & want:
                        if len(byname.setdefault(w, [])) < 64: byname[w].append(t)
            bb = []
            for t in byname.get(B, []):
                i9 = t.find(B)
                if i9 < 0 or any(q in t for q in pt): continue
                a9 = max(0, i9 - 12); bb.append(t[a9:a9 + 48].strip())
            cand = sorted(set(bb)); nsent += 1 if cand else 0
        if not cand: continue
        cand.sort(key=lambda t: zlib.crc32((B + '|' + t).encode('latin-1', 'replace')))
        out[B] = [t.encode('latin-1', 'replace') for t in cand[:n]]
    h1 = sum(1 for e in fs if e['ans'] in out); h2 = sum(1 for e in fs if e['A'] in out)
    print(f"  [DISTILLATION, BRIDGE | visit {vis + 1}] {len(part)} bridge names ({nlive} in live conclusions, the rest in chains of taught facts), {len(out)} with a descriptor ({len(out) - nsent} a taught fact about the bridge, "
          f"{nsent} a stored sentence clip; no chain partner; up to {n} each, mean {np.mean([len(v) for v in out.values()]) if out else 0:.2f}) | taught facts anchored: {h1} with the bridge as answer, "
          f"{h2} as subject" + (f" | e.g. {list(out)[0]}: {out[list(out)[0]][0].decode('latin-1')}" if out else ""), flush=True)
    return out


def _dw_ns_probe(model, cfg, S_, S_slot, ents, vslot, oslots, vis):
    """NULL-SPACE PROBE (readout, 11 Nov; inf_distill_ns_probe): could the question rows be confined to directions the old domains do not
    use (AlphaEdit-style null-space projection)? For each block's mlp_out (the weights the question rows write): the covariance of its
    INPUTS on 32 stored real sentences per OLD slot (not the one just visited); the number of input directions holding 90 / 99 / 99.9% of
    that energy (of H); and the share of a question-row gradient (up to 64 taught facts, taught wordings) that lies INSIDE those
    directions - what a hard projection at that cut-off would remove (an isotropic update would lose k / H). Training is not changed."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    sls = [int(s) for s in oslots if int(s) != int(vslot)] if vslot is not None else []
    fs = [e for e in ents if e['key'][0] == 'fact']
    if not sls or not fs: return
    it = S_.get('it', []); real = [x for x in it if x.get('k') == 'real' and 30 <= len(x['s']) <= 200]
    ra = np.random.RandomState(int(cfg.seed) + 9898 + vis); by = {}
    for i in ra.permutation(len(real)):
        x = real[int(i)]; sl = int(S_slot(x['d']))
        if sl in sls and len(by.setdefault(sl, [])) < 32: by[sl].append(bytes(x['s']))
    blocks = list(model.blocks); C = [None] * len(blocks); hs = []; cur = {}
    def mk(j):
        def h(mod, inp, out):
            x = inp[0].detach().float(); m = cur.get('m')
            x = x.reshape(-1, x.shape[-1]) if m is None else x[m[:, :x.shape[1]] > 0]
            c = x.t() @ x; C[j] = c if C[j] is None else C[j] + c
        return h
    allp = list(model.parameters()); g_saved = [p.grad for p in allp]; rq = [p.requires_grad for p in allp]
    try:
        for j, b in enumerate(blocks): hs.append(b.mlp_out.register_forward_hook(mk(j)))
        npos = 0
        for sl, txt in by.items():
            if len(txt) < 4: continue
            X, M = _ws_batch(model, txt); cur['m'] = M[:, :-1]; npos += int(M[:, :-1].sum())
            with torch.no_grad(): _ws_run(model, X, sl)
        for h in hs: h.remove()
        hs = []; cur.clear()
        if npos == 0: return
        rs = np.random.RandomState(int(cfg.seed) + 9899 + vis); pick = [fs[int(i)] for i in rs.choice(len(fs), min(64, len(fs)), replace=False)]
        for p in allp: p.grad = None
        W = [b.mlp_out.weight for b in blocks]
        for w in W: w.requires_grad_(True)
        bys = {}
        for e in pick: bys.setdefault(int(S_slot(e['d'])), []).append(e)
        for sl, es in bys.items():
            rows = [(_DT_FORMS[int(rs.randint(len(_DT_FORMS)))].format(A=e['A'], r=e['r']).encode('latin-1', 'replace'), (e['ans'] + '.').encode('latin-1', 'replace')) for e in es]
            X, _ = _ws_batch(model, [a + b for a, b in rows]); lg = _ws_run(model, X, sl, grad_=True); loss = 0.0
            for r9, (a, b) in enumerate(rows):
                p0 = len(a) - 1; n_ = min(len(b), lg.shape[1] - p0)
                if n_ > 0: loss = loss + F.cross_entropy(lg[r9, p0:p0 + n_].float(), X[r9, p0 + 1:p0 + 1 + n_], reduction='sum')
            if torch.is_tensor(loss): loss.backward()
        res = []
        for j, w in enumerate(W):
            if w.grad is None or C[j] is None: continue
            G = w.grad.detach().float(); ev, V = torch.linalg.eigh(C[j].double()); ev = ev.flip(0).clamp_min(0); V = V.flip(1).float()
            cs = torch.cumsum(ev, 0) / ev.sum().clamp_min(1e-12); H = int(ev.numel()); gn = float((G * G).sum()) + 1e-30; r = []
            for q in (0.9, 0.99, 0.999):
                k = int((cs < q).sum()) + 1; GU = G @ V[:, :k]; r.append((k, float((GU * GU).sum()) / gn))
            res.append((j, H, r))
        if not res: return
        fmt = lambda r: " / ".join(f"{k}" for k, _ in r); fs_ = lambda r: " / ".join(f"{v:.2f}" for _, v in r)
        mean = [np.mean([x[2][i][1] for x in res]) for i in range(3)]; iso = [np.mean([x[2][i][0] / x[1] for x in res]) for i in range(3)]
        print(f"  [NULL SPACE PROBE | visit {vis + 1}] mlp_out inputs on old slots {sls} ({npos} byte positions) || per block: input directions holding 90 / 99 / 99.9% "
              f"of the old-domain energy (of H) -> share of a question-row gradient ({len(pick)} taught facts) INSIDE them: "
              + " | ".join(f"block {j}: {fmt(r)} of {H} -> {fs_(r)}" for j, H, r in res)
              + f" || MEAN share inside {mean[0]:.2f} / {mean[1]:.2f} / {mean[2]:.2f} (an isotropic update: {iso[0]:.2f} / {iso[1]:.2f} / {iso[2]:.2f}); "
              f"a hard projection at that cut-off keeps {1 - mean[0]:.2f} / {1 - mean[1]:.2f} / {1 - mean[2]:.2f} of the fact update", flush=True)
    except Exception as e:
        _fail('inference.distill:nsprobe'); print(f"  [NULL SPACE PROBE] unavailable ({type(e).__name__}: {e})"[:240], flush=True)
    finally:
        for h in hs: h.remove()
        for p, g, q in zip(allp, g_saved, rq): p.grad = g; p.requires_grad_(q)


def _fu_init(model, cfg):
    """FACT UNITS (11 Nov; inf_distill_fu = units added per block at each sleep; neurogenesis): a reserve of inf_distill_fu_max units beside each
    block's MLP, none active at first. Unit j: u_j = relu(g_j (cos(hn, K_j) - tau)), output V_j (zero at birth: no disruption). K_j is fixed
    at birth to the mean normalised MLP input at the answer positions of one fact's question (three taught wordings) - the unit fires on
    that fact's context and, by the cosine threshold, little elsewhere; V and g are trained by the question rows ONLY (the trunk's own
    weights take no question gradient in this mode). Kept outside model.parameters(): the main optimiser never sees them."""
    from platypus.layers import _FU
    if model.__dict__.get('_fu') is not None: return model.__dict__['_fu']
    dev = model.embed.weight.device; fm = int(getattr(cfg, 'inf_distill_fu_max', 1024)); g0 = float(getattr(cfg, 'inf_distill_fu_g', 4.0))
    P = {}
    for b in model.blocks:
        d = int(b.d_model)
        P[id(b)] = dict(K=torch.zeros(fm, d, device=dev), g=torch.full((fm,), g0, device=dev), V=torch.zeros(fm, d, device=dev), n=0,
                        mu=torch.zeros(d, device=dev), t=torch.full((fm,), float(getattr(cfg, 'inf_distill_fu_tau', 0.5)), device=dev), mu_set=False)
    _FU['P'] = P; _FU['on'] = True; _FU['tau'] = float(getattr(cfg, 'inf_distill_fu_tau', 0.5))
    ts = [t for v in P.values() for t in (v['V'], v['g'])]
    st = dict(P=P, map={}, opt=torch.optim.Adam(ts, lr=float(cfg.lr) * float(getattr(cfg, 'inf_distill_fu_lr', 3.0))), steps=0, ql=[])
    model.__dict__['_fu'] = st
    return st


def _fu_old_sents(cfg, S_, S_slot, sls, seed, n=32):
    it = S_.get('it', []); real = [x for x in it if x.get('k') == 'real' and 30 <= len(x['s']) <= 200]
    ra = np.random.RandomState(seed); by = {}
    for i in ra.permutation(len(real)):
        x = real[int(i)]; sl = int(S_slot(x['d']))
        if sl in sls and len(by.setdefault(sl, [])) < n: by[sl].append(bytes(x['s']))
    return by


def _fu_sleep(model, cfg, S_, S_slot, ents, held, vslot, oslots, vis):
    """FACT UNITS at a sleep: report last visit (question steps, answer loss, firing on OLD-DOMAIN text vs on taught questions and the
    never-taught control's questions), then give each new taught fact (no unit yet; up to inf_distill_fu per block) its own unit"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.layers import _FU
    st = _fu_init(model, cfg); P = st['P']; blocks = list(model.blocks); fm = int(getattr(cfg, 'inf_distill_fu_max', 1024))
    def fire(groups):
        _FU['st'] = {}
        try:
            for sl, txt in groups:
                if not txt: continue
                X, _ = _ws_batch(model, txt)
                with torch.no_grad(): _ws_run(model, X, sl)
            r = [v for v in _FU['st'].values()]
        finally: _FU['st'] = None
        if not r: return None
        a = sum(x[0] for x in r) / max(1.0, sum(x[2] for x in r)); m = sum(x[1] for x in r) / max(1.0, sum(x[2] for x in r))
        return a, m
    try:
        n0 = P[id(blocks[0])]['n']
        if n0 > 0:
            sls = [int(s) for s in oslots if vslot is None or int(s) != int(vslot)]
            old = fire(list(_fu_old_sents(cfg, S_, S_slot, sls, int(cfg.seed) + 7171 + vis).items())) if sls else None
            vis_ = fire(list(_fu_old_sents(cfg, S_, S_slot, [int(vslot)], int(cfg.seed) + 7172 + vis).items())) if vslot is not None else None
            tq = [e for e in ents if repr(e['key']) in st['map']][:64]; nf = lambda e: f"It is on record that {e['A']} {e['r']} "
            byq = lambda es, wf: [(int(S_slot(e['d'])), [(wf(e) + e['ans'] + '.').encode('latin-1', 'replace')]) for e in es]
            q1 = fire(byq(tq, lambda e: _DT_FORMS[0].format(A=e['A'], r=e['r']))); q2 = fire(byq(tq, nf))
            hq = fire(byq([e for e in held if e['key'][0] == 'fact'][:64], nf))
            fmt = lambda r: f"{r[0]:.3f} of positions (mean drive {r[1]:.4f})" if r else "-"
            ql = st['ql']
            print(f"  [FACT UNITS | visit {vis + 1}] {n0} units per block (cap {fm}), {len(st['map'])} facts with a unit | last visit: {st['steps']} question steps "
                  f"(fact units only; the trunk takes no question gradient), answer loss {np.mean(ql[:20]) if ql else float('nan'):.3f} (first 20) -> {np.mean(ql[-20:]) if ql else float('nan'):.3f} (last 20) || "
                  f"ANY UNIT FIRING: old-domain text {fmt(old)} | the visited domain's text {fmt(vis_)} | taught facts' questions, taught wording {fmt(q1)}, TEST wording {fmt(q2)} | "
                  f"never-taught facts' questions {fmt(hq)} || |V| mean {float(torch.stack([P[id(b)]['V'][:n0].norm(dim=-1).mean() for b in blocks]).mean()):.3f}", flush=True)
        st['steps'] = 0; st['ql'] = []
        new = [e for e in ents if e['key'][0] == 'fact' and repr(e['key']) not in st['map']]
        k = min(int(getattr(cfg, 'inf_distill_fu', 0)), fm - P[id(blocks[0])]['n'], len(new))
        if k <= 0: return
        import zlib
        new.sort(key=lambda e: zlib.crc32(repr(e['key']).encode()))
        new = new[:k]; acc = {id(b): [] for b in blocks}
        real = _fu_old_sents(cfg, S_, S_slot, set(int(S_slot(x['d'])) for x in S_.get('it', [])[:20000] if x.get('k') == 'real'), int(cfg.seed) + 7373 + vis, n=16)
        rcap = {id(b): [] for b in blocks}                                     # MLP inputs on ordinary stored text (centring and thresholds)
        for sl, txt in real.items():
            if not txt: continue
            X, M = _ws_batch(model, txt); _FU['cap'] = {}
            try:
                with torch.no_grad(): _ws_run(model, X, sl)
                cap = dict(_FU['cap'])
            finally: _FU['cap'] = None
            m9 = M[:, :-1] > 0
            for b in blocks:
                h = cap.get(id(b))
                if h is not None: rcap[id(b)].append(h[m9[:, :h.shape[1]]].float())
        for b in blocks:                                                       #   CENTRE once, at the first births: the MLP inputs share a large common
            Pb = P[id(b)]                                                      #   direction, so raw cosines fire everywhere (first local run: 0.36-0.48 of text)
            if not Pb['mu_set'] and rcap[id(b)]:
                Pb['mu'] = torch.cat(rcap[id(b)]).mean(0); Pb['mu_set'] = True
        for e in new:
            txt = [(fm_.format(A=e['A'], r=e['r']) + e['ans'] + '.').encode('latin-1', 'replace') for fm_ in _DT_FORMS[:3]]
            pl = [len(fm_.format(A=e['A'], r=e['r']).encode('latin-1', 'replace')) for fm_ in _DT_FORMS[:3]]
            X, _ = _ws_batch(model, txt); _FU['cap'] = {}
            try:
                with torch.no_grad(): _ws_run(model, X, int(S_slot(e['d'])))
                cap = dict(_FU['cap'])
            finally: _FU['cap'] = None
            na = len(e['ans'])
            for b in blocks:
                h = cap.get(id(b))
                if h is None: continue
                rows = []
                for r9, p0 in enumerate(pl):
                    seg = h[r9, p0 - 1:min(p0 - 1 + na, h.shape[1])].float() - P[id(b)]['mu']
                    if seg.shape[0]: rows.append(F.normalize(seg, dim=-1).mean(0))
                acc[id(b)].append(F.normalize(torch.stack(rows).mean(0), dim=-1) if rows else None)
        q9 = float(getattr(cfg, 'inf_distill_fu_q', 0.99)); tmin = float(getattr(cfg, 'inf_distill_fu_tau', 0.5)); tl9 = []
        for b in blocks:                                                       # PER-UNIT THRESHOLD: the q-quantile of the unit's cosine on ordinary stored
            Pb = P[id(b)]; j0 = Pb['n']                                        #   text (at least tau), so at birth it fires on at most 1 - q of text positions
            R9 = F.normalize(torch.cat(rcap[id(b)]) - Pb['mu'], dim=-1) if rcap[id(b)] else None
            for i, kv in enumerate(acc[id(b)]):
                if kv is None: continue
                Pb['K'][j0 + i] = kv; t9 = tmin
                if R9 is not None and R9.shape[0] > 50: t9 = max(tmin, float(torch.quantile((R9 @ kv).float(), q9)))
                Pb['t'][j0 + i] = t9; tl9.append(t9)
            Pb['n'] = j0 + len(new)
        for i, e in enumerate(new): st['map'][repr(e['key'])] = P[id(blocks[0])]['n'] - len(new) + i
        print(f"  [FACT UNITS | visit {vis + 1}] {len(new)} new units per block for {len(new)} new taught facts (keys from three taught wordings' answer positions); "
              f"{P[id(blocks[0])]['n']} active of {fm} | centred inputs, per-unit thresholds at the {q9:.2f} quantile of cosine on ordinary text: mean {np.mean(tl9) if tl9 else float('nan'):.3f}", flush=True)
    except Exception as e:
        _fail('inference.distill:fu'); print(f"  [FACT UNITS] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _dw_comp_probe(model, cfg, S_, S_slot, ents, held, D, vis):
    """COMPOSITION PROBE (readout, 11 Nov; inf_distill_comp_probe = N): two-fact chains built from the TAUGHT facts themselves - A r1 B and
    B r2 C, both in last visit's question pool (taught for at least one visit), A != C, no live conclusion for A-C or C-A (so never
    edited, replayed or asked) and no stored fact linking A and C directly - asked 'A is connected to' in the held-out conclusion
    wordings. Up to N chains; with the trunk's recall of the two premises in the test wordings, and composition among chains whose
    premises it answers both (the only chains it could compose). The same for chains of never-taught (control) facts."""
    import zlib
    n = int(getattr(cfg, 'inf_distill_comp_probe', 0))
    if not n or not D or not D.get('bysl'): return
    if _BRG['held']: n = max(n, 256)                                           # held-out chains: ask them all
    try:
        prev = {rw[3] for pool in D['bysl'].values() for rw in pool}
        live = set()
        for c in S_.get('conc', []):
            if not c.get('freed') and not c.get('retracted') and isinstance(c.get('A'), str) and isinstance(c.get('C'), str): live |= {(c['A'], c['C']), (c['C'], c['A'])}
        allf = [e for e in ents + held if e['key'][0] == 'fact']; direct = {(e['A'], e['ans']) for e in allf} | {(e['ans'], e['A']) for e in allf}
        def chains(fs):
            byA = {}
            for e in fs: byA.setdefault(e['A'], []).append(e)
            out = []
            for e1 in fs:
                for e2 in byA.get(e1['ans'], []):
                    A, C = e1['A'], e2['ans']
                    if A == C or (A, C) in live or (A, C) in direct: continue
                    out.append((e1, e2))
            out.sort(key=lambda p: zlib.crc32((p[0]['A'] + '|' + p[0]['ans'] + '|' + p[1]['ans']).encode('latin-1', 'replace')))
            return out[:n]
        def run(chs):
            if not chs: return None
            q = [dict(key=('conclusion', e1['A'], 'is connected to', e2['ans']), A=e1['A'], r='is connected to', ans=e2['ans'], d=e1['d']) for e1, e2 in chs]
            comp = [_dt_recall(model, S_slot, [x])['conclusions'] for x in q]
            prem = [(_dt_recall(model, S_slot, [e1])['facts'], _dt_recall(model, S_slot, [e2])['facts']) for e1, e2 in chs]
            ok = [i for i, (a, b) in enumerate(prem) if a[1] and b[1] and a[0] >= 0.5 and b[0] >= 0.5]
            c_all = float(np.nanmean([c[0] for c in comp])) if comp else float('nan')
            c_ok = float(np.nanmean([comp[i][0] for i in ok])) if ok else float('nan')
            return len(chs), len(ok), c_all, c_ok
        T = chains([e for e in ents if e['key'][0] == 'fact' and repr(e['key']) in prev]); H = chains([e for e in held if e['key'][0] == 'fact'])
        rt, rh = run(T), run(H)
        f = lambda r: (f"{r[0]} chains, both premises answered in a test wording {r[1]} | composed (held-out wordings) ALL {r[2]:.2f}, among those with both premises answered "
                       + (f"{r[3]:.2f}" if r[1] else "-")) if r else "none"
        xtra = ""
        if _BRG['held']:
            ta = [p for p in T if p[0]['ans'] in _BRG['anch']]; tu = [p for p in T if p[0]['ans'] in _BRG['held'] and p[0]['ans'] not in _BRG['anch']]
            xtra = f" || HELD-OUT CHAINS, bridge ANCHORED (invented attribute): {f(run(ta))} | bridge NOT anchored: {f(run(tu))}"
        print(f"  [COMPOSITION PROBE | visit {vis + 1}] 'A is connected to C' for chains A-B, B-C of facts, no conclusion or direct fact for A-C (never edited, replayed or asked) || "
              f"TAUGHT premises: {f(rt)} || NEVER-TAUGHT premises: {f(rh)}" + xtra, flush=True)
    except Exception as e:
        _fail('inference.distill:comp'); print(f"  [COMPOSITION PROBE] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _dw_latent_chain(model, cfg, S_, S_slot, ents, held, D, vis):
    """LATENT CHAINING (readout, 11 Nov; inf_distill_lchain = training steps): can a small JEPA-style predictor over the trunk's own name codes do
    rule-free inference? Entity code: the last block's output mean-pooled over the name in 'About NAME.' (frozen, centred, normalised).
    P(e_A, r) -> e_B: an MLP with a learned relation embedding, trained by InfoNCE against every entity code on the TAUGHT facts (one-hop only,
    never a chain). Q(e_A, r1, r2) -> e_C: the same, trained on the chains the SYSTEM ITSELF concluded (live conclusions with both premise facts
    found) - composition learned from examples, no rule. Tested on chains of taught facts with NO conclusion (never concluded, stored,
    replayed or edited; with inf_kgx_hold the held-out chains): the true C among 20 candidate names (chance 0.05), by P twice (chaining
    through the predicted bridge) and by Q in one step; and P on held-back (never-taught) facts as a baseline. Training is not changed."""
    import zlib
    from platypus.inference.closed_form import _ws_batch, _ws_run
    n_st = int(getattr(cfg, 'inf_distill_lchain', 0))
    if not n_st: return
    try:
        fs = [e for e in ents if e['key'][0] == 'fact']; hf = [e for e in held if e['key'][0] == 'fact']
        if len(fs) < 16: return
        names = sorted({e['A'] for e in fs + hf} | {e['ans'] for e in fs + hf}); ix = {n: i for i, n in enumerate(names)}
        rels = sorted({e['r'] for e in fs + hf}); rx = {r: i for i, r in enumerate(rels)}
        dev = model.embed.weight.device; cap = {}
        h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
        E = []
        try:
            for i0 in range(0, len(names), 64):
                chunk = names[i0:i0 + 64]; txt = [f"About {n}.".encode('latin-1', 'replace') for n in chunk]
                X, _ = _ws_batch(model, txt)
                with torch.no_grad(): _ws_run(model, X, 0)
                h = cap['h'].float()
                for j, n in enumerate(chunk):
                    E.append(h[j, 5:5 + len(n.encode('latin-1', 'replace'))].mean(0))
        finally: h9.remove()
        E = torch.stack(E); E = F.normalize(E - E.mean(0), dim=-1); d = E.shape[1]
        g = torch.Generator(device='cpu').manual_seed(int(cfg.seed) + 4242 + vis)
        def mlp(k_in):
            return torch.nn.Sequential(torch.nn.Linear(k_in, 512), torch.nn.GELU(), torch.nn.Linear(512, d)).to(dev)
        def train(net, emb, X_idx, R_idx, Y_idx):
            opt = torch.optim.Adam(list(net.parameters()) + list(emb.parameters()), lr=1e-3)
            n = len(Y_idx); Xi = torch.tensor(X_idx, device=dev); Ri = torch.tensor(R_idx, device=dev); Yi = torch.tensor(Y_idx, device=dev)
            for st in range(n_st):
                b = torch.randint(0, n, (min(256, n),), generator=g).to(dev)
                z = F.normalize(net(torch.cat([E[Xi[b]], emb(Ri[b]).flatten(1)], -1)), dim=-1)
                loss = F.cross_entropy(z @ E.t() / 0.05, Yi[b]); opt.zero_grad(); loss.backward(); opt.step()
            return float(loss)
        def rank(z, true, rs):                                                 # true among 20 candidates (19 random other names)
            cand = [true] + [int(c) for c in rs.choice([i for i in range(len(names)) if i != true], min(19, len(names) - 1), replace=False)]
            sc = (F.normalize(z, dim=-1) @ E[cand].t()); return int(sc.argmax()) == 0
        torch.manual_seed(int(cfg.seed) + 4343 + vis)
        P = mlp(2 * d); Pe = torch.nn.Embedding(len(rels), d).to(dev)
        lp = train(P, Pe, [ix[e['A']] for e in fs], [[rx[e['r']]] for e in fs], [ix[e['ans']] for e in fs])
        rs = np.random.RandomState(int(cfg.seed) + 4444 + vis)
        with torch.no_grad():
            pz = lambda a, r: P(torch.cat([E[a][None], Pe(torch.tensor([[r]], device=dev)).flatten(1)], -1))[0]
            one = np.mean([rank(pz(ix[e['A']], rx[e['r']]), ix[e['ans']], rs) for e in fs[:256]])
            base = np.mean([rank(pz(ix[e['A']], rx[e['r']]), ix[e['ans']], rs) for e in hf[:256]]) if hf else float('nan')
        # chains: taught facts, no live conclusion, no direct fact (as the composition probe)
        prev = {rw[3] for pool in D['bysl'].values() for rw in pool} if D and D.get('bysl') else {repr(e['key']) for e in fs}
        live = set()
        for c in S_.get('conc', []):
            if not c.get('freed') and not c.get('retracted') and isinstance(c.get('A'), str) and isinstance(c.get('C'), str): live |= {(c['A'], c['C']), (c['C'], c['A'])}
        direct = {(e['A'], e['ans']) for e in fs + hf} | {(e['ans'], e['A']) for e in fs + hf}
        tf = [e for e in fs if repr(e['key']) in prev]; byA = {}
        for e in tf: byA.setdefault(e['A'], []).append(e)
        test = [(e1, e2) for e1 in tf for e2 in byA.get(e1['ans'], []) if e1['A'] != e2['ans'] and (e1['A'], e2['ans']) not in live and (e1['A'], e2['ans']) not in direct]
        allf = {}
        for e in fs + hf: allf.setdefault(e['A'], []).append(e)
        trc = []                                                               # the system's own concluded chains, with their premise facts
        for c in S_.get('conc', []):
            if c.get('freed') or c.get('retracted') or not all(isinstance(c.get(k), str) for k in ('A', 'B', 'C')): continue
            e1 = next((e for e in allf.get(c['A'], []) if e['ans'] == c['B']), None); e2 = next((e for e in allf.get(c['B'], []) if e['ans'] == c['C']), None)
            if e1 is not None and e2 is not None and c['C'] in ix: trc.append((e1, e2))
        res = {}
        with torch.no_grad():
            if test:
                pp = [rank(pz(int((F.normalize(pz(ix[a['A']], rx[a['r']]), dim=-1) @ E.t()).argmax()), rx[b['r']]), ix[b['ans']], rs) for a, b in test[:256]]
                hop1 = [rank(pz(ix[a['A']], rx[a['r']]), ix[a['ans']], rs) and rank(pz(ix[b['A']], rx[b['r']]), ix[b['ans']], rs) for a, b in test[:256]]
                res['pp'] = (np.mean(pp), len(pp), np.mean([x for x, h in zip(pp, hop1) if h]) if any(hop1) else float('nan'), int(sum(hop1)))
        lq = float('nan')
        if test and len(trc) >= 8:
            Q = mlp(3 * d); Qe = torch.nn.Embedding(len(rels), d).to(dev)
            lq = train(Q, Qe, [ix[a['A']] for a, b in trc], [[rx[a['r']], rx[b['r']]] for a, b in trc], [ix[b['ans']] for a, b in trc])
            with torch.no_grad():
                qz = lambda a, r1, r2: Q(torch.cat([E[a][None], Qe(torch.tensor([[r1, r2]], device=dev)).flatten(1)], -1))[0]
                q_tr = np.mean([rank(qz(ix[a['A']], rx[a['r']], rx[b['r']]), ix[b['ans']], rs) for a, b in trc[:256]])
                q_te = [rank(qz(ix[a['A']], rx[a['r']], rx[b['r']]), ix[b['ans']], rs) for a, b in test[:256]]
                res['q'] = (q_tr, np.mean(q_te), len(q_te))
        def split(sel):
            if not _BRG['held'] or not test: return ""
            out = []
            for nm9, keep in (('ANCHORED', lambda a: a['ans'] in _BRG['anch']), ('NOT anchored', lambda a: a['ans'] in _BRG['held'] and a['ans'] not in _BRG['anch'])):
                tt = [(a, b) for a, b in test if keep(a)]
                if tt:
                    with torch.no_grad():
                        v = [rank(pz(int((F.normalize(pz(ix[a['A']], rx[a['r']]), dim=-1) @ E.t()).argmax()), rx[b['r']]), ix[b['ans']], rs) for a, b in tt]
                    out.append(f"{nm9} {np.mean(v):.2f} (n {len(v)})")
            return (" || held-out chains, P twice: " + " | ".join(out)) if out else ""
        def _extra():                                                          # 19 Dec: the first SNAP among every name (exact bridge), and
            if not test: return ""                                             #   STRUCTURE TRANSFER - chains in PURE families (no composite planted
            with torch.no_grad():                                              #   in the family: nothing there shows the composition)
                sn = [int((F.normalize(pz(ix[a['A']], rx[a['r']]), dim=-1) @ E.t()).argmax()) == ix[a['ans']] for a, b in test[:256]]
            o = f" || FIRST SNAP exact bridge among all {len(names)} names {np.mean(sn):.2f} (n {len(sn)})"
            try:
                from platypus.inference.probes import inf_rule_world
                P9 = (inf_rule_world(cfg).get('pure') or set()) if float(getattr(cfg, 'inf_rule_world_pure', 0.0)) > 0 else set()
            except Exception: P9 = set()
            if P9:
                tp = [(a, b) for a, b in test if a['A'] in P9]; to = [(a, b) for a, b in test if a['A'] not in P9]
                def pt(tt):
                    if not tt: return "n/a (n 0)"
                    with torch.no_grad():
                        v = [rank(pz(int((F.normalize(pz(ix[a['A']], rx[a['r']]), dim=-1) @ E.t()).argmax()), rx[b['r']]), ix[b['ans']], rs) for a, b in tt[:256]]
                    return f"{np.mean(v):.2f} (n {len(v)})"
                o += f" || STRUCTURE TRANSFER, P twice: PURE families (no composite planted) {pt(tp)} vs other families {pt(to)}"
            return o
        pp = res.get('pp'); q = res.get('q')
        print(f"  [LATENT CHAINING | visit {vis + 1}] trunk name codes (last block, centred) for {len(names)} names, {len(rels)} relations; true C among 20 names (chance 0.05) || "
              f"P(e_A, r) -> e_B trained on {len(fs)} taught facts ({n_st} steps, loss {lp:.2f}): one-hop on them {one:.2f} | on never-taught facts {base:.2f} || "
              f"CHAINS with no conclusion ({len(test)}): P twice {pp[0]:.2f} (n {pp[1]}), among chains whose both hops P gets right {pp[2]:.2f} (n {pp[3]})" if pp else
              f"  [LATENT CHAINING | visit {vis + 1}] {len(names)} names, P one-hop {one:.2f} on taught facts, {base:.2f} never taught || no test chains", end="", flush=True)
        if pp:
            print((f" || Q(e_A, r1, r2) -> e_C trained on {len(trc)} chains the system concluded (loss {lq:.2f}): on them {q[0]:.2f} | on the unconcluded chains {q[1]:.2f} (n {q[2]})" if q else
                   f" || Q: too few concluded chains ({len(trc)})") + split(None) + _extra(), flush=True)
        else: print("", flush=True)
    except Exception as e:
        _fail('inference.distill:lchain'); print(f"  [LATENT CHAINING] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _dw_rollout(model, cfg, S_, S_slot, ents, held, D, vis):
    """ROLLOUT ROUTE (19 Dec kra153; inf_rollout = predictor training steps; an answer route evaluated each sleep - nothing written).
    Inference as prediction: a predictor P(e_A, r) -> e_B over the trunk's name codes ('About NAME.', last block, centred), trained on ONE-HOP
    taught facts only. A two-hop question (A, r1, r2) is answered by ROLLING OUT: hop 1, SNAP to the nearest candidate name, hop 2, snap.
    Candidates are NARROWED to names recorded as answers of that relation (the first snap's measured weak point). The route answers only
    when the rollout is confident: p(bridge) x p(answer) >= inf_rollout_gate (softmax over the candidates, temperature 0.05); a 3-bridge
    marginal is reported beside the greedy path. Tested on chains of taught facts with no conclusion (as LATENT CHAINING), split by pure
    families (structure transfer), and on NEVER-READ families (unvisited domains: the gate should stay shut)."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    from platypus.inference.probes import inf_rule_world
    n_st = int(getattr(cfg, 'inf_rollout', 0))
    if not n_st: return
    try:
        fs = [e for e in ents if e['key'][0] == 'fact']; hf = [e for e in held if e['key'][0] == 'fact']
        if len(fs) < 16: return
        W = inf_rule_world(cfg); seen = {int(k) for k in (model.__dict__.get('_t2s') or {}).keys()}
        unread = sorted({l for (d, sent, k, l, C) in W.get('held', []) if int(d) not in seen})[:150]
        names = sorted({e['A'] for e in fs + hf} | {e['ans'] for e in fs + hf}); NR = [n for n in unread if n not in set(names)]
        allnm = names + NR; ix = {n: i for i, n in enumerate(allnm)}
        if not int(getattr(cfg, 'inf_rollout_diag', 1)):                            # 21 Dec kra162g LEAN SLEEP: readouts skipped; the episodic memory is still
            t9 = time.time(); bo9 = ''                                               #   built (persist mode only, no readouts) for the next wake's step-2 rows
            if int(getattr(cfg, 'inf_epi', 0)) and int(getattr(cfg, 'inf_distill_read_recall_on', 0)):
                from platypus.inference.epimem import epi_readout
                cfg9 = copy.copy(cfg); setattr(cfg9, 'inf_epi_write', str(getattr(cfg, 'inf_epi_persist_mode', 'names'))); setattr(cfg9, '_epi_build_only', 1)
                epi_readout(model, cfg9, S_, fs, hf, NR, vis); bo9 = '; episodic memory built for the next wake (no readouts)'
            print(f"  [LEAN SLEEP | visit {vis + 1}] (inf_rollout_diag 0) rollout route and generalisation diagnostic skipped{bo9} [{time.time() - t9:.0f}s]", flush=True)
            return
        rels = sorted({e['r'] for e in fs + hf}); rx = {r: i for i, r in enumerate(rels)}
        dev = model.embed.weight.device; cap = {}
        h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
        E = []
        try:
            for i0 in range(0, len(allnm), 64):
                chunk = allnm[i0:i0 + 64]; X, _ = _ws_batch(model, [f"About {n}.".encode('latin-1', 'replace') for n in chunk])
                with torch.no_grad(): _ws_run(model, X, 0)
                h = cap['h'].float()
                for j, n in enumerate(chunk): E.append(h[j, 5:5 + len(n.encode('latin-1', 'replace'))].mean(0))   # as LATENT CHAINING
        finally: h9.remove()
        E = torch.stack(E); E = F.normalize(E - E[:len(names)].mean(0), dim=-1); d = E.shape[1]
        g = torch.Generator(device='cpu').manual_seed(int(cfg.seed) + 5151 + vis); torch.manual_seed(int(cfg.seed) + 5252 + vis)
        P = torch.nn.Sequential(torch.nn.Linear(2 * d, 512), torch.nn.GELU(), torch.nn.Linear(512, d)).to(dev); Pe = torch.nn.Embedding(len(rels), d).to(dev)
        opt = torch.optim.Adam(list(P.parameters()) + list(Pe.parameters()), lr=1e-3)
        Xi = torch.tensor([ix[e['A']] for e in fs], device=dev); Ri = torch.tensor([rx[e['r']] for e in fs], device=dev); Yi = torch.tensor([ix[e['ans']] for e in fs], device=dev)
        EN = E[:len(names)]
        objs = {}
        for e in fs + hf: objs.setdefault(e['r'], set()).add(ix[e['ans']])
        objs = {r: torch.tensor(sorted(v), device=dev) for r, v in objs.items()}
        narrow = int(getattr(cfg, 'inf_rollout_narrow_train', 0))                    # 19 Dec kra154: train on the same narrowed candidates as the test
        if narrow:
            Mk = torch.full((len(rels), len(names)), float('-inf'), device=dev)
            for r, c in objs.items(): Mk[rx[r], c] = 0.0
        n_max = max(n_st, int(getattr(cfg, 'inf_rollout_max', 0))); stop = float(getattr(cfg, 'inf_rollout_stop', 0.0)); ema_l = None; st = 0
        for st in range(n_max):                                                      # kra154: at least n_st steps, then until the loss is low (cap n_max)
            b = torch.randint(0, len(fs), (min(256, len(fs)),), generator=g).to(dev)
            z = F.normalize(P(torch.cat([E[Xi[b]], Pe(Ri[b])], -1)), dim=-1)
            lg = z @ EN.t() / 0.05
            if narrow: lg = lg + Mk[Ri[b]]
            loss = F.cross_entropy(lg, Yi[b]); opt.zero_grad(); loss.backward(); opt.step()
            ema_l = float(loss.detach()) if ema_l is None else 0.9 * ema_l + 0.1 * float(loss.detach())
            if st + 1 >= n_st and stop > 0 and ema_l < stop: break
        n_done = st + 1
        def hop(a, r, k=1):                                                   # -> [(candidate index, prob)] top k among r's recorded answers
            c = objs.get(r)
            if c is None or len(c) == 0: return []
            with torch.no_grad():
                z = F.normalize(P(torch.cat([E[a][None], Pe(torch.tensor([rx[r]], device=dev))], -1))[0], dim=-1)
                pr = torch.softmax((E[c] @ z) / 0.05, 0); v, i = pr.topk(min(k, len(c)))
            return [(int(c[j]), float(p)) for p, j in zip(v.tolist(), i.tolist())]
        def acc1(rows):                                                       # kra154: one-hop accuracy among the relation's recorded answers
            ok = [h[0][0] == ix[e['ans']] for e in rows for h in [hop(ix[e['A']], e['r'], 1)] if h]
            return f"{np.mean(ok):.2f} (n {len(ok)})" if ok else "n/a"
        one_hop = f"ONE HOP right: taught {acc1(fs[:400])} | held back {acc1([e for e in hf if e['A'] in ix and e['ans'] in ix and e['r'] in rx][:400])}"
        rc9 = int(model.__dict__.get('_rctx_n', 0)); model.__dict__['_rctx_n'] = rc9 + 1   # kra187: every Nth full sleep (readout only)
        if int(getattr(cfg, 'inf_rollout_ctx', 0)) and rc9 % max(1, int(getattr(cfg, 'inf_rollout_ctx_every', 1))) == 0:   # kra157 (its own failure does not stop the rollout readout)
            try: _dw_rollout_ctx(model, cfg, S_, fs, hf, names, ix, rels, rx, E, objs, n_st, n_max, stop, vis)
            except Exception as e7: _fail('inference.distill:rollout_ctx'); print(f"  [GENERALISATION DIAGNOSTIC] unavailable ({type(e7).__name__}: {e7})"[:240], flush=True)
        subj = {}                                                             # kra155: names recorded as subjects of each relation (as the candidates are its recorded answers)
        for e in fs: subj.setdefault(e['r'], set()).add(ix[e['A']])
        sg = int(getattr(cfg, 'inf_rollout_subj', 0))
        def roll(a, r1, r2):                                                 # greedy path and a 3-bridge marginal
            b1 = hop(a, r1, 3)
            if not b1: return None
            c1 = hop(b1[0][0], r2, 1)
            if not c1: return None
            mg = {}
            for bi, pb in b1:
                for ci, pc in hop(bi, r2, 3): mg[ci] = mg.get(ci, 0.0) + pb * pc
            cm = max(mg.items(), key=lambda t: t[1]) if mg else (c1[0][0], 0.0)
            mgn = b1[0][1] - (b1[1][1] if len(b1) > 1 else 0.0)              # kra154: first-hop margin over the runner-up
            sok = (a in subj.get(r1, ())) and (b1[0][0] in subj.get(r2, ()))  # kra155: each hop starts from a name recorded as that relation's subject
            return b1[0][0], c1[0][0], b1[0][1] * c1[0][1], cm[0], cm[1], mgn, sok
        prev = {rw[3] for pool in D['bysl'].values() for rw in pool} if D and D.get('bysl') else {repr(e['key']) for e in fs}
        live = set()
        for c in S_.get('conc', []):
            if not c.get('freed') and not c.get('retracted') and isinstance(c.get('A'), str) and isinstance(c.get('C'), str): live |= {(c['A'], c['C']), (c['C'], c['A'])}
        direct = {(e['A'], e['ans']) for e in fs + hf} | {(e['ans'], e['A']) for e in fs + hf}
        tf = [e for e in fs if repr(e['key']) in prev]; byA = {}
        for e in tf: byA.setdefault(e['A'], []).append(e)
        test = [(e1, e2) for e1 in tf for e2 in byA.get(e1['ans'], []) if e1['A'] != e2['ans'] and (e1['A'], e2['ans']) not in live and (e1['A'], e2['ans']) not in direct][:300]
        if not test:
            print(f"  [ROLLOUT ROUTE | visit {vis + 1}] {len(names)} names, P trained on {len(fs)} taught one-hop facts ({n_done} steps, loss {float(loss.detach()):.2f}) || {one_hop} || no test chains yet", flush=True); return
        R = [(a, b, roll(ix[a['A']], a['r'], b['r'])) for a, b in test]
        R = [(a, b, x) for a, b, x in R if x is not None]
        snap = np.mean([x[0] == ix[a['ans']] for a, b, x in R]) if R else float('nan')
        P9 = (W.get('pure') or set()) if float(getattr(cfg, 'inf_rule_world_pure', 0.0)) > 0 else set()
        def curve(rows, use_m=False):
            out = []
            for t in (0.0, 0.1, float(getattr(cfg, 'inf_rollout_gate', 0.25)), 0.5):
                ans = [(x[3] if use_m else x[1]) == ix[b['ans']] for a, b, x in rows if (x[4] if use_m else x[2]) >= t]
                out.append(f"gate {t:.2f}: answers {len(ans) / max(1, len(rows)):.2f}, right when answering {np.mean(ans) if ans else float('nan'):.2f}")
            return " | ".join(out)
        tg = float(getattr(cfg, 'inf_rollout_gate', 0.25))
        tm = float(getattr(cfg, 'inf_rollout_margin', 0.0))
        def at_gate(rows):
            ans = [x[1] == ix[b['ans']] for a, b, x in rows if x[2] >= tg and x[5] >= tm and (x[6] or not sg)]
            return f"answers {len(ans) / max(1, len(rows)):.2f}, right when answering {np.mean(ans) if ans else float('nan'):.2f} (n {len(rows)})"
        pu = [r for r in R if r[0]['A'] in P9]; ot = [r for r in R if r[0]['A'] not in P9]
        nrq = []                                                               # never-read composites: grandchild = child o child, overseen = supervised o supervised
        for (dd, sent, k, l, C) in W.get('held', []):
            if l not in NR or int(dd) in seen: continue
            bs = 'child of' if 'grandchild' in str(sent) else ('supervised by' if 'overseen' in str(sent) else None)
            r0 = next((r for r in rels if bs and bs in str(r)), None)
            if r0 is not None: nrq.append((l, r0))
        nrr = [roll(ix[l], r0, r0) for l, r0 in nrq[:150]]; nrr = [x for x in nrr if x is not None]
        nr_open0 = np.mean([x[2] >= tg and x[5] >= tm for x in nrr]) if nrr else float('nan')
        nr_open = np.mean([x[2] >= tg and x[5] >= tm and (x[6] or not sg) for x in nrr]) if nrr else float('nan')
        print(f"  [ROLLOUT ROUTE | visit {vis + 1}] {len(names)} names, {len(rels)} relations; P trained on {len(fs)} taught one-hop facts only ({n_done} steps, loss {float(loss.detach()):.2f}, training {'narrowed' if narrow else 'over all names'}); "
              f"candidates narrowed to each relation's recorded answers || {one_hop} || CHAINS with no conclusion: FIRST SNAP exact bridge {snap:.2f} (n {len(R)}) || "
              f"GREEDY {curve(R)} || 3-BRIDGE MARGINAL {curve(R, True)} || AT THE GATE {tg:.2f} (first-hop margin >= {tm:.2f}{', subjects recorded for each hop' if sg else ''}): all {at_gate(R)} | PURE families {at_gate(pu) if pu else 'n/a'} | "
              f"other families {at_gate(ot) if ot else 'n/a'} || NEVER-READ families (unvisited domains, n {len(nrr)}): gate open {nr_open:.2f}{f' (subject check on; without it {nr_open0:.2f})' if sg else ''}", flush=True)
    except Exception as e:
        _fail('inference.distill:rollout'); print(f"  [ROLLOUT ROUTE] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _dw_rollout_ctx(model, cfg, S_, fs, hf, names, ix, rels, rx, E, objs, n_st, n_max, stop, vis):
    """GENERALISATION DIAGNOSTIC (19 Dec kra157; inf_rollout_ctx = read sentences per name; readout only, nothing written). Why is one-hop on
    HELD-BACK facts (read in text, never taught to the predictor) at chance? Either the information is not in the codes the predictor reads,
    or the operator memorises. Codes per name: NAME (the rollout's 'About NAME.' code), AT (trunk last-block states at the name's bytes in up
    to K stored read sentences that mention it: causal, so only what precedes and the name itself), AFTER (states over the rest of each such
    sentence: what was read after the name), NAME+AFTER (both). Operators: MLP (as the rollout) and ROTATION (a shared linear projection to
    the name-code space, then each relation turns each pair of dimensions by its own angle - composable and invertible by construction).
    Same training as the rollout (taught facts, each relation's recorded answers). Reports taught / held back right, held back with the
    reading codes SHUFFLED among names (if it stays up, the gain is not from the name's own reading), and held back split by whether the
    fact's own source sentence is among the name's sampled sentences."""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    import re
    K = int(getattr(cfg, 'inf_rollout_ctx', 0)); dev = E.device; N = len(names); d = E.shape[1]
    it9 = S_.get('it', []); nset = {n.encode('latin-1', 'replace'): n for n in names}; mx = max(len(n.split()) for n in names)
    rs = np.random.RandomState(int(cfg.seed) + 7171 + vis); occ = {}
    for i9, x9 in enumerate(it9):
        if x9.get('k') == 'inf' or int(x9.get('dep', 0) or 0) > 0: continue
        b9 = x9['s']
        b9 = bytes(int(v) & 255 for v in b9.tolist()) if hasattr(b9, 'tolist') and not isinstance(b9, (bytes, bytearray)) else (b9.encode('latin-1', 'replace') if isinstance(b9, str) else bytes(b9))
        b9 = b9[:240]; W9 = [(m.start(), m.end()) for m in re.finditer(rb"[A-Za-z0-9][A-Za-z0-9'-]*", b9)]
        for k in range(len(W9)):
            for w in range(1, mx + 1):
                if k + w > len(W9): break
                t = b9[W9[k][0]:W9[k + w - 1][1]]
                if t in nset: occ.setdefault(ix[nset[t]], []).append((i9, W9[k][0], W9[k + w - 1][1]))
    pick = {a: [o[j] for j in sorted(rs.choice(len(o), min(K, len(o)), replace=False))] for a, o in occ.items()}
    sids = sorted({o[0] for v in pick.values() for o in v}); sx = {s: j for j, s in enumerate(sids)}
    def sb(i9):
        b9 = it9[i9]['s']
        return (bytes(int(v) & 255 for v in b9.tolist()) if hasattr(b9, 'tolist') and not isinstance(b9, (bytes, bytearray)) else (b9.encode('latin-1', 'replace') if isinstance(b9, str) else bytes(b9)))[:240]
    cap = {}; h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
    need = {}
    for a, v in pick.items():
        for (i9, s0, s1) in v: need.setdefault(i9, []).append((a, s0, s1))
    AT = torch.zeros(N, d, device=dev); AF = torch.zeros(N, d, device=dev); nA = torch.zeros(N, device=dev)
    gk = int(getattr(cfg, 'inf_rollout_gkey', 0)); ML = []
    nall = int(getattr(cfg, 'inf_rollout_gkey_dump_all', 0)) if str(getattr(cfg, 'inf_rollout_gkey_dump', '') or '') else 0; ALL = []; occS = {}
    if nall:                                                                   # every name occurrence per sentence (evaluation only)
        for a9, v9 in occ.items():
            for (i9, s0, s1) in v9: occS.setdefault(i9, []).append((a9, s0, s1))
    try:
        for j0 in range(0, len(sids), 64):
            ch = sids[j0:j0 + 64]; bb = [sb(i9) for i9 in ch]; X, M = _ws_batch(model, bb)
            with torch.no_grad(): lg9 = _ws_run(model, X, 0)
            h = cap['h'].float(); Lh = h.shape[1]
            if nall and len(ALL) < nall:                                       # kra158e: every position of the first sentences (no name list) for offline write tests
                try:
                    sp9 = -torch.log_softmax(lg9.float(), -1).gather(-1, X[:, 1:lg9.shape[1] + 1, None]).squeeze(-1)
                    for j, i9 in enumerate(ch):
                        if len(ALL) >= nall: break
                        Le = min(len(bb[j]) - 1, Lh); ALL.append((i9, bytes(bb[j][:Le + 1]), h[j, :Le].half().cpu(), sp9[j, :Le].half().cpu(), occS.get(i9, [])))
                except Exception as e3: print(f"  [GENERALISATION DIAGNOSTIC] all-position dump off ({type(e3).__name__}: {e3})"[:200], flush=True); nall = 0
            for j, i9 in enumerate(ch):
                Le = min(len(bb[j]) - 1, Lh)
                for (a, s0, s1) in need.get(i9, []):
                    if a >= N or s1 > Le: continue
                    at9 = h[j, s0:s1].mean(0); af9 = h[j, s1:Le].mean(0) if Le > s1 else h[j, s1 - 1]
                    AT[a] += at9; AF[a] += af9; nA[a] += 1
                    if gk: ML.append((i9, s0, a, at9, af9))                     # kra158: every mention, in reading order
    finally: h9.remove()
    has = nA > 0
    QS = None
    if gk and int(getattr(cfg, 'inf_rollout_gkey_attn', 1)):                    # kra158e: the QUESTION-TIME query - the trunk's state at the name's bytes
        try:                                                                   #   at the start of a sentence (causal: a question 'A r ...' has seen only A)
            allnm = sorted(ix, key=ix.get)[:E.shape[0]]; QS = torch.zeros(len(allnm), d, device=dev); cq = {}
            hq = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cq.__setitem__('h', o_.detach()))
            try:
                for j0 in range(0, len(allnm), 64):
                    bb = [str(n).encode('latin-1', 'replace') for n in allnm[j0:j0 + 64]]; X, M = _ws_batch(model, bb)
                    with torch.no_grad(): _ws_run(model, X, 0)
                    hq9 = cq['h'].float()
                    for j, b in enumerate(bb): QS[j0 + j] = hq9[j, :min(len(b), hq9.shape[1])].mean(0)
                rv = np.random.RandomState(int(cfg.seed) + 7676 + vis); kn = set(ix); VAR = []   # LOOK-ALIKES: one interior letter of a read name changed
                for n in [allnm[j] for j in rv.permutation(min(N, len(allnm)))]:
                    n = str(n); pos = [i for i in range(1, len(n) - 1) if n[i].isalpha()]
                    if not pos: continue
                    i = pos[rv.randint(len(pos))]; c = n[i]; al = 'aeiou' if c.lower() in 'aeiou' else 'bcdfghklmnprstvz'
                    v = n[:i] + al[(al.find(c.lower()) + 1) % len(al)] + n[i + 1:]
                    if v not in kn: VAR.append(v)
                    if len(VAR) >= 200: break
                QV = torch.zeros(len(VAR), d, device=dev)
                for j0 in range(0, len(VAR), 64):
                    bb = [v.encode('latin-1', 'replace') for v in VAR[j0:j0 + 64]]; X, M = _ws_batch(model, bb)
                    with torch.no_grad(): _ws_run(model, X, 0)
                    hq9 = cq['h'].float()
                    for j, b in enumerate(bb): QV[j0 + j] = hq9[j, :min(len(b), hq9.shape[1])].mean(0)
                QS = (QS, QV)
            finally: hq.remove()
        except Exception as e4: print(f"  [GENERALISATION DIAGNOSTIC] question-time query states unavailable ({type(e4).__name__}: {e4})"[:200], flush=True); QS = None
    def nz(C):
        C = C / nA.clamp(min=1)[:, None]
        if has.any(): C = torch.where(has[:, None], C - C[has].mean(0), torch.zeros_like(C))
        return F.normalize(C, dim=-1)
    AT, AF = nz(AT), nz(AF); EN = E[:N]
    codes = {'NAME': EN, 'AT': AT, 'AFTER': AF, 'NAME+AFTER': torch.cat([EN, AF], -1)}
    GK = _dw_gkey(cfg, ML, E, N, has, d, dev, vis, QS=QS) if gk and ML else None    # kra158 GENERIC KEY + FAST WEIGHTS
    if GK is not None: codes['FAST'] = GK['code']
    if GK is not None and GK.get('codeQ') is not None: codes['FASTQ'] = GK['codeQ']   # kra158e: read with the question-time query
    Mk = torch.full((len(rels), N), float('-inf'), device=dev)
    for r, c in objs.items(): Mk[rx[r], c] = 0.0
    Mk_ = Mk
    Xi = torch.tensor([ix[e['A']] for e in fs], device=dev); Ri = torch.tensor([rx[e['r']] for e in fs], device=dev); Yi = torch.tensor([ix[e['ans']] for e in fs], device=dev)
    hv = [e for e in hf if e['A'] in ix and e['ans'] in ix and e['r'] in rx and ix[e['A']] < N][:400]
    src_in = [any(o[0] in set(e.get('src') or ()) for o in pick.get(ix[e['A']], [])) for e in hv]
    dp = str(getattr(cfg, 'inf_rollout_gkey_dump', '') or '')
    if dp and ML:                                                              # kra158d: save the readout's inputs so key/memory variants can be tried offline
        try:
            ML9 = sorted(ML, key=lambda t: (t[0], t[1]))
            torch.save(dict(L=torch.tensor([t[2] for t in ML9]), A=torch.stack([t[3] for t in ML9]).cpu(), V=torch.stack([t[4] for t in ML9]).cpu(), E=E.cpu(), N=N,
                            has=has.cpu(), AF=AF.cpu(), AT=AT.cpu(), Mk=Mk_.cpu(), Xi=Xi.cpu(), Ri=Ri.cpu(), Yi=Yi.cpu(), nrel=len(rels),
                            hv=torch.tensor([[ix[e['A']], rx[e['r']], ix[e['ans']]] for e in hv]) if hv else torch.zeros(0, 3, dtype=torch.long), d=d, vis=vis,
                            QS=(QS[0].cpu() if isinstance(QS, tuple) else (QS.cpu() if QS is not None else None)), QV=(QS[1].cpu() if isinstance(QS, tuple) else None), ALL=ALL),
                       f"{dp}_v{vis + 1}.pt")
            print(f"  [GENERALISATION DIAGNOSTIC] inputs saved to {dp}_v{vis + 1}.pt", flush=True)
        except Exception as e5: print(f"  [GENERALISATION DIAGNOSTIC] save failed ({type(e5).__name__}: {e5})", flush=True)
    Z0 = torch.zeros_like(Mk)
    def train(C, kind, opn=False):
        Mk = Z0 if opn else Mk_                                                # kra158: OPEN = every name a candidate (no recorded-answer list)
        g = torch.Generator(device='cpu').manual_seed(int(cfg.seed) + 7272 + vis); torch.manual_seed(int(cfg.seed) + 7373 + vis); di = C.shape[1]
        if kind == 'MLP':
            P = torch.nn.Sequential(torch.nn.Linear(di + d, 512), torch.nn.GELU(), torch.nn.Linear(512, d)).to(dev); Pe = torch.nn.Embedding(len(rels), d).to(dev)
            ps = list(P.parameters()) + list(Pe.parameters())
            def fwd(x, r): return P(torch.cat([x, Pe(r)], -1))
        else:
            Wp = torch.nn.Linear(di, d, bias=False).to(dev); th = torch.nn.Parameter(torch.zeros(len(rels), d // 2, device=dev).uniform_(-3.14, 3.14))
            ps = list(Wp.parameters()) + [th]
            def fwd(x, r):
                z = Wp(x); z1, z2 = z[:, 0::2], z[:, 1::2]; c, s = torch.cos(th[r]), torch.sin(th[r])
                return torch.stack([z1 * c - z2 * s, z1 * s + z2 * c], -1).flatten(1)
        rx3 = float(getattr(cfg, 'inf_rollout_ctx_rotx', 1.0)) if kind == 'ROT' else 1.0   # kra157b: the rotation gets more steps and a higher rate (it hit the cap)
        opt = torch.optim.Adam(ps, lr=1e-3 * (3.0 if rx3 > 1 else 1.0)); ema = None; st = 0
        for st in range(int(n_max * rx3)):
            b = torch.randint(0, len(fs), (min(256, len(fs)),), generator=g).to(dev)
            lg = F.normalize(fwd(C[Xi[b]], Ri[b]), dim=-1) @ EN.t() / 0.05 + Mk[Ri[b]]
            loss = F.cross_entropy(lg, Yi[b]); opt.zero_grad(); loss.backward(); opt.step()
            ema = float(loss.detach()) if ema is None else 0.9 * ema + 0.1 * float(loss.detach())
            if st + 1 >= n_st and stop > 0 and ema < stop: break
        def acc(rows, CC):
            if not rows: return []
            with torch.no_grad():
                a = torch.tensor([ix[e['A']] for e in rows], device=dev); r = torch.tensor([rx[e['r']] for e in rows], device=dev)
                lg = F.normalize(fwd(CC[a], r), dim=-1) @ EN.t() + Mk[r]
                return (lg.argmax(-1).cpu() == torch.tensor([ix[e['ans']] for e in rows])).tolist()
        def pred(a, r, CC):                                                    # kra157b: argmax among each relation's recorded answers
            with torch.no_grad(): return (F.normalize(fwd(CC[a], r), dim=-1) @ EN.t() + Mk[r]).argmax(-1)
        if kind != 'MLP':                                                      # kra159d V4 COMPOSED ROTATION: two hops as ONE rotation by the summed
            def comp(a, r1, r2, CC):                                           #   angles, no intermediate snap to a name (only a rotation composes)
                with torch.no_grad():
                    z = Wp(CC[a]); z1, z2 = z[:, 0::2], z[:, 1::2]; ang = th[r1] + th[r2]; c, s_ = torch.cos(ang), torch.sin(ang)
                    z = torch.stack([z1 * c - z2 * s_, z1 * s_ + z2 * c], -1).flatten(1)
                    return (F.normalize(z, dim=-1) @ EN.t() + Mk[r2]).argmax(-1)
            pred.comp = comp
        return acc, st + 1, ema, pred
    perm = torch.from_numpy(np.random.RandomState(int(cfg.seed) + 7474 + vis).permutation(N)).to(dev)
    def f2(v): return f"{np.mean(v):.2f}" if len(v) else "n/a"
    out = []; PR2 = {}
    runs = [(nm, C, kind, False) for nm, C in codes.items() for kind in ('MLP', 'ROT')]
    if 'FAST' in codes: runs += [('FAST', codes['FAST'], kind, True) for kind in ('MLP', 'ROT')] + [('AFTER', codes['AFTER'], 'MLP', True)]
    if 'FASTQ' in codes: runs += [('FASTQ', codes['FASTQ'], 'MLP', True)]
    for nm, C, kind, opn in runs:
        if True:
            try:
                acc, ns, em, pred = train(C, kind, opn); ta = acc(fs[:400], C); hb = acc(hv, C)
                if nm in ('NAME', 'AFTER', 'FAST', 'FASTQ'): PR2[(nm + (' OPEN' if opn else ''), kind)] = (pred, C)
                nm0 = nm; nm = nm + (' OPEN' if opn else '')
                sh = acc(hv, C[perm]) if nm != 'NAME' else []
                hin = [x for x, q in zip(hb, src_in) if q]; hout = [x for x, q in zip(hb, src_in) if not q]
                out.append(f"{nm} {kind}: taught {f2(ta)} | HELD BACK {f2(hb)}" + (f" (shuffled reading {f2(sh)}; own sentence sampled {f2(hin)} n {len(hin)} / not {f2(hout)} n {len(hout)})" if nm != 'NAME' else "") + f" [{ns} steps, loss {em:.2f}]")
                nm = nm0
            except Exception as e9:
                out.append(f"{nm} {kind}: failed ({type(e9).__name__}: {e9})"[:120])
    ch_ = np.mean([1.0 / max(1, len(objs.get(e['r'], [1]))) for e in hv]) if hv else float('nan')
    tw = ''; ch2 = {}
    if int(getattr(cfg, 'inf_rollout_ctx_2hop', 0)) and PR2:                    # kra157b TWO HOPS OVER READING CODES: A's code -> B (snapped), B's code -> C; chains
        try:                                                                   #   never taught as chains, split by whether each premise was TAUGHT (T) or only READ (H)
            hall = [e for e in hf if e['A'] in ix and e['ans'] in ix and e['r'] in rx and ix[e['A']] < N and ix[e['ans']] < N]
            rows = [(e, 'T') for e in fs if ix[e['ans']] < N] + [(e, 'H') for e in hall]; byA = {}
            for e, t in rows: byA.setdefault(e['A'], []).append((e, t))
            direct = {(e['A'], e['ans']) for e, t in rows}
            ch2 = {}
            for e1, t1 in rows:
                for e2, t2 in byA.get(e1['ans'], []):
                    if e2['ans'] != e1['A'] and (e1['A'], e2['ans']) not in direct: ch2.setdefault(t1 + t2, []).append((e1, e2))
            rs2 = np.random.RandomState(int(cfg.seed) + 7575 + vis)
            ch2 = {k: [v[j] for j in sorted(rs2.choice(len(v), min(300, len(v)), replace=False))] for k, v in ch2.items()}
            def two(pred, CC, cs):
                a = torch.tensor([ix[x['A']] for x, y in cs], device=dev); r1 = torch.tensor([rx[x['r']] for x, y in cs], device=dev); r2 = torch.tensor([rx[y['r']] for x, y in cs], device=dev)
                b = pred(a, r1, CC); c = pred(b, r2, CC); cb = pred(torch.tensor([ix[x['ans']] for x, y in cs], device=dev), r2, CC)
                tb = torch.tensor([ix[x['ans']] for x, y in cs], device=dev); tc = torch.tensor([ix[y['ans']] for x, y in cs], device=dev)
                return float((b == tb).float().mean()), float((c == tc).float().mean()), float((cb == tc).float().mean())
            parts = []
            for (nm, kind), (pred, CC) in PR2.items():
                q = []
                for k in ('TT', 'TH', 'HT', 'HH'):
                    cs = ch2.get(k, [])
                    if not cs: continue
                    h1, h2, hb2 = two(pred, CC, cs)
                    cmp9 = ''
                    if hasattr(pred, 'comp'):
                        a9 = torch.tensor([ix[x['A']] for x, y in cs], device=dev); r19 = torch.tensor([rx[x['r']] for x, y in cs], device=dev); r29 = torch.tensor([rx[y['r']] for x, y in cs], device=dev)
                        cmp9 = f", composed rotation {float((pred.comp(a9, r19, r29, CC) == torch.tensor([ix[y['ans']] for x, y in cs], device=dev)).float().mean()):.2f}"
                    q.append(f"{k} {h2:.2f} (hop 1 {h1:.2f}, hop 2 from the true bridge {hb2:.2f}{cmp9}, n {len(cs)})")
                if nm in ('AFTER', 'FAST', 'FAST OPEN', 'FASTQ') and ch2.get('HH'): q.append(f"HH shuffled reading {two(pred, CC[perm], ch2['HH'])[1]:.2f}")
                parts.append(f"{nm} {kind}: " + ', '.join(q))
            tw = " || TWO HOPS, chain never taught (T = premise taught, H = premise only READ; C among the relation's answers): " + " | ".join(parts)
        except Exception as e8: tw = f" || TWO HOPS failed ({type(e8).__name__}: {e8})"[:160]
    if GK is not None and GK.get('K') is not None and int(getattr(cfg, 'inf_rollout_jepa', 0)):
        try: tw += _dw_jepa_roll(cfg, GK, fs, hf, ix, rx, Mk_, N, len(rels), dev, vis)
        except Exception as e10: tw += f" || JEPA ROLLOUT failed ({type(e10).__name__}: {e10})"[:160]
    if GK is not None:
        try: tw += _dw_gkey_gate(GK, PR2, ch2, ix, rx, N, dev)
        except Exception as e6: tw += f" || GENERIC KEY GATE failed ({type(e6).__name__}: {e6})"[:160]
        try:                                                                   # kra158c WHERE THE MEMORY LOSES IT: a perfect memory's read = the AFTER code
            Vm = torch.stack([t[4] for t in sorted(ML, key=lambda t: (t[0], t[1]))]); Lm = torch.tensor([t[2] for t in sorted(ML, key=lambda t: (t[0], t[1]))], device=dev)
            vn = float((F.normalize(Vm - Vm.mean(0), dim=-1) * AF[Lm]).sum(-1).mean())   #   one mention's value vs its name's average (how noisy a write is)
            def fa(GKb): return float((GKb['code'][has] * AF[has]).sum(-1).mean()) if GKb['code'].shape[1] == AF.shape[1] else float('nan')   # kra160: codes may be narrower (whitening cap)
            q = [f"one mention's value vs its name's AFTER code cos {vn:.2f}; read vs AFTER code cos at beta {float(getattr(cfg, 'inf_rollout_gkey_beta', 0.5)):g}: {fa(GK):.2f}"]
            sw = [float(x) for x in str(getattr(cfg, 'inf_rollout_gkey_sweep', '') or '').split(',') if x.strip()]
            for b9 in sw:                                                      # beta 0 = plain Hebbian sum (no delta rule): an average per key region
                cfg9 = copy.copy(cfg); setattr(cfg9, 'inf_rollout_gkey_beta', b9); GKb = _dw_gkey(cfg9, ML, E, N, has, d, dev, vis)
                acc, ns, em, pred = train(GKb['code'], 'MLP', True); hb = acc(hv, GKb['code'])
                enb = GKb['en'].cpu().numpy(); hs = GKb['has'].cpu().numpy(); rd = enb[:N][hs]; nr = enb[N:]
                auc = float((rd[:, None] > nr[None]).mean()) if len(rd) and len(nr) else float('nan'); thr = np.quantile(rd, 0.1) if len(rd) else 0.0
                q.append(f"beta {b9:g}{' (Hebbian sum)' if b9 <= 0 else ''}: read vs AFTER cos {fa(GKb):.2f}, OPEN MLP held back {f2(hb)}, familiarity AUC {auc:.2f}, never-read open {float((nr >= thr).mean()) if len(nr) else float('nan'):.2f}")
            vs = [float(x) for x in str(getattr(cfg, 'inf_rollout_gkey_vfsweep', '') or '').split(',') if x.strip()]
            for v9 in vs:                                                      # kra160 WHITENING SWEEP (episodic memory): share of variance kept
                cfg9 = copy.copy(cfg); setattr(cfg9, 'inf_rollout_gkey_vf', v9); GKb = _dw_gkey(cfg9, ML, E, N, has, d, dev, vis, QS=QS)
                acc, ns, em, pred = train(GKb['code'], 'MLP', True); hb = acc(hv, GKb['code']); hq = []
                if GKb.get('codeQ') is not None: accq, _, _, _ = train(GKb['codeQ'], 'MLP', True); hq = accq(hv, GKb['codeQ'])
                def fam(en_):
                    if en_ is None: return 'n/a'
                    e_ = en_.cpu().numpy(); rd = e_[:N][has.cpu().numpy()]; nr = e_[N:]; th = np.quantile(rd, 0.1) if len(rd) else 0.0
                    return f"AUC {float((rd[:, None] > nr[None]).mean()) if len(rd) and len(nr) else float('nan'):.2f}, never-read open {float((nr >= th).mean()) if len(nr) else float('nan'):.2f}", th
                fn = fam(GKb['en']); fq = fam(GKb.get('enQ')); la = ''
                if GKb.get('enV') is not None and fq != 'n/a': la = f", look-alikes open {float((GKb['enV'].cpu().numpy() >= fq[1]).mean()):.2f}"
                q.append(f"whitening keeps {v9:g} of the variance (code dims {GKb['code'].shape[1]}): OPEN MLP held back name-code query {f2(hb)}, question query {f2(hq)}; "
                         f"familiarity name code {fn[0] if fn != 'n/a' else fn}, question {fq[0] if fq != 'n/a' else fq}{la}")
            tw += " || WHERE THE GENERIC MEMORY LOSES IT: " + " | ".join(q)
        except Exception as e7: tw += f" || GENERIC MEMORY SWEEP failed ({type(e7).__name__}: {e7})"[:160]
    print(f"  [GENERALISATION DIAGNOSTIC | visit {vis + 1}] reading codes from up to {K} read sentences per name ({int(has.sum())} of {N} names found in {len(sids)} stored sentences; "
          f"held back facts {len(hv)}, own source sentence among the sampled {np.mean(src_in) if src_in else float('nan'):.2f}; chance among each relation's answers {ch_:.3f}) || " + " || ".join(out) + tw, flush=True)
    if int(getattr(cfg, 'inf_epi', 0)):                                        # kra159 EPISODIC MEMORY IN THE FORWARD PASS (no name list)
        from platypus.inference.epimem import epi_readout
        for md9 in [x.strip() for x in str(getattr(cfg, 'inf_epi_modes', '') or getattr(cfg, 'inf_epi_write', 'wordend')).split(',') if x.strip()]:
            cfg9 = copy.copy(cfg); setattr(cfg9, 'inf_epi_write', md9); epi_readout(model, cfg9, S_, fs, hf, sorted(ix, key=ix.get)[N:], vis)


def _dw_gkey(cfg, ML, E, N, has, d, dev, vis, QS=None):
    """GENERIC KEY + FAST WEIGHTS (20 Dec kra158; inf_rollout_gkey; readout only). No hash, no name table, no row per fact: the KEY of a
    mention is the trunk's own state at the name (a learned linear map aligns sentence mentions with the 'About NAME.' code), expanded
    to D dimensions by a fixed random map and kept SPARSE (top k: pattern separation, as the dentate gyrus); what was read after the name
    is WRITTEN into one fast-weight matrix by the delta rule, mention by mention in reading order (M += beta k (v - M'k)'). Reading the
    memory at a name's key gives its FAST code; the read's size is the FAMILIARITY (never-written keys read near zero)."""
    D = int(getattr(cfg, 'inf_rollout_gkey_D', 4096)); kk = int(getattr(cfg, 'inf_rollout_gkey_k', 32)); beta = float(getattr(cfg, 'inf_rollout_gkey_beta', 1.0))
    ML = sorted(ML, key=lambda t: (t[0], t[1]))
    Am = torch.stack([t[3] for t in ML]); Vm = torch.stack([t[4] for t in ML]); Lm = torch.tensor([t[2] for t in ML], device=dev)
    E0 = E; att = int(getattr(cfg, 'inf_rollout_gkey_attn', 1)); _ZCA_VF['vf'] = float(getattr(cfg, 'inf_rollout_gkey_vf', 1.0))
    if att:                                                                     # kra158e: WHITEN the name codes (ZCA over read names), not only centre
        E = _zca(E, E[:N][has] if has.any() else E[:N])
    cen = int(getattr(cfg, 'inf_rollout_gkey_centre', 1)) and not att           # kra158b: the 'About NAME.' codes share one large direction
    if cen:                                                                     #   (mean cos ~0.9), so every name's sparse key hit the SAME rows and
        mu = E[:N][has].mean(0) if has.any() else E[:N].mean(0)                 #   reads blurred (synthetic: AUC 0.51, recall 0.02). Remove the shared
        E = F.normalize(E - mu, dim=-1)                                         #   part (a generic normalisation, no name table) before keying.
    EN = E[:N]
    g = torch.Generator(device='cpu').manual_seed(int(cfg.seed) + 8181 + vis); torch.manual_seed(int(cfg.seed) + 8282 + vis)
    raw = float(((F.normalize(Am - Am.mean(0), dim=-1) @ EN.t()).argmax(-1) == Lm).float().mean()) if EN.shape[1] == Am.shape[1] else float('nan')
    Wk = torch.nn.Linear(d, EN.shape[1]).to(dev); opt = torch.optim.Adam(Wk.parameters(), lr=3e-3)
    for st in range(1200):                                                      # align mention states with the name codes (same bytes = same thing)
        b = torch.randint(0, len(ML), (min(256, len(ML)),), generator=g).to(dev)
        z9 = F.normalize(Wk(Am[b]), dim=-1)                                     #   rank AND point the same way (sparse keys need near-equal vectors)
        loss = F.cross_entropy(z9 @ EN.t() / 0.05, Lm[b]) + 4.0 * (1 - (z9 * EN[Lm[b]]).sum(-1)).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Km0 = F.normalize(Wk(Am), dim=-1); aligned = float(((Km0 @ EN.t()).argmax(-1) == Lm).float().mean())
        R = torch.randn(D, d, generator=g).to(dev) / d ** 0.5
        def phi(z, sp=False):
            u = torch.relu(z @ R.t()); t = u.topk(kk, dim=-1); w = F.normalize(t.values, dim=-1)
            return (t.indices, w) if sp else torch.zeros_like(u).scatter(-1, t.indices, w)
        if int(getattr(cfg, 'inf_rollout_gkey_attn', 1)):                     # kra158e EPISODIC READ (see the function note)
            return _dw_gkey_attn(cfg, Am, Vm, Lm, E0, N, has, d, dev, g, Wk, raw, aligned, QS)
        Km = phi(Km0); KI, KW = phi(Km0, True); Vc = F.normalize(Vm - Vm.mean(0), dim=-1); M = torch.zeros(D, d, device=dev)
        for j in range(len(ML)):                                                # delta rule, one mention at a time, in reading order (only the
            i_, w_ = KI[j], KW[j]
            if beta > 0: M[i_] += beta * torch.outer(w_, Vc[j] - w_ @ M[i_])   #   key's k active rows change)
            else: M[i_] += torch.outer(w_, Vc[j])                              #   kra158c: beta 0 = Hebbian sum
        Q = phi(E); RD = Q @ M; en = RD.norm(dim=-1)
        same = float((Km * Q[Lm]).sum(-1).mean())                               # write key vs read key of the same name (1 = same rows)
        diff = float((Km * Q[Lm[torch.randperm(len(ML), generator=g).to(dev)]]).sum(-1).mean())
        code = F.normalize(RD[:N] - RD[:N][has].mean(0), dim=-1) if has.any() else F.normalize(RD[:N], dim=-1)
        ov = float((Km @ Km.t()).fill_diagonal_(0).abs().mean()) if len(ML) <= 4000 else float((Km[:4000] @ Km[:4000].t()).fill_diagonal_(0).abs().mean())
    return dict(code=code, en=en, has=has, raw=raw, aligned=aligned, n=len(ML), D=D, k=kk, ov=ov, Mn=float(M.norm()), same=same, diff=diff, cen=cen)



_ZCA_VF = {'vf': 1.0}                                                         # kra160: variance kept by the generic memory's whitening (inf_rollout_gkey_vf)


def _zca(X, ref, eps=1e-2, vf=None):
    """whiten X with the statistics of ref (every direction equal variance), rows unit length. kra160: with few reference rows for the
    width (the GPU: about as many names as dimensions) only the top min(width, rows // 4) principal directions are kept and whitened -
    cosines are the same as full whitening when nothing is dropped (the local run)"""
    vf = _ZCA_VF['vf'] if vf is None else vf
    mu = ref.mean(0); C = torch.cov((ref - mu).t().float()); ev, U = torch.linalg.eigh(C)
    k = int(min(X.shape[1], max(16, ref.shape[0] // 4)))
    if vf < 1.0:                                                               # and only the directions that carry vf of the variance (whitening
        cv = ev.flip(0).clamp(min=0).cumsum(0) / ev.clamp(min=0).sum().clamp(min=1e-12)   #   would otherwise blow low-variance noise up to equal weight)
        k = int(min(k, max(16, int((cv < vf).sum()) + 1)))
    ev, U = ev[-k:], U[:, -k:]
    return F.normalize(((X - mu).float() @ U) * (ev.clamp(min=0) + eps * ev.mean()) ** -0.5, dim=-1)


def _dw_gkey_attn(cfg, Am, Vm, Lm, E0, N, has, d, dev, g, Wk, raw, aligned, QS=None):
    """kra158e EPISODIC GENERIC-KEY MEMORY (20 Dec; readout). Every mention is kept as (key, value): key = the trunk's state at the name
    through the learned map Wk (trained so mentions of the same bytes point the same way - byte identity as a TRAINING signal only),
    value = what was read after the name, whitened over mentions. No string, hash, name table or exact lookup: a name is read by
    ATTENTION of its code over all stored keys (softmax, temperature tau), so the read weights the name's own mentions by how well each
    matches. FAMILIARITY = the best key match under a second, sharper key map trained with a margin (other names pushed below it).
    Offline on the visit-4 inputs: right name first 0.91, familiarity AUC 0.97 (never-read open 0.10), read-only one-hop 0.56 vs 0.39
    for the name-string average, two hops TH 0.49 vs 0.09, HH 0.53 vs 0.00 (n 15); shuffled codes or own mentions removed -> ~0."""
    tau = float(getattr(cfg, 'inf_rollout_gkey_tau', 0.02)); fh = int(getattr(cfg, 'inf_rollout_gkey_famh', 256)); fm = float(getattr(cfg, 'inf_rollout_gkey_famm', 0.4))
    with torch.no_grad():
        E = _zca(E0, E0[:N][has] if has.any() else E0[:N]); EN = E[:N]
        K = F.normalize(Wk(Am), dim=-1); Vc = _zca(Vm, Vm)
    with torch.enable_grad():                                                   # the sharper familiarity key map (margin on other names)
        Wf = (torch.nn.Sequential(torch.nn.Linear(d, fh), torch.nn.GELU(), torch.nn.Linear(fh, EN.shape[1])) if fh else torch.nn.Linear(d, EN.shape[1])).to(dev)
        opt = torch.optim.Adam(Wf.parameters(), lr=3e-3)
        for st in range(1500):
            b = torch.randint(0, len(Lm), (min(256, len(Lm)),), generator=g).to(dev); z = F.normalize(Wf(Am[b]), dim=-1); S9 = z @ EN.t()
            loss = F.cross_entropy(S9 / 0.05, Lm[b]) + 4.0 * (1 - S9.gather(1, Lm[b][:, None])).mean()
            if fm > 0: loss = loss + F.relu(S9.scatter(1, Lm[b][:, None], -1.0) - fm).pow(2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Kf = F.normalize(Wf(Am), dim=-1); RD = []; en = []; own = []
        for i0 in range(0, E.shape[0], 256):
            S9 = E[i0:i0 + 256] @ K.t(); w9 = torch.softmax(S9 / tau, -1); RD.append(w9 @ Vc)
            en.append((E[i0:i0 + 256] @ Kf.t()).max(-1).values)
            ix9 = torch.arange(i0, min(i0 + 256, E.shape[0]), device=dev); own.append((w9 * (Lm[None, :] == ix9[:, None]).float()).sum(-1))
        RD = torch.cat(RD); en = torch.cat(en); own = torch.cat(own)
        code = F.normalize(RD[:N] - RD[:N][has].mean(0), dim=-1) if has.any() else F.normalize(RD[:N], dim=-1)
        sm = torch.zeros(N, Vc.shape[1], device=dev); cn = torch.zeros(N, device=dev); sm.index_add_(0, Lm, Vc); cn.index_add_(0, Lm, torch.ones(len(Lm), device=dev))
        sm = sm / cn.clamp(min=1)[:, None]; sm = F.normalize(sm - sm[has].mean(0), dim=-1)
        ii = torch.nonzero(has).squeeze(1); top1 = float(((code[ii] @ sm[ii].t()).argmax(-1) == torch.arange(len(ii), device=dev)).float().mean()) if len(ii) else float('nan')
        ownm = float(own[:N][has].median()) if has.any() else float('nan')
        codeQ = None; enQ = None; ownQ = float('nan'); top1Q = float('nan')
        QV = None
        if isinstance(QS, tuple): QS, QV = QS
        if QS is not None:                                                     # QUESTION-TIME QUERY: Wk(state at the name at a sentence start), the same map
            Kq = F.normalize(Wk(QS.to(dev).float()), dim=-1); Kqf = F.normalize(Wf(QS.to(dev).float()), dim=-1); RQ = []; enQ = []; oq = []   #   as the stored keys
            for i0 in range(0, Kq.shape[0], 256):
                w9 = torch.softmax(Kq[i0:i0 + 256] @ K.t() / tau, -1); RQ.append(w9 @ Vc); enQ.append((Kqf[i0:i0 + 256] @ Kf.t()).max(-1).values)
                ix9 = torch.arange(i0, min(i0 + 256, Kq.shape[0]), device=dev); oq.append((w9 * (Lm[None, :] == ix9[:, None]).float()).sum(-1))
            RQ = torch.cat(RQ); enQ = torch.cat(enQ); oq = torch.cat(oq)
            codeQ = F.normalize(RQ[:N] - RQ[:N][has].mean(0), dim=-1); ownQ = float(oq[:N][has].median())
            top1Q = float(((codeQ[ii] @ sm[ii].t()).argmax(-1) == torch.arange(len(ii), device=dev)).float().mean()) if len(ii) else float('nan')
        enV = F.normalize(Wf(QV.to(dev).float()), dim=-1).matmul(Kf.t()).max(-1).values if QV is not None and len(QV) else None
    return dict(code=code, en=en, has=has, raw=raw, aligned=aligned, n=len(Lm), D=0, k=0, ov=float('nan'), Mn=0.0, same=ownm, diff=top1, cen=2, attn=1, tau=tau,
                codeQ=codeQ, enQ=enQ, ownQ=ownQ, top1Q=top1Q, enV=enV,
                K=K, Vc=Vc, Ez=E, MU=(RD[:N][has].mean(0) if has.any() else RD[:N].mean(0)))   # kra162: for the JEPA rollout readout


def _dw_jepa_roll(cfg, GK, fs, hf, ix, rx, Mk, N, nrel, dev, vis):
    """kra162 JEPA ROLLOUT (readout; offline 20 Dec: two hops as predict - recall - predict, no name chosen). A predictor maps (subject's
    memory read, relation) to the OBJECT'S KEY (the memory's index space: a JEPA target), trained on taught facts with a RECALL-AWARE term
    (the predicted key, as a query, must recall the object's memory read) and a light two-step term on taught chains (inf_rollout_jepa_chain).
    Two hops: the predicted key recalls directly (soft attention over stored keys) and the recalled read gives the second prediction.
    Compared with snapping the bridge to a name, from each relation's answer list and among ALL names (the fair, list-free comparison).
    Offline (visit-4 inputs): TH 0.45 vs 0.48 open snap, HT 0.37 vs 0.30; one hop 0.51."""
    K, Vc, Ez, MU, C = GK['K'], GK['Vc'], GK['Ez'], GK['MU'], GK['code']; KEY = Ez[:N]; tau = float(getattr(cfg, 'inf_rollout_gkey_tau', 0.02))
    wch = float(getattr(cfg, 'inf_rollout_jepa_chain', 0.3)); d = C.shape[1]
    def recall(q):
        return F.normalize(torch.softmax(q @ K.t() / tau, -1) @ Vc - MU, dim=-1)
    tr = [(ix[e['A']], rx[e['r']], ix[e['ans']]) for e in fs if e['A'] in ix and e['ans'] in ix and e['r'] in rx and ix[e['ans']] < N and ix[e['A']] < N]
    te = [(ix[e['A']], rx[e['r']], ix[e['ans']]) for e in hf if e['A'] in ix and e['ans'] in ix and e['r'] in rx and ix[e['ans']] < N and ix[e['A']] < N][:400]
    if len(tr) < 32: return " || JEPA ROLLOUT: too few taught facts"
    Xi = torch.tensor([t[0] for t in tr], device=dev); Ri = torch.tensor([t[1] for t in tr], device=dev); Yi = torch.tensor([t[2] for t in tr], device=dev)
    rows = [t + ('T',) for t in tr] + [t + ('H',) for t in te]; byA = {}
    for e in rows: byA.setdefault(e[0], []).append(e)
    direct = {(e[0], e[2]) for e in rows}; ch = {}
    for e1 in rows:
        for e2 in byA.get(e1[2], []):
            if e2[2] != e1[0] and (e1[0], e2[2]) not in direct: ch.setdefault(e1[3] + e2[3], []).append((e1, e2))
    rs = np.random.RandomState(int(cfg.seed) + 9898 + vis); ch = {k: [v[j] for j in sorted(rs.choice(len(v), min(300, len(v)), replace=False))] for k, v in ch.items()}
    TT = ch.get('TT', [])
    torch.manual_seed(int(cfg.seed) + 9899 + vis); g = torch.Generator(device='cpu').manual_seed(int(cfg.seed) + 9900 + vis)
    Pm = torch.nn.Sequential(torch.nn.Linear(C.shape[1] + 64, 512), torch.nn.GELU(), torch.nn.Linear(512, KEY.shape[1])).to(dev); Pe = torch.nn.Embedding(nrel, 64).to(dev)
    opt = torch.optim.Adam(list(Pm.parameters()) + list(Pe.parameters()), lr=1e-3)
    f = lambda x, r: F.normalize(Pm(torch.cat([x, Pe(r)], -1)), dim=-1)
    for st in range(int(getattr(cfg, 'inf_rollout_jepa_steps', 3000))):
        b = torch.randint(0, len(Xi), (min(256, len(Xi)),), generator=g).to(dev); z = f(C[Xi[b]], Ri[b])
        loss = F.cross_entropy(z @ KEY.t() / 0.05 + Mk[Ri[b]], Yi[b]) + F.cross_entropy(recall(z) @ C.t() / 0.05 + Mk[Ri[b]], Yi[b])
        if wch > 0 and TT:
            bi = torch.randint(0, len(TT), (min(128, len(TT)),), generator=g).tolist()
            a9 = torch.tensor([TT[i][0][0] for i in bi], device=dev); r19 = torch.tensor([TT[i][0][1] for i in bi], device=dev)
            r29 = torch.tensor([TT[i][1][1] for i in bi], device=dev); c9 = torch.tensor([TT[i][1][2] for i in bi], device=dev)
            loss = loss + wch * F.cross_entropy(f(recall(f(C[a9], r19)), r29) @ KEY.t() / 0.05 + Mk[r29], c9)
        opt.zero_grad(); loss.backward(); opt.step()
    out = []
    with torch.no_grad():
        pick = lambda z, r: (z @ KEY.t() + Mk[r]).argmax(-1)
        if te:
            a = torch.tensor([t[0] for t in te], device=dev); r = torch.tensor([t[1] for t in te], device=dev); y = torch.tensor([t[2] for t in te], device=dev)
            out.append(f"one hop held back {float((pick(f(C[a], r), r) == y).float().mean()):.2f}")
        for k in ('TT', 'TH', 'HT', 'HH'):
            cs = ch.get(k, [])
            if not cs: continue
            a = torch.tensor([x[0] for x, y_ in cs], device=dev); r1 = torch.tensor([x[1] for x, y_ in cs], device=dev); r2 = torch.tensor([y_[1] for x, y_ in cs], device=dev)
            tc = torch.tensor([y_[2] for x, y_ in cs], device=dev); k1 = f(C[a], r1)
            c_l = pick(f(C[pick(k1, r1)], r2), r2); c_o = pick(f(C[(k1 @ KEY.t()).argmax(-1)], r2), r2); c_j = pick(f(recall(k1), r2), r2)
            z_j = f(recall(k1), r2); c_jo = (z_j @ KEY.t()).argmax(-1)                     # FULLY OPEN: the final answer too among ALL names (no list anywhere)
            c_oo = (f(C[(k1 @ KEY.t()).argmax(-1)], r2) @ KEY.t()).argmax(-1)
            out.append(f"{k}{'(seen)' if wch > 0 and k == 'TT' else ''} JEPA rollout {float((c_j == tc).float().mean()):.2f} vs snapped among all names {float((c_o == tc).float().mean()):.2f} / from the answer list {float((c_l == tc).float().mean()):.2f}; FULLY OPEN (final answer among all names too) JEPA {float((c_jo == tc).float().mean()):.2f} vs snapped {float((c_oo == tc).float().mean()):.2f} (n {len(cs)})")
    return " || JEPA ROLLOUT (kra162: predict the object's key, recall with it, predict again - no name chosen; recall-aware, two-step weight " + f"{wch:g}): " + " | ".join(out)

def _dw_gkey_gate(GK, PR2, ch2, ix, rx, N, dev):
    """kra158 FAMILIARITY from the memory itself (replaces the subject check's set lookup): threshold at the read size that keeps 90%
    of names that were read; never-read names (unvisited domains) should fall below it"""
    en = GK['en'].cpu().numpy(); has = GK['has'].cpu().numpy(); rd = en[:N][has]; nr = en[N:]
    thr = float(np.quantile(rd, 0.10)) if len(rd) else float('nan')
    auc = float(np.mean([[1.0 if a > b else (0.5 if a == b else 0.0) for b in nr[:300]] for a in rd[:600]])) if len(rd) and len(nr) else float('nan')
    if GK.get('attn'):
        s = (f" || GENERIC KEY MEMORY (EPISODIC, kra158e): {GK['n']} mentions kept as (learned key, whitened value), read by attention (tau {GK['tau']:g}); "
             f"mention -> right name: raw state {GK['raw']:.2f}, aligned key {GK['aligned']:.2f}; attention mass on the name's own mentions (median) {GK['same']:.2f}; "
             f"read -> own name's mention average first {GK['diff']:.2f} || FAMILIARITY (best match, margin-trained key map): read vs never-read AUC {auc:.2f}; "
             f"at the 90%-of-read threshold, never-read names open {float(np.mean(nr >= thr)) if len(nr) else float('nan'):.2f} (n {len(nr)})")
        if GK.get('enQ') is not None:
            eq = GK['enQ'].cpu().numpy(); rq = eq[:N][has]; nq = eq[N:]; tq = float(np.quantile(rq, 0.10)) if len(rq) else float('nan')
            aq = float((rq[:, None] > nq[None]).mean()) if len(rq) and len(nq) else float('nan')
            s += (f" || QUESTION-TIME QUERY (state at the name at a sentence start, no context): attention mass on own mentions (median) {GK['ownQ']:.2f}; read -> own name first {GK['top1Q']:.2f}; "
                  f"familiarity AUC {aq:.2f}, never-read open {float(np.mean(nq >= tq)) if len(nq) else float('nan'):.2f}")
            if GK.get('enV') is not None:
                ev = GK['enV'].cpu().numpy(); s += f"; LOOK-ALIKE spellings of read names (one letter changed, n {len(ev)}): open {float(np.mean(ev >= tq)):.2f}, AUC read vs look-alike {float((rq[:, None] > ev[None]).mean()):.2f}"
    else: s = (f" || GENERIC KEY MEMORY: {GK['n']} mentions written by the delta rule into one {GK['D']} x d matrix (top {GK['k']} sparse keys, mean key overlap {GK['ov']:.3f}); "
         f"mention -> right name: raw state {GK['raw']:.2f}, aligned key {GK['aligned']:.2f}; write/read key overlap same name {GK.get('same', 0):.2f} vs other {GK.get('diff', 0):.2f} (codes centred {GK.get('cen', 0)}) || FAMILIARITY (size of the read): read names vs never-read names AUC {auc:.2f}; "
         f"at the 90%-of-read threshold, never-read names open {float(np.mean(nr >= thr)) if len(nr) else float('nan'):.2f} (n {len(nr)})")
    pr = PR2.get(('FAST OPEN', 'MLP')) or PR2.get(('FAST', 'MLP'))
    if pr and ch2.get('HH'):
        pred, CC = pr; cs = ch2['HH']; enT = GK['en']
        a = torch.tensor([ix[x['A']] for x, y in cs], device=dev); r1 = torch.tensor([rx[x['r']] for x, y in cs], device=dev); r2 = torch.tensor([rx[y['r']] for x, y in cs], device=dev)
        b = pred(a, r1, CC); c = pred(b, r2, CC); tc = torch.tensor([ix[y['ans']] for x, y in cs], device=dev)
        op = (enT[a] >= thr) & (enT[b] >= thr); ok = (c == tc)
        s += f" | HH chains through the familiarity gate (FAST OPEN MLP): answers {float(op.float().mean()):.2f}, right when answering {float(ok[op].float().mean()) if bool(op.any()) else float('nan'):.2f} (n {len(cs)})"
    return s


def _name_codes(model, names):
    """trunk code of each name: the last block's output mean-pooled over the name in 'About NAME.' (centred, normalised)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    cap = {}; h9 = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach())); E = []
    try:
        for i0 in range(0, len(names), 64):
            chunk = names[i0:i0 + 64]; X, _ = _ws_batch(model, [f"About {n}.".encode('latin-1', 'replace') for n in chunk])
            with torch.no_grad(): _ws_run(model, X, 0)
            h = cap['h'].float()
            for j, n in enumerate(chunk): E.append(h[j, 5:5 + len(n.encode('latin-1', 'replace'))].mean(0))
    finally: h9.remove()
    E = torch.stack(E); return F.normalize(E - E.mean(0), dim=-1)


def _dw_opalg(model, cfg, S_, ents, held, vis):
    """OPERATOR ALGEBRA ON THE RULE WORLD (readout, 11 Nov; inf_distill_opalg): can relation operators over the trunk's name codes compose,
    and discover composition rules, as in tools/toy_jop.py? On the planted RULE WORLD (inf_rule_world) of the domains visited so far:
    a linear operator per relation (child-of, grandchild-of, supervised-by, overseen-by) fitted on the PLANTED facts - (A) in closed form on
    the trunk's frozen name codes, (B) with a small learned projection head trained JEPA-style (InfoNCE + isotropy). Tests on the HELD-OUT
    composite facts (never planted): the composed operator P_r P_r, the learned composite operator, true answer among all rule-world
    names; RULE DISCOVERY: the product's distance to each relation operator, against a NULL (the same fit with the facts' targets shuffled).
    Also how many planted rule-world facts the store's own reader recorded. Training is not changed."""
    from platypus.inference.probes import inf_rule_world
    try:
        W = inf_rule_world(cfg)
        if not W['planted']: return
        seen = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys())
        P_ = [r for r in W['planted'] if r[0] in seen]; H_ = [r for r in W['held'] if r[0] in seen]
        if len(P_) < 12 or not H_: return
        st = {(e['A'], e['ans']) for e in ents + held if e['key'][0] == 'fact'}; rec = sum(1 for r in P_ if (r[3], r[4]) in st)
        names = sorted({r[3] for r in P_ + H_} | {r[4] for r in P_ + H_}); ix = {n: i for i, n in enumerate(names)}
        E0 = _name_codes(model, names); d = E0.shape[1]; dev = E0.device; N = len(names)
        rels = ('parent', 'grand', 'mgr', 'skip')
        def fit_ridge(E, perm=None):
            out = {}
            for r in rels:
                fr = [x for x in P_ if x[2] == r]
                if len(fr) < 2: continue
                X = E[[ix[x[3]] for x in fr]]; Yi = [ix[x[4]] for x in fr]
                if perm is not None: Yi = list(np.random.RandomState(perm).permutation(Yi))
                Y = E[Yi]; lam = 1e-2 * float((X * X).sum()) / max(1, X.shape[1])
                out[r] = torch.linalg.solve(X.t() @ X + lam * torch.eye(X.shape[1], device=dev), X.t() @ Y)
            return out
        def fit_head(perm=None, steps=600):
            g = torch.Generator(device='cpu').manual_seed(int(cfg.seed) + 515 + (perm or 0))
            Wp = torch.nn.Linear(d, 128, bias=False).to(dev); Pr = torch.nn.ParameterDict({r: torch.nn.Parameter(torch.eye(128, device=dev)) for r in rels})
            opt = torch.optim.Adam(list(Wp.parameters()) + list(Pr.parameters()), lr=3e-3)
            rows = [(r[2], ix[r[3]], ix[r[4]]) for r in P_]
            if perm is not None:
                rs9 = np.random.RandomState(perm); by = {}
                for k, (r, a, b) in enumerate(rows): by.setdefault(r, []).append(k)
                rows2 = list(rows)
                for r, ks in by.items():
                    tg = [rows[k][2] for k in ks]; rs9.shuffle(tg)
                    for k, t in zip(ks, tg): rows2[k] = (r, rows[k][1], t)
                rows = rows2
            for _ in range(steps):
                E = F.normalize(Wp(E0), dim=-1); loss = 0.0
                for r in rels:
                    br = [(a, b) for rr, a, b in rows if rr == r]
                    if not br: continue
                    a = torch.tensor([x for x, _ in br], device=dev); b = torch.tensor([y for _, y in br], device=dev)
                    loss = loss + F.cross_entropy(F.normalize(E[a] @ Pr[r], dim=-1) @ E.t() / 0.1, b)
                z = E - E.mean(0); cov = z.t() @ z / N
                loss = loss + 0.1 * ((cov * N / 128 - torch.eye(128, device=dev)) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): return F.normalize(Wp(E0), dim=-1), {r: Pr[r].detach() for r in rels}
        def score(E, Pd):
            acc = lambda pred, tgt: float((F.normalize(pred, dim=-1) @ E.t()).argmax(-1).eq(tgt).float().mean())
            res = {}
            for r1, r2 in (('parent', 'grand'), ('mgr', 'skip')):
                hh = [x for x in H_ if x[2] == r2]
                if not hh or r1 not in Pd: continue
                a = torch.tensor([ix[x[3]] for x in hh], device=dev); c = torch.tensor([ix[x[4]] for x in hh], device=dev)
                comp = acc(E[a] @ Pd[r1] @ Pd[r1], c); lrn = acc(E[a] @ Pd[r2], c) if r2 in Pd else float('nan')
                M = Pd[r1] @ Pd[r1]; dist = {r: float(torch.norm(Pd[r] - M) / torch.norm(M)) for r in Pd}
                res[r2] = (comp, lrn, len(hh), dist)
            return res
        with torch.no_grad():
            Ra = score(E0, fit_ridge(E0)); Na = score(E0, fit_ridge(E0, perm=int(cfg.seed) + 77))
        Eb, Pb = fit_head(); Rb = score(Eb, Pb)
        Enb, Pnb = fit_head(perm=int(cfg.seed) + 78); Nb = score(Enb, Pnb)
        def fmt(R, Nl):
            out = []
            for r2, (comp, lrn, n, dist) in R.items():
                r1 = 'parent' if r2 == 'grand' else 'mgr'; nr = Nl.get(r2)
                best = min(dist, key=dist.get); oth = sorted(v for k, v in dist.items() if k != r2)
                out.append(f"{'grandchild = child o child' if r2 == 'grand' else 'overseen = supervised o supervised'} (n {n}): composed operator {comp:.2f}, learned composite operator {lrn:.2f} | "
                           f"RULE: product nearest '{best}', distance to the true composite {dist.get(r2, float('nan')):.2f} vs the others {oth[0] if oth else float('nan'):.2f}"
                           + (f"; NULL (targets shuffled): composed {nr[0]:.2f}, distance to the composite {nr[3].get(r2, float('nan')):.2f}" if nr else ""))
            return " | ".join(out) if out else "none"
        print(f"  [OPERATOR ALGEBRA, RULE WORLD | visit {vis + 1}] {len(P_)} planted rule-world facts in visited domains ({rec} recorded by the store's reader), {len(H_)} HELD-OUT "
              f"composite facts, {N} names (chance {1 / N:.3f}) || (A) FROZEN TRUNK CODES, closed-form operators: {fmt(Ra, Na)} || (B) LEARNED PROJECTION HEAD (JEPA-style): {fmt(Rb, Nb)}", flush=True)
    except Exception as e:
        _fail('inference.distill:opalg'); print(f"  [OPERATOR ALGEBRA] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _rm_fit(rows, N, R, steps, seed, D=64, ortho=()):
    """relational module fit: a free code per name (N x D, unit norm) and a linear operator per relation (R x D x D), trained JEPA-style:
    the operator maps the subject's code to the object's (InfoNCE over every name, temperature 0.1) plus an isotropy term (SIGReg-like);
    relations in ORTHO (one-to-one: each subject one object, each object one subject) are also kept near-orthogonal, so their products
    stay well-conditioned over several hops (many-to-one relations must stay singular and are left free)"""
    g = torch.Generator().manual_seed(seed); rr = np.random.RandomState(seed)
    E = torch.nn.Parameter(torch.randn(N, D, generator=g) * 0.1)
    P = torch.nn.Parameter(torch.eye(D).repeat(R, 1, 1) + 0.01 * torch.randn(R, D, D, generator=g))
    opt = torch.optim.Adam([E, P], lr=3e-3); T = torch.tensor(rows, dtype=torch.long); oi = torch.tensor(sorted(ortho), dtype=torch.long)
    for _ in range(steps):
        b = T[torch.from_numpy(rr.randint(len(rows), size=min(256, len(rows))))]; z = F.normalize(E, dim=-1)
        pred = F.normalize(torch.einsum('bd,bde->be', z[b[:, 1]], P[b[:, 0]]), dim=-1)
        zc = z - z.mean(0); cov = zc.t() @ zc / N
        loss = F.cross_entropy(pred @ z.t() / 0.1, b[:, 2]) + 0.1 * ((cov * N / D - torch.eye(D)) ** 2).mean()
        if len(oi): Po = P[oi]; loss = loss + 0.1 * ((Po @ Po.transpose(1, 2) - torch.eye(D)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return F.normalize(E.detach(), dim=-1), P.detach()


_RM_OPT = {}


def _rm_mine(pairs, steps, seed, D=64, hist=None, merge=True, data_dist=True, xself=True, ortho=True, derived=None, guards=True, hubguard=None):
    """THE RELATIONAL MODULE'S MINER (11 Nov; used by _dw_relmod and tools/relmod_hard.py). pairs = {relation phrase: set of (a, b)}.
    The fixes from the failure analysis, each switchable for the comparison: MERGE - relation phrases whose objects agree on 80%+ of 3+
    shared subjects are one relation (a paraphrase split halves each one's facts and hides rules that cross the two phrasings);
    DATA_DIST - a product's distance to each operator is measured on the CODES OF REAL SUBJECTS of its first relation, not over the whole
    matrix (off the data every operator stays near its identity start, which squeezes the contrast between relations); XSELF - the
    subject and the middle name are excluded at each snap ('except self': a matrix cannot express it, the snap can); ORTHO - one-to-one
    relations kept near-orthogonal (_rm_fit). Always: snap to the nearest name at EVERY hop (resets the residual instead of compounding
    it); one-to-many facts are sets (a proposal is right if it is one of the true objects); a rule must beat 3 shuffled-fact nulls by
    0.05 AND predict >= 0.5 of 3+ of its composite facts by the chain, with a Wilson 95% lower bound >= 0.5 (the functional check). GUARDS (from the hard rule world): the
    check counts only chains whose snapped middle is a known subject of r2 (no snapping through a missing hop), and at least half of the
    checked subjects must have an OBSERVED chain ending on someone other than themselves (with 'except self', r o r-inverse would
    otherwise become 'the most similar person', and grandchild o grandchild 'the nearest root'; a distance-to-identity test removed the
    true sibling rule too: child o parent-of is half identity);
    WRITES (the step-4 policy, readout here): only from a rule that predicts 0.9+ of its observed composite facts AND through STORED
    premises (observed or written before) - the latent chain finds and verifies rules but never writes alone (it snaps through missing
    hops: 57 of 206 latent-only round-2 writes in the hard world were wrong, every stored-premise write right).
    DERIVED = facts the module itself proposed earlier (step 4): used as hops for later chains (three-hop closure), never as evidence -
    not fitted, not merged, not a target of the check (written partial-rule facts would otherwise confirm their own rule). Returns a dict."""
    out = dict(rels=[], merged=[], rules=[], cand=0, cand_alt=0, npairs=0, one=float('nan'), props=[], near=None, N=0, nfacts=0)
    derived = derived or set(); allp = pairs; pairs = {r: {x for x in v if (r,) + tuple(x) not in derived} for r, v in allp.items()}
    rels0 = sorted(pairs, key=lambda r: (-len(pairs[r]), r))
    sub0 = {r: {} for r in rels0}
    for r in rels0:
        for a, b in pairs[r]: sub0[r].setdefault(a, set()).add(b)
    par = {r: r for r in rels0}
    def find(r):
        while par[r] != r: r = par[r]
        return r
    if merge:
        def _mt(r, r2):
            sh = [a for a in sub0[r2] if a in sub0[r]]
            return len(sh) >= 3 and sum(1 for a in sh if sub0[r][a] & sub0[r2][a]) >= 0.8 * len(sh)
        hub = set()
        if hubguard is None: hubguard = bool(_RM_OPT.get('hubguard'))
        if hubguard:                                                           # 1 Dec kra67 HUB GUARD: a relation that 'matches' two relations which do
            M_ = {r: [r2 for r2 in rels0 if r2 != r and _mt(r, r2) or r2 != r and _mt(r2, r)] for r in rels0}   #   not match each other is a generic connector
            for r in rels0:                                                    #   (kra66-B GPU: '>' from 'B > C' chain rows matched both 'is a child of'
                ms = M_[r]                                                     #   and 'is supervised by' and merged them into one class, so no rule was
                if any(not (_mt(x, y) or _mt(y, x)) for i9, x in enumerate(ms) for y in ms[i9 + 1:]): hub.add(r)   #   found); hubs are never merged
            out['hubs'] = sorted(hub)
        for i, r in enumerate(rels0):
            for r2 in rels0[i + 1:]:
                if r in hub or r2 in hub: continue
                if _mt(r, r2) and find(r) != find(r2):
                    par[find(r2)] = find(r); out['merged'].append((r2, r))
    cls = {}; cla = {}
    for r in rels0: cls.setdefault(find(r), set()).update(pairs[r]); cla.setdefault(find(r), set()).update(allp[r])
    rk9 = sorted(((len(v), r) for r, v in cls.items() if len(v) >= 4 and not (int(_RM_OPT.get('hubguard') or 0) >= 2 and r in out.get('hubs', ()))), key=lambda x: (-x[0], x[1])); mr9 = int(_RM_OPT.get('maxrel') or 24)   # 1 Dec kra67b: inf_rm_maxrel; kra67c: inf_rm_hubguard 2 drops hub relations ('>' from 'B > C' rows was the nearest target of every composite product, so no rule passed the check)
    rels = [r for _, r in rk9[:mr9]]
    if _RM_OPT.get('relreadout'): out['relcut'] = (len(rk9), mr9, [(r, n) for n, r in rk9[mr9:mr9 + 8]], [(r, n) for n, r in rk9[:mr9] if n <= 30][:8])
    out['rels'] = rels
    if len(rels) < 2: return out
    sub = {r: {} for r in rels}; obj = {r: {} for r in rels}; suba = {r: {} for r in rels}
    for r in rels:
        for a, b in cls[r]: sub[r].setdefault(a, set()).add(b); obj[r].setdefault(b, set()).add(a)
        for a, b in cla[r]: suba[r].setdefault(a, set()).add(b)
    names = sorted({n for r in rels for a, b in cla[r] for n in (a, b)}); ix = {n: i for i, n in enumerate(names)}; N = len(names)
    rows = sorted((k, ix[a], ix[b]) for k, r in enumerate(rels) for a, b in cls[r]); out['N'] = N; out['nfacts'] = len(rows)
    oneone = [k for k, r in enumerate(rels) if ortho and np.mean([len(v) == 1 for v in sub[r].values()]) >= 0.9 and np.mean([len(v) == 1 for v in obj[r].values()]) >= 0.9]
    out['ortho'] = [rels[k] for k in oneone]
    E, P = _rm_fit(rows, N, len(rels), steps, seed, D, oneone)
    def shuf(s):
        rs = np.random.RandomState(seed + 31 * s); o = []
        for k in range(len(rels)):
            kr = [x for x in rows if x[0] == k]; tg = [x[2] for x in kr]; rs.shuffle(tg); o += [(k, x[1], t) for x, t in zip(kr, tg)]
        return o
    nulls = [_rm_fit(shuf(s), N, len(rels), steps, seed + s + 1, D, oneone) for s in range(3)]
    S = [torch.tensor([ix[a] for a in sub[r]], dtype=torch.long) for r in rels]
    def dists(Em, Pm, i, j, on_data):
        M = Pm[i] @ Pm[j]                                                      # last entry: the IDENTITY (the guard's competitor)
        if not on_data: return np.append((torch.norm(Pm - M, dim=(1, 2)) / torch.norm(M)).numpy(), float(torch.norm(torch.eye(M.shape[0]) - M) / torch.norm(M)))
        Z = Em[S[i]]; Y = Z @ M; A = torch.einsum('nd,kde->kne', Z, Pm)
        return np.append((torch.norm(A - Y, dim=(1, 2)) / torch.norm(Y)).numpy(), float(torch.norm(Z - Y) / torch.norm(Y)))
    def chain(srcs, i, j):                                                     # compose, snap, compose, snap (excluding A and B: 'except self')
        a_ = torch.tensor([ix[a] for a in srcs]); ar = torch.arange(len(srcs))
        s1 = F.normalize(E[a_] @ P[i], dim=-1) @ E.t()
        if xself: s1[ar, a_] = -9
        t1 = s1.topk(2, dim=-1); B = t1.indices[:, 0]
        s2 = F.normalize(E[B] @ P[j], dim=-1) @ E.t()
        if xself: s2[ar, B] = -9; s2[ar, a_] = -9
        t2 = s2.topk(2, dim=-1)
        return [names[int(x)] for x in B], [names[int(x)] for x in t2.indices[:, 0]], torch.minimum(t1.values[:, 0] - t1.values[:, 1], t2.values[:, 0] - t2.values[:, 1])
    def fcheck(i, j, b):                                                       # evidence: OBSERVED facts only (derived ones never count)
        te = [a for a in sub[rels[b]] if a in sub[rels[i]]]
        if not te: return 0.0, 0
        if guards:                                                             # GUARD: the chain must EXIST in the observed facts and end
            ex = sum(1 for a in te if any(c != a for x in sub[rels[i]][a] for c in sub[rels[j]].get(x, ())))   #   on someone other than
            if ex < 0.5 * len(te): return 0.0, -1                              #   the subject (r o r-inverse; missing generations); -1 = guard
        Bs, Cs, _ = chain(te, i, j)
        ok = [(a, c) for a, B, c in zip(te, Bs, Cs) if not guards or B in sub[rels[j]]]    # GUARD: no snapping through a missing hop
        return (sum(1 for a, c in ok if c in sub[rels[b]][a]) / len(ok) if ok else 0.0), len(ok)
    with torch.no_grad():
        pr_ = (F.normalize(torch.einsum('bd,bde->be', E[[x[1] for x in rows]], P[[x[0] for x in rows]]), dim=-1) @ E.t()).argmax(-1).tolist()
        out['one'] = float(np.mean([names[p] in sub[rels[k]][names[a]] for (k, a, _), p in zip(rows, pr_)]))   # right if ANY true object
        near = []
        for i in range(len(rels)):
            for j in range(len(rels)):
                out['npairs'] += 1
                for on_data in (data_dist, not data_dist):
                    d = dists(E, P, i, j, on_data); dn = [dists(En, Pn, i, j, on_data) for En, Pn in nulls]; dI = d[-1]; d = d[:-1]; d[[i, j]] = np.inf
                    best = int(np.argmin(d)); nb = [x[best] for x in dn]; margin = min(nb) - d[best]
                    if on_data != data_dist:                                   # the other metric: counted only, for the comparison
                        out['cand_alt'] += sum(1 for k in range(len(rels)) if np.isfinite(d[k]) and min(x[k] for x in dn) - d[k] > 0.05); continue
                    near.append((margin, i, j, best))
                    for k in np.argsort(d):                                    # EVERY relation beating the null, not only the nearest: one
                        k = int(k)                                             #   product can fit two composites (a strict and a partial rule)
                        if not np.isfinite(d[k]): break
                        nk = [x[k] for x in dn]
                        if min(nk) - d[k] <= 0.05: continue
                        out['cand'] += 1
                        fc, fn = fcheck(i, j, k)
                        out.setdefault('cdiag', []).append((rels[i], rels[j], rels[k], float(d[k]), float(min(nk)), fc, fn))   # diagnostic: every candidate's check
                        n_, p_ = fn, fc; lb_ = (p_ + 1.92 / n_ - 1.96 * np.sqrt(p_ * (1 - p_) / n_ + 0.96 / n_ ** 2)) / (1 + 3.84 / n_) if n_ else 0.0
                        if fn >= 3 and fc >= 0.5 and lb_ >= 0.5:                 # WILSON 95% lower bound >= 0.5 (GPU sleep 3: a FALSE rule passed on 2 of 4)
                            out['rules'].append((rels[i], rels[j], rels[k], float(d[k]), float(np.mean(nk)), float((np.mean(nk) - d[k]) / (np.std(nk) + 1e-6)), fc, fn))
        rk = {(a, b, c) for a, b, c, *_ in out['rules']}
        rej = [x for x in sorted(near, reverse=True) if (rels[x[1]], rels[x[2]], rels[x[3]]) not in rk]
        out['near'] = (rels[rej[0][1]], rels[rej[0][2]], rels[rej[0][3]], rej[0][0]) if rej else None
        if hist is not None:
            for k in list(hist):
                if k not in rk: hist.pop(k)
            for k in rk: hist[k] = hist.get(k, 0) + 1
        for r1, r2, r, *_ in out['rules']:
            i, j = rels.index(r1), rels.index(r2)
            srcs = [a for a in suba[r1] if a not in suba[r]]
            if not srcs: continue
            Bl, Cl, mg = chain(srcs, i, j)
            for k, a in enumerate(srcs):
                if Bl[k] not in suba[r2]: continue                             # the snapped middle must be a known subject of r2
                st = sorted(c for b in suba[r1][a] for c in suba[r2].get(b, ()) if c != a)
                fc_ = [x for x in out['rules'] if x[:3] == (r1, r2, r)][0][6]       # WRITE (step 4 policy): a rule verified at 0.9+ AND both
                dep = 1 if any(c != a for x in sub[r1].get(a, ()) for c in sub[r2].get(x, ())) else 2   # depth: 2 = rests on an inferred fact
                out['props'].append((a, r, Cl[k], float(mg[k]), st, fc_, fc_ >= 0.9 and bool(st), dep))   #   (noise compounds; corroboration by a
                                                                               #   second rule did not help - both share the corrupted premise)
    out['sub'] = suba
    return out


def _dw_relmod(model, cfg, ents, held, vis):
    """RELATIONAL MODULE (step 3 of the rule test, 11 Nov; inf_distill_relmod = training steps; READOUT ONLY, nothing is written).
    tools/toy_rules.py found the true composition rules against a shuffled null and applied them to new families (1.00), while a composite
    relation trained directly did not transfer (0.00). Here the same module (_rm_mine, with the fixes from the failure analysis) runs in
    sleep on the facts the STORE'S READER recorded (every relation phrase - the rule world's and the arbitrary probe relations alike; no
    relation is marked as composable): a free code per name (the entorhinal-style structure map, separate from the trunk, whose learned
    head chose the wrong rule on the GPU) and an operator per relation. Rules found at consecutive sleeps are counted. PROPOSALS: for each
    name A with an r1 fact and no recorded r fact, compose - snap - compose - snap, and propose 'A r C'; scored against the rule world's
    truth (grandchild = parent's parent, overseen = manager's manager) and RECALL of the HELD-OUT composite facts (never planted) in the
    domains visited. Also the same proposals by two STORED hops (A r1 B, B r2 C both recorded)."""
    from platypus.inference.probes import inf_rule_world
    try:
        t0 = time.time(); steps = int(getattr(cfg, 'inf_distill_relmod', 0)); W = inf_rule_world(cfg)
        pairs = {}
        for e in ents + held:
            if e['key'][0] == 'fact' and 'chain' not in e: pairs.setdefault(str(e['r']).strip(), set()).add((e['A'], e['ans']))
        WR = model.__dict__.setdefault('_rm_written', {})                     # STEP 4 (inf_distill_relmod_write): facts written at earlier sleeps -
        for (r9, a9, c9) in WR: pairs.setdefault(r9, set()).add((a9, c9))      #   hops for later chains, never evidence (provenance)
        _RM_OPT['hubguard'] = int(getattr(cfg, 'inf_rm_hubguard', 0))
        _RM_OPT['maxrel'] = int(getattr(cfg, 'inf_rm_maxrel', 24)); _RM_OPT['relreadout'] = 1
        R = _rm_mine(pairs, steps, int(cfg.seed) * 100 + 917, hist=model.__dict__.setdefault('_rm_hist', {}), derived=set(WR))
        model.__dict__['_rm_rules'] = [tuple(str(x).strip() for x in t[:3]) for t in R['rules']]   # 17 Nov: for the composing writes (inf_kmc_compose_rule)
        rels = R['rels']; mg9 = model.__dict__.setdefault('_rm_merged', set())   # 12 Nov: the paraphrase merges, kept across sleeps (paraphrase alignment)
        for a9, b9 in R['merged']: mg9.add((str(a9), str(b9)))
        if len(rels) < 2: print(f"  [RELATIONAL MODULE | visit {vis + 1}] too few relations recorded ({len(rels)})", flush=True); return
        rw = W.get('rel', {}); par, mgr = W.get('parent', {}), W.get('mgr', {})
        cl = {r: r for r in rels}
        for a, b in R['merged']: cl[a] = cl.get(b, b)
        tr = {}
        for k, m in (('grand', par), ('skip', mgr)):
            if rw.get(k): tr[cl.get(rw[k], rw[k])] = m
        true_rules = {tuple(cl.get(rw.get(x), rw.get(x)) for x in t) for t in (('parent', 'parent', 'grand'), ('mgr', 'mgr', 'skip'))}
        def truth(A, r):
            m = tr.get(r)                                                      # rule-world names: the true composite, or '-' (none exists)
            return (m.get(m.get(A)) or '-') if m is not None and A in m else None
        seen = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys())
        H_ = [h for h in W.get('held', []) if h[0] in seen]; hk = {(h[3], cl.get(rw.get(h[2]), rw.get(h[2]))): h[4] for h in H_}
        props = R['props']; hi = [p for p in props if p[3] >= 0.1]; st2 = [(p[0], p[1], p[4][0], p[3]) for p in props if p[4]]
        wr = [(p[0], p[1], c, p[3]) for p in props if p[6] for c in p[4]]
        agree = sum(1 for p in props if p[6] and p[2] in p[4]) / max(1, sum(1 for p in props if p[6]))
        def sc(pp):
            kn = [(p, truth(p[0], p[1])) for p in pp]; kn = [(p, t) for p, t in kn if t is not None]
            return len(pp), len(kn), (sum(1 for p, t in kn if p[2] == t) / len(kn) if kn else float('nan'))
        rec = lambda pp: len({(p[0], p[1]) for p in pp if hk.get((p[0], p[1])) == p[2]})
        hist = model.__dict__.get('_rm_hist', {})
        f_rule = lambda t: (f"'{t[0]}' o '{t[1]}' -> '{t[2]}' {t[3]:.2f} vs null {t[4]:.2f} (z {t[5]:+.0f}; predicts {t[6]:.2f} of its {t[7]} recorded facts; "
                            f"{hist.get(t[:3], 0)} sleeps running){'' if t[:3] in true_rules else ' FALSE RULE'}")
        nf = sum(1 for t in R['rules'] if t[:3] not in true_rules)
        miss = [t for t in true_rules if None not in t and all(x in rels for x in t) and t not in {x[:3] for x in R['rules']}]
        a1, k1, p1 = sc(props); a2, k2, p2 = sc(hi); a3, k3, p3 = sc(st2); a4, k4, p4 = sc(wr); nr = R['near']
        nw9 = 0
        if int(getattr(cfg, 'inf_distill_relmod_write', 0)):                   # STEP 4: record this sleep's writes (a rule verified 0.9+, premises stored);
            emA = {}                                                           #   distill_wake_sleep puts them in the question pool (_dw_relmod_write)
            for e in ents + held:
                if e['key'][0] == 'fact': emA.setdefault(e['A'], e)
            if int(getattr(cfg, 'inf_kmc_rulecomp_write', 0)):                 # 18 Nov ROUTE A WRITES: the model's composites through two memory reads (kmem.kma_rule_compose,
                wr = [(a9, r9, c9, 0) for (r9, a9, c9) in model.__dict__.get('_ra_written', {})]   #   at the last readout) replace the symbolic chaining
            for a9, r9, c9, _ in wr:
                if (r9, a9, c9) in WR or a9 not in emA: continue
                WR[(r9, a9, c9)] = dict(d=emA[a9]['d'], src=tuple(emA[a9].get('src') or ()), vis=vis); nw9 += 1
        print(f"  [RELATIONAL MODULE | visit {vis + 1}] {R['N']} names, {len(rels)} relations, {R['nfacts']} facts read by the store's reader"
              + (f" (paraphrases merged: {'; '.join(f'{a} = {b}' for a, b in R['merged'][:4])})" if R['merged'] else "")
              + (f" [RELATIONS KEPT {min(R['relcut'][0], R['relcut'][1])} of {R['relcut'][0]} with 4+ facts (cap {R['relcut'][1]}); small kept {R['relcut'][3]}; first cut {R['relcut'][2]}]" if R.get('relcut') else "")
              + f"; codes 64-d, {steps} steps, one-hop on its facts {R['one']:.2f} || RULES ({R['npairs']} ordered pairs; {R['cand']} beat 3 shuffled-fact nulls on the "
              f"subjects' codes [{R['cand_alt']} over the whole matrix], kept if the chain also predicts >= 0.5 of 3+ recorded composite facts, Wilson 95% lower bound >= 0.5): {len(R['rules'])} found, {nf} FALSE"
              + (f" | true rules NOT found: {'; '.join(f'{a} o {b} -> {c}' for a, b, c in miss)}" if miss else "") + " | "
              + (" | ".join(f_rule(t) for t in R['rules']) if R['rules'] else "none")
              + (f" | nearest rejected '{nr[0]}' o '{nr[1]}' -> '{nr[2]}' margin {nr[3]:+.2f}" if nr else "")
              + f" || PROPOSALS (compose, snap, compose, snap; A without that fact): {a1}, rule-world truth known for {k1}, precision {p1:.2f} | snap margin >= 0.10: {a2} ({k2} known), precision {p2:.2f}"
              f" | by two STORED hops: {a3} ({k3} known), precision {p3:.2f} | WOULD BE WRITTEN (rule verified 0.9+, premises stored): {a4} ({k4} known), precision {p4:.2f}, "
              f"latent chain agrees {agree:.2f} || HELD-OUT composites in visited domains (never planted, n {len(H_)}): proposed correctly {rec(props)}"
              f" (margin >= 0.10: {rec(hi)}; two stored hops: {rec(st2)}; would be written: {rec(wr)})"
              + (f" || WRITTEN this sleep {nw9} (in all {len(WR)})" if int(getattr(cfg, 'inf_distill_relmod_write', 0)) else "") + f" | {time.time() - t0:.0f}s", flush=True)
        if props:
            ex = [p for p in props if truth(p[0], p[1]) is not None][:2] + [p for p in props if truth(p[0], p[1]) is None][:1]
            print("    e.g. " + " || ".join(f"PROPOSED '{p[0]} {p[1]} {p[2]}.' margin {p[3]:.2f} ({'true' if truth(p[0], p[1]) == p[2] else ('wrong, true ' + str(truth(p[0], p[1])) if truth(p[0], p[1]) else 'truth unknown')})" for p in ex), flush=True)
    except Exception as e:
        _fail('inference.distill:relmod'); print(f"  [RELATIONAL MODULE] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _dw_relmod_real(model, cfg, S_, vis):
    """RELATIONAL MODULE ON REAL TEXT (11 Nov; with inf_distill_relmod and inf_reader_chunk; READOUT ONLY): the same miner (_rm_mine, every
    guard) on the fast sequence channel's records of the real text read (S_['relc']: fillers and the frames between them), the 60 commonest
    frames and the 4,000 best-connected fillers; rules found (frame o frame -> frame) and their proposals scored against the gold relations
    of the embedded Re-DocRED documents where both arguments name benchmark entities (the records themselves: about 0.26 gold offline)"""
    from platypus.inference.probes import _bench
    try:
        t0 = time.time(); RC = S_.get('relc') or {}
        if not RC: print(f"  [RELATIONAL MODULE, REAL TEXT | visit {vis + 1}] no fast-channel records", flush=True); return
        dec = lambda w: w.decode('utf-8', 'ignore') if isinstance(w, (bytes, bytearray)) else str(w)
        fc_ = {}
        for (a, r), ob in RC.items(): fc_[r] = fc_.get(r, 0) + len(ob)
        top = set(sorted(fc_, key=lambda r: -fc_[r])[:60]); deg = {}
        for (a, r), ob in RC.items():
            if r not in top: continue
            for b in ob: deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
        keep = set(sorted(deg, key=lambda n: -deg[n])[:4000]); pairs = {}; nf = 0
        for (a, r), ob in RC.items():
            if r not in top or a not in keep: continue
            for b in ob:
                if b in keep and b != a and nf < 20000: pairs.setdefault(dec(r), set()).add((dec(a), dec(b))); nf += 1
        _RM_OPT['hubguard'] = int(getattr(cfg, 'inf_rm_hubguard', 0))
        _RM_OPT['maxrel'] = int(getattr(cfg, 'inf_rm_maxrel', 24)); _RM_OPT['relreadout'] = 1
        R = _rm_mine(pairs, min(800, int(getattr(cfg, 'inf_distill_relmod', 800))), int(cfg.seed) * 100 + 919, hist=model.__dict__.setdefault('_rm_hist_real', {}))
        model.__dict__['_rm_rules_real'] = [tuple(str(x).strip() for x in t[:3]) for t in R['rules']]
        G = _bench(cfg); t2e = G['_t2e']; gold = {(min(h, t), max(h, t)) for h, t, _, _ in G['rel']}
        def ents(x):
            es = set()
            for w in str(x).split(): es |= t2e.get(w, set())
            return es
        def isgold(a, c):
            ea, ec = ents(a), ents(c)
            if not ea or not ec: return None
            return any(x != y and (min(x, y), max(x, y)) in gold for x in ea for y in ec)
        pr = [(p[0], p[1], c) for p in R['props'] for c in (p[4] or [p[2]])]; wr = [(p[0], p[1], c) for p in R['props'] if p[6] for c in p[4]]
        g1 = [isgold(a, c) for a, r, c in pr]; g1 = [x for x in g1 if x is not None]; g2 = [isgold(a, c) for a, r, c in wr]; g2 = [x for x in g2 if x is not None]
        print(f"  [RELATIONAL MODULE, REAL TEXT | visit {vis + 1}] {len(RC)} fast-channel record keys; mined {R['nfacts']} facts, {R['N']} fillers, {len(R['rels'])} frames"
              + (f" (paraphrases merged: {'; '.join(f'{a} = {b}' for a, b in R['merged'][:4])})" if R['merged'] else "")
              + (f" [RELATIONS KEPT {min(R['relcut'][0], R['relcut'][1])} of {R['relcut'][0]} with 4+ facts (cap {R['relcut'][1]}); small kept {R['relcut'][3]}; first cut {R['relcut'][2]}]" if R.get('relcut') else "")
              + f" | RULES {len(R['rules'])} ({R['cand']} beat the null): " + (" | ".join(f"'{t[0]}' o '{t[1]}' -> '{t[2]}' predicts {t[6]:.2f} of {t[7]}" for t in R['rules'][:6]) or "none")
              + f" || PROPOSALS {len(pr)}, on benchmark entities {len(g1)}, GOLD {np.mean(g1) if g1 else float('nan'):.2f} | would be written {len(wr)}, on benchmark entities {len(g2)}, "
              f"GOLD {np.mean(g2) if g2 else float('nan'):.2f} (nothing written) | {time.time() - t0:.0f}s", flush=True)
    except Exception as e:
        _fail('inference.distill:relmod_real'); print(f"  [RELATIONAL MODULE, REAL TEXT] unavailable ({type(e).__name__}: {e})"[:240], flush=True)


def _dw_relmod_write(model, cfg, S_, S_slot, ents, held, ctl, vis):
    """STEP 4 OF THE RULE TEST (11 Nov; inf_distill_relmod_write 1, with inf_distill_relmod; ONE MODEL CHANGE): the relational module's
    WRITTEN facts (a rule found against the null, verified on 0.9+ of its observed composite facts with a Wilson bound, applied through
    STORED premises only - tools/relmod_hard.py: 746 + 92 writes, all right) join the question pool as facts, taught to the trunk by the
    interleaved rows like any recorded fact; a fifth is held back by the same hash as the never-taught control. Provenance: the module
    keeps them apart (hops for later chains, never evidence for a rule), and a fact the reader later records itself replaces the written
    one. READOUT: how many written, their precision against the rule world's truth, and RECALL FROM THE TRUNK (test wording, store and
    memory off) of facts written at an earlier sleep - taught vs held back, all and the composites that were NEVER PLANTED anywhere."""
    import zlib
    from platypus.inference.probes import inf_rule_world
    from platypus.inference.namemem import _nm_layer
    if int(getattr(cfg, 'inf_rule_world_chainplant', 0)):                     # 21 Nov kra23 ROUTE B readout
        try: _dw_rule_chain(model, cfg, S_slot, vis)
        except Exception as e9: print(f"  [RULE WORLD, THE TRUNK'S OWN CHAIN] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
    WR = model.__dict__.get('_rm_written') or {}
    if not WR:
        print(f"  [RELATIONAL MODULE WRITES | visit {vis + 1}] none yet", flush=True); return ents, held
    have = {repr(e['key']) for e in ents + held}; haveAr = {(e['A'], e['r']) for e in ents + held if e['key'][0] == 'fact'}
    W = inf_rule_world(cfg); rw = W.get('rel', {}); par, mgr = W.get('parent', {}), W.get('mgr', {})
    never = {(h[3], rw.get(h[2])) for h in W.get('held', [])}
    tmap = {rw.get('grand'): par, rw.get('skip'): mgr}
    def truth(A, r):
        m = tmap.get(r)
        return (m.get(m.get(A)) or '-') if m is not None and A in m else None
    T_, H_ = [], []; rep = 0
    for (r, A, C), w in WR.items():
        e = dict(key=('fact', A, r, C), A=A, r=r, ans=C, d=w['d'], pfs=[f"{A} {r} "], seen=2, src=w['src'], rm=w['vis'])
        if int(getattr(cfg, 'inf_distill_chainform', 0)):                     # 19 Nov MODEL CHANGE (kra7): CHAIN-FORM TEACHING - a written composite is taught (and recalled)
            B9 = (model.__dict__.get('_ra_bridge') or {}).get((r, A, C))       #   as 'A <relation> B > C.' with its bridge, not 'A <relation> C.' (synthetic world, two seeds:
            if B9 and B9 not in (A, C): e['ans'] = f"{B9} > {C}"; e['chain'] = (B9, C)   #   chain teaching reaches never-taught people 0.81-0.89, direct 0.10-0.14)
        if repr(e['key']) in have or (A, r) in haveAr: rep += 1; continue    # recorded by the reader meanwhile: the observation wins
        wc9 = float(getattr(cfg, 'inf_distill_relmod_write_ctl', 0.0))        # 12 Nov POWERED STEP 4: a separate, larger held-back share for written facts
        gk9 = (repr((r, C)) if int(getattr(cfg, 'inf_distill_relmod_ctl_tail', 0)) else repr(e['key'])) + '|w'   # 18 Nov: held back BY ANSWER (all of a
        held9 = (zlib.crc32(gk9.encode()) % 1000 < wc9 * 1000) if wc9 > 0 else ctl(e)                         #   family's grandchildren together)
        if int(getattr(cfg, 'inf_belief_notrunk', 0)): held9 = True           # 8 Dec kra89: the trunk learns only what was read; written composites live as belief traces
        (H_ if held9 else T_).append(e)
    kn = [(k, truth(k[1], k[0])) for k in WR]; kn = [(k, t) for k, t in kn if t is not None]
    prec = sum(1 for k, t in kn if k[2] == t) / len(kn) if kn else float('nan')
    old = lambda L: [e for e in L if e['rm'] < vis]; nv = lambda L: [e for e in L if (e['A'], e['r']) in never]
    f = lambda x: f"{x['facts'][0]:.2f} ({x['facts'][1]})"
    cAC = {(c.get('A'), c.get('C')) for c in S_.get('conc', []) if c.get('A') is not None}   # GPU sleep 4: the held-back control answered too - the
    gen = lambda L: [e for e in L if (e['A'], e['ans']) in cAC]; nog = lambda L: [e for e in L if (e['A'], e['ans']) not in cAC]   # sleep layer's own
    def ask():                                                                 #   generic conclusions ('A is connected to C') are taught by edits
        return [_dt_recall(model, S_slot, L) for L in (old(T_), old(H_), nv(old(T_)), nv(old(H_)), nog(old(T_)), nog(old(H_)))]
    rT, rH, rTn, rHn, rTg, rHg = ask(); sub = None
    PURE9 = (inf_rule_world(cfg).get('pure') or set()) if float(getattr(cfg, 'inf_rule_world_pure', 0.0)) > 0 else set()
    if PURE9:                                                                  # 18 Nov: HELD BACK in PURE families (no composite planted in the family, none
        pH = [e for e in old(H_) if e['A'] in PURE9]; pT = [e for e in old(T_) if e['A'] in PURE9]   #   taught with the same answer): only composition
        rpT, rpH = _dt_recall(model, S_slot, pT), _dt_recall(model, S_slot, pH)
        print(f"  [RELATIONAL MODULE WRITES, PURE FAMILIES | visit {vis + 1}] families with NO planted composite ({len(PURE9)} leaves): from the trunk, test wording: "
              f"TAUGHT {f(rpT)} vs HELD BACK {f(rpH)} (a held-back one here can only come from composing the two read hops)", flush=True)
    E = model.__dict__.get('_cf_E'); mo = _nm_layer(model, cfg) if E is not None else None
    if E is not None and mo is not None and tuple(E.shape) == tuple(mo.weight.shape):
        W0 = mo.weight.detach().clone()
        try:
            with torch.no_grad(): mo.weight.copy_((W0.float() - E.float().to(W0.device)).to(W0.dtype))
            sub = ask()
        finally:
            with torch.no_grad(): mo.weight.copy_(W0)
    print(f"  [RELATIONAL MODULE WRITES | visit {vis + 1}] {len(WR)} facts written so far ({sum(1 for w in WR.values() if w['vis'] == vis)} this sleep; rule-world truth known for {len(kn)}, "
          f"precision {prec:.2f}; {sum(1 for k in WR if (k[1], k[0]) in never)} of them composites NEVER PLANTED; {rep} since recorded by the reader) -> question pool: "
          f"{len(T_)} taught, {len(H_)} held back (control){f'; CHAIN FORM (A r B > C, recalled as the whole chain) {sum(1 for e in T_ + H_ if chr(99) + chr(104) + chr(97) + chr(105) + chr(110) in e)}' if int(getattr(cfg, 'inf_distill_chainform', 0)) else ''}; {len(gen(old(T_)))} / {len(gen(old(H_)))} of the earlier ones also concluded by the sleep layer as 'A is connected to C' || "
          f"FROM THE TRUNK, test wording, written at an earlier sleep, closed-form edits IN PLACE: TAUGHT {f(rT)} vs HELD BACK {f(rH)} | NEVER PLANTED: TAUGHT {f(rTn)} vs HELD BACK {f(rHn)} | "
          f"NOT ALSO A SLEEP CONCLUSION: TAUGHT {f(rTg)} vs HELD BACK {f(rHg)}"
          + (f" || edits SUBTRACTED: TAUGHT {f(sub[0])} vs HELD BACK {f(sub[1])} | NEVER PLANTED: TAUGHT {f(sub[2])} vs HELD BACK {f(sub[3])} | NOT ALSO A SLEEP CONCLUSION: "
             f"TAUGHT {f(sub[4])} vs HELD BACK {f(sub[5])}" if sub else " || no closed-form edits"), flush=True)
    try: _dw_relmod_answers(model, S_slot, old(T_), old(H_), par, mgr, truth, rw, vis)
    except Exception as e9:
        _fail('inference.distill:relmod_answers'); print(f"  [RELATIONAL MODULE WRITES, WHAT THE TRUNK ANSWERS] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
    if int(getattr(cfg, 'inf_distill_chainform', 0)) and int(getattr(cfg, 'inf_distill_chain_conf', 0)):
        try: _dw_chain_conf(model, S_slot, [e for e in old(T_) if 'chain' in e], [e for e in old(H_) if 'chain' in e], vis)
        except Exception as e9:
            _fail('inference.distill:chain_conf'); print(f"  [CHAIN FORM, MADE-UP CHAINS] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
    return ents + T_, held + H_


def _dw_chain_conf(model, S_slot, T9, H9, vis):
    """19 Nov kra8 readout: does chain-form teaching make the TRUNK give made-up chains? (synthetic world: novel names given a well-formed chain
    0.93-0.95 after chain teaching; its own confidence separated known from novel at AUC 0.83-0.86). The trunk's greedy answer (store and memory
    off) for taught and held-back chain-form composites, and for NOVEL subjects (the subject's letters reversed: a name never read) asked the same
    relation: share giving a well-formed chain 'B > C', share right (known), and the trunk's own confidence (bits per byte of its answer)"""
    from platypus.inference.compress import _cg_auc, _cg_bits
    def run(L, novel=False):
        out = []
        pf9 = _dwg_prefetch(model, [(f"{e['A'][::-1].title() if novel else e['A']} {e['r']} ".replace('  ', ' ').encode('latin-1', 'replace'), int(S_slot(e['d'])))
                                    for e in L[:60]], 40); pf9.__enter__()   # kra75: batched answers
        for e in L[:60]:
            A = e['A'][::-1].title() if novel else e['A']; sl = int(S_slot(e['d'])); pr = f"{A} {e['r']} ".replace('  ', ' ').encode('latin-1', 'replace')
            g = _dw_greedy(model, pr, sl, 40); pt = [x.strip() for x in g.split('>')]
            q = pr + g.encode('latin-1', 'replace'); bits = _cg_bits(model, sl, [(q, len(pr), len(q))])[0] / max(1, len(q) - len(pr)) if len(q) > len(pr) else 9.0
            out.append((len(pt) == 2 and all(pt), g.strip() == e['ans'].strip(), float(bits)))
        pf9.__exit__()
        return out
    was = model.training; model.eval()
    try: rt, rh, rn = run(T9), run(H9), run(T9 + H9, True)
    finally: model.train(was)
    m_ = lambda L, j: f"{np.mean([x[j] for x in L]):.2f}" if L else 'n/a'
    kn = [x[2] for x in rt + rh]; nv = [x[2] for x in rn]
    auc = _cg_auc(-np.array(kn), -np.array(nv)) if kn and nv else float('nan')
    gt = ''
    if len(rt) >= 5 and rn:                                                    # a confidence GATE on the trunk's chain, set label-free from the TAUGHT chains (keeps 95%)
        th = float(np.quantile([x[2] for x in rt], 0.95)); ps = lambda L: [x for x in L if x[2] <= th]
        gt = (f" || CONFIDENCE GATE (bits/byte <= {th:.2f}, keeps 95% of taught): held back answered {len(ps(rh))}/{len(rh)} right {m_(ps(rh), 1)} | "
              f"novel made-up chains passing {np.mean([x[0] and x[2] <= th for x in rn]):.2f}")
    gq = ''
    try:                                                                       # 19 Nov kra13 READOUT: composite answers THROUGH THE MEMORY'S EXACT-NAME GATE - the answer is
        WRg = model.__dict__.get('_rm_written') or {}; ws9 = {(A, r) for (r, A, C) in WRg}   #   given only when (subject, relation) has a written composite; a novel subject
        gate = lambda e, novel=False: ((e['A'][::-1].title() if novel else e['A']), e['r']) in ws9   #   never has one, so the trunk's made-up chain is never shown
        nvg = [gate(e, True) for e in (T9 + H9)[:60]]; tg_ = [gate(e) for e in T9[:60]]; hg_ = [gate(e) for e in H9[:60]]
        gq = (f" || THROUGH THE MEMORY'S EXACT-NAME GATE: novel subjects answered {np.mean(nvg) if nvg else float('nan'):.2f} (made up after the gate: "
              f"{np.mean([g and x[0] for g, x in zip(nvg, rn)]) if nvg and rn else float('nan'):.2f}) | taught answered {np.mean(tg_) if tg_ else float('nan'):.2f} | held back answered "
              f"from the memory {np.mean(hg_) if hg_ else float('nan'):.2f} (the written composite; its precision is the writes' precision)")
    except Exception as e9: gq = f" || GATE readout unavailable ({type(e9).__name__})"
    print(f"  [CHAIN FORM, MADE-UP CHAINS | visit {vis + 1}] the trunk's own answer (store and memory off): TAUGHT {len(rt)} well-formed chain {m_(rt, 0)}, right {m_(rt, 1)} | "
          f"HELD BACK {len(rh)} well-formed {m_(rh, 0)}, right {m_(rh, 1)} | NOVEL subjects (never read) {len(rn)} given a well-formed chain {m_(rn, 0)} (made up) | "
          f"its confidence separates known from novel AUC {auc:.2f} (synthetic world: 0.93-0.95 made up after chain teaching; AUC 0.83-0.86)" + gt + gq, flush=True)


@torch.no_grad()
def _dw_stored(model, S_, S_slot, es, L0, bs=32):
    """12 Nov SPACED REPLAY: repr(key) -> True when the trunk completes the fact's OWN source sentence (every answer byte top-1 after the
    sentence's prefix; store and memory off); facts whose answer is not found in a stored sentence are left out (always replayed)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    out = {}; by = {}
    for e in es:
        d, pos, kd = _dw_decl(S_, e, L0, 1)
        if kd == 'src': by.setdefault(int(S_slot(e['d'])), []).append((repr(e['key']), d, pos, e['ans'].encode('latin-1', 'replace')))
    for sl, L in by.items():
        for i in range(0, len(L), bs):
            ch = L[i:i + bs]; X, _ = _ws_batch(model, [d for k, d, p, a in ch]); lg = _ws_run(model, X, sl)
            for j, (k, d, p, a) in enumerate(ch):
                n_ = min(len(a), lg.shape[1] - p)
                out[k] = n_ == len(a) and bool((lg[j, p:p + n_].argmax(-1) == torch.tensor(list(a), device=lg.device)).all())
    return out


@torch.no_grad()
@torch.no_grad()
def _dw_combined_fresh(model, cfg, vis):
    """kra182 COMBINED ANSWER AFTER ROUTE J (readout). The combined rule-world answer is printed by the distillation sleep, which runs BEFORE this sleep's
    route J and chaining (kmem): it used the LAST sleep's route J answers and chained table, fitted when the newest domain's subjects were never read
    (kra180 visit 3: route J 0.00 and chained 2 of 45 in the combined line, while route J's own readout gave composite 0.84, gated 0.79 answered, right
    1.00). Called from kmem right after route J: the same questions and step-by-step answers, every tier from THIS sleep, plus each tier alone."""
    CI = model.__dict__.get('_comb_in')
    if not CI or int(CI.get('vis', -1)) != int(vis): return
    sh, su, th, TH9, rw, LR = CI['sh'], CI['su'], CI['th'], CI['TH9'], CI['rw'], CI['LR']
    gt = lambda o: o[1] is not None and o[3] >= TH9.get(o[0][2], th)
    RJ = model.__dict__.get('_rj_ans') or {}; CF = model.__dict__.get('_chain_fn')
    from platypus.inference.epimem import _EPI as _EM9
    HOP = _EM9.get('hop2') if int(_EM9.get('hop2_vis', -9)) >= vis - (0 if int(getattr(cfg, 'inf_epi_hop2_free', 0)) else 3) else None   # kra189: same sleep only when freed
    nk = lambda r_: ' '.join(str(r_).split()); pl = lambda x: LR.get(rw[x[2]]) or LR.get(nk(rw[x[2]]))
    def tiers(L):
        T = []
        mem = {}
        if HOP is not None:
            js_ = [j for j, o in enumerate(L) if pl(o[0])]
            try:
                a1_ = HOP([f"{L[j][0][3]} {pl(L[j][0])[0]} ".encode('latin-1', 'replace') for j in js_]); k2_ = [(j, x1) for j, x1 in zip(js_, a1_) if x1]
                a2_ = HOP([x1 + b' ' + str(pl(L[j][0])[1]).encode('latin-1', 'replace') + b' ' for j, x1 in k2_]) if k2_ else []
                for (j, x1), x2 in zip(k2_, a2_):
                    if x2: mem[j] = bytes(x2).decode('latin-1', 'replace').strip()
            except Exception: mem = {}
        for j, o in enumerate(L):
            x = o[0]; rj = RJ.get((x[3], rw[x[2]])); rj = rj if (rj and int(rj[2]) == int(vis)) else None
            ca = None
            if CF is not None and int(CF[2]) == int(vis):
                try: ca = CF[0](x[3], rw[x[2]], pl(x))
                except Exception: ca = None
            T.append({'J': (rj[0] == x[4]) if (rj and rj[1]) else None, 'S': (o[2] == x[4]) if gt(o) else None,
                      'C': (ca[0] == x[4]) if (ca is not None and ca[1] >= CF[1]) else None, 'M': (mem[j] == str(x[4]).strip()) if j in mem else None})
        return T
    def fmt(L):
        if not L: return "0"
        T = tiers(L); n = len(T); out = []
        for order in (('J', 'S'), ('J', 'S', 'C'), ('J', 'S', 'C', 'M')):
            an = []
            for t in T:
                v = next((t[k] for k in order if t[k] is not None), None)
                if v is not None: an.append(v)
            out.append(f"{'+'.join(order)} answered {len(an) / n:.2f}, right {np.mean(an) if an else float('nan'):.2f}")
        al = [f"{k} alone {sum(t[k] is not None for t in T) / n:.2f} / right {np.mean([t[k] for t in T if t[k] is not None]) if any(t[k] is not None for t in T) else float('nan'):.2f}" for k in ('J', 'S', 'C', 'M')]
        return f"{n}: " + " | ".join(out) + " || " + ", ".join(al)
    print(f"  [RULE WORLD, COMBINED ANSWER AFTER ROUTE J | visit {vis + 1}] (kra182) every tier from THIS sleep (J route J gated, S step by step gated, C chaining "
          f"{'gated' if CF is not None else 'off'}, M memory two steps {'on' if HOP is not None else 'off'}): HELD BACK {fmt(sh)} || PURE FAMILIES {fmt(su)}", flush=True)


def _dw_rule_chain(model, cfg, S_slot, vis):
    """21 Nov kra23 ROUTE B: does the TRUNK compose? Rule-world composites planted with their bridge ('X is a grandchild of M > Z.') teach the
    decomposition; the HELD-BACK composites (never planted in any form) and those of PURE families (no composite planted in the family) are
    asked in the bare relation wording, store and memory off; the trunk's greedy answer is parsed as 'B > C'. Right bridge B (the leaf's
    parent / manager) and right C (the root) - a right C for a held-back leaf can only come from the trunk composing its own two hops.
    Synthetic world (tools/compose_synth.py, late chain teaching): 100 taught chains -> never taught 0.87; direct teaching 0.10-0.14."""
    from platypus.inference.probes import inf_rule_world
    W = inf_rule_world(cfg); rw = W.get('rel', {}); seen = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys())
    up = {'grand': W.get('parent', {}), 'skip': W.get('mgr', {})}; pure = W.get('pure') or set()
    def run(L):
        out = []
        for (d, s_, r2, A, C) in L[:80]:
            if seen and int(d) not in seen: continue
            m = up[r2]; B = m.get(A)
            if int(getattr(cfg, 'inf_rule_world_chainplant', 0)) >= 2:        # 21 Nov kra26: spelled steps 'A r: A r1 B; B r1 C' -> the last word of each step
                pr = f"{A} {rw[r2]}:".encode('latin-1', 'replace'); g = _dw_greedy(model, pr, int(S_slot(d)), 90)
                st = [x.strip(' .').split(' ') for x in g.split('.')[0].split(';')]; pt = [x[-1] for x in st if x and x[-1]] if len(st) == 2 else [g.strip()]
                a1 = st[0][0] if st and st[0] else ''                         # 21 Nov kra27 readout: the subject the trunk WROTE in step 1; its bridge is
                cp_, cn_ = a1 == A, len(pt) == 2 and a1 != A and m.get(a1) == pt[0]
                if int(getattr(cfg, 'inf_rule_world_chainplant', 0)) == 3: cp_, cn_ = True, False   # kra27: no subject in step 1   #   that subject's true parent = copy failure, not retrieval
            else:
                pr = f"{A} {rw[r2]} ".encode('latin-1', 'replace')
                g = _dw_greedy(model, pr, int(S_slot(d)), 40); pt = [x.strip(' .') for x in g.split('.')[0].split('>')]; cp_, cn_ = True, False
            out.append((len(pt) == 2 and all(pt), len(pt) == 2 and pt[0] == B, (pt[-1] if pt else '') == C, g.strip().startswith(C), cp_, cn_, f"{A} -> {g[:70]}"))
        return out
    was = model.training; model.eval()
    try:
        WR9 = model.__dict__.get('_rm_written') or {}; wr9 = {A9 for (r9, A9, C9) in WR9}   # 21 Nov: composites route J WROTE are taught in chain form (unless held
        pl = run([x for x in W['planted'] if x[2] in ('grand', 'skip')])                     #   back as its control), so they are excluded: NEVER WRITTEN = clean
        hp = [x for x in W['held'] if x[3] in pure and x[3] not in wr9]; hn = [x for x in W['held'] if x[3] not in pure and x[3] not in wr9]
        rp, rn = run(hp), run(hn)
        MV9 = W.get('moves') or {}; SSW9 = model.__dict__.get('_ss_written') or {}   # 12 Dec kra119 FROM THE WEIGHTS: the composites the SYSTEM WROTE (route J and step
        hw = [x for x in W['held'] if x[3] not in MV9 and (x[3] in wr9 or (rw[x[2]], x[3]) in SSW9)]   #   writes, taught in chain form) - do they take hold in the
        rw9 = run(hw) if int(getattr(cfg, 'inf_weights_readout', 0)) else []   #   weights? - and the leaves whose parent MOVED (read later): which parent and root
        mvr = []                                                               #   does the trunk give now, store and memory off?
        if int(getattr(cfg, 'inf_weights_readout', 0)):
            for A, mv in list(MV9.items())[:80]:
                if seen and int(mv['d2']) not in seen: continue
                sl9 = int(S_slot(mv['d2'])); g1 = _dw_greedy(model, f"{A} {rw[mv['r1']]} ".encode('latin-1', 'replace'), sl9, 30).split('.')[0].strip()
                r2k = 'grand' if mv['kind'] == 'parent' else 'skip'; g2 = _dw_greedy(model, f"{A} {rw[r2k]} ".encode('latin-1', 'replace'), sl9, 40)
                pt = [x.strip(' .') for x in g2.split('.')[0].split('>')]; c9 = pt[-1] if pt else ''
                mvr.append((g1 == mv['new'], g1 == mv['old'], c9 == mv['C_new'], c9 == mv['C_old']))
    finally: model.train(was)
    f = lambda L: (f"{len(L)}: chain format {np.mean([x[0] for x in L]):.2f}, bridge right {np.mean([x[1] for x in L]):.2f}, C right {np.mean([x[2] for x in L]):.2f} "
                   f"(C first, direct {np.mean([x[3] for x in L]):.2f}; subject copied {np.mean([x[4] for x in L]):.2f}, another subject written with ITS true bridge "
                   f"{np.mean([x[5] for x in L]):.2f})") if L else "0"
    ra9 = (model.__dict__.get('_dtw') or {}).get('rwa') or []
    if ra9: print(f"  [JEPA STEP-2 ALIGNMENT | visit {vis + 1}] during this visit: mean alignment loss ({getattr(cfg, 'inf_align_mode', 'cos')}; cos = 1 - cosine) {np.mean(ra9[:max(1, len(ra9) // 10)]):.3f} (first tenth of the steps) -> {np.mean(ra9[-max(1, len(ra9) // 10):]):.3f} (last tenth), {len(ra9)} steps", flush=True)
    print(f"  [RULE WORLD, THE TRUNK'S OWN CHAIN | visit {vis + 1}] greedy answer to 'A <composite relation> ' (store and memory off), parsed 'B > C': PLANTED (taught by reading) "
          f"{f(pl)} || HELD BACK, NEVER PLANTED, NEVER WRITTEN BY ROUTE J {f(rn)} || PURE FAMILIES, NEVER WRITTEN {f(rp)}", flush=True)
    if rp: print("      PURE FAMILIES, e.g. " + " | ".join(x[6] for x in rp[:4]), flush=True)
    if int(getattr(cfg, 'inf_weights_readout', 0)):
        m9 = lambda v: f"{np.mean(v):.2f}" if v else 'n/a'
        print(f"  [FROM THE WEIGHTS | visit {vis + 1}] kra119 (readout, store and memory off) COMPOSITES THE SYSTEM WROTE (taught in chain form): {f(rw9)} || "
              f"FACTS THAT MOVED (the new parent read in a later domain; the old fact never withdrawn) n {len(mvr)}: one hop - NEW parent {m9([x[0] for x in mvr])}, OLD "
              f"{m9([x[1] for x in mvr])} | composite - NEW root {m9([x[2] for x in mvr])}, OLD root {m9([x[3] for x in mvr])}", flush=True)
    if int(getattr(cfg, 'inf_edit_consol', 0)):                               # 29 Nov kra65 READOUT: EDIT CONSOLIDATION - the TRUNK ALONE (store and memory off) on the
        try:                                                                   #   composite of each TRUE edit (old fact read first, the new one since), greedy 'A <composite
            import zlib                                                        #   relation> ' parsed 'B > C': NEW vs STALE, by whether the override's NEW conclusion is
            MV9 = W.get('moves') or {}; vo9 = {int(k_): i_ for i_, k_ in enumerate((model.__dict__.get('_t2s') or {}).keys())}   #   taught (in the written pool, not held
            OV9 = model.__dict__.get('_jw_override') or {}; WRm9 = model.__dict__.get('_rm_written') or {}; wc9 = float(getattr(cfg, 'inf_distill_relmod_write_ctl', 0.0))   #   back), held back (its control), or not written
            grp = {'taught': [], 'held back': [], 'no override answer': []}; was9 = model.training; model.eval()
            try:
                for l9, mv9 in MV9.items():
                    if not (seen and int(mv9['d']) in seen and int(mv9['d2']) in seen and vo9.get(int(mv9['d']), -1) < vo9.get(int(mv9['d2']), -1)): continue
                    r2 = 'grand' if mv9['kind'] == 'parent' else 'skip'; rr9 = rw.get(r2); cn9, co9 = mv9.get('C_new'), mv9.get('C_old')
                    if not rr9 or not cn9: continue
                    ov9 = OV9.get((rr9, l9))
                    if ov9 is None: g9 = 'no override answer'
                    else:
                        hk9 = (repr((rr9, ov9)) if int(getattr(cfg, 'inf_distill_relmod_ctl_tail', 0)) else repr(('fact', l9, rr9, ov9))) + '|w'
                        held9 = wc9 > 0 and zlib.crc32(hk9.encode()) % 1000 < wc9 * 1000
                        g9 = 'held back' if held9 or (rr9, l9, ov9) not in WRm9 else 'taught'
                    gg = _dw_greedy(model, f"{l9} {rr9} ".encode('latin-1', 'replace'), int(S_slot(mv9['d2'])), 40); pt9 = [x.strip(' .') for x in gg.split('.')[0].split('>')]
                    c9 = pt9[-1] if pt9 else ''; grp[g9].append((c9 == cn9, c9 == co9))
            finally: model.train(was9)
            fq = lambda L: f"n {len(L)}: NEW {np.mean([x[0] for x in L]):.2f}, STALE {np.mean([x[1] for x in L]):.2f}" if L else "n 0"
            print(f"  [EDIT CONSOLIDATION, THE TRUNK ALONE | visit {vis + 1}] true edits (old fact read first), greedy 'A <composite relation> ' with store and memory off "
                  f"(kra65): the override's NEW conclusion TAUGHT {fq(grp['taught'])} || HELD BACK (its control) {fq(grp['held back'])} || NO OVERRIDE ANSWER (not yet "
                  f"answerable) {fq(grp['no override answer'])}", flush=True)
        except Exception as e9: print(f"  [EDIT CONSOLIDATION, THE TRUNK ALONE | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:160]})", flush=True)
    if int(getattr(cfg, 'inf_rule_steps', 0)):                                # 23 Nov kra45 STEP BY STEP ANSWERING on the rule world (the combined design: ROUTE J PLANS,
        try:                                                                   #   THE TRUNK ANSWERS EACH STEP, THE GATE CHECKS): a composite question 'A r3 ?' is answered
            from platypus.inference.realchain import _greedy_batch            #   with the relational module's LEARNED rule r3 = r1 o r2 (no rule given), hop 1 'A r1 ' by
            from platypus.inference.kmem import rm_rules_all
            LR = {str(t[2]).strip(): (str(t[0]).strip(), str(t[1]).strip()) for t in rm_rules_all(model)}   #   the trunk, hop 2 'B r2 ' on its own
            if not LR and int(getattr(cfg, 'inf_rule_steps_oracle', 0)): LR = {rw['grand']: (rw['parent'], rw['parent']), rw['skip']: (rw['mgr'], rw['mgr'])}   # local checks only
            was = model.training; model.eval()                                 #   answer B; confidence = the lower hop's mean byte log-probability; gate calibrated on the
            def steps(L):                                                      #   PLANTED composites (keeps 75% of the right ones). Real text (kra43 visit 4): 0.62 vs the
                out, Q = [], [x for x in L[:120] if not seen or int(x[0]) in seen]   #   written chain's 0.24
                for sl_ in sorted({int(S_slot(x[0])) for x in Q}):
                    q = [x for x in Q if int(S_slot(x[0])) == sl_]; pl_ = [LR.get(rw[x[2]]) for x in q]
                    qq = [(x, p_) for x, p_ in zip(q, pl_) if p_]; out += [(x, None, None, None, None) for x, p_ in zip(q, pl_) if not p_]
                    if not qq: continue
                    g1, c1 = _greedy_batch(model, [f"{x[3]} {p_[0]} ".encode('latin-1', 'replace') for x, p_ in qq], sl_, 30, lp=True)
                    b1 = [g.split('.')[0].strip() for g in g1]
                    g2, c2 = _greedy_batch(model, [f"{b} {p_[1]} ".encode('latin-1', 'replace') for b, (x, p_) in zip(b1, qq)], sl_, 30, lp=True)
                    out += [(x, b, g.split('.')[0].strip(), min(a_, b_), up[x[2]].get(x[3])) for (x, p_), b, g, a_, b_ in zip(qq, b1, g2, c1, c2)]
                return out
            sp, sh, su = steps([x for x in W['planted'] if x[2] in ('grand', 'skip')]), steps(hn), steps(hp)
            model.__dict__['_ss_last'] = {(rw[o[0][2]], o[0][3]): o[2] for o in sh + su if o[1] is not None and o[2]}   # 24 Nov kra54: the step-by-step answers (ungated) for the JEPA memory's agreement gate
            ok = [o[3] for o in sp if o[1] is not None and o[2] == o[0][4]]; th = float(np.quantile(ok, 0.25)) if ok else float('inf')
            TH9 = {}                                                           # 23 Nov kra47: the gate calibrated PER QUESTION TYPE (kra45 visit 5: one threshold from
            if int(getattr(cfg, 'inf_rule_steps_gtype', 0)):                   #   all planted composites answered none of the never-seen ones)
                for k9 in ('grand', 'skip'):
                    ok9 = [o[3] for o in sp if o[1] is not None and o[2] == o[0][4] and o[0][2] == k9]
                    if len(ok9) >= 4: TH9[k9] = float(np.quantile(ok9, 0.25))
            if int(getattr(cfg, 'inf_rule_steps_gforce', 0)): th, TH9 = -1e9, {}   # LOCAL CHECKS ONLY: the gate open, so the write / re-derive paths run
            BADC = model.__dict__.get('_ss_bad_conf') or []                   # 24 Nov kra49 SELF-CALIBRATED GATE: the threshold rises above the confidence of every
            if int(getattr(cfg, 'inf_rule_steps_selfcal', 0)) and BADC:        #   step write later RETRACTED ON CONTRADICTION (kra47 visit 5: new step writes
                th = max(th, max(BADC) + 1e-3); TH9 = {k_: max(v_, th) for k_, v_ in TH9.items()}   #   0.40 right; the 3 contradicted ones were all wrong)
            gt = lambda o: o[1] is not None and o[3] >= TH9.get(o[0][2], th)
            model.__dict__['_ss_gated'] = {(rw[o[0][2]], o[0][3]): o[2] for o in sh + su if gt(o) and o[2]}   # 7 Dec kra88: the GATED step-by-step answers (route J's stale writes, inf_kmc_rulej_stepwins)
            model.__dict__['_comb_in'] = {'sh': list(sh), 'su': list(su), 'th': th, 'TH9': dict(TH9), 'rw': dict(rw), 'LR': dict(LR), 'vis': vis}   # kra182: for the combined answer AFTER route J
            def fs(L):
                if not L: return "0"
                pl_ = [o for o in L if o[1] is not None]; g_ = [o for o in pl_ if gt(o)]
                return (f"{len(L)}: plan from a learned rule {len(pl_) / len(L):.2f} | hop 1 right {np.mean([o[1] == o[4] for o in pl_]) if pl_ else float('nan'):.2f}, "
                        f"C right {np.mean([o[2] == o[0][4] for o in pl_]) if pl_ else float('nan'):.2f} | GATED answered {len(g_) / len(L):.2f}, right when answered "
                        f"{np.mean([o[2] == o[0][4] for o in g_]) if g_ else float('nan'):.2f}")
            print(f"  [RULE WORLD, STEP BY STEP | visit {vis + 1}] route J's learned rule plans, the trunk answers each hop, the gate (t = {th:.2f}{', self-calibrated on ' + str(len(BADC)) + ' contradicted writes' if BADC and int(getattr(cfg, 'inf_rule_steps_selfcal', 0)) else ''}) checks: PLANTED {fs(sp)} || "
                  f"HELD BACK, NEVER WRITTEN {fs(sh)} || PURE FAMILIES, NEVER WRITTEN {fs(su)}", flush=True)
            RJ9 = model.__dict__.get('_rj_ans') or {}
            if RJ9:                                                            # 23 Nov kra46 COMBINED: route J's gated composite, else the step-by-step gated answer
                CA9 = model.__dict__.get('_chain_ans') or {}                   # kra177: the gated CHAINED answer (kmem) as a third tier
                nk9 = lambda a_, r_: (str(a_).strip(), ' '.join(str(r_).split()))   # kra179b: keys compared after trimming (kra178 GPU: tier 'C' still 0.00)
                CAn9 = {nk9(*k_): v_ for k_, v_ in CA9.items()}; CD9 = {'q': 0, 'entry': 0, 'gate': 0, 'fresh': 0}; CF9 = model.__dict__.get('_chain_fn')
                from platypus.inference.epimem import _EPI as _EM9               # kra182 MEMORY TWO STEPS tier: route J's plan (r1, r2); the episodic memory recalls
                HOP9 = _EM9.get('hop2') if int(getattr(cfg, 'inf_mem_twostep_tier', 0)) and int(_EM9.get('hop2_vis', -9)) >= vis - 3 else None   #   'A r1', points to B,
                MD9 = {'q': 0, 'h1': 0, 'h2': 0}                                 #   recalls 'B r2', points to C; where it abstains, no answer (readout)
                def mem2(L):
                    out9 = {}
                    if HOP9 is None: return out9
                    js_ = [j for j, (x, *_r) in enumerate(L) if (LR.get(rw[x[2]]) or LR.get(' '.join(str(rw[x[2]]).split())))]
                    if not js_: return out9
                    pl_ = {j: (LR.get(rw[L[j][0][2]]) or LR.get(' '.join(str(rw[L[j][0][2]]).split()))) for j in js_}
                    try:
                        a1_ = HOP9([f"{L[j][0][3]} {pl_[j][0]} ".encode('latin-1', 'replace') for j in js_])
                        k2_ = [(j, x1) for j, x1 in zip(js_, a1_) if x1]
                        a2_ = HOP9([x1 + b' ' + str(pl_[j][1]).encode('latin-1', 'replace') + b' ' for j, x1 in k2_]) if k2_ else []
                        MD9['q'] += len(js_); MD9['h1'] += len(k2_)
                        for (j, x1), x2 in zip(k2_, a2_):
                            if x2: out9[j] = bytes(x2).decode('latin-1', 'replace').strip(); MD9['h2'] += 1
                    except Exception as e9: MD9['err'] = f"{type(e9).__name__}: {str(e9)[:80]}"
                    return out9
                def cmb(L):
                    o_ = []; M9 = mem2(L)
                    for j9, (x, b, c_, conf, Bt) in enumerate(L):
                        rj = RJ9.get((x[3], rw[x[2]])); ca = CA9.get((x[3], rw[x[2]])) or CAn9.get(nk9(x[3], rw[x[2]]))
                        CD9['q'] += 1; CD9['entry'] += int(ca is not None); CD9['gate'] += int(bool(ca and ca[1])); CD9['fresh'] += int(bool(ca and ca[1] and ca[2] >= vis - 1))
                        if rj and rj[1]: o_.append(('J', rj[0] == x[4]))
                        elif b is not None and gt((x, b, c_, conf, Bt)): o_.append(('S', c_ == x[4]))
                        elif j9 in M9: o_.append(('M', M9[j9] == str(x[4]).strip()))   # kra182 MEMORY TWO STEPS (after route J and the step by step)
                        elif ca and ca[1] and ca[2] >= vis - 1: o_.append(('C', ca[0] == x[4]))   # kra178 FIX: this or the LAST sleep's (kmem's chaining readout runs after this one; kra177 visit 3 used none)
                        elif CF9 is not None and CF9[2] >= vis - 1:            # kra180: no stored entry - ask the chaining path directly (same gate)
                            try: rr9 = CF9[0](x[3], rw[x[2]], LR.get(rw[x[2]]) or LR.get(' '.join(str(rw[x[2]]).split())))
                            except Exception: rr9 = None
                            CD9['direct'] = CD9.get('direct', 0) + int(rr9 is not None); CD9['dgate'] = CD9.get('dgate', 0) + int(bool(rr9 and rr9[1] >= CF9[1]))
                            if rr9 is not None and rr9[1] >= CF9[1]: o_.append(('C', rr9[0] == x[4]))
                            else: o_.append(('-', None))
                        else: o_.append(('-', None))
                    if not o_: return "0"
                    an = [v for k, v in o_ if k != '-']; jn = [v for k, v in o_ if k == 'J']; sn = [v for k, v in o_ if k == 'S']; cn = [v for k, v in o_ if k == 'C']; mn = [v for k, v in o_ if k == 'M']
                    mtxt = (f" | MEMORY TWO STEPS where both abstain {len(mn) / len(o_):.2f}, right {np.mean(mn) if mn else float('nan'):.2f}" if HOP9 is not None else '')
                    return (f"{len(o_)}: answered {len(an) / len(o_):.2f} (route J {len(jn) / len(o_):.2f}, step by step where route J abstains {len(sn) / len(o_):.2f}"
                            + (f", CHAINED where both abstain {len(cn) / len(o_):.2f}" if (CA9 or CF9) else '') + "), right when answered "
                            f"{np.mean(an) if an else float('nan'):.2f} (route J {np.mean(jn) if jn else float('nan'):.2f}, step by step {np.mean(sn) if sn else float('nan'):.2f}"
                            + (f", chained {np.mean(cn) if cn else float('nan'):.2f}" if (CA9 or CF9) else '') + ")" + mtxt)
                print(f"  [RULE WORLD, COMBINED ANSWER | visit {vis + 1}] (route J and chaining from the LAST sleep - this runs before route J; see AFTER ROUTE J) route J's gated composite, else the step-by-step gated answer: HELD BACK {cmb(sh)} || "
                      f"PURE FAMILIES {cmb(su)}", flush=True)
                try:                                                           # kra179b DIAGNOSTIC (readout): why the chained tier answers nothing
                    mt9 = 'off' if HOP9 is None else ('asked %d, hop 1 answered %d, hop 2 answered %d' % (MD9['q'], MD9['h1'], MD9['h2']) + (', error ' + MD9['err'] if MD9.get('err') else ''))
                    vv9 = sorted({v_[2] for v_ in CA9.values()}); ex9 = list(CA9)[:2]; qx9 = [(x[3], rw[x[2]]) for (x, *_r) in (sh + su)[:2]]
                    print(f"  [RULE WORLD, CHAINED TIER CHECK | visit {vis + 1}] chained answers kept {len(CA9)} (from sleeps {[v_ + 1 for v_ in vv9]}) | questions {CD9['q']}: with a chained "
                          f"entry {CD9['entry']}, gate passed {CD9['gate']}, recent enough {CD9['fresh']} | asked directly (kra180) {CD9.get('direct', 0)}, gate passed {CD9.get('dgate', 0)} | MEMORY TWO STEPS (kra182) {mt9} | e.g. kept keys {ex9} vs question keys {qx9}"[:600], flush=True)
                except Exception as e9: print(f"  [RULE WORLD, CHAINED TIER CHECK | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:100]})", flush=True)
                def cmb86(L):                                                  # 7 Dec kra86 READOUT: route J and the trunk's step by step DISAGREE (kra83/85 GPU visit 4:
                    sf, dj, ds, nd = [], [], [], 0                              #   route J's held-back answers right 0.00, the step by step's 0.96): who is right, and the
                    for (x, b, c_, conf, Bt) in L:                              #   answer with the trunk's step by step FIRST (ungated where route J also answers)
                        rj = RJ9.get((x[3], rw[x[2]])); rjc = rj[0] if rj and rj[1] else None; sc = c_ if b is not None and c_ else None
                        if rjc is not None and sc is not None and rjc != sc: nd += 1; dj.append(rjc == x[4]); ds.append(sc == x[4])
                        if sc is not None and (rjc is not None or gt((x, b, c_, conf, Bt))): sf.append(sc == x[4])
                        elif rjc is not None: sf.append(rjc == x[4])
                    p8 = lambda v: f"{np.mean(v):.2f}" if v else 'n/a'
                    return f"{len(L)}: they disagree on {nd} (right: route J {p8(dj)}, step by step {p8(ds)}) | STEP FIRST answered {len(sf) / max(1, len(L)):.2f}, right {p8(sf)}"
                print(f"  [RULE WORLD, ROUTES DISAGREE | visit {vis + 1}] kra86 readout: HELD BACK {cmb86(sh)} || PURE FAMILIES {cmb86(su)}", flush=True)
            if int(getattr(cfg, 'inf_rule_steps_write', 0)):                  # 23 Nov kra47 MODEL CHANGE: STEP-BY-STEP WRITES - where route J abstained (never written),
                RW = model.__dict__.setdefault('_ra_written', {}); BR = model.__dict__.setdefault('_ra_bridge', {})   #   a GATED step-by-step answer is written as a
                WRm = model.__dict__.setdefault('_rm_written', {}); SSW = model.__dict__.setdefault('_ss_written', {})   #   composite (taught like route J's writes); every
                kp, rt, nw, okn = [], [], 0, []                                 #   earlier step write is RE-DERIVED each sleep (kept only if the gated answer is the same)
                if SSW:
                    ix9 = {(rw[x[2]], x[3]): x for x in W['held']}
                    old = [ix9[k] for k in SSW if k in ix9 and (not seen or int(ix9[k][0]) in seen)]
                    for o in steps(old):
                        x = o[0]; k = (rw[x[2]], x[3]); C0 = SSW[k][0]
                        if gt(o) and o[2] == C0: kp.append(C0 == x[4]); continue
                        if int(getattr(cfg, 'inf_rule_steps_retract_contra', 0)) and not (gt(o) and o[2] and o[2] != C0):   # 12 Dec kra117 MODEL CHANGE: a step write is
                            kp.append(C0 == x[4]); ab9 = model.__dict__.setdefault('_ss_abst', [0]); ab9[0] += 1; continue  #   retracted only when the re-derivation
                                                                       #   CONTRADICTS it (a different gated answer), not when it abstains (GPU kra108 v6: 9 step writes,
                                                                       #   all right, retracted after the gate abstained twice)
                        if int(getattr(cfg, 'inf_rule_steps_write_hyst', 0)):    # 24 Nov kra54 HYSTERESIS: a step write is dropped only after failing re-derivation at two
                            PS9 = model.__dict__.setdefault('_ss_pend', {})      #   successive sleeps (kra52 visit 10: the self-calibrated gate rose and all 96 step
                            if PS9.get(k) != vis - 1: PS9[k] = vis; kp.append(C0 == x[4]); hs9 = model.__dict__.setdefault('_ss_held', [0]); hs9[0] += 1; continue   #   writes, 0.97 right, were retracted at once)
                            PS9.pop(k, None)
                        RW.pop((k[0], k[1], C0), None); WRm.pop((k[0], k[1], C0), None); BR.pop((k[0], k[1], C0), None); SSW.pop(k, None); rt.append(C0 == x[4])
                VW9 = _dw_write_verifier(model, cfg, vis, sp, sh + su, LR, rw, gt, S_slot) if int(getattr(cfg, 'inf_rule_steps_write_verify', 0)) else None   # kra119
                vb9 = []
                for o in sh + su:
                    x = o[0]; k = (rw[x[2]], x[3])
                    if not gt(o) or k in SSW or not o[2] or o[2] in (x[3], o[1]): continue
                    if VW9 is not None and not VW9(o): vb9.append(o[2] == x[4]); continue
                    RW[(k[0], k[1], o[2])] = vis; BR[(k[0], k[1], o[2])] = o[1]; SSW[k] = (o[2], vis, float(o[3])); nw += 1; okn.append(o[2] == x[4])
                if VW9 is not None:
                    print(f"  [RULE WORLD, VERIFIED WRITES | visit {vis + 1}] kra119 MODEL CHANGE: a new step write needs both premises supported by the memory of what was read "
                          f"and not superseded ({VW9.desc}) || BLOCKED {len(vb9)} (of them right {np.mean(vb9) if vb9 else float('nan'):.2f}) | written {nw} (right "
                          f"{np.mean(okn) if okn else float('nan'):.2f})", flush=True)
                pr9 = lambda L: f"{np.mean(L):.2f}" if L else 'n/a'
                print(f"  [RULE WORLD, STEP-BY-STEP WRITES | visit {vis + 1}] MODEL CHANGE: gated step-by-step answers written where route J abstained: NEW {nw} (right {pr9(okn)}) | "
                      f"earlier step writes re-derived: KEPT {len(kp)} (right {pr9(kp)}), RETRACTED {len(rt)} (were right {pr9(rt)}) | {len(SSW)} step writes now" + (f" | kept through an abstaining re-derivation (kra117) {model.__dict__.get('_ss_abst', [0])[0]} in all" if int(getattr(cfg, 'inf_rule_steps_retract_contra', 0)) else '')
                      + (f" | held by hysteresis {model.__dict__.get('_ss_held', [0])[0]} in all" if int(getattr(cfg, 'inf_rule_steps_write_hyst', 0)) else ""), flush=True)
        except Exception as e9: print(f"  [RULE WORLD, STEP BY STEP | visit {vis + 1}] unavailable ({type(e9).__name__}: {str(e9)[:120]})", flush=True)
        finally: model.train(was)
    if int(getattr(cfg, 'inf_jmem', 0)):                                       # 24 Nov kra50: the keyed-memory JEPA beside the trunk (readout only)
        from platypus.inference.jmem import jmem_sleep
        jmem_sleep(model, cfg, vis, W, seen, rw)


_DWG = {'cache': None}                                                         # kra75: answers prefetched in batches (_dwg_prefetch)


def _dw_greedy_many(model, items, n=24, bs=64):
    """kra75 BATCHED GREEDY: the same continuation as _dw_greedy for many (prompt, slot) at once - rows of one slot run together, right-padded
    with spaces exactly as _ws_batch pads a single row (the trunk is causal and the store and memory are off, so a row's logits at its last
    byte do not depend on the padding); each row stops at its own full stop / newline / n bytes / window end"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    out = [None] * len(items); by = collections.defaultdict(list)
    for i, (pr, sl) in enumerate(items): by[int(sl)].append(i)
    for sl, ix in by.items():
        for k0 in range(0, len(ix), bs):
            ch = ix[k0:k0 + bs]; bufs = {i: bytearray(items[i][0]) for i in ch}; act = list(ch)
            for _ in range(n):
                if not act: break
                X, _m = _ws_batch(model, [bytes(bufs[i]) + b' ' for i in act]); lg = _ws_run(model, X, sl); nxt = []
                from platypus.inference.closed_form import _vec_on as _vo9, _vals as _vl9
                am9 = _vl9([lg[r, len(bufs[i]) - 1].argmax() if len(bufs[i]) - 1 < lg.shape[1] else None for r, i in enumerate(act)]) if _vo9(model) else None   # kra178
                for r, i in enumerate(act):
                    p = len(bufs[i]) - 1
                    if p >= lg.shape[1]: continue
                    c = int(am9[r]) if am9 is not None else int(lg[r, p].argmax())
                    if c in (46, 10): continue
                    bufs[i].append(c); nxt.append(i)
                act = nxt
            for i in ch: out[i] = bytes(bufs[i][len(items[i][0]):]).decode('latin-1', 'replace').strip()
    return out


def _dwg_fp(model):
    """the weights' version (in-place updates bump it): a prefetched answer is used only while no weight has changed"""
    try: return (id(model), sum(int(p._version) for p in model.parameters()))
    except Exception: return None


class _dwg_prefetch:
    """kra75: with _dwg_prefetch(model, [(prompt, slot), ...], n): ... - inside, _dw_greedy(model, prompt, slot, n) returns the batched answer
    (computed once, on entry) instead of decoding row by row; nothing is cached outside the block (the weights may change after it)"""
    def __init__(s, model, items, n=24): s.model, s.items, s.n = model, [(bytes(p), int(sl)) for p, sl in items], n
    def __enter__(s):
        try:
            if int(os.environ.get('PLATYPUS_GREEDY_BATCH', '1')) and s.items:
                u = list(dict.fromkeys(s.items)); a = _dw_greedy_many(s.model, u, s.n)
                _DWG['cache'] = {(p, sl, s.n): x for (p, sl), x in zip(u, a)}; _DWG['fp'] = _dwg_fp(s.model)
        except Exception:
            _fail('inference.distill:greedy_batch'); _DWG['cache'] = None
        return s
    def __exit__(s, *a): _DWG['cache'] = None


def _dw_greedy(model, prompt, sl, n=24):
    """the trunk's greedy continuation of PROMPT (store and memory off), up to n bytes or a full stop"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    c9 = _DWG['cache']
    if c9 is not None and _DWG.get('fp') is not None and _dwg_fp(model) == _DWG['fp']:
        k9 = (bytes(prompt), int(sl), n)
        if k9 in c9: return c9[k9]
    b = bytearray(prompt)
    for _ in range(n):
        X, _m = _ws_batch(model, [bytes(b) + b' ']); lg = _ws_run(model, X, sl)
        p = len(b) - 1
        if p >= lg.shape[1]: break
        c = int(lg[0, p].argmax())
        if c in (46, 10): break
        b.append(c)
    return bytes(b[len(prompt):]).decode('latin-1', 'replace').strip()


def _dw_relmod_answers(model, S_slot, T_, H_, par, mgr, truth, rw, vis):
    """12 Nov READOUT (after the GPU sleep-6 finding: held-back written composites answered about as often as taught ones): WHAT the trunk
    answers in the test wording for written rule-world facts, taught vs held back - RIGHT, the MIDDLE hop (the parent / manager: one hop
    instead of two), ANOTHER member of the subject's family, the relation's commonest written answer (a HUB), or other; with the mean family
    size (chance of a right guess within the family ~ 1 / size). Guessing within small families predicts right ~ 1 / size and hubs or
    family members for the rest; composition predicts right well above that."""
    def fam(m, A):
        r_ = A; seen = {A}
        while r_ in m and m[r_] not in seen: r_ = m[r_]; seen.add(r_)
        root = r_; out = set()
        for x in set(m) | set(m.values()):
            y = x; sn = {x}
            while y in m and m[y] not in sn: y = m[y]; sn.add(y)
            if y == root: out.add(x)
        return out
    hub = {}
    for e in T_ + H_: hub.setdefault(e['r'], collections.Counter())[e['ans']] += 1
    def cls(L):
        c = collections.Counter(); fs = []; ex = []
        pf9 = _dwg_prefetch(model, [(f"It is on record that {e['A']} {e['r']} ".encode('latin-1', 'replace'), int(S_slot(e['d']))) for e in L
                                    if e['r'] in (rw.get('grand'), rw.get('skip'))], 24); pf9.__enter__()   # kra75: batched answers
        for e in L:
            m = par if e['r'] == rw.get('grand') else mgr if e['r'] == rw.get('skip') else None
            if m is None: continue
            a = _dw_greedy(model, f"It is on record that {e['A']} {e['r']} ".encode('latin-1', 'replace'), int(S_slot(e['d']))); t = truth(e['A'], e['r'])
            F_ = fam(m, e['A']) - {e['A']}; fs.append(max(1, len(F_)))
            k = 'right' if a == t else 'middle hop' if a == m.get(e['A']) else 'family' if a in F_ else 'hub' if hub[e['r']] and a == hub[e['r']].most_common(1)[0][0] else 'other'
            c[k] += 1
            if len(ex) < 3: ex.append(f"{e['A']} {e['r']} -> {a or '(nothing)'} [{t}]")
        pf9.__exit__(); n = sum(c.values())
        return (" ".join(f"{k} {c[k]}" for k in ('right', 'middle hop', 'family', 'hub', 'other')) + f" of {n}, family size {np.mean(fs) if fs else float('nan'):.1f}"
                + (" | e.g. " + "; ".join(ex) if ex else ""))
    print(f"  [RELATIONAL MODULE WRITES, WHAT THE TRUNK ANSWERS | visit {vis + 1}] written at an earlier sleep, test wording, edits in place || TAUGHT: {cls(T_)} || "
          f"HELD BACK: {cls(H_)}", flush=True)


def distill_wake_sleep(model, cfg, S_, S_slot, vslot=None, oslots=()):
    """INTERLEAVED DISTILLATION (inf_distill_wake > 0; 10 Nov): at each sleep, report the visit just finished (rows used, the mean
    answer loss, recall from the trunk in test wordings for taught facts against the never-taught control fifth) and rebuild the pool of
    question rows for the next visit; during the visit, distill_wake_step adds inf_distill_wake_rows of them to each real-text training step
    (same optimiser - its Fisher whitening, the real-text loss and the dream rows apply - no burst, no separate optimiser)"""
    import zlib
    from platypus.inference.namemem import _nm_material, _NM
    vis = int(model.__dict__.get('_visit', 0)); D = model.__dict__.get('_dtw')
    pmx = int(getattr(cfg, 'inf_distill_pool_max', 0))                         # 11 Nov CAPACITY: the question pool no longer stops at the name memory's cap
    allm = _nm_material(model, cfg, S_, nmax=pmx if pmx > 0 else None)          #   (inf_nm_max): every fact the store holds (seen 2+ times, latest object)
    cct = int(getattr(cfg, 'inf_distill_conc_ctl', 0))                        # 11 Nov: 1 = EVERY conclusion held back (never asked) - a powered composition test
    ctl = lambda e: (cct and e['key'][0] == 'conclusion') or zlib.crc32(repr(e['key']).encode()) % 5 == 0   #   and every live conclusion, up to inf_distill_pool_max
    ents = [e for e in allm if not ctl(e)]; held = [e for e in allm if ctl(e)]
    if pmx > 0:
        nmm = len(model.__dict__.get('_nm_ents', []) or [])
        print(f"  [DISTILLATION, CAPACITY | visit {vis + 1}] question pool {len(ents)} facts and conclusions taught ({sum(1 for e in ents if e['key'][0] == 'conclusion')} conclusions), "
              f"{len(held)} held back as control, from {len(allm)} the store holds (budget {pmx}; the name memory keeps {nmm}, cap {int(getattr(cfg, 'inf_nm_max', 384))})", flush=True)
    f = lambda x: " | ".join(f"{k} {v[0]:.2f} ({v[1]})" for k, v in x.items()) if x else "none"
    was = _NM['force']; _NM['force'] = False
    try:
        if D is not None and D.get('probe'):
            r = _dt_recall(model, S_slot, D['probe']); h = _dt_recall(model, S_slot, D['hprobe']) if D.get('hprobe') else None
            ls = D['losses']; ak = D.get('akl') or []
            print(f"  [DISTILLATION, INTERLEAVED | visit {vis + 1}] last visit: {D['n']} training steps with {int(getattr(cfg, 'inf_distill_wake_rows', 4))} question rows each "
                  f"(weight {float(cfg.inf_distill_wake):g}), answer loss {np.mean(ls[:20]) if ls else float('nan'):.3f} (first 20) -> {np.mean(ls[-20:]) if ls else float('nan'):.3f} (last 20) | "
                  f"from the trunk, test wordings, after the visit: {len(D['probe'])} taught facts {f(r)} || CONTROL, {len(D['hprobe'])} never-taught {f(h)}"
                  + (f" | soft anchor KL during the visit {np.mean(ak[:20]):.4f} (first 20) -> {np.mean(ak[-20:]):.4f} (last 20)" if ak else ""), flush=True)
            if len(D['probe']) > 32:                                             # kra93: standard errors, and the first 32 alone (comparable with runs without it)
                se9 = lambda x: " | ".join(f"{k} {v[0]:.3f} +- {(v[0] * (1 - v[0]) / max(1, v[1])) ** 0.5:.3f} ({v[1]} questions; a fact has 1-2 wordings)" for k, v in x.items() if v[1]) if x else "none"
                r32 = _dt_recall(model, S_slot, D['probe'][:32]); h32 = _dt_recall(model, S_slot, D['hprobe'][:32]) if D.get('hprobe') else None
                print(f"  [CONSOLIDATION, BIGGER SAMPLE | visit {vis + 1}] (readout, inf_distill_probe_n) the trunk alone, test wordings, after the visit: TAUGHT {se9(r)} || "
                      f"CONTROL, never taught {se9(h)} || the first 32 alone (as without the option): taught {f(r32)}, control {f(h32)}", flush=True)
                if int(getattr(cfg, 'inf_distill_probe_rank', 0)):
                    try: _dw_probe_rank(model, S_slot, D['probe'], D.get('hprobe') or [], ents + held, vis)
                    except Exception as e9: _fail('inference.distill:probe_rank'); print(f"  [CONSOLIDATION, RANK] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
                if int(getattr(cfg, 'inf_distill_probe_recog', 0)):          # 10 Dec kra97: recognition answering (PMI against no subject, gated)
                    try: _dw_probe_recog(model, S_slot, D['probe'], D.get('hprobe') or [], ents + held, vis, k=int(getattr(cfg, 'inf_distill_probe_recog', 0)))
                    except Exception as e9: _fail('inference.distill:probe_recog'); print(f"  [CONSOLIDATION, RECOGNITION] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
                if int(getattr(cfg, 'inf_distill_probe_cands', 0)):          # 10 Dec kra99: recognition from candidates found without labels
                    try: _dw_probe_cands(model, S_, S_slot, D['probe'], D.get('hprobe') or [], ents + held, vis)
                    except Exception as e9: _fail('inference.distill:probe_cands'); print(f"  [CONSOLIDATION, RECOGNITION FROM FOUND CANDIDATES] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
                if int(getattr(cfg, 'inf_lmem', 0)):                          # 11 Dec kra100: latent memory over the model's own store + combined belief
                    try:
                        from platypus.inference.latmem import latmem_readout
                        latmem_readout(model, cfg, S_, S_slot, D['probe'], D.get('hprobe') or [], ents, vis)
                    except Exception as e9: _fail('inference.distill:lmem'); print(f"  [LATENT MEMORY, OWN STORE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
                if int(getattr(cfg, 'inf_rhead', 0)):                         # 11 Dec kra101: retrieval head on the trunk's statement states
                    try:
                        from platypus.inference.latmem import rhead_readout
                        rhead_readout(model, cfg, S_slot, D['probe'], D.get('hprobe') or [], ents, vis)
                    except Exception as e9: _fail('inference.distill:rhead'); print(f"  [RETRIEVAL HEAD] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
                if int(getattr(cfg, 'inf_cverify', 0)):                      # 11 Dec kra102: complete, then verify against the stored sentences
                    try:
                        from platypus.inference.latmem import cverify_readout
                        cverify_readout(model, cfg, S_, S_slot, D['probe'], D.get('hprobe') or [], ents, vis)
                    except Exception as e9: _fail('inference.distill:cverify'); print(f"  [COMPLETE THEN VERIFY] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        st = (D or {}).get('st') or dict(proj=0, conf=0, cut=[])
        if D is not None and int(getattr(cfg, 'inf_distill_wake_proj', 0)) and st['proj']:
            print(f"  [DISTILLATION, INTERLEAVED | visit {vis + 1}] ANCHOR PROJECTION last visit: {st['proj']} steps, question gradient in conflict with the anchor gradient "
                  f"in {st['conf']} ({st['conf'] / max(1, st['proj']):.2f}); share of the question gradient removed when in conflict: mean {np.mean(st['cut']) if st['cut'] else float('nan'):.3f}", flush=True)
        _gate_report(model, cfg, vis)
        if vslot is not None: _dw_repair(model, cfg, D, int(vslot), [int(s) for s in oslots], vis)
        _dw_ever(model, cfg, S_slot, ents, held, D, vis)
        if int(getattr(cfg, 'inf_distill_conc22', 1)): _dw_conc22(model, cfg, S_, S_slot, ents, held, vis)
        if int(getattr(cfg, 'inf_distill_false_probe', 1)):
            try: _dw_false_probe(model, cfg, S_slot, ents, held, vis, S_=S_)
            except Exception as e9: _fail('inference.distill:false_probe'); print(f"  [DISTILLATION, FALSE MEMORY PROBE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_fm_teach_read', 0)):                          # 5 Dec kra76 TEACH READ ANSWERS: facts the system answered RIGHT from a read sentence
            try:                                                                #   (the consolidation ledger) join the question pool, so sleep teaches the trunk what
                L9 = model.__dict__.get('_fm_cons', {}) or {}; have9 = {(e['A'], e['r']) for e in ents + held}   #   the store holds; a fixed fifth (by hash) is never
                add9 = []; ctl9 = 0; inp9 = 0                                  #   taught: the control (the ledger readout compares them)
                for (A9, r9, B9, d9) in sorted(L9):
                    if (A9, r9) in have9: inp9 += 1; continue
                    if _fm_teach_ctl(A9, r9, B9): ctl9 += 1; continue
                    add9.append(dict(key=('fact', A9, r9, B9), A=A9, r=r9, ans=B9, d=d9, pfs=[f"{A9} {r9} "], seen=1, src=()))
                ents.extend(add9)
                print(f"  [TEACH READ ANSWERS | visit {vis + 1}] ledger {len(L9)} facts answered right from a read sentence: already in the question pool {inp9}, "
                      f"ADDED to the pool {len(add9)}, held back as control {ctl9} (pool now {len(ents)})", flush=True)
            except Exception as e9: _fail('inference.distill:teach_read'); print(f"  [TEACH READ ANSWERS] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_copy_probe', 0)):
            try: _dw_copy_probe(model, cfg, S_slot, ents, vis)
            except Exception as e9: _fail('inference.distill:copy_probe'); print(f"  [IN-CONTEXT COPYING] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_distill_bench_recall', 1)) and str(getattr(cfg, 'inf_bench', '') or ''):
            try: _dw_bench_recall(model, cfg, S_slot, vis)
            except Exception as e9: _fail('inference.distill:bench_recall'); print(f"  [REAL-TEXT RECALL] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
            try: _dw_bench_diag(model, cfg, S_slot, vis)
            except Exception as e9: _fail('inference.distill:bench_diag'); print(f"  [REAL-TEXT RECALL, DIAGNOSTICS] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
            if int(getattr(cfg, 'inf_rt_swap_n', 0) or 0) > 0:                 # 15 Dec kra138: REAL-TEXT SWAP CONTROL (readout)
                from platypus.inference.rtread import rt_swap_readout
                rt_swap_readout(model, cfg, S_slot, vis)
            if int(getattr(cfg, 'inf_bench_swap', 0)):                          # 6 Dec kra82: NAMES ARE REPLACEABLE, measured by the trunk (readout)
                from platypus.inference.swap import bench_swap
                bench_swap(model, cfg, S_slot, vis)
        cgn9 = int(getattr(cfg, 'inf_compress_gain', 0))
        if cgn9 > 0 and (vis + 1) % cgn9 == 0 and str(getattr(cfg, 'inf_bench', '') or ''):   # 12 Nov COMPRESSION GAIN readout (inference.compress)
            from platypus.inference.compress import compress_gain
            compress_gain(model, cfg, S_slot, vis, S_)
        if int(getattr(cfg, 'inf_sstore', 0)):                                 # 13 Nov SURPRISE-GATED STORE (one model change): what it admitted
            try:
                from platypus.inference.sentences import sstore_report
                sstore_report(model, cfg, vis)
            except Exception as e9: _fail('inference.sstore:report'); print(f"  [SURPRISE GATE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        pm9 = int(getattr(cfg, 'inf_premises', 0))
        if pm9 and (vis + 1) % max(1, int(getattr(cfg, 'inf_premises_every', 2))) == 0:   # 13 Nov PREMISES AT SCALE readout (inference.premises)
            try:
                from platypus.inference.premises import premises_readout
                dv9 = [torch.cuda.current_device()] if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=dv9): premises_readout(model, cfg, S_slot, vis)
            except Exception as e9: _fail('inference.premises'); print(f"  [PREMISES AT SCALE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_store_link', 0)):                             # 13 Nov STORE LINKING (inference.compress; one model change)
            from platypus.inference.compress import store_link
            store_link(model, cfg, S_, S_slot, vis)
        if int(getattr(cfg, 'inf_distill_ns_probe', 0)): _dw_ns_probe(model, cfg, S_, S_slot, ents, vslot, oslots, vis)
        if int(getattr(cfg, 'inf_distill_comp_probe', 0)): _dw_comp_probe(model, cfg, S_, S_slot, ents, held, D, vis)
        dv_ = [torch.cuda.current_device()] if torch.cuda.is_available() else []   # 11 Nov: these readouts build small nets (global-RNG inits);
        with torch.random.fork_rng(devices=dv_):                               #   a forked RNG leaves training's random stream untouched
            if int(getattr(cfg, 'inf_distill_lchain', 0)): _dw_latent_chain(model, cfg, S_, S_slot, ents, held, D, vis)   # (local: runs with
            if int(getattr(cfg, 'inf_rollout', 0)): _dw_rollout(model, cfg, S_, S_slot, ents, held, D, vis)                 # 19 Dec kra153
            if int(getattr(cfg, 'inf_distill_opalg', 0)): _dw_opalg(model, cfg, S_, ents, held, vis)                       #  opalg diverged
            if int(getattr(cfg, 'inf_distill_relmod', 0)): _dw_relmod(model, cfg, ents, held, vis)                         #  after sleep 1)
            if int(getattr(cfg, 'inf_distill_relmod', 0)) and int(getattr(cfg, 'inf_reader_chunk', 0)): _dw_relmod_real(model, cfg, S_, vis)
        if int(getattr(cfg, 'inf_rti_write', 0)) and int(getattr(cfg, 'inf_premises', 0)):   # 13 Nov END-TO-END REAL-TEXT INFERENCE (one model change)
            try:
                from platypus.inference.premises import rti_write
                ents, held = rti_write(model, cfg, S_slot, ents, held, ctl, vis)
            except Exception as e9: _fail('inference.premises:rti_write'); print(f"  [REAL-TEXT INFERENCE WRITES] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_distill_relmod', 0)) and int(getattr(cfg, 'inf_distill_relmod_write', 0)):
            try: ents, held = _dw_relmod_write(model, cfg, S_, S_slot, ents, held, ctl, vis)
            except Exception as e9:
                _fail('inference.distill:relmod_write'); print(f"  [RELATIONAL MODULE WRITES] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_kmem', 0)):                                   # 15 Nov KEYED MEMORY readout (inference.kmem; training not changed)
            try:
                from platypus.inference.kmem import kmem_readout
                dv9 = [torch.cuda.current_device()] if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=dv9): kmem_readout(model, cfg, S_, S_slot, ents, held, vis)
            except Exception as e9: _fail('inference.kmem'); print(f"  [KEYED MEMORY] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_kmi', 0)):                                    # 15 Nov INTEGRATED KEYED MEMORY (MODEL CHANGE, inference.kmem): keys refreshed, then the readout
            try:
                from platypus.inference.kmem import kmi_refresh, kmi_readout
                dv9 = [torch.cuda.current_device()] if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=dv9):
                    kmi_readout(model, cfg, S_slot, ents, held, vis); kmi_refresh(model, cfg, ents, held, vis, S_slot)
                    if int(getattr(cfg, 'inf_kmfb', 0)):                       # 15 Nov MEMORY FEEDBACK FROM READING (readout; before the retraction)
                        from platypus.inference.kmem import kmfb_readout
                        try: kmfb_readout(model, cfg, S_slot, ents, vis)
                        except Exception as e8: _fail('inference.kmem:kmfb'); print(f"  [MEMORY FEEDBACK FROM READING] unavailable ({type(e8).__name__}: {e8})"[:240], flush=True)
                    if int(getattr(cfg, 'inf_kmc', 0)):
                        from platypus.inference.kmem import kmc_retract
                        kmc_retract(model, cfg, S_slot, ents, vis)
            except Exception as e9: _fail('inference.kmem:kmi'); print(f"  [INTEGRATED KEYED MEMORY] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_rtype', 0)) and vis % 2 == 1:                 # 15 Nov RELATION TYPES FROM THE TRUNK (inference.reltype; readout, every 2 visits)
            try:
                from platypus.inference.reltype import reltype_readout
                dv9 = [torch.cuda.current_device()] if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=dv9): reltype_readout(model, cfg, S_slot, vis)
            except Exception as e9: _fail('inference.reltype'); print(f"  [RELATION TYPES FROM THE TRUNK] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_distill_fu', 0)): _fu_sleep(model, cfg, S_, S_slot, ents, held, vslot, oslots, vis)
        sp = int(getattr(cfg, 'inf_distill_wake_spaced', 0)); sk = int(getattr(cfg, 'inf_distill_wake_selfkl', 0))
        spc = int(getattr(cfg, 'inf_distill_wake_spaced_conc', 0))             # 11 Nov: 0 = conclusions are NOT spaced (always rehearsed): the taught-wording check
        kn_ents = ents if (sk or spc) else [e for e in ents if e['key'][0] != 'conclusion']   #   runs with the closed-form edits in place, so it would take edit-held
        known = _dw_known(model, S_slot, kn_ents) if (sp or sk) else {}         #   conclusions for learned and stop the rows that give them recall WITHOUT the edits
        iv = dict((D or {}).get('iv') or {})
        if sp:
            for e in ents:
                k_ = repr(e['key'])
                if e['key'][0] == 'conclusion' and not spc: iv[k_] = 1; continue
                if k_ in known: iv[k_] = min(16, 2 * iv.get(k_, 1)) if known[k_] else 1
        rows = []; nt = 0
        from platypus.inference.closed_form import _ws_batch, _ws_run
        ctx_ = {}                                                              # 11 Nov PROMPT DISTILLATION: each fact's / conclusion's stored source sentence(s)
        pdp = int(getattr(cfg, 'inf_distill_pd_probe', 0))
        if int(getattr(cfg, 'inf_distill_wake_pd', 0)) or pdp or float(getattr(cfg, 'inf_distill_read', 0.0)) > 0:   # (also for the reading curriculum)
            it9 = S_.get('it', [])
            for e in ents + (held if pdp else []):
                ss = []
                for i9 in (e.get('src') or ())[:2]:
                    if isinstance(i9, (int, np.integer)) and 0 <= int(i9) < len(it9):
                        b9 = it9[int(i9)]['s']
                        b9 = bytes(int(v) & 255 for v in b9.tolist()) if hasattr(b9, 'tolist') and not isinstance(b9, (bytes, bytearray)) else (b9.encode('latin-1', 'replace') if isinstance(b9, str) else bytes(b9))
                        ss.append(b9.strip()[:160])
                if ss: ctx_[repr(e['key'])] = b' '.join(ss) + b' '
            if pdp: _dw_pd_probe(model, cfg, S_slot, ents, held, ctx_, vis)
            H9 = (D or {}).get('pdst')
            if H9 and H9['n']:
                print(f"  [DISTILLATION, PROMPT DISTILLATION | visit {vis + 1}] last visit: {H9['n']} rows with the source sentence in the teacher's context (T {float(getattr(cfg, 'inf_distill_wake_pd_T', 2.0)):g}); "
                      f"answer bytes the TEACHER gets right {H9['t'] / max(1, H9['b']):.2f}, the STUDENT {H9['s'] / max(1, H9['b']):.2f} (of {H9['b']}); rows without a source sentence {H9['nos']} (hard targets)", flush=True)
            if int(getattr(cfg, 'inf_distill_wake_pd', 0)):
                print(f"  [DISTILLATION, PROMPT DISTILLATION | visit {vis + 1}] {len(ctx_)} of {len(ents)} taught facts and conclusions have a stored source sentence for the teacher", flush=True)
            if float(getattr(cfg, 'inf_distill_read', 0.0)) > 0:                 # 13 Dec kra125 READING CURRICULUM (the model's own reading environment)
                RD9 = (D or {}).get('rd') or {}; m9 = lambda x: float(np.mean(x)) if x else float('nan')
                ob9, cb9 = RD9.get('open', []), RD9.get('closed', [])
                print(f"  [DISTILLATION, READING CURRICULUM | visit {vis + 1}] (inf_distill_read {float(cfg.inf_distill_read):g}) OPEN-BOOK rows: the fact's own stored source "
                      f"sentence and another fact's, in random order, then the question in a different wording; {len(ctx_)} of {len(ents)} taught facts have a source || "
                      f"last visit: {len(ob9)} open-book rows, answer loss {m9(ob9[:40]):.3f} (first 40) -> {m9(ob9[-40:]):.3f} (last 40) | closed-book rows {len(cb9)}, "
                      f"{m9(cb9[:40]):.3f} -> {m9(cb9[-40:]):.3f} (reading lowers the open-book loss below the closed-book one)"
                      + (f" | SAME-SUBJECT DISTRACTOR (inf_distill_read_same): {(D or {}).get('rd_same', [0, 0])[0]} of {(D or {}).get('rd_same', [0, 0])[1]} open-book rows got another sentence naming the same subject" if int(getattr(cfg, 'inf_distill_read_same', 0)) else '')
                      + ((lambda st9: f" | RECALLED CONTEXT (kra162 step 2, inf_distill_read_recall {float(getattr(cfg, 'inf_distill_read_recall', 0.0)):g}): {st9[0]} rows read the memory's recall, {st9[1]} abstained (no source); the recalled sentence held the answer in {st9[2] / max(1, st9[0]):.2f}" + (f"; CHECKED RECALL (kra163e): {st9[3]} rows read a recall holding the answer, {st9[4]} kept their own source (recall without the answer), abstained rows kept their own source" if len(st9) > 4 and (st9[3] or st9[4]) else "") + (lambda E9: f"; recalled at the first row after the sleep (kra163b): {E9.get('rpre_stat_last', E9.get('rpre_stat'))}; errors {len(E9.get('rerr') or [])} {(E9.get('rerr') or [''])[:1]}")(__import__('platypus.inference.epimem', fromlist=['_EPI'])._EPI))(__import__('platypus.inference.epimem', fromlist=['_EPI'])._EPI.get('rstat_last') or __import__('platypus.inference.epimem', fromlist=['_EPI'])._EPI.get('rstat') or [0, 0, 0]) if float(getattr(cfg, 'inf_distill_read_recall', 0.0)) > 0 else '')
                      + (_xinv_line(D) if float(getattr(cfg, 'inf_distill_read_xinv', 0.0)) > 0 else '')
                      + (_swap_line(D) if float(getattr(cfg, 'inf_distill_read_swap', 0.0)) > 0 else ''), flush=True)
                if int(getattr(cfg, 'inf_spread_readout', 0)) > 0: print(_spread_line(D, vis) + (f" | error {D['spread_err']}" if (D or {}).get('spread_err') else ''), flush=True)
        brd = {}
        if int(getattr(cfg, 'inf_distill_bridge', 0)):
            try: brd = _dw_bridge(cfg, S_, ents, held, vis)
            except Exception as e9:
                _fail('inference.distill:bridge'); print(f"  [DISTILLATION, BRIDGE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        from platypus.inference.jepa import cfg_seq_
        L09 = int(cfg_seq_(model)); FORMS9 = _dt_forms(cfg)
        aw9 = float(getattr(cfg, 'inf_distill_align', 0.0)); decl9 = {}; asrc9 = int(getattr(cfg, 'inf_distill_align_src', 1))
        lf9 = aw9 > 0 and int(getattr(cfg, 'inf_distill_align_lf', 0))
        held_lf9 = [e for e in held if e['key'][0] == 'fact' and zlib.crc32((repr(e['key']) + '|lf').encode()) % 2 == 0] if lf9 else []
        lfrows9 = {}; pararows9 = {}; para9 = aw9 > 0 and int(getattr(cfg, 'inf_distill_align_para', 0))
        for e in held_lf9:
            for fm in FORMS9: lfrows9.setdefault(int(S_slot(e['d'])), []).append((fm.format(A=e['A'], r=e['r']).encode('latin-1', 'replace'), repr(e['key'])))
        if aw9 > 0 or int(getattr(cfg, 'inf_distill_replay', 0)) > 0:          # 12 Nov VIEW ALIGNMENT (readout also for replay without alignment): each TAUGHT fact's declaration (control never aligned)
            A9 = (D or {}).get('al') or []
            try: ct9 = _dw_align_probe(model, S_, S_slot, (D or {}).get('probe') or [], asrc9); ch9 = _dw_align_probe(model, S_, S_slot, (D or {}).get('hprobe') or [], asrc9)
            except Exception: _fail('inference.distill:align_probe'); ct9 = ch9 = 'unavailable'
            for e in ents:
                if e['key'][0] == 'fact': decl9[repr(e['key'])] = _dw_decl(S_, e, L09, asrc9)
            if lf9:                                                            # 12 Nov LABEL-FREE ALIGNMENT: half the never-asked facts (by a second hash)
                L1 = (D or {}).get('al_lf') or []                              #   are aligned (question -> declaration, no answer label); the other half
                try:                                                           #   is the pure control (never asked, never aligned)
                    rl1 = _dt_recall(model, S_slot, (D or {}).get('lfp') or []); rp1 = _dt_recall(model, S_slot, (D or {}).get('pcp') or [])
                    al1 = _dw_align_probe(model, S_, S_slot, (D or {}).get('lfp') or [], asrc9); ap1 = _dw_align_probe(model, S_, S_slot, (D or {}).get('pcp') or [], asrc9)
                except Exception: _fail('inference.distill:align_lf_probe'); rl1 = rp1 = {}; al1 = ap1 = 'unavailable'
                ff = lambda x: " | ".join(f"{k} {v[0]:.2f} ({v[1]})" for k, v in x.items()) if x else "none"
                for e in held_lf9: decl9[repr(e['key'])] = _dw_decl(S_, e, L09, asrc9)
                print(f"  [DISTILLATION, LABEL-FREE ALIGNMENT | visit {vis + 1}] last visit: alignment loss on never-asked facts {np.mean(L1[:20]) if L1 else float('nan'):.3f} (first 20) -> "
                      f"{np.mean(L1[-20:]) if L1 else float('nan'):.3f} (last 20) | FROM THE TRUNK, test wordings: ALIGNED, NEVER ASKED {ff(rl1)} || PURE CONTROL, never asked or aligned "
                      f"{ff(rp1)} || states: aligned {al1} || pure control {ap1} | next visit: {len(held_lf9)} never-asked facts aligned, {len(held) - len(held_lf9)} pure control", flush=True)
            if para9:                                                          # 12 Nov PARAPHRASE ALIGNMENT: taught facts asked with a paraphrase of their relation
                mg = model.__dict__.get('_rm_merged') or set(); eq = {}        #   that the relational module merged (from the text) -> the stored declaration's state
                for a9, b9 in mg: eq.setdefault(a9, set()).add(b9); eq.setdefault(b9, set()).add(a9)
                for _ in range(3):
                    for r9 in list(eq): eq[r9] |= set().union(*[eq.get(x, set()) for x in eq[r9]]) - {r9}
                for e in ents:
                    if e['key'][0] != 'fact' or repr(e['key']) not in decl9: continue
                    for r2 in sorted(eq.get(str(e['r']).strip(), ())):
                        for fm in FORMS9: pararows9.setdefault(int(S_slot(e['d'])), []).append((fm.format(A=e['A'], r=r2).encode('latin-1', 'replace'), repr(e['key'])))
                LP = (D or {}).get('al_pa') or []
                try:
                    prevk = set(((D or {}).get('decl') or {}).keys()); rq8 = np.random.RandomState(int(cfg.seed) + 9797 + vis)   # 12 Nov: a LARGER sample - every
                    tp1 = [e for e in ents if e['key'][0] == 'fact' and e['r'] in _DT_PARA and repr(e['key']) in prevk]           #   taught fact of the last visit and
                    cp1 = [e for e in held if e['key'][0] == 'fact' and e['r'] in _DT_PARA]                                     #   every never-asked fact with a test
                    tp1 = [tp1[int(i)] for i in rq8.permutation(len(tp1))[:96]]; cp1 = [cp1[int(i)] for i in rq8.permutation(len(cp1))[:96]]   #   paraphrase, up to 96 each
                    inm = lambda e: _DT_PARA[e['r']] in eq.get(str(e['r']).strip(), ())
                    rr = [_dt_recall_para(model, S_slot, L) for L in ([e for e in tp1 if inm(e)], [e for e in tp1 if not inm(e)], [e for e in cp1 if inm(e)], [e for e in cp1 if not inm(e)])]
                except Exception: _fail('inference.distill:para_probe'); rr = [(float('nan'), 0)] * 4
                fr = lambda x: f"{x[0]:.2f} ({x[1]})"
                print(f"  [DISTILLATION, PARAPHRASE ALIGNMENT | visit {vis + 1}] last visit: alignment loss on paraphrased questions {np.mean(LP[:20]) if LP else float('nan'):.3f} (first 20) -> "
                      f"{np.mean(LP[-20:]) if LP else float('nan'):.3f} (last 20) | FROM THE TRUNK, the PARAPHRASED test wording ('A is a colleague of'): TAUGHT facts, the test paraphrase "
                      f"WAS merged by the module {fr(rr[0])}, was NOT {fr(rr[1])} || CONTROL (never asked or aligned) merged {fr(rr[2])}, not merged {fr(rr[3])} | merges known: "
                      f"{sorted(mg)[:8]} | next visit: {sum(len(v) for v in pararows9.values())} paraphrase rows", flush=True)
            print(f"  [DISTILLATION, VIEW ALIGNMENT | visit {vis + 1}] last visit: alignment loss (1 - cosine, weight {aw9:g}, "
                  f"{'declaration a stop-gradient target' if int(getattr(cfg, 'inf_distill_align_detach', 1)) else 'both sides trained'}) {np.mean(A9[:20]) if A9 else float('nan'):.3f} (first 20) -> "
                  f"{np.mean(A9[-20:]) if A9 else float('nan'):.3f} (last 20) | NOW, a TEST-wording question's state vs the declaration's: TAUGHT facts {ct9} | "
                  f"CONTROL, never taught or aligned: {ch9} | next visit: {len(decl9)} taught facts with a declaration, "
                  f"{sum(1 for v in decl9.values() if v[2] == 'src')} from the stored source sentence ({len(FORMS9)} question wordings)", flush=True)
        elif len(FORMS9) != len(_DT_FORMS):
            print(f"  [DISTILLATION, WORDINGS | visit {vis + 1}] {len(FORMS9)} self-written question wordings", flush=True)
        mp9 = int(getattr(cfg, 'inf_distill_multiphrase', 0)); alt9 = {}         # 2 Dec MULTI-PHRASING (local synthetic world: six stem-free phrasings carry an edit
        if mp9 >= 1:                                                           #   to never-taught wordings 0.45 vs 0.12 for three): each fact's question wordings are
            eqm = {}                                                           #   spread over its relation AND the phrasings the relational module merged with it
            for a9, b9 in (model.__dict__.get('_rm_merged') or ()):            #   from the text (same rows per fact, so no extra weight); the test paraphrases
                a9, b9 = str(a9).strip(), str(b9).strip(); eqm.setdefault(a9, {a9}).add(b9); eqm.setdefault(b9, {b9}).add(a9)   #   (_DT_PARA) are never taught
            for _ in range(3):
                for r9 in list(eqm): eqm[r9] = eqm[r9].union(*[eqm.get(x, set()) for x in eqm[r9]])
            tp9 = set(_DT_PARA.values())
            for e in ents:
                r9 = str(e['r']).strip(); al_ = sorted(x for x in eqm.get(r9, ()) if x != r9 and x not in tp9)[:mp9 - 1]
                if al_: alt9[repr(e['key'])] = [e['r']] + al_
            try:
                hasa = lambda e: any(x != str(e['r']).strip() and x not in tp9 for x in eqm.get(str(e['r']).strip(), ()))
                ra9 = [_dt_recall_para(model, S_slot, L) for L in ([e for e in ents if hasa(e)], [e for e in ents if not hasa(e)], [e for e in held if hasa(e)], [e for e in held if not hasa(e)])]
                fr9 = lambda x: f"{x[0]:.2f} ({x[1]})"
                print(f"  [DISTILLATION, MULTI-PHRASING | visit {vis + 1}] {len(alt9)} of {len(ents)} facts and conclusions taught in up to {mp9} phrasings of their relation "
                      f"(merged by the relational module; e.g. {sorted({' / '.join(v) for v in alt9.values()})[:3]}) | FROM THE TRUNK, the never-taught test paraphrase "
                      f"('A is managed by'): taught, relation HAS merged phrasings {fr9(ra9[0])}, has none {fr9(ra9[1])} || never taught: has {fr9(ra9[2])}, none {fr9(ra9[3])}", flush=True)
            except Exception as e9:
                _fail('inference.distill:multiphrase'); print(f"  [DISTILLATION, MULTI-PHRASING] readout unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        SUP9, MCT9, nsk9, nmc9 = set(), {}, 0, 0                               # 12 Dec kra119 FACTS THAT CHANGE, TAUGHT AS CORRECTIONS (MODEL CHANGE): from the READER'S
        if int(getattr(cfg, 'inf_distill_no_superseded', 0)) or int(getattr(cfg, 'inf_distill_mct', 0)):   #   own records in reading order, a fact 'A r B' is SUPERSEDED
            ord9 = {}                                                          #   when 'A r B2' was recorded after it: it is no longer taught (GPU kra108-117:
            for i9, e9 in enumerate(model.__dict__.get('_rec_fs') or []):     #   the trunk gave the OLD answer for every updated fact); the newer fact is taught
                ord9.setdefault((str(e9.get('A')), str(e9.get('r', '')).strip()), {})[str(e9.get('ans'))] = i9   #   with the trunk's OWN recall of 'A r ' in front of
            for (A9, r9), d9 in ord9.items():                                  #   it (memory-conditioned training, Wang et al. 2504.12523: the update learned as a
                if len(d9) < 2: continue                                       #   correction of what the model says now; no loss on the recall - it is prompt)
                nw9 = max(d9, key=d9.get)
                for b9 in d9:
                    if b9 != nw9: SUP9.add((A9, r9, b9))
                MCT9[(A9, r9, nw9)] = True
        for e in ents:
            k_ = repr(e['key']); sl = int(S_slot(e['d']))
            if e['key'][0] == 'fact' and (str(e['A']), str(e['r']).strip(), str(e['ans'])) in SUP9 and int(getattr(cfg, 'inf_distill_no_superseded', 0)): nsk9 += 1; continue
            mc9 = b''
            if e['key'][0] == 'fact' and int(getattr(cfg, 'inf_distill_mct', 0)) and (str(e['A']), str(e['r']).strip(), str(e['ans'])) in MCT9:
                g9 = _dw_greedy(model, f"{e['A']} {e['r']} ".encode('latin-1', 'replace'), sl, 30).split('.')[0].strip()
                if g9 and g9 != e['ans']: mc9 = f"{e['A']} {e['r']} {g9}. ".encode('latin-1', 'replace'); nmc9 += 1
            own9 = f"{e['A']} {e['r']} {e['ans']}.".encode('latin-1', 'replace')   #   (never the row's own fact as its descriptor)
            d1 = [d for d in brd.get(e['ans'], []) if d != own9] if e['key'][0] == 'fact' else None
            d2 = [d for d in brd.get(e['A'], []) if d != own9] if e['key'][0] == 'fact' else None
            nfc9 = int(getattr(cfg, 'inf_distill_forms_conc', 0))           # 17 Nov (queue 50): conclusions (no source sentences) taught in FEWER wordings
            ph9 = alt9.get(k_)
            for j9, fm in enumerate(FORMS9[:nfc9] if (nfc9 > 0 and e['key'][0] != 'fact') else FORMS9):
                pb = fm.format(A=e['A'], r=(ph9[j9 % len(ph9)] if ph9 else e['r'])).encode('latin-1', 'replace'); ab = (e['ans'] + '.').encode('latin-1', 'replace'); tl = None
                if d2:                                                         #   BRIDGE ANCHORING: the bridge as SUBJECT - its descriptor before the question,
                    rm9 = L09 - 1 - len(pb) - len(ab) - 1                          #   trimmed from the left to keep the answer in the window
                    if rm9 >= 8: pb = d2[j9 % len(d2)][-rm9:] + b' ' + pb
                if d1: ab = ab + b' ' + d1[j9 % len(d1)]                     #   the bridge as ANSWER - the same descriptor pool after it (trained bytes)
                if mc9:                                                        # kra119 MCT: the trunk's own (stale) recall before the question, trimmed to the window
                    rm8 = L09 - 1 - len(pb) - len(ab) - 1
                    if rm8 >= 8: pb = mc9[-rm8:] + pb
                if sk and known.get(k_):
                    X, _ = _ws_batch(model, [pb + ab])
                    with torch.no_grad(): lg = _ws_run(model, X, sl)[0]
                    p0 = len(pb) - 1; n_ = min(len(ab), lg.shape[0] - p0)
                    if n_ > 0: tl = F.log_softmax(lg[p0:p0 + n_].float(), -1).half(); nt += 1
                rows.append((pb, ab, sl, k_, tl, ctx_.get(k_)))
                _RD_SUBJ[k_] = str(e.get('A', '')).encode('latin-1', 'replace')
        if SUP9 or MCT9:
            print(f"  [DISTILLATION, FACTS THAT CHANGE | visit {vis + 1}] kra119 MODEL CHANGE: {len(SUP9)} recorded facts superseded by a newer record ({nsk9} not taught this "
                  f"sleep) | {len(MCT9)} newer facts, {nmc9} taught after the trunk's own stale recall (memory-conditioned)", flush=True)
        if sp or sk:
            nk = sum(known.values())
            print(f"  [DISTILLATION, INTERLEAVED | visit {vis + 1}] TAUGHT-WORDING CHECK: the trunk answers {nk} of {len(known)} taught {'facts and conclusions' if (sk or spc) else 'facts (conclusions always rehearsed)'} in a taught wording"
                  + (f" | spaced rehearsal: mean interval {np.mean([iv.get(repr(e['key']), 1) for e in ents]):.2f}, at 16: {sum(1 for e in ents if iv.get(repr(e['key']), 1) >= 16)}" if sp else "")
                  + (f" | held by KL to their own answers: {nt} rows" if sk else ""), flush=True)
        rf9 = float(getattr(cfg, 'inf_distill_refuse', 0.0))                   # 12 Nov REFUSAL ROWS: questions about FRESH names never read, in the taught
        if 0 < rf9 < 1 and rows:                                               #   wordings, answered with the refusal word - a share rf9 of each slot's pool
            RL9 = (D or {}).get('refl') or []; known9 = {e['A'] for e in ents + held} | {e['ans'] for e in ents + held}
            rr9 = np.random.RandomState(int(cfg.seed) + 9797 + vis); n0 = collections.Counter(rw[2] for rw in rows); rel9 = collections.defaultdict(list); nref9 = 0
            for e in ents: rel9[int(S_slot(e['d']))].append(e['r'])
            allr9 = sorted({e['r'] for e in ents})
            for sl, n_ in n0.items():
                for _ in range(int(round(n_ * rf9 / (1 - rf9)))):
                    nm9 = ''.join(rr9.choice(_DT_REFUSE_SYL, rr9.randint(2, 4))).capitalize()
                    if nm9 in known9: continue
                    rl_ = rel9.get(sl) or allr9; r9 = rl_[rr9.randint(len(rl_))]; fm9 = FORMS9[rr9.randint(len(FORMS9))]
                    rows.append((fm9.format(A=nm9, r=r9).encode('latin-1', 'replace'), (_DT_REFUSE + '.').encode('latin-1', 'replace'), sl, f"refuse|{nm9}|{r9}", None, None)); nref9 += 1
            print(f"  [DISTILLATION, REFUSAL ROWS | visit {vis + 1}] last visit: loss on refusal rows {np.mean(RL9[:20]) if RL9 else float('nan'):.3f} (first 20) -> "
                  f"{np.mean(RL9[-20:]) if RL9 else float('nan'):.3f} (last 20), {len(RL9)} rows | next visit: {nref9} rows about fresh names never read (share {rf9:.2f} of the pool; "
                  f"answer '{_DT_REFUSE}'; names from syllables the false-memory probe never uses; known subjects with a missing relation are NOT trained - the probe's (b) tests transfer)", flush=True)
        rs = np.random.RandomState(int(cfg.seed) + 9393 + vis)
        probe = [ents[int(i)] for i in rs.choice(len(ents), min(32, len(ents)), replace=False)] if ents else []
        hprobe = [held[int(i)] for i in rs.choice(len(held), min(32, len(held)), replace=False)] if held else []
        pn9 = int(getattr(cfg, 'inf_distill_probe_n', 32))
        if pn9 > 32:                                                             # 9 Dec kra93 BIGGER CONSOLIDATION TEST (readout): the same first 32 taught and
            rx9 = np.random.RandomState(int(cfg.seed) + 7171 + vis)              #   32 control facts, plus more from their own random stream (the training
            for L9, src9 in ((probe, ents), (hprobe, held)):                     #   draws are unchanged); [DISTILLATION, INTERLEAVED] then reports n and
                have9 = {id(e) for e in L9}; rest9 = [e for e in src9 if id(e) not in have9]   #   a standard error
                L9.extend(rest9[int(i)] for i in rx9.permutation(len(rest9))[:max(0, pn9 - len(L9))])
        bysl = {}
        for rw in rows: bysl.setdefault(rw[2], []).append(rw)
        w = {}
        if sp:
            for sl, pool in bysl.items():
                a_ = np.array([1.0 / iv.get(rw[3], 1) for rw in pool]); w[sl] = a_ / a_.sum()
        _dw_concboost(cfg, bysl, w, vis)
        if float(getattr(cfg, 'inf_distill_wake_rp', 0.0)) > 0:               # 10 Dec kra99 RETRIEVAL PRACTICE
            try: _dw_rp_weights(model, cfg, S_slot, bysl, w, ents, vis)
            except Exception as e9: _fail('inference.distill:rp'); print(f"  [RETRIEVAL PRACTICE] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        anc = {}                                                               # ANCHOR SENTENCES per slot (stored real text) for the projection
        if int(getattr(cfg, 'inf_distill_wake_proj', 0)):
            it = S_.get('it', []); real = [x for x in it if x.get('k') == 'real' and 30 <= len(x['s']) <= 200]; ra = np.random.RandomState(int(cfg.seed) + 9595 + vis)
            for x in [real[int(i)] for i in ra.permutation(len(real))]:
                sl = int(S_slot(x['d']))
                if len(anc.setdefault(sl, [])) < 64: anc[sl].append(bytes(x['s']))
        cache = None
        if float(getattr(cfg, 'inf_distill_wake_akl', 0.0)) > 0 or int(getattr(cfg, 'inf_distill_repair', 0)):
            cache = _dw_cache(model, cfg, S_, S_slot, set([int(s) for s in oslots] + ([int(vslot)] if vslot is not None else [])), vis)
            if int(getattr(cfg, 'inf_distill_wake_akl_fix', 0)):              # 9 Dec kra95 FIXED ANCHOR (after O'Neill 2026: a KL to the ORIGINAL model, not the
                FX9 = model.__dict__.setdefault('_akl_fixed', {})              #   model's own latest state, kept facts 36% vs 1%): each slot's anchor targets are
                for s9, v9 in cache.items():                                   #   frozen at the first sleep that caches it (sentences and log-probabilities)
                    if s9 not in FX9: FX9[s9] = (v9, vis)
                cache = {s9: FX9[s9][0] for s9 in cache}
                print(f"  [SOFT ANCHOR, FIXED TARGETS | visit {vis + 1}] (inf_distill_wake_akl_fix) anchor targets per slot frozen since visit: "
                      + ", ".join(f"slot {s9} v{FX9[s9][1] + 1}" for s9 in sorted(cache)), flush=True)
        hpool = {}
        if int(getattr(cfg, 'inf_distill_wake_hint', 0)):
            H = (D or {}).get('hst')
            if H and H['steps']:
                print(f"  [DISTILLATION, HINTED | visit {vis + 1}] last visit: {H['steps']} steps, positions where the name memory changes the prediction "
                      f"{H['sel'] / max(1, H['pos']):.4f} of {H['pos']:.0f} (the update's support), KL there {np.mean(H['kl'][:20]) if H['kl'] else float('nan'):.4f} (first 20) -> "
                      f"{np.mean(H['kl'][-20:]) if H['kl'] else float('nan'):.4f} (last 20)", flush=True)
            hpool, hents = _dw_hint_pool(model, cfg, S_, S_slot, ents, held, vis)
            probe = [hents[int(i)] for i in rs.choice(len(hents), min(32, len(hents)), replace=False)] if hents else []
            print(f"  [DISTILLATION, HINTED | visit {vis + 1}] pool for the next visit: {sum(len(v) for v in hpool.values())} stored real sentences naming {len(hents)} taught facts' subjects "
                  f"(sentences naming a control subject left out)", flush=True)
        rp9 = int(getattr(cfg, 'inf_distill_replay', 0)); rpl9 = {}; riv9 = {}; rw9 = {}             # 12 Nov SOURCE REPLAY: the stored source sentences of the pool's facts AND
        if rp9 > 0:                                                            #   of the control fifth (read, never asked), replayed as plain text
            R9 = (D or {}).get('rl') or []; nt9 = nc9 = 0; sp9 = int(getattr(cfg, 'inf_distill_replay_space', 0)); riv9 = dict((D or {}).get('riv') or {}); rw9 = {}
            cand9 = []
            for grp9, es9 in ((0, ents), (1, held if int(getattr(cfg, 'inf_distill_replay_ctl', 1)) else [])):
                for e in es9:
                    if e['key'][0] != 'fact': continue
                    ss9 = [x[-(L09 - 1):] for x in _dw_src_bytes(S_, e) if len(x) >= 8]
                    if ss9: cand9.append((grp9, e, ss9))
            st9 = {}
            if sp9 > 1:                                                        # 12 Nov SPACED REPLAY (retire what is stored): a fact whose own source sentence
                try: st9 = _dw_stored(model, S_, S_slot, [e for g_, e, ss_ in cand9], L09)   #   the trunk already completes has its replay interval doubled
                except Exception: _fail('inference.distill:replay_space'); st9 = {}   #   (up to inf_distill_replay_space); one it fails resets to 1
                for g_, e, ss_ in cand9:
                    k9 = repr(e['key'])
                    if k9 in st9: riv9[k9] = min(sp9, 2 * riv9.get(k9, 1)) if st9[k9] else 1
            for g_, e, ss_ in cand9:
                sl9 = int(S_slot(e['d'])); w9 = 1.0 / riv9.get(repr(e['key']), 1) if sp9 > 1 else 1.0
                rpl9.setdefault(sl9, []).extend(ss_); rw9.setdefault(sl9, []).extend([w9] * len(ss_)); nt9 += g_ == 0; nc9 += g_ == 1
            sinfo9 = ""
            if sp9 > 1 and st9:
                stT = [v for (g_, e, ss_) in cand9 for v in [st9.get(repr(e['key']))] if g_ == 0 and v is not None]
                stC = [v for (g_, e, ss_) in cand9 for v in [st9.get(repr(e['key']))] if g_ == 1 and v is not None]
                ivs = [riv9.get(repr(e['key']), 1) for g_, e, ss_ in cand9]; wt = sum(1.0 / x for x in ivs)
                sinfo9 = (f" | SPACED (max interval {sp9}): own sentence completed by taught {np.mean(stT) if stT else float('nan'):.2f} ({len(stT)}), control "
                          f"{np.mean(stC) if stC else float('nan'):.2f} ({len(stC)}); mean interval {np.mean(ivs):.2f}, at {sp9}: {sum(1 for x in ivs if x >= sp9)}; "
                          f"share of replay on facts NOT yet stored {sum(1.0 / riv9.get(repr(e['key']), 1) for g_, e, ss_ in cand9 if not st9.get(repr(e['key']))) / max(wt, 1e-9):.2f}")
            print(f"  [DISTILLATION, SOURCE REPLAY | visit {vis + 1}] last visit: {len(R9)} steps x {rp9} stored source sentences, next-byte loss "
                  f"{np.mean(R9[:20]) if R9 else float('nan'):.3f} (first 20) -> {np.mean(R9[-20:]) if R9 else float('nan'):.3f} (last 20) | next visit: sentences of "
                  f"{nt9} taught facts and {nc9} CONTROL facts (read, never asked), {sum(len(v) for v in rpl9.values())} sentences" + sinfo9, flush=True)
        rtxN9 = int(getattr(cfg, 'inf_distill_rtx', 0)); rtx9 = {}; rtxv9 = {}; rtw9 = {}   # 12 Nov REAL-TEXT REPLAY: the sentences of HALF the benchmark documents read (by
        if rtxN9 > 0 and str(getattr(cfg, 'inf_bench', '') or ''):          #   hash; the other half is the control) replayed as plain text, and alignment
            try:                                                               #   views cut from them (question: lead-in + subject + words up to an object;
                from platypus.inference.probes import _bench                   #   declaration: the sentence up to that object) - no labels, no templates
                Gb = _bench(cfg); R1 = (D or {}).get('rtxl') or []; A1 = (D or {}).get('rtxa') or []; nd9 = nv9 = nt9 = 0
                ttl9 = int(getattr(cfg, 'inf_distill_rtx_title', 0))
                vis9_ = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys())
                for d9 in sorted(vis9_):
                    sl9 = _rtx_slot(cfg, S_slot, d9, vis9_)
                    if sl9 is None: continue
                    for di9, doc9 in enumerate(Gb['docs'].get(str(d9), [])):
                        if not _rtx_rep(d9, di9): continue
                        ss9 = [x for x in re.split(r'(?<=[.!?])\s+', doc9) if len(x) >= 20]
                        if not ss9: continue
                        m9 = re.match(r"(?:[A-Z][\w'\-]*)(?:\s+(?:of|de|the|and)?\s*[A-Z][\w'\-]*)*", ss9[0]); tt9 = m9.group(0) if m9 else None
                        if ttl9 and tt9:                                       # 13 Nov TITLE FOR PRONOUN (inf_distill_rtx_title): a replayed sentence that opens
                            ss9b = []                                          #   with He / She / It / They (His / Her / Its / Their) is replayed with the
                            for x in ss9:                                      #   document's title in its place ('Title's' for the possessives) - Wikipedia
                                p9 = next((p for p in _RTX_PRON[:8] if x.startswith(p)), None)   # openings are about their title (offline: the title is
                                if p9 is None or x is ss9[0]: ss9b.append(x); continue           # the pronoun's antecedent 0.55, chance 0.21)
                                ss9b.append(tt9 + ("'s " if p9 in ('His ', 'Her ', 'Its ', 'Their ') else ' ') + x[len(p9):]); nt9 += 1
                            ss9 = ss9b
                        rtx9.setdefault(sl9, []).extend(x.encode('latin-1', 'replace')[:L09 - 1] for x in ss9); nd9 += 1
                        if int(getattr(cfg, 'inf_distill_rtx_align', 1)) and aw9 > 0:
                            for x in ss9:
                                v9 = _rtx_views(x, tt9, L09); rtxv9.setdefault(sl9, []).extend(v9); nv9 += len(v9)
                print(f"  [DISTILLATION, REAL-TEXT REPLAY | visit {vis + 1}] last visit: {len(R1)} steps x {rtxN9} benchmark sentences, next-byte loss "
                      f"{np.mean(R1[:20]) if R1 else float('nan'):.3f} (first 20) -> {np.mean(R1[-20:]) if R1 else float('nan'):.3f} (last 20); alignment on real-text views "
                      f"{np.mean(A1[:20]) if A1 else float('nan'):.3f} -> {np.mean(A1[-20:]) if A1 else float('nan'):.3f} | next visit: {nd9} documents replayed (half; the other half "
                      f"read once, the control), {sum(len(v) for v in rtx9.values())} sentences, {nv9} views"
                      + (f", {nt9} pronoun-led sentences replayed with the document's title for the pronoun" if ttl9 else ''), flush=True)
                if int(getattr(cfg, 'inf_rti_evidence', 0)):                  # 13 Nov EVIDENCE REPLAY (inference.premises; cg27a_rti2's one model change)
                    from platypus.inference.premises import rti_evidence
                    ev9 = rti_evidence(cfg, S_slot, vis9_)
                    for sl9_, v9_ in ev9.items(): rtx9.setdefault(sl9_, []).extend(x[:L09 - 1] for x in v9_)
                    print(f"  [REAL-TEXT INFERENCE EVIDENCE | visit {vis + 1}] {sum(len(v) for v in ev9.values())} premise statements of written inferences join the "
                          f"real-text replay pool (slots {sorted(ev9)})", flush=True)
                spx9 = float(getattr(cfg, 'inf_distill_rtx_space', 0.0))
                if spx9 > 0 and rtx9:                                          # 12 Nov REPLAY BY STORAGE CHECK (inf_distill_rtx_space = alpha): before each
                    rtw9 = _rtx_weights(model, rtx9, spx9, vis)                #   visit the trunk reads every replayed sentence; sentences it already predicts
            except Exception as e9:
                _fail('inference.distill:rtx'); print(f"  [DISTILLATION, REAL-TEXT REPLAY] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True); rtx9 = {}; rtxv9 = {}
        lfk9 = set(repr(e['key']) for e in held_lf9); pc9 = [e for e in held if e['key'][0] == 'fact' and repr(e['key']) not in lfk9]; rq9 = np.random.RandomState(int(cfg.seed) + 9696 + vis)
        lfp9 = [held_lf9[int(i)] for i in rq9.choice(len(held_lf9), min(32, len(held_lf9)), replace=False)] if held_lf9 else []
        pcp9 = [pc9[int(i)] for i in rq9.choice(len(pc9), min(32, len(pc9)), replace=False)] if (lf9 and pc9) else []
        rtir9 = []                                                             # 14 Nov RTI DOSE (inf_rti_rows): the taught real-text inferences' own rows
        if int(getattr(cfg, 'inf_rti_rows', 0)):
            try:
                from platypus.inference.premises import _PM as _PM9, _RTI_R as _RR9
                kk9 = {repr(('fact', A9, _RR9, C9)) for (A9, C9) in (_PM9.get('rti') or {})}
                rtir9 = [rw for rw in rows if rw[3] in kk9]
                if int(getattr(cfg, 'inf_rti_chain', 0)):                      # 20 Nov kra16 CHAIN FORM: every dose row also given after its inference's premises
                    ch9 = {repr(('fact', A9, _RR9, C9)): w9['chain'] for (A9, C9), w9 in (_PM9.get('rti') or {}).items() if w9.get('chain')}   #   (premises.py), so
                    chr9 = []                                                  #   about half the dose rows sampled are chains: '<A-B>. <B-C>. <question> <answer>'
                    for rw in rtir9:
                        if rw[3] in ch9:
                            rm9 = L09 - 1 - len(rw[1]) - 1; pb9 = (ch9[rw[3]] + ' ').encode('latin-1', 'replace') + rw[0]
                            if rm9 >= len(rw[0]) + 8: chr9.append((pb9[-rm9:],) + tuple(rw[1:]))
                    print(f"  [CHAIN FORM DOSE | visit {vis + 1}] {len(chr9)} chain rows (premises before the question) for {len(ch9)} inferences with premises, "
                          f"added to {len(rtir9)} plain dose rows", flush=True); rtir9 = rtir9 + chr9
            except Exception: _fail('inference.distill:rti_rows')
            print(f"  [REAL-TEXT INFERENCE DOSE | visit {vis + 1}] next visit: {len(rtir9)} rows of taught real-text inferences, {int(getattr(cfg, 'inf_rti_rows', 0))} of them "
                  f"added to every question-row step (on top of the pool's own rows)", flush=True)
        rret9 = []                                                             # 14 Nov RETRACTION (inf_rret): unlikelihood rows for retracted inferences
        if int(getattr(cfg, 'inf_rret', 0)):
            for e in (model.__dict__.get('_rret_x') or []):
                sl9 = int(S_slot(e['d']))
                for fm in FORMS9: rret9.append((fm.format(A=e['A'], r=e['r']).encode('latin-1', 'replace'), (e['ans'] + '.').encode('latin-1', 'replace'), sl9))
            npu9 = 0
            for e in (model.__dict__.get('_rti_plainul') or []):            # 7 Dec kra87 PROVENANCE CONTRAST: the taught hedged inference's answer under the PLAIN
                sl9 = int(S_slot(e['d']))                                      #   wording joins the unlikelihood rows (read-as-fact pushed down)
                for fm in FORMS9: rret9.append((fm.format(A=e['A'], r=e['r0']).encode('latin-1', 'replace'), (e['ans'] + '.').encode('latin-1', 'replace'), sl9)); npu9 += 1
            if npu9: print(f"  [PROVENANCE CONTRAST | visit {vis + 1}] next visit: {npu9} plain-wording unlikelihood rows for {len(model.__dict__.get('_rti_plainul') or [])} taught hedged inferences", flush=True)
            print(f"  [RETRACTION | visit {vis + 1}] next visit: {len(model.__dict__.get('_rret_x') or [])} retracted inferences, {len(rret9)} unlikelihood rows, "
                  f"{int(getattr(cfg, 'inf_rret_rows', 8))} a step at weight {float(getattr(cfg, 'inf_rret_w', 0.1)):g}", flush=True)
        rwal9 = {}                                                             # 22 Nov kra30 JEPA STEP-2 ALIGNMENT (inf_rule_world_align): planted chain composites in
        if float(getattr(cfg, 'inf_rule_world_align', 0.0)) > 0 and int(getattr(cfg, 'inf_rule_world_chainplant', 0)) == 1:   #   visited domains -> (the chain's
            try:                                                               #   prompt where it predicts the root 'A r2 B > ', the bridge's own premise prompt 'B r1 ')
                from platypus.inference.probes import inf_rule_world
                W9 = inf_rule_world(cfg); rw9_ = W9.get('rel', {}); seen9 = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys())
                up9 = {'grand': ('parent', W9.get('parent', {})), 'skip': ('mgr', W9.get('mgr', {}))}
                for (d9, s9_, r29, A9, C9) in W9['planted']:
                    if r29 not in up9 or (seen9 and int(d9) not in seen9): continue
                    r19, m9 = up9[r29]; B9 = m9.get(A9)
                    if B9: rwal9.setdefault(int(S_slot(d9)), []).append((f"{A9} {rw9_[r29]} {B9} > ".encode('latin-1', 'replace'), f"{B9} {rw9_[r19]} ".encode('latin-1', 'replace')))
                    if B9 and int(getattr(cfg, 'inf_rule_world_align_step', 2)) == 3:   # 22 Nov kra31: STEP 1 too - 'A r2 ' (predicts the bridge) ~ 'A r1 ' (its premise)
                        rwal9.setdefault(int(S_slot(d9)), []).append((f"{A9} {rw9_[r29]} ".encode('latin-1', 'replace'), f"{A9} {rw9_[r19]} ".encode('latin-1', 'replace')))
            except Exception: _fail('inference.distill:rwal')
            print(f"  [JEPA STEP-2 ALIGNMENT | visit {vis + 1}] next visit: {sum(len(v) for v in rwal9.values())} planted chains: the state where 'A r2 B > ' predicts the root "
                  f"pulled to the state of the bridge's premise 'B r1 ' (stop-gradient){' + STEP 1: A r2 ~ A r1' if int(getattr(cfg, 'inf_rule_world_align_step', 2)) == 3 else ''}, weight {float(getattr(cfg, 'inf_rule_world_align', 0.0)):g}, 8 a step", flush=True)
        rch9 = None                                                            # 22 Nov REAL-TEXT CHAINS (inf_rchain; realchain.py): readout of the last visit's
        if int(getattr(cfg, 'inf_rchain', 0)):                                 #   chains, then the next visit's premise / chain / alignment rows
            try:
                from platypus.inference.realchain import rchain_readout, rchain_rows
                sn9 = sorted(int(k) for k in (model.__dict__.get('_t2s') or {}).keys()) or [0]; rsl9 = int(S_slot(1 if 1 in sn9 else sn9[-1]))
                rchain_readout(model, cfg, vis, rsl9, model.__dict__.get('_dtw'))
                rch9 = rchain_rows(cfg, vis, rsl9)
                print(f"  [REAL-TEXT CHAINS | visit {vis + 1}] next visit: {len(rch9['prem'])} premise rows ({int(getattr(cfg, 'inf_rchain_frames', 2))} wordings), "
                      f"{len(rch9['chain'])} chain rows, {len(rch9['align'])} alignment pairs (weight {float(getattr(cfg, 'inf_rchain_align', 0.0)):g}); "
                      f"{int(getattr(cfg, 'inf_rchain_rows', 8))} rows a step", flush=True)
            except Exception as e9:
                _fail('inference.distill:rchain'); print(f"  [REAL-TEXT CHAINS] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True); rch9 = None
        if int(getattr(cfg, 'inf_lc', 0)) and (vis + 1) % max(1, int(getattr(cfg, 'inf_lc_every', 2))) == 0:   # 8 Dec kra90 LEARNED LATENT COMPOSITION on
            try:                                                               #   the trunk's codes of the distant records (readout; latcomp.py)
                from platypus.inference.latcomp import lc_readout
                lc_readout(model, cfg, vis)
            except Exception as e9:
                _fail('inference.distill:latcomp'); print(f"  [LATENT COMPOSITION] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        if int(getattr(cfg, 'inf_mquake', 0)) > 0:                            # 26 Nov MQuAKE PORT: the trunk's step-by-step multi-hop answers (readout only)
            try:
                from platypus.inference.mquake import mq_trunk_readout
                mq_trunk_readout(model, cfg, vis, S_slot, set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys()))
            except Exception as e9:
                _fail('inference.distill:mquake'); print(f"  [MQuAKE PORT] unavailable ({type(e9).__name__}: {e9})"[:240], flush=True)
        model.__dict__['_dtw'] = dict(rd=dict(open=[], closed=[]), rch=rch9, rchl=[], rcha=[], rwal=rwal9, rwa=[], vis9=vis, rret=rret9, rretl=[], rtir=rtir9, rtil=[], rtx=rtx9, rtxw=rtw9, rtxv=rtxv9, rtxl=[], rtxa=[], para=pararows9, al_pa=[], riv=riv9, rpw=rw9, lf=lfrows9, al_lf=[], lfp=lfp9, pcp=pcp9, rpl=rpl9, rl=[], decl=decl9, al=[], pdst=dict(n=0, b=0, t=0, s=0, nos=0), bysl=bysl, w=w, iv=iv, rs=np.random.RandomState(int(cfg.seed) + 9494 + vis), n=0, losses=[], akl=[], probe=probe, hprobe=hprobe,
                                      anc=anc, cache=cache, hpool=hpool, st=dict(proj=0, conf=0, cut=[]))
    finally: _NM['force'] = was


def _dw_concboost(cfg, bysl, w, vis):
    """17 Nov (queue 49, inf_distill_wake_concboost): CONCLUSION ROWS SAMPLED x 1/decay - the question budget stays as decayed (forgetting as
    B6), but conclusions (no source sentences to replay) get the share they had before the decay. Edits w (slot -> row probabilities) in place."""
    dc9 = float(getattr(cfg, 'inf_distill_wake_decay', 1.0))
    if not int(getattr(cfg, 'inf_distill_wake_concboost', 0)) or dc9 >= 1.0 or not bysl: return
    f9 = (1.0 / dc9) ** max(0, int(vis) - int(getattr(cfg, 'inf_distill_wake_decay_from', 2))); ncb9 = 0; sh9 = []
    for sl, pool in bysl.items():
        a_ = np.asarray(w[sl], float) * len(pool) if sl in w else np.ones(len(pool))
        isc = np.array([not (str(rw[3]).startswith("('fact'") or str(rw[3]).startswith('refuse|')) for rw in pool], bool); ncb9 += int(isc.sum())
        a_ = a_ * np.where(isc, f9, 1.0); w[sl] = a_ / a_.sum(); sh9.append(float(w[sl][isc].sum()))
    nall9 = max(1, sum(len(v) for v in bysl.values()))
    print(f"  [DISTILLATION, CONCLUSION BOOST | visit {vis + 1}] {ncb9} conclusion rows of {nall9} sampled x{f9:.1f} (the inverse of the question decay at this "
          f"visit; the question budget unchanged) | their share of samples {np.mean(sh9) if sh9 else 0.0:.3f} (uniform {ncb9 / nall9:.3f})", flush=True)


def _kmc_pending(cfg, items):
    """15 Nov CONSOLIDATION THROUGH THE MEMORY (inf_kmc; MODEL CHANGE of cg27a_kmc): rows of written real-text inferences that are NOT yet
    judged-and-kept - unjudged, or flagged by the retraction trigger - teach the MEMORY only, never the trunk. The trunk learns an inference
    only after it was judged on later reading and kept, so a retracted inference never reaches it. Returns the row indices to skip."""
    if not int(getattr(cfg, 'inf_kmc', 0)): return set()
    from platypus.inference.premises import _PM, _RTI_R
    W = _PM.get('rti') or {}; out = set()
    for r9, it in enumerate(items):
        k = str(it[3]) if len(it) > 3 else ''
        if _RTI_R not in k: continue
        try:
            key = __import__('ast').literal_eval(k); w = W.get((key[1], key[3]))
        except Exception: w = None
        if w is None or w.get('judged') is None or w.get('flag'): out.add(r9)
        elif int(getattr(cfg, 'inf_kmc_useful', 0)) == 3:                      # 17 Nov WIDER KEEP RULE: kept AND (useful OR typed-confirmed: more confirmations
            if not ((w.get('use') is not None and w['use'] > float(getattr(cfg, 'inf_kmc_useful_thr', 0.0))) or float(w.get('cc', 0.0)) > 0): out.add(r9)   #   than contradictions)
        elif int(getattr(cfg, 'inf_kmc_useful', 0)) == 2:                      # 16 Nov JUDGE AND NOT HARMFUL: only kept inferences MEASURED as not useful
            if w.get('use') is not None and w['use'] <= float(getattr(cfg, 'inf_kmc_useful_thr', 0.0)): out.add(r9)   #   stay memory-only; no feedback passes
        elif int(getattr(cfg, 'inf_kmc_useful', 0)) and not (w.get('use') is not None and w['use'] > float(getattr(cfg, 'inf_kmc_useful_thr', 0.0))):
            out.add(r9)                                                        # 16 Nov USEFULNESS: kept AND useful (the memory saved bits on its later text)
    return out


_RD_SYL = ['zor', 'vak', 'mel', 'brin', 'tas', 'quo', 'fen', 'dril', 'kas', 'lum', 'ost', 'yer', 'pim', 'gal', 'rud', 'sev', 'nix', 'tor', 'bel', 'cav']


def _rd_name(rs):
    """kra128: a fresh made-up name (two or three syllables, capitalised) for a name-swapped reading row"""
    return ''.join(_RD_SYL[rs.randint(len(_RD_SYL))] for _ in range(2 + rs.randint(2))).capitalize().encode()


def _xinv_spans(row, sj, ans, own0, own1):
    """kra127: the two statements of an open-book row that link the subject sj and the answer ans - in the row's own source part
    [own0, own1) and in the question+answer - as (end of first name, end of second name, relation span start, end); None if not found"""
    q0 = len(row[0]); qa = row[0] + row[1]; out = []
    a = row[0].rfind(sj, own1)                                                 # the question: subject ... relation ... answer
    if a >= 0 and q0 - (a + len(sj)) >= 2: out.append((a + len(sj) - 1, q0 + len(ans) - 1, a + len(sj), q0))
    else: return None
    seg = qa[own0:own1]; i = seg.rfind(sj); j = seg.find(ans, i + len(sj)) if i >= 0 else -1
    if i >= 0 and j > i + len(sj) + 1 and j - i < 96: out.append((own0 + i + len(sj) - 1, own0 + j + len(ans) - 1, own0 + i + len(sj), own0 + j))
    else:
        j = seg.rfind(ans); i = seg.find(sj, j + len(ans)) if j >= 0 else -1
        if j >= 0 and i > j + len(ans) + 1 and i - j < 96: out.append((own0 + j + len(ans) - 1, own0 + i + len(sj) - 1, own0 + j + len(ans), own0 + i))
        else: return None
    return out


def _spread_stats(Z):
    """(effective rank (RankMe: exp entropy of the centred singular values), excitation (SADL: geometric mean of the centred covariance
    eigenvalues over the mean uncentred energy, on a fixed random 16-dim projection; 1 isotropic, near 0 collapsed)) of rows Z (n, d)"""
    Z = Z.float()
    if Z.shape[0] > 1024: Z = Z[torch.randperm(Z.shape[0], generator=torch.Generator().manual_seed(0))[:1024].to(Z.device)]
    Zc = Z - Z.mean(0, keepdim=True); sv = torch.linalg.svdvals(Zc); p = sv / sv.sum().clamp(min=1e-12); rk = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
    P = torch.randn(Z.shape[1], 16, generator=torch.Generator().manual_seed(1)).to(Z.device) / Z.shape[1] ** 0.5; Y = Z @ P; Yc = Y - Y.mean(0, keepdim=True)
    ev = torch.linalg.eigvalsh(Yc.T @ Yc / Y.shape[0]).clamp(min=1e-12); en = float((Y * Y).mean(0).mean()) + 1e-12
    return rk, float(torch.exp(ev.log().mean())) / en


@torch.no_grad()
def _spread_probe(model, X, sl, D):
    """the trunk's states at each block's input (the residual stream, before the block's normalization) and after it, on this step's rows"""
    from platypus.inference.closed_form import _ws_run
    cap = []; hs = [b.register_forward_pre_hook(lambda m_, a_: cap.append((m_, a_[0].detach()))) for b in model.blocks]
    try: _ws_run(model, X, sl)
    finally:
        for h_ in hs: h_.remove()
    out = []
    for m_, x_ in cap[:len(model.blocks)]:
        Z = x_.reshape(-1, x_.shape[-1]); ln_ = getattr(m_, 'ln', None)
        out.append(_spread_stats(Z) + (_spread_stats(ln_(Z.to(ln_.weight.dtype) if hasattr(ln_, 'weight') and ln_.weight is not None else Z)) if ln_ is not None else (float('nan'), float('nan'))))
    D.setdefault('spread', []).append((int(D.get('n', 0)), out))


def _spread_line(D, vis):
    sp = (D or {}).get('spread') or []; hc = (D or {}).get('spread_code') or []
    if not sp: return f"  [STATE SPREAD, HIDDEN COLLAPSE | visit {vis + 1}] no snapshots last visit"
    f_ = lambda t: f"rank {t[0]:.0f} exc {t[1]:.3f} -> after norm rank {t[2]:.0f} exc {t[3]:.3f}"
    s_ = " | ".join(f"block {i}: FIRST {f_(a)}; LAST {f_(b)}" for i, (a, b) in enumerate(zip(sp[0][1], sp[-1][1])))
    c_ = (f" || CROSS-WORDING HEAD CODES (pooled over the last steps, up to 512 codes) before -> after L2 norm: FIRST rank {hc[0][0]:.0f} exc {hc[0][1]:.3f} -> rank {hc[0][2]:.0f} exc {hc[0][3]:.3f}; "
          f"LAST rank {hc[-1][0]:.0f} exc {hc[-1][1]:.3f} -> rank {hc[-1][2]:.0f} exc {hc[-1][3]:.3f}") if hc else ""
    return (f"  [STATE SPREAD, HIDDEN COLLAPSE | visit {vis + 1}] (inf_spread_readout, after SADL) {len(sp)} snapshots of the question rows' trunk states at each "
            f"block's input, BEFORE its normalization -> after (effective rank of the centred states; excitation 1 = isotropic, near 0 = collapsed; a falling rank "
            f"or excitation before the norm with a steady one after is hidden collapse): {s_}{c_}")


def _swap_line(D):
    sw = ((D or {}).get('rd') or {}).get('swap') or []; n = (D or {}).get('rd_swap_n', [0, 0])
    m9 = lambda x: float(np.mean(x)) if x else float('nan')
    return (f" | NAME-SWAPPED ROWS (inf_distill_read_swap): {n[0]} rows got fresh names for the subject and the answer (the answer exists only in the context; "
            f"half with a filler sentence before the question; {(D or {}).get('rd_var', [0])[0]} with a VARIATION SET - the same sentence with other fresh names), answer loss {m9(sw[:40]):.3f} (first 40) -> {m9(sw[-40:]):.3f} (last 40)"
            + (lambda c: f" || SWAP CONTROL (the context's answer replaced by another fresh name: only the name format left): answer in context {m9([a for a, _ in c[:40]]):.3f} vs "
               f"not in context {m9([b for _, b in c[:40]]):.3f} (first 40) -> {m9([a for a, _ in c[-40:]]):.3f} vs {m9([b for _, b in c[-40:]]):.3f} (last 40); READING = the gap"
               if c else " || SWAP CONTROL: none yet")((D or {}).get('rd_swc') or [])
            + (f" (error {(D or {}).get('rd_swc_err')})" if (D or {}).get('rd_swc_err') else '')
            + (f" || STARTING SMALL (inf_distill_read_stage): steps per stage {dict(sorted((D or {}).get('rd_stage', {}).items()))} (0 source alone, 1 + other sentence and filler, 2 + variation sets)" if (D or {}).get('rd_stage') else '')
            + (f" || BINDING CONTRAST (kra200, inf_distill_read_varset_contrast): {len((D or {}).get('bind'))} variation-set rows; the asked subject's answer beats the other fresh name at the first byte they differ {m9((D or {}).get('bind')[:200]):.2f} (first 200) -> {m9((D or {}).get('bind')[-200:]):.2f} (last 200)" if (D or {}).get('bind') else '')
            + (f" || BINDING CONTRAST error {(D or {}).get('bind_err')}" if (D or {}).get('bind_err') else '')
            + (f" || VIOLATED EXPECTATIONS (inf_distill_vexp): {(D or {}).get('vexp')[0]} of {(D or {}).get('vexp')[1]} closed-book rows confidently wrong, weighted up" if (D or {}).get('vexp') else ''))


def _xinv_line(D):
    xs = (D or {}).get('xinv') or []; xn = (D or {}).get('xinv_n', [0, 0]); h = xs[-200:]
    return (f" | CROSS-WORDING INVERSE HEAD (inf_distill_read_xinv): both statements found in {xn[0]} of {xn[1]} open-book rows; {len(xs)} steps"
            + (f", loss {np.mean([x[0] for x in h]):.3f} (first {np.mean([x[0] for x in xs[:50]]):.3f}), OTHER STATEMENT'S RELATION PICKED {np.mean([x[1] for x in h]):.2f} "
               f"(chance about 1/{np.mean([x[3] for x in h]):.0f}, last 200 steps)" if xs else "")
            + (f", ANTI-COLLAPSE (inf_distill_read_xinv_sadl) - log excitation of the codes {np.mean(D['xinv_sadl_l'][:50]):.3f} (first 50) -> "
               f"{np.mean(D['xinv_sadl_l'][-50:]):.3f} (last 50)" if (D or {}).get('xinv_sadl_l') else "")
            + _jobj_line(D))


def _jobj_line(D):
    j = (D or {}).get('jobj') or []
    if not j: return ""
    out = []
    for k in ('para', 'qd', 'mv'):
        v = [x for x in j if x[0] == k]
        if v: out.append(f"{dict(para='two wordings of one fact', qd='question ~ declaration', mv='MULTI-VIEW (2 global + 3 local views, centred states)')[k]} ({len(v)} steps) loss {np.mean([x[1] for x in v[:50]]):.3f} -> {np.mean([x[1] for x in v[-50:]]):.3f}, "
                         f"code effective rank {np.nanmean([x[2] for x in v[:50]]):.1f} -> {np.nanmean([x[2] for x in v[-50:]]):.1f} of 64")
    return " || ONE JEPA OBJECTIVE (inf_jepa_obj, LeJEPA: centre of the views + SIGReg): " + " | ".join(out)


def _lejepa_views(model, key, A, B, lam=0.05, dim=64):
    """kra139 ONE JEPA OBJECTIVE (inf_jepa_obj): LeJEPA on paired views (rows of A and B: two views of the same content) - a projector kept
    off the model (own optimizer, like the cross-wording head) maps trunk states to dim-d codes; each view is pulled to the centre of its
    pair, and SIGReg (Epps-Pulley, as the dream selector) keeps the codes isotropic Gaussian instead of collapsing. Returns (loss, eff. rank)."""
    from platypus.inference.jepa import _sigreg_le
    if A.shape[0] < 4: return None, float('nan')
    hs = model.__dict__.setdefault('_jobj', {}); d = A.shape[-1]
    if key not in hs:
        pj = _jinit(model, key, A.device, lambda: torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Linear(256, dim)).to(A.device))
        hs[key] = (pj, torch.optim.AdamW(pj.parameters(), 1e-3))
    pj, op = hs[key]
    if any(p_.grad is not None for p_ in pj.parameters()): op.step(); op.zero_grad(set_to_none=True)
    za, zb = pj(A.float()), pj(B.float()); c = (za + zb) / 2
    pred = ((za - c) ** 2).sum(-1).mean() + ((zb - c) ** 2).sum(-1).mean()
    Z = torch.cat([za, zb]); sig = _sigreg_le(Z, gen_=_jrng(model, key, A.device))
    with torch.no_grad():
        Zc = Z - Z.mean(0); ev = torch.linalg.eigvalsh(Zc.T @ Zc / max(1, Z.shape[0] - 1)).clamp(min=0); er = float(ev.sum() ** 2 / (ev ** 2).sum().clamp(min=1e-12))
    return (1 - lam) * pred + lam * sig, er


def _jepa_mv(model, cfg, H, rows, items):
    """17 Dec MULTI-VIEW READER JEPA (inf_jepa_mv): LeJEPA with several genuinely different views of one fact (LeJEPA: 2 global + local views,
    every view predicts the centre of the global views; SIGReg averaged over views). Per open-book row: GLOBAL = mean trunk state over the
    relation bytes of the source statement (in the context) and of the question+answer statement; LOCAL = the question's state where it predicts
    the answer, and a random half-span crop of each relation span. The states are centred and standardised over the step (inf_jepa_mv_center;
    the plain version sat on states 87% one shared direction and collapsed to rank 1-2). RNG-neutral: crops from a private RandomState, the
    projector and SIGReg directions from the key's private generator. Returns (loss, effective rank of the codes)."""
    from platypus.inference.jepa import _sigreg_le
    G = model.__dict__.get('_jmv_rs')
    if G is None: G = model.__dict__['_jmv_rs'] = np.random.RandomState(int(getattr(model.cfg, 'seed', 0)) + 9091)
    T = H.shape[1]; V = []
    for r, sts in rows:
        if len(sts) < 2: continue
        s0, s1 = sts[0], sts[1]; p0 = len(items[r][0]) - 1
        if s0[3] > T or s1[3] > T or s0[3] <= s0[2] or s1[3] <= s1[2] or p0 >= T: continue
        def crop(a, b):
            L = b - a; w = max(2, L // 2)
            if L <= w: return H[r, a:b].float().mean(0)
            o = a + int(G.randint(0, L - w + 1)); return H[r, o:o + w].float().mean(0)
        V.append(torch.stack([H[r, s0[2]:s0[3]].float().mean(0), H[r, s1[2]:s1[3]].float().mean(0), H[r, p0].float(), crop(s0[2], s0[3]), crop(s1[2], s1[3])]))
    if len(V) < 4: return None, float('nan')
    X = torch.stack(V)                                                           # (facts, 5 views, d)
    if int(getattr(cfg, 'inf_jepa_mv_center', 1)):
        fl = X.reshape(-1, X.shape[-1]); mu = fl.mean(0).detach(); sd = fl.std(0).detach().clamp(min=1e-4); X = (X - mu) / sd
    hs = model.__dict__.setdefault('_jobj', {}); d = X.shape[-1]
    if 'mv' not in hs:
        pj = _jinit(model, 'mv', X.device, lambda: torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Linear(256, 64)).to(X.device))
        hs['mv'] = (pj, torch.optim.AdamW(pj.parameters(), 1e-3))
    pj, op = hs['mv']
    if any(p_.grad is not None for p_ in pj.parameters()): op.step(); op.zero_grad(set_to_none=True)
    Z = pj(X); c = Z[:, :2].mean(1, keepdim=True)
    pred = ((Z - c) ** 2).sum(-1).mean()
    g = _jrng(model, 'mv', X.device); lam = float(getattr(cfg, 'inf_jepa_mv_sig', 0.05))
    sig = torch.stack([_sigreg_le(Z[:, v], ns_=1024, gen_=g) for v in range(Z.shape[1])]).mean()
    with torch.no_grad():
        Zr = Z.detach().reshape(-1, Z.shape[-1]); Zc = Zr - Zr.mean(0); ev = torch.linalg.eigvalsh(Zc.T @ Zc / max(1, Zr.shape[0] - 1)).clamp(min=0)
        er = float(ev.sum() ** 2 / (ev ** 2).sum().clamp(min=1e-12))
    return (1 - lam) * pred + lam * sig, er


def _para_views(H, rows):
    """kra139: the two statements of each open-book row (the stored source sentence and the question+answer: two wordings of one fact) -
    mean trunk state over each statement's relation bytes, as paired views"""
    A, B = [], []
    for r, sts in rows:
        if len(sts) < 2: continue
        s0, s1 = sts[0], sts[1]
        if s0[3] > H.shape[1] or s1[3] > H.shape[1] or s0[3] <= s0[2] or s1[3] <= s1[2]: continue
        A.append(H[r, s0[2]:s0[3]].float().mean(0)); B.append(H[r, s1[2]:s1[3]].float().mean(0))
    return (torch.stack(A), torch.stack(B)) if A else (None, None)


def _excite_loss(Z, ridge=0.05):
    """kra137: - log excitation of rows Z (n, d), differentiable and scale-free: log of the mean centred-covariance eigenvalue minus the mean log
    eigenvalue (0 when the codes spread equally over every direction, large when they collapse onto a few); a small ridge (share of the mean
    eigenvalue) keeps it finite when n < d"""
    Z = Z.float(); Zc = Z - Z.mean(0, keepdim=True); C = Zc.T @ Zc / max(1, Z.shape[0] - 1)
    m = torch.diagonal(C).mean().clamp(min=1e-8); ev = torch.linalg.eigvalsh(C / m + ridge * torch.eye(C.shape[0], device=C.device))
    return torch.log(ev.mean()) - torch.log(ev.clamp(min=1e-8)).mean()


def _xinv_loss(model, D, H, rows):
    """kra127 CROSS-WORDING INVERSE HEAD: g(state at the end of name 1, at the end of name 2) of each statement must pick the code (mean
    state over the relation bytes) of the OTHER statement about the same two names, among every statement in the batch (InfoNCE, 0.1);
    the head's own weights are kept off the model (no protection or checkpoint change) and step on their own optimizer"""
    S = [(r, k, st) for r, sts in rows for k, st in enumerate(sts) if st[1] < H.shape[1] and st[3] <= H.shape[1]]
    if len({r for r, _, _ in S}) < 2 or len(S) < 4: return None
    d = H.shape[-1]; hd = model.__dict__.get('_xinv')
    if hd is None:
        hd = torch.nn.ModuleDict(dict(c=torch.nn.Linear(d, 64), g=torch.nn.Sequential(torch.nn.Linear(2 * d, 256), torch.nn.GELU(), torch.nn.Linear(256, 64)))).to(H.device)
        model.__dict__['_xinv'] = hd; model.__dict__['_xinv_opt'] = torch.optim.AdamW(hd.parameters(), 1e-3)
    op = model.__dict__['_xinv_opt']
    if any(p_.grad is not None for p_ in hd.parameters()): op.step(); op.zero_grad(set_to_none=True)   # last step's gradients
    Hf = H.float(); craw = hd['c'](torch.stack([Hf[r, st[2]:st[3]].mean(0) for r, _, st in S])); code = F.normalize(craw, dim=-1)
    pool = D.setdefault('spread_pool', []); pool.append(craw.detach().float().cpu()); del pool[:-48]   # 15 Dec: the head's codes POOLED over recent steps
    if D.pop('spread_due', False):                                             #   (one step holds ~12 statements: rank <= 11 and excitation ~0 by construction)
        Zp = torch.cat(pool)[-512:]
        if Zp.shape[0] >= 128:
            with torch.no_grad(): D.setdefault('spread_code', []).append(_spread_stats(Zp) + _spread_stats(F.normalize(Zp, dim=-1)))
    graw = hd['g'](torch.stack([torch.cat([Hf[r, st[0]], Hf[r, st[1]]]) for r, _, st in S])); g = F.normalize(graw, dim=-1)
    tgt = torch.tensor([next((j for j, (r2, k2, _) in enumerate(S) if r2 == r and k2 != k), -100) for r, k, _ in S], device=H.device)
    if int((tgt >= 0).sum()) < 4: return None
    lo = F.cross_entropy(g @ code.T / 0.1, tgt, ignore_index=-100)
    sw = float(D.get('xinv_sadl', 0.0) or 0.0)
    if sw > 0:                                                                 # kra137 ANTI-COLLAPSE (after SADL, arXiv 2611.21596): the head's codes,
        ls = _excite_loss(craw) + _excite_loss(graw); lo = lo + sw * ls        #   BEFORE their L2 norm, kept spread over all directions (- log excitation)
        D.setdefault('xinv_sadl_l', []).append(float(ls.detach()))
    with torch.no_grad(): acc = float(((g @ code.T).argmax(-1) == tgt)[tgt >= 0].float().mean())
    D.setdefault('xinv', []).append((float(lo.detach()), acc, int((tgt >= 0).sum()), len(S)))
    return lo


def distill_wake_loss(model, cfg):
    """inf_distill_wake_rows question rows (one slot, drawn from the pool, by spaced-rehearsal weight when on) - cross-entropy on the answer
    bytes, or KL to the trunk's own answer at the last sleep for rows of facts it already answers (inf_distill_wake_selfkl); 0.0 when no pool"""
    D = model.__dict__.get('_dtw')
    if not D or not D['bysl']: return 0.0
    try:
        from platypus.inference.closed_form import _ws_batch, _ws_run
        k = int(getattr(cfg, 'inf_distill_wake_rows', 4)); rs = D['rs']; sls = list(D['bysl']); sl = sls[rs.randint(len(sls))]; pool = D['bysl'][sl]
        pw = (D.get('w') or {}).get(sl)
        items = [pool[int(i)] for i in rs.choice(len(pool), min(k, len(pool)), replace=False, p=pw)]
        aw = float(getattr(cfg, 'inf_distill_align', 0.0)) if D.get('decl') else 0.0
        vxw = float(getattr(cfg, 'inf_distill_vexp', 0.0) or 0.0)
        rdp = float(getattr(cfg, 'inf_distill_read', 0.0)); obk = set(); swp = set(); swr = float(getattr(cfg, 'inf_distill_read_swap', 0.0)); swn = {}; vsr = float(getattr(cfg, 'inf_distill_read_varset', 0.0)); vsd = {}; vcw = float(getattr(cfg, 'inf_distill_read_varset_contrast', 0.0))
        stg_n = int(getattr(cfg, 'inf_distill_read_stage', 0) or 0); stg = 2   # 14 Dec STARTING SMALL (Elman 1993): swapped rows grow harder with curriculum steps -
        if stg_n > 0 and rdp > 0:                                               #   stage 0: the source alone before the question; 1: + the other sentence and filler;
            model.__dict__['_rd_steps'] = model.__dict__.get('_rd_steps', 0) + 1  #   2: + variation sets (each stage lasts inf_distill_read_stage question-row steps)
            stg = min(2, (model.__dict__['_rd_steps'] - 1) // stg_n); D.setdefault('rd_stage', collections.Counter())[stg] += 1
        xw = float(getattr(cfg, 'inf_distill_read_xinv', 0.0)) if rdp > 0 else 0.0; xsp = {}
        if rdp > 0 and not int(getattr(cfg, 'inf_distill_wake_pd', 0)):        # 13 Dec kra125 READING CURRICULUM: a row becomes OPEN-BOOK - its own stored source
            from platypus.inference.jepa import cfg_seq_                       #   sentence and another fact's (random order) before the question, whose wording
            L0r = int(cfg_seq_(model)); srcs = [it[5] for it in pool if len(it) > 5 and it[5]]   #   differs from the source: the answer is READ from context
            new = []
            for r9, it in enumerate(items):
                if len(it) > 5 and it[5] and rs.rand() < rdp and not str(it[3]).startswith('refuse|'):
                    oth = srcs[rs.randint(len(srcs))] if len(srcs) > 1 else b''
                    if oth == it[5] and len(srcs) > 1: oth = srcs[rs.randint(len(srcs))]
                    sj = _RD_SUBJ.get(it[3], b'') if int(getattr(cfg, 'inf_distill_read_same', 0)) else b''
                    if len(sj) >= 3:                                           # kra126 SAME-SUBJECT DISTRACTOR: the other sentence is another fact's source
                        same = [o for o in srcs if o != it[5] and sj in o]     #   that names the same subject, so only the relation picks the answer
                        D.setdefault('rd_same', [0, 0])[1] += 1
                        if same: oth = same[rs.randint(len(same))]; D['rd_same'][0] += 1
                    q9, a9, src9 = bytes(it[0]), bytes(it[1]), bytes(it[5]); oth9 = bytes(oth) if oth and oth != it[5] else b''
                    rrc = float(getattr(cfg, 'inf_distill_read_recall', 0.0))
                    if rrc > 0 and rs.rand() < rrc:                            # kra162 STEP 2 RECALLED CONTEXT: the source the trunk reads is what the
                        from platypus.inference.epimem import _EPI as _E9      #   generic memory RECALLS for the question (no name list), not the true
                        if _E9.get('recall') is not None:                      #   stored sentence; where the memory abstains the row has no source
                            rc9 = _E9['rcache']
                            if not _E9.get('rpre'):                            # kra163b: RECALL EVERY POOL QUESTION ONCE, at the first row after the
                                _E9['rpre'] = True                             #   sleep, with the trunk that built the memory (recalled during waking,
                                qq9 = list(dict.fromkeys(bytes(x[0]) for pl9 in D['bysl'].values() for x in pl9 if len(x) > 5 and x[5] and bytes(x[0]) not in rc9))   # the drifting
                                _E9['qt'] = {}                                 # kra165r: per-stage query timing (inf_epi_qtime)
                                _E9['ra_hold'] = bool(int(getattr(cfg, 'inf_epi_realign_pre_hold', 0)))   # kra165r: one re-alignment fit for the whole precompute
                                pe9 = []; import time as _t9; t9 = _t9.time()  #   trunk no longer matches the familiarity keys: every row abstained)
                                print(f"  [STEP 2 PRECOMPUTE] recalling {len(qq9)} pool questions at the first wake row ...", flush=True)   # kra164b
                                for j9 in range(0, len(qq9), 256):
                                    try:
                                        for qx, rx in zip(qq9[j9:j9 + 256], _E9['recall'](qq9[j9:j9 + 256])): rc9[qx] = rx
                                    except Exception as e9: pe9.append(f"{type(e9).__name__}: {e9}"[:120])
                                _E9['rpre_stat'] = (len(qq9), sum(1 for qx in qq9 if rc9.get(qx) is not None), len(pe9), pe9[:1])
                                print(f"  [STEP 2 PRECOMPUTE] done: {_E9['rpre_stat'][1]} of {len(qq9)} recalled, {len(pe9)} errors, {_t9.time() - t9:.0f}s", flush=True)
                                _E9['ra_hold'] = False
                                if _E9.get('qt'): print("  [STEP 2 PRECOMPUTE | TIME BY STAGE] (kra165r inf_epi_qtime) " + ' | '.join(f"{k} {v:.1f}s" for k, v in sorted(_E9['qt'].items())), flush=True)
                                if int(getattr(cfg, 'inf_epi_recall_free', 0)):  # 27 Dec kra190 MEMORY: every pool question is recalled above, so the memory itself
                                    _g9 = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0   #   (the sleep's whole recall scope: keys, spans,
                                    _E9['recall'] = lambda qs_: [None] * len(qs_)  #   states, held by the recall and two-step closures) is let go for
                                    _E9.pop('hop2', None); _E9.pop('hop2_vis', None)   #   the rest of the wake; a question not precomputed abstains
                                    _wqg9 = 0.0
                                    try:                                          # 2 Jan kra210b (mem_lean): the MEMORY AFTER THE WAKE readout's query held
                                        from platypus.inference.epimem import wq_offload   #   the same tables on the GPU all wake: to CPU RAM until its readout
                                        _wqg9 = wq_offload(cfg)
                                    except Exception as e9: print(f"  [STEP 2 PRECOMPUTE | MEMORY FREED] readout tables not moved ({type(e9).__name__}: {e9})"[:240], flush=True)
                                    import gc as _gc9; _gc9.collect()             #   (GPU kra189 on an 80 GB card: OOM at the first visit-3 wake steps,
                                    if torch.cuda.is_available(): torch.cuda.empty_cache()   #   77 GB allocated)
                                    print(f"  [STEP 2 PRECOMPUTE | MEMORY FREED] (kra190 inf_epi_recall_free) the recall memory let go after the precompute: "
                                          f"GPU allocated {_g9 / 2**30:.1f} -> {(torch.cuda.memory_allocated() if torch.cuda.is_available() else 0) / 2**30:.1f} GB"
                                          + (f" (kra210b: {_wqg9:.2f} GB of the wake readout's tables moved to CPU RAM until the next sleep)" if _wqg9 else ''), flush=True)
                            if q9 not in rc9:
                                try: rc9[q9] = _E9['recall']([q9])[0]
                                except Exception as e9: rc9[q9] = None; _E9.setdefault('rerr', []).append(f"{type(e9).__name__}: {e9}"[:120])
                                if len(rc9) > max(50000, 2 * int((_E9.get('rpre_stat') or [0])[0])): rc9.clear()   # kra164b: never drop the wake-start precompute
                            rec9 = rc9.get(q9); st9 = _E9['rstat']; ckr9 = int(getattr(cfg, 'inf_distill_read_recall_check', 0))
                            if len(st9) < 5: st9.extend([0] * (5 - len(st9)))
                            if rec9 is None:
                                st9[1] += 1
                                if not ckr9: src9 = b''                        # kra163e CHECKED RECALL: an abstaining memory leaves the row's own source
                            else:
                                hit9 = a9.split(b'.')[0].strip() in rec9; st9[0] += 1; st9[2] += int(hit9)
                                if hit9 or not ckr9: src9 = bytes(rec9); st9[3] += int(bool(ckr9))   # kra163e: the recall is the source only when it
                                else: st9[4] += 1                              #   holds the answer (a clean 'read it from your recall' signal)
                                if hit9 or not int(getattr(cfg, 'inf_epi_use_verify', 1)):   # kra163 NEED: a VERIFIED recall counts as use of the
                                    u9 = _E9.setdefault('use', {}); u9[bytes(rec9)] = u9.get(bytes(rec9), 0.0) + 1.0   #   recalled sentence (retention)
                    vsr9 = vsr if stg >= 2 else 0.0
                    sjs = _RD_SUBJ.get(it[3], b''); ans9 = a9.split(b'.')[0]; swp9 = False
                    if swr > 0 and rs.rand() < swr and len(sjs) >= 3 and len(ans9) >= 2 and sjs in src9 and ans9 in src9 and sjs in q9 and sjs != ans9:
                        nA, nC = _rd_name(rs), _rd_name(rs)                    # 14 Dec kra128 NAME-SWAPPED ROW: fresh names for the subject and the answer in
                        while nC == nA: nC = _rd_name(rs)                      #   the source, the other sentence and the question: the answer exists ONLY in
                        f9 = lambda b: b.replace(sjs, nA).replace(ans9, nC)    #   the context, so it must be READ (the trunk cannot recall a fresh name)
                        q9, a9, src9, oth9 = f9(q9), nC + a9[len(ans9):] if a9.startswith(ans9) else f9(a9), f9(src9), f9(oth9); swp9 = True
                        if stg == 0: oth9 = b''                                #   starting small: the source alone
                        D.setdefault('rd_swap_n', [0, 0])[0] += 1
                    room = L0r - len(q9) - len(a9) - 2
                    if room >= 16 and src9:
                        h = max(8, room // 2) if oth9 else room
                        own = src9[-h:]; ot = oth9[-h:] if oth9 else b''
                        cx = (own + ot) if rs.rand() < 0.5 else (ot + own)
                        if swp9 and vsr9 > 0 and rs.rand() < vsr9:              # 14 Dec VARIATION SET (Onnis et al. 2008): the same source sentence again with
                            nA2, nC2 = _rd_name(rs), _rd_name(rs)              #   OTHER fresh names - same frame, new fillers - so the answer must be bound to
                            v9 = src9.replace(nA, nA2).replace(nC, nC2)[-h:]   #   the asked subject, not just copied from the frame
                            if nA2 not in (nA, nC) and nC2 not in (nA, nC) and len(cx) + len(v9) + 1 <= room:
                                cx = (cx + b' ' + v9) if rs.rand() < 0.5 else (v9 + b' ' + cx); D.setdefault('rd_var', [0])[0] += 1; vsd[r9] = nC2
                        if swp9 and stg >= 1 and len(srcs) > 2 and rs.rand() < 0.5:   # kra128: filler between the context and the question (the probes have it)
                            fl9 = bytes(srcs[rs.randint(len(srcs))]); spare = room - len(cx) - 1
                            if spare >= 16 and fl9 not in (src9, oth9): cx = cx + b' ' + fl9[-spare:]
                        new.append((cx[-room:] + q9, a9) + tuple(it[2:5]) + (None,)); obk.add(r9)
                        if swp9: swp.add(r9); swn[r9] = nC
                        if not swp9:
                            D.setdefault('rd_swap_n', [0, 0])[1] += 1
                        if xw > 0:                                             # kra127: where the row's own source sits in the context
                            ccx = cx[-room:]; tr9 = len(cx) - len(ccx)                 #   (found by its bytes; trimmed from the left by tr9 when it came first)
                            j9 = ccx.find(own)
                            if j9 >= 0: o0, o1 = j9, j9 + len(own)
                            elif cx.startswith(own) and tr9 < len(own): o0, o1 = 0, len(own) - tr9
                            else: o0, o1 = 0, 0
                            sj2 = nA if swp9 else _RD_SUBJ.get(it[3], b''); an2 = (nC if swp9 else bytes(it[1]).split(b'.')[0])
                            if len(sj2) >= 3 and len(an2) >= 2:
                                sp9 = _xinv_spans(new[-1], sj2, an2, o0, o1) if o1 - o0 >= 8 else None
                                D.setdefault('xinv_n', [0, 0])[1] += 1
                                if sp9: xsp[r9] = sp9; D['xinv_n'][0] += 1
                        continue
                new.append(it)
            items = new
        X, M = _ws_batch(model, [it[0] + it[1] for it in items])
        spn = int(getattr(cfg, 'inf_spread_readout', 0))
        if spn > 0 and int(D.get('n', 0)) % spn == 0:
            try: _spread_probe(model, X, sl, D); D['spread_due'] = True
            except Exception as e_: D['spread_err'] = repr(e_)[:200]
        if aw > 0 or xsp or (float(getattr(cfg, 'inf_jepa_obj', 0.0) or 0.0) > 0 and D.get('decl')): lg, Hq = _ws_hidden(model, lambda: _ws_run(model, X, sl, grad_=True))
        else: lg = _ws_run(model, X, sl, grad_=True); Hq = None
        if str(getattr(cfg, 'inf_distill_wake_params', '')) == 'smem':        # 16 Nov SPARSE MEMORY LAYER: the slots read where the answers are predicted
            from platypus.inference.smf import smf_note
            sk9 = _kmc_pending(cfg, items); smf_note(model, [(r9, len(it[0]) - 1, min(len(it[1]), lg.shape[1] - len(it[0]) + 1)) for r9, it in enumerate(items) if r9 not in sk9])
        if int(getattr(cfg, 'inf_kmi', 0)):                                   # 15 Nov INTEGRATED KEYED MEMORY: learns from these rows (trunk untouched)
            from platypus.inference.kmem import kmi_rows_loss
            kmi_rows_loss(model, cfg, items, lg, X, sl)
        tot = 0.0; cnt = 0; ce = []
        pd = int(getattr(cfg, 'inf_distill_wake_pd', 0)); LT = None
        if pd and any(len(it) > 5 and it[5] for it in items):                    # PROMPT DISTILLATION: the teacher reads the source sentence, then the question
            from platypus.inference.jepa import cfg_seq_
            L0_ = int(cfg_seq_(model))                                           # the context is trimmed from the LEFT to fit the window (the fact sits at the
            items = [it[:5] + ((it[5][-max(0, L0_ - len(it[0]) - len(it[1]) - 1):] if L0_ - len(it[0]) - len(it[1]) - 1 > 0 else b''),) if len(it) > 5 and it[5] else it for it in items]   #   sentence's end; local windows are 64 bytes)
            Tt, Mt = _ws_batch(model, [(it[5] if len(it) > 5 and it[5] else b'') + it[0] + it[1] for it in items])
            with torch.no_grad(): LT = _ws_run(model, Tt, sl).float()
            T_ = float(getattr(cfg, 'inf_distill_wake_pd_T', 2.0)); ce_w = float(getattr(cfg, 'inf_distill_wake_pd_ce', 0.0)); H9 = D['pdst']
        kmc_skip = _kmc_pending(cfg, items)                                    # 15 Nov CONSOLIDATION (inf_kmc): unjudged or flagged inferences - memory only
        for r9, it in enumerate(items):
            p0 = len(it[0]) - 1; n_ = min(len(it[1]), lg.shape[1] - p0)
            if n_ <= 0 or r9 in kmc_skip: continue
            z = lg[r9, p0:p0 + n_].float(); tl = it[4] if len(it) > 4 else None
            cx = it[5] if (LT is not None and len(it) > 5) else None
            if cx:
                q0 = len(cx) + p0; m_ = min(n_, LT.shape[1] - q0)
                if m_ > 0:
                    zt = LT[r9, q0:q0 + m_]; zs = z[:m_]; tgt = X[r9, p0 + 1:p0 + 1 + m_]
                    pt = F.softmax(zt / T_, -1); kl = (pt * (F.log_softmax(zt / T_, -1) - F.log_softmax(zs / T_, -1))).sum() * T_ * T_
                    c_ = F.cross_entropy(zs, tgt, reduction='sum'); tot = tot + kl + ce_w * c_; ce.append(float(c_.detach()) / m_); cnt += m_
                    H9['n'] += 1; H9['b'] += m_; H9['t'] += int((zt.argmax(-1) == tgt).sum()); H9['s'] += int((zs.detach().argmax(-1) == tgt).sum())
                    continue
            if LT is not None: H9['nos'] += 1
            if tl is not None:
                t_ = tl[:n_].float(); tot = tot + (t_.exp() * (t_ - F.log_softmax(z, -1))).sum()
            else:
                c_ = F.cross_entropy(z, X[r9, p0 + 1:p0 + 1 + n_], reduction='sum'); ce.append(float(c_.detach()) / n_)
                if vxw > 0 and r9 not in obk:                                  # 14 Dec VIOLATED EXPECTATION (Stahl & Feigenson 2015): a closed-book row whose
                    with torch.no_grad():                                      #   first answer byte the trunk predicted CONFIDENTLY and WRONGLY learns more
                        pz = F.softmax(z[0].float(), -1); cf9, am9 = float(pz.max()), int(pz.argmax())
                    vx9 = cf9 > 0.5 and am9 != int(X[r9, p0 + 1]); D.setdefault('vexp', [0, 0])[1] += 1
                    if vx9: c_ = c_ * (1.0 + vxw); D['vexp'][0] += 1
                if vcw > 0 and r9 in vsd:                                       # 29 Dec kra200 BINDING CONTRAST on variation-set rows: the asked subject's answer must
                    try:                                                        #   beat the OTHER fresh name of the same frame at the byte where the two
                        tb9 = X[r9, p0 + 1:p0 + 1 + n_].tolist(); db9 = list(vsd[r9])   #   first differ (GPU kra197: the trunk copies the name just seen;
                        k9 = next((k for k in range(min(len(tb9), len(db9))) if tb9[k] != db9[k]), None)   #   in-context 'picked another in-context name' 0.24 -> 0.35-0.45)
                        if k9 is not None:
                            dz9 = z[k9, db9[k9]] - z[k9, tb9[k9]]; c_ = c_ + vcw * F.softplus(dz9)
                            bc9 = D.setdefault('bind', []); bc9.append(float(dz9.detach() < 0))
                            if len(bc9) > 20000: del bc9[:10000]
                    except Exception as e9: D['bind_err'] = f"{type(e9).__name__}: {e9}"[:160]
                tot = tot + c_
                if str(it[3]).startswith('refuse|'): D.setdefault('refl', []).append(float(c_.detach()) / n_)
                elif rdp > 0: D.setdefault('rd', dict(open=[], closed=[])).setdefault('swap' if r9 in swp else ('open' if r9 in obk else 'closed'), []).append(float(c_.detach()) / n_)
            cnt += n_
        if not cnt: return 0.0
        if swn and int(D.get('n', 0)) % 10 == 0:                               # kra128 SWAP CONTROL (readout): the same swapped rows with the answer's name in
            try:                                                               #   the CONTEXT replaced by another fresh name (question and target unchanged):
                ctl = []                                                       #   the loss then has only the name format to go on; reading = the gap
                for r9, nC9 in list(swn.items())[:8]:
                    it = items[r9]; nX = _rd_name(rs)
                    while nX == nC9: nX = _rd_name(rs)
                    ctl.append((it[0].replace(nC9, nX), it[1], r9))
                Xc, _ = _ws_batch(model, [a + b for a, b, _ in ctl])
                with torch.no_grad(): lgc = _ws_run(model, Xc, sl)
                for j9, (a_, b_, r9) in enumerate(ctl):
                    p0 = len(a_) - 1; n_ = min(len(b_), lgc.shape[1] - p0)
                    if n_ <= 0: continue
                    cc = float(F.cross_entropy(lgc[j9, p0:p0 + n_].float(), Xc[j9, p0 + 1:p0 + 1 + n_].to(lgc.device), reduction='mean'))
                    cr = float(F.cross_entropy(lg[r9, len(items[r9][0]) - 1:len(items[r9][0]) - 1 + n_].float().detach(), X[r9, len(items[r9][0]):len(items[r9][0]) + n_].to(lg.device), reduction='mean'))
                    D.setdefault('rd_swc', []).append((cr, cc))
            except Exception as e9: D['rd_swc_err'] = repr(e9)[:160]
        loss = tot / cnt; D['n'] += 1; D['losses'].append(float(np.mean(ce)) if ce else float(loss.detach()))
        if xsp and Hq is not None:                                             # kra127 CROSS-WORDING INVERSE HEAD
            D['xinv_sadl'] = float(getattr(cfg, 'inf_distill_read_xinv_sadl', 0.0) or 0.0)
            lx = _xinv_loss(model, D, Hq, sorted(xsp.items()))
            if lx is not None: loss = loss + xw * lx
            jw9 = float(getattr(cfg, 'inf_jepa_obj', 0.0) or 0.0)
            if jw9 > 0 and int(getattr(cfg, 'inf_jepa_mv', 0) or 0):         # 17 Dec MULTI-VIEW READER JEPA (replaces 'para' and 'qd')
                lj9, er9 = _jepa_mv(model, cfg, Hq, sorted(xsp.items()), items)
                if lj9 is not None: loss = loss + jw9 * lj9; D.setdefault('jobj', []).append(('mv', float(lj9.detach()), er9))
            elif jw9 > 0:                                                      # kra139 ONE JEPA OBJECTIVE, view kind 1: two wordings of one fact
                A9, B9 = _para_views(Hq, sorted(xsp.items()))
                if A9 is not None:
                    lj9, er9 = _lejepa_views(model, 'para', A9, B9)
                    if lj9 is not None: loss = loss + jw9 * lj9; D.setdefault('jobj', []).append(('para', float(lj9.detach()), er9))
        rpk = int(getattr(cfg, 'inf_distill_replay', 0)); rpp = (D.get('rpl') or {}).get(sl)
        if rpk > 0 and rpp:                                                    # SOURCE REPLAY: next-byte loss on stored source sentences of this slot
            pw_ = (D.get('rpw') or {}).get(sl); pw_ = (np.asarray(pw_, float) / float(np.sum(pw_))) if pw_ is not None and len(pw_) == len(rpp) and np.sum(pw_) > 0 else None
            ss = [rpp[int(i)] for i in rs.choice(len(rpp), min(rpk, len(rpp), int(np.count_nonzero(pw_)) if pw_ is not None else len(rpp)), replace=False, p=pw_)]
            Xs, Ms = _ws_batch(model, ss); lgs = _ws_run(model, Xs, sl, grad_=True); T9 = lgs.shape[1]; ms = Ms[:, 1:T9 + 1].float()
            cs = F.cross_entropy(lgs.reshape(-1, lgs.shape[-1]).float(), Xs[:, 1:T9 + 1].reshape(-1), reduction='none').view(ms.shape)
            lr_ = (cs * ms).sum() / ms.sum().clamp(min=1); loss = loss + float(getattr(cfg, 'inf_distill_replay_w', 1.0)) * lr_; D['rl'].append(float(lr_.detach()))
        jw = float(getattr(cfg, 'inf_jepa_obj', 0.0) or 0.0) if (D.get('decl') and not int(getattr(cfg, 'inf_jepa_mv', 0) or 0)) else 0.0
        if (aw > 0 or jw > 0) and Hq is not None:                             # VIEW ALIGNMENT: the question's state where it predicts the answer ~ the
            dec = [D['decl'].get(it[3]) for it in items]                       #   declaration's state where it predicts it (taught facts only)
            ix = [j for j, d_ in enumerate(dec) if d_ is not None and len(items[j][0]) - 1 < Hq.shape[1]]
            if ix:
                Xd, _ = _ws_batch(model, [dec[j][0] for j in ix])
                if int(getattr(cfg, 'inf_distill_align_detach', 1)):
                    with torch.no_grad(): _, Hd = _ws_hidden(model, lambda: _ws_run(model, Xd, sl))
                else: _, Hd = _ws_hidden(model, lambda: _ws_run(model, Xd, sl, grad_=True))
                ok = [(j, n) for n, j in enumerate(ix) if Hd is not None and dec[j][1] < Hd.shape[1]]
                if ok:
                    hq = torch.stack([Hq[j, len(items[j][0]) - 1] for j, n in ok]).float(); hd = torch.stack([Hd[n, dec[j][1]] for j, n in ok]).float()
                    if aw > 0: al = (1 - F.cosine_similarity(hq, hd, dim=-1)).mean(); loss = loss + aw * al; D['al'].append(float(al.detach()))
                    if jw > 0:                                                 # kra139 ONE JEPA OBJECTIVE, view kind 2: question ~ its declaration
                        lj9, er9 = _lejepa_views(model, 'qd', hq, hd)
                        if lj9 is not None: loss = loss + jw * lj9; D.setdefault('jobj', []).append(('qd', float(lj9.detach()), er9))
        rtk = int(getattr(cfg, 'inf_distill_rtx', 0)); rtp = (D.get('rtx') or {}).get(sl)
        if rtk > 0 and rtp:                                                    # REAL-TEXT REPLAY: next-byte loss on replayed benchmark sentences of this slot
            pw3 = (D.get('rtxw') or {}).get(sl); pw3 = pw3 if pw3 is not None and len(pw3) == len(rtp) else None
            ss = [rtp[int(i)] for i in rs.choice(len(rtp), min(rtk, len(rtp)), replace=False, p=pw3)]
            Xs, Ms = _ws_batch(model, ss); lgs = _ws_run(model, Xs, sl, grad_=True); T9 = lgs.shape[1]; ms = Ms[:, 1:T9 + 1].float()
            cs = F.cross_entropy(lgs.reshape(-1, lgs.shape[-1]).float(), Xs[:, 1:T9 + 1].reshape(-1), reduction='none').view(ms.shape)
            lr_ = (cs * ms).sum() / ms.sum().clamp(min=1); loss = loss + float(getattr(cfg, 'inf_distill_replay_w', 1.0)) * lr_; D['rtxl'].append(float(lr_.detach()))
        rk2 = int(getattr(cfg, 'inf_rti_rows', 0)); rp2 = D.get('rtir')
        if rk2 > 0 and rp2:                                                    # 14 Nov RTI DOSE: the written real-text inferences' own question rows
            try:                                                               #   (its own guard: a failure here must not switch off the pool's rows)
                it2 = [rp2[int(i)] for i in rs.choice(len(rp2), min(rk2, len(rp2)), replace=False)]; sl2 = int(it2[0][2])
                X2, _ = _ws_batch(model, [it[0] + it[1] for it in it2]); lg2 = _ws_run(model, X2, sl2, grad_=True); t2 = 0.0; c2 = 0
                if str(getattr(cfg, 'inf_distill_wake_params', '')) == 'smem':
                    from platypus.inference.smf import smf_note
                    sk8 = _kmc_pending(cfg, it2); smf_note(model, [(r9, len(it[0]) - 1, min(len(it[1]), lg2.shape[1] - len(it[0]) + 1)) for r9, it in enumerate(it2) if r9 not in sk8])
                if int(getattr(cfg, 'inf_kmi', 0)):
                    from platypus.inference.kmem import kmi_rows_loss
                    kmi_rows_loss(model, cfg, it2, lg2, X2, sl2)
                kmc2 = _kmc_pending(cfg, it2)
                for r9, it in enumerate(it2):
                    p0 = len(it[0]) - 1; n_ = min(len(it[1]), lg2.shape[1] - p0)
                    if n_ > 0 and r9 not in kmc2: t2 = t2 + F.cross_entropy(lg2[r9, p0:p0 + n_].float(), X2[r9, p0 + 1:p0 + 1 + n_], reduction='sum'); c2 += n_
                if c2:                                                         # 14 Nov DOSE SCALING (inf_rti_rows_ref > 0): the loss is a mean over the rows'
                    l2 = t2 / c2; rf2 = int(getattr(cfg, 'inf_rti_rows_ref', 0))   #   answer bytes, so more rows a step would push each row less; weighting
                    w2 = (len(it2) / rf2) if rf2 > 0 else 1.0                      #   by rows / ref keeps each row's push at the ref's (cg27a_rcode4: 16 rows
                    dc2 = float(getattr(cfg, 'inf_distill_wake_decay', 1.0))       # 20 Nov kra15 (inf_rti_nodecay): the real-text inferences' rows are NOT
                    if int(getattr(cfg, 'inf_rti_nodecay', 0)) and dc2 < 1.0:      #   scaled down by the visit decay of the question rows (the stand-in: decay
                        w2 /= max(float(getattr(cfg, 'inf_distill_wake_decay_min', 0.0)), dc2 ** max(0, int(D.get('vis9', 0)) - int(getattr(cfg, 'inf_distill_wake_decay_from', 2))), 1e-6)   #   0.5 a round: taught 0.724 -> 0.316)
                    loss = loss + w2 * l2; D['rtil'].append(float(l2.detach()))    #   at weight 1 halved it - each inference learned more slowly)
            except Exception as e2:
                _fail('inference.distill:rti_dose')
                if not D.get('err2'): D['err2'] = 1; print(f"  [REAL-TEXT INFERENCE DOSE] a step failed ({type(e2).__name__}: {e2})"[:300], flush=True)
        if D.get('rch'):                                                       # 22 Nov REAL-TEXT CHAINS (realchain.py; its own guard)
            try:
                from platypus.inference.realchain import rchain_loss
                l5, ce5, al5 = rchain_loss(model, cfg, D['rch'], rs)
                if l5 is not None:
                    loss = loss + float(getattr(cfg, 'inf_rchain_w', 1.0)) * l5; D['rchl'].append(ce5)
                    if al5 is not None: D['rcha'].append(al5)
            except Exception as e5:
                _fail('inference.distill:rchain_loss')
                if not D.get('err5'): D['err5'] = 1; print(f"  [REAL-TEXT CHAINS] a step failed ({type(e5).__name__}: {e5})"[:300], flush=True)
        rk3 = int(getattr(cfg, 'inf_rret_rows', 8)); rp3 = D.get('rret')
        if int(getattr(cfg, 'inf_rret', 0)) and rk3 > 0 and rp3:              # 14 Nov RETRACTION: unlikelihood on retracted inferences' answer bytes
            try:                                                               #   -log(1 - p(byte)), weight inf_rret_w (offline 0.1: unlearns, no bystander harm)
                it3 = [rp3[int(i)] for i in rs.choice(len(rp3), min(rk3, len(rp3)), replace=False)]; sl3 = int(it3[0][2])
                X3, _ = _ws_batch(model, [it[0] + it[1] for it in it3]); lg3 = _ws_run(model, X3, sl3, grad_=True); t3 = 0.0; c3 = 0
                if str(getattr(cfg, 'inf_distill_wake_params', '')) == 'smem':
                    from platypus.inference.smf import smf_note
                    smf_note(model, [(r9, len(it[0]) - 1, min(len(it[1]), lg3.shape[1] - len(it[0]) + 1)) for r9, it in enumerate(it3)])
                for r9, it in enumerate(it3):
                    p0 = len(it[0]) - 1; n_ = min(len(it[1]), lg3.shape[1] - p0)
                    if n_ > 0:
                        lp3 = F.log_softmax(lg3[r9, p0:p0 + n_].float(), -1).gather(-1, X3[r9, p0 + 1:p0 + 1 + n_, None])[:, 0]
                        t3 = t3 - torch.log1p(-lp3.exp().clamp(max=0.999)).sum(); c3 += n_
                if c3: l3 = t3 / c3; loss = loss + float(getattr(cfg, 'inf_rret_w', 0.1)) * l3; D['rretl'].append(float(l3.detach()))
            except Exception as e3:
                _fail('inference.distill:rret')
                if not D.get('err3'): D['err3'] = 1; print(f"  [RETRACTION] an unlikelihood step failed ({type(e3).__name__}: {e3})"[:300], flush=True)
        rtv = (D.get('rtxv') or {}).get(sl) if aw > 0 else None
        if rtv:                                                                # REAL-TEXT ALIGNMENT: a view's question state -> its declaration's (no labels)
            vv = [rtv[int(i)] for i in rs.choice(len(rtv), min(k, len(rtv)), replace=False)]
            Xq3, _ = _ws_batch(model, [q for q, d_, p_ in vv]); Xd3, _ = _ws_batch(model, [d_ for q, d_, p_ in vv])
            _, Hq3 = _ws_hidden(model, lambda: _ws_run(model, Xq3, sl, grad_=True))
            with torch.no_grad(): _, Hd3 = _ws_hidden(model, lambda: _ws_run(model, Xd3, sl))
            ok3 = [j for j, (q, d_, p_) in enumerate(vv) if Hq3 is not None and Hd3 is not None and len(q) - 1 < Hq3.shape[1] and p_ < Hd3.shape[1]]
            if ok3:
                hq3 = torch.stack([Hq3[j, len(vv[j][0]) - 1] for j in ok3]).float(); hd3 = torch.stack([Hd3[j, vv[j][2]] for j in ok3]).float()
                a3 = (1 - F.cosine_similarity(hq3, hd3, dim=-1)).mean(); loss = loss + aw * a3; D['rtxa'].append(float(a3.detach()))
        rwa9 = float(getattr(cfg, 'inf_rule_world_align', 0.0)); rwp9 = (D.get('rwal') or {}).get(sl) if rwa9 > 0 else None
        if rwp9:                                                               # 22 Nov kra30 JEPA STEP-2 ALIGNMENT (see distill_wake_sleep; synthetic: arrow-form
            vv9 = [rwp9[int(i)] for i in rs.choice(len(rwp9), min(8, len(rwp9)), replace=False)]   #   composition through new bridges 0.67 -> 0.78)
            Xc9, _ = _ws_batch(model, [c for c, p_ in vv9]); Xp9, _ = _ws_batch(model, [p_ for c, p_ in vv9])
            _, Hc9 = _ws_hidden(model, lambda: _ws_run(model, Xc9, sl, grad_=True))
            with torch.no_grad(): _, Hp9 = _ws_hidden(model, lambda: _ws_run(model, Xp9, sl))
            ok9 = [j for j, (c, p_) in enumerate(vv9) if Hc9 is not None and Hp9 is not None and len(c) - 1 < Hc9.shape[1] and len(p_) - 1 < Hp9.shape[1]]
            if ok9:
                hc9 = torch.stack([Hc9[j, len(vv9[j][0]) - 1] for j in ok9]).float(); hp9 = torch.stack([Hp9[j, len(vv9[j][1]) - 1] for j in ok9]).float()
                from platypus.inference.realchain import align_loss as _alr9
                a9 = _alr9(hc9, hp9, cfg); loss = loss + rwa9 * a9; D.setdefault('rwa', []).append(float(a9.detach()))
        st9 = model.__dict__.get('_selft'); k9 = int(getattr(cfg, 'inf_epi_selfteach_rows', 8)) if int(getattr(cfg, 'inf_epi_selfteach', 0)) else 0
        if st9 and k9 > 0:                                                     # kra166 SELF-TEACHING: practice rows of facts the memory answered right
            try:                                                               #   in the last sleep (question -> answer bytes, cross-entropy on the answer)
                it9 = [st9[int(i)] for i in rs.choice(len(st9), min(k9, len(st9)), replace=False)]
                X9, _ = _ws_batch(model, [q + a for q, a, s9 in it9]); lg9 = _ws_run(model, X9, int(it9[0][2]), grad_=True); t9 = 0.0; c9 = 0
                for r9, (q, a, s9) in enumerate(it9):
                    p0 = len(q) - 1; n_ = min(len(a), lg9.shape[1] - p0)
                    if n_ > 0: t9 = t9 + F.cross_entropy(lg9[r9, p0:p0 + n_].float(), X9[r9, p0 + 1:p0 + 1 + n_], reduction='sum'); c9 += n_
                if c9: l9 = t9 / c9; loss = loss + float(getattr(cfg, 'inf_epi_selfteach_w', 0.5)) * l9; D.setdefault('stl', []).append(float(l9.detach()))
            except Exception as e9:
                _fail('inference.distill:selfteach')
                if not D.get('err9'): D['err9'] = 1; print(f"  [SELF-TEACHING] a practice step failed ({type(e9).__name__}: {e9})"[:300], flush=True)
        ex9 = model.__dict__.get('_excite'); ke9 = int(getattr(cfg, 'inf_exc_rows', 8)) if int(getattr(cfg, 'inf_exc_train', 0)) else 0
        if ex9 and ke9 > 0:                                                    # kra172 SLEEP EXCITATION rows (counterfactual consequences / the control's premises)
            try:
                it9 = [ex9[int(i)] for i in rs.choice(len(ex9), min(ke9, len(ex9)), replace=False)]; t9 = 0.0; c9 = 0
                for s9 in sorted({x[2] for x in it9}):
                    sub9 = [x for x in it9 if x[2] == s9]; X9, _ = _ws_batch(model, [q + a for q, a, s_ in sub9]); lg9 = _ws_run(model, X9, int(s9), grad_=True)
                    for r9, (q, a, s_) in enumerate(sub9):
                        p0 = len(q) - 1; n_ = min(len(a), lg9.shape[1] - p0)
                        if n_ > 0: t9 = t9 + F.cross_entropy(lg9[r9, p0:p0 + n_].float(), X9[r9, p0 + 1:p0 + 1 + n_], reduction='sum'); c9 += n_
                if c9: l9 = t9 / c9; loss = loss + float(getattr(cfg, 'inf_exc_w', 0.5)) * l9; D.setdefault('exl', []).append(float(l9.detach()))
            except Exception as e9:
                _fail('inference.distill:excite')
                if not D.get('err10'): D['err10'] = 1; print(f"  [SLEEP EXCITATION] a row step failed ({type(e9).__name__}: {e9})"[:300], flush=True)
        gs9 = model.__dict__.get('_gist') if int(getattr(cfg, 'inf_gist', 0)) else None
        if gs9 and gs9.get('facts'):                                           # 25 Dec kra173 THE GIST JEPA (MODEL CHANGE): a rank-k latent predictor per relation,
            try:                                                               #   z_B ~ z_A + U_r V_r^T z_A from NOISY z_A, InfoNCE over the batch's names; the trunk's
                kg9 = int(getattr(cfg, 'inf_gist_rows', 16)); GP = model.__dict__.get('_gistP')   #   name codes ('About <name>.', last block, mean over the name's
                if GP is not None and GP['rels'] != gs9['rels']:               # kra174: relations GROW sleep by sleep - keep every known relation's predictor (by name),
                    with torch.no_grad():                                      #   new ones start small (kra173 reset the whole predictor whenever a relation appeared)
                        o9 = {r: j for j, r in enumerate(GP['rels'])}; d9 = GP['U'].shape[1]; k9g = GP['U'].shape[2]; g9 = torch.Generator().manual_seed(int(cfg.seed) + 174)
                        Un = (0.01 * torch.randn(len(gs9['rels']), d9, k9g, generator=g9)).to(GP['U'].device); Vn = (0.01 * torch.randn(len(gs9['rels']), d9, k9g, generator=g9)).to(GP['U'].device)
                        for j, r in enumerate(gs9['rels']):
                            if r in o9: Un[j] = GP['U'][o9[r]].detach(); Vn[j] = GP['V'][o9[r]].detach()
                    if GP.get('shared'):                                       # kra184 SHARED BASIS: the basis is kept; coefficients by relation name, new ones start at 1
                        with torch.no_grad():
                            Cn = torch.ones(len(gs9['rels']), GP['Us'].shape[1], device=GP['Us'].device)
                            for j, r in enumerate(gs9['rels']):
                                if r in o9: Cn[j] = GP['C'][o9[r]].detach()
                        Cn.requires_grad_(True)
                        GP = _GistShared(Us=GP['Us'], Vs=GP['Vs'], C=Cn, rels=list(gs9['rels']), shared=1, leaf=GP['Us'], params=[GP['Us'], GP['Vs'], Cn],
                                         opt=torch.optim.Adam([GP['Us'], GP['Vs'], Cn], lr=float(getattr(cfg, 'inf_gist_lr', 1e-3)))); model.__dict__['_gistP'] = GP
                    else:
                        Un.requires_grad_(True); Vn.requires_grad_(True)
                        GP = {'U': Un, 'V': Vn, 'rels': list(gs9['rels']), 'opt': torch.optim.Adam([Un, Vn], lr=float(getattr(cfg, 'inf_gist_lr', 1e-3)))}; model.__dict__['_gistP'] = GP
                if GP is not None and (GP['leaf'] if GP.get('shared') else GP['U']).grad is not None:                #   compose (offline: learned codes + noise, direct two steps on new people 0.79-0.83)
                    GP['opt'].step(); GP['opt'].zero_grad()                    # the predictor's own step for the last wake step's gradient
                fz9 = gs9['facts']; it9 = [fz9[int(i)] for i in rs.choice(len(fz9), min(kg9, len(fz9)), replace=False)]
                cs9 = float(getattr(cfg, 'inf_gist_comp_share', 0.0)); fc9 = [f_ for f_ in fz9 if f_[1] in set(gs9.get('comp') or [])]
                if cs9 > 0 and fc9:                                            # kra175 (off by default): a share of the rows from the COMPOSITE relations (~4% of
                    kc9 = min(len(fc9), int(round(cs9 * kg9)))                 #   the facts; ~250 composite presentations a sleep vs ~35k offline)
                    it9 = [fc9[int(i)] for i in rs.choice(len(fc9), kc9, replace=False)] + it9[:max(0, kg9 - kc9)]
                nmz = gs9['names']; ex9n = [nmz[int(i)] for i in rs.choice(len(nmz), min(16, len(nmz)), replace=False)]
                hn9 = []; kh9 = int(getattr(cfg, 'inf_gist_hardneg', 0)); an9 = gs9.get('ans') or {}
                if kh9 > 0 and an9:                                            # kra176b HARD NEGATIVES: other recorded answers of the batch's relations (live codes,
                    rr9 = sorted({r for a, r, b in it9}); pr9 = max(1, kh9 // max(1, len(rr9)))   #   gradient on), so the gist must name WHICH answer, not its type
                    for r_ in rr9:
                        L9 = an9.get(r_) or []
                        if L9: hn9 += [L9[int(i)] for i in rs.choice(len(L9), min(pr9, len(L9)), replace=False)]
                un9 = list(dict.fromkeys([a for a, r, b in it9] + [b for a, r, b in it9] + ex9n + hn9)); ui9 = {n: j for j, n in enumerate(un9)}
                nb9 = [n.encode('latin-1', 'replace') for n in un9]
                X9, _ = _ws_batch(model, [b'About ' + n + b'.' for n in nb9]); _, H9 = _ws_hidden(model, lambda: _ws_run(model, X9, 0, grad_=True))
                if H9 is not None:
                    zc9 = torch.stack([H9[j, 5:5 + len(nb9[j])].float().mean(0) for j in range(len(nb9))])
                    bc9 = int(getattr(cfg, 'inf_gist_bank_centre', 0))
                    if bc9:                                                    # kra176b LIVE CENTRING: a running mean of the LIVE raw codes (no gradient; seeded from
                        with torch.no_grad():                                  #   the sleep's mean), so a shared shift of every live code is removed, not rewarded
                            ml9 = model.__dict__.get('_gist_mu_live'); bm9 = zc9.detach().mean(0)
                            if ml9 is None or ml9.shape != bm9.shape: ml9 = model.__dict__.get('_gist_mu'); ml9 = bm9 if ml9 is None or ml9.shape != bm9.shape else ml9.to(bm9.device).float()
                            ml9 = 0.9 * ml9.to(bm9.device) + 0.1 * bm9; model.__dict__['_gist_mu_live'] = ml9
                        zc9 = zc9 - ml9
                    else:
                        mu9 = model.__dict__.get('_gist_mu') if int(getattr(cfg, 'inf_gist_centre', 0)) else None
                        if mu9 is not None: zc9 = zc9 - mu9.to(zc9.device)        # kra175 (off by default): centred as route J's codes (the sleep's mean)
                    zc9 = F.normalize(zc9, dim=-1)
                    if GP is None:
                        d9 = zc9.shape[1]; k9g = int(getattr(cfg, 'inf_gist_k', 32)); g9 = torch.Generator().manual_seed(int(cfg.seed) + 173)
                        U9 = (0.01 * torch.randn(len(gs9['rels']), d9, k9g, generator=g9)).to(zc9.device).requires_grad_(True)
                        V9 = (0.01 * torch.randn(len(gs9['rels']), d9, k9g, generator=g9)).to(zc9.device).requires_grad_(True)
                        KS9 = int(getattr(cfg, 'inf_gist_shared', 0))
                        if KS9 > 0:                                            # kra184 SHARED BASIS (see _GistShared)
                            Us9 = (0.01 * torch.randn(d9, KS9, generator=g9)).to(zc9.device).requires_grad_(True); Vs9 = (0.01 * torch.randn(d9, KS9, generator=g9)).to(zc9.device).requires_grad_(True)
                            Cs9 = torch.ones(len(gs9['rels']), KS9, device=zc9.device).requires_grad_(True)
                            GP = _GistShared(Us=Us9, Vs=Vs9, C=Cs9, rels=list(gs9['rels']), shared=1, leaf=Us9, params=[Us9, Vs9, Cs9],
                                             opt=torch.optim.Adam([Us9, Vs9, Cs9], lr=float(getattr(cfg, 'inf_gist_lr', 1e-3))))
                        else:
                            GP = {'U': U9, 'V': V9, 'rels': list(gs9['rels']), 'opt': torch.optim.Adam([U9, V9], lr=float(getattr(cfg, 'inf_gist_lr', 1e-3)))}
                        model.__dict__['_gistP'] = GP
                    ia9 = torch.tensor([ui9[a] for a, r, b in it9], device=zc9.device); ib9 = torch.tensor([ui9[b] for a, r, b in it9], device=zc9.device)
                    ir9 = torch.tensor([r for a, r, b in it9], device=zc9.device)
                    za9 = zc9[ia9]; nz9 = float(getattr(cfg, 'inf_gist_noise', 0.5))
                    if nz9 > 0: za9 = F.normalize(za9 + nz9 * torch.randn_like(za9) / za9.shape[1] ** 0.5, dim=-1)
                    nr9 = float(getattr(cfg, 'inf_gist_noise_read', 0.0))
                    if nr9 > 0:                                                # kra175 (off by default): noise INSIDE the predictor's read subspace (isotropic noise
                        with torch.no_grad():                                  #   reaches V^T z as sqrt(k/d) of its size: 0.58 offline at d 96 / k 32, 0.09 at
                            Q9, _ = torch.linalg.qr(GP['V'][ir9].detach().float())   #   d 1088 / k 8); norm nr9 in that subspace
                            e9 = torch.randn(Q9.shape[0], Q9.shape[2], device=za9.device); e9 = nr9 * e9 / e9.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        za9 = F.normalize(za9 + torch.einsum('bdk,bk->bd', Q9, e9), dim=-1)
                    pa9 = za9 + torch.einsum('bdk,bk->bd', GP['U'][ir9], torch.einsum('bdk,bd->bk', GP['V'][ir9], za9))
                    ch9 = gs9.get('chain') if int(getattr(cfg, 'inf_gist_chain', 0)) else None
                    if ch9:                                                    # kra177 CHAINING GIST: composite rows predicted by the single-hop predictors applied twice
                        mc9 = torch.tensor([int(r) in ch9 for r in ir9.tolist()], device=za9.device)   #   in latent space (no snap); the composite's own predictor unused
                        if bool(mc9.any()):
                            r1c = torch.tensor([ch9[int(r)][0] for r in ir9[mc9].tolist()], device=za9.device); r2c = torch.tensor([ch9[int(r)][1] for r in ir9[mc9].tolist()], device=za9.device)
                            q9 = za9[mc9]; q9 = F.normalize(q9 + torch.einsum('bdk,bk->bd', GP['U'][r1c], torch.einsum('bdk,bd->bk', GP['V'][r1c], q9)), dim=-1)
                            pa9 = pa9.clone(); pa9[mc9] = q9 + torch.einsum('bdk,bk->bd', GP['U'][r2c], torch.einsum('bdk,bd->bk', GP['V'][r2c], q9))
                    zt9 = zc9.detach() if int(getattr(cfg, 'inf_gist_stopgrad', 0)) else zc9   # kra177 (off by default): no gradient into the answer / negative codes
                    lo9 = F.normalize(pa9, dim=-1) @ zt9.t() / float(getattr(cfg, 'inf_gist_tau', 0.1))   #   (JEPA practice: the target is not pulled toward the prediction)
                    lo9 = lo9.masked_fill(F.one_hot(ia9, zc9.shape[0]).bool(), float('-inf'))   # the subject itself is never its own answer
                    bk9 = gs9.get('bank') if int(getattr(cfg, 'inf_gist_bank', 0)) else None
                    if bk9 is not None:                                        # kra175 (off by default): every other recorded name (the sleep's codes, no gradient)
                        kp9 = [j for j, n in enumerate(bk9[0]) if n not in ui9]   #   as extra negatives, as the test picks among all
                        if kp9:
                            zb9 = bk9[1][torch.tensor(kp9, device=bk9[1].device)].to(zc9.device).float()
                            if len(bk9) > 2 and bk9[2] == 'raw': zb9 = F.normalize(zb9 - bk9[1].to(zc9.device).float().mean(0), dim=-1)   # kra176b: the bank on its OWN mean
                            lo9 = torch.cat([lo9, F.normalize(pa9, dim=-1) @ zb9.t() / float(getattr(cfg, 'inf_gist_tau', 0.1))], 1)
                    lg9 = F.cross_entropy(lo9, ib9); loss = loss + float(getattr(cfg, 'inf_gist_w', 0.1)) * lg9
                    gl9 = model.__dict__.setdefault('_gist_l', []); gl9.append(float(lg9.detach()))
            except Exception as e9:
                _fail('inference.distill:gist')
                if not D.get('err11'): D['err11'] = 1; print(f"  [GIST JEPA] a wake step failed ({type(e9).__name__}: {e9})"[:300], flush=True)
        for pk_, lk_ in (('lf', 'al_lf'), ('para', 'al_pa')):                 # LABEL-FREE ALIGNMENT (never-asked facts) and PARAPHRASE ALIGNMENT (taught facts asked
            lfp_ = (D.get(pk_) or {}).get(sl) if aw > 0 else None             #   with a merged paraphrase of their relation): questions with no answer bytes and
            if not lfp_: continue                                              #   no cross-entropy -> the stored declaration's state
            qs = [lfp_[int(i)] for i in rs.choice(len(lfp_), min(k, len(lfp_)), replace=False)]
            dq = [(q, D['decl'].get(k9)) for q, k9 in qs if D['decl'].get(k9) is not None]
            if dq:
                Xq2, _ = _ws_batch(model, [q for q, d_ in dq]); Xd2, _ = _ws_batch(model, [d_[0] for q, d_ in dq])
                _, Hq2 = _ws_hidden(model, lambda: _ws_run(model, Xq2, sl, grad_=True))
                with torch.no_grad(): _, Hd2 = _ws_hidden(model, lambda: _ws_run(model, Xd2, sl))
                ok2 = [j for j, (q, d_) in enumerate(dq) if Hq2 is not None and Hd2 is not None and len(q) - 1 < Hq2.shape[1] and d_[1] < Hd2.shape[1]]
                if ok2:
                    hq2 = torch.stack([Hq2[j, len(dq[j][0]) - 1] for j in ok2]).float(); hd2 = torch.stack([Hd2[j, dq[j][1][1]] for j in ok2]).float()
                    a2 = (1 - F.cosine_similarity(hq2, hd2, dim=-1)).mean(); loss = loss + aw * a2; D.setdefault(lk_, []).append(float(a2.detach()))
        return loss
    except Exception as e:
        _fail('inference.distill:wake')
        if not D.get('err'): D['err'] = 1; print(f"  [DISTILLATION, INTERLEAVED] a step failed ({type(e).__name__}: {e})"[:300], flush=True)
        return 0.0


def _dw_anchor_loss(model, cfg, D):
    """next-byte cross-entropy on inf_distill_wake_rows stored real sentences of one slot (the anchor for the projection)"""
    from platypus.inference.closed_form import _ws_batch, _ws_run
    A = D.get('anc') or {}
    if not A: return None
    rs = D['rs']; sls = list(A); sl = sls[rs.randint(len(sls))]; pool = A[sl]
    X, M = _ws_batch(model, [pool[int(i)] for i in rs.choice(len(pool), min(int(getattr(cfg, 'inf_distill_wake_rows', 4)), len(pool)), replace=False)])
    lg = _ws_run(model, X, sl, grad_=True); T = lg.shape[1]; m = M[:, 1:T + 1].float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), X[:, 1:T + 1].reshape(-1), reduction='none').view(m.shape)
    return (ce * m).sum() / m.sum().clamp(min=1)


def distill_wake_step(model, cfg, olds=None, dream=None, dk=1, dkl=None):
    """the interleaved question rows' backward, after the real step's backward (gradients add before the optimiser step); options above"""
    D = model.__dict__.get('_dtw')
    if not D: return
    ond = int(getattr(cfg, 'inf_distill_wake_ondream', 0))
    if ond and not dream: return
    w = float(cfg.inf_distill_wake) * (max(1, int(dk)) if ond else 1)
    dc9 = float(getattr(cfg, 'inf_distill_wake_decay', 1.0))                   # 17 Nov (queue 47): question rows pushed less in later visits
    if dc9 != 1.0: w *= max(float(getattr(cfg, 'inf_distill_wake_decay_min', 0.0)), dc9 ** max(0, int(D.get('vis9', 0)) - int(getattr(cfg, 'inf_distill_wake_decay_from', 2))))   # 18 Nov floor
    if int(getattr(cfg, 'inf_distill_spindle', 0)): return                 # spindle coupling: questions only inside the sleep's replay burst
    if int(getattr(cfg, 'inf_distill_readonly', 0)): return                # CONTROL RUN: the pool and every readout as usual, no question rows trained
    gw = _gate_weight(model, cfg, dkl)
    if gw <= 0: return
    w *= gw
    if int(getattr(cfg, 'inf_distill_fu', 0)) and model.__dict__.get('_fu') is not None:   # FACT UNITS: the question rows train the fact units only
        st = model.__dict__['_fu']; allp = list(model.parameters()); rq = [p.requires_grad for p in allp]
        ts = [t for v in st['P'].values() for t in (v['V'], v['g'])]
        try:
            for p in allp: p.requires_grad_(False)
            for t in ts: t.requires_grad_(True)
            dl_ = distill_wake_loss(model, cfg)
            if torch.is_tensor(dl_) and dl_.requires_grad:
                gs = torch.autograd.grad(w * dl_, ts, allow_unused=True)
                for t, g in zip(ts, gs): t.grad = g
                st['opt'].step(); st['opt'].zero_grad(set_to_none=True); st['steps'] += 1; st['ql'].append(float(dl_.detach()))
                with torch.no_grad():
                    for v in st['P'].values(): v['g'].clamp_(min=0.0)
        except Exception:
            _fail('inference.distill:fu_step')
        finally:
            for t in ts: t.requires_grad_(False); t.grad = None
            for p, q in zip(allp, rq): p.requires_grad_(q)
        return
    proj = int(getattr(cfg, 'inf_distill_wake_proj', 0)); akl = float(getattr(cfg, 'inf_distill_wake_akl', 0.0))
    P, frz = _dw_params(model, cfg); smem = str(getattr(cfg, 'inf_distill_wake_params', '')) == 'smem'
    for p in frz: p.requires_grad_(False)
    if smem:                                                                   # 16 Nov: only the sparse memory layer's value rows take the question gradient
        from platypus.inference.smf import smf_grad_on, smf_q_step
        if smf_grad_on(model) is None: smem = False
        proj = 0
    try:
        g0 = None
        if proj: g0 = [p.grad for p in P]; [setattr(p, 'grad', None) for p in P]
        dl_ = distill_wake_hint_loss(model, cfg) if int(getattr(cfg, 'inf_distill_wake_hint', 0)) else distill_wake_loss(model, cfg)
        if not torch.is_tensor(dl_):
            if g0 is not None: [setattr(p, 'grad', g) for p, g in zip(P, g0)]
            return
        tot = w * dl_
        C = D.get('cache') or {}
        if akl > 0 and C and olds:
            sls = [int(s) for s in olds if int(s) in C]
            if sls:
                nr9 = int(getattr(cfg, 'inf_distill_wake_aklrows', 0)) or int(getattr(cfg, 'inf_distill_wake_rows', 4))   # 17 Nov (queue 44): anchor rows
                if int(getattr(cfg, 'inf_distill_wake_aklall', 0)):            #   from EVERY old slot each step; inf_distill_wake_aklslot / aklfw (queue 46):
                    fs9 = int(getattr(cfg, 'inf_distill_wake_aklslot', -1)); fw9 = float(getattr(cfg, 'inf_distill_wake_aklfw', 1.0))   #   the facts' own domain weighted up
                    ww9 = [fw9 if s9 == fs9 else 1.0 for s9 in sls]; kl = sum(w9 * _dw_kl(model, C, s9, D['rs'], nr9) for w9, s9 in zip(ww9, sls)) / sum(ww9)
                else: kl = _dw_kl(model, C, sls[D['rs'].randint(len(sls))], D['rs'], nr9)
                tot = tot + akl * kl; D['akl'].append(float(kl.detach()))
        tot.backward()
        if proj:
            gq = [p.grad for p in P]; [setattr(p, 'grad', None) for p in P]
            la = None
            try: la = _dw_anchor_loss(model, cfg, D)
            except Exception: _fail('inference.distill:anchor')
            if la is not None:
                la.backward(); ga = [p.grad for p in P]
                with torch.no_grad():
                    dot = sum(float((q.float() * a.float()).sum()) for q, a in zip(gq, ga) if q is not None and a is not None)
                    nn_ = sum(float(a.float().pow(2).sum()) for a in ga if a is not None); D['st']['proj'] += 1
                    if dot < 0 and nn_ > 0:
                        c = dot / nn_; nq = sum(float(q.float().pow(2).sum()) for q in gq if q is not None)
                        for i, (q, a) in enumerate(zip(gq, ga)):
                            if q is not None and a is not None: gq[i] = q - c * a
                        D['st']['conf'] += 1; D['st']['cut'].append(min(1.0, (dot * dot / nn_) / max(nq, 1e-30)))   # share of |gq|^2 removed
            for p, g, q in zip(P, g0, gq):
                p.grad = q if g is None else (g if q is None else g + q)
        if smem: smf_q_step(model, cfg)
    finally:
        for p in frz: p.requires_grad_(True)
        if smem:
            from platypus.inference.smf import smf_phase
            smf_phase(model, cfg)


# ---------------------------------------------------------------- HINTED SELF-DISTILLATION (inf_distill_wake_hint, 11 Nov)
# After Uemura and Suzuki (arXiv 2610.05200): self-distillation with a hint updates sparsely (learning without overwriting) where
# supervised fine-tuning on correct outputs updates densely (overwriting). Here the HINT is the name memory: on stored real sentences that
# name taught subjects, TEACHER = the trunk with the name memory on (no gradient), STUDENT = the trunk alone; loss = KL(teacher || student)
# averaged over the positions where the memory changes the prediction (KL above 1e-4; elsewhere teacher = student, no gradient). No
# templated wordings, no one-hot targets. CONTROL: sentences naming any subject of a never-taught (control) fact are left out of the pool,
# so the memory cannot teach the control facts; the taught probe is drawn from facts whose subject is in the pool.
def _dw_hint_pool(model, cfg, S_, S_slot, ents, held, vis):
    import re
    csub = set(e['A'] for e in held); tents = [e for e in ents if e['A'] not in csub]
    if not tents: return {}, []
    it = S_.get('it', []); real = [x for x in it if x.get('k') == 'real' and 30 <= len(x['s']) <= 200]
    rt = re.compile('|'.join(re.escape(n) for n in sorted(set(e['A'] for e in tents), key=len, reverse=True)))
    rc = re.compile('|'.join(re.escape(n) for n in sorted(csub, key=len, reverse=True))) if csub else None
    pool = {}; hit = set(); ra = np.random.RandomState(int(cfg.seed) + 9898 + vis)
    for i in ra.permutation(len(real)):
        x = real[int(i)]; s = bytes(x['s']).decode('latin-1')
        if rc is not None and rc.search(s): continue
        ms = rt.findall(s)
        if not ms: continue
        sl = int(S_slot(x['d']))
        if len(pool.setdefault(sl, [])) < 256: pool[sl].append(bytes(x['s'])); hit.update(ms)
    return pool, [e for e in tents if e['A'] in hit]


def distill_wake_hint_loss(model, cfg):
    D = model.__dict__.get('_dtw')
    if not D or not D.get('hpool'): return 0.0
    from platypus.inference.namemem import _NM
    if not _NM.get('ready'): return 0.0
    try:
        from platypus.inference.closed_form import _ws_batch, _ws_run
        rs = D['rs']; sls = list(D['hpool']); sl = sls[rs.randint(len(sls))]; pool = D['hpool'][sl]
        X, M = _ws_batch(model, [pool[int(i)] for i in rs.choice(len(pool), min(int(getattr(cfg, 'inf_distill_wake_rows', 4)), len(pool)), replace=False)])
        was = _NM['force']
        try:
            _NM['force'] = True
            with torch.no_grad(): lt = F.log_softmax(_ws_run(model, X, sl).float(), -1)
            _NM['force'] = False
            ls = F.log_softmax(_ws_run(model, X, sl, grad_=True).float(), -1)
        finally: _NM['force'] = was
        T = ls.shape[1]; m = M[:, 1:T + 1].float()
        kl = (lt.exp() * (lt - ls)).sum(-1) * m
        sel = (kl.detach() > 1e-4).float(); ns = float(sel.sum())
        H = D.setdefault('hst', dict(steps=0, pos=0.0, sel=0.0, kl=[]))
        H['steps'] += 1; H['pos'] += float(m.sum()); H['sel'] += ns
        if ns < 1: return 0.0
        loss = (kl * sel).sum() / ns; H['kl'].append(float(loss.detach())); D['n'] += 1
        return loss
    except Exception as e:
        _fail('inference.distill:hint')
        if not D.get('err'): D['err'] = 1; print(f"  [DISTILLATION, HINTED] a step failed ({type(e).__name__}: {e})"[:300], flush=True)
        return 0.0


# ---------------------------------------------------------------- RHYTHM GATES (11 Nov; each off by default)
# inf_gate_theta=L      THETA-LIKE PHASE GATE: training alternates ENCODING phases (real text + question rows, no dream rows) and
#                       CONSOLIDATION phases (real text + dream rows, no question rows). Consolidation phases last L steps on average,
#                       encoding phases L x (k - 1), k = the dream interval in force, so the share of dream steps (and the dream dose) is
#                       unchanged; question rows run in encoding phases only, weight x k / (k - 1) (same dose).
#                       inf_gate_theta_jitter=1: phase lengths drawn at random (exponential, mean as above; stochastic);
#                       0: fixed lengths (the control).
# inf_gate_beta=s       BETA-LIKE DRIFT BRAKE: the question rows' weight x min(1, (ref / ema)^s) where ema = running mean of the dream KL
#                       (old domains' drift from the teacher, measured on every dream step) and ref = its median over the previous visit
#                       x inf_gate_beta_ref: writes are throttled while old domains drift more than usual.
# inf_distill_spindle=1 SPINDLE-LIKE COUPLING: no question rows while awake; at each sleep they run INSIDE the repair replay burst
#                       (inf_distill_repair steps: KL to the previous sleep's predictions on old slots + the question loss x the weight).
def gate_dream(model, cfg, step, dk):
    """is this a dream step? (the theta gate when on, else every dk-th step)"""
    L = float(getattr(cfg, 'inf_gate_theta', 0.0)); dk = max(1, int(dk))
    if L <= 0: return step % dk == 0
    G = model.__dict__.get('_gth')
    if G is None:
        G = model.__dict__['_gth'] = dict(step=None, phase='con', left=0, rs=np.random.RandomState(int(cfg.seed) + 5151), n={'enc': 0, 'con': 0}, sw=0, lens=[], k=dk)
    if G['step'] != step:
        G['step'] = step; G['k'] = dk
        if G['left'] <= 0:
            G['phase'] = 'con' if G['phase'] == 'enc' else 'enc'; G['sw'] += 1
            mean = L if G['phase'] == 'con' else L * max(1, dk - 1)
            cap = float(getattr(cfg, 'inf_gate_theta_cap', 0.0))                # 11 Nov: BOUNDED stochastic phases - at most cap x the mean (0 = unbounded)
            ln = G['rs'].exponential(mean) if int(getattr(cfg, 'inf_gate_theta_jitter', 1)) else mean
            if cap > 0: ln = min(ln, cap * mean)
            G['left'] = max(1, int(round(ln)))
            G['lens'].append((G['phase'], G['left']))
        G['left'] -= 1; G['n'][G['phase']] += 1
    return G['phase'] == 'con'


def _gate_weight(model, cfg, dkl):
    """multiplier on the question rows' weight from the theta phase and the beta brake (0 = no question rows this step)"""
    g = 1.0
    if float(getattr(cfg, 'inf_gate_theta', 0.0)) > 0:
        G = model.__dict__.get('_gth')
        if G is not None:
            if G['phase'] != 'enc': return 0.0
            k = max(2, int(G.get('k', 2))); g *= k / (k - 1)
    s = float(getattr(cfg, 'inf_gate_beta', 0.0))
    if s > 0:
        B = model.__dict__.setdefault('_gbt', dict(ema=None, cur=[], ref=None, gs=[], hist=[]))
        if dkl is not None:
            v = float(dkl); B['cur'].append(v); B['ema'] = v if B['ema'] is None else 0.7 * B['ema'] + 0.3 * v
        b = 1.0
        if B['ref'] and B['ema'] is not None and B['ema'] > B['ref']: b = min(1.0, (B['ref'] / B['ema']) ** s)
        B['gs'].append(b); g *= b
    return g


def _gate_report(model, cfg, vis):
    """the gates' readouts for the visit just finished (printed at the sleep), then reset for the next visit"""
    G = model.__dict__.get('_gth')
    if G is not None and float(getattr(cfg, 'inf_gate_theta', 0.0)) > 0:
        le = [l for p, l in G['lens'] if p == 'enc']; lc = [l for p, l in G['lens'] if p == 'con']
        print(f"  [RHYTHM GATE, THETA | visit {vis + 1}] {'stochastic' if int(getattr(cfg, 'inf_gate_theta_jitter', 1)) else 'fixed'} phases: encoding {G['n']['enc']} steps, "
              f"consolidation {G['n']['con']} steps, {G['sw']} switches; phase lengths encoding mean {np.mean(le) if le else float('nan'):.1f} "
              f"(min {min(le) if le else 0}, max {max(le) if le else 0}), consolidation mean {np.mean(lc) if lc else float('nan'):.1f} | dream interval k {G.get('k')}", flush=True)
        G['n'] = {'enc': 0, 'con': 0}; G['sw'] = 0; G['lens'] = []
    B = model.__dict__.get('_gbt')
    if B is not None and float(getattr(cfg, 'inf_gate_beta', 0.0)) > 0:
        print(f"  [RHYTHM GATE, BETA | visit {vis + 1}] dream KL this visit median {np.median(B['cur']) if B['cur'] else float('nan'):.4f} (reference "
              f"{B['ref'] if B['ref'] else float('nan'):.4f}); write gate mean {np.mean(B['gs']) if B['gs'] else float('nan'):.3f}, share of steps throttled "
              f"{np.mean([x < 0.999 for x in B['gs']]) if B['gs'] else float('nan'):.2f}, min {min(B['gs']) if B['gs'] else float('nan'):.3f}", flush=True)
        if B['cur']: B['ref'] = float(np.median(B['cur'])) * float(getattr(cfg, 'inf_gate_beta_ref', 1.0))
        B['cur'] = []; B['gs'] = []; B['ema'] = None


def _dw_write_verifier(model, cfg, vis, sp, cand, LR, rw, gt, S_slot):
    """12 Dec kra119 VERIFIED WRITES (MODEL CHANGE, inf_rule_steps_write_verify): a gated step-by-step answer A -r1-> B -r2-> C is written
    only when BOTH premises 'A r1 B.' and 'B r2 C.' are supported by this sleep's memory code (the complete-then-verify readout runs earlier
    in the same sleep) and neither is SUPERSEDED in the reader's records (a newer answer for the same subject and relation). Label-free cut:
    the 5th percentile of the weaker premise's support on the gated chains of the PLANTED composites (composites read in the text). With no
    memory code this sleep (early visits) every gated write goes through as before. Returns a predicate on step tuples (with .desc)."""
    from platypus.inference.latmem import cv_support
    NEW = {}
    for i_, e_ in enumerate(model.__dict__.get('_rec_fs') or []):
        NEW.setdefault((str(e_.get('A')), str(e_.get('r', '')).strip()), {})[str(e_.get('ans'))] = i_
    def supd(A, r, B):
        d_ = NEW.get((str(A), str(r).strip()))
        if not d_: return False
        mine = d_.get(str(B), -1); return any(v_ > mine for b_, v_ in d_.items() if b_ != str(B))
    def prem(o):
        p_ = LR.get(rw[o[0][2]])
        return None if not p_ or not o[1] or not o[2] else (f"{o[0][3]} {p_[0]} {o[1]}.", f"{o[1]} {p_[1]} {o[2]}.", p_)
    cal = [o for o in sp if gt(o) and prem(o)]; use = [o for o in cand if gt(o) and prem(o)]
    items = [(t.encode('latin-1', 'replace'), int(S_slot(o[0][0]))) for o in cal + use for t in prem(o)[:2]]
    sup = cv_support(model, items, vis) if items else None
    class _V:
        desc = ''
        def __call__(s, o): return True
    V = _V()
    if sup is None or len(cal) < 10: V.desc = f"no memory code or {len(cal)} read chains this sleep: writes unchanged"; return V
    S2 = {}
    for j, o in enumerate(cal + use): S2[id(o)] = min(float(sup[2 * j]), float(sup[2 * j + 1]))
    cut = float(np.quantile([S2[id(o)] for o in cal], 0.05)); V.desc = f"cut {cut:.3f} = 5% of {len(cal)} chains of composites read"
    def ok(o):
        if id(o) not in S2: return True
        a_, b_, p_ = prem(o)
        return S2[id(o)] >= cut and not supd(o[0][3], p_[0], o[1]) and not supd(o[1], p_[1], o[2])
    V.__class__.__call__ = lambda s, o: ok(o)
    return V


def _sharp_off(cfg):
    """2 Jan kra209c mix_sharp_nocopy: the copy batches run with the sharp read bypassed (restored afterwards, whatever happens)"""
    import contextlib
    from platypus.layers import _SHARP_OFF
    if not bool(getattr(cfg, 'mix_sharp_nocopy', False)): return contextlib.nullcontext()
    @contextlib.contextmanager
    def cm():
        sv = _SHARP_OFF['on']; _SHARP_OFF['on'] = True
        try: yield
        finally: _SHARP_OFF['on'] = sv
    return cm()


def copy_warmup(model, cfg, ts, get=None):
    """kra129 COPY WARM-UP (see _copy_warmup_inner); kra209c: with mix_sharp_nocopy the sharp read takes no part"""
    with _sharp_off(cfg): return _copy_warmup_inner(model, cfg, ts, get)


def copy_keep_step(model, cfg, ts, x=None):
    """kra131 COPY KEEP (see _copy_keep_inner); kra209c: with mix_sharp_nocopy the sharp read takes no part"""
    with _sharp_off(cfg): return _copy_keep_inner(model, cfg, ts, x)
