"""8 Dec 2026 kra90: LEARNED LATENT COMPOSITION on real text, on the trunk's own codes (inf_lc; readout - nothing reaches training or answers).

Offline (litests/latent_compose.py, DocRED, 3 seeds, 3000 queries): learned latent composition (B) >= enforced rules (A) on 3/3 seeds
(0.37-0.38 vs 0.30-0.37; renamed names no loss) and the HYBRID (both, rank-averaged) 0.45-0.47 vs chance 0.145. Here the same test runs
inside the model: a context's code is the TRUNK's state over the bytes between two names (the record store's records of the distant
documents read so far), not an offline byte table.
  A ENFORCED: a classifier on the codes of TOLD documents' contexts (gold relation + direction, or none) -> each pair a distribution over
     discrete relations; rules t1 o t2 => t3 mined over chains of the training documents; a query scored through the soft rules.
  B LEARNED: enc (trunk code -> 32) and a composition operator g learn from chains ALONE (no labels) that g(code a-b, code b-c) predicts
     the code of a-c (a-c contexts that do not contain b), plus renaming invariance (names are replaceable: a context with the document's
     other names replaced gives the same code). Told labels only NAME the queried relation (mean code of told pairs holding it).
  A+B HYBRID: the two scores rank-averaged.
QUERY: test documents (own hash, never trained on): (a, r, ?) with gold r on a-c, a-c contexts removed, c reachable through a bridge;
candidates c + up to 9 other names reachable the same way; first among them. Baselines BRIDGES, PRIOR (told tails of r); RENAMED.
The gold relations are used for the told documents and for scoring only."""
import collections, random, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SYL = 'bcdfghjklmnprstvwxz'


def _h(s, salt):
    return zlib.crc32((str(s) + '|' + salt).encode('utf-8', 'replace')) % 1000


def _pseudo(rr):
    return ''.join(rr.choice(_SYL) + rr.choice('aeiou') for _ in range(3))


def lc_readout(model, cfg, vis):
    """readout only: the global torch RNG is restored afterwards, so training after it is unchanged (kra90 local visit 3 drifted by a row)"""
    st = torch.get_rng_state()
    try:
        return _lc_readout(model, cfg, vis)
    finally:
        torch.set_rng_state(st)


def _lc_readout(model, cfg, vis):
    from platypus.inference.premises import _PM, _load_distant
    from platypus.inference.kmem import _km_prefix_states
    _load_distant(cfg); R = _PM.get('R') or []; ND = int(_PM.get('ND', 0)); PRD = _PM.get('PRD') or {}
    nv = max(1, int(getattr(cfg, 'inf_premises_visits', 10))); ndv = int(round(ND * min(1.0, (vis + 1) / nv)))
    NDOC = int(getattr(cfg, 'inf_lc_docs', 2000)); seed = int(getattr(cfg, 'seed', 0)) + vis; rs = random.Random(seed)
    docs = sorted({r[0] for r in R if r[0] < ndv}, key=lambda d: _h(d, 'lcd'))[:NDOC]; DS = set(docs)
    TEST = {d for d in docs if _h(d, 'lct') < 200}; TOLD = {d for d in docs if d not in TEST and _h(d, 'lco') < 430}
    CT = [r for r in R if r[0] in DS and 1 <= r[5] <= 12 and r[1] != r[2]]
    if len(CT) < 2000: print(f"  [LATENT COMPOSITION | visit {vis + 1}] {len(CT)} contexts (< 2000): skipped", flush=True); return
    dn = collections.defaultdict(set)
    for r in CT: dn[r[0]] |= {r[1], r[2]}
    ren = []
    for r in CT:                                                              # renamed view: the document's other names in the context replaced
        rr = random.Random(_h(r[0], 'lcp')); t = ' ' + r[3] + ' '
        for n in sorted(dn[r[0]], key=len, reverse=True):
            if len(n) > 2 and n.lower() in t: t = t.replace(n.lower(), _pseudo(random.Random(_h(n, str(r[0])))))
        ren.append(t)
    was = model.training; model.eval()
    try:
        Ho, _ = _km_prefix_states(model, [' ' + r[3] + ' ' for r in CT]); Hr, _ = _km_prefix_states(model, ren)
    finally:
        model.train(was)
    Ho = F.normalize(Ho.float().cpu(), dim=-1); Hr = F.normalize(Hr.float().cpu(), dim=-1); DM = Ho.shape[1]
    LBL = []
    for r in CT:
        g1 = PRD.get((r[1], r[2])) or set(); g2 = PRD.get((r[2], r[1])) or set()
        LBL.append((sorted(g1)[0] if g1 else None, sorted(g2)[0] if g2 else None))
    top = [x for x, n in collections.Counter(l for r, (a, b) in zip(CT, LBL) if r[0] in TOLD for l in (a, b) if l).most_common(20)]; TOPS = set(top)
    CL = sorted(top) + sorted(t + '~' for t in top) + ['NONE']; CI = {c: k for k, c in enumerate(CL)}; NC = len(CL)
    lab = lambda j: (LBL[j][0] if LBL[j][0] in TOPS else (LBL[j][1] + '~' if LBL[j][1] in TOPS else 'NONE'))
    FL = np.array([CI['NONE' if c == 'NONE' else (c[:-1] if c.endswith('~') else c + '~')] for c in CL])
    PC = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, r in enumerate(CT): PC[r[0]][(r[1], r[2])].append(k)
    def ctx(d, x, y, excl=None):
        L = [(k, False) for k in PC[d].get((x, y), ())] + [(k, True) for k in PC[d].get((y, x), ())]
        return [(k, v) for k, v in L if not excl or excl.lower() not in CT[k][3]] if excl else L
    def adj(d):
        A = collections.defaultdict(set)
        for (x, y) in PC[d]: A[x].add(y); A[y].add(x)
        return A
    # ---- A ENFORCED
    trA = [k for k, r in enumerate(CT) if r[0] in TOLD]; Wc = torch.zeros(DM, NC, requires_grad=True); bc = torch.zeros(NC, requires_grad=True)
    oc = torch.optim.Adam([Wc, bc], lr=1e-2); Xa = torch.cat([Ho[trA], Hr[trA]]); Ya = torch.tensor([CI[lab(k)] for k in trA] * 2)
    cw = 1.0 / torch.bincount(Ya, minlength=NC).clamp(min=1).float(); cw = cw / cw.mean()
    for _ in range(400):
        l = F.cross_entropy(Xa @ Wc * 10 + bc, Ya, weight=cw); oc.zero_grad(); l.backward(); oc.step()
    with torch.no_grad(): PO = F.softmax(Ho @ Wc * 10 + bc, -1).numpy(); PRn = F.softmax(Hr @ Wc * 10 + bc, -1).numpy()
    def pdist(d, x, y, rn=False):
        L = ctx(d, x, y)
        if not L: return None
        acc = np.zeros(NC, dtype=np.float32); P = PRn if rn else PO
        for k, rv in L:
            if d in TOLD: lb = CI[lab(k)]; acc[FL[lb] if rv else lb] += 1
            else: p = P[k]; acc += p[FL] if rv else p
        return acc / acc.sum()
    RC = collections.Counter(); RS = collections.Counter(); tr_docs = [d for d in docs if d not in TEST]
    for d in tr_docs:
        A_ = adj(d); D_ = {}
        dd = lambda x, y: D_[(x, y)] if (x, y) in D_ else D_.setdefault((x, y), pdist(d, x, y))
        for b in A_:
            for a in A_[b]:
                for c in A_[b]:
                    if a == c or c not in A_[a]: continue
                    t1, t2, t3 = int(dd(a, b).argmax()), int(dd(b, c).argmax()), int(dd(a, c).argmax())
                    if CL[t1] == 'NONE' or CL[t2] == 'NONE': continue
                    RS[(t1, t2)] += 1; RC[(t1, t2, t3)] += 1
    CONF = np.zeros((NC, NC, NC), dtype=np.float32)
    for (t1, t2, t3), n in RC.items():
        if RS[(t1, t2)] >= 5: CONF[t1, t2, t3] = n / RS[(t1, t2)]
    # ---- B LEARNED
    hd_, cd_ = int(getattr(cfg, 'inf_lc_hidden', 256)), int(getattr(cfg, 'inf_lc_dim', 32))   # kra90b: the small network the compression test chose (16 / 32)
    torch.manual_seed(seed); enc = nn.Sequential(nn.Linear(DM, hd_), nn.GELU(), nn.Linear(hd_, cd_)); INV = nn.Linear(cd_, cd_, bias=False)
    g = nn.Sequential(nn.Linear(2 * cd_, hd_), nn.GELU(), nn.Linear(hd_, cd_)); opt = torch.optim.Adam(list(enc.parameters()) + list(INV.parameters()) + list(g.parameters()), lr=1e-3)
    tri = []
    for d in tr_docs:
        A_ = adj(d)
        for b in A_:
            for a in A_[b]:
                for c in A_[b]:
                    if a == c or c not in A_[a]: continue
                    ac = ctx(d, a, c, excl=b)
                    if ac: tri.append((ctx(d, a, b), ctx(d, b, c), ac))
    if len(tri) < 200: print(f"  [LATENT COMPOSITION | visit {vis + 1}] {len(tri)} training chains (< 200): skipped", flush=True); return
    def code(L, rn):
        k = torch.tensor([x[0] for x in L]); rv = torch.tensor([x[1] for x in L])
        z = F.normalize(enc((Hr if rn else Ho)[k]), dim=-1); return torch.where(rv[:, None], F.normalize(INV(z), dim=-1), z)
    NB = min(512, len(tri)); steps = int(getattr(cfg, 'inf_lc_steps', 3000))
    for st in range(steps):
        bt = [tri[j] for j in np.random.RandomState(seed * 7919 + st).randint(0, len(tri), NB)]; rn = st % 2 == 1
        pr = F.normalize(g(torch.cat([code([rs.choice(t[0]) for t in bt], rn), code([rs.choice(t[1]) for t in bt], rn)], -1)), dim=-1)
        lc = F.cross_entropy(pr @ code([rs.choice(t[2]) for t in bt], not rn).t() / 0.1, torch.arange(NB))
        kk = torch.randint(0, len(CT), (512,)); zo = F.normalize(enc(Ho[kk]), dim=-1); zr = F.normalize(enc(Hr[kk]), dim=-1)
        li = F.cross_entropy(zo @ zr.t() / 0.1, torch.arange(512)); lv = (INV(INV(zo)) - zo).pow(2).sum(-1).mean()
        loss = lc + li + 0.1 * lv; opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); g.eval()
    with torch.no_grad():
        acc = collections.defaultdict(list)
        for d in TOLD:
            for (x, y) in list(PC[d].keys()):
                for (h, t) in ((x, y), (y, x)):
                    for rl in (PRD.get((h, t)) or ()):
                        if rl in TOPS: acc[rl].append(code(ctx(d, h, t), False).mean(0))
        PROTO = {rl: F.normalize(torch.stack(L).mean(0), dim=-1) for rl, L in acc.items()}
        FEWV = {}                                                              # kra90b FEW-PAIR NAMING (after Balestriero & LeCun 2026: one map on ~10 pairs):
        if int(getattr(cfg, 'inf_lc_few', 0)) or float(getattr(cfg, 'inf_lc_belief', 0.0)) > 0:   #   (on with the belief gate) relation r named by the mean code of only n told pairs (3 draws), or by a
            rf = random.Random(seed + 77)                                      #   budget of n per relation spent on pairs chosen WITHOUT labels for diversity
            for n in (1, 3, 10, 30):                                           #   (k-means++ over every told pair's code: the anchor picks what to label)
                for dr in range(3):
                    FEWV[f'n={n} d{dr}'] = {rl: F.normalize(torch.stack(rf.sample(L, min(n, len(L)))).mean(0), dim=-1) for rl, L in acc.items()}
            TPz = [(F.normalize(z, dim=-1), rl) for rl, L in sorted(acc.items()) for z in L]
            if TPz:
                Zt = torch.stack([z for z, _ in TPz])
                for n in (3, 10):
                    bud = n * len(acc); pick = [rf.randrange(len(TPz))]; d2 = 1 - Zt @ Zt[pick[0]]
                    while len(pick) < min(bud, len(TPz)):
                        p_ = (d2.clamp(min=0) ** 2).numpy().astype(np.float64)
                        if p_.sum() <= 0: break
                        j = int(np.random.RandomState(len(pick) + seed).choice(len(TPz), p=p_ / p_.sum())); pick.append(j); d2 = torch.minimum(d2, 1 - Zt @ Zt[j])
                    for nm_, ix_ in ((f'diverse budget {n}/rel', pick), (f'random budget {n}/rel', rf.sample(range(len(TPz)), min(bud, len(TPz))))):
                        by_ = collections.defaultdict(list)
                        for j in ix_: by_[TPz[j][1]].append(TPz[j][0])
                        FEWV[nm_] = {rl: F.normalize(torch.stack(L).mean(0), dim=-1) for rl, L in by_.items()}
    PRIOR = collections.defaultdict(collections.Counter)
    for d in TOLD:
        for (x, y) in PC[d]:
            for (h, t) in ((x, y), (y, x)):
                for rl in (PRD.get((h, t)) or ()): PRIOR[rl][t] += 1
    # ---- queries
    Q = []
    for d in sorted(TEST):
        A_ = adj(d); two = collections.defaultdict(set)
        for b in A_:
            for a in A_[b]:
                for c in A_[b]:
                    if a != c: two[a].add(c)
        for a in list(two):
            for c in two[a]:
                for rl in sorted(PRD.get((a, c)) or ()):
                    if rl not in TOPS: continue
                    oth = [x for x in two[a] if x != c and rl not in (PRD.get((a, x)) or set())]
                    if len(oth) >= 3: Q.append((d, a, c, rl, [c] + rs.sample(oth, min(9, len(oth)))))
    rs.shuffle(Q); Q = Q[:int(getattr(cfg, 'inf_lc_q', 1500))]
    blf = float(getattr(cfg, 'inf_lc_belief', 0.0))                          # kra90b BELIEF GATE: test documents split by hash into CALIBRATION (gold used
    CALD = {d for d in TEST if _h(d, 'lcb') < 500} if blf > 0 else set()      #   only to set the threshold) and EVALUATION halves
    if len(Q) < 30: print(f"  [LATENT COMPOSITION | visit {vis + 1}] {len(Q)} queries (< 30): skipped", flush=True); return
    PCC = {}
    def pc(d, x, y, rn):
        k = (d, x, y, rn)
        if k not in PCC: PCC[k] = F.normalize(code(ctx(d, x, y), rn).mean(0), dim=-1)
        return PCC[k]
    rk = lambda v: np.argsort(np.argsort(v)) / max(1, len(v) - 1); out = {}; BEL = {}; FEWO = {}
    with torch.no_grad():
        for rn in (False, True):
            res = collections.defaultdict(list)
            for (d, a, c, rl, cands) in Q:
                A_ = adj(d); sc = collections.defaultdict(list)
                for x in cands:
                    br = [b for b in A_[a] if b in A_.get(x, ()) and b not in (a, x)]
                    sc['BRIDGES'].append(len(br) + 1e-3 * rs.random()); sc['PRIOR'].append((0 if rn else PRIOR[rl][x]) + 1e-3 * rs.random())
                    ba, bb = -1.0, -9.0; vs = []
                    for b in br:
                        p1, p2 = pdist(d, a, b, rn), pdist(d, b, x, rn)
                        if p1 is not None and p2 is not None: ba = max(ba, float(np.einsum('i,j,ij->', p1, p2, CONF[:, :, CI[rl]])))
                        if rl in PROTO:
                            v = F.normalize(g(torch.cat([pc(d, a, b, rn), pc(d, b, x, rn)])), dim=-1); vs.append(v); bb = max(bb, float(v @ PROTO[rl]))
                    sc['A ENFORCED'].append(ba + 1e-6 * rs.random()); sc['B LEARNED'].append(bb + 1e-6 * rs.random())
                    for vk, PV in FEWV.items():
                        sc['_few_' + vk].append((max(float(v @ PV[rl]) for v in vs) if (vs and rl in PV) else -9.0) + 1e-6 * rs.random())
                sc['A+B HYBRID'] = list(rk(sc['A ENFORCED']) + rk(sc['B LEARNED']) + 1e-6 * np.random.RandomState(len(res['BRIDGES'])).rand(len(cands)))
                for k, v in sc.items(): res[k].append(int(np.argmax(v)) == 0)
                if blf > 0:                                                    # margin of the top candidate over the second (rank-free for A+B: raw sums)
                    for k in ('BRIDGES', 'B LEARNED', 'A+B HYBRID'):
                        v = np.sort(np.asarray(sc[k], float))[::-1]; res['_m_' + k].append(float(v[0] - v[1]))
                    res['_cal'].append(d in CALD)
                    res['_agA'].append(max(sc['A ENFORCED']) > -0.5 and int(np.argmax(sc['A ENFORCED'])) == int(np.argmax(sc['B LEARNED'])))   # kra96
            out[rn] = {k: float(np.mean(v)) for k, v in res.items() if not k.startswith('_')}
            if FEWV:
                agg = collections.defaultdict(list)
                for k, v in res.items():
                    if k.startswith('_few_'): agg[k[5:].rsplit(' d', 1)[0] if k[5:].startswith('n=') else k[5:]].append(float(np.mean(v)))
                FEWO[rn] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in agg.items()}
            if blf > 0: BEL[rn] = res
    ch = float(np.mean([1 / len(q[4]) for q in Q]))
    print(f"  [LATENT COMPOSITION | visit {vis + 1}] kra90 on the TRUNK's codes: {len(docs)} distant documents ({len(TEST)} test, {len(TOLD)} told), {len(CT)} contexts, "
          f"{len(tri)} training chains, composition loss {float(lc.detach()):.3f} (chance {np.log(NB):.2f}), renaming loss {float(li.detach()):.3f}; {len(Q)} queries, chance {ch:.3f}", flush=True)
    for rn in (False, True):
        print(f"  [LATENT COMPOSITION | visit {vis + 1}] {'RENAMED ' if rn else 'ORIGINAL'} first among candidates: " + " | ".join(f"{k} {v:.3f}" for k, v in out[rn].items()), flush=True)
    for rn, fo in FEWO.items():
        print(f"  [LATENT COMPOSITION, FEW-PAIR NAMING | visit {vis + 1}] kra90b (readout) {'RENAMED' if rn else 'ORIGINAL'}: B LEARNED with each relation named by only n "
              f"told pairs (mean of 3 draws) or a label budget chosen without labels (diverse) vs at random; all told pairs: {out[rn]['B LEARNED']:.3f} || "
              + " | ".join(f"{k} {m:.3f}" + (f" +-{sd:.3f}" if k.startswith('n=') else "") for k, (m, sd) in fo.items()), flush=True)
    if blf > 0: _lc_belief_report(BEL, blf, vis, ch, agree=int(getattr(cfg, 'inf_lc_agree', 0)))
    model.__dict__['_lc_last'] = out


def _lc_belief_report(BEL, prec, vis, ch, agree=0):
    """kra90b BELIEF GATE (readout): answer (a, r, ?) with the top candidate only when its margin over the second is at least t; t is the
    smallest margin whose answers on the CALIBRATION half are right at least `prec` of the time (gold used there only); reported on the
    EVALUATION half: share answered, right when answering, WRONG (share of all questions: false beliefs if taught), against bridges."""
    for rn, res in BEL.items():
        cal = np.array(res['_cal'], bool); parts = []
        keys = ['BRIDGES', 'B LEARNED', 'A+B HYBRID']
        if agree and '_agA' in res:                                            # kra96 AGREEMENT GATE: B's margin, only where the rule path agrees
            ag = np.array(res['_agA'], bool); okB = np.array(res['B LEARNED'], bool); ev0 = ~cal
            res = dict(res); res['B, A AGREES'] = res['B LEARNED']; res['_m_B, A AGREES'] = list(np.where(ag, np.array(res['_m_B LEARNED'], float), -np.inf))
            keys.append('B, A AGREES')
            print(f"  [LATENT COMPOSITION, AGREEMENT | visit {vis + 1}] kra96 (readout) {'RENAMED' if rn else 'ORIGINAL'}: the rule path fires and picks B's candidate on "
                  f"{ag[ev0].mean():.2f} of the EVALUATION half; B right there {(okB[ev0 & ag].mean() if (ev0 & ag).any() else float('nan')):.2f}, "
                  f"where it does not {(okB[ev0 & ~ag].mean() if (ev0 & ~ag).any() else float('nan')):.2f}", flush=True)
        for k in keys:
            ok = np.array(res[k], bool); m = np.array(res['_m_' + k], float); t = None
            if cal.sum() >= 20 and (~cal).sum() >= 20:
                o = np.argsort(-m[cal]); okc = ok[cal][o]; prc = np.cumsum(okc) / np.arange(1, len(okc) + 1); mc = m[cal][o]
                good = [i for i in range(9, len(okc)) if prc[i] >= prec and np.isfinite(mc[i])]
                if good: t = float(m[cal][o][max(good)])
            ev = ~cal; ans = ev & (m >= t) if t is not None else np.zeros_like(ev)
            na = int(ans.sum()); ne = int(ev.sum())
            parts.append(f"{k}: threshold {'none reaches it' if t is None else format(t, '.3f')} | answered {na / max(1, ne):.2f} ({na} of {ne}), right when answering "
                         f"{(ok[ans].mean() if na else float('nan')):.2f}, WRONG {(((~ok) & ans).sum() / max(1, ne)):.3f} of all | ungated first {ok[ev].mean():.2f}")
        print(f"  [LATENT COMPOSITION, BELIEF GATE | visit {vis + 1}] kra90b (readout) {'RENAMED' if rn else 'ORIGINAL'}: answer only when the top candidate's margin "
              f"over the second clears the threshold that keeps the CALIBRATION half's answers right >= {prec:.2f} (gold used there only); EVALUATION half "
              f"(chance {ch:.3f}) || " + " || ".join(parts), flush=True)
