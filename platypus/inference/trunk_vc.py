"""27 Dec kra190 TRUNK VARIANCE/COVARIANCE (inf_trunk_vc): a word-free anti-collapse term on the trunk's real-text states.

Local CPU test (27 Dec, byte GRU, domains A then B, 3 seeds): the variance/covariance part of JEPA is the part that reshapes the
manifold (anisotropy 0.98 -> 0.90-0.93 with random byte spans, CKA of A's representations across B 0.81 -> 0.90 on 3/3 seeds,
prequential bits -0.25% on 3/3) at baseline forgetting; the prediction part alone added bits on 3/3 seeds. No sentence pairs, no
names, no trunk copy: the batch's own byte spans are mean-pooled and the variance hinge + decorrelation (VICReg, Bardes et al. 2022)
is applied to them (bounded, scale-free form: see _vicreg). The readout reports the term, the effective rank and the anisotropy of the pooled spans per visit."""
import torch
import torch.nn.functional as F

_TVC = {}


def _vicreg(z):
    """BOUNDED, scale-free variance/covariance (kra190): spans layer-normed over features; variance hinge on the per-feature std
    across spans (0 spread, collapse -> 1); decorrelation as the MEAN squared off-diagonal CORRELATION (isotropic -> ~1/N, one
    direction -> 1). Each part lies in [0, 1], whatever the trunk's width or scale (the raw VICReg form read 2673 at visit 1 of a tiny run)."""
    z = F.layer_norm(z, z.shape[-1:]); zc = z - z.mean(0); std = torch.sqrt(zc.var(0) + 1e-4); v = F.relu(1 - std).mean()
    zn = zc / std; D = z.shape[1]; c = (zn.T @ zn) / (len(z) - 1); off = c - torch.diag(torch.diag(c))
    return v + (off ** 2).sum() / (D * (D - 1))


def span_vc(h, cfg, step):
    """h: (B, T, D) real-text trunk states with grad. Two random offsets; each cuts the rows into non-overlapping spans of
    inf_trunk_vc_span bytes, mean-pools each span (B * spans samples), and applies the variance/covariance term."""
    L = int(getattr(cfg, 'inf_trunk_vc_span', 32)); B, T, D = h.shape; n = (T - L) // L
    if n < 1 or B * n < 16: return None
    out = 0.0
    for _ in range(2):
        o = int(torch.randint(0, T - n * L + 1, (1,)))
        z = h[:, o:o + n * L].float().reshape(B, n, L, D).mean(2).reshape(B * n, D)
        out = out + _vicreg(z)
    if step % 50 == 0:                                                   # readout: geometry of the pooled spans (no grad)
        with torch.no_grad():
            zc = z.detach() - z.detach().mean(0); s = torch.linalg.svdvals(zc); p = s ** 2 / (s ** 2).sum().clamp_min(1e-12)
            er = float(torch.exp(-(p * (p + 1e-12).log()).sum())); zn = F.normalize(z.detach(), dim=-1); an = float(zn.mean(0).norm())
            a = _TVC.setdefault('acc', [0.0, 0.0, 0.0, 0]); a[0] += float(out.detach()); a[1] += er; a[2] += an; a[3] += 1
    return out


def tvc_report(vis, w=None):
    a = _TVC.pop('acc', None)
    if not a or not a[3]: return
    print(f"  [TRUNK VARIANCE/COVARIANCE | visit {vis}] (kra190, word-free: {a[3]} sampled steps" + (f", weight {w:g}" if w is not None else '') + f") term {a[0] / a[3]:.3f} | pooled byte spans: "
          f"effective rank {a[1] / a[3]:.1f}, anisotropy (norm of the mean direction, 1 = one direction) {a[2] / a[3]:.3f}", flush=True)


# ---------------- 28 Dec kra192 STAGE 1: SPAN JEPA IN THE TRUNK (inf_trunk_span) ----------------
# Local toys (trunk_jepa_span.py, 3 seeds): a random 16-byte span of a few real rows is masked; the trunk state a few bytes AFTER the span predicts
# the span's pooled, layer-normed latent from the live trunk on the unmasked text (online target, gradient stopped - no trunk copy), with the
# anti-collapse term on: forgetting -14 to -16 pct (quarter rows -10 pct), bits about -2.5 pct, structure probes modestly up. Without anti-collapse
# span prediction did nothing. The predictor head lives outside the model's parameters with its own Adam (stepped one call later, after the backward).
_SPJ = {}


def span_jepa(model, x, h, cfg, step):
    """x (B, T) real bytes, h (B, T, D) their trunk states (with grad). Returns the span JEPA loss or None."""
    import torch.nn as nn
    nr = max(1, int(round(x.shape[0] * float(getattr(cfg, 'inf_trunk_span_rows', 0.25)))))
    L = int(getattr(cfg, 'inf_trunk_span_len', 16)); gap = int(getattr(cfg, 'inf_trunk_span_gap', 4)); T = x.shape[1]; D = h.shape[-1]
    if T < L + gap + 8: return None
    P = _SPJ.get('P')
    if P is None or P[0].in_features != D:
        from platypus.common import _gpu_adam
        P = nn.Sequential(nn.Linear(D, 1024), nn.GELU(), nn.Linear(1024, D)).to(h.device); _SPJ['P'] = P
        _SPJ['opt'] = _gpu_adam(P.parameters(), lr=float(getattr(cfg, 'inf_trunk_span_lr', 3e-4)))
    elif P[0].weight.grad is not None:                                 # the previous call's backward has run: step the head
        _SPJ['opt'].step(); _SPJ['opt'].zero_grad(set_to_none=True)
    g_ = _SPJ.get('gen')                                               # 28 Dec review: its own generator, so the span draws do not shift the
    if g_ is None:                                                     #   global random stream (batches, dreams) against a run without Stage 1
        g_ = torch.Generator(); g_.manual_seed(int(getattr(cfg, 'seed', 0)) + 9192); _SPJ['gen'] = g_
    s0 = int(torch.randint(4, T - L - gap, (1,), generator=g_)); mask_b = int(getattr(cfg, 'inf_trunk_span_byte', 95))
    end = s0 + L + gap
    can_trunc = (getattr(getattr(model, 'cfg', cfg), 'route_mode', 'none') == 'none' and all(getattr(b, 'calib', None) is None for b in getattr(model, 'blocks', ())))
    xm = (x[:nr, :end] if can_trunc else x[:nr]).clone(); xm[:, s0:s0 + L] = mask_b
    from platypus.protection import _KF
    kf0 = _KF.get('on', False); _KF['on'] = False                     # the masked pass adds no protection statistics
    sv_ = {k: getattr(model, k).clone() for k in ('emb_usage', 'emb_drive', 'emb_drive_ema', 'emb_drive_slow', 'emb_drive_peak') if torch.is_tensor(getattr(model, k, None))}
    ngc_ = model.__dict__.pop('_ng_cur', None)                         # 28 Dec review: nor usage, drive or n-gram counts (the masked bytes are not text)
    try: hm = model.features(xm, nstat=nr)
    finally:
        _KF['on'] = kf0
        for k, v in sv_.items(): getattr(model, k).copy_(v)
        if ngc_ is not None: model.__dict__['_ng_cur'] = ngc_
    q = hm[:, end - 1].float()
    with torch.no_grad(): tz = F.layer_norm(h[:nr, s0:s0 + L].float().mean(1), (D,))
    pz = P(q); loss = F.smooth_l1_loss(pz, tz)
    if step % 50 == 0:
        with torch.no_grad():
            pn = F.normalize(pz.detach(), dim=-1); tn = F.normalize(tz, dim=-1); cos = float((pn * tn).sum(-1).mean())
            sh = float((pn * tn.roll(1, 0)).sum(-1).mean()) if nr > 1 else float('nan')
            a = _SPJ.setdefault('acc', [0.0, 0.0, 0.0, 0]); a[0] += float(loss.detach()); a[1] += cos; a[2] += sh; a[3] += 1
    return loss


def span_report(vis, w):
    a = _SPJ.pop('acc', None)
    if not a or not a[3]: return
    print(f"  [TRUNK SPAN JEPA | visit {vis}] (kra192, word-free: {a[3]} sampled steps, weight {w:g}) loss {a[0] / a[3]:.3f} | "
          f"prediction vs target cosine {a[1] / a[3]:.3f} (another row's span {a[2] / a[3]:.3f})", flush=True)


# ---------------- 29 Dec kra197: REFERENT JEPA IN THE TRUNK (inf_trunk_ref; off by default) ----------------
# Local toys (entity_track_test.py, seeds 3-6, held-out documents): masking a LATER MENTION and predicting the pooled latent of the FIRST
# mention, with the anti-collapse term on, raised which-person-is-meant over anti-collapse alone by pronoun +0.03, description +0.07 (all four
# seeds), subject at sentence end +0.01, and over next-byte only by +0.13 / +0.10 / +0.21; no forgetting cost after a domain switch (+0.78 to
# +0.80 against +0.82). On REAL prose a small toy (262 paragraphs) learned no reference at all, so this ships off, as a GPU test of scale.
# Word-free: a mention is an EXACT BYTE REPEAT of inf_trunk_ref_len bytes inside a row; of a row's repeats the one rarest across the batch's
# rows is taken (bursty in this row, rare elsewhere: names and topic terms, not ' of the '). No names, capitals or separators are used.
_REF = {}


def _ref_pairs(xb, nr, L, gap, rng):
    """xb: (B, T) uint8 numpy. For each of the first nr rows, the (first, later) start of its exact L-byte repeat rarest across rows, or None."""
    import numpy as np
    B, T = xb.shape
    if T < 2 * L + gap + 2: return [None] * nr
    w = np.lib.stride_tricks.sliding_window_view(xb.astype(np.int64), L, axis=1)            # (B, T-L+1, L)
    h = np.zeros(w.shape[:2], np.int64)
    for k in range(L): h = (h * 1000003 + w[..., k]) & 0x7FFFFFFFFFFF
    df = {}
    for b in range(B):
        for v in np.unique(h[b]): df[int(v)] = df.get(int(v), 0) + 1
    out = []
    for b in range(nr):
        first = {}; best = None
        for j, v in enumerate(h[b].tolist()):
            i = first.get(v)
            if i is None: first[v] = j; continue
            if j - i < L or j + L + gap > T: continue
            if len(set(xb[b, j:j + L].tolist())) < 3: continue          # runs of one or two bytes (padding, rules) are not mentions
            key = (df[v], rng.random())
            if best is None or key < best[0]: best = (key, i, j)
        out.append(None if best is None else (best[1], best[2]))
    return out


def ref_jepa(model, x, h, cfg, step):
    """x (B, T) real bytes, h (B, T, D) their trunk states (with grad). Returns the referent JEPA loss or None."""
    import random
    import torch.nn as nn
    nr = max(1, int(round(x.shape[0] * float(getattr(cfg, 'inf_trunk_ref_rows', 0.125)))))
    L = int(getattr(cfg, 'inf_trunk_ref_len', 8)); gap = int(getattr(cfg, 'inf_trunk_ref_gap', 4)); D = h.shape[-1]
    rng = _REF.get('rng')
    if rng is None: rng = random.Random(int(getattr(cfg, 'seed', 0)) + 9197); _REF['rng'] = rng   # own stream: no shift of the run's draws
    pr = _ref_pairs(x.detach().to('cpu').numpy().astype('uint8'), nr, L, gap, rng)
    rows = [k for k, p in enumerate(pr) if p is not None]
    a = _REF.setdefault('acc', [0.0, 0.0, 0.0, 0, 0, 0])
    a[4] += len(rows); a[5] += nr
    if len(rows) < 2: return None
    P = _REF.get('P')
    if P is None or P[0].in_features != D:
        from platypus.common import _gpu_adam
        P = nn.Sequential(nn.Linear(D, 1024), nn.GELU(), nn.Linear(1024, D)).to(h.device); _REF['P'] = P
        _REF['opt'] = _gpu_adam(P.parameters(), lr=float(getattr(cfg, 'inf_trunk_ref_lr', 3e-4)))
    elif P[0].weight.grad is not None:
        _REF['opt'].step(); _REF['opt'].zero_grad(set_to_none=True)
    mask_b = int(getattr(cfg, 'inf_trunk_span_byte', 95)); ix = torch.tensor(rows, device=x.device)
    max_end = max(pr[k][1] + L + gap for k in rows)
    can_trunc = (getattr(getattr(model, 'cfg', cfg), 'route_mode', 'none') == 'none' and all(getattr(b, 'calib', None) is None for b in getattr(model, 'blocks', ())))
    xm = (x[ix, :max_end] if can_trunc else x[ix]).clone()
    for r_, k in enumerate(rows): j = pr[k][1]; xm[r_, j:j + L] = mask_b
    from platypus.protection import _KF
    kf0 = _KF.get('on', False); _KF['on'] = False                     # as the span JEPA: the masked pass adds no protection statistics,
    sv_ = {k: getattr(model, k).clone() for k in ('emb_usage', 'emb_drive', 'emb_drive_ema', 'emb_drive_slow', 'emb_drive_peak') if torch.is_tensor(getattr(model, k, None))}
    ngc_ = model.__dict__.pop('_ng_cur', None)                         #   usage, drive or n-gram counts
    try: hm = model.features(xm, nstat=len(rows))
    finally:
        _KF['on'] = kf0
        for k, v in sv_.items(): getattr(model, k).copy_(v)
        if ngc_ is not None: model.__dict__['_ng_cur'] = ngc_
    q_pos = torch.tensor([pr[k][1] + L + gap - 1 for k in rows], dtype=torch.long, device=hm.device)
    q = hm[torch.arange(len(rows), device=hm.device), q_pos].float()
    with torch.no_grad(): tz = F.layer_norm(torch.stack([h[k, pr[k][0]:pr[k][0] + L].float().mean(0) for k in rows]), (D,))
    pz = P(q); loss = F.smooth_l1_loss(pz, tz)
    if step % 50 == 0:
        with torch.no_grad():
            pn = F.normalize(pz.detach(), dim=-1); tn = F.normalize(tz, dim=-1)
            a[0] += float(loss.detach()); a[1] += float((pn * tn).sum(-1).mean()); a[2] += float((pn * tn.roll(1, 0)).sum(-1).mean()); a[3] += 1
    return loss


def ref_report(vis, w):
    a = _REF.pop('acc', None)
    if not a or not a[5]: return
    print(f"  [TRUNK REFERENT JEPA | visit {vis}] (kra197, word-free: exact byte repeats; weight {w:g}) rows with a repeat {a[4] / a[5]:.2f} | "
          + (f"{a[3]} sampled steps: loss {a[0] / a[3]:.3f} | prediction vs FIRST mention cosine {a[1] / a[3]:.3f} (another row's first mention {a[2] / a[3]:.3f})" if a[3] else "no sampled step"), flush=True)


# ---------------- 29 Dec kra197: DOES THE TRUNK USE WHO IS MEANT? BEHAVIOURAL MINIMAL PAIRS (inf_trunk_ref_behave; readout) ----------------
# After arXiv 2612.44217 (V-JEPA 2 'knowing without expecting': belief decodable at 89-97 pct, predicted behaviour moved 0.4 pct): probe and
# cosine readouts show what is DECODABLE, not what is USED. Here each pair is two passages identical except the first sentence, swapped so the
# referent of the same subject string ('The sailor', 'She') flips; behaviour = whether the trunk's next-byte prediction of the OBJECT (the
# other person's name) moves with who is meant. POSITIVE CONTROL: the subject is the full name. Fresh random names (never read); templates are
# English text the trunk reads anyway (a readout, never a training rule). Own random stream; nothing trained or counted.
_TYPES9 = ['singer', 'painter', 'doctor', 'lawyer', 'sailor', 'farmer', 'teacher', 'baker', 'pilot', 'tailor']
_VERBS9 = ['thanked', 'visited', 'called', 'praised', 'warned', 'helped', 'invited', 'followed']


def _name9(r):
    return (''.join(r.choice('bcdfgklmnprstvz') + r.choice('aeiou') for _ in range(r.randint(2, 3)))).capitalize()


def ref_pairs(seed, n):
    """[(kind, [(prefix, right_object, wrong_object) for both halves])] - right = the person NOT meant by the subject (the object)"""
    import random
    r = random.Random(seed); out = []
    for kind in ('description', 'pronoun', 'name'):
        for _ in range(n):
            A, B = _name9(r), _name9(r)
            while B == A: B = _name9(r)
            ta, tb = r.sample(_TYPES9, 2); v = r.choice(_VERBS9); halves = []
            for swap in (False, True):
                if kind == 'description':                                  # 'The <ta>' means A, or B once the types are swapped
                    t1, t2 = (tb, ta) if swap else (ta, tb); pre = f"{A}, a {t1}, met {B}, a {t2}, in town. The {ta} {v} "; ref = B if swap else A
                elif kind == 'pronoun':                                    # 'She' means A, or B once the genders are swapped
                    g1, g2 = ('man', 'woman') if swap else ('woman', 'man'); pre = f"A {g1} named {A} and a {g2} named {B} met in town. She {v} "; ref = B if swap else A
                else:                                                      # positive control: the referent named outright
                    pre = f"{A}, a {ta}, met {B}, a {tb}, in town. {B if swap else A} {v} "; ref = B if swap else A
                oth = A if ref == B else B; halves.append((pre, oth, ref))
            out.append((kind, halves))
    return out


@torch.no_grad()
def ref_behave_report(model, cfg, dom_id, vis):
    """prints, per kind, the share of pairs whose summed object log-prob shift follows who is meant, and the mean shift (nats)"""
    import numpy as np
    from platypus.layers import _CARRY
    from platypus.private import _XDG
    from platypus.conduit import _carry_load, _carry_save
    from platypus.protection import _KF
    n = int(getattr(cfg, 'inf_trunk_ref_behave_n', 200)); P = ref_pairs(int(getattr(cfg, 'seed', 0)) + 9198, n)
    dev = next(model.parameters()).device; was = model.training; model.eval()
    sv = _carry_save(); _CARRY.update(on=False, st={}, new={}); sc = _XDG['cur']; _XDG['cur'] = int(dom_id); kf0 = _KF.get('on', False); _KF['on'] = False
    ngc = model.__dict__.pop('_ng_cur', None)
    try:
        seqs = []
        for kind, halves in P:
            for pre, oth, ref in halves: seqs += [(pre, oth), (pre, ref)]
        lps = []
        for s0 in range(0, len(seqs), 64):
            ch = seqs[s0:s0 + 64]; bs = [(p + c + '.').encode('latin-1', 'replace') for p, c in ch]; L = max(map(len, bs))
            X_np = np.zeros((len(bs), L), dtype=np.int64)
            for j, b in enumerate(bs): X_np[j, :len(b)] = np.frombuffer(b, dtype=np.uint8)
            X = torch.from_numpy(X_np).to(dev)
            lp = torch.log_softmax(model(X[:, :-1], int(dom_id)).float(), -1)
            for j, ((p, c), b) in enumerate(zip(ch, bs)):
                n0 = len(p.encode('latin-1', 'replace')); lps.append(float(lp[j, n0 - 1:len(b) - 1].gather(-1, X[j, n0:len(b), None]).sum()))
    finally:
        _carry_load(sv); _XDG['cur'] = sc; _KF['on'] = kf0
        if ngc is not None: model.__dict__['_ng_cur'] = ngc
        model.train(was)
    res = {}; k = 0
    for kind, halves in P:
        tot = 0.0
        for _ in halves: tot += lps[k] - lps[k + 1]; k += 2
        res.setdefault(kind, []).append(tot)
    msg = ' | '.join(f"{kd} {np.mean(np.array(v) > 0):.2f} / {np.mean(v):+.2f}" for kd, v in res.items())
    print(f"  [TRUNK REFERENT, BEHAVIOURAL MINIMAL PAIRS | visit {vis}] (kra197 readout, after 2612.44217: decodable is not used) {n} pairs per kind, the same subject "
          f"string, the first sentence swapped so who is meant flips; share of pairs whose next-byte prediction of the OBJECT moves with the referent / mean "
          f"log-prob shift (nats): {msg} (name = positive control; 0.50 / 0 = not used)", flush=True)
    return res
