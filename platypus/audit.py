"""6 Dec 2026 kra80 INTERFERENCE AUDIT (option audit_interf N, off by default; nothing in training changes).

Every N-th training step, each term added to the step's loss (next byte, the old domains' KL, the dream KL, anchors, the conduit's
replay, reconstruction, carry) is differentiated ON ITS OWN (torch.autograd.grad, retain_graph: the step's own backward is untouched),
and the interleaved distillation step's gradient (question rows, alignment, source replay, its anchor KL) is taken as the difference
of the accumulated gradient before and after it. Reported: per term its share of the gradient norm, and the cosine between every
pair of terms over the shared parameters (negative = the terms pull the same weights in opposite directions), with the share of
sampled steps where each pair conflicts. The question asked: which objectives fight over the trunk?
"""
import collections
import torch

WM = {'on': False, 'cur': [], 'acc': {}, 'n': 0}   # 27 Dec kra190 WAKE MEMORY PROFILE (option wake_mem_every N; readout only)


def _wm(tag):
    if WM['on']: WM['cur'].append((tag, torch.cuda.memory_allocated()))


def wm_mark(tag):
    """kra190: a wake memory mark outside the loss terms (e.g. after the optimiser step)"""
    _wm(tag)


def _wm_fold():
    if not WM['on']: return
    prev = None
    for tag, a in WM['cur']:
        d = a - prev if prev is not None else 0; prev = a
        e = WM['acc'].setdefault(tag, [0, 0, 0]); e[0] = max(e[0], a); e[1] += d; e[2] += 1
    WM['n'] += 1; WM['on'] = False; WM['cur'] = []


def _cdg_line():
    """the conduit's CUDA graphs (their memory pool grows with every recorded graph set until less than cd_graph_free_gb is free)"""
    try:
        from platypus.conduit import _CDG
        nst = sum(len(G.get('st') or {}) for G in _CDG['g'].values()); ng = sum(len(G.get('t') or {}) for G in _CDG['g'].values())
        return (f" | conduit CUDA graphs: {len(_CDG['g'])} sets, {ng} graphs kept ({_CDG['n_cap']} recorded in the run), {nst} static state sets, "
                f"{_CDG['n_rep']} replays" + (f", OFF ({_CDG['off']})" if _CDG['off'] else '') + (f", {_CDG.get('n_skip', 0)} sets skipped (memory short)" if _CDG.get('n_skip') else ''))
    except Exception as e:
        return f" | conduit CUDA graphs: n/a ({type(e).__name__})"


def wm_report(label):
    """kra190: per wake mark, the GPU memory allocated there (max over sampled steps) and the mean change since the previous mark
    (a loss term's change = the activations its graph holds until the backward)"""
    if not WM['n']: return
    g = 2 ** 30; pk = torch.cuda.max_memory_allocated() / g if torch.cuda.is_available() else 0.0
    print(f"  [WAKE MEMORY | {label}] (kra190, {WM['n']} sampled steps, GB; allocated at each mark: max | mean change since the previous mark) "
          + " | ".join(f"{t} {e[0] / g:.1f} ({e[1] / max(e[2], 1) / g:+.2f})" for t, e in WM['acc'].items()) + f" || peak so far {pk:.1f}" + _cdg_line(), flush=True)
    WM['acc'] = {}; WM['n'] = 0


IA = {'on': False, 'parts': [], 'g': {}, 'gm': None, 'cos': collections.defaultdict(list), 'nrm': collections.defaultdict(list), 'n': 0, 'P': None}


def ia_begin(cfg, step):
    k = int(getattr(cfg, 'audit_interf', 0)); IA['on'] = bool(k > 0 and step % k == k - 1); IA['parts'] = []; IA['g'] = {}; IA['gm'] = None
    _wm_fold(); w = int(getattr(cfg, 'wake_mem_every', 0) or 0)
    WM['on'] = bool(w > 0 and step % w == 0 and torch.cuda.is_available()); WM['cur'] = []; _wm('step start')


def iar(name, t):
    """record a loss term (returns it unchanged)"""
    if IA['on'] and torch.is_tensor(t) and t.requires_grad: IA['parts'].append((name, t))
    _wm(name)
    return t


def _params(model):
    if IA['P'] is None: IA['P'] = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    return IA['P']


def _flat(gs, P):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).float().reshape(-1) for g, p in zip(gs, P)])


def ia_pre_backward(model):
    _wm('before backward')
    if not IA['on'] or not IA['parts']: return
    try:
        P = _params(model); agg = collections.OrderedDict()
        for name, t in IA['parts']:
            gs = torch.autograd.grad(t, P, retain_graph=True, allow_unused=True)
            v = _flat(gs, P); agg[name] = agg[name] + v if name in agg else v
        IA['g'] = agg
    except Exception as e:
        IA['on'] = False; print(f"    [INTERFERENCE AUDIT] unavailable ({type(e).__name__}: {e})"[:200], flush=True)


def ia_add_late(model, name, t):
    """2 Jan kra210b: a loss term whose backward runs after the main one (the deferred span JEPA, mem_lean) joins the audit's parts"""
    if not IA['on'] or not torch.is_tensor(t) or not t.requires_grad: return
    try:
        P = _params(model); v = _flat(torch.autograd.grad(t, P, retain_graph=True, allow_unused=True), P)
        IA['g'][name] = IA['g'][name] + v if name in IA['g'] else v
    except Exception as e:
        IA['on'] = False; print(f"    [INTERFERENCE AUDIT] unavailable ({type(e).__name__}: {e})"[:200], flush=True)


def ia_after_main(model):
    _wm('after backward')
    if not IA['on'] or not IA['g']: return
    P = _params(model); IA['gm'] = _flat([p.grad for p in P], P)


def ia_after_distill(model):
    _wm('after distillation and copy steps')
    if not IA['on'] or not IA['g']: return
    P = _params(model); G = dict(IA['g'])
    if IA['gm'] is not None:
        gq = _flat([p.grad for p in P], P) - IA['gm']
        if float(gq.norm()) > 0: G['distillation step'] = gq
    names = list(G); tot = sum(float(G[n].norm()) for n in names) or 1.0
    for n in names: IA['nrm'][n].append(float(G[n].norm()) / tot)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = G[names[i]], G[names[j]]; d = float(a.norm() * b.norm())
            if d > 0: IA['cos'][(names[i], names[j])].append(float(a @ b) / d)
    IA['n'] += 1; IA['on'] = False; IA['g'] = {}; IA['gm'] = None; IA['parts'] = []


def ia_report(label):
    if not IA['n']: return
    nr = sorted(((sum(v) / len(v), k) for k, v in IA['nrm'].items()), reverse=True)
    cs = sorted(((sum(v) / len(v), sum(x < 0 for x in v) / len(v), k, len(v)) for k, v in IA['cos'].items()))
    print(f"  [INTERFERENCE AUDIT | {label}] {IA['n']} sampled steps | SHARE OF THE GRADIENT NORM: " + ", ".join(f"{k} {v:.2f}" for v, k in nr)
          + " || COSINE between terms over the shared weights (mean; share of steps in conflict, cos < 0): "
          + " | ".join(f"{a} x {b} {m:+.3f} ({c:.2f}, n {n})" for m, c, (a, b), n in cs), flush=True)
    IA['cos'].clear(); IA['nrm'].clear(); IA['n'] = 0
