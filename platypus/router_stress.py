"""ROUTER STRESS TEST (19 Dec kra156; PLATYPUS_ROUTER_STRESS=N with a checkpoint to resume: run N trials of each case on the resumed model
and exit - nothing is trained or saved). Until now every visit was a NEW domain, so 'make a new slot' was always right and the router's
5/5 says little. Cases, each decided exactly as at a visit start (infer_slot on infer_batches batches; the routing state is restored after
every trial, so the trials are independent):
  REVISIT    a domain already given a slot comes back (right = its own slot)
  NEW        a domain never seen arrives (right = a new slot)
  MIXED      the decision batches are half one seen domain, half another (no single right answer: which slot, or new)
  EARLY SWITCH  the first k decision batches come from one seen domain and the rest from another (does the decision follow the later text?)
Reported per case: right share, the choices and the margins (BPC gap to the slot's reference vs infer_delta, prototype distances)."""
import copy, io, contextlib, re, os
import numpy as np

_KEYS = ('_slots', '_slot_ref', '_slot_log', '_slot_proto', '_slot_truth', '_route_acc')


def _snap(model):
    return {k: copy.deepcopy(model.__dict__[k]) for k in _KEYS if k in model.__dict__}


def _restore(model, sv):
    for k in _KEYS: model.__dict__.pop(k, None)
    for k, v in sv.items(): model.__dict__[k] = copy.deepcopy(v)


def _decide(model, cfg, get, t_true, vi):
    from platypus.slots import infer_slot
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): s_, _ = infer_slot(model, cfg, get, t_true, vi)
    line = buf.getvalue().strip().splitlines()[-1] if buf.getvalue().strip() else ''
    kind = (model.__dict__.get('_slot_log') or [(None,) * 5])[-1][3]
    gap = (model.__dict__.get('_slot_log') or [(None,) * 5])[-1][4]
    return int(s_), str(kind), gap, line


def run(model, cfg, train_of, names, vi_next):
    n = max(1, int(os.environ.get('PLATYPUS_ROUTER_STRESS', '3') or 3))
    t2s = dict(model.__dict__.get('_t2s', {})); seen = sorted(t2s); unseen = [d for d in range(len(names)) if d not in t2s]
    S0 = list(model.__dict__.get('_slots', [])); nb = int(cfg.infer_batches)
    print(f"  [ROUTER STRESS] resumed model: {len(S0)} slots, seen domains {[names[d][:8] for d in seen]} -> slots {[t2s[d] for d in seen]}, "
          f"never seen {[names[d][:8] for d in unseen]} | {n} trials a case, {nb} decision batches, infer_delta {float(cfg.infer_delta):.2f}"
          f"{' (new-slot threshold ' + format(float(cfg.infer_delta_new), '.2f') + ')' if float(getattr(cfg, 'infer_delta_new', 0) or 0) > 0 else ''}", flush=True)
    sv = _snap(model); src = {d: train_of(d, 0) for d in range(len(names))}; out = {}
    def trial(case, get, t_true, ok_fn):
        r = []
        for _ in range(n):
            s_, kind, gap, line = _decide(model, cfg, get, t_true, vi_next); _restore(model, sv)
            r.append((s_, kind, gap, ok_fn(s_, kind), line))
        out.setdefault(case.split(':')[0], []).extend(x[3] for x in r if x[3] is not None)
        ch = {}
        for x in r: ch[x[0]] = ch.get(x[0], 0) + 1
        gaps = [x[2] for x in r if isinstance(x[2], (int, float))]
        leads = []                                                           # lead of the best slot over the next (bits), every trial
        for x in r:
            m_ = re.search(r'\| BPC (s[^|]*)', x[4])
            if m_:
                v_ = sorted(float(t.split(':')[1]) for t in m_.group(1).split())
                if len(v_) > 1: leads.append(v_[1] - v_[0])
        dist = re.search(r'distances ([^|]*)', r[-1][4]); bpc = re.search(r'\| BPC (s[^|]*)', r[-1][4])
        okv = [x[3] for x in r if x[3] is not None]
        print(f"  [ROUTER STRESS | {case}] " + (f"right {np.mean(okv):.2f} | " if okv else "") + "choices " +
              ', '.join(f"{('NEW' if k >= len(S0) else 'slot ' + str(k))} x{v}" for k, v in sorted(ch.items())) +
              f" | kinds {sorted(set(x[1] for x in r))} | gap to the chosen slot's reference {np.mean(gaps) if gaps else float('nan'):+.3f}"
              f" | best slot's lead over the next {np.mean(leads) if leads else float('nan'):.2f} bits (min {min(leads) if leads else float('nan'):.2f})"
              f" | last trial: distances {dist.group(1).strip() if dist else '-'} | BPC {bpc.group(1).strip() if bpc else '-'}", flush=True)
    for d in seen:
        trial(f"REVISIT: {names[d][:8]} (own slot {t2s[d]})", src[d], d, lambda s_, k, d=d: s_ == t2s[d])
    for d in unseen:
        trial(f"NEW: {names[d][:8]}", src[d], d, lambda s_, k: s_ >= len(S0))
    pairs = [(a, b) for i, a in enumerate(seen) for b in seen[i + 1:]][:4]
    for a, b in pairs:
        c = {'i': 0}
        def mix(a=a, b=b, c=c):
            c['i'] += 1; return src[a]() if c['i'] % 2 else src[b]()
        trial(f"MIXED: {names[a][:8]} + {names[b][:8]} (slots {t2s[a]}, {t2s[b]})", mix, a, lambda s_, k: None)
    for a, b in pairs[:2]:
        for k in range(1, nb):
            c = {'i': 0}
            def sw(a=a, b=b, c=c, k=k):
                c['i'] += 1; return src[a]() if (c['i'] - 1) % nb < k else src[b]()
            trial(f"EARLY SWITCH: {names[a][:8]} x{k} then {names[b][:8]} x{nb - k} (later text's slot {t2s[b]})", sw, b, lambda s_, kk, b=b: s_ == t2s[b])
    print(f"  [ROUTER STRESS | SUMMARY] " + ' | '.join(f"{k} right {np.mean(v):.2f} (n {len(v)})" for k, v in out.items() if v) +
          " || reminder: routing is decided once, at the visit start, from the first decision batches; a switch after them is never seen", flush=True)
