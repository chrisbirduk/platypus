"""21 Dec kra163c DRIFT DUMP (diagnostic, env PLATYPUS_DRIFT_DUMP=<out.pt>, optional PLATYPUS_DRIFT_TEXTS=<a previous dump>).
Run on a resumed checkpoint, then exit: reads the same texts with the resumed trunk and saves the states, so two checkpoints
(the trunk that built the episodic memory at a sleep, and the trunk after the next waking phase) can be compared offline:
does a learned rotation map the drifted states back onto the memory's keys?
  - stored sentences (from the memory's span cache): the state at each name span in its sentence (the contextual key) ;
  - the reading pool's questions: the state at each name span in the question (the query) ;
  - each span re-read alone (the familiarity key), plus one-byte look-alikes and invented names (never read).
With PLATYPUS_DRIFT_TEXTS the texts and span offsets are taken from the earlier dump, so both trunks read identical bytes."""
import os, random, torch


def run(model, cfg):
    from platypus.inference.epimem import _EPI, _wspans, _passes, _mean_states
    out = os.environ['PLATYPUS_DRIFT_DUMP']; src = os.environ.get('PLATYPUS_DRIFT_TEXTS', '')
    cap = {}; hk = model.blocks[-1].register_forward_hook(lambda m_, i_, o_: cap.__setitem__('h', o_.detach()))
    try:
        if src:
            T = torch.load(src, weights_only=False); sents, sspans, qs, qspans, alone, look, never = (T[k] for k in ('sents', 'sspans', 'qs', 'qspans', 'alone', 'look', 'never'))
        else:
            rs = random.Random(7); win = int(getattr(cfg, 'inf_epi_win', 6))
            sp = _EPI.get('spans') or {}; cand = [b for b, s in sp.items() if s and len(b) > win + 2]; rs.shuffle(cand); sents = cand[:4000]
            sspans = []
            for i, b in enumerate(sents):
                for s in sorted(sp[b]):
                    x = b.find(s)
                    if x >= 0 and x + len(s) <= len(b) - 1: sspans.append((i, x, x + len(s), s))
            D = model.__dict__.get('_dtw') or {}; qs = list(dict.fromkeys(bytes(it[0]) for pl in (D.get('bysl') or {}).values() for it in pl))
            rs.shuffle(qs); qs = qs[:3000]; qspans = []
            for i, q in enumerate(qs):
                for x, t in _wspans(q, len(q), 'names', win):
                    if t + 1 <= len(q) - 1: qspans.append((i, x, t + 1, bytes(q[x:t + 1])))
            alone = sorted({s for _, _, _, s in sspans} | {s for _, _, _, s in qspans})
            known = set(alone); look = []
            for s in rs.sample(alone, min(800, len(alone))):
                for _ in range(4):
                    j = rs.randrange(len(s)); c = s[j]
                    if not (65 <= c <= 90 or 97 <= c <= 122): continue
                    v = s[:j] + bytes([rs.choice([x for x in range(97, 123) if x != (c | 32)]) - (32 if c < 97 else 0)]) + s[j + 1:]
                    if v not in known: look.append(v); break
            syl = ['zo', 'qui', 'fa', 'bel', 'tev', 'ra', 'mon', 'gal', 'vin', 'sen', 'pel', 'dra', 'cor', 'an', 'tar', 'ul', 'ex', 'yr']
            never = []
            while len(never) < 600:
                v = (''.join(rs.choice(syl) for _ in range(rs.randint(2, 4)))).capitalize().encode()
                if v not in known and v not in never: never.append(v)
        def at_spans(txts, spans):
            byi = {}
            for k, (i, x, t, s) in enumerate(spans): byi.setdefault(i, []).append((k, x, t))
            res = torch.zeros(len(spans), cfg.d_model)
            def fn(i, b, h, sp_):
                for k, x, t in byi.get(i, []):
                    t2 = min(t, h.shape[0])
                    if t2 > x: res[k] = h[x:t2].float().mean(0).cpu()
            _passes(model, txts, cap, fn, bs=64); return res
        with torch.no_grad():
            ctxS = at_spans(sents, sspans); ctxQ = at_spans(qs, qspans)
            pad = lambda L: [s if len(s) > 1 else s + b' ' for s in L]
            aloneS = _mean_states(model, pad(alone), cap); lookS = _mean_states(model, pad(look), cap); neverS = _mean_states(model, pad(never), cap)
        torch.save({'sents': sents, 'sspans': sspans, 'qs': qs, 'qspans': qspans, 'alone': alone, 'look': look, 'never': never,
                    'ctxS': ctxS.half(), 'ctxQ': ctxQ.half(), 'aloneS': aloneS.half(), 'lookS': lookS.half(), 'neverS': neverS.half(),
                    'visit': int(model.__dict__.get('_visit', -1))}, out)
        print(f"  [DRIFT DUMP] {len(sents)} sentences ({len(sspans)} spans), {len(qs)} questions ({len(qspans)} spans), {len(alone)} spans alone, "
              f"{len(look)} look-alikes, {len(never)} never-read -> {out}", flush=True)
    finally:
        hk.remove()
