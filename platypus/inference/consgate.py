"""29 Dec kra200 GATED FACT REPLAY (inf_cons_gate): the trunk's sleep replay takes in a conclusion only when BOTH its premises have
INDEPENDENT EVIDENCE in the store - each premise's (subject, relation, object) stated by at least inf_cons_gate_k live sentences that were
READ (not derived: the model's own notes never count as evidence; not superseded or uncertain after the grounding audit).

Local toy (structure_consol_test, two seeds; families with 15 pct of children given one unconfirmed false record): replaying inferred
facts from ALL records brought held-back composites in (0.85-0.93) but planted false memories (false grandparent preferred 0.45-0.47
against 0.32-0.35 with no replay); the same replay from CONFIRMED records only kept them (0.86-1.00) and removed the false ones (0.00-0.01).
Replaying relational structure alone brought nothing in (0.00). The neuroscience reading (CLS / Go-CLS): consolidate what is predictable.

inf_cons_gate 1 filters the replay pool; 2 only reports what the gate would do (the pool unchanged). The probe truth scores the readout only.
kra88 is unchanged: real-text inferences are never in this pool (they are kept as beliefs)."""
from platypus.inference.units import _INF_TRIP


def _support(S_, i, cache):
    """live READ sentences stating sentence i's (subject, relation, object); exact repeats if it holds no triple"""
    if i in cache: return cache[i]
    it = S_['it']
    if not (0 <= i < len(it)): cache[i] = 0; return 0
    s = it[i]['s']; m = _INF_TRIP.search(s); R = S_.get('rel') or {}
    live = lambda j: 0 <= j < len(it) and it[j].get('k') != 'inf' and not it[j].get('sup') and not it[j].get('unc') and not it[j].get('gone')
    if m is not None and (m.group(1), m.group(2)) in R:
        ids = (R[(m.group(1), m.group(2))] or {}).get(m.group(3)) or []; n = sum(1 for j in set(ids) if live(j))
    else:
        nm = s.split(b' ')[0]; ids = (S_.get('idx') or {}).get(nm.decode('latin-1', 'replace'), []) or (S_.get('idx') or {}).get(nm, [])
        n = sum(1 for j in set(ids) if live(j) and it[j]['s'] == s)
    cache[i] = n; return n


def cons_gate(cfg, S_, pool, truth=None):
    """-> (pool to replay, readout text). A conclusion passes when every premise in its src has support >= k."""
    k = int(getattr(cfg, 'inf_cons_gate_k', 2)); mode = int(getattr(cfg, 'inf_cons_gate', 0)); cache = {}
    ok, no = [], []
    for c in pool:
        src = c.get('src') or ()
        sup = [_support(S_, int(i), cache) for i in src] if src else []
        (ok if (sup and min(sup) >= k) else no).append(c); c['gsup'] = min(sup) if sup else 0
    tr = (lambda c: (c['A'], c['C']) in truth) if truth is not None else None
    sh = lambda L: (f"{sum(map(tr, L)) / len(L):.2f}" if (tr and L) else 'n/a')
    msg = (f"  [inference CONCLUSION REPLAY GATE] (kra200, inf_cons_gate {mode}: {'FILTERS' if mode == 1 else 'REPORT ONLY'}) both premises stated by >= {k} "
           f"live read sentences: PASS {len(ok)} (probe-true {sh(ok)}) | HELD BACK {len(no)} (probe-true {sh(no)}; no premise record "
           f"{sum(1 for c in no if not c.get('src'))}, weakest premise support 1: {sum(1 for c in no if c.get('gsup') == 1)}, 0: {sum(1 for c in no if c.get('src') and c.get('gsup') == 0)})")
    return (ok if mode == 1 else pool), msg
