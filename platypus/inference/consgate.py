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


def _docs(S_, i, cache):
    """30 Dec kra203 DOCUMENT EVIDENCE: the number of DISTINCT WINDOWS (independent stretches of text read; each stored sentence keeps the
    window it came from) among the live read sentences stating premise i's (subject, relation, object). Local DocRED test: links whose pair
    is named in another document were gold 0.28 against 0.12; chains with both links so confirmed 0.25 against 0.03."""
    if ('w', i) in cache: return cache[('w', i)]
    it = S_['it']
    if not (0 <= i < len(it)): cache[('w', i)] = 0; return 0
    s = it[i]['s']; m = _INF_TRIP.search(s); R = S_.get('rel') or {}
    live = lambda j: 0 <= j < len(it) and it[j].get('k') != 'inf' and not it[j].get('sup') and not it[j].get('unc') and not it[j].get('gone')
    if m is not None and (m.group(1), m.group(2)) in R: ids = (R[(m.group(1), m.group(2))] or {}).get(m.group(3)) or []
    else:
        nm = s.split(b' ')[0]; ids = [j for j in ((S_.get('idx') or {}).get(nm.decode('latin-1', 'replace'), []) or (S_.get('idx') or {}).get(nm, [])) if 0 <= j < len(it) and it[j]['s'] == s]
    n = len({it[j].get('w', ('i', j)) for j in set(ids) if live(j)}); cache[('w', i)] = n; return n


def _premise(S_, i, cache):
    """30 Dec kra202: (support, contested, status) of premise sentence i. status: live | uncertain | superseded | evicted | own note |
    missing. contested: another object of the same (subject, relation) has live read support and the relation was learned single-valued
    (the grounding audit's S_['_func']; any live competitor when it has not run)."""
    if ('p', i) in cache: return cache[('p', i)]
    it = S_['it']
    if not (0 <= i < len(it)): cache[('p', i)] = (0, False, 'missing'); return cache[('p', i)]
    x = it[i]; st = ('evicted' if x.get('gone') else 'superseded' if x.get('sup') else 'uncertain' if x.get('unc') else 'own note' if x.get('k') == 'inf' else 'live')
    sup = _support(S_, i, cache); m = _INF_TRIP.search(x['s']); R = S_.get('rel') or {}; con = False
    if m is not None and (m.group(1), m.group(2)) in R:
        live = lambda j: 0 <= j < len(it) and it[j].get('k') != 'inf' and not it[j].get('sup') and not it[j].get('unc') and not it[j].get('gone')
        F_ = S_.get('_func'); single = (F_ or {}).get(m.group(2), True) if F_ is not None else True
        con = single and any(o != m.group(3) and any(live(j) for j in set(ids)) for o, ids in (R[(m.group(1), m.group(2))] or {}).items())
    cache[('p', i)] = (sup, con, st); return cache[('p', i)]


def _tsup(S_, i, cache, cmap, depth=3, seen=None):
    """30 Dec kra203 TRANSITIVE SUPPORT: the read support of premise i, where an own note (a conclusion the model wrote back into the store)
    counts only through what grounds it: the weakest of ITS conclusion's premises, followed down at most `depth` notes (no cycles). A note
    is never evidence by itself; every count traces back to sentences that were read."""
    if ('t', i) in cache: return cache[('t', i)]
    sup, con, st = _premise(S_, i, cache)
    if st != 'own note': return sup
    seen = set(seen or ()) | {i}; best = 0
    if depth > 0:
        for c in cmap.get(S_['it'][i]['s'], ()):
            src = [int(j) for j in (c.get('src') or ()) if int(j) not in seen]
            if src: best = max(best, min(_tsup(S_, j, cache, cmap, depth - 1, seen) for j in src))
    cache[('t', i)] = best; return best


def cons_gate(cfg, S_, pool, truth=None, visit=None):
    """-> (pool to replay, readout text). A conclusion passes when every premise in its src has support >= k."""
    k = int(getattr(cfg, 'inf_cons_gate_k', 2)); mode = int(getattr(cfg, 'inf_cons_gate', 0)); cache = {}
    rule = str(getattr(cfg, 'inf_cons_gate_rule', 'count') or 'count')     # 30 Dec kra202: 'uncontested' - one live statement passes when no competing object
    ok, no, held_c, held_u, why = [], [], [], [], {}                     #   of a single-valued relation is read (kra201: held back true 0.06 -> 0.32 by visit 6,
    trn = int(getattr(cfg, 'inf_cons_gate_transitive', 0)); held_t = []; resc = []   # kra203: own notes count through what grounds them
    cmap = {}
    for c0 in (S_.get('conc') or []):
        if not c0.get('freed'): cmap.setdefault(f"So {c0['A']} is connected to {c0['C']}.".encode('latin-1', 'replace'), []).append(c0)
    bmode = int(getattr(cfg, 'inf_cons_gate_bridge', 0) or 0); bx = float(getattr(cfg, 'inf_cons_gate_bridge_x', 4.0)); dfl = int(getattr(cfg, 'inf_df', 40))
    df9 = S_.get('df') or {}; held_b = []; cmode = int(getattr(cfg, 'inf_cons_gate_contra', 0) or 0); cxl = []; xmode = int(getattr(cfg, 'inf_xsent_link', 0) or 0)
    def bdf(c):                                                         # 1 Jan kra207 BRIDGE SPECIFICITY: the bridge's rarest token's document frequency
        b_ = str(c.get('B') or '').strip()                              #   (a bridge holding any rare token - a name - is specific)
        if not b_: return None
        return min(int(df9.get(t_.encode('latin-1', 'replace'), 0)) for t_ in b_.split())
    for c in pool:                                                      #   mostly premises stated once)
        src = c.get('src') or ()
        c['gbdf'] = bdf(c)
        P = [_premise(S_, int(i), cache) for i in src] if src else []
        if xmode >= 2 and P:                                            # kra208: a premise joined across sentences counts only when read in >= 2 windows
            P = [((0,) + tuple(p_[1:])) if (0 <= int(i) < len(S_.get('it', [])) and S_['it'][int(i)].get('x') and _docs(S_, int(i), cache) < 2) else p_ for p_, i in zip(P, src)]
        sup = [p[0] for p in P]; c['gsup'] = min(sup) if sup else 0
        cx = False                                                      # kra207 CONTRADICTION: two premises give one (subject, relation) of a single-valued
        if cmode and len(src) >= 2:                                     #   relation two different objects - a conflict, not a chain
            tp = [_INF_TRIP.search(S_['it'][int(i)]['s']) for i in src if 0 <= int(i) < len(S_.get('it', []))]; tp = [(m_.group(1), m_.group(2), m_.group(3)) for m_ in tp if m_ is not None]   # (the byte reader's match has group(), not groups())
            F9 = S_.get('_func')
            cx = any(a_[0] == b_[0] and a_[1] == b_[1] and a_[2] != b_[2] and ((F9 or {}).get(a_[1], True) if F9 is not None else True)
                     for j_, a_ in enumerate(tp) for b_ in tp[j_ + 1:])
        c['gcx'] = cx
        if cx: cxl.append(c)
        kb = k * (2 if (bmode and c['gbdf'] is not None and c['gbdf'] > bx * dfl) else 1)   # a COMMON bridge (every token seen in > x * inf_df windows)
        com9 = kb > k                                                   # 1 Jan kra208 mode 3: a common bridge is REFUSED (kra207 s5 visit 3: 'official language'
        if bmode >= 3 and com9: held_b.append(c)                        #   premises are stated many times and cleared the doubled count; the 'bridge' is a
        elif bmode >= 2 and com9 and not (bool(P) and min(sup) >= kb): held_b.append(c)    #   relation phrase, not an entity) / mode 2: twice the support
        pc = bool(P) and min(sup) >= (kb if bmode >= 2 else k) and not (cmode >= 2 and cx) and not (bmode >= 3 and com9)   # the count rule (kra207: never through a contradiction)
        pu = bool(P) and all(p[0] >= k or (p[0] >= 1 and not p[1] and p[2] == 'live') for p in P)   # the uncontested rule
        pt = bool(src) and min(_tsup(S_, int(i), cache, cmap) for i in src) >= k   # the count rule with transitive support
        if trn and pt and not pc: resc.append(c)
        (held_c if not pc else []).append(c); (held_u if not pu else []).append(c); (held_t if not pt else []).append(c)
        if not ((pu if rule == 'uncontested' else pc) or (trn and pt)):
            no.append(c); w = ('no premise record' if not P else min(((('support 1, contested' if p[1] else 'support 1, uncontested') if p[0] == 1 else
                                ('premise ' + p[2] if p[2] != 'live' else 'support 0')) for p in P if p[0] < k), default='other'))
            why.setdefault(w, []).append(c)
        else: ok.append(c)
    dok, dno = [], []
    for c in pool:
        src = [int(i) for i in (c.get('src') or ())]
        (dok if (src and min(_docs(S_, i, cache) for i in src) >= 2) else dno).append(c)
    for c in pool:                                                      # kra207: sleep use - a stored sentence used as a premise this sleep
        for i in (c.get('src') or ()):
            if int(i) < len(S_.get('it', [])): S_['it'][int(i)]['lu'] = int(visit) if visit is not None else 0
    tr = (lambda c: (c['A'], c['C']) in truth) if truth is not None else None
    sh = lambda L: (f"{sum(map(tr, L)) / len(L):.2f}" if (tr and L) else 'n/a')
    msg = (f"  [inference CONCLUSION REPLAY GATE] (kra200/202, inf_cons_gate {mode}: {'FILTERS' if mode == 1 else 'REPORT ONLY'}, rule {rule}) premises stated by >= {k} "
           f"live read sentences{' or once, uncontested' if rule == 'uncontested' else ''}: PASS {len(ok)} (probe-true {sh(ok)}) | HELD BACK {len(no)} (probe-true {sh(no)}; no premise record "
           f"{sum(1 for c in no if not c.get('src'))}, weakest premise support 1: {sum(1 for c in no if c.get('gsup') == 1)}, 0: {sum(1 for c in no if c.get('src') and c.get('gsup') == 0)})"
           f" || WHY HELD (probe-true): " + (' | '.join(f"{w} {len(L)} ({sh(L)})" for w, L in sorted(why.items(), key=lambda z: -len(z[1]))) or 'none')
           + f" || BOTH RULES: count rule would hold back {len(held_c)} ({sh(held_c)}), uncontested rule {len(held_u)} ({sh(held_u)})"
           + f" || TRANSITIVE (kra203, {'ON' if trn else 'readout'}): count rule with own notes counted through their grounds would hold back {len(held_t)} ({sh(held_t)})"
           + (f"; RESCUED by it {len(resc)} (probe-true {sh(resc)})" if trn else "")
           + f" || DOCUMENTS (kra203 readout): both premises read in >= 2 distinct windows {len(dok)} (probe-true {sh(dok)}), otherwise {len(dno)} (probe-true {sh(dno)})")
    try:                                                                # 1 Jan kra208 SHAPE readout (no parsing): where the bridge sits in each premise.
        shp = {}                                                        #   A real chain A-B-C has B after A in one premise and before C in the other; the
        for c in pool:                                                  #   Percy Jackson false pass (two creators) has the bridge FIRST in both premises -
            src = [int(i) for i in (c.get('src') or ())]                #   the contradiction check missed it (kra207 s5 visit 4: 'It is well known that
            if len(src) < 2 or not all(0 <= i < len(S_.get('it', [])) for i in src[:2]): continue   #   Percy Jackson ...' parses to another subject)
            sa, sc = S_['it'][src[0]]['s'], S_['it'][src[1]]['s']; Bb = str(c.get('B') or '').encode('latin-1', 'replace')
            Ab, Cb = str(c.get('A') or '').encode('latin-1', 'replace'), str(c.get('C') or '').encode('latin-1', 'replace')
            if not (Bb and Ab and Cb) or sa.find(Bb) < 0 or sa.find(Ab) < 0 or sc.find(Bb) < 0 or sc.find(Cb) < 0: kk = 'unplaced'
            else:
                fa, fc = sa.find(Bb) < sa.find(Ab), sc.find(Bb) < sc.find(Cb)
                kk = 'chain' if fa != fc else ('bridge first in both' if fa else 'bridge last in both')
            shp.setdefault(kk, []).append(c); c['gshape'] = kk
        if shp:
            msg += " || SHAPE (kra208 readout; passed+held, probe-true): " + ' | '.join(f"{k9} {len(v9)} ({sh(v9)})" for k9, v9 in sorted(shp.items()))
            fpk = [c.get('gshape') for c in ok if tr and not tr(c)]
            if fpk: msg += " ; false passes by shape: " + ', '.join(f"{k9} {fpk.count(k9)}" for k9 in sorted(set(fpk)))
    except Exception as e9: msg += f" || SHAPE readout skipped ({type(e9).__name__})"
    if cmode:
        msg += (f" || CONTRADICTION (kra207, {'DECIDES: held' if cmode >= 2 else 'readout'}): premises giving one (subject, relation) two objects "
                f"{len(cxl)} (probe-true {sh(cxl)})")
    if bmode:                                                           # kra207 BRIDGE readout: passed / held by bridge rarity, with the probe-true share
        def bk(c):
            v_ = c.get('gbdf')
            return 'no bridge' if v_ is None else ('rare' if v_ <= dfl else ('mid' if v_ <= bx * dfl else 'common'))
        seg9 = []
        for nm9, L9 in (('PASS', ok), ('HELD', no)):
            by9 = {}
            for c in L9: by9.setdefault(bk(c), []).append(c)
            seg9.append(f"{nm9} " + (', '.join(f"{kk} {len(v)} ({sh(v)})" for kk, v in sorted(by9.items())) or 'none'))
        msg += (f" || BRIDGE (kra207/208, {'DECIDES: a common bridge is refused' if bmode >= 3 else ('DECIDES: a common bridge needs ' + str(2 * k) + ' per premise' if bmode >= 2 else 'readout')}; rare <= {dfl} windows, common > {bx * dfl:g}): "
                + ' | '.join(seg9) + (f" | held by the bridge rule {len(held_b)} ({sh(held_b)})" if bmode >= 2 else ''))
    try:                                                                # 31 Dec kra205 TIME READOUT: how long held conclusions wait, and whether waiting pays
        v_ = int(visit) if visit is not None else int(S_.get('_visit_now', 0)); okid = {id(c) for c in ok}; conf, hold = [], []
        ttl = int(getattr(cfg, 'inf_cons_gate_ttl', 0) or 0); drop = []; dnow = int(getattr(cfg, 'inf_cons_gate_drop', 0) or 0); dropn = []         #   kra205b s5: 6-8 held per sleep, all false; the 2 confirmed after 1-2 visits were false too
        for c in pool:
            if id(c) in okid:
                if 'hf' in c: conf.append((v_ - int(c['hf']), tr(c) if tr else None)); c['hconf'] = v_; del c['hf']
            else:
                c.setdefault('hf', v_); hold.append((v_ - int(c['hf']), tr(c) if tr else None))
                if dnow and mode == 1 and not c.get('freed'):                   # 1 Jan kra208 DROP AT ONCE: a held conclusion is freed in the same sleep
                    c['freed'] = True; c['evicted'] = 'held back, dropped at once'; dropn.append(tr(c) if tr else None); continue   #   (kra205b + kra206: all 3 confirmed after waiting were false)
                if ttl > 0 and mode == 1 and v_ - int(c['hf']) >= ttl and not c.get('freed'):   # 31 Dec kra206 TIME TO LIVE: an unconfirmed conclusion is dropped
                    c['freed'] = True; c['evicted'] = f'unconfirmed after {ttl} visit(s)'; drop.append(tr(c) if tr else None)
        H = S_.setdefault('cg_conf', []); H.extend(conf)
        if tr:                                                          # 1 Jan kra206c FALSE PASSES: what the gate let through that is false, with its sources
            fp9 = [c for c in ok if not tr(c)]
            try:
                from platypus.inference.capability import cap_set; cap_set('false_pass', len(fp9))
                cap_set('false_pass_common', sum(1 for c in fp9 if (c.get('gbdf') or 0) > float(getattr(cfg, 'inf_cons_gate_bridge_x', 4.0)) * int(getattr(cfg, 'inf_df', 40))))
            except Exception: pass
            if fp9:
                ex9 = []
                for c in fp9[:3]:
                    ss9 = [S_['it'][int(i)]['s'].decode('latin-1', 'replace')[:90] for i in (c.get('src') or ())[:2] if int(i) < len(S_['it'])]
                    ex9.append(f"{c['A']} -> {c['C']} via {c.get('B')!r} (bridge document frequency {c.get('gbdf')}) from " + ' + '.join(repr(x) for x in ss9))
                msg += f" || FALSE PASSES (kra206c) {len(fp9)}: " + ' | '.join(ex9)
        def seg(L):
            if not L: return '0'
            by = {}
            for a, t in L: by.setdefault(min(a, 3), []).append(t)
            return ', '.join(f"age {a}{'+' if a == 3 else ''}: {len(v)}" + (f" ({sum(1 for t in v if t) / len(v):.2f})" if tr else '') for a, v in sorted(by.items()))
        msg += (f" || TIME (kra205 readout; age = visits since first held, probe-true share): held now {len(hold)} [{seg(hold)}] | confirmed this sleep after being held "
                f"{len(conf)} [{seg(conf)}] | all confirmations so far {len(H)} [{seg(H)}]"
                + (f" || TIME TO LIVE (kra206, {ttl} visit(s)): DROPPED this sleep {len(drop)}" + (f" (probe-true {sum(1 for t in drop if t) / len(drop):.2f})" if drop and tr else '') + f", in all {S_.setdefault('_ttl_n', [0])[0] + len(drop)}" if ttl > 0 else ''))
        if ttl > 0: S_['_ttl_n'][0] += len(drop)
        if dnow: msg += f" || DROPPED AT ONCE (kra208): {len(dropn)}" + (f" (probe-true {sum(1 for t in dropn if t) / len(dropn):.2f})" if (tr and dropn) else "")
        IT9 = S_.get('it') or []; nu9 = sum(1 for x in IT9 if 'lu' in x)
        msg += f" || SLEEP USE (kra207 readout): stored sentences ever used as a premise {nu9} of {len(IT9)} ({nu9 / max(1, len(IT9)):.1%}), this sleep {sum(1 for x in IT9 if x.get('lu') == v_)}"
    except Exception as e_: msg += f" || TIME readout skipped ({type(e_).__name__})"
    return (ok if mode == 1 else pool), msg
