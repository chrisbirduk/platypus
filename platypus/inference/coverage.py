"""1 Jan kra208 COVERAGE prototypes (both off by default; kra207's 'why links were never read' readout decides which goes first).

NAME MERGING (inf_alias): a stored name that is the start or the end of a longer stored name ('Riordan' / 'Rick Riordan') is the same
entity when the two forms share at least inf_alias_k partners (other names read in their sentences) and the short form belongs to ONE
long form only (ambiguous short forms, a first name shared by two people, are never merged). No alias list and no word boundaries: the
evidence is byte overlap plus shared partners. 1 = readout; 2 = the two forms' sentence lists are joined in the name index, so a chain
through either form reads both (the reasoning and the gate are unchanged).

LINKS ACROSS SENTENCES (inf_xsent_link, in sentences.inf_store_add): a sentence with one name whose subject is not that name ('It follows
Percy Jackson.') is stored joined to the sentence before it when that sentence names exactly ONE other entity (one candidate only). The
record is flagged 'x'; with inf_xsent_link 2 the conclusion gate counts such a premise only when it was read in at least two windows."""
import collections


def alias_pairs(S_, cfg, limit=200000):
    """-> [(short, long, shared partners, sentences the short form adds)] for merges that pass the evidence rule"""
    ix = S_.get('idx') or {}; it = S_.get('it') or []; k = int(getattr(cfg, 'inf_alias_k', 2))
    names = [n for n in ix if isinstance(n, bytes) and len(n) >= 4]
    nset = set(names); cand = collections.defaultdict(set)
    for m in names[:limit]:
        L = len(m)
        if L < 6: continue
        for j in range(4, L - 1):
            for sub in (m[:j], m[L - j:]):
                if sub in nset: cand[sub].add(m)
    def partners(n, cap=64):
        P = set()
        for i in list(ix.get(n, []))[:cap]:
            if 0 <= i < len(it):
                from platypus.inference.units import _INF_NAME
                P.update(x for x in _INF_NAME.findall(it[i]['s']) if x != n)
        return P
    out = []
    for sub, longs in cand.items():
        longs = {m for m in longs if m != sub}
        if len(longs) != 1: continue                                           # one candidate only
        m = next(iter(longs)); add = set(ix.get(sub, [])) - set(ix.get(m, []))
        if not add: continue
        sh = {p for p in (partners(sub) & partners(m)) if p not in (sub, m) and sub not in p and p not in m}
        if len(sh) >= k: out.append((sub, m, len(sh), len(add)))
    return out


def alias_apply(S_, cfg, vis=0):
    """run the merge rule; mode 2 joins the forms' sentence lists. -> readout text"""
    mode = int(getattr(cfg, 'inf_alias', 0) or 0)
    if not mode: return ''
    P = alias_pairs(S_, cfg); ix = S_.get('idx') or {}; al = S_.setdefault('alias', {}); nj = 0
    if mode >= 2:
        for sub, m, _, _ in P:
            u = sorted(set(ix.get(sub, [])) | set(ix.get(m, [])))
            nj += len(u) - len(ix.get(sub, [])) + len(u) - len(ix.get(m, [])); ix[sub] = list(u); ix[m] = list(u); al[sub] = m
    d = lambda b: b.decode('latin-1', 'replace')
    ex = ', '.join(f"{d(s)} ~ {d(m)} ({n} shared partners)" for s, m, n, _ in sorted(P, key=lambda z: -z[2])[:4])
    return (f"  [inference NAME MERGING | visit {vis + 1}] (kra208, inf_alias {mode}: {'JOINED in the index' if mode >= 2 else 'readout'}) merges passing the rule "
            f"(a name that starts or ends a longer one, one long form only, >= {int(getattr(cfg, 'inf_alias_k', 2))} shared partners): {len(P)}; sentences the short forms add "
            f"{sum(z[3] for z in P)}" + (f"; index entries joined {nj}" if mode >= 2 else '') + (f" || e.g. {ex}" if ex else ''))
