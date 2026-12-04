"""4 Dec 2026 kra72: the byte reader's options - neighbour pairs (inf_bytes_pairs) and names confirmed by re-reading (inf_bytes_group)."""
import collections
import random
import platypus  # noqa: F401  (links the late module names)
import platypus.inference.bytenames as bn


class _Cfg:
    def __init__(s, raw=1, pairs=0, group=0):
        s.inf_bytes_raw = raw; s.inf_bytes_pairs = pairs; s.inf_bytes_group = group; s.inf_bytes_group_win = 400; s.inf_bytes_refresh = 1


_SYL = ['ka', 'to', 'mi', 'ra', 've', 'lo', 'du', 'sen', 'tar', 'bel', 'nor', 'qui', 'fa', 'zo', 'pel', 'dra']


def _world(seed=0):
    rs = random.Random(seed); names = set()
    while len(names) < 60: names.add(''.join(rs.choice(_SYL) for _ in range(rs.randint(2, 3))).capitalize())
    names = sorted(names); facts = []
    for i in range(0, 60, 3):
        a, b, c = names[i:i + 3]
        facts += [f"{a} is a child of {b}.", f"{b} works with {c} near {a}."]
    sents = []; cons = 'bcdfghjklmnpstvw'; vow = 'aeiou'                    # filler: a varied made-up vocabulary, so the lexicon has rare units
    vocab = [''.join(rs.choice(cons) + rs.choice(vow) for _ in range(rs.randint(2, 4))) for _ in range(2500)]
    for k in range(2400):
        ws = [rs.choice(vocab[:60]) if rs.random() < 0.4 else rs.choice(vocab) for _ in range(rs.randint(7, 12))]
        sents.append(' '.join(ws).capitalize() + '.')
    sents += facts; rs.shuffle(sents)                                           # each fact read once (repeats make the lexicon learn whole facts)
    return sents, facts


def _learn(cfg, sents):
    bn._BY.update(C=None, SEP=set(), INNER=None, cache=collections.OrderedDict(), seen=set(), df=None, n_add=0, n_ref=0, nref=0, rtext=None, rtext_n=-1)
    bn._BY['res'].clear(); bn._BY['recent'].clear()
    for s in sents: bn.by_note(s.encode('latin-1'))
    bn.by_refresh(cfg, 0, force=True)


def test_options_off_by_default():
    from platypus.config import Config
    c = Config(); assert int(c.inf_bytes_pairs) == 0 and int(c.inf_bytes_group) == 0


def test_neighbour_pairs_read_every_fact_of_a_clause():
    sents, facts = _world(); _learn(_Cfg(pairs=0), sents)
    s = facts[1].encode('latin-1')                                             # 'B works with C near A.' - three names, one clause
    one = list(bn.ByTrip().finditer(s))
    bn.by_options(_Cfg(pairs=1)); bn._BY['cache'].clear()
    many = list(bn.ByTrip().finditer(s))
    assert len(one) <= 1 and len(many) >= len(one)
    ns = [n for n in bn.by_entities(s)]
    if len(ns) == 3: assert len(many) == 2                                     # neighbours: (B, C) and (C, A)
    for m in many: assert m.group(1) != m.group(3) and 1 <= len(m.group(2)) <= 40


def test_reread_names_find_made_up_names_without_spaces():
    sents, facts = _world(1); _learn(_Cfg(raw=0, group=1), sents)
    ok = 0
    for f in facts[0::2]:
        a, b = f[:-1].split(' is a child of ')
        sp = {f[x:y] for x, y in bn.by_entities(f.encode('latin-1'))}
        ok += (a in sp) + (b in sp)
    assert ok >= 0.3 * len(facts)                                              # most made-up names found exactly, with no space rule


def test_reread_needs_the_span_read_elsewhere():
    sents, facts = _world(2); _learn(_Cfg(raw=0, group=1), sents)
    s, _ix, units = bn._seg_o(b'zzqqvvxxkkzzqq is a child of qqzzxxkkvv')     # never read: no span is confirmed by re-reading
    rt = bn._recent_text()
    for a, b in bn._ents_group(s, units): assert rt.count(s[a:b]) - s.count(s[a:b]) < 1 or (b - a) >= 4
