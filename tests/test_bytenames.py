"""kra66-B byte names: unit test on real sentences (DocRED distant set, if given) plus a synthetic family world.
Run: python3 tests/test_bytenames.py [distant.json.gz]"""
import sys, os, gzip, json, time, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from platypus.inference import bytenames as bn


class Cfg: inf_bytes_refresh = 1500; inf_bytes_common = 300; inf_bytes_iters = 6; inf_wordfree_spell = 4.0


def main():
    t0 = time.time(); rs = random.Random(0); sents = []
    if len(sys.argv) > 1:
        docs = json.load(gzip.open(sys.argv[1]))[:400]
        for d in docs:
            for s in d['sents']: sents.append(' '.join(s).encode('latin-1', 'replace'))
    syl = ['ka', 'to', 'mi', 'ra', 've', 'lo', 'du', 'sen', 'tar', 'bel', 'nor', 'qui']
    names = list({(rs.choice(syl) + rs.choice(syl) + rs.choice(syl)).capitalize() for _ in range(300)})
    fam = []
    for i in range(1500):
        a, b = rs.sample(names, 2); r = rs.choice(['is a child of', 'reports to', 'works with'])
        fam.append(f"{a} {r} {b}.".encode())
    for s in sents + fam: bn.by_note(s)
    bn.by_refresh(Cfg, 0, force=True)
    assert bn._BY['C'] is not None, 'no lexicon'
    ok = 0; n = 0
    for s in fam[-200:]:
        m = bn.ByTrip().search(s); n += 1
        a, r, c = s[:-1].split(b' ', 1)[0], None, s[:-1].rsplit(b' ', 1)[1]
        if m is not None and m.group(1) == a and m.group(3) == c: ok += 1
    print(f"synthetic facts read exactly (subject, object): {ok}/{n}")
    m = bn.ByTrip().search(fam[-1]); print('example:', fam[-1], '->', (m.group(1), m.group(2), m.group(3)) if m else None)
    for s in sents[:5] + sents[200:205]:
        print(s[:120], '->', bn.ByName().findall(s)[:6])
    print('isname', names[0], bn.by_isname(names[0].encode()), '| isname "the"', bn.by_isname(b'the'))
    print('relation ok', bool(bn.ByRel().match('is a child of')), 'relation with a full stop', bool(bn.ByRel().match('a. b')))
    assert ok >= 0.8 * n, 'synthetic facts not read'
    print(f"OK ({time.time() - t0:.0f}s)")


if __name__ == '__main__': main()
