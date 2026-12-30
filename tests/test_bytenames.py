"""kra66-B byte names: unit test on real sentences (DocRED distant set, if given) plus a synthetic family world.
Run: python3 tests/test_bytenames.py [distant.json.gz]"""
import sys, os, gzip, json, time, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from platypus.inference import bytenames as bn


class Cfg: inf_bytes_refresh = 1500; inf_bytes_common = 300; inf_bytes_iters = 6; inf_wordfree_spell = 4.0


def main(distant_path=None):
    t0 = time.time(); rs = random.Random(0); sents = []
    if distant_path:
        with gzip.open(distant_path) as fh:
            docs = json.load(fh)[:int(os.environ.get('BN_DOCS', 400))]
        for d in docs:
            for s in d['sents']: sents.append(' '.join(s).encode('latin-1', 'replace'))
    syl = ['ka','to','mi','ra','ve','lo','du','sen','tar','bel','nor','qui','fa','zo','pel','dra','mon','ris','tev','gal','hun','cor','vin','sal','bri','ed','an','ul','or','is']
    names = list({''.join(rs.choice(syl) for _ in range(rs.choice((2, 3)))).capitalize() for _ in range(int(os.environ.get('BN_NAMES', 150)))})
    fam = []
    for i in range(int(os.environ.get('BN_FAM', 400))):              # a SMALL share of what is read, as in a run (the rule world beside real text)
        a, b = rs.sample(names, 2); r = rs.choice(['is a child of', 'is a grandchild of', 'is supervised by', 'is overseen by'])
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


def test_bytenames_synthetic():
    import pytest
    p = os.environ.get('BN_DISTANT', '')
    if not p or not os.path.exists(p):
        pytest.skip('distant.json.gz not provided (set BN_DISTANT to run full byte-names corpus test)')
    main(distant_path=p)


if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else None)
