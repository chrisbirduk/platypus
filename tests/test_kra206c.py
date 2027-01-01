"""kra206c: capability scorecard, links-read coverage, three-hop funnel and false-pass log (readouts only)"""
import platypus  # noqa: F401
from types import SimpleNamespace


def test_scorecard_prints_and_clears(capsys):
    from platypus.inference.capability import cap_set, cap_report, _CAP
    _CAP.clear()                                                             # other tests' readouts may have filled it
    cap_set('who', 0.2); cap_set('found_read', 0.5); cap_set('n_read', 10); cap_report('visit 3')
    out = capsys.readouterr().out
    assert "[CAPABILITY SCORECARD | visit 3]" in out and "who's who 0.20" in out and "read chains found 0.50 (10 with both links read)" in out and 'pronouns -' in out
    assert _CAP == {}


def test_links_read_coverage_and_three_hop_funnel(capsys, monkeypatch):
    from platypus.inference import audit as AU
    from platypus.inference.capability import _CAP
    it = [{'s': s.encode(), 'w': i} for i, s in enumerate(['Ab works with Bc.', 'Bc works with Cd.', 'Cd works with De.', 'Ef works with Fg.'])]
    idx = {b'Ab': [0], b'Bc': [0, 1], b'Cd': [1, 2], b'De': [2], b'Ef': [3], b'Fg': [3]}
    S = dict(it=it, idx=idx, facts=[dict(A='Ab', B='Bc'), dict(A='Bc', B='Cd'), dict(A='Cd', B='De')], pairs=set(),
             conc=[dict(A='Ab', B='Bc', C='Cd', src=(0, 1)), dict(A='Ab', C='De', src=(0, 1))])
    probes = [{'names': ['Ab', 'Bc', 'Cd', 'De']}, {'names': ['Ef', 'Fg', 'Gh']}]
    monkeypatch.setitem(AU._INF, 'probes', probes)
    monkeypatch.setitem(AU._INFM, 'gap_dbg', True)                            # the funnel section runs under the gap diagnostic (on in the GPU presets)
    cr = [(True, 0.9, None, True, 'Ab', 'Bc', 'Cd'), (False, 0.1, None, False, 'Ef', 'Fg', 'Gh')]
    AU._inf_abstain_sources(S, cr, 'visit 2'); out = capsys.readouterr().out
    assert '[inference CAPABILITY, CHAINS WITH THEIR LINKS READ | visit 2]' in out and 'two-hop: 1 probe chains with both links read - found 1' in out
    assert 'found end to end 1' in out and _CAP.get('n_three') == 1 and _CAP.get('three_found') == 1.0 and _CAP.get('found_read') == 1.0
    _CAP.clear()


def test_false_passes_are_logged_with_sources():
    from platypus.inference.consgate import cons_gate
    it, rel = [], {}
    def add(s, w):
        i = len(it); it.append(dict(s=s.encode(), k='real', d=0, w=w)); ws = s.rstrip('.').split(' ')
        rel.setdefault((ws[0].encode(), ' '.join(ws[1:-1]).encode()), {}).setdefault(ws[-1].encode(), []).append(i); return i
    a = [add('Xavo is a child of Yuli.', 1), add('Xavo is a child of Yuli.', 2)]; b = [add('Yuli is a child of Zeno.', 3), add('Yuli is a child of Zeno.', 4)]
    S = dict(it=it, rel=rel, idx={}, conc=[]); c = dict(A='Xavo', C='Zeno', src=(a[0], b[0]))
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2), S, [c], set(), 2)
    assert len(out) == 1 and "FALSE PASSES (kra206c) 1: Xavo -> Zeno via None (bridge document frequency None) from 'Xavo is a child of Yuli.' + 'Yuli is a child of Zeno.'" in msg
