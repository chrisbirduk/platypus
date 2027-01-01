"""kra207: bridge specificity (inf_cons_gate_bridge), official-style MQuAKE readout, sleep use of stored sentences"""
import platypus  # noqa: F401
from types import SimpleNamespace
from platypus.config import Config


def _store(bridge_df):
    it, rel = [], {}
    def add(s, w):
        i = len(it); it.append(dict(s=s.encode(), k='real', d=0, w=w)); ws = s.rstrip('.').split(' ')
        rel.setdefault((ws[0].encode(), ' '.join(ws[1:-1]).encode()), {}).setdefault(ws[-1].encode(), []).append(i); return i
    a = [add('Xavo is a child of Yuli.', 1), add('Xavo is a child of Yuli.', 2)]; b = [add('Yuli is a child of Zeno.', 3), add('Yuli is a child of Zeno.', 4)]
    return dict(it=it, rel=rel, idx={}, conc=[], df={b'Yuli': bridge_df}), a, b


def test_off_by_default():
    c = Config(); assert c.inf_cons_gate_bridge == 0 and c.inf_cons_gate_bridge_x == 4.0


def test_common_bridge_needs_twice_the_support_rare_bridge_passes():
    from platypus.inference.consgate import cons_gate
    cfg = SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2, inf_cons_gate_bridge=2, inf_df=40)
    S, a, b = _store(5000); c = dict(A='Xavo', B='Yuli', C='Zeno', src=(a[0], b[0]))          # bridge seen in 5000 windows: common
    out, msg = cons_gate(cfg, S, [c], {('Xavo', 'Zeno')}, 2)
    assert out == [] and 'held by the bridge rule 1' in msg and 'HELD common 1' in msg
    S, a, b = _store(3); c = dict(A='Xavo', B='Yuli', C='Zeno', src=(a[0], b[0]))             # rare bridge: passes as before
    out, msg = cons_gate(cfg, S, [c], {('Xavo', 'Zeno')}, 2)
    assert len(out) == 1 and 'PASS rare 1' in msg and S['it'][a[0]].get('lu') == 2 and 'SLEEP USE' in msg


def test_readout_mode_does_not_change_decisions():
    from platypus.inference.consgate import cons_gate
    S, a, b = _store(5000); c = dict(A='Xavo', B='Yuli', C='Zeno', src=(a[0], b[0]))
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2, inf_cons_gate_bridge=1, inf_df=40), S, [c], set(), 2)
    assert len(out) == 1 and 'BRIDGE (kra207/208, readout' in msg and "via 'Yuli' (bridge document frequency 5000)" in msg


def test_official_style_mquake_readout_is_wired():
    import inspect, platypus.inference.mquake as MQ
    src = inspect.getsource(MQ.mq_trunk_readout)
    assert "[MQuAKE OFFICIAL-STYLE" in src and "c['q'] + ' '" in src and "mq_off_new" in src


def _conflict_store():
    it = [dict(s=b'Percy Jackson was created by Simon Fuller.', k='real', d=0, w=1), dict(s=b'Percy Jackson was created by Simon Fuller.', k='real', d=0, w=2),
          dict(s=b'Percy Jackson was created by Rick Riordan.', k='real', d=0, w=3), dict(s=b'Percy Jackson was created by Rick Riordan.', k='real', d=0, w=4)]
    rel = {(b'Jackson', b'was created by'): {b'Simon': [0, 1], b'Rick': [2, 3]}}
    return dict(it=it, rel=rel, idx={}, conc=[], df={}, _func={b'was created by': True})


def test_contradiction_is_not_a_chain():
    from platypus.inference.consgate import cons_gate
    c = dict(A='Fuller', B='Jackson', C='Riordan', src=(0, 2))
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_cons_gate_contra=1), _conflict_store(), [dict(c)], set(), 4)
    assert len(out) == 1 and 'CONTRADICTION (kra207, readout)' in msg and 'two objects 1' in msg      # readout only: decisions unchanged
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_cons_gate_contra=2), _conflict_store(), [dict(c)], set(), 4)
    assert out == [] and 'DECIDES: held' in msg
    S = _conflict_store(); S['_func'] = {b'was created by': False}                                    # a relation with many objects: not a conflict
    out, _ = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_cons_gate_contra=2), S, [dict(c)], set(), 4)
    assert len(out) == 1


def test_why_unread_reasons():
    from platypus.inference.audit import _why_unread
    it = [dict(s=b'Rick Riordan wrote books.', w=1), dict(s=b'It follows Percy.', w=1), dict(s=b'Latvia is small.', w=5)]
    S = dict(it=it, idx={b'Riordan': [0], b'Percy': [1], b'Latvia': [2], b'Sorbonnex': [2]})
    assert _why_unread(S, b'Riordan', b'Percy')[0].startswith('both in one window')
    assert _why_unread(S, b'Riordan', b'Latvia')[0] == 'both read, never in one window'
    assert _why_unread(S, b'Zanzibar', b'Latvia')[0].startswith('a name never read')
    assert _why_unread(S, b'Sorbonne', b'Latvia')[0] in ('the name read only under another form', 'a similar-looking name read (probably a different entity)')


def test_contradiction_check_works_with_the_byte_reader_match(monkeypatch):
    """GPU kra207 s6: the byte reader's match object has group() but not groups(); the gate crashed and replay went ungated"""
    import platypus.inference.consgate as CG
    from platypus.inference.bytenames import _BMatch
    class T:
        @staticmethod
        def search(s):
            w = s.rstrip(b'.').split(b' ')
            return _BMatch([s, w[0] + b' ' + w[1], b' '.join(w[2:-2]), w[-2] + b' ' + w[-1]], [(0, len(s))] * 4)
    monkeypatch.setattr(CG, '_INF_TRIP', T())
    c = dict(A='Fuller', B='Jackson', C='Riordan', src=(0, 2))
    out, msg = CG.cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_cons_gate_contra=2), _conflict_store(), [dict(c)], set(), 4)
    assert 'CONTRADICTION' in msg
