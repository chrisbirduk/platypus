"""kra208: private units off for good after N resets (inf_grad_harm_pu_perm)"""
import platypus  # noqa: F401
import torch
from platypus.config import Config


def test_off_by_default():
    assert Config().inf_grad_harm_pu_perm == 0


def test_perm_set_masks_the_slot_rows_only():
    import platypus.private as P
    old = (P._PUOFF['d'], set(P._PUOFF.get('perm') or ())); orig = P._pu_term0
    try:
        P._pu_term0 = lambda b, hn, ns_=None: torch.ones(3, 2, 4)
        P._XDG['rows'] = [0, 1, 2]; P._PUOFF['d'] = None; P._PUOFF['perm'] = {1}
        r = P.pu_term(None, None)
        assert r[0].sum() == 8 and r[1].sum() == 0 and r[2].sum() == 8
        P._PUOFF['perm'] = set(); assert P.pu_term(None, None).sum() == 24
    finally:
        P._pu_term0 = orig; P._XDG['rows'] = None; P._PUOFF['d'], P._PUOFF['perm'] = old


def test_reset_rule_wires_the_permanent_switch():
    import inspect, platypus.inference.residual as Rm
    src = inspect.getsource(Rm)
    assert "inf_grad_harm_pu_perm" in src and "OFF FOR GOOD" in src


def test_config_defaults_coverage_off():
    c = Config(); assert c.inf_alias == 0 and c.inf_xsent_link == 0 and c.inf_alias_k == 2


def test_alias_merge_rule():
    from types import SimpleNamespace
    from platypus.inference.coverage import alias_pairs, alias_apply
    it = [dict(s=b'Rick Riordan met Annabeth and Grover.'), dict(s=b'Riordan thanked Annabeth and Grover.'),
          dict(s=b'Riordan wrote about Olympus.'), dict(s=b'Rick Riordan lives near Olympus.')]
    import platypus.inference.units as U
    old = U._INF_NAME
    class N:
        @staticmethod
        def findall(s): return [w for w in (b'Rick Riordan', b'Riordan', b'Annabeth', b'Grover', b'Olympus') if w in s and not (w == b'Riordan' and b'Rick Riordan' in s)]
    U._INF_NAME = N()
    try:
        S = dict(it=it, idx={b'Rick Riordan': [0, 3], b'Riordan': [1, 2], b'Annabeth': [0, 1], b'Grover': [0, 1], b'Olympus': [2, 3]})
        P = alias_pairs(S, SimpleNamespace(inf_alias_k=2))
        assert [(a, b) for a, b, _, _ in P] == [(b'Riordan', b'Rick Riordan')]
        msg = alias_apply(S, SimpleNamespace(inf_alias=2, inf_alias_k=2), 3)
        assert 'JOINED' in msg and S['idx'][b'Riordan'] == [0, 1, 2, 3] == S['idx'][b'Rick Riordan']
        S['idx'][b'Riordan Smith'] = [9]                                       # a second long form: ambiguous, never merged
        assert alias_pairs(S, SimpleNamespace(inf_alias_k=2)) == []
    finally:
        U._INF_NAME = old


def test_xsent_premise_needs_two_windows():
    from types import SimpleNamespace
    from platypus.inference.consgate import cons_gate
    it = [dict(s=b'Xavo is a child of Yuli.', k='real', d=0, w=1), dict(s=b'Xavo is a child of Yuli.', k='real', d=0, w=2),
          dict(s=b'Zeno wrote books. It follows Yuli.', k='real', d=0, w=3, x=1)]
    S = dict(it=it, rel={}, idx={b'Xavo': [0, 1], b'Zeno': [2]}, conc=[], df={})
    cfg = SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_xsent_link=2)
    out, _ = cons_gate(cfg, S, [dict(A='Xavo', B='Yuli', C='Zeno', src=(0, 2))], set(), 2)
    assert out == []                                                           # joined premise read in one window only: held
    out, _ = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_xsent_link=1), S, [dict(A='Xavo', B='Yuli', C='Zeno', src=(0, 2))], set(), 2)
    assert len(out) == 1


def test_beam_and_flatness_readouts_wired():
    import inspect, platypus.inference.mquake as MQ, platypus.inference.trunk_vc as TV
    assert Config().inf_mquake_beam == 0
    s = inspect.getsource(MQ.mq_trunk_readout); assert 'MQuAKE BEAM OF' in s and 'anywhere in the final beam' in s
    assert 'read flatness' in inspect.getsource(TV.ref_bind_report)


def test_beam_readout_runs_on_a_fake_model(monkeypatch, capsys):
    from types import SimpleNamespace
    import platypus.inference.mquake as MQ, platypus.inference.realchain as RC, platypus.inference.closed_form as CF
    case = dict(d=1, d2=2, T=[('Ann', 'r1', 'Paris'), ('Paris', 'r2', 'France')], N=[('Ann', 'r1', 'Rome'), ('Rome', 'r2', 'Italy')],
                tpl=['{} lives in', '{} is in'], tpn=['{} lives in', '{} is in'], ek={('Ann', 'r1')}, new={'italy'}, old={'france'}, q='Where does Ann live?', na='Italy')
    monkeypatch.setattr(MQ, 'mq_build', lambda cfg: {'cases': [case]})
    def fake_greedy(model, prompts, sl, n=60, lp=False):
        out = ['taly' if p.endswith(b'I') else ('ome' if p.endswith(b'R') else 'aris') for p in prompts]
        return (out, [-0.1] * len(out)) if lp else out
    monkeypatch.setattr(RC, '_greedy_batch', fake_greedy)
    monkeypatch.setattr(CF, '_ws_batch', lambda model, txts: (torch.zeros(len(txts), 40, dtype=torch.long), None))
    def fake_run(model, X, sl):
        lg = torch.zeros(X.shape[0], X.shape[1], 256); lg[..., ord('R')] = 3.0; lg[..., ord('I')] = 2.0; lg[..., ord('P')] = 1.0; return lg
    monkeypatch.setattr(CF, '_ws_run', fake_run)
    cfg = SimpleNamespace(inf_mquake=1, inf_mquake_eval=10, inf_mquake_beam=3)
    MQ.mq_trunk_readout(SimpleNamespace(), cfg, 3, lambda s: s, {1, 2})
    out = capsys.readouterr().out
    assert '[MQuAKE BEAM OF 3 | visit 4]' in out and 'edit read n 1' in out and 'anywhere in the final beam 1.00' in out, out[-600:]


def test_why_unread_alias_needs_the_partner():
    from platypus.inference.audit import _why_unread
    import platypus.inference.units as U
    it = [dict(s=b'Drazobri met Quikaan.', w=1), dict(s=b'Latvia is small.', w=5)]
    S = dict(it=it, idx={b'Drazobri': [0], b'Quikaan': [0], b'Latvia': [1]})
    old = U._INF_NAME
    class N:
        @staticmethod
        def findall(s): return [w for w in (b'Drazobri', b'Quikaan', b'Latvia') if w in s]
    U._INF_NAME = N()
    try:
        assert _why_unread(S, b'Drazo', b'Latvia')[0].startswith('a similar-looking name')      # the long form never meets the link's partner
        assert _why_unread(S, b'Drazo', b'Quikaan')[0] == 'the name read only under another form'   # it does: an alias of the link
    finally:
        U._INF_NAME = old


def test_bridge_mode3_refuses_common_bridges_even_with_support():
    from types import SimpleNamespace
    from platypus.inference.consgate import cons_gate
    import tests.test_kra207 as T7
    S, a, b = T7._store(5000)                                                  # common bridge, each premise stated twice
    c = dict(A='Xavo', B='Yuli', C='Zeno', src=(a[0], b[0]))
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_cons_gate_bridge=2, inf_df=40), S, [dict(c)], set(), 2)
    assert len(out) == 1                                                       # mode 2, k=1: 2 >= 2 per premise passes
    S, a, b = T7._store(5000)
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_cons_gate_bridge=3, inf_df=40), S, [dict(c)], set(), 2)
    assert out == [] and 'a common bridge is refused' in msg
    S, a, b = T7._store(3)                                                     # rare bridge: passes in mode 3
    out, _ = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1, inf_cons_gate_bridge=3, inf_df=40), S, [dict(c)], set(), 2)
    assert len(out) == 1


def test_drop_at_once_frees_held_conclusions():
    from types import SimpleNamespace
    from platypus.inference.consgate import cons_gate
    c = dict(A='Xavo', B='Yuli', C='Zeno', src=(0, 1))
    S = dict(it=[dict(s=b'Xavo is a child of Yuli.', k='real', d=0, w=1), dict(s=b'Yuli is a child of Zeno.', k='real', d=0, w=2)], rel={}, idx={}, conc=[], df={})
    cc = dict(c); out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2, inf_cons_gate_drop=1), S, [cc], {('Xavo', 'Zeno')}, 3)
    assert out == [] and cc.get('freed') and cc['evicted'] == 'held back, dropped at once' and 'DROPPED AT ONCE (kra208): 1' in msg
    cc = dict(c); cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2), S, [cc], set(), 3)
    assert not cc.get('freed')                                                 # off by default
    assert Config().inf_cons_gate_drop == 0


def test_shape_readout_marks_the_percy_case():
    from types import SimpleNamespace
    from platypus.inference.consgate import cons_gate
    it = [dict(s=b'It is well known that Percy Jackson was created by Simon Fuller.', k='real', d=0, w=1),
          dict(s=b'Percy Jackson was created by Rick Riordan.', k='real', d=0, w=2)]
    S = dict(it=it, rel={}, idx={}, conc=[], df={})
    c = dict(A='Fuller', B='Percy', C='Riordan', src=(0, 1))
    _, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1), S, [c], set(), 4)
    assert 'SHAPE (kra208 readout' in msg and 'bridge first in both 1' in msg and c['gshape'] == 'bridge first in both'
    it2 = [dict(s=b'Xavo is a child of Yuli.', k='real', d=0, w=1), dict(s=b'Yuli is a child of Zeno.', k='real', d=0, w=2)]
    c2 = dict(A='Xavo', B='Yuli', C='Zeno', src=(0, 1)); cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=1), dict(it=it2, rel={}, idx={}, conc=[], df={}), [c2], set(), 4)
    assert c2['gshape'] == 'chain'
