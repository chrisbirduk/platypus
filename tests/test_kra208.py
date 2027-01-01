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
