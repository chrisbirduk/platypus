"""kra206: time to live for held conclusions (inf_cons_gate_ttl) and the harm rule on private trunk units (inf_grad_harm_pu)"""
import platypus  # noqa: F401
from types import SimpleNamespace
from platypus.config import Config


def _store():
    it, rel = [], {}
    def add(s, w):
        i = len(it); it.append(dict(s=s.encode(), k='real', d=0, w=w)); ws = s.rstrip('.').split(' ')
        rel.setdefault((ws[0].encode(), ' '.join(ws[1:-1]).encode()), {}).setdefault(ws[-1].encode(), []).append(i); return i
    a = [add('Xavo is a child of Yuli.', 1), add('Xavo is a child of Yuli.', 2)]; b = add('Yuli is a child of Zeno.', 3)
    return dict(it=it, rel=rel, idx={}, conc=[]), a, b


def test_off_by_default():
    c = Config(); assert c.inf_cons_gate_ttl == 0 and c.inf_grad_harm_pu == 0


def test_ttl_drops_an_unconfirmed_conclusion_after_n_visits_only():
    from platypus.inference.consgate import cons_gate
    S, a, b = _store(); c = dict(A='Xavo', C='Zeno', src=(a[0], b)); cfg = SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2, inf_cons_gate_ttl=1)
    out, msg = cons_gate(cfg, S, [c], {('Xavo', 'Zeno')}, 2)
    assert out == [] and not c.get('freed') and 'DROPPED this sleep 0' in msg          # held at visit 2 (age 0): kept for now
    out, msg = cons_gate(cfg, S, [c], {('Xavo', 'Zeno')}, 3)
    assert c.get('freed') and c['evicted'] == 'unconfirmed after 1 visit(s)' and 'DROPPED this sleep 1 (probe-true 1.00), in all 1' in msg
    S2, a2, b2 = _store(); c2 = dict(A='Xavo', C='Zeno', src=(a2[0], b2)); cfg0 = SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2)
    cons_gate(cfg0, S2, [c2], None, 2); cons_gate(cfg0, S2, [c2], None, 5); assert not c2.get('freed')   # ttl off: never dropped


def test_ttl_does_nothing_in_report_only_mode():
    from platypus.inference.consgate import cons_gate
    S, a, b = _store(); c = dict(A='Xavo', C='Zeno', src=(a[0], b)); cfg = SimpleNamespace(inf_cons_gate=2, inf_cons_gate_k=2, inf_cons_gate_ttl=1)
    cons_gate(cfg, S, [c], None, 2); cons_gate(cfg, S, [c], None, 4); assert not c.get('freed')


def test_harm_rule_checks_private_units():
    import inspect, platypus.inference.residual as R
    src = inspect.getsource(R.grad_harm)
    assert "inf_grad_harm_pu" in src and "_PUOFF['d'] = sl" in src and "b.pu_out[sl].zero_()" in src and "_PUOFF['d'] = p0_" in src
