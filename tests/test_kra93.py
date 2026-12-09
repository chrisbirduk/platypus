"""kra93: the bigger consolidation ledger (inf_fm_consol_pool) on a synthetic store; the trunk replaced by a lookup"""
import contextlib, types
import platypus.inference.distill as D


class _M:
    pass


def _setup(monkeypatch, pool):
    monkeypatch.setattr(D, '_dwg_prefetch', lambda *a, **k: contextlib.nullcontext())
    m = _M()
    facts = [(f"Nam{i}", "works with", f"Obj{i}", 1) for i in range(40)]
    sents = [f"Nam{i} works with Obj{i}." for i in range(30)] + [f"Nam{i} works with Wrong{i}." for i in range(30, 35)]   # 30 right, 5 wrong, 5 unread
    S_ = {'it': [{'s': s.encode()} for s in sents]}
    m._fm_cand = facts
    cfg = types.SimpleNamespace(seed=0, inf_fm_consol_n=1000, inf_fm_consol_pool=pool, inf_fm_teach_read=1, inf_fm_evid_para=0, inf_fm_ledger_gate=0,
                                inf_fm_ledger_conf=0.0, inf_fm_evict_sim=0)
    know = {f"Nam{i}": f"Obj{i}" for i in range(0, 40, 2)}          # the trunk knows the even ones
    ask = lambda A, r, d: (know.get(A, 'nobody'), 0.9)
    return m, cfg, S_, ask


def test_pool_off_keeps_old_ledger(monkeypatch, capsys):
    m, cfg, S_, ask = _setup(monkeypatch, 0)
    D._fm_consol_report(m, cfg, S_, {}, [], None, 0, ask)
    assert len(m._fm_cons) == 0 and 'bigger pool' not in capsys.readouterr().out


def test_pool_enters_only_right_read_facts_and_reports(monkeypatch, capsys):
    m, cfg, S_, ask = _setup(monkeypatch, 100)
    D._fm_consol_report(m, cfg, S_, {}, [], None, 0, ask)
    assert set(m._fm_cons) == {(f"Nam{i}", "works with", f"Obj{i}", 1) for i in range(30)}   # right sentence only; wrong and unread stay out
    capsys.readouterr()
    D._fm_consol_report(m, cfg, S_, {}, [], None, 1, ask)
    out = capsys.readouterr().out
    assert 'asked again from EARLIER visits (30)' in out and 'TRUNK ALONE right 0.50' in out
    assert 'standard error' in out and 'the bigger pool (' in out


def test_pool_cap(monkeypatch):
    m, cfg, S_, ask = _setup(monkeypatch, 7)
    D._fm_consol_report(m, cfg, S_, {}, [], None, 0, ask)
    assert len(m._fm_cons) == 7
