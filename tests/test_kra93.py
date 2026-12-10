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


def test_mdl_null_excess(monkeypatch):
    """kra93 inf_mdl_null: a link whose partner is a frequent name gains nothing over a null of the same frequency; a specific link does"""
    import numpy as np
    import platypus.inference.mdlkeep as M
    import platypus.inference.premises as P
    monkeypatch.setattr(M, '_span_lp', lambda model, S_slot, spans: [np.array([np.nan] + [-8.0] * (len(s) - 1)) for s in spans])
    monkeypatch.setitem(P._PM, 'mdl_lam', None)
    RD = []
    for d in range(40): RD.append((d, 'Oslo', 'Norway', 'is in', 'in', 2, False, 'Oslo is in Norway'))
    for d in range(40, 80):
        RD.append((d, 'Bergen', 'Norway', 'is in', 'in', 2, False, 'Bergen is in Norway'))
        RD.append((d, 'Lyon', 'France', 'is in', 'in', 2, False, 'Lyon is in France'))
    W = {('Bergen', 'Norway'): dict(vis=0, ndv=40, truth=True)}
    cfg = types.SimpleNamespace(seed=0, inf_mdl_n=6000, inf_mdl_cost=0.0, inf_mdl_null=1)
    cost, lam, info = M.mdl_update(None, cfg, lambda i: 0, RD, list(W), W, 80, 1)
    w = W[('Bergen', 'Norway')]
    assert 'mdl_nul' in w and len(w['mdl_nul']) == 2 and 'Norway' not in w['mdl_nul'][:1]
    assert w['mdl'] > cost and w['mdl'] - w['mdl0'] > 0        # the true partner beats its frequency null
    n0 = w['mdl_nul']; M.mdl_update(None, cfg, lambda i: 0, RD, list(W), W, 80, 2)
    assert w['mdl_nul'] == n0                                   # the null is fixed once per link


def test_probe_rank_readout(monkeypatch, capsys):
    """kra95: the rank readout runs on a fake trunk that prefers the true answer's first byte"""
    import torch
    import platypus.inference.closed_form as CF
    def fb(model, txt):
        L = max(len(t) for t in txt); X = torch.zeros(len(txt), L, dtype=torch.long)
        for i, t in enumerate(txt): X[i, :len(t)] = torch.tensor(list(t))
        return X, None
    def fr(model, X, sl, grad_=False):
        lg = torch.zeros(X.shape[0], X.shape[1], 256); lg[:, :, ord('T')] = 5.0; return lg
    monkeypatch.setattr(CF, '_ws_batch', fb); monkeypatch.setattr(CF, '_ws_run', fr)
    mk = lambda i, ans: dict(key=('fact', f'N{i}', 'knows', ans), A=f'N{i}', r='knows', ans=ans, d=1)
    pool = [mk(i, ('Tom' if i < 5 else f'Xa{i}')) for i in range(30)]
    D._dw_probe_rank(None, lambda d: 0, pool[:5], pool[5:10], pool, 2)
    out = capsys.readouterr().out
    assert 'CONSOLIDATION, RANK | visit 3' in out and 'TAUGHT first 1.000' in out, out


def test_probe_recog_readout(monkeypatch, capsys):
    """kra97: a fake trunk that prefers 'T' everywhere (a name preference) and more after a real subject: RAW ranks every Tom first,
    PMI keeps the taught (subject-specific) preference; the readout prints both and a gate"""
    import torch
    import platypus.inference.closed_form as CF
    def fb(model, txt):
        L = max(len(t) for t in txt); X = torch.zeros(len(txt), L, dtype=torch.long)
        for i, t in enumerate(txt): X[i, :len(t)] = torch.tensor(list(t))
        return X, None
    def fr(model, X, sl, grad_=False):
        lg = torch.zeros(X.shape[0], X.shape[1], 256); lg[:, :, ord('T')] = 2.0
        subj = (X == ord('N')).any(1)                                               # rows with a real subject (N..) prefer 'T' more
        lg[subj, :, ord('T')] = 6.0; return lg
    monkeypatch.setattr(CF, '_ws_batch', fb); monkeypatch.setattr(CF, '_ws_run', fr)
    mk = lambda i, ans: dict(key=('fact', f'N{i}', 'knows', ans), A=f'N{i}', r='knows', ans=ans, d=1)
    pool = [mk(i, ('Tom' if i < 60 else f'Xa{i}')) for i in range(90)]
    D._dw_probe_recog(None, lambda d: 0, pool[:60], pool[60:80], pool, 2, k=5)
    out = capsys.readouterr().out
    assert 'CONSOLIDATION, RECOGNITION | visit 3' in out and 'RAW: first TAUGHT 1.000' in out and 'PMI' in out and 'GATE' in out, out


def _fake_trunk(monkeypatch):
    import torch
    import platypus.inference.closed_form as CF
    def fb(model, txt):
        L = max(len(t) for t in txt); X = torch.zeros(len(txt), L, dtype=torch.long)
        for i, t in enumerate(txt): X[i, :len(t)] = torch.tensor(list(t))
        return X, None
    def fr(model, X, sl, grad_=False):
        lg = torch.zeros(X.shape[0], X.shape[1] - 1, 256); lg[:, :, ord('T')] = 5.0; return lg
    monkeypatch.setattr(CF, '_ws_batch', fb); monkeypatch.setattr(CF, '_ws_run', fr)


def test_kra99_retrieval_practice_weights(monkeypatch, capsys):
    """kra99: facts ranked first but not written out (the fake trunk only knows the first byte 'T') get their rows drawn x rp"""
    import numpy as np
    from platypus.config import Config
    _fake_trunk(monkeypatch)
    mk = lambda i, ans: dict(key=('fact', f'N{i}', 'knows', ans), A=f'N{i}', r='knows', ans=ans, d=1)
    ents = [mk(i, ('Tom' if i < 10 else f'Xa{i}')) for i in range(40)]
    bysl = {0: [(f"N{i} knows ".encode(), (e['ans'] + '.').encode(), 0, repr(e['key']), None, None) for i, e in enumerate(ents)]}
    c = Config(); c.inf_distill_wake_rp = 3.0; c.seed = 0; w = {}
    D._dw_rp_weights(None, c, lambda d: 0, bysl, w, ents, 1)
    out = capsys.readouterr().out
    assert 'RETRIEVAL PRACTICE | visit 2' in out and 'recognised, not recalled' in out, out
    a = w[0]; assert abs(a.sum() - 1) < 1e-9 and np.allclose(a[:10] / a[10], 3.0), a


def test_kra99_found_candidates_readout(monkeypatch, capsys):
    """kra99: candidates found in stored sentences naming the subject; coverage and first are reported"""
    _fake_trunk(monkeypatch)
    mk = lambda i, ans: dict(key=('fact', f'Nam{i}', 'knows', ans), A=f'Nam{i}', r='knows', ans=ans, d=1)
    pool = [mk(i, ('Tom' if i < 60 else f'Xav{i}')) for i in range(90)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} met Tom and Xav{60 + i % 30} at the fair".encode()} for i in range(90)]}
    D._dw_probe_cands(None, S_, lambda d: 0, pool[:60], pool[60:80], pool, 2)
    out = capsys.readouterr().out
    assert 'RECOGNITION FROM FOUND CANDIDATES | visit 3' in out and 'TAUGHT coverage 1.000' in out, out
