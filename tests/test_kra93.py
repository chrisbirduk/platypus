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


def test_kra100_latent_memory_own_store(monkeypatch, capsys):
    """kra100: the readout runs end to end on a toy store (fake trunk states = a hash of the bytes), over two visits"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)), i == 0) for i, (p, c) in enumerate(pcs)])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_lmem_steps = 30; c.seed = 0
    m = type('M', (), {})()
    LM.latmem_readout(m, c, S_, lambda d: 0, ents[:120], ents[200:260], ents, 1)
    LM.latmem_readout(m, c, S_, lambda d: 0, ents[:120], ents[200:260], ents, 2)
    out = capsys.readouterr().out
    for t in ('LATENT MEMORY, OWN STORE | visit 2', 'COMBINED BELIEF | visit 2', 'RESOURCES | visit 3', 'OWN STORE ACROSS VISITS | visit 3', 'FRESH names'):
        assert t in out, (t, out)
    assert 'unavailable' not in out and 'skipped' not in out, out


def test_kra101_retrieval_head(monkeypatch, capsys):
    """kra101: the head trains on taught facts and is reported against the raw trunk on probe and control facts"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):                                           # statements whose answer starts with T get a marked feature
        return torch.stack([torch.cat([torch.tensor([3.0 if b' T' in bytes(b) else 0.0]), torch.randn(15, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991))]) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(0.0, False) for _ in pcs])
    ents = [dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i}'), A=f'Nam{i}', r='knows', ans=f'Tob{i}', d=1) for i in range(150)] + \
           [dict(key=('fact', f'Mar{i}', 'knows', f'Xav{i}'), A=f'Mar{i}', r='knows', ans=f'Xav{i}', d=1) for i in range(150)]
    c = Config(); c.inf_rhead = 10; c.inf_rhead_steps = 150; c.seed = 0
    LM.rhead_readout(None, c, lambda d: 0, ents[:60], ents[100:140], ents, 1)
    out = capsys.readouterr().out
    assert 'RETRIEVAL HEAD | visit 2' in out and 'HEAD ' in out and 'RAW TRUNK' in out and 'skipped' not in out, out


def test_kra102_complete_then_verify(monkeypatch, capsys):
    """kra102: the trunk completes, the store verifies; groups, support AUCs and belief budgets are reported"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    for t in ('COMPLETE THEN VERIFY | visit 2', 'SUPPORT | visit 2', 'BELIEF | visit 2', 'source removed', 'FRESH names', 'RESOURCES | visit 2'):
        assert t in out, (t, out)
    assert 'unavailable' not in out and 'skipped' not in out, out

def test_kra103e_dump(monkeypatch, capsys, tmp_path):
    """kra103e: the readout's states and questions are saved for offline comparison"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_dump = str(tmp_path / 'cv')
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    for t in ('COMPLETE THEN VERIFY | visit 2', 'SUPPORT | visit 2', 'BELIEF | visit 2', 'source removed', 'FRESH names', 'RESOURCES | visit 2'):
        assert t in out, (t, out)
    assert 'unavailable' not in out and 'skipped' not in out, out
    d = torch.load(str(tmp_path / 'cv_v2.pt'), weights_only=False)
    assert d['Hs'].shape[0] == len(d['stm']) and len(d['rows']) > 40 and 'fresh' in {r['grp'] for r in d['rows']}, d.keys()

def test_kra103_two_candidate_counts(monkeypatch, capsys):
    """kra103: the same readout reported for top 3 and top 6 in one lookup pass, with a chosen question count"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_top2 = 6; c.inf_cverify_n = 100
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    for t in ('COMPLETE THEN VERIFY | visit 2', 'SUPPORT | visit 2', 'BELIEF | visit 2', 'source removed', 'FRESH names', 'RESOURCES | visit 2'):
        assert t in out, (t, out)
    assert 'unavailable' not in out and 'skipped' not in out, out
    for M in (3, 6):
        assert f'top {M} (readout) answering' in out and f'top {M} LEARNED CODE' in out and f"trunk's top {M} of 10" in out, (M, out)

def test_kra103_jepa_code(monkeypatch, capsys):
    """kra103: the memory code also trained as a JEPA (EMA target, predictor, no negatives) and reported beside the contrastive code"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_jepa = 1
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    for t in ('COMPLETE THEN VERIFY | visit 2', 'SUPPORT | visit 2', 'BELIEF | visit 2', 'source removed', 'FRESH names', 'RESOURCES | visit 2'):
        assert t in out, (t, out)
    assert 'unavailable' not in out and 'skipped' not in out, out
    assert 'COMPLETE THEN VERIFY, JEPA | visit 2' in out and 'effective rank of the keys' in out, out
    assert 'kra102 JEPA CODE top 3 (readout) answering' in out and 'kra102 JEPA CODE top 3 LEARNED CODE' in out and 'no negatives' in out, out
    assert out.count('RAW STATES') == 1, out


def test_kra103b_jepa_sigreg_sweep(monkeypatch, capsys):
    """kra103b: one JEPA arm per SIGReg weight, each labelled and reported, with a collapse flag on the keys' effective rank"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_jepa = 1; c.inf_cverify_jepa_sigs = '0.5,2'
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    for lam in ('0.5', '2'):
        assert f'kra103 JEPA CODE sig {lam}:' in out and f'kra102 JEPA CODE sig {lam} top 3 (readout) answering' in out, (lam, out)
    assert 'unavailable' not in out, out

def test_kra103c_jepa_alternative_regularisers(monkeypatch, capsys):
    """kra103c: JEPA arms with VICReg, SVReg and no regulariser instead of SIGReg, each labelled and reported"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_jepa = 1; c.inf_cverify_jepa_regs = 'vicreg:1,svreg:2,none'
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    for tg, nm in (('vicreg 1', 'VICReg variance + covariance 1'), ('svreg 2', 'SVReg variance floor 2'), ('none', 'no regulariser')):
        assert f'kra103 JEPA CODE {tg}:' in out and nm in out and f'kra102 JEPA CODE {tg} top 3 (readout) answering' in out, (tg, out)
    assert 'SIGReg' not in out, out
    assert 'unavailable' not in out, out

def test_kra103d_ijepa_loss(monkeypatch, capsys):
    """kra103d: I-JEPA loss (layer-normed target, smooth L1) with centred lookup, reported with the keys' mean cosine"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_jepa = 1; c.inf_cverify_jepa_regs = 'vicreg:1,svreg:2,none'; c.inf_cverify_jepa_loss = 'ln'
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    for tg, nm in (('vicreg 1', 'VICReg variance + covariance 1'), ('svreg 2', 'SVReg variance floor 2'), ('none', 'no regulariser')):
        assert f'kra103 JEPA CODE {tg}:' in out and nm in out and f'kra102 JEPA CODE {tg} top 3 (readout) answering' in out, (tg, out)
    assert 'SIGReg' not in out, out
    assert 'unavailable' not in out, out
    assert out.count('I-JEPA: layer-normed target') == 3 and 'mean cosine between stored keys' in out, out

def test_kra103f_whitened(monkeypatch, capsys):
    """kra103f: both codes trained on whitened states; raw-state support unchanged"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_jepa = 1; c.inf_cverify_jepa_regs = 'none,vicreg:1'; c.inf_cverify_jepa_loss = 'ln'; c.inf_cverify_jepa_ema = 0.99; c.inf_cverify_white = 1
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    assert 'on WHITENED states' in out and 'kra102 JEPA CODE none top 3 (readout) answering' in out and 'kra102 JEPA CODE vicreg 1 top 3 LEARNED CODE' in out, out
    assert out.count('RAW STATES') == 1 and 'unavailable' not in out, out

def test_kra104_open_and_traces(monkeypatch, capsys):
    """kra104: the check with the trunk's own candidates (kra104a) and compact evidence traces for evicted sources (kra104b)"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_jepa = 1; c.inf_cverify_white = 1; c.inf_cverify_trace = 1; c.inf_cverify_open = 4
    monkeypatch.setattr(LM, '_open_cands', lambda model, A, r, sl, m: ([f'Tob{int(A[3:]) % 50}'] if A.startswith('Nam') else []) + ['Tob1', 'Zzq'])
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    assert 'TRACES | visit 2] kra104b' in out and 'EVICTED + BYTE TRACE' in out and 'LATENT TRACE int8' in out, out
    assert 'OPEN | visit 2] kra104a' in out and 'answer among its own candidates' in out and 'unavailable' not in out, out


def test_kra105_two_step_verified(monkeypatch, capsys):
    """kra105: two-step chains from facts read, each step verified; groups and belief caps reported"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    mk2 = lambda j: dict(key=('fact', f'Tob{j}', 'owns', f'Pel{j % 30}'), A=f'Tob{j}', r='owns', ans=f'Pel{j % 30}', d=1)
    ents = [mk(i) for i in range(300)] + [mk2(j) for j in range(50)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Tob{j} owns Pel{j % 30} down by the river bank".encode(), 'd': 1} for j in range(50)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_white = 1; c.inf_cverify_chain = 60
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    assert 'TWO STEPS | visit 2] kra105' in out and 'BOTH PREMISES STORED' in out and "SECOND PREMISE'S SOURCE REMOVED" in out and 'FRESH SUBJECT' in out, out
    assert 'unavailable' not in out, out


def test_kra106_batching_unchanged(monkeypatch, capsys):
    """kra106: the batch size of the state and candidate-scoring helpers does not change the readout"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0) + 0.01 * (zlib.crc32(p + c) % 7), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    outs = []
    for bs in (7, 512):
        c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_white = 1; c.inf_ws_bs = bs
        LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
        outs.append([l.split('||', 1)[1] if '||' in l else l for l in capsys.readouterr().out.splitlines() if 'COMPLETE THEN VERIFY' in l])
    assert outs[0] == outs[1] and len(outs[0]) >= 3, outs

def test_kra107_trunk_picks(monkeypatch, capsys):
    """kra107: the trunk's first answer, memory vouches; reported with support, margin and combined belief"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_white = 1; c.inf_cverify_vouch = 1
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    assert 'TRUNK PICKS | visit 2] kra107' in out and "SUPPORT OF THE TRUNK'S ANSWER" in out and 'unavailable' not in out, out


def test_kra109_updates(monkeypatch, capsys):
    """kra109: facts that change - a newer rival sentence; trunk, support and recency rules reported"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_white = 1; c.inf_cverify_update = 60
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    assert 'UPDATES | visit 2] kra109' in out and 'RECENCY RULE' in out and 'unavailable' not in out, out
    assert 'UPDATES, MUTUAL MATCH | visit 2] kra112' in out and 'false conflict' in out.split('MUTUAL MATCH')[1], out
    ln = [l for l in out.split('\n') if 'UPDATES, SAME SUBJECT | visit 2] kra116' in l]
    assert ln and 'false conflict' in ln[0], out
    nu = float(ln[0].split('NOT UPDATED')[1].split('false conflict ')[1][:5]); assert nu <= 0.2, ln[0]   # unchanged facts: one sentence about them


def test_kra111_dump_bytes(monkeypatch, capsys, tmp_path):
    """kra103e: the readout's states and questions are saved for offline comparison"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_dump = str(tmp_path / 'cv'); c.inf_cverify_dump_bytes = 1
    monkeypatch.setattr(LM, '_ws_bytes_sl', lambda model, bs, sls: [(torch.zeros(max(1, len(b) - 1), 8).half(), torch.zeros(max(1, len(b) - 1))) for b in bs])
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    for t in ('COMPLETE THEN VERIFY | visit 2', 'SUPPORT | visit 2', 'BELIEF | visit 2', 'source removed', 'FRESH names', 'RESOURCES | visit 2'):
        assert t in out, (t, out)
    assert 'unavailable' not in out and 'skipped' not in out, out
    d = torch.load(str(tmp_path / 'cv_v2.pt'), weights_only=False)
    assert d['Hs'].shape[0] == len(d['stm']) and len(d['rows']) > 40 and 'fresh' in {r['grp'] for r in d['rows']}, d.keys()
    d2 = torch.load(str(tmp_path / 'cv_v2_bytes.pt'), weights_only=False)
    assert len(d2['mem_h']) == len(d2['mem']) and len(d2['stm_h']) == len(d2['stm_b']) > 0, d2.keys()
    assert len(d2['dmg_h']) == len(d2['dmg']) > 0 and len(d2['pp_h']) == len(d2['pn_h']) == len(d2['pk']), d2.keys()   # kra114



def _kra108_mem(monkeypatch, stored, vis):
    """a memory where every statement is a one-hot state: support 1.0 when stored, 0.0 otherwise (exact)"""
    import torch, platypus.inference.latmem as L
    ix = {}
    def st(model, items):
        out = torch.zeros(len(items), 512)
        for k, (b, s) in enumerate(items): out[k, ix.setdefault(bytes(b), len(ix))] = 1.0
        return out
    monkeypatch.setattr(L, '_states', st)
    m = _M(); I = lambda H: H
    m.__dict__['_cvmem'] = dict(E=I, WF=I, K=st(m, [(s.encode(), 0) for s in stored]), vis=vis)
    return m


def test_kra108_gate_keeps_supported_chains(monkeypatch, capsys):
    """a PROBABLY answer survives only when both premises of its chain are in memory; ON RECORD untouched; the cut comes from recorded chains"""
    import platypus.inference.kmem as K
    c1, g1 = 'is a child of', 'is a grandchild of'
    par = {f"L{i}": f"M{i // 2}" for i in range(40)}; par.update({f"M{i}": f"R{i // 2}" for i in range(20)})
    stored = [f"{a} {c1} {b}." for a, b in par.items() if a not in ('L30', 'L31')]       # L30/L31: never read
    m = _kra108_mem(monkeypatch, stored, 2)
    rules = {g1: (c1, c1)}; W = {'planted': [(0, '', 'grand', f"L{i}", par[par[f"L{i}"]]) for i in range(40)]}
    row = lambda A, br, pick, rec=None: dict(r3=g1, A=A, C=par[par[A]], rec=rec, pick=pick, ed=0.1, eb=0.1, br=br, rbr=(par[A] if rec else None))
    rd = [row(f"L{i}", par[f"L{i}"], par[par[f"L{i}"]], rec=par[par[f"L{i}"]]) for i in range(20)]
    wr = [row('L20', par['L20'], par[par['L20']]),                    # right chain in memory: kept
          row('L22', 'M9', 'R4'),                                    # wrong bridge (L22 is a child of M11): dropped
          row('L30', par['L30'], par[par['L30']]),                   # premise never read: dropped
          row('L24', par['L24'], 'R0')]                              # wrong second step: dropped
    GS = {'READ (planted composites)': (rd, [('R', x['rec']) for x in rd], [True] * 20),
          'WRITTEN, right': (wr, [('S', x['pick']) for x in wr], [True, False, True, False])}
    K._belief_gate(m, 2, W, rules, GS, lambda d: 0)
    out = capsys.readouterr().out
    assert 'cut 1.000: 5% of 20 recorded chains 1.000' in out, out
    ln = [l for l in out.split('\n') if 'WRITTEN, right n 4' in l][0]
    assert 'PROBABLY 1.00 (right 0.50) -> 0.25 (right 1.00)' in ln and 'NO ANSWER 0.75' in ln and 'right answers given 0.50 -> 0.25' in ln, ln
    ln = [l for l in out.split('\n') if 'READ (planted composites) n 20' in l][0]
    assert 'PROBABLY 0.00 -> 0.00' in ln and 'NO ANSWER 0.00' in ln and 'right answers given 1.00 -> 1.00' in ln, ln


def test_kra108_answer_path_wiring(monkeypatch, capsys):
    """the gate runs inside the system answer path when switched on, says so when there is no memory code, and is silent when off"""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_kra89 import _world
    import platypus.inference.kmem as K
    from platypus.config import Config
    m, W, ph, rules, OP, Z, NI, DI, DN, DP, tg, tuJ, REC = _world()
    c = Config(); c.inf_belief_answer = 1
    K._belief_answer(m, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ, REC)
    assert 'MEMORY GATE' not in capsys.readouterr().out
    c.inf_belief_gate = 1
    K._belief_answer(m, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ, REC, S_slot=lambda d: 0)
    out = capsys.readouterr().out
    assert 'MEMORY GATE | visit 3] no memory code this sleep' in out and 'unavailable' not in out, out
    par = W['parent']; m2 = _kra108_mem(monkeypatch, [f"{a} is a child of {b}." for a, b in par.items()], 2)
    for k in ('_ra_written', '_rj_retr'): m2.__dict__[k] = m.__dict__[k]
    K._belief_answer(m2, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ, REC, S_slot=lambda d: 0)
    out = capsys.readouterr().out
    assert 'unavailable' not in out and 'recorded chains' in out, out
    assert 'MEMORY GATE | visit 3]   READ (planted composites) n 10' in out, out


def test_kra112_trunk_passes_by_caller(capsys):
    """kra112: the function-time report says which wrapped function made the trunk passes, and how many sequences per pass"""
    import torch
    import platypus.profiling as P
    old = (P._FT['on'], P._FT['t'], P._FT['wc'])
    P._FT['on'] = True; P._FT['t'] = {}; P._FT['wc'] = {}
    try:
        run = P._timed(lambda model, X, sl: X, '_ws_run')
        outer = P._timed(lambda: [run(None, torch.zeros(3, 5), 0) for _ in range(4)], 'probe_loop')
        outer(); run(None, torch.zeros(1, 5), 0)
        P._ft_report('t')
        out = capsys.readouterr().out
        ln = [l for l in out.split('\n') if 'TRUNK PASSES BY CALLER' in l][0]
        assert 'probe_loop' in ln and '(4, 3.0)' in ln and '(top)' in ln and '(1, 1.0)' in ln, ln
        cs = [l for l in out.split('\n') if 'TRUNK PASSES BY CALL SITE' in l]
        assert cs and 'test_kra93.py:' in cs[0] and '(4, 3.0)' in cs[0], out   # kra118: the Python call site behind the wrapped name
    finally:
        P._FT['on'], P._FT['t'], P._FT['wc'] = old


def test_kra113_gate_null_cut(monkeypatch, capsys):
    """kra113: with inf_belief_gate 2 the cut is also set above the support of NULL chains (subjects with nothing recorded), with a CUTS line"""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_kra89 import _world
    import platypus.inference.kmem as K
    from platypus.config import Config
    m, W, ph, rules, OP, Z, NI, DI, DN, DP, tg, tuJ, REC = _world()
    par = W['parent']; m2 = _kra108_mem(monkeypatch, [f"{a} is a child of {b}." for a, b in par.items()], 2)
    for k in ('_ra_written', '_rj_retr'): m2.__dict__[k] = m.__dict__[k]
    c = Config(); c.inf_belief_answer = 1; c.inf_belief_gate = 2
    K._belief_answer(m2, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ, REC, S_slot=lambda d: 0)
    out = capsys.readouterr().out
    assert 'unavailable' not in out and 'NULL chains' in out, out
    ln = [l for l in out.split('\n') if 'MEMORY GATE, CUTS | visit 3]' in l]
    assert ln and 'null 95%' in ln[0] and 'recorded 20%' in ln[0] and 'NEVER-READ PROBABLY' in ln[0], out


def test_kra115_repeat_passes(capsys):
    """kra115: the function times count trunk passes that repeat the same input, slot and weights (a cache's upper bound)"""
    import torch
    import platypus.profiling as P, platypus.inference.closed_form as CF
    class Tiny(torch.nn.Module):
        def __init__(s): super().__init__(); s.w = torch.nn.Parameter(torch.zeros(1)); s.v = torch.nn.Parameter(torch.zeros(1))
        def forward(s, X, sl): return torch.zeros(X.shape[0], X.shape[1], 4) + s.w
    old = (P._FT['on'], P._FT['t'], P._FT['wc'], P._FT['wr'], CF._WSREP['on'])
    P._FT['on'] = True; P._FT['t'] = {}; P._FT['wc'] = {}; P._FT['wr'] = [0, 0, 0.0]; CF._WSREP['on'] = True; CF._WSREP['seen'] = set()
    try:
        m = Tiny(); run = P._timed(CF._ws_run, '_ws_run'); X = torch.ones(1, 6, dtype=torch.long)
        run(m, X, 0); run(m, X, 0); run(m, X, 1); run(m, X + 1, 0)            # one repeat
        with torch.no_grad(): m.w.add_(1.0)                                    # an optimiser step changes the weights: not a repeat
        run(m, X, 0); run(m, X, 0, grad_=True)                                 # grad passes are never counted
        P._ft_report('t')
        ln = [l for l in capsys.readouterr().out.split('\n') if 'TRUNK PASSES BY CALLER' in l][0]
        assert 'REPEAT PASSES' in ln and '1 of 6 calls' in ln, ln   # grad passes count as calls, never as repeats
    finally:
        P._FT['on'], P._FT['t'], P._FT['wc'], P._FT['wr'], CF._WSREP['on'] = old; CF._WSREP['seen'] = set()


def test_kra115_lean_cverify(monkeypatch, capsys):
    """kra115: inf_lean2 reports one candidate count; evidence readouts only on visits divisible by inf_cverify_extra_every"""
    import torch, zlib
    import platypus.inference.latmem as LM
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    for vis, want in ((1, True), (2, False)):
        c = Config(); c.inf_cverify = 10; c.inf_cverify_top2 = 3; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_white = 1
        c.inf_cverify_update = 60; c.inf_cverify_vouch = 1; c.inf_lean2 = 1; c.inf_cverify_extra_every = 2
        LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, vis)
        out = capsys.readouterr().out
        tops = {l.split('kra102 (readout) the trunk')[1][:12] for l in out.split('\n') if 'kra102 (readout) the trunk' in l}
        assert len(tops) == 1, tops                                            # one candidate count (the larger) only
        assert ('UPDATES | visit' in out) == want and 'TRUNK PICKS' in out and 'unavailable' not in out, (vis, out)


def test_kra116_superseded_premise(monkeypatch, capsys):
    """kra116: a chain over a premise the reader later recorded a NEWER answer for is not used; other chains unchanged"""
    import platypus.inference.kmem as K
    c1, g1 = 'is a child of', 'is a grandchild of'
    par = {f"L{i}": f"M{i // 2}" for i in range(40)}; par.update({f"M{i}": f"R{i // 2}" for i in range(20)})
    m = _kra108_mem(monkeypatch, [f"{a} {c1} {b}." for a, b in par.items()], 2)
    m.__dict__['_rec_fs'] = [dict(d=0, A=a, r=c1, ans=b) for a, b in par.items()] + [dict(d=3, A='L20', r=c1, ans='M19')]   # L20 moved later
    rules = {g1: (c1, c1)}; W = {'planted': [(0, '', 'grand', f"L{i}", par[par[f"L{i}"]]) for i in range(40)]}
    row = lambda A, br, pick, rec=None: dict(r3=g1, A=A, C=par[par[A]], rec=rec, pick=pick, ed=0.1, eb=0.1, br=br, rbr=(par[A] if rec else None))
    rd = [row(f"L{i}", par[f"L{i}"], par[par[f"L{i}"]], rec=par[par[f"L{i}"]]) for i in range(20)]
    wr = [row('L20', par['L20'], par[par['L20']]), row('L24', par['L24'], par[par['L24']])]
    GS = {'READ (planted composites)': (rd, [('R', x['rec']) for x in rd], [True] * 20),
          'WRITTEN, WRONG': (wr, [('S', x['pick']) for x in wr], [False, True])}
    K._belief_gate(m, 2, W, rules, GS, lambda d: 0, sup_chk=True)
    out = capsys.readouterr().out
    ln = [l for l in out.split('\n') if 'MEMORY GATE | visit 3]   WRITTEN, WRONG n 2' in l][0]
    assert 'PROBABLY 1.00 -> 0.50' in ln.replace(' (right 0.50)', '').replace(' (right 1.00)', ''), ln
    assert 'blocked as superseded 0.50' in out and '1 recorded subject-relation pairs have more than one answer' in out, out
    K._belief_gate(m, 2, W, rules, GS, lambda d: 0, sup_chk=False)
    ln = [l for l in capsys.readouterr().out.split('\n') if 'WRITTEN, WRONG n 2' in l][0]
    assert '-> 1.00' in ln, ln


def test_kra117_memory_description_length(monkeypatch, capsys):
    """kra117: the store's description length given the trunk, and the memory check with redundant sentences pruned"""
    import torch, zlib, numpy as np
    import platypus.inference.latmem as LM, platypus.inference.compress as CP
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(CP, '_cg_bits', lambda model, sl, seqs, bs=64: np.array([(0.3 if b'Filler' in s else 2.0) * (b - a) for s, a, b in seqs]))
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_white = 1; c.inf_cverify_mdl = 1
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    ln = [l for l in out.split('\n') if 'MEMORY DESCRIPTION LENGTH | visit 2] kra117' in l]
    assert ln and 'WHOLE STORE' in ln[0] and 'PRUNED below 1.0 bits/byte' in ln[0] and 'unavailable' not in out, out
    kept = float(ln[0].split('PRUNED below 1.0 bits/byte: sentences kept ')[1][:4]); assert 0.3 < kept < 0.6, ln[0]   # the fillers are redundant


def test_kra118_memory_proposes(monkeypatch, capsys):
    """kra118: candidates read by the trunk from the nearest stored sentences, verified; coverage beats the trunk's own when it cannot generate"""
    import torch, zlib
    import platypus.inference.latmem as LM, platypus.inference.realchain as RC
    from platypus.config import Config
    def fake_states(model, bs, sl):
        return torch.stack([torch.randn(32, generator=torch.Generator().manual_seed(zlib.crc32(bytes(b)) % 99991)) for b in bs])
    monkeypatch.setattr(LM, '_ws_states', fake_states)
    monkeypatch.setattr(D, '_dw_lp_batch', lambda model, pcs, sl: [(float(-len(c)) + (0.5 if b'Tob1' in c else 0.0), False) for p, c in pcs])
    monkeypatch.setattr(LM, '_open_cands', lambda model, A, r, sl, m: ['Nobody'])          # the trunk's own guess is useless
    def read(model, prompts, sl, n=60, lp=False):                                          # "reads" the name after 'knows' in the context sentence
        return [p.split(b' knows ')[1].split(b' ')[0].decode() if b' knows ' in p else 'x' for p in prompts]
    monkeypatch.setattr(RC, '_greedy_batch', read)
    mk = lambda i: dict(key=('fact', f'Nam{i}', 'knows', f'Tob{i % 50}'), A=f'Nam{i}', r='knows', ans=f'Tob{i % 50}', d=1)
    ents = [mk(i) for i in range(300)]
    S_ = {'it': [{'k': 'real', 's': f"Nam{i} knows Tob{i % 50} from the old mill road".encode(), 'd': 1} for i in range(300)]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today".encode(), 'd': 1} for i in range(400)]}
    c = Config(); c.inf_cverify = 10; c.inf_cverify_steps = 30; c.seed = 0; c.inf_cverify_white = 1; c.inf_cverify_rag = 5
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    ln = [l for l in out.split('\n') if 'MEMORY PROPOSES | visit 2] kra118' in l]
    assert ln and 'UNION' in ln[0] and 'unavailable' not in out, out
    c.inf_cverify_qtrain = 1                                                   # kra119: question -> source training, runs and reports
    LM.cverify_readout(type('M', (), {})(), c, S_, lambda d: 0, ents[:120], ents[200:280], ents, 1)
    out = capsys.readouterr().out
    assert 'MEMORY PROPOSES | visit 2] kra118' in out and 'unavailable' not in out, out


def test_kra119_verified_writes(monkeypatch):
    """kra119: a step write goes through only when both premises are in memory and not superseded"""
    c1 = 'is a child of'
    par = {f"L{i}": f"M{i // 2}" for i in range(40)}; par.update({f"M{i}": f"R{i // 2}" for i in range(20)})
    m = _kra108_mem(monkeypatch, [f"{a} {c1} {b}." for a, b in par.items() if a != 'L31'], 2)
    m.__dict__['_rec_fs'] = [dict(d=0, A=a, r=c1, ans=b) for a, b in par.items()] + [dict(d=3, A='L22', r=c1, ans='M19')]
    rw = {'grand': 'is a grandchild of'}; LR = {'is a grandchild of': (c1, c1)}
    st = lambda A, b, c: ((0, '', 'grand', A, par[par[A]]), b, c, 0.9, None)
    sp = [st(f"L{i}", par[f"L{i}"], par[par[f"L{i}"]]) for i in range(20)]
    good, unread, moved, wrong = st('L24', 'M12', 'R6'), st('L31', 'M15', 'R7'), st('L22', 'M11', 'R5'), st('L24', 'M3', 'R1')
    V = D._dw_write_verifier(m, None, 2, sp, [good, unread, moved, wrong], LR, rw, lambda o: True, lambda d: 0)
    assert 'cut 1.000' in V.desc, V.desc
    assert V(good)                                       # both premises read: written
    assert not V(unread)                                 # 'L31 is a child of M15' never stored: blocked
    assert not V(moved)                                  # L22's parent superseded by a later record: blocked
    assert not V(wrong)                                  # wrong bridge (not read): blocked


def test_kra119_open_cands_batched_equal():
    """kra119: batched open candidates give the same candidates as one question at a time (causal model, right padding)"""
    import torch, types
    import platypus.inference.latmem as LM
    class TinyLM(torch.nn.Module):
        def __init__(s):
            super().__init__(); torch.manual_seed(3); s.e = torch.nn.Embedding(257, 16); s.o = torch.nn.Linear(16, 256); s.embed = s.e
            s.cfg = types.SimpleNamespace(seq_len=96); s.blocks = []
        def forward(s, X, sl):
            h = torch.cumsum(s.e(X.clamp(max=256)), 1) / torch.arange(1, X.shape[1] + 1)[None, :, None]   # causal running mean
            return s.o(torch.tanh(h))
    m = TinyLM(); m.eval()
    items = [(f"Nam{i}", 'knows', 0) for i in range(5)] + [("Ola", 'works with', 1)]
    one = [LM._open_cands(m, A, r, sl, 4) for A, r, sl in items]
    many = LM._open_cands_many(m, items, 4, vis=0)
    assert one == many, (one, many)


def test_kra120_wrong_belief_sources(monkeypatch, capsys):
    """kra120: each wrong PROBABLY answer is put in the first class that fits (superseded, premise never read, premises right)"""
    import platypus.inference.kmem as K
    c1, g1 = 'is a child of', 'is a grandchild of'
    par = {f"L{i}": f"M{i // 2}" for i in range(40)}; par.update({f"M{i}": f"R{i // 2}" for i in range(20)})
    m = _kra108_mem(monkeypatch, [f"{a} {c1} {b}." for a, b in par.items()], 2)
    m.__dict__['_rec_fs'] = [dict(d=0, A=a, r=c1, ans=b) for a, b in par.items()]
    rules = {g1: (c1, c1)}
    W = {'planted': [(0, '', 'grand', f"L{i}", par[par[f"L{i}"]]) for i in range(40)], 'parent': dict(par), 'mgr': {},
         'rel': {'parent': c1, 'mgr': 'is supervised by'}, 'moves': {'L20': dict(kind='parent', d2=3, old='M10', new='M19')}}
    ph = {'grand': g1, 'skip': 'is overseen by'}
    row = lambda A, br, pick, rec=None: dict(r3=g1, A=A, C=par[par[A]], rec=rec, pick=pick, ed=0.1, eb=0.1, br=br, rbr=(par[A] if rec else None))
    rd = [row(f"L{i}", par[f"L{i}"], par[par[f"L{i}"]], rec=par[par[f"L{i}"]]) for i in range(20)]
    wr = [row('L20', 'M10', 'R5'),          # the moved subject's OLD parent: superseded
          row('L24', 'M12', 'R9'),          # true first hop, second hop 'M12 is a child of R9' never read and false
          row('L28', 'M14', 'R7')]          # both premises read and true, labelled wrong: premises right
    GS = {'READ (planted composites)': (rd, [('R', x['rec']) for x in rd], [True] * 20),
          'WRITTEN, WRONG': (wr, [('S', x['pick']) for x in wr], [False] * 3)}
    K._belief_gate(m, 2, W, rules, GS, lambda d: 0, src=dict(seen={0, 3}, ph=ph))
    out = capsys.readouterr().out
    ln = [l for l in out.split('\n') if 'WRONG BELIEFS BY SOURCE | visit 3] kra120' in l]
    assert ln and 'unavailable' not in out, out
    pre = ln[0].split('WRITTEN, WRONG (n 3): wrong before the gate 3')[1].split('(before: ')[1]
    assert 'superseded premise 1' in pre and 'a premise NEVER READ, false 1' in pre and 'premises right, answer wrong 1' in pre, ln[0]
    K._belief_gate(m, 2, W, rules, GS, lambda d: 0)
    assert 'WRONG BELIEFS BY SOURCE' not in capsys.readouterr().out


def test_kra120_dream_pair_names_from_bytes(monkeypatch, capsys):
    """kra120: the dream-pair selection takes names from the byte reader when switched on (word rule otherwise), with its readout"""
    import platypus.inference.mixing as MX, platypus.inference.bytenames as BN
    word = lambda t_: {w for w in t_.split() if w[:1].isupper() and len(w) >= 4}
    df = {b'Qoravel': 3, b'Ann': 2, b'van': 50, b'Dorn': 4, b'Common': 900}
    class FakeName:
        def finditer(s, b_):
            for n in (b'Qoravel', b'van Dorn', b'Common'):
                i = b_.find(n)
                if i >= 0: yield BN._BMatch((n,), ((i, i + len(n)),))
    monkeypatch.setattr(BN, 'ByName', FakeName); monkeypatch.setattr(BN, 'by_alltokens', lambda o: o.split())
    monkeypatch.setitem(BN._BY, 'on', True); monkeypatch.setitem(BN._BY, 'C', {'x': 1})
    t = b'Ann met Qoravel and van Dorn near Common Street'
    assert MX._mx_names(t, df, 40, word) == word(t)                          # switched off: the word rule, unchanged
    seen = {}
    def run(model, cfg, S_, ts): seen['names'] = MX._mx_names(t, df, 40, word); return 7
    monkeypatch.setattr(MX, '_inf_mix_run', run)
    from platypus.config import Config
    c = Config(); c.inf_mix_bynames = 1
    assert MX._inf_mix(type('M', (), {})(), c, {}, None) == 7
    assert seen['names'] == {b'Qoravel', b'van Dorn'}, seen                    # 'van Dorn' by its rarest token; 'Common' too frequent
    out = capsys.readouterr().out
    assert 'JEPA DREAM PAIRS, WORD-FREE NAMES | visit 1] kra120' in out and 'ERROR' not in out and "van Dorn" in out, out
    monkeypatch.setitem(BN._BY, 'on', False)
    c.inf_mix_bynames = 1; MX._inf_mix(type('M', (), {})(), c, {}, None)
    assert seen['names'] == word(t)                                           # before the byte reader's first lexicon: the word rule
    assert not MX._MXB['on']


def test_kra121_real_text_eval(monkeypatch, capsys):
    """kra121: Re-DocRED questions through the system - a stated fact whose sentence is stored is answered right; invented subjects set the cut"""
    import zlib, torch, torch.nn.functional as F
    import platypus.inference.latmem as LM, platypus.inference.realchain as RC, platypus.inference.rteval as RT, platypus.inference.probes as P
    from platypus.inference.distill import _BR_T
    from platypus.config import Config
    c = Config(); c.inf_bench = 'embedded'; c.inf_rt_eval = 1; c.inf_rt_eval_n = 40; c.seed = 0; c.inf_cverify_open = 4; c.inf_rt_eval_nameidx = 3
    G = P._bench(c); seen = {0, 1}
    Q = RT.rt_questions(G, _BR_T, seen, 40, int(c.seed) * 31 + 7)
    st = Q['STATED'][:20]                                                        # their source statements are stored; the other 20 are not
    S_ = {'it': [{'k': 'real', 's': f"{q['A']} {q['r']} {q['golds'][0]}.".encode('latin-1', 'replace'), 'd': q['d']} for q in st]
               + [{'k': 'real', 's': f"Filler sentence number {i} about the weather today.".encode(), 'd': 0} for i in range(60)], 'rel': {}}
    wv = lambda w: torch.randn(64, generator=torch.Generator().manual_seed(zlib.crc32(w) % 99991))
    vec = lambda b: sum(wv(w) for w in bytes(b).replace(b'It is on record that ', b'').rstrip(b'.').split())   # bag of words: a question is near its statement
    monkeypatch.setattr(LM, '_states', lambda model, items: F.normalize(torch.stack([vec(b) for b, s in items]), dim=-1))
    monkeypatch.setattr(LM, '_open_cands_many', lambda model, items, m, vis=None: [['Nowhere'] for _ in items])
    PL = []
    def greedy(model, prompts, sl, n=60, lp=False):
        if lp: return greedy(model, prompts, sl, n), [-0.5] * len(prompts)
        out = []; PL.extend(len(bytes(p)) for p in prompts)
        for p in prompts:
            p = bytes(p); i = p.rfind(b' It is on record that ')
            if i < 0: out.append('Nowhere.'); continue
            ctx, q = p[:i].decode('latin-1'), p[i + len(' It is on record that '):].decode('latin-1')
            out.append(ctx[len(q):].rstrip('.') + '.' if ctx.startswith(q) else 'Nowhere.')
        return out
    monkeypatch.setattr(RC, '_greedy_batch', greedy)
    import platypus.inference.bytenames as BN
    class FakeName:                                                            # capitalised runs stand in for the byte reader's names here
        def finditer(s_, b_):
            import re as _re
            for mm in _re.finditer(rb"[A-Z][a-z]+(?: [A-Z][a-z]+)*", bytes(b_)): yield BN._BMatch((mm.group(0),), ((mm.start(), mm.end()),))
    monkeypatch.setattr(BN, 'ByName', FakeName); monkeypatch.setitem(BN._BY, 'on', True); monkeypatch.setitem(BN._BY, 'C', {'x': 1})
    c.inf_rt_eval_hops = 2; c.inf_rt_eval_read = 1
    monkeypatch.setattr(RT, '_lp_many', lambda model, pairs, sl: [(0.5 if bytes(cn)[:-1] in bytes(p) and b'record' in bytes(p)[:-60] else 0.0) - 0.01 * len(cn) for p, cn in pairs])
    m = type('M', (), {})(); m.__dict__['_t2s'] = {0: 0, 1: 1}
    m.__dict__['_cvmem'] = dict(E=lambda H: F.normalize(H, dim=-1), WF=lambda H: H, K=None, vis=2)
    RT.rt_eval_readout(m, c, S_, lambda d: int(d), 2)
    out = capsys.readouterr().out
    ln = [l for l in out.split('\n') if 'REAL-TEXT SYSTEM EVALUATION | visit 3] kra121' in l]
    assert ln and 'unavailable' not in out, out
    s = ln[0].split('STATED n 40 (of ')[1].split(' || ')[0]
    assert 'right answer among the candidates 0.50' in s and 'RIGHT 0.50' in s, s
    assert float(s.split('WRONG ')[1][:4]) <= 0.10, s
    assert 'FRESH n 40' in ln[0] and 'REAL-TEXT SYSTEM EVALUATION, CUTS | visit 3]' in out, out
    assert 'unavailable' not in out and 'in all' in out, out
    rv = [l for l in out.split('\n') if 'RETRIEVAL vs READING | visit 3] kra122' in l]
    assert rv and 'by the name index 1.00' in rv[0] and 'IN THE STORE 0.50' in rv[0], rv   # 20 of 40 stated sources stored; the name index finds each
    assert 'TWO HOPS IN CONTEXT | visit 3] kra122' in out and 'TWO HOPS IN CONTEXT | visit 3] unavailable' not in out, out
    th = [l for l in out.split('\n') if 'TWO HOPS IN CONTEXT | visit 3] kra122' in l][0]
    assert 'search: name reader True' in th and 'error' not in th.split('search:')[1].split('||')[0], th
    print(th)
    assert PL and max(PL) <= c.seq_len - 40 + 2, max(PL)                     # every prompt fits the trunk's window with room for the answer
    rd = [l for l in out.split('\n') if 'READING IN OTHER FORMS | visit 3] kra123' in l]
    assert rd and 'COPY' in rd[0] and 'RECOGNITION' in rd[0] and 'WITH the sentence' in rd[0], out[-3000:]
    print(rd[0])
    S2 = dict(S_, it=[{'k': 'real', 's': f"{q['A']} {q['r']} {q['golds'][0]} and also Decoy Town.".encode('latin-1', 'replace'), 'd': q['d']} for q in st] + S_['it'][20:])
    RT.rt_eval_readout(m, c, S2, lambda d: int(d), 2)
    o2 = capsys.readouterr().out; r2 = [l for l in o2.split('\n') if 'READING IN OTHER FORMS | visit 3] kra123' in l]
    assert r2 and 'unavailable' not in r2[-1] and 'WITH the sentence nan' not in r2[-1], r2   # recognition scored with 2+ names per sentence
    print(r2[-1])


def test_kra121_two_step_questions():
    """kra121: two-step real-text questions - both premises stated in a sentence read, the conclusion in none; containment chains derived"""
    import platypus.inference.probes as P
    from platypus.inference.rteval import rt_questions
    from platypus.inference.distill import _BR_T
    from platypus.config import Config
    c = Config(); c.inf_bench = 'embedded'; G = P._bench(c)
    Q = rt_questions(G, _BR_T, {0, 1, 2, 3, 4}, 500, 7)
    T = Q['TWO-STEP']; assert len(T) >= 40 and any(q.get('derived') for q in T)
    st = {(q['A'], q['p']) for q in Q['STATED']}
    assert all((q['A'], q['p']) not in st and q['golds'] and q['B'] and q['r1'] and q['r2'] for q in T)
    assert any(q['A'] == 'Corpus Christi' and q['B'] == 'Texas' and 'USA' in q['golds'] for q in T)


def test_kra121_directed_gold():
    """kra121: the gold relations are directed (the embed's own list is unordered)"""
    from platypus.inference.rteval import bench_directed
    import platypus.inference.probes as P
    from platypus.config import Config
    c = Config(); c.inf_bench = 'embedded'; nm = P._bench(c)['ent_name']
    T = {(nm[str(h)], p, nm[str(t)]) for h, t, p in bench_directed() if str(h) in nm and str(t) in nm}
    assert ('Yuma County', 'P131', 'Colorado') in T and ('Colorado', 'P131', 'Yuma County') not in T
    assert ('Stockholm', 'P17', 'Sweden') in T and ('Sweden', 'P17', 'Stockholm') not in T


def test_kra122_premises_on_record_gate(monkeypatch, capsys):
    """kra122: with inf_belief_gate_rec a PROBABLY chain needs both premises in the reader's records"""
    import platypus.inference.kmem as K
    c1, g1 = 'is a child of', 'is a grandchild of'
    par = {f"L{i}": f"M{i // 2}" for i in range(40)}; par.update({f"M{i}": f"R{i // 2}" for i in range(20)})
    m = _kra108_mem(monkeypatch, [f"{a} {c1} {b}." for a, b in par.items()] + ["M12 is a child of R9."], 2)
    m.__dict__['_rec_fs'] = [dict(d=0, A=a, r=c1, ans=b) for a, b in par.items()]
    rules = {g1: (c1, c1)}; W = {'planted': [(0, '', 'grand', f"L{i}", par[par[f"L{i}"]]) for i in range(40)]}
    row = lambda A, br, pick, rec=None: dict(r3=g1, A=A, C=par[par[A]], rec=rec, pick=pick, ed=0.1, eb=0.1, br=br, rbr=(par[A] if rec else None))
    rd = [row(f"L{i}", par[f"L{i}"], par[par[f"L{i}"]], rec=par[par[f"L{i}"]]) for i in range(20)]
    wr = [row('L24', 'M12', 'R9'), row('L28', 'M14', 'R7')]              # 'M12 is a child of R9' is in memory but not in the records
    GS = {'READ (planted composites)': (rd, [('R', x['rec']) for x in rd], [True] * 20), 'WRITTEN, WRONG': (wr, [('S', x['pick']) for x in wr], [False, True])}
    K._belief_gate(m, 2, W, rules, GS, lambda d: 0, rec_req=1)
    out = capsys.readouterr().out
    ln = [l for l in out.split('\n') if 'PREMISES ON RECORD | visit 3] kra122' in l]
    assert ln and 'WRITTEN, WRONG n 2: PROBABLY 1.00' in ln[0] and '-> 0.50' in ln[0], ln


def test_kra122_cloze_pairs():
    """kra122: cloze cuts fall inside the sentence, label-free"""
    from platypus.inference.latmem import _cloze_pairs
    MB = [f"Sentence number {i} mentions Qoravel near the old mill road.".encode() for i in range(50)] + [b'short']
    P = _cloze_pairs(MB, 30, 0)
    assert len(P) == 30 and all(8 <= c <= len(MB[j]) - 1 and j < 50 for j, c in P)


def test_kra122_chain_form_byte_reading(monkeypatch):
    """kra122: the byte reader reads 'A r B > C' as 'A r C' (the bridge's name span and the marker dropped; no word pattern)"""
    import platypus.inference.bytenames as BN
    def ents(b):
        return [(m.start(), m.end()) for m in __import__('re').finditer(rb'(?:Lido|Mavo|Rufa)', b)]
    monkeypatch.setattr(BN, 'by_entities', ents)
    assert BN.by_chainread(b'Lido is a grandchild of Mavo > Rufa.') == b'Lido is a grandchild of Rufa.'
    assert BN.by_chainread(b'Lido is a child of Mavo.') == b'Lido is a child of Mavo.'


def test_kra125_reading_curriculum_open_book_rows():
    """kra125 (inf_distill_read): wake question rows become OPEN-BOOK - the fact's own stored source sentence and another fact's before the
    question; the answer loss is recorded per kind; off by default"""
    import numpy as np, torch, random
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference.distill import distill_wake_loss
    assert float(Config().inf_distill_read) == 0.0
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.inf_distill_wake_rows = 4
    torch.manual_seed(0); m = Model(c); m.train()
    rs = random.Random(0); syl = ['ka', 'mi', 'to', 'ra', 'ves', 'lo', 'du', 'sen']
    nm = lambda: ''.join(rs.choice(syl) for _ in range(3)).capitalize()
    pool = []
    for i in range(12):
        A, C = nm(), nm()
        pool.append((f"In short, {A} lives near ".encode(), f"{C}.".encode(), 0, ('fact', A, i), None, f"{A} resides close to {C}. ".encode()))
    m.__dict__['_dtw'] = dict(rd=dict(open=[], closed=[]), bysl={0: pool}, w={}, rs=np.random.RandomState(0), n=0, losses=[], pdst=dict(n=0, b=0, t=0, s=0, nos=0))
    c.inf_distill_read = 1.0
    l = distill_wake_loss(m, c)
    assert torch.is_tensor(l) and torch.isfinite(l) and float(l) > 0
    D = m.__dict__['_dtw']; assert len(D['rd']['open']) == 4 and not D['rd']['closed'], D['rd']
    c.inf_distill_read = 0.0; D['rd'] = dict(open=[], closed=[])
    l0 = distill_wake_loss(m, c); assert torch.is_tensor(l0) and not D['rd']['open']


def test_kra126_reading_curriculum_same_subject_distractor():
    """kra126 (inf_distill_read_same): the open-book row's second sentence is another fact's source naming the SAME subject; off by default"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    assert int(Config().inf_distill_read_same) == 0
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 160; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.inf_distill_wake_rows = 6
    torch.manual_seed(0); m = Model(c); m.train()
    pool = []
    for i in range(12):
        A = 'Kamito' if i < 6 else f'Ravel{i}'; C = f'Dusen{i}'; k = repr(('fact', A, i))
        pool.append((f"In short, {A} lives near ".encode(), f"{C}.".encode(), 0, k, None, f"{A} resides close to {C}. ".encode()))
        dd._RD_SUBJ[k] = A.encode()
    seen = []
    from platypus.inference import closed_form as cf
    orig = cf._ws_batch
    def spy(model, txts):
        seen.extend(txts); return orig(model, txts)
    cf._ws_batch = spy
    try:
        m.__dict__['_dtw'] = dict(rd=dict(open=[], closed=[]), bysl={0: pool}, w={}, rs=np.random.RandomState(0), n=0, losses=[], pdst=dict(n=0, b=0, t=0, s=0, nos=0))
        c.inf_distill_read = 1.0; c.inf_distill_read_same = 1
        l = dd.distill_wake_loss(m, c); assert torch.is_tensor(l) and torch.isfinite(l)
    finally:
        cf._ws_batch = orig
    D = m.__dict__['_dtw']; assert D['rd_same'][1] == 6 and D['rd_same'][0] >= 1, D.get('rd_same')
    km = [t for t in seen if b'Kamito lives near' in t]; assert km, seen
    for t in km:
        if True: assert t.count(b'Kamito resides close to') == 2, t


def test_kra127_cross_wording_inverse_head():
    """kra127 (inf_distill_read_xinv): in open-book rows the source statement and the question+answer link the same two names; a head
    on the trunk's states at the names' ends must pick the OTHER statement's relation code. Off by default; trains; trunk gets gradient"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    assert float(Config().inf_distill_read_xinv) == 0.0
    row = (b'Alpha Bo resides close to Cedric Dan. In short, Alpha Bo lives near ', b'Cedric Dan.')
    sp = dd._xinv_spans(row, b'Alpha Bo', b'Cedric Dan', 0, 38)
    qa = row[0] + row[1]
    assert sp and len(sp) == 2, sp
    assert qa[sp[0][2]:sp[0][3]].strip() == b'lives near' and qa[sp[1][2]:sp[1][3]].strip() == b'resides close to', sp
    assert qa[sp[1][0]:sp[1][0] + 1] == b'o' and qa[sp[1][1]:sp[1][1] + 1] == b'n'
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 160; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.inf_distill_wake_rows = 8
    torch.manual_seed(0); m = Model(c); m.train()
    pool = []
    for i in range(12):
        A = f'Kamito{i}'; C = f'Dusen{i}'; k = repr(('fact', A, i))
        pool.append((f"In short, {A} lives near ".encode(), f"{C}.".encode(), 0, k, None, f"{A} resides close to {C}. ".encode()))
        dd._RD_SUBJ[k] = A.encode()
    m.__dict__['_dtw'] = dict(rd=dict(open=[], closed=[]), bysl={0: pool}, w={}, rs=np.random.RandomState(0), n=0, losses=[], pdst=dict(n=0, b=0, t=0, s=0, nos=0))
    c.inf_distill_read = 1.0; c.inf_distill_read_xinv = 0.1
    for _ in range(3):
        m.zero_grad(); l = dd.distill_wake_loss(m, c); assert torch.is_tensor(l) and torch.isfinite(l); l.backward()
    D = m.__dict__['_dtw']; assert D['xinv_n'][0] >= 4 and D['xinv'], (D.get('xinv_n'), D.get('xinv'))
    assert '_xinv' in m.__dict__ and not any('xinv' in n for n, _ in m.named_parameters())     # kept off the model
    assert 'CROSS-WORDING INVERSE HEAD' in dd._xinv_line(D) and 'ANTI-COLLAPSE' not in dd._xinv_line(D)
    c.inf_distill_read_xinv_sadl = 0.5                                                          # kra137: the anti-collapse term
    m.zero_grad(); l = dd.distill_wake_loss(m, c); assert torch.isfinite(l); l.backward()
    assert D.get('xinv_sadl_l') and 'ANTI-COLLAPSE' in dd._xinv_line(D), D.get('xinv_sadl_l')
    c.inf_distill_read_xinv_sadl = 0.0
    c.inf_distill_read_xinv = 0.0; m.__dict__['_dtw']['xinv'] = []
    l = dd.distill_wake_loss(m, c); assert not D['xinv']                                        # off: no head loss


def test_kra127b_query_path_chunked_same_numbers():
    """kra127 GPU OOM fix (mix_query_chunk_mb): the query path's T x T solve on checkpointed batch row groups gives the same outputs and gradients"""
    import torch
    import platypus.layers as L
    from platypus.config import Config
    assert int(Config().mix_query_chunk_mb) == 1024
    torch.manual_seed(0); B, T, mh, dh = 5, 96, 4, 8; C = mh * dh
    xs = [torch.randn(B, T, C, requires_grad=True) for _ in range(3)]; bt = torch.rand(B, T, mh, requires_grad=True); la = (-torch.rand(B, T, mh) * 0.1).requires_grad_(True)
    def run(f):
        for t in xs + [bt, la]: t.grad = None
        o = f(); (o * torch.linspace(-1, 1, o.numel()).reshape(o.shape)).sum().backward(); return o.detach(), [t.grad.clone() for t in xs + [bt, la]]
    sv = L._QCHUNK['mb']
    try:
        o1, g1 = run(lambda: L._delta_core(xs[0], xs[1], bt, la, mh, None, B, T, 'torch', xs[2], None))
        L._QCHUNK['mb'] = 1
        o2, g2 = run(lambda: L._delta_core_q_chunked(xs[0], xs[1], bt, la, mh, None, B, T, 'torch', xs[2]))
    finally: L._QCHUNK['mb'] = sv
    assert torch.allclose(o1, o2, atol=1e-6) and all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g1, g2))


def test_kra127c_spread_readout():
    """inf_spread_readout (after SADL): effective rank and excitation of the trunk's block inputs before vs after their normalization,
    and of the cross-wording head's codes; off by default; separates isotropic from collapsed states"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    assert int(Config().inf_spread_readout) == 0
    g = torch.Generator().manual_seed(0); iso = torch.randn(600, 64, generator=g)
    col = torch.randn(600, 1, generator=g) @ torch.randn(1, 64, generator=g) + 0.01 * torch.randn(600, 64, generator=g)
    ri, ei = dd._spread_stats(iso); rc, ec = dd._spread_stats(col)
    assert ri > 40 and rc < 10 and ei > 0.3 and ec < 0.05, (ri, ei, rc, ec)
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 160; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.inf_distill_wake_rows = 8
    torch.manual_seed(0); m = Model(c); m.train()
    pool = []
    for i in range(12):
        A = f'Kamito{i}'; C = f'Dusen{i}'; k = repr(('fact', A, i))
        pool.append((f"In short, {A} lives near ".encode(), f"{C}.".encode(), 0, k, None, f"{A} resides close to {C}. ".encode()))
        dd._RD_SUBJ[k] = A.encode()
    m.__dict__['_dtw'] = dict(rd=dict(open=[], closed=[]), bysl={0: pool}, w={}, rs=np.random.RandomState(0), n=0, losses=[], pdst=dict(n=0, b=0, t=0, s=0, nos=0))
    c.inf_distill_read = 1.0; c.inf_distill_read_xinv = 0.1; c.inf_spread_readout = 1
    for _ in range(14):
        m.zero_grad(); l = dd.distill_wake_loss(m, c); assert torch.is_tensor(l) and torch.isfinite(l); l.backward()
    D = m.__dict__['_dtw']; assert 'spread_err' not in D, D.get('spread_err')
    assert len(D['spread']) == 14 and len(D['spread'][0][1]) == len(m.blocks) and all(np.isfinite(v) for b in D['spread'][0][1] for v in b)
    assert D.get('spread_code') and len(D['spread_code'][0]) == 4
    ln = dd._spread_line(D, 1); assert 'HIDDEN COLLAPSE' in ln and 'block 1' in ln and 'HEAD CODES' in ln, ln


def test_kra128_index_readout_runs():
    """inf_index_readout (merge readouts): runs on synthetic complete-then-verify rows; byte identity supports the stored answer"""
    import numpy as np, torch, torch.nn.functional as F
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import latmem as lm
    assert int(Config().inf_index_readout) == 0
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 160; c.ngram_emb = (2, 3); c.ngram_size = 1024
    torch.manual_seed(0); m = Model(c); m.eval()
    MB = [f"Note that Alpha{i} lives near Beta{i} today.".encode() for i in range(30)] + [b"Unrelated text about rivers and hills." for _ in range(10)]
    MS = [0] * len(MB); rows = []; SUP = {}
    for i in range(24):
        cs = [f"Beta{i}"] + [f"Beta{(i + j) % 30}" for j in range(1, 6)]
        grp = 'taught' if i < 12 else ('control, source stored' if i < 20 else 'fresh')
        ans = None if grp == 'fresh' else f"Beta{i}"
        sc = np.random.RandomState(i).randn(len(cs)); top = [cs[int(k)] for k in np.argsort(-sc)[:3]]
        rows.append(dict(e=dict(A=f"Alpha{i}" if grp != 'fresh' else f"Zed{i}", r='lives near', ans=ans), grp=grp, cs=cs, sc=sc, topx=top, sl=0, mg=float(sc.max() - np.sort(sc)[-2])))
        SUP[i] = {t: float(np.random.RandomState(100 + i).rand()) for t in top}
    enc = torch.nn.Linear(128, 16); E = lambda H: F.normalize(enc(H), dim=-1); WF = lambda H: H
    K = E(lm._states(m, list(zip(MB, MS))))
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): lm._index_readout(m, c, 0, rows, SUP, E, K, WF, MB, MS)
    out = buf.getvalue(); assert '[ONE INDEX' in out and 'unavailable' not in out, out
    assert 'BYTE INDEX: taught right 1.00' in out and 'STORAGE BY SURPRISE' in out, out
    assert 'LATENT-NOVEL half' in out and 'LATENT MIDDLE half' in out and 'latent novelty median' in out, out   # kra142
    assert 'THREE KEYS' not in out                                                   # no JEPA code -> no three-key line
    jenc = torch.nn.Linear(128, 16); JQ = lambda H: F.normalize(jenc(H), dim=-1); JK = JQ(lm._states(m, list(zip(MB, MS))))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): lm._index_readout(m, c, 0, rows, SUP, E, K, WF, MB, MS, JA=[(JQ, JK, ' JEPA CODE vicreg 1')])
    out = buf.getvalue(); assert '[ONE INDEX, THREE KEYS' in out and 'unavailable' not in out, out
    import re; v3 = float(re.search(r'THREE-KEY INDEX: taught right ([\d.]+)', out).group(1)); assert v3 >= 0.75, out
    assert 'CODES AGREE' in out and 'SOURCE FOUND' in out and 'THREE-KEY (byte' in out, out


def test_kra128_name_swapped_reading_rows():
    """inf_distill_read_swap: open-book rows with fresh names for subject and answer in source, other sentence and question (answer only in
    context); off by default; the swapped answer appears in the context and the original names are gone"""
    import re, numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    from platypus.inference import closed_form as cf
    assert float(Config().inf_distill_read_swap) == 0.0
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 200; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.inf_distill_wake_rows = 8
    torch.manual_seed(0); m = Model(c); m.train()
    pool = []
    for i in range(12):
        A = f'Kamito{i}'; C = f'Dusen{i}'; k = repr(('fact', A, i))
        pool.append((f"In short, {A} lives near ".encode(), f"{C}.".encode(), 0, k, None, f"{A} resides close to {C}. ".encode()))
        dd._RD_SUBJ[k] = A.encode()
    m.__dict__['_dtw'] = dict(rd=dict(open=[], closed=[]), bysl={0: pool}, w={}, rs=np.random.RandomState(0), n=0, losses=[], pdst=dict(n=0, b=0, t=0, s=0, nos=0))
    c.inf_distill_read = 1.0; c.inf_distill_read_swap = 1.0; c.inf_distill_read_xinv = 0.1; c.inf_distill_read_varset = 1.0
    seen = []; orig = cf._ws_batch
    cf._ws_batch = lambda model, txts: (seen.extend(txts), orig(model, txts))[1]
    try:
        for _ in range(2):
            m.zero_grad(); l = dd.distill_wake_loss(m, c); assert torch.is_tensor(l) and torch.isfinite(l); l.backward()
    finally: cf._ws_batch = orig
    D = m.__dict__['_dtw']; assert D['rd_swap_n'][0] >= 8 and D['rd'].get('swap'), (D.get('rd_swap_n'), D['rd'])
    rows = [t for t in seen if b'In short, ' in t and b'lives near' in t]; assert rows
    good = 0                                                                     # training rows hold the fresh answer in context; the swap-control
    for t in rows:                                                               #   rows (at most 8 a call, 2 calls) deliberately do not
        ctx, q = t.rsplit(b'In short, ', 1); subj = q.split(b' lives near ')[0]; ans = q.split(b' lives near ')[1].split(b'.')[0]
        assert not subj.startswith(b'Kamito') and not ans.startswith(b'Dusen'), t            # fresh names (other facts' sentences may remain as distractors)
        good += subj + b' resides close to ' + ans in ctx
    assert good >= len(rows) - 16 and good >= 8, (good, len(rows))
    assert 'NAME-SWAPPED ROWS' in dd._swap_line(D) and D.get('xinv')
    assert D.get('rd_swc') and 'rd_swc_err' not in D and 'SWAP CONTROL (the context' in dd._swap_line(D), (D.get('rd_swc_err'), dd._swap_line(D))
    assert D.get('rd_var', [0])[0] >= 4 and any(t.count(b' resides close to ') >= 3 for t in rows), D.get('rd_var')
    assert float(Config().inf_distill_read_varset) == 0.0


def test_kra128_stages_and_violated_expectations():
    """inf_distill_read_stage (starting small) and inf_distill_vexp (violated expectations): off by default; stages advance with steps;
    stage 0 rows hold the source alone; confidently wrong closed-book rows are counted"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    from platypus.inference import closed_form as cf
    assert int(Config().inf_distill_read_stage) == 0 and float(Config().inf_distill_vexp) == 0.0
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 200; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.inf_distill_wake_rows = 8
    torch.manual_seed(0); m = Model(c); m.train()
    pool = []
    for i in range(12):
        A = f'Kamito{i}'; C = f'Dusen{i}'; k = repr(('fact', A, i))
        pool.append((f"In short, {A} lives near ".encode(), f"{C}.".encode(), 0, k, None, f"{A} resides close to {C}. ".encode()))
        dd._RD_SUBJ[k] = A.encode()
    m.__dict__['_dtw'] = dict(rd=dict(open=[], closed=[]), bysl={0: pool}, w={}, rs=np.random.RandomState(0), n=0, losses=[], pdst=dict(n=0, b=0, t=0, s=0, nos=0))
    c.inf_distill_read = 0.5; c.inf_distill_read_swap = 1.0; c.inf_distill_read_stage = 1; c.inf_distill_vexp = 1.0
    seen = []; orig = cf._ws_batch
    cf._ws_batch = lambda model, txts: (seen.append(list(txts)), orig(model, txts))[1]
    try:
        for _ in range(3):
            m.zero_grad(); l = dd.distill_wake_loss(m, c); assert torch.is_tensor(l) and torch.isfinite(l); l.backward()
    finally: cf._ws_batch = orig
    D = m.__dict__['_dtw']; assert set(D['rd_stage']) == {0, 1, 2}, D['rd_stage']
    first = [t for t in seen[0] if b'In short, ' in t and not t.startswith(b'In short')]
    assert first and all(t.count(b'resides close to') == 1 for t in first), first        # stage 0: the source alone
    assert D.get('vexp') and D['vexp'][1] > 0 and 'STARTING SMALL' in dd._swap_line(D) and 'VIOLATED EXPECTATIONS' in dd._swap_line(D)


def test_kra129_copy_warmup(capsys):
    """inf_copy_warm (copy warm-up before the first visit): off by default; trains on repeated random strings with its own optimiser,
    lowers the second-copy loss, stops early at the threshold, leaves no gradients behind; runner calls it only on the first visit"""
    import torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    assert int(Config().inf_copy_warm) == 0
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    torch.manual_seed(0); m = Model(c); m.train()
    assert dd.copy_warmup(m, c, 0) is None
    c.inf_copy_warm = 120; c.inf_copy_warm_lr = 3e-3; c.inf_copy_warm_stop = 0.0
    w0 = [p.detach().clone() for p in m.parameters()]
    st, f50, l50 = dd.copy_warmup(m, c, 0)
    assert st == 120 and l50 < f50, (st, f50, l50)
    assert any((p.detach() != q).any() for p, q in zip(m.parameters(), w0))
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in m.parameters())
    out = capsys.readouterr().out; assert '[COPY WARM-UP | before visit 1]' in out and 'ran to the cap' in out, out
    c.inf_copy_warm = 400; c.inf_copy_warm_stop = 50.0
    st2, _, _ = dd.copy_warmup(m, c, 0); assert st2 == 50, st2
    assert 'STOPPED EARLY' in capsys.readouterr().out
    src = open(__import__('platypus.runner', fromlist=['x']).__file__).read()
    assert "if vi==0 and int(getattr(cfg,'inf_copy_warm',0))>0" in src


def test_kra131_copy_keep(capsys):
    """inf_copy_keep (copy rows during every visit): off by default; adds gradient only every k-th call; the report prints and resets;
    train.py and runner.py call it"""
    import torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    assert float(Config().inf_copy_keep) == 0.0
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    torch.manual_seed(0); m = Model(c); m.train()
    dd.copy_keep_step(m, c, 0); assert '_copy_keep' not in m.__dict__
    c.inf_copy_keep = 0.5; c.inf_copy_keep_every = 3
    for i in range(1, 7):
        m.zero_grad(set_to_none=True); dd.copy_keep_step(m, c, 0)
        g = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters())
        assert g == (i % 3 == 0), (i, g)
    assert m.training and len(m.__dict__['_copy_keep']['hist']) == 2
    dd.copy_keep_report(m, c, 1); out = capsys.readouterr().out
    assert '[COPY KEEP | visit 1]' in out and '2 copy batches' in out, out
    assert m.__dict__['_copy_keep']['hist'] == []
    assert "copy_keep_step(model,cfg,dom_id,x=locals().get('x'))" in open(__import__('platypus.train', fromlist=['x']).__file__).read()
    assert 'copy_keep_report(model,cfg,vi+1)' in open(__import__('platypus.runner', fromlist=['x']).__file__).read()



def test_kra133_copy_text_source(capsys):
    """inf_copy_src 'text': copied spans are cut from real text (warm-up: from get(); keep: from the step's batch); default stays random"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    assert str(Config().inf_copy_src) == 'random'
    rs = np.random.RandomState(0); txt = b'The river flows north past the old mill and the church.'
    seqs, Ls = dd._copy_seqs(rs, 6, 256, [txt])
    for q in seqs:
        a, b = q[:Ls], q[Ls + 3:2 * Ls + 3]; assert a == b and a in txt and q[Ls:Ls + 3] == b' | ', q
    seqs, Ls = dd._copy_seqs(rs, 6, 256, None)
    assert all(q[:Ls] == q[Ls + 3:2 * Ls + 3] for q in seqs)
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    torch.manual_seed(0); m = Model(c); m.train()
    X = torch.tensor([list(txt[:48])] * 4)
    c.inf_copy_src = 'text'; c.inf_copy_warm = 60; c.inf_copy_warm_stop = 0.0
    dd.copy_warmup(m, c, 0, get=lambda: (X, X)); out = capsys.readouterr().out
    assert 'a REAL-TEXT span' in out and 'pool 32 rows' in out, out
    c.inf_copy_keep = 0.5; c.inf_copy_keep_every = 1; c.inf_copy_keep_bs = 16
    dd.copy_keep_step(m, c, 0, x=X); assert m.__dict__['_copy_keep']['src'] == 'text'
    dd.copy_keep_report(m, c, 1); assert '(text)' in capsys.readouterr().out



def test_kra134_copy_blocks_only():
    """inf_copy_params 'blocks': the warm-up and the keep rows change only blocks.* parameters"""
    import torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    assert str(Config().inf_copy_params) == 'all'
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    torch.manual_seed(0); m = Model(c); m.train()
    c.inf_copy_params = 'blocks'; c.inf_copy_warm = 30; c.inf_copy_warm_stop = 0.0
    w0 = {n: p.detach().clone() for n, p in m.named_parameters()}
    dd.copy_warmup(m, c, 0)
    ch = [n for n, p in m.named_parameters() if (p.detach() != w0[n]).any()]
    assert ch and all(n.startswith('blocks.') for n in ch), ch
    assert all(p.grad is None for p in m.parameters())
    c.inf_copy_keep = 0.5; c.inf_copy_keep_every = 1; c.inf_copy_keep_bs = 16
    dd.copy_keep_step(m, c, 0)
    gd = [n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    assert gd and all(n.startswith('blocks.') for n in gd), gd



def test_kra135_copy_mix_source():
    import numpy as np
    from platypus.inference import distill as dd
    rs = np.random.RandomState(1); txt = b'The river flows north past the old mill and the church.'
    seqs, Ls = dd._copy_seqs(rs, 200, 256, [txt], 0.5)
    k = sum(q[:Ls] in txt for q in seqs)
    assert 60 < k < 140 and all(q[:Ls] == q[Ls + 3:2 * Ls + 3] for q in seqs), k


def test_kra137_xinv_anti_collapse():
    """inf_distill_read_xinv_sadl: - log excitation is ~0 for isotropic codes, large for collapsed ones, scale-free, and its gradient spreads
    collapsed codes; off by default; _xinv_loss adds it only when D['xinv_sadl'] > 0"""
    import torch
    from platypus.config import Config
    from platypus.inference import distill as dd
    assert float(Config().inf_distill_read_xinv_sadl) == 0.0
    g = torch.Generator().manual_seed(0)
    iso = torch.randn(512, 16, generator=g); col = torch.randn(512, 1, generator=g) @ torch.randn(1, 16, generator=g) + 0.01 * torch.randn(512, 16, generator=g)
    li, lc = float(dd._excite_loss(iso)), float(dd._excite_loss(col))
    assert li < 0.1 and lc > 1.0, (li, lc)
    assert abs(float(dd._excite_loss(10 * col)) - lc) < 1e-3
    Z = col[:32].clone().requires_grad_(True); op = torch.optim.Adam([Z], 0.05)
    for _ in range(200):
        l = dd._excite_loss(Z); op.zero_grad(); l.backward(); op.step()
    assert float(dd._excite_loss(Z)) < 0.5 * lc
    src = open(dd.__file__).read()
    assert "D['xinv_sadl'] = float(getattr(cfg, 'inf_distill_read_xinv_sadl'" in src and "lo = lo + sw * ls" in src


def test_kra138_real_text_reading(capsys, monkeypatch):
    """kra138: consistent renaming (same length, case pattern, every mention, only names seen twice; rows stay shifted windows) and the
    real-text swap control readout (three arms per entity, prints the reading gap); both off by default"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import rtread as rt, probes
    c0 = Config(); assert int(c0.inf_rt_swap_n) == 0 and float(c0.inf_rt_rename) == 0.0
    rs = np.random.RandomState(0)
    f = rt._fresh_like(b'Marie Curie-Sk', rs); assert len(f) == 14 and f[5:6] == b' ' and f[11:12] == b'-' and f[0:1].isupper() and f[6:7].isupper() and f[1:5].islower()
    row = b'Marie Curie met Paul Langevin. Later Marie Curie left; Paris stayed.'
    sp = [(0, 11), (16, 29), (37, 48), (55, 60)]
    nr, k = rt.rename_row(row, rs, sp)
    assert k == 1 and len(nr) == len(row) and b'Marie Curie' not in nr and b'Paul Langevin' in nr and b'Paris' in nr
    assert nr[0:11] == nr[37:48]
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    torch.manual_seed(0); m = Model(c); m.eval()
    seq = torch.tensor([list(row[:65])] * 6); x, y = seq[:, :-1], seq[:, 1:]
    monkeypatch.setattr('platypus.inference.bytenames.by_entities', lambda b: [(0, 11), (37, 48)])
    c.inf_rt_rename = 1.0; x2, y2 = rt.rt_rename(m, c, x, y)
    assert torch.equal(x2[:, 1:], y2[:, :-1]) and not torch.equal(x2, x) and m.__dict__['_rtr']['rows'] == 6
    x3, y3 = rt.rt_rename(m, c, x, y.roll(1, 1)); assert x3 is x                    # not a shifted window: untouched
    rt.rt_rename_report(m, c, 1); assert '[CONSISTENT RENAMING | visit 1]' in capsys.readouterr().out
    doc = 'Ada Lovelace wrote notes. ' + 'Babbage built engines in London. ' + 'Later Ada Lovelace met him again in London.'
    G = dict(docs={'0': [doc]}, ent_name={'e1': 'Ada Lovelace', 'e2': 'London', 'e3': 'Babbage'}, ent_type={'e1': 'PER', 'e2': 'LOC', 'e3': 'PER'})
    monkeypatch.setattr(probes, '_bench', lambda cfg: G)
    m.__dict__['_t2s'] = {0: 0}; c.inf_rt_swap_n = 10
    rt.rt_swap_readout(m, c, lambda d: 0, 0); out = capsys.readouterr().out
    assert '[REAL-TEXT SWAP CONTROL | visit 1]' in out and 'READING GAP' in out and '2 entities' in out, out


def test_kra128b_copy_warmup_guard(capsys):
    """kra128b: a diverging warm-up (GPU kra128: 8.9 -> 55.7 bits) is caught - weights restored, lr quartered, then skipped with the original
    weights back; the lr cap ties the warm-up lr to the main lr; a diverged copy-keep batch adds no gradient"""
    import torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    assert float(c.inf_copy_warm_lr_cap) == 0.0 and float(c.inf_copy_warm_guard) == 1.0
    torch.manual_seed(0); m = Model(c); m.train(); w0 = {n: p.detach().clone() for n, p in m.named_parameters()}
    c.inf_copy_warm = 120; c.inf_copy_warm_lr = 5.0; c.inf_copy_warm_stop = 0.0; c.inf_copy_params = 'blocks'; c.inf_copy_warm_guard = 0.0
    dd.copy_warmup(m, c, 0); out = capsys.readouterr().out
    assert 'GUARD' in out and 'restored' in out, out
    assert all(torch.equal(p.detach(), w0[n]) for n, p in m.named_parameters()), 'original weights back after a failed warm-up'
    c.inf_copy_warm_lr = 0.003; c.inf_copy_warm_lr_cap = 0.1; c.lr = 0.0007; c.inf_copy_warm = 60; c.inf_copy_warm_guard = 1.0
    dd.copy_warmup(m, c, 0); out = capsys.readouterr().out
    assert 'lr 7e-05' in out, out
    c.inf_copy_keep = 0.5; c.inf_copy_keep_every = 1; c.inf_copy_keep_max = 0.0; m.zero_grad(set_to_none=True)
    dd.copy_keep_step(m, c, 0)
    assert all(p.grad is None for p in m.parameters()) and m.__dict__['_copy_keep']['skipped'] == 1



def test_kra139_to_141_jepa_objective_window_schedule_protect(capsys):
    """kra139 ONE JEPA OBJECTIVE helpers (paired views -> LeJEPA loss, effective rank; para views from statement spans); kra140 window
    schedule wired in train.py; kra141 copy protection: importance computed after a warm-up, pull-back gradient toward the saved weights"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    c0 = Config(); assert float(c0.inf_jepa_obj) == 0.0 and str(c0.inf_win_sched) == '' and float(c0.inf_copy_protect) == 0.0
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    torch.manual_seed(0); m = Model(c); m.train()
    A = torch.randn(32, 64, requires_grad=True); B = A.detach() + 0.1 * torch.randn(32, 64)
    l, er = dd._lejepa_views(m, 'qd', A, B); assert torch.isfinite(l) and er > 1.0
    l.backward(); assert A.grad is not None and '_jobj' in m.__dict__ and not any('jobj' in n for n, _ in m.named_parameters())
    assert dd._lejepa_views(m, 'qd', A[:3], B[:3])[0] is None
    H = torch.randn(4, 40, 64); a9, b9 = dd._para_views(H, [(0, [(1, 2, 3, 8), (10, 12, 14, 20)]), (2, [(1, 2, 5, 9), (11, 13, 15, 19)]), (3, [(1, 2, 3, 8)])])
    assert a9.shape == (2, 64) and torch.allclose(a9[0], H[0, 3:8].mean(0)) and torch.allclose(b9[1], H[2, 15:19].mean(0))
    assert 'ONE JEPA OBJECTIVE' in dd._jobj_line(dict(jobj=[('para', 1.0, 5.0), ('qd', 2.0, 7.0)]))
    src = open(__import__('platypus.train', fromlist=['x']).__file__).read()
    assert "_ws9=str(getattr(cfg,'inf_win_sched','') or '')" in src and 'copy_protect_step(model,cfg)' in src
    c.inf_copy_warm = 60; c.inf_copy_warm_lr = 3e-3; c.inf_copy_warm_stop = 0.0; c.inf_copy_params = 'blocks'; c.inf_copy_protect = 0.1
    dd.copy_warmup(m, c, 0); out = capsys.readouterr().out
    P = m.__dict__.get('_copy_prot'); assert P and '[COPY PROTECT | after the warm-up]' in out, out
    assert abs(float(sum(f.sum() for f in P['F'])) / sum(f.numel() for f in P['F']) - 1.0) < 1e-3
    with torch.no_grad(): P['ps'][0].add_(1.0)
    m.zero_grad(set_to_none=True); dd.copy_protect_step(m, c)
    g = P['ps'][0].grad; assert g is not None and float((g * 1.0).sum()) > 0          # pulls back toward the saved value
    dd.copy_protect_report(m, c, 1); assert '[COPY PROTECT | visit 1]' in capsys.readouterr().out


def test_lean_readout_schedule():
    """inf_lean_every: off by default; only readout-only options are listed; runner switches them off on lean visits and restores them"""
    from platypus.config import Config
    c = Config(); assert int(c.inf_lean_every) == 0
    keys = [k.strip() for k in c.inf_lean_keys.split(',')]
    assert set(keys) == {'inf_cverify', 'inf_rt_eval', 'inf_index_readout', 'inf_compress_gain', 'inf_rt_swap_n', 'inf_bench_swap'}
    assert all(hasattr(c, k) for k in keys)
    src = open(__import__('platypus.runner', fromlist=['x']).__file__).read()
    assert "for k_ in _lk: setattr(cfg,k_,_lsv[k_] if _full else 0)" in src and '[LEAN READOUTS | visit' in src


def test_kra145_slot_copy_jepa(capsys):
    """inf_copy_src 'slots' (kra145): real-text spans with names replaced by fresh slot names, byte loss on the names of exact rows only;
    variation rows get other names in the second copy; inf_copy_jepa adds the frame LeJEPA views (own projector, trained); off by default"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    c0 = Config(); assert float(c0.inf_copy_jepa) == 0.0 and float(c0.inf_copy_var) == 0.0 and float(c0.inf_copy_frame_w) == 0.0
    rs = np.random.RandomState(0); txt = b'Then Mary went down to London with the old Captain and his dog.'
    seqs, Ls, M, V = dd._slot_seqs(rs, 32, 256, [txt], var=0.5)
    assert M.shape == (32, Ls) and V.any() and (~V).any() and (M.sum(1) > 0).all() and not V[0]   # kra145b: row 0 always exact
    nms = [bytes(q[k] for k in range(Ls) if mk[k] == 1) for q, mk in zip(seqs, M)]
    assert not any(sy in n.lower() for n in nms for sy in (b'zor', b'vak', b'brin', b'dril', b'lum'))   # kra145b: random-letter names, not the probes' syllables
    for q, mk, v in zip(seqs, M, V):
        a, b = q[:Ls], q[Ls + 3:2 * Ls + 3]; assert q[Ls:Ls + 3] == b' | ' and len(a) == len(b) == Ls
        fr = [k for k in range(Ls) if mk[k] == 0]
        assert all(a[k] == b[k] for k in fr)                                    # the frame is the same in both copies
        if not v: assert a == b
        nm = bytes(a[k] for k in range(Ls) if mk[k] == 1); assert nm[:1].isupper() and nm not in txt   # a fresh name, not the original word
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    torch.manual_seed(0); m = Model(c); m.train()
    X = torch.tensor([list(txt[:60])] * 4)
    c.inf_copy_src = 'slots'; c.inf_copy_warm = 40; c.inf_copy_warm_stop = 0.0; c.inf_copy_jepa = 0.5; c.inf_copy_var = 0.5; c.inf_copy_params = 'blocks'
    dd.copy_warmup(m, c, 0, get=lambda: (X, X)); out = capsys.readouterr().out
    assert 'fresh SLOT names' in out and 'SLOT COPY (kra145)' in out and 'FRAME JEPA loss' in out and 'a REAL-TEXT span or' not in out, out
    pj = m.__dict__['_jobj']['copy'][0]; w0 = [p.detach().clone() for p in pj.parameters()]
    c.inf_copy_keep = 0.5; c.inf_copy_keep_every = 1; c.inf_copy_keep_bs = 16
    m.zero_grad(set_to_none=True); dd.copy_keep_step(m, c, 0, x=X)
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in m.named_parameters() if n.startswith('blocks.'))
    assert all(p.grad is None for n, p in m.named_parameters() if not n.startswith('blocks.'))
    dd.copy_keep_step(m, c, 0, x=X)                                             # the projector's own optimiser steps on the next call
    assert any((p.detach() != q).any() for p, q in zip(pj.parameters(), w0))
    dd.copy_keep_report(m, c, 1); o2 = capsys.readouterr().out; assert '(slots)' in o2 and 'FRAME JEPA' in o2, o2
    c.inf_copy_var = 0.0; m3 = Model(c); m3.train()                              # kra145b: no variation rows -> no JEPA views (exact rows are the same bytes twice)
    sq, L3, M3, V3 = dd._slot_seqs(np.random.RandomState(1), 16, 128, [txt], 0.0); _, _, st3, ex3 = dd._copy_obj(m3, c, 0, sq, L3, M3, V3)
    assert 'jepa' not in st3 and ex3 == []
    c.inf_copy_jepa = 0.0; c.inf_copy_var = 0.0; m2 = Model(c); m2.train()
    dd.copy_warmup(m2, c, 0, get=lambda: (X, X)); o3 = capsys.readouterr().out
    assert 'SLOT COPY (kra145)' in o3 and 'FRAME JEPA' not in o3, o3


def test_kra146_frame_jepa_predictor_queue(capsys):
    """inf_copy_jepa_pred / inf_copy_jepa_queue (kra146): the frame JEPA with a predictor (first copy's code -> second's) and SIGReg over a
    queue of past codes; own nets off the model, stepped at the next call; off by default"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    c0 = Config(); assert int(c0.inf_copy_jepa_pred) == 0 and int(c0.inf_copy_jepa_queue) == 0
    txt = b'Then Mary went down to London with the old Captain and his dog.'
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    torch.manual_seed(0); m = Model(c); m.train(); X = torch.tensor([list(txt[:60])] * 4)
    c.inf_copy_src = 'slots'; c.inf_copy_warm = 30; c.inf_copy_warm_stop = 0.0; c.inf_copy_jepa = 0.3; c.inf_copy_var = 0.5
    c.inf_copy_params = 'blocks'; c.inf_copy_frame_w = 1.0; c.inf_copy_jepa_sig = 0.09; c.inf_copy_jepa_pred = 1; c.inf_copy_jepa_queue = 64
    dd.copy_warmup(m, c, 0, get=lambda: (X, X)); out = capsys.readouterr().out
    assert 'FRAME JEPA (predictor)' in out, out
    H = m.__dict__['_jobj']['copyp']; assert H['Q'] is not None and H['Q'].shape[0] == 64 and not H['Q'].requires_grad
    w0 = [p.detach().clone() for p in H['ps']]
    c.inf_copy_keep = 0.5; c.inf_copy_keep_every = 1; c.inf_copy_keep_bs = 16
    m.zero_grad(set_to_none=True); dd.copy_keep_step(m, c, 0, x=X)
    assert all(p.grad is None for n, p in m.named_parameters() if not n.startswith('blocks.'))
    dd.copy_keep_step(m, c, 0, x=X)
    assert any((p.detach() != q).any() for p, q in zip(H['ps'], w0))         # projector and predictor step on their own optimiser
    assert 'copy' not in m.__dict__['_jobj']                                    # the old centre-pull projector is not built


def test_jepa_terms_rng_neutral():
    """16 Dec: the copy JEPA (plain and predictor/queue) and the reader JEPA views leave torch's GLOBAL random stream untouched, so a
    JEPA-on arm and its JEPA-off control run the same random trajectory; their own draws are reproducible per seed"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    txt = [b'Then Mary went down to London with the old Captain and his dog. The Rector of Lincoln College spoke to Anna about Paris.']
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    c.inf_copy_src = 'slots'; c.inf_copy_jepa = 0.3; c.inf_copy_var = 0.5; c.inf_copy_frame_w = 1.0; c.inf_copy_jepa_sig = 0.5
    for pred in (0, 1):
        c.inf_copy_jepa_pred = pred; c.inf_copy_jepa_queue = 64 * pred
        torch.manual_seed(1); m = Model(c); m.train()
        seqs, Ls, M, V = dd._slot_seqs(np.random.RandomState(3), 16, 128, txt, 0.5)
        s0 = torch.get_rng_state()
        for _ in range(3):
            loss, cb, st, ex = dd._copy_obj(m, c, 0, seqs, Ls, M, V)
            assert 'jepa' in st and ex
            for p, g in zip(ex, torch.autograd.grad(loss, ex, allow_unused=True)): p.grad = g
        assert torch.equal(s0, torch.get_rng_state()), f'pred {pred}: the JEPA drew from the global stream'
    A = torch.randn(8, 64, generator=torch.Generator().manual_seed(5)); B = A + 0.1
    s0 = torch.get_rng_state(); jl, er = dd._lejepa_views(m, 'para', A, B); jl2, _ = dd._lejepa_views(m, 'para', A, B)
    assert jl is not None and torch.equal(s0, torch.get_rng_state())
    m2 = Model(c); jl3, _ = dd._lejepa_views(m2, 'para', A, B); assert abs(float(jl3) - float(jl)) < 1e-5   # same seed -> same projector and directions


def test_jepa_mv_reader_multiview():
    """17 Dec inf_jepa_mv: 2 global + 3 local views per fact, centred states, SIGReg per view; RNG-neutral; gradient reaches the trunk
    states; the projector steps on its own optimiser; off by default; the log line names it"""
    import numpy as np, torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus.inference import distill as dd
    c0 = Config(); assert int(c0.inf_jepa_mv) == 0 and int(c0.inf_jepa_mv_center) == 1
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.seed = 0
    c.inf_jepa_obj = 0.5; c.inf_jepa_mv = 1
    torch.manual_seed(0); m = Model(c)
    g = torch.Generator().manual_seed(3); shared = 8.0 * torch.randn(64, generator=g)
    H = (torch.randn(12, 60, 64, generator=g) + shared).requires_grad_(True)       # states dominated by one shared direction
    rows = [(r, [(5, 20, 8, 18), (30, 50, 34, 46)]) for r in range(12)]; items = [(b'x' * 55, b'y')] * 12
    s_t, s_n = torch.get_rng_state(), np.random.get_state()[1].copy()
    loss, er = dd._jepa_mv(m, c, H, rows, items)
    assert loss is not None and torch.isfinite(loss) and er == er
    assert torch.equal(s_t, torch.get_rng_state()) and np.array_equal(s_n, np.random.get_state()[1])
    (gH,) = torch.autograd.grad(loss, H, retain_graph=True); assert float(gH.abs().sum()) > 0
    pj = m.__dict__['_jobj']['mv'][0]; w0 = [p.detach().clone() for p in pj.parameters()]
    for p, gp in zip(pj.parameters(), torch.autograd.grad(loss, list(pj.parameters()))): p.grad = gp
    dd._jepa_mv(m, c, H.detach(), rows, items); assert any((p.detach() != q).any() for p, q in zip(pj.parameters(), w0))
    c.inf_jepa_mv_center = 0; m2 = Model(c); _, er_raw = dd._jepa_mv(m2, c, H.detach(), rows, items)
    c.inf_jepa_mv_center = 1; m3 = Model(c); _, er_cen = dd._jepa_mv(m3, c, H.detach(), rows, items)
    assert er_cen > er_raw, (er_cen, er_raw)                                      # centring removes the shared direction
    D = {'jobj': [('mv', 1.0, 3.0), ('mv', 0.5, 4.0)]}; assert 'MULTI-VIEW' in dd._jobj_line(D)


def test_kra147_separator_edge_test():
    """17 Dec kra147: a capital learned as a separator ('Records' -> 'R' + 'ecords') is refused by the edge test; space, comma and
    full stop stay; off by default"""
    import random, types
    from platypus.inference import bytenames as BN
    def run(guard):
        rs = random.Random(0); syl = ['an', 'ar', 'bel', 'zo', 'qui', 'tor', 'mi', 'ka']
        nm = lambda: (lambda n: n[0].upper() + n[1:])(''.join(rs.choice(syl) for _ in range(rs.randint(2, 3))))
        names = [nm() for _ in range(60)]
        words = 'the a of and to in is was he she it they we on at for with as by from that this which old new small large red'.split()
        res = []
        for i in range(3000):
            if i % 2: res.append(f"{rs.choice(['', 'At the office, ', 'Records show that '])}{rs.choice(names)} is supervised by {rs.choice(names)}.".encode())
            else: res.append((' '.join(rs.choice(words) for _ in range(rs.randint(5, 9))).capitalize() + rs.choice([', and ' + rs.choice(words), '']) + '.').encode())
        old = dict(BN._BY); BN._BY['res'] = __import__('collections').deque(res, maxlen=6000); BN._BY['n_add'] = len(res); BN._BY['SEP'] = None; BN._BY['INNER'] = None
        try:
            BN.by_refresh(types.SimpleNamespace(inf_bytes_raw=1, inf_bytes_sep_mdl=1, inf_bytes_sep_guard=guard), 0, force=True)
            return set(BN._BY['SEP']), dict(BN._BY['sep_rej'])
        finally:
            BN._BY.clear(); BN._BY.update(old)
    from platypus.config import Config
    assert Config().inf_bytes_sep_guard == 0
    s0, r0 = run(0); s1, r1 = run(1)
    assert 'R' in s0 and not r0, (s0, r0)                                         # the failure: a capital learned as a separator
    assert 'R' not in s1 and 'R' in r1 and {' ', ',', '.'} <= s1, (s1, r1)        # refused; punctuation and space kept


def test_kra148_ema_scope_mix():
    """ema_scope: 'mix' averages only the blocks' sequence-mixing weights, 'nomix' the rest; 'all' (default) is unchanged."""
    from platypus.config import Config
    from platypus.model import Model
    from platypus.slots import _ema_params
    c = Config(); c.d_model = 64; c.n_layers = 2; m = Model(c)
    assert c.ema_scope == 'all'
    a, mx, nm = (_ema_params(m, s) for s in ('all', 'mix', 'nomix'))
    assert len(a) == len(list(m.parameters())) and _ema_params(m) == a
    names = {id(p): n for n, p in m.named_parameters()}
    assert mx and all(names[id(p)].split('.')[2] in ('Wk', 'Wv', 'Wout', 'gate', 'beta') for p in mx)
    assert {id(p) for p in mx}.isdisjoint({id(p) for p in nm}) and len(mx) + len(nm) == len(a)


def test_kra149_hierarchical_key():
    """inf_hjepa: the closed-form key is causal, the recurrent sampler's step-by-step key equals the full-window key,
    a refit separates two synthetic domains and the remap keeps the key coordinates."""
    import torch
    from platypus.config import Config
    from platypus.model import Model
    from platypus import protection as PR
    from platypus.private import _XDG
    torch.manual_seed(0)
    c = Config(); c.d_model = 32; c.n_layers = 2; c.film_k = 4; c.pu_k = 0; c.inf_hjepa = 1; c.hj_res = 64; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    m = Model(c); m.eval()
    PR._FILM['codes'] = m.film_codes; _XDG.update(cur=0, rows=None, tagon=True)
    PR._HJ.update(on=1, a=0.0625, P={}, mu={}, c={}, st={}, win=[], wdom=[], seen=0, fits=0, rec=False, cap=None, K={})
    for i_, b_ in enumerate(m.blocks): b_._hj_i = i_
    g = torch.Generator().manual_seed(0)
    A = torch.randint(97, 110, (40, 64), generator=g); B = torch.randint(48, 58, (40, 64), generator=g)   # letters vs digits
    for i in range(0, 40, 2): PR.hj_collect(m, c, A[i:i + 2], 0); PR.hj_collect(m, c, B[i:i + 2], 1)
    try:
        PR.hj_fit(m, c, ' | test')
        assert PR._HJ['fits'] == 1 and set(PR._HJ['P']) == {0, 1} and PR._HJ['P'][0].shape == (32, 4)
        b0 = m.blocks[0]; h = torch.randn(3, 20, 32)
        z = PR.hj_key(b0, h); h2 = h.clone(); h2[:, 12:] += 5.0
        assert torch.allclose(z[:, :12], PR.hj_key(b0, h2)[:, :12], atol=1e-5)          # causal: later states do not move earlier keys
        PR._HJ['rec'] = True; PR._HJ['st'] = {}
        zr = torch.cat([PR.hj_key(b0, h[:, :5])] + [PR.hj_key(b0, h[:, t:t + 1]) for t in range(5, 20)], 1)
        PR._HJ['rec'] = False
        assert torch.allclose(zr, z, atol=1e-4)                                         # prefill + steps == the full window
        PR.hj_fit(m, c, ' | test 2')                                                      # same weights: the remap keeps the coordinates
        assert min(PR._HJ['r2'].values()) > 0.8, PR._HJ['r2']
    finally:
        PR._HJ.update(on=0, P={}, mu={}, c={}, st={}, win=[], wdom=[], seen=0, fits=0, rec=False, cap=None)
        PR._FILM['codes'] = None


def test_kra150_switch_detector_and_unannounced_switch():
    """hj_detect: a stable key stream gives no detection; a shift is detected within a few steps. _SwitchGet: the first n batches come
    from the old stream, then the new one, and the step of the switch is recorded."""
    import torch
    from types import SimpleNamespace
    from platypus import protection as PR
    from platypus.slots import _SwitchGet
    cfg = SimpleNamespace(hj_det_thr=6.0, hj_det_run=3, hj_det_min=30)
    g = torch.Generator().manual_seed(0)
    sv = {k: PR._HJ.get(k) for k in ('seg', 'det', 'dmax', 'live', 'true_sw', 'step')}
    try:
        PR._HJ['true_sw'] = None; PR.hj_det_reset(0)
        for st in range(200):
            PR._HJ['live'] = torch.randn(16, generator=g) * 0.3; PR.hj_detect_step(None, cfg, st)
        assert PR._HJ['det'] == []                                                          # stable: no false alarm
        PR._HJ['true_sw'] = 100; PR.hj_det_reset(0)
        for st in range(200):
            PR._HJ['live'] = torch.randn(16, generator=g) * 0.3 + (2.0 if st >= 100 else 0.0); PR.hj_detect_step(None, cfg, st)
        assert PR._HJ['det'] and 100 <= PR._HJ['det'][0] <= 105                            # shift: found within a few steps
        a = iter(range(1000)); b = iter(range(5000, 6000))
        PR._HJ['step'] = 7; sg = _SwitchGet(lambda: next(a), lambda: next(b), 3, 'A', 'B')
        assert [sg(), sg(), sg()] == [0, 1, 2] and sg() == 5000 and PR._HJ['true_sw'] == 7 and PR._HJ['sw_to'] == 'B'
    finally:
        PR._HJ.update(sv)


def test_kra152_switch_sized_protection():
    """ema_adapt_size: at a visit start the change is sized against the ending context's reference (first ema_adapt_sn keys); at a
    detected switch by the triggering run. The first change gets x1; later ones size / mean of earlier sizes, clipped to [slo, shi]."""
    import torch
    from types import SimpleNamespace
    from platypus import protection as PR
    cfg = SimpleNamespace(hj_det_thr=6.0, hj_det_run=3, hj_det_min=30, ema_adapt_sn=8, ema_adapt_sref=0.0, ema_adapt_slo=0.5, ema_adapt_shi=2.0)
    g = torch.Generator().manual_seed(0)
    ks = ('seg', 'det', 'dmax', 'live', 'true_sw', 'step', 'dsm', 'prev', 'szacc', 'szsc', 'szlog', 'szh')
    sv = {k: PR._HJ.get(k) for k in ks}
    def feed(n, shift, st0=0):
        for st in range(st0, st0 + n):
            PR._HJ['live'] = torch.randn(16, generator=g) * 0.3 + shift; PR.hj_detect_step(None, cfg, st)
    try:
        PR._HJ['true_sw'] = None; PR._HJ['seg'] = None; PR._HJ['szh'] = []
        PR.hj_det_reset(0); assert PR._HJ['prev'] is None                          # no earlier context: nothing to size against
        feed(60, 0.0); assert PR._HJ['szlog'] == [] and PR._HJ['szsc'] == 1.0
        PR.hj_det_reset(0); assert PR._HJ['prev'] is not None                      # visit start: the ending context kept
        feed(7, 2.0); assert PR._HJ['szlog'] == []                                 # not sized until ema_adapt_sn keys
        feed(53, 2.0, 7)
        src, st, sz1, ref, sc = PR._HJ['szlog'][0]
        assert src == 'visit start' and sz1 > 6.0 and sc == 1.0                    # first change: x1
        PR.hj_det_reset(0); feed(60, 2.3)                                          # a small change
        sz2, sc2 = PR._HJ['szlog'][0][2], PR._HJ['szsc']
        assert sz2 < sz1 and 0.5 <= sc2 < 1.0
        PR.hj_det_reset(0); feed(60, 8.0)                                          # a large change: clipped at shi
        assert PR._HJ['szsc'] == 2.0
        PR.hj_det_reset(0); feed(60, 8.0); feed(40, 2.0, 60)                       # mid-visit switch: detected and sized
        L = PR._HJ['szlog']
        assert [s for s, *_ in L] == ['visit start', 'detected'] and 60 <= L[1][1] <= 65 and L[1][2] > cfg.hj_det_thr
        assert PR._HJ['seg'].get('rd') == [] or PR._HJ['seg'].get('rd') is None or len(PR._HJ['seg']['rd']) < 3
    finally:
        PR._HJ.update(sv)


def test_kra130_names_decode_latin1():
    """Names are byte strings that may hold any byte (e.g. 0xE9 for e-acute in latin-1 text): a bare .decode() (UTF-8) crashed the
    kra149 seed-6 GPU run at visit 1's sleep (inf_infer). Every decode in the package names its codec."""
    import os, re
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'platypus')
    bad = []
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith('.py'):
                p = os.path.join(d, f)
                for i, line in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
                    if re.search(r'\.decode\(\)', line): bad.append(f"{os.path.relpath(p, root)}:{i}")
    assert not bad, bad
    assert b'Ren\xe9'.decode('latin-1', 'replace') == 'Ren\u00e9'


def test_kra131_slow_channels():
    """ema_slow: parallel channels both track the live weights (medium faster than slow); chain = slow tracks medium; the pull moves
    the weights towards (1 - w2) E1 + w2 E2; a visit-start rebase shifts both channels by the net change made outside training."""
    import torch
    from types import SimpleNamespace
    from platypus import slots as SL
    sv = dict(SL._SLOW)
    try:
        for mode in (1, 2):
            SL._SLOW.clear(); torch.manual_seed(0); m = torch.nn.Linear(4, 4)
            cfg = SimpleNamespace(ema_slow=mode, ema_slow_h1=10.0, ema_slow_h2=100.0, ema_slow_w2=0.5, ema_slow_pull=0.0, ema_pull_rel=2.2, ema_scope='all', ema_slow_rest=0)
            SL.slow_update(m, cfg, 1)                                                  # channels start at the weights
            w0 = m.weight.detach().clone()
            with torch.no_grad(): m.weight.add_(1.0)                                   # the weights jump (training)
            for _ in range(20): SL.slow_update(m, cfg, 1)
            e1 = SL._SLOW['E1']['weight']; e2 = SL._SLOW['E2']['weight']
            assert (e1 - w0).mean() > (e2 - w0).mean() > 0                            # medium follows faster than slow
            assert (m.weight - w0).mean() < 1.0                                       # pulled back towards the channels
            gap1 = (m.weight - e1).detach().clone(); gap2 = (m.weight - e2).detach().clone()
            SL.slow_visit_end(m, cfg)
            with torch.no_grad(): m.weight.add_(0.3)                                   # a sleep change outside training
            rb = SL.slow_visit_start(m, cfg)
            assert rb > 0 and torch.allclose(m.weight - SL._SLOW['E1']['weight'], gap1, atol=1e-5) and torch.allclose(m.weight - SL._SLOW['E2']['weight'], gap2, atol=1e-5)
        e1c = SL._SLOW['E1']['weight'].clone(); e2c = SL._SLOW['E2']['weight'].clone(); p = m.weight.detach().clone()
        SL.slow_update(m, cfg, 1)                                                       # chain: E2 moves towards the (new) E1, not the weights
        a2 = 1.0 / 100.0
        assert torch.allclose(SL._SLOW['E2']['weight'], e2c + a2 * (SL._SLOW['E1']['weight'] - e2c), atol=1e-6)
    finally:
        SL._SLOW.clear(); SL._SLOW.update(sv)


def test_kra131_slow_warmup_and_rest():
    """ema_slow_warm: during the first N training steps the slow channel follows the live weights and the pull targets the medium channel
    (which always averages); ema_slow_rest: at the visit end the weights rest on the medium channel."""
    import torch
    from types import SimpleNamespace
    from platypus import slots as SL
    sv = dict(SL._SLOW)
    try:
        SL._SLOW.clear(); torch.manual_seed(0); m = torch.nn.Linear(4, 4)
        cfg = SimpleNamespace(ema_slow=1, ema_slow_h1=10.0, ema_slow_h2=100.0, ema_slow_w2=0.5, ema_slow_pull=0.0, ema_pull_rel=2.2, ema_scope='all',
                              ema_slow_warm=8.0, ema_slow_rest=1)
        SL.slow_update(m, cfg, 4)
        with torch.no_grad(): m.weight.add_(1.0)
        w = m.weight.detach().clone(); SL.slow_update(m, cfg, 4)                     # still warming (8 steps)
        assert torch.equal(SL._SLOW['E2']['weight'], m.weight.detach()) or torch.allclose(SL._SLOW['E2']['weight'], w)   # slow = live
        assert (SL._SLOW['E1']['weight'] < w).all()                                   # medium averages (lags)
        assert (m.weight < w).all()                                                   # pulled towards the medium channel
        SL.slow_visit_end(m, cfg)                                                     # rest on the medium channel
        assert torch.equal(m.weight.detach(), SL._SLOW['E1']['weight'])
    finally:
        SL._SLOW.clear(); SL._SLOW.update(sv)


def test_kra133_importance_weighted_pull():
    """ema_slow_imp: grad^2 is gathered during the visit and consolidated at the sleep; on the next visit the slow channel's pull is scaled per
    weight by that importance (mean 1 per tensor), so weights that mattered before are pulled back harder and unimportant ones move freely."""
    import torch
    from types import SimpleNamespace
    from platypus import slots as SL
    sv = dict(SL._SLOW)
    try:
        SL._SLOW.clear(); torch.manual_seed(0); m = torch.nn.Linear(4, 4, bias=False)
        cfg = SimpleNamespace(ema_slow=1, ema_slow_h1=10.0, ema_slow_h2=100.0, ema_slow_w2=1.0, ema_slow_pull=0.2, ema_pull_rel=2.2, ema_scope='all',
                              ema_slow_warm=0.0, ema_slow_rest=0, ema_slow_imp=1, ema_slow_imp_pow=1.0, ema_slow_imp_floor=0.0)
        g = torch.zeros(4, 4); g[0] = 1.0                                              # visit 1: only row 0 matters
        for _ in range(5):
            m.weight.grad = g.clone(); SL.slow_update(m, cfg, 1)
        SL.slow_visit_end(m, cfg)
        om = SL._SLOW['OM']['weight']
        assert abs(float(om.mean()) - 1.0) < 1e-5 and float(om[0].min()) > 3.9 and float(om[1:].abs().max()) < 1e-6
        SL.slow_visit_start(m, cfg)
        e2 = SL._SLOW['E2']['weight'].clone()
        with torch.no_grad(): m.weight.add_(1.0)                                       # visit 2 training moves every weight
        m.weight.grad = None; SL.slow_update(m, cfg, 1)
        d = (m.weight.detach() - e2)
        assert float(d[0].mean()) < 0.5 and float(d[1:].mean()) > 0.95                 # row 0 pulled back hard, the rest left free
        assert SL._SLOW['G'] == {} or 'weight' not in SL._SLOW['G']                    # no grad this step: nothing gathered
    finally:
        SL._SLOW.clear(); SL._SLOW.update(sv)
