"""kra210b: memory switch (mem_lean) - same results, less GPU memory."""
import platypus  # noqa: F401
import torch
from platypus.config import Config


def test_switch_off_by_default():
    assert int(Config().mem_lean) == 0


def _model(**kw):
    from platypus.model import Model
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    c.inf_trunk_span_len = 8; c.inf_trunk_span_gap = 2; c.inf_trunk_span_rows = 0.5
    for k, v in kw.items(): setattr(c, k, v)
    torch.manual_seed(2); return Model(c), c


def _grads(defer):
    from platypus.inference import trunk_vc as tv
    tv._SPJ.clear(); m, c = _model(); m.train(); torch.manual_seed(5); x = torch.randint(0, 256, (4, 48))
    h = m.features(x); loss = h.pow(2).mean(); w = 0.3
    if not defer:
        sj = tv.span_jepa(m, x, h, c, 1); (loss + w * sj).backward()
    else:
        pr = tv.span_jepa_prep(m, x, h, c, 1); loss.backward(); del h, loss
        (w * tv.span_jepa_run(m, c, 1, pr)).backward()
    g = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    g.update({'P.' + n: p.grad.clone() for n, p in tv._SPJ['P'].named_parameters()})
    return g


def test_deferred_span_jepa_same_gradients():
    a, b = _grads(False), _grads(True)
    assert a.keys() == b.keys() and len(a) > 5
    for k in a: assert torch.allclose(a[k], b[k], atol=1e-6, rtol=1e-5), k


def test_wake_readout_tables_round_trip():
    from platypus.inference import epimem as em
    big = torch.randn(64, 32); small = torch.randn(3); RA = {'Z': torch.randn(64, 32), 'live': False}
    def query(qs): return [float((big @ big[0]).sum() + small.sum() + RA['Z'].sum())] * len(qs)
    want = query([1]); W = {'q': query, 'cap': {'h': torch.zeros(2)}, 'RA': RA}
    old = (em._WQ_MIN, em._WQ_ON_GPU); em._WQ_MIN = 1000; em._WQ_ON_GPU = lambda x: True
    try:
        n = em._wq_move(W, True)
        assert n == 2 * 64 * 32 * 4 and 'h' not in W['cap'] and len(W['_moved']) == 2
        cell = [c for c in query.__closure__ if torch.is_tensor(c.cell_contents) and c.cell_contents.numel() == 64 * 32][0]
        assert id(cell.cell_contents) in W['_moved']                       # the closure now holds the CPU copy
        assert em._wq_move(W, False) == n and '_moved' not in W
        assert query([1]) == want
    finally: em._WQ_MIN, em._WQ_ON_GPU = old


def test_offload_needs_the_switch():
    from platypus.inference import epimem as em
    c = Config(); em._EPI['wq'] = {'q': lambda q: q, 'cap': {}, 'RA': None}
    try: assert em.wq_offload(c) == 0.0
    finally: em._EPI['wq'] = None


def test_fisher_factors_on_cpu_same_preconditioner():
    from platypus import protection as pr
    outs = []
    for cpu in (False, True):
        m, c = _model(); mods = list(pr._kf_mods(m))[:3]; torch.manual_seed(9); pr._KF['cpu'] = cpu
        for d in (0, 1):
            cur = {}
            for m_ in mods:
                o, i = m_.weight.shape; A = torch.randn(i, i); G = torch.randn(o, o)
                cur[id(m_)] = {'A': A @ A.t(), 'nA': 2, 'G': G @ G.t(), 'nG': 3}
            m.__dict__['_kf_cur'] = cur; pr.kf_store(m, d)
        if cpu: assert all(t.device.type == 'cpu' for e in m._kf_dom.values() for a, g in e.values() for t in (a, g))
        pr.kf_build(m, c, 2, quiet=True); P = m.__dict__['_kf_P']
        outs.append([tuple(t.clone() for t in P[id(m_.weight)]) for m_ in mods if id(m_.weight) in P])
    pr._KF['cpu'] = False
    assert len(outs[0]) == 3 and len(outs[0]) == len(outs[1])
    for a, b in zip(*outs):
        for x, y in zip(a, b): assert torch.equal(x, y)


def test_preset_turns_it_on():
    import json
    o = json.load(open('configs/presets/cg27a_kra210b_hj.overrides.json'))
    assert o["mem_lean"] == 1 and o["mix_sharp_diff"] == 1
    d = json.load(open("configs/presets/cg27a_kra209d_hj.overrides.json")); assert d["mem_lean"] == 1 and int(d.get("mix_sharp_diff", 0)) == 0
