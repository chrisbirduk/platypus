"""kra92: the compression keep rule (inference.mdlkeep) on a synthetic store, the trunk replaced by a flat 8-bit coder"""
import math, types
import numpy as np
import platypus.inference.mdlkeep as M


def test_events_copy_memory():
    ev = M._events('Paris is in France', 'Paris', 'France')
    hit = [e for e in ev if e[0] >= 12]
    assert [e[2] for e in hit] == list('France') and [e[1] for e in hit] == [0, 1, 2, 3, 3, 3]
    assert all(p > len('Paris') for p, _, _ in ev)


def test_fit_lam_learns_depth():
    trip = [(1 / 256, 1.0, 2)] * 90 + [(1 / 256, 0.0, 2)] * 10 + [(1 / 256, 0.0, 0)] * 100
    lam = M._fit_lam(trip)
    assert lam[2] > 0.8 and lam[0] < 0.01


def test_keep_true_fade_false(monkeypatch):
    monkeypatch.setattr(M, '_span_lp', lambda model, S_slot, spans: [np.array([np.nan] + [-8.0] * (len(s) - 1)) for s in spans])
    import platypus.inference.premises as P
    monkeypatch.setitem(P._PM, 'mdl_lam', None)
    RD = []
    for d in range(40): RD.append((d, 'Oslo', 'Norway', 'is in', 'in', 2, False, 'Oslo is in Norway'))       # read before the writes
    for d in range(40, 80):
        RD.append((d, 'Bergen', 'Norway', 'is in', 'in', 2, False, 'Bergen is in Norway'))                    # later text: Bergen ~ Norway holds
        RD.append((d, 'Lyon', 'France', 'is in', 'in', 2, False, 'Lyon is in France'))                       # later text: Lyon ~ Norway does not
    W = {('Bergen', 'Norway'): dict(vis=0, ndv=40, truth=True), ('Lyon', 'Norway'): dict(vis=0, ndv=40, truth=False)}
    cfg = types.SimpleNamespace(seed=0, inf_mdl_n=6000, inf_mdl_cost=0.0)
    cost, lam, info = M.mdl_update(None, cfg, lambda i: 0, RD, list(W), W, 80, 1)
    assert W[('Bergen', 'Norway')]['mdl'] > cost > 0
    assert W[('Lyon', 'Norway')]['mdl'] < 0.1 * cost       # never confirmed: it predicts Norway where France is written
    assert W[('Bergen', 'Norway')]['mdl_nd'] == 80
    m0 = W[('Bergen', 'Norway')]['mdl']
    M.mdl_update(None, cfg, lambda i: 0, RD, list(W), W, 80, 2)        # nothing new read: no double counting
    assert W[('Bergen', 'Norway')]['mdl'] == m0
