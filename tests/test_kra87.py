"""kra87: real-text inferences taught AS INFERENCES ('A probably r C'), and the readout asking them as read vs as inferences."""
import torch
from platypus.config import Config
from platypus.model import Model
import platypus.inference.premises as P
import platypus.inference.distill as D


def _ledger():
    W = {}
    for i in range(12):
        W[('Ann%d' % i, 'Bob%d' % i)] = dict(vis=0, d=0, truth=(i % 3 != 0), state='confirmed', judged=0, tent=False, flag=False, ret=False)
    W[('Cat', 'Dan')] = dict(vis=0, d=0, truth=True, state='confirmed', judged=0, tent=False, flag=False, ret=False, retyped=1, th='Cat', tw='was born in', tt='Dan')
    return W


def _run(hedge, monkeypatch, capsys, rank=0):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024
    c.inf_rti_hedge = hedge; c.inf_rti_ctl = 0.0; c.inf_rti_rank_recall = rank; c.inf_rret = 0; c.inf_rti_novel = 0
    torch.manual_seed(0); m = Model(c); m.eval()
    monkeypatch.setattr(D, '_dt_recall', lambda *a, **k: {'facts': (0.0, 0)})
    P._PM['rti'] = _ledger()
    ents, held = P.rti_write(m, c, lambda d: 0, [], [], lambda e: False, 2)
    return ents, capsys.readouterr().out


def test_default_off():
    assert int(Config().inf_rti_hedge) == 0


def test_plain_when_off(monkeypatch, capsys):
    ents, _ = _run(0, monkeypatch, capsys)
    assert ents and all(not e['r'].startswith(P._HEDGE) for e in ents)
    assert {e['r'] for e in ents} == {P._RTI_R, 'was born in'}


def test_hedged_when_on(monkeypatch, capsys):
    ents, _ = _run(1, monkeypatch, capsys)
    assert all(e['r'] == P._HEDGE + ' ' + e['r0'] for e in ents)
    cd = [e for e in ents if e['A'] == 'Cat'][0]
    assert cd['r'] == 'probably was born in' and cd['pfs'] == ['Cat probably was born in '] and cd['key'] == ('fact', 'Cat', P._RTI_R, 'Dan')
    c1 = _cfg1(); torch.manual_seed(0); P.rti_write(Model(c1), c1, lambda d: 0, ents, [], lambda e: False, 3)
    assert 'RETYPE ON CONFIRMATION' not in capsys.readouterr().out          # a hedged entry is not 'retyped' back to the plain wording


def _cfg1():
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024
    c.inf_rti_hedge = 1; c.inf_rti_ctl = 0.0; c.inf_rti_rank_recall = 0; c.inf_rret = 0; c.inf_rti_novel = 0
    return c


def test_hedged_readout_runs(monkeypatch, capsys):
    P._PM['rti'] = _ledger()
    for w in P._PM['rti'].values(): w['vis'] = 0
    c = _cfg1(); c.inf_rti_rank_recall = 1; c.inf_rti_ctl = 0.5
    torch.manual_seed(0); m = Model(c); m.eval()
    monkeypatch.setattr(D, '_dt_recall', lambda *a, **k: {'facts': (0.0, 0)})
    P.rti_write(m, c, lambda d: 0, [], [], lambda e: False, 2)
    out = capsys.readouterr().out
    assert '[HEDGED INFERENCES | visit 3]' in out and 'unavailable' not in out.split('[HEDGED INFERENCES')[1][:200], out[-1500:]


def test_provenance_contrast_rows(monkeypatch, capsys):
    """inf_rti_hedge_ul: every taught hedged inference is listed for plain-wording unlikelihood rows (r0, not the hedged r)"""
    assert int(Config().inf_rti_hedge_ul) == 0
    P._PM['rti'] = _ledger()
    c = _cfg1(); c.inf_rti_hedge_ul = 1
    torch.manual_seed(0); m = Model(c); m.eval()
    monkeypatch.setattr(D, '_dt_recall', lambda *a, **k: {'facts': (0.0, 0)})
    ents, _ = P.rti_write(m, c, lambda d: 0, [], [], lambda e: False, 2)
    pu = m.__dict__.get('_rti_plainul') or []
    assert pu and all(e['r'] == P._HEDGE + ' ' + e['r0'] for e in pu) and '[PROVENANCE CONTRAST | visit 3]' in capsys.readouterr().out
